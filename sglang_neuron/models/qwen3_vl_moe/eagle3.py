# SPDX-License-Identifier: Apache-2.0
"""EAGLE-3 speculative decoding for Qwen3-VL-30B-A3B (opt-in, default off): the draft head and its parts of the target's
graphs. ``QWEN3_VL_SPEC_EAGLE3=<draft checkpoint dir>`` turns it on (an Eagle3LlamaForCausalLM head: one decoder layer
on ``fc`` of the target's layer outputs 2 / 24 / 45 (HF hidden_states indices), a 32000-token draft vocabulary mapped
to the target's by ``d2t``, the target's embedding); ``QWEN3_VL_SPEC_K`` drafts a step (default 2). The launch takes
``--speculative-algorithm NEURON_EAGLE3`` (speculative/neuron_eagle3.py).

Draft position ``p`` takes the target's feature at ``p`` and the embedding of token ``p + 1`` and predicts token
``p + 2``; its K/V lives in a cache of its own, laid out like a target layer's and addressed by the same slots.

- Prefill: every prompt row writes its draft K/V (``spec_next_ids``: each row's next token, -1 where it is not known
  yet: the prompt's last row, whose K/V the first decode step writes). The last row's feature goes to the request's
  row of the carry (``spec_carry_row``).
- Decode (one verify step, ``Q = k + 1`` rows a request: the last token and the k drafts): the target scores the Q
  rows, the drafts are accepted while they equal the target's (greedy) tokens, and the draft extends over the pending
  row (position ``L - 2``: the carry's feature and the last token) and the Q rows (the target's features and tokens),
  then chains k drafts from the last accepted row. Rows past the accepted ones write draft K/V the next step
  overwrites before anything reads it.

Each request's step state stays on the device, so the host launches the next step before it reads this one
(SGLang's overlap schedule): ``state`` [CARRY_ROWS, 2 + k] int32 holds, at the request's row, its committed length L
(with the last token, at L - 1), that last token and its k drafts (-1: none). The prefill writes a request's row (its
length after the prompt and the token it samples, no drafts); each decode step reads its rows and writes the next
step's. A host control row (``spec_ctrl``) overrides the state where it says fresh (padding rows: length 1, token 0).

Split serving (``--disaggregation-mode prefill`` / ``decode``, both with the head): the prefill also writes each chunk's
last row's feature at that row's slot (``carry_slots`` [H / d, pages, 1, page, d]: the feature in d-wide slices, each laid
out as a K/V layer), and SGLang's PD transfer sends the draft K/V and the slices with the target's KV pages
(``DraftPagePool``: entries of a target layer's item length, as upstream's MHA send pairs them). The
decode seeds a request it did not prefill (``CTRL_SEED``): its state from the control (length, the prefill's token, no
drafts) and its carry from ``carry_slots`` at the prompt's last slot.
"""

from __future__ import annotations

import json
import logging
import os

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

DRAFT_ENV = "QWEN3_VL_SPEC_EAGLE3"
K_ENV = "QWEN3_VL_SPEC_K"
# the target's layer outputs the head reads (0-based layer index; HF hidden_states[i + 1])
AUX_LAYERS = (1, 23, 44)
# rows of the carry (SGLang request rows, plus the scratch row the padding writes)
CARRY_ROWS = int(os.environ.get("QWEN3_VL_SPEC_CARRY_ROWS", "512"))
IMAGE_TOKEN = 151655
DTYPE = torch.bfloat16
# request row -> its prefill chunk's next tokens (speculative/neuron_eagle3.py sets them; the runtime takes them)
PREFILL_NEXT: dict = {}
# request rows prefilled since the last decode step (their device drafts are none): the runtime forgets the drafts it
# read for them
PREFILLED: set = set()
# QWEN3_VL_SPEC_GRAMMAR_DRAFTS (default 1): a grammar request verifies its drafts, each verify row masked by the grammar
# advanced over the drafts before it; 0: a grammar request verifies no draft (one masked row)
GRAMMAR_DRAFTS_ENV = "QWEN3_VL_SPEC_GRAMMAR_DRAFTS"


def grammar_drafts() -> bool:
    return os.environ.get(GRAMMAR_DRAFTS_ENV, "1") == "1"


# QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT=1 (default 0; ``check``: also SGLang's fill, compared, for tests): the host's TP ranks fill a grammar step's verify-row masks together,
# request j by rank j % size, into one shared bitmask (grammar_rows.SharedGrammarRows.fill_groups); exact: each rank
# fills the same rows the same way as SGLang's generate_token_bitmask, which rolls the grammar back after its drafts
GRAMMAR_ROW_SPLIT_ENV = "QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT"


def grammar_row_split() -> bool:
    """1, or ``check``: the split fill, and (check only, a test) SGLang's own fill beside it, compared every step."""
    return os.environ.get(GRAMMAR_ROW_SPLIT_ENV, "0") in ("1", "check")


def grammar_row_split_check() -> bool:
    return os.environ.get(GRAMMAR_ROW_SPLIT_ENV, "0") == "check"


# QWEN3_VL_SPEC_GRAMMAR_LEAN=1 (default 0; with QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT): the grammar step's host path in plain
# Python: each request's draft chain read as ints (not torch tensors of chains), each rank's requests filled by
# fill_chain (traverse_tree's walk of a chain, with ints for its scalar tests), and the mask shard uploaded into one of
# a few fixed device buffers (device_io.UploadRing) instead of the staged compare, copy and a new device tensor a step.
# Exact: the same grammar calls in the same order, the same bytes uploaded. ``switch:<path>`` (a test): on while the
# file exists, so one server times both arms (the ranks need not switch at the same step: both arms fill alike)
GRAMMAR_LEAN_ENV = "QWEN3_VL_SPEC_GRAMMAR_LEAN"


# QWEN3_VL_SPEC_GRAMMAR_LATE_MASK=1 (default 0; with LEAN and ROW_SPLIT, on the device): a grammar step launches at
# its forward, queued behind the step in flight as a plain decode's, on a mask buffer holding a poison mask (only the
# unused token LATE_MASK_POISON allowed in every row); after SGLang's grammar barrier the host fills the mask as before
# and writes it straight into that buffer (device_io.LateWriteRing) while the step runs: the sampler reads it about
# 1.3 ms before the step's end. A write that lands after the read leaves the poison, so the row's target is the poison
# token; the next step's state readback finds it as a request's last token and counts the step late (a warning).
# ``check`` (a test): also reads each written buffer back, which must equal the host's mask, and checks that no live
# grammar row allows the poison token. QWEN3_VL_SPEC_GRAMMAR_LATE_MASK_DELAY_MS (a test): sleep before each write
# (``file:<path>``: the milliseconds read from the file at every step).
GRAMMAR_LATE_MASK_ENV = "QWEN3_VL_SPEC_GRAMMAR_LATE_MASK"
LATE_MASK_WARM = 64  # a mask shape's first grammar steps on the usual path
LATE_MASK_POISON = 151935  # the last id of Qwen3-VL's padded vocabulary: no tokenizer token, so no grammar allows it


# QWEN3_VL_SPEC_GRAMMAR_LATE_MASK_SAFE_MS="<bucket>:<ms>,...": the latest a mask write may end after its step could
# have started on the device, per decode bucket (the sampler's earliest read, measured by the delay scans, less a margin)
LATE_MASK_SAFE_ENV = "QWEN3_VL_SPEC_GRAMMAR_LATE_MASK_SAFE_MS"
LATE_MASK_SAFE_DEFAULT = "1:2.5,8:4.5,16:5.5"


def late_mask_safe_ms(bucket: int) -> float:
    table = _late_mask_safe_table(os.environ.get(LATE_MASK_SAFE_ENV, LATE_MASK_SAFE_DEFAULT))
    fits = [b for b in table if b >= bucket]
    return table[min(fits)] if fits else min(table.values())


_SAFE_CACHE: dict = {}


def _late_mask_safe_table(raw: str) -> dict:
    got = _SAFE_CACHE.get(raw)
    if got is None:
        got = _SAFE_CACHE[raw] = {int(b): float(ms) for b, ms in (p.split(":") for p in raw.split(",") if p)}
    return got


_GC = {"passes": None, "start": None}


def gc_passes() -> list:
    """(start, end, generation) of the process's recent GC passes (perf_counter seconds), recorded from the first call
    on (gc.callbacks)."""
    import collections
    import gc
    import time

    if _GC["passes"] is None:
        _GC["passes"] = collections.deque(maxlen=64)

        def note(phase, info):
            if phase == "start":
                _GC["start"] = time.perf_counter()
            elif _GC["start"] is not None:
                _GC["passes"].append((_GC["start"], time.perf_counter(), info.get("generation", -1)))
                _GC["start"] = None

        gc.callbacks.append(note)
    return list(_GC["passes"])


def late_mask_gc() -> None:
    """QWEN3_VL_SPEC_GRAMMAR_LATE_MASK_GC (default unset: nothing): ``freeze`` moves every object alive now out of
    the collector's generations (gc.freeze), so later passes scan only new objects; ``a,b,c`` sets the collector's
    thresholds (gc.set_threshold); ``freeze,a,b,c`` both. Called once each time a mask shape leaves its warm-up."""
    import gc

    raw = os.environ.get("QWEN3_VL_SPEC_GRAMMAR_LATE_MASK_GC", "").strip()
    if not raw:
        return
    parts = [p for p in raw.split(",") if p]
    if parts and parts[0] == "freeze":
        gc.collect()
        gc.freeze()
        parts = parts[1:]
    if parts:
        gc.set_threshold(*(int(p) for p in parts))
    logger.info("[eagle3] late mask gc %s: frozen %d objects, thresholds %s", raw, gc.get_freeze_count(),
                gc.get_threshold())


def grammar_late_mask() -> bool:
    return os.environ.get(GRAMMAR_LATE_MASK_ENV, "0") in ("1", "check")


def grammar_late_mask_check() -> bool:
    return os.environ.get(GRAMMAR_LATE_MASK_ENV, "0") == "check"


# QWEN3_VL_SPEC_PD_EARLY_BIND=1 (default off): split serving binds the head's draft buffers when SGLang's PD transfer
# registers them (the worker's primary_draft_kv_pool), if the model has not bound them yet, and a later bind keeps them.
# A PD prefill registers its KV with NIXL before its runtimes are built (and the model binds its caches there), so
# without it the prefill registers no draft entries: the decode's draft K/V of the prompt and the pending row's feature
# stay zero (or a page's last request's), while upstream pairs the target's entries by layer id and sends those alone.
PD_EARLY_BIND_ENV = "QWEN3_VL_SPEC_PD_EARLY_BIND"


def pd_early_bind() -> bool:
    return os.environ.get(PD_EARLY_BIND_ENV, "0") == "1"


def grammar_lean() -> bool:
    value = os.environ.get(GRAMMAR_LEAN_ENV, "0")
    if value.startswith("switch:"):
        return os.path.exists(value[len("switch:"):])
    return value == "1"


def grammar_log_dir() -> str:
    """QWEN3_VL_SPEC_GRAMMAR_LOG=<dir> (test, LEAN path only): each rank appends one row a step for each request it
    fills (step, request row, state L, last token, first draft, how many drafts the grammar took) to
    <dir>/glog_rank<r>.tsv; while <dir>/on exists."""
    d = os.environ.get("QWEN3_VL_SPEC_GRAMMAR_LOG", "")
    return d if d and os.path.exists(os.path.join(d, "on")) else ""


def fill_chain(grammar, part, chain, vocab_size) -> int:
    """SGLang's traverse_tree over one request's draft chain (a tree whose node i + 1 is the only child of node i and
    holds draft ``chain[i]``), into ``part`` [len(chain) + 1, words] (rows that start all allowed): node 0 is the
    target's token, always taken; each draft is taken if its parent row allows it, then its row is filled unless the
    grammar terminated; the grammar rolls back one token a taken draft, deepest first, as the walk returns."""
    if grammar.is_terminated():
        return -2
    grammar.fill_vocab_mask(part, 0)
    taken = 0
    for i, tok in enumerate(chain, start=1):
        if vocab_size and tok >= vocab_size:
            break
        if not (int(part[i - 1, tok >> 5]) >> (tok & 31)) & 1:
            break
        grammar.accept_token(tok)
        taken += 1
        if grammar.is_terminated():
            break
        grammar.fill_vocab_mask(part, i)
    for _ in range(taken):
        grammar.rollback(1)
    return taken


def draft_dir() -> str:
    return os.environ.get(DRAFT_ENV, "")


def enabled() -> bool:
    return bool(draft_dir())


def num_drafts() -> int:
    k = int(os.environ.get(K_ENV, "2"))
    if not 1 <= k <= 4:
        raise ValueError(f"{K_ENV}={k}: 1 to 4 drafts a step")
    return k


# QWEN3_VL_SPEC_DRAFT_KERNEL=0: the head's decode attention in plain torch (default 1: the paged attention kernel)
KERNEL_ENV = "QWEN3_VL_SPEC_DRAFT_KERNEL"
K_ROWS_ENV = "QWEN3_VL_SPEC_K_ROWS"
K_WIDE_ENV = "QWEN3_VL_SPEC_K_WIDE"


def drafts_for(bucket: int) -> int:
    """Drafts a step for a decode batch bucket: QWEN3_VL_SPEC_K up to QWEN3_VL_SPEC_K_ROWS rows (0: every bucket),
    QWEN3_VL_SPEC_K_WIDE (default 1) above."""
    k = num_drafts()
    limit = int(os.environ.get(K_ROWS_ENV, "0"))
    if limit <= 0 or bucket <= limit:
        return k
    wide = int(os.environ.get(K_WIDE_ENV, "1"))
    if not 1 <= wide <= k:
        raise ValueError(f"{K_WIDE_ENV}={wide}: 1 to {K_ENV}={k} drafts a step")
    return wide


# state and control columns: (length L, last token, then the drafts); the control's first column says where a row's
# state comes from: the device's (CTRL_DEVICE), the control's own (CTRL_FRESH), or the device's with no drafts
# (CTRL_NO_DRAFTS: a grammar request whose drafts the host does not know, so its mask covers its first row only), or
# the control's own with no drafts and the carry from ``carry_slots`` at the slot in the first draft column (CTRL_SEED:
# a split-serving decode's first step of a request its prefill server prefilled)
STATE_COLUMNS = 2
CTRL_DEVICE, CTRL_FRESH, CTRL_NO_DRAFTS, CTRL_SEED = 0, 1, 2, 3


def pd_role() -> str:
    """The launch's split-serving role: "prefill", "decode", or "null" (an aggregated server)."""
    try:
        from sglang.srt.runtime_context import get_server_args

        mode = getattr(get_server_args(), "disaggregation_mode", None)
    except Exception:  # no launch context (tests, tools)
        return "null"
    return str(mode or "null")


def pad_control(rows: int, k: int) -> torch.Tensor:
    """A step's host control [rows, 1 + STATE_COLUMNS + k] int32 for rows the host does not set: fresh, length 1,
    token 0, no drafts (a padding row's step)."""
    ctrl = torch.full((rows, 1 + STATE_COLUMNS + k), -1, dtype=torch.int32)
    ctrl[:, :3] = torch.tensor([1, 1, 0], dtype=torch.int32)
    return ctrl


def scratch_row() -> int:
    return CARRY_ROWS - 1


def fused_draft(x) -> bool:
    """QWEN3_VL_SPEC_DRAFT_FUSE=1 (default 0) on the device: draft_fused.py's kernels for the head's norms, MLP and LM
    head (the first draft step then runs its MLP and LM head on the accepted rows only)."""
    from sglang_neuron.utils.neuron_utils import can_run_kernel

    from . import draft_fused

    return draft_fused.enabled() and can_run_kernel(x)


def _rms(x, w, eps):
    x32 = x.float()
    return (w * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype))


def rope(t, cos, sin):
    """t [R, h, d]; cos/sin [R, d / 2] (contiguous halves, the target's RotaryEmbedding)."""
    d = t.shape[-1]
    c = torch.cat([cos, cos], -1).unsqueeze(1).to(t.dtype)
    s = torch.cat([sin, sin], -1).unsqueeze(1).to(t.dtype)
    return t * c + torch.cat((-t[..., d // 2:], t[..., :d // 2]), dim=-1) * s


class Eagle3Draft(nn.Module):
    """The draft head at the target's attention TP: 32 / tp query heads, its 4 KV heads replicated to one a rank, the
    MLP's intermediate and the draft vocabulary sharded, ``fc`` replicated."""

    def __init__(self, path: str, tp_group):
        super().__init__()
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        self.path = path
        self.group = tp_group
        tp = tp_group.world_size
        self.H, self.d = int(cfg["hidden_size"]), int(cfg.get("head_dim", 128))
        self.nh, self.nkv_total = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
        self.I, self.Vd = int(cfg["intermediate_size"]), int(cfg["draft_vocab_size"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        if self.nh % tp or self.I % tp or self.Vd % tp or tp % self.nkv_total:
            raise ValueError(f"{DRAFT_ENV}: the draft head does not shard over an attention TP of {tp}")
        self.q, self.kv = self.nh // tp, 1
        self.page = None  # the pool's page, at bind()
        self.scale = self.d ** -0.5
        H, d = self.H, self.d
        z = lambda *s: nn.Parameter(torch.zeros(*s, dtype=DTYPE), requires_grad=False)  # noqa: E731
        self.fc = z(3 * H, H)
        self.in_norm, self.hid_norm, self.post_norm, self.norm = z(H), z(H), z(H), z(H)
        self.w_qkv = z(2 * H, (self.q + 2) * d)
        self.w_o = z(self.q * d, H)
        self.w_gu = z(H, 2 * self.I // tp)
        self.w_down = z(self.I // tp, H)
        self.lm = z(H, self.Vd // tp)
        self.register_buffer("d2t", torch.zeros(self.Vd, dtype=torch.int64), persistent=False)
        # bound by bind(): the draft K/V ([pages, 1, page, d], a target layer's layout) and the carry [CARRY_ROWS, H]
        self.k_cache = self.v_cache = self.carry = None
        self.carry_slots = None  # split serving: each prefill chunk's last row's feature at its slot

    def load(self, rank: int, device) -> None:
        from safetensors import safe_open

        tp = self.group.world_size
        H, d, q = self.H, self.d, self.q
        f = safe_open(os.path.join(self.path, "model.safetensors"), "pt")
        g = lambda k: f.get_tensor(k)  # noqa: E731
        kvh = rank // (tp // self.nkv_total)
        qw = g("midlayer.self_attn.q_proj.weight")[rank * q * d:(rank + 1) * q * d]
        kw = g("midlayer.self_attn.k_proj.weight")[kvh * d:(kvh + 1) * d]
        vw = g("midlayer.self_attn.v_proj.weight")[kvh * d:(kvh + 1) * d]
        i = self.I // tp
        vals = {
            "fc": g("fc.weight").t(),
            "in_norm": g("midlayer.input_layernorm.weight"), "hid_norm": g("midlayer.hidden_norm.weight"),
            "post_norm": g("midlayer.post_attention_layernorm.weight"), "norm": g("norm.weight"),
            "w_qkv": torch.cat([qw, kw, vw], 0).t(),
            "w_o": g("midlayer.self_attn.o_proj.weight")[:, rank * q * d:(rank + 1) * q * d].t(),
            "w_gu": torch.cat([g("midlayer.mlp.gate_proj.weight")[rank * i:(rank + 1) * i],
                               g("midlayer.mlp.up_proj.weight")[rank * i:(rank + 1) * i]], 0).t(),
            "w_down": g("midlayer.mlp.down_proj.weight")[:, rank * i:(rank + 1) * i].t(),
            "lm": g("lm_head.weight")[rank * (self.Vd // tp):(rank + 1) * (self.Vd // tp)].t(),
        }
        for name, value in vals.items():
            p = getattr(self, name)
            if tuple(p.shape) != tuple(value.shape):
                raise ValueError(f"{DRAFT_ENV}: {name} is {tuple(value.shape)}, the head wants {tuple(p.shape)}")
            p.data = value.to(DTYPE).contiguous().to(device)
        self.d2t = g("d2t").to(torch.int64).to(device)
        logger.info("EAGLE-3 draft head from %s on rank %d: %d query heads, KV head %d, k = %d", self.path, rank, q, kvh,
                    num_drafts())

    def bind(self, k_like: torch.Tensor) -> None:
        """Allocate the draft K/V like a target layer's cache, and the carry."""
        if (self.k_cache is not None and pd_early_bind() and tuple(self.k_cache.shape[:3]) == tuple(k_like.shape[:3])
                and self.k_cache.device == k_like.device):
            return  # QWEN3_VL_SPEC_PD_EARLY_BIND: bound when the PD transfer registered them; keep those buffers
        self.page = int(k_like.shape[2])
        shape = (k_like.shape[0], 1, self.page, self.d)
        self.k_cache = torch.zeros(shape, dtype=k_like.dtype, device=k_like.device)
        self.v_cache = torch.zeros(shape, dtype=k_like.dtype, device=k_like.device)
        self.carry = torch.zeros(CARRY_ROWS, self.H, dtype=DTYPE, device=k_like.device)
        self.state = torch.zeros(CARRY_ROWS, STATE_COLUMNS + num_drafts(), dtype=torch.int32, device=k_like.device)
        if pd_role() in ("prefill", "decode"):
            if k_like.shape[1] != 1 or self.H % self.d:
                raise ValueError(f"{DRAFT_ENV} under split serving: the draft entries take a target layer's item length "
                                 f"(one KV head a rank, not {k_like.shape[1]}; a feature of whole {self.d}-wide slices)")
            self.carry_slots = torch.zeros((self.H // self.d, k_like.shape[0], 1, self.page, self.d), dtype=DTYPE,
                                           device=k_like.device)

    def in_place_targets(self, phase: str = "decode") -> dict:
        targets = {"draft_k_cache": self.k_cache, "draft_v_cache": self.v_cache, "draft_carry": self.carry,
                   "draft_state": self.state}
        if phase == "prefill" and self.carry_slots is not None:
            targets["draft_carry_slots"] = self.carry_slots  # the decode only reads it
        return targets

    def pd_pool(self):
        """The draft entries SGLang's PD transfer registers after the target's (None on an aggregated server)."""
        if self.carry_slots is None:
            if pd_role() in ("prefill", "decode"):
                logger.warning("%s under split serving: the draft buffers are not bound yet, so the PD transfer "
                               "registers none and the decode's draft state of each prompt is not sent (%s=1 binds "
                               "them here)", DRAFT_ENV, PD_EARLY_BIND_ENV)
            return None
        if os.environ.get("QWEN3_VL_SPEC_PD_DUMP"):
            from sglang_neuron.backend.device_io import device_address

            logger.info("[eagle3 dump] pd_pool: K at %#x, carry_slots at %#x", device_address(self.k_cache),
                        device_address(self.carry_slots))
        return DraftPagePool([self.k_cache, self.v_cache] + [self.carry_slots[c] for c in range(self.carry_slots.shape[0])])

    def slot_features(self, slots):
        """carry_slots' features at ``slots`` [n] -> [n, H]."""
        C, d = self.carry_slots.shape[0], self.d
        return self.carry_slots.view(C, -1, d).index_select(1, slots).permute(1, 0, 2).reshape(-1, self.H)

    def write_slot_features(self, slots, feat):
        C, d = self.carry_slots.shape[0], self.d
        self.carry_slots.view(C, -1, d).index_copy_(1, slots, feat.reshape(-1, C, d).transpose(0, 1).to(DTYPE))

    # --- pieces -----------------------------------------------------------------------------------------------------
    def features(self, aux: torch.Tensor) -> torch.Tensor:
        """The target's [R, 3H] layer outputs to the head's hidden input [R, H]."""
        return (aux.to(DTYPE) @ self.fc).to(DTYPE)

    def inputs(self, emb: torch.Tensor, hid: torch.Tensor) -> torch.Tensor:
        return torch.cat([_rms(emb, self.in_norm, self.eps), _rms(hid, self.hid_norm, self.eps)], -1)

    def qkv(self, x, cos, sin):
        qkv = x @ self.w_qkv
        R, d, q = x.shape[0], self.d, self.q
        qh = rope(qkv[:, :q * d].view(R, q, d), cos, sin)
        k = rope(qkv[:, q * d:(q + 1) * d].view(R, 1, d), cos, sin)
        v = qkv[:, (q + 1) * d:].view(R, 1, d)
        return qh, k, v

    def write_kv(self, k, v, slots):
        d = self.d
        idx = slots.reshape(-1).to(torch.int64)
        self.k_cache.view(-1, d).index_copy_(0, idx, k.reshape(-1, d).to(self.k_cache.dtype))
        self.v_cache.view(-1, d).index_copy_(0, idx, v.reshape(-1, d).to(self.v_cache.dtype))

    def attend(self, x, cos, sin, table, slots, positions, S):
        """The head's attention for B requests x S new rows [B * S, 2H] (request-major), at ``positions`` [B * S]
        (consecutive per request) written to ``slots``: each row sees the request's draft K/V before its first new
        row (``table`` [B, blocks]) and the new rows up to itself. Returns this rank's partial [B * S, H]."""
        from sglang_neuron.parallel import collectives as nc

        B, d, page = table.shape[0], self.d, self.page
        if os.environ.get(KERNEL_ENV, "1") == "1":
            # the target's paged decode attention kernel: reads the draft cache through the block table and writes the
            # new rows' K/V in place (the torch path's cache gathers and scatter copy the whole draft cache)
            from sglang_neuron.ops.attention.attention_decode_paged import attention_decode_paged, paged_verify_inputs

            inputs = paged_verify_inputs(table, slots, positions, S, q_heads=self.q, page=page)
            out = attention_decode_paged(
                x.view(B, S, x.shape[-1]), w_qkv=self.w_qkv, bias_qkv=None, q_norm=None, k_norm=None,
                norm_eps=self.eps, cos=cos.view(B, S, -1).permute(2, 0, 1).contiguous(),
                sin=sin.view(B, S, -1).permute(2, 0, 1).contiguous(), k_cache=self.k_cache, v_cache=self.v_cache,
                inputs=inputs, softmax_scale=self.scale, w_out=self.w_o)
            return out.reshape(B * S, -1)
        qh, k, v = self.qkv(x, cos, sin)
        first = positions.view(B, S)[:, 0].to(torch.int64)
        blocks = table.shape[1]
        tab = table.to(torch.int64)
        keys = self.k_cache.view(-1, page, d)[tab.clamp(min=0)].reshape(B, blocks * page, d)
        vals = self.v_cache.view(-1, page, d)[tab.clamp(min=0)].reshape(B, blocks * page, d)
        key_pos = torch.arange(blocks * page, device=x.device, dtype=torch.int64)
        prior = (tab.repeat_interleave(page, dim=1) >= 0) & (key_pos[None, :] < first[:, None])     # [B, C]
        causal = torch.ones(S, S, dtype=torch.bool, device=x.device).tril()                          # [s_q, s_k]
        kk = torch.cat([keys, k.view(B, S, d).to(keys.dtype)], 1)                                     # [B, C + S, d]
        vv = torch.cat([vals, v.view(B, S, d).to(vals.dtype)], 1)
        vis = torch.cat([prior[:, None, :].expand(B, S, blocks * page), causal[None].expand(B, S, S)], -1)
        qq = qh.view(B, S, self.q, d)
        scores = torch.einsum("bsqd,bcd->bqsc", qq.float(), kk.float()) * self.scale
        scores = scores.masked_fill(~vis[:, None], float("-inf"))
        out = torch.einsum("bqsc,bcd->bsqd", torch.softmax(scores, -1), vv.float()).to(DTYPE)
        self.write_kv(k, v, slots)
        del nc
        return out.reshape(B * S, self.q * d) @ self.w_o

    def layer(self, emb, hid, cos, sin, table, slots, positions, S, rank, sel=None, want_h2=True):
        """One head step over B x S rows: (pre-norm output h2 [R, H], draft token in the target's ids [R]).
        ``sel`` [n, 1] int32 (QWEN3_VL_SPEC_DRAFT_FUSE only): after the attention, only those rows (R = n)."""
        from sglang_neuron.parallel import collectives as nc

        if fused_draft(emb):
            return self._fused_layer(emb, hid, cos, sin, table, slots, positions, S, rank, sel, want_h2)
        x = self.inputs(emb, hid)
        h = nc.all_reduce(self.group, self.attend(x, cos, sin, table, slots, positions, S)) + hid
        m = _rms(h, self.post_norm, self.eps)
        gate, up = (m @ self.w_gu).chunk(2, dim=-1)
        h2 = nc.all_reduce(self.group, (F.silu(gate) * up) @ self.w_down) + h
        logits = (_rms(h2, self.norm, self.eps) @ self.lm).float()                                   # [R, Vd / tp]
        return h2, self.argmax(logits, rank)

    def _fused_layer(self, emb, hid, cos, sin, table, slots, positions, S, rank, sel, want_h2):
        """QWEN3_VL_SPEC_DRAFT_FUSE: the head step with the input norms, the MLP and the LM head with its shard argmax
        as NKI kernels (draft_fused.py); the attention kernel and the collectives as before."""
        from sglang_neuron.backend.stack import wrap_nki
        from sglang_neuron.parallel import collectives as nc
        from sglang_neuron.utils.hardware_config import get_logical_nc_config

        from . import draft_fused as dfz

        lnc = get_logical_nc_config()
        H = self.H
        x = wrap_nki(dfz.draft_in)[lnc](emb.to(DTYPE), hid.to(DTYPE), self.in_norm.view(1, H),
                                        self.hid_norm.view(1, H), eps=self.eps)
        a = nc.all_reduce(self.group, self.attend(x, cos, sin, table, slots, positions, S))
        mlp = wrap_nki(dfz.draft_mlp)[lnc]
        if sel is None:
            h, part = mlp(a.to(DTYPE), hid.to(DTYPE), self.post_norm.view(1, H), self.w_gu, self.w_down,
                          eps=self.eps)
        else:
            h, part = mlp(a.to(DTYPE), hid.to(DTYPE), self.post_norm.view(1, H), self.w_gu, self.w_down,
                          sel=sel.to(torch.int32), eps=self.eps)
        p = nc.all_reduce(self.group, part)
        voff = (rank.to(torch.float32).reshape(1, 1) * float(self.lm.shape[1]))
        h2, cand = wrap_nki(dfz.draft_lm)[lnc](p, h, self.norm.view(1, H), self.lm, voff, eps=self.eps,
                                               want_h2=want_h2)
        return h2, self.pick(cand)

    def argmax(self, logits, rank):
        """The global draft argmax of each row's vocabulary shard (ties: the smallest id), mapped to target ids."""
        from sglang_neuron.parallel import collectives as nc

        width = logits.shape[-1]
        m, i = logits.max(-1)
        gid = i.to(torch.int64) + rank.to(torch.int64).reshape(1) * width
        both = torch.stack([m, gid.float()], -1)                                                     # [R, 2]
        return self.pick(both)

    def pick(self, both):
        """Every rank's (max logit, its draft id) [R, 2] -> the global draft argmax in target ids [R] (equal maxima:
        the lower rank, so the smaller id)."""
        from sglang_neuron.parallel import collectives as nc

        allg = nc.all_gather(self.group, both.unsqueeze(0), dim=0)                                   # [tp, R, 2]
        best = allg[..., 0].argmax(0)                                                                 # [R]
        tok = allg[..., 1].gather(0, best.unsqueeze(0))[0].to(torch.int64)
        return tok + self.d2t.index_select(0, tok)


def verify_slots(block_table, positions, page):
    """Each position's slot from its row's table ([B, blocks]; positions [B, S]); page 0 where the row has no page."""
    col = (positions // page).clamp(max=block_table.shape[1] - 1).to(torch.int64)
    blk = block_table.to(torch.int64).gather(1, col)
    blk = torch.where(blk < 0, torch.zeros_like(blk), blk)
    return blk * page + positions.to(torch.int64) % page


class Eagle3Execution(nn.Module):
    """The decode family's step under QWEN3_VL_SPEC_EAGLE3: verify, accept and draft in one graph (the module
    docstring). Takes the decode's inputs plus ``spec_ctrl`` [B, 1 + STATE_COLUMNS + k] int32 (the host control:
    fresh flag, then a fresh row's state) and ``spec_rows`` [B] int32 (each row's state and carry row); the host's
    ``positions`` and ``rope_positions`` give only each row's RoPE shift. Returns ``token_ids`` [B, width] (the
    accepted drafts and the new token, -1 after them; width: the widest step's k + 1) and ``spec_accept`` [B]."""

    sampler_modes = ("greedy", "sampled", "topk_topp")

    def __init__(self, graph: nn.Module, draft: Eagle3Draft):
        super().__init__()
        self.model_graph = graph
        object.__setattr__(self, "draft", draft)  # outside the module tree, as in the graphs
        self.group = graph.lm_head_tp_group
        self.vocabulary_size = graph.config.vocab_size

    def in_place_targets(self) -> dict:
        return self.draft.in_place_targets()

    def forward(self, input_ids, positions, attn_metadata, sampling_positions, rank, rope_positions=None,
                spec_ctrl=None, spec_rows=None, **sampling):
        from sglang_neuron import sampling as smp
        from sglang_neuron.ops.attention.attention_decode_paged import paged_verify_inputs

        g, dr = self.model_graph, self.draft
        # SGLANG_NEURON_DEVICE_GRAMMAR: the grammar masks (all allowed without a grammar): one per verify row
        # (QWEN3_VL_SPEC_GRAMMAR_DRAFTS, the grammar advanced over the row's drafts before it, so a draft is accepted
        # only where it is the masked target's token), else one a request, whose control then says no drafts
        vocab_mask = sampling.pop("sampling_vocab_mask", None)
        k = spec_ctrl.shape[1] - 1 - STATE_COLUMNS
        Q = k + 1
        B = input_ids.shape[0]
        H = dr.H
        width = dr.state.shape[1] - STATE_COLUMNS + 1  # the server's tokens a request a step (the widest k + 1)
        # each row's state: the device's, or the host control's where it says fresh
        rows = spec_rows.to(torch.int64)
        ctrl = spec_ctrl.to(torch.int64)
        held = dr.state.index_select(0, rows).to(torch.int64)[:, :STATE_COLUMNS + k]
        seed = ctrl[:, :1] == CTRL_SEED
        st = torch.where((ctrl[:, :1] == CTRL_FRESH) | seed, ctrl[:, 1:], held)
        # a request that verifies no draft this step (a grammar request, a seeded one): its drafts are -1
        st = torch.cat([st[:, :STATE_COLUMNS], torch.where((ctrl[:, :1] == CTRL_NO_DRAFTS) | seed,
                                                            torch.full_like(st[:, STATE_COLUMNS:], -1),
                                                            st[:, STATE_COLUMNS:])], 1)
        delta = None if rope_positions is None else rope_positions - positions
        positions = (st[:, 0] - 1).to(positions.dtype)
        rope_positions = None if delta is None else positions.to(delta.dtype) + delta
        input_ids = st[:, 1]
        first = attn_metadata[g.layers[0].self_attn.name]
        table, page = first["block_table_tensor"], first["block_size"]
        step = torch.arange(Q, device=positions.device, dtype=positions.dtype)
        drafts = st[:, STATE_COLUMNS:]
        ids = torch.cat([input_ids.to(torch.int64).view(B, 1), drafts.clamp(min=0)], 1).reshape(-1)
        pos = (positions.view(B, 1) + step.view(1, Q)).reshape(-1)
        rope_pos = pos if rope_positions is None else (rope_positions.view(B, 1) + step.view(1, Q).to(
            rope_positions.dtype)).reshape(-1)
        slots = verify_slots(table, pos.view(B, Q), page).reshape(-1)
        # the verify: Q rows a request through the target, every row's token
        hidden = g.embed_tokens(ids, scatter_tokens=False, rank=rank)
        cos, sin = g.rotary_emb(rope_pos)
        attn = g.layers[0].self_attn
        inputs = paged_verify_inputs(table, slots, pos, Q, q_heads=attn.num_heads, page=page)
        hidden, aux = g.decode_stack(hidden, cos, sin, inputs, capture=AUX_LAYERS)
        logits = g.verify_logits(g.norm(hidden), B * Q)
        if vocab_mask is not None:
            # QWEN3_VL_SPEC_GRAMMAR_DRAFTS: a mask per verify row [B * Q, shard]; else one a request, its first row's
            per_row = vocab_mask if vocab_mask.shape[0] == B * Q else vocab_mask.repeat_interleave(Q, 0)
            logits = smp.mask_vocab(logits, per_row)
        temps = sampling.pop("sampling_temperatures", None)
        if temps is None:
            picked = smp.greedy_sharded_logits(logits, self.group, rank, self.vocabulary_size)
        else:
            # each verify row draws the token after it as a plain decode would at that position: the Gumbel-max
            # draw keyed by (request seed, the row's input position), so the run accepts a draft exactly when it
            # equals the token the plain decode draws there, and a seeded request's tokens are the plain decode's
            def rep(x):
                return x.repeat_interleave(Q, 0)

            keys = smp.noise_row_keys(rep(sampling.pop("sampling_seeds")), pos)
            filters = sampling.pop("sampling_filters", None)
            if filters is None:
                picked = smp.sample_sharded_logits(logits, self.group, rank, self.vocabulary_size, rep(temps), keys)
            else:
                picked = smp.sample_filtered_sharded_logits(logits, self.group, rank, self.vocabulary_size,
                                                            rep(temps), keys, rep(filters))
        t = picked["token_ids"].to(torch.int64).view(B, Q)
        # greedy acceptance: the leading drafts equal to the target's tokens
        match = (drafts == t[:, :k]).to(torch.int64)
        run = match[:, 0]
        acc = run
        for j in range(1, k):
            run = run * match[:, j]
            acc = acc + run                                                                           # [B]
        bonus = t.gather(1, acc.view(B, 1)).view(B)
        # the draft over the pending row and the Q verify rows
        feat = dr.features(torch.cat(aux, -1)).view(B, Q, H)
        pending = dr.carry.index_select(0, rows)
        if dr.carry_slots is not None:
            # a seeded request's pending row: its prefill's last feature, sent with its KV pages
            at = ctrl[:, 1 + STATE_COLUMNS]
            if grammar_late_mask():
                # a late-mask redo's control holds a fresh row's state, whose first draft (a token id, past the slots)
                # sits in this column: read slot 0 for every row that is not seeded
                at = torch.where(seed.view(B), at, torch.zeros_like(at))
            sent = dr.slot_features(at.clamp(min=0))
            pending = torch.where(seed, sent, pending)
        hid = torch.cat([pending.view(B, 1, H), feat], 1).reshape(-1, H)
        emb_ids = torch.cat([input_ids.to(torch.int64).view(B, 1), t], 1).reshape(-1)
        emb = g.embed_tokens(emb_ids, scatter_tokens=False, rank=rank)
        dstep = torch.arange(Q + 1, device=positions.device, dtype=positions.dtype) - 1
        dpos = (positions.view(B, 1) + dstep.view(1, Q + 1)).clamp(min=0)
        drope = dpos if rope_positions is None else (rope_positions.view(B, 1) + dstep.view(1, Q + 1).to(
            rope_positions.dtype)).clamp(min=0)
        dcos, dsin = g.rotary_emb(drope.reshape(-1))
        dslots = verify_slots(table, dpos, page).reshape(-1)
        if fused_draft(emb):
            # QWEN3_VL_SPEC_DRAFT_FUSE: the MLP and LM head of the accepted rows only (row b * (Q + 1) + acc + 1)
            rsel = (torch.arange(B, device=acc.device, dtype=torch.int64) * (Q + 1) + acc + 1).view(B, 1)
            h, d = dr.layer(emb, hid, dcos, dsin, table, dslots, dpos.reshape(-1), Q + 1, rank, sel=rsel,
                            want_h2=k > 1)
        else:
            h2, tok = dr.layer(emb, hid, dcos, dsin, table, dslots, dpos.reshape(-1), Q + 1, rank)
            sel = (acc + 1).view(B, 1)
            d = tok.view(B, Q + 1).gather(1, sel).view(B)
            h = h2.view(B, Q + 1, H).gather(1, sel.view(B, 1, 1).expand(B, 1, H)).view(B, H)
        # the carry: the last accepted row's feature (the next step's pending row)
        carried = feat.gather(1, acc.view(B, 1, 1).expand(B, 1, H)).view(B, H)
        dr.carry.index_copy_(0, rows, carried)
        out = [d]
        for i in range(1, k):
            cp = positions + acc.to(positions.dtype) + i
            crope = cp if rope_positions is None else rope_positions + acc.to(rope_positions.dtype) + i
            ccos, csin = g.rotary_emb(crope)
            cslots = verify_slots(table, cp.view(B, 1), page).reshape(-1)
            h, d = dr.layer(g.embed_tokens(d, scatter_tokens=False, rank=rank), h, ccos, csin, table, cslots, cp, 1,
                            rank, want_h2=i < k - 1)
            out.append(d)
        nxt = torch.stack(out, 1)
        pad = torch.full((B, width - Q), -1, dtype=torch.int64, device=t.device)
        new = torch.cat([(st[:, 0] + acc + 1).view(B, 1), bonus.view(B, 1), nxt, pad], 1)
        dr.state.index_copy_(0, rows, new.to(dr.state.dtype))
        col = torch.arange(Q, device=t.device).view(1, Q)
        # each request's accepted drafts and the new token, -1 after them, at the server's width
        tokens = torch.cat([torch.where(col <= acc.view(B, 1), t, torch.full_like(t, -1)), pad], 1)
        # The step's in-place updates of state it also reads (the step state, the carry) are graph outputs too: with
        # the in-place write as their only use, the decode's state update did not land (every step re-read the
        # prefill's state). spec_debug: each row's state in and out [B, 2, STATE_COLUMNS + k] (QWEN3_VL_SPEC_DEBUG)
        dbg = torch.stack([st, new[:, :STATE_COLUMNS + k]], 1).to(torch.int32)
        return {"token_ids": tokens.to(torch.int32), "logprobs": picked["logprobs"].view(B, Q)[:, 0],
                "spec_accept": acc.to(torch.int32), "spec_debug": dbg, "spec_carry_rows": carried}


def prefill_draft(graph, draft: Eagle3Draft, hid, input_ids, positions, cos, sin, attn_metadata, sampling_positions,
                  rank, spec_next_ids, spec_carry_row):
    """The prefill's draft K/V: each row's (feature, next token) projected and written at its slot (rows whose next
    token is not known yet, ``spec_next_ids`` -1, and padding write slot 0), and the last row's feature to the carry.
    ``hid`` [T, H] the head's hidden input of every row (``features``); cos/sin the rows' RoPE tables [T, d / 2]."""
    first = attn_metadata[graph.layers[0].self_attn.name]
    nxt = spec_next_ids.to(torch.int64)
    vocab = graph.config.vocab_size
    nxt_e = torch.where(nxt >= vocab, torch.full_like(nxt, IMAGE_TOKEN), nxt).clamp(min=0)
    emb = graph.embed_tokens(nxt_e, scatter_tokens=False, rank=rank)
    _, k, v = draft.qkv(draft.inputs(emb, hid), cos, sin)
    slots = first["slot_mapping"].to(torch.int64)
    slots = torch.where(nxt < 0, torch.zeros_like(slots), slots)
    draft.write_kv(k, v, slots)
    last = hid.index_select(0, sampling_positions.reshape(-1).to(torch.int64))
    draft.carry.index_copy_(0, spec_carry_row.reshape(-1).to(torch.int64), last)
    if draft.carry_slots is not None:
        # split serving: the feature at its own slot, which the PD transfer sends with the page
        at = first["slot_mapping"].to(torch.int64).index_select(0, sampling_positions.reshape(-1).to(torch.int64))
        draft.write_slot_features(at, last)


class Eagle3PrefillExecution(nn.Module):
    """The prefill family's step under QWEN3_VL_SPEC_EAGLE3: the graph and the device sampler (``inner``), then the
    request's step state (its length after this chunk, the sampled token, no drafts) at ``spec_carry_row``."""

    def __init__(self, inner: nn.Module, draft: Eagle3Draft):
        super().__init__()
        self.inner = inner
        self.model_graph = inner.model_graph
        object.__setattr__(self, "draft", draft)
        self.sampler_modes = getattr(inner, "sampler_modes", ("greedy",))

    def in_place_targets(self) -> dict:
        return self.draft.in_place_targets()

    def forward(self, **kwargs):
        row = kwargs["spec_carry_row"].to(torch.int64).reshape(1)
        last = kwargs["positions"].to(torch.int64).index_select(0, kwargs["sampling_positions"].to(torch.int64)[:1])
        out = self.inner(**kwargs)
        dr = self.draft
        tok = out["token_ids"].to(torch.int64).reshape(-1)[:1]
        new = torch.full((1, dr.state.shape[1]), -1, dtype=torch.int64, device=tok.device)
        new = torch.cat([(last + 2).view(1, 1), tok.view(1, 1), new[:, STATE_COLUMNS:]], 1)
        dr.state.index_copy_(0, row, new.to(dr.state.dtype))
        return out


class _NoWrappedView:
    @staticmethod
    def wrapped_view():
        return None


class DraftPagePool:
    """The head's split-serving buffers ([pages, 1, page, width] each: the draft K, V and ``carry_slots``) as the draft
    pool SGLang's PD prefill and decode register after the target's KV entries: one entry a buffer, one pool page an
    item, paired by the same page ids as the target's layers."""

    layer_router = _NoWrappedView()
    neuron_draft_entries = True  # sglang_patches.pd_kv_layer_ids names their layers

    def __init__(self, buffers):
        self.buffers = list(buffers)
        self.layer_num = 1
        self.start_layer = 0

    def get_contiguous_buf_infos(self):
        from sglang_neuron.backend.device_io import device_address

        return ([device_address(t) for t in self.buffers], [t.numel() * t.element_size() for t in self.buffers],
                [t[0].numel() * t.element_size() for t in self.buffers])

    def get_kv_size_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.buffers)
