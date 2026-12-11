"""DSv41GKCore: one rank's DeepSeek-V4.1 decode engine (target GK + DSpark drafter), independent of SGLang.

Every one of the 64 rank processes holds one core. All ranks run the same bookkeeping for all 16 slots (the scheduler
hands every rank the same batch); each rank builds inputs only for its own slot (rank // 4) and its own two rows.

Per step (all active slots at once; idle slots run padding rows that write nothing that matters):
  1. target call: rows [last, d1 .. d5, pad, pad] at positions p .. p+7 (d = the previous drafter output; a slot
     without drafts runs [last] only) -> every row's sampled target token, main_hidden, compressor states
  2. accept: a = leading drafts equal to the target tokens before them (greedy, or matched against the target's own
     samples, which keeps the target distribution), or a = the synthetic golden-AL schedule; committed tokens =
     d1 .. d_a + t_a; rows 0 .. a are kept (their KV stays), the next step starts at p + a + 1 with token t_a
  3. drafter call: window KV of the kept rows' main_x, then the draft block from t_a -> the next drafts
Admission (PD): the prefill handoff is copied into the slot's caches; the slot's first step
has no drafts (its drafter call then seeds them).
Canonical tokens / drafts (as Hy4's hy4gk_dfly runtime): every rank's copy of the sampled tokens and of the drafts is
replaced by RANK 0's (a shared-memory broadcast, all 64 ranks are local) before the accept and before the drafts become
the next step's rows, so the 64 ranks' bookkeeping cannot diverge even if a rank computed a different value.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import host
from . import kvrec

_IDXK_FP8 = "idx" in os.environ.get("DSV41_KV_FP8", "")
_XFER_FP8 = os.environ.get("DSV41_XFER_FP8", "1") == "1"  # FP8-KV Stage A: comp / idx pushed as records into kv_stage
from . import sampling as smp

RANKS, ROWS, NSLOT, NDRAFT, H = 64, 8, 16, 5, 5120
_BC_N = 8192  # int64 payload of the canonical broadcast
NOISE = 128799
IDLE_CTX = 16384  # cache capacity of a chip without a slot (active_slots < 16)
OOB = 1 << 30


SYNTHETIC_SEED = int(os.environ.get("DSV41_SYNTHETIC_SEED", "0"))


def synthetic_accept(al: float, step: int, slot: int, ndraft: int = NDRAFT) -> int:
    """Accepted drafts for a mean acceptance length `al` (AL counts the bonus): Hy4's draw (hy4gk_dfly/runtime.py
    _synthetic_accept, AgentX's golden-AL rule): floor(al - 1) drafts always, one more with the fractional part as
    probability, drawn from random.Random((seed * 1_000_003 + step) * 64 + slot), so every rank agrees without
    communication. ``step`` is the core's call count (Hy4: the runtime's synthetic call count), seed
    DSV41_SYNTHETIC_SEED (0)."""
    import random

    kept = min(max(al - 1.0, 0.0), float(ndraft))
    n = min(int(kept), ndraft)
    frac = kept - int(kept)
    if n < ndraft and frac > 0.0:
        if random.Random((SYNTHETIC_SEED * 1_000_003 + step) * 64 + slot).random() < frac:
            n += 1
    return n


_NL_DT = {np.dtype(np.float32): "float32", np.dtype(np.int32): "int32", np.dtype(np.uint32): "uint32",
          np.dtype(np.int16): "int16", np.dtype(np.uint8): "uint8"}


def _pack_bytes(v):
    """(uint8 bytes, nl dtype name, shape) of a host step input (numpy or a CPU torch tensor)."""
    if torch.is_tensor(v):
        if v.dtype == torch.bfloat16:
            a = v.contiguous().view(torch.int16).numpy()
            return a.view(np.uint8).reshape(-1), "bfloat16", tuple(v.shape)
        v = v.numpy()
    a = np.ascontiguousarray(v)
    return a.view(np.uint8).reshape(-1), _NL_DT[a.dtype], a.shape


def _pack_layout(vals: dict):
    """[(name, byte offset, bytes, shape, nl dtype)] with 64-byte aligned entries, and the total size."""
    entries, off = [], 0
    for n, v in vals.items():
        b, dt, shp = _pack_bytes(v)
        entries.append((n, off, b.size, shp, dt))
        off += -(-b.size // 64) * 64
    return entries, off


def _shm_unlink(shm) -> None:
    try:
        shm.close()
        shm.unlink()
    except Exception:  # noqa: BLE001
        pass


@dataclass
class StepOut:
    """One step's result (identical on every rank: rank 0's tokens / drafts, see _canonical)."""
    tokens: dict  # slot -> committed tokens (accepted drafts + the bonus token)
    accept: dict  # slot -> accepted drafts
    timing: list = field(default_factory=list)


@dataclass
class Slot:
    active: bool = False
    pos: int = 0  # position of `last` (the next row 0)
    last: int = 0  # newest committed token, not yet processed by the target
    drafts: list = field(default_factory=list)
    carry: np.ndarray = field(default_factory=lambda: np.zeros((3, 1, 1024), np.float32))
    hasher: object = None
    temperature: float = 0.0
    seed: int = 0  # folded 31-bit noise seed of the request (sampling.fold_seed)
    top_k: int = -1  # -1: all
    top_p: float = 1.0
    step: int = 0
    kept: int = 1  # rows kept by the slot's last step (an idle slot: 1)
    pending_prompt: list = field(default_factory=list)  # prompt rows still to run through the GK (no handoff)
    use_dev: bool = False  # fused step: the next call's verify rows are [t_a, the drafter's on-device drafts]
    tail: list = field(default_factory=lambda: [2, 2, 2])  # tokens at pos - 3 .. pos - 1 (engram pad id below 0)


class DSv41GKCore:
    def __init__(self, rank: int, store: str, ctx: int, dspark: bool = True, synthetic_al: float = 0.0,
                 groups: dict | None = None, device=None, shared: dict | None = None, active_slots: int | None = None):
        self.rank, self.slot_id, self.q = rank, rank // 4, rank % 4
        # perf: 64 rank processes on one host; torch's default intra-op pool (one thread per CPU) oversubscribes the
        # host for the per-step small CPU ops (rope tables, n-gram hashes, bf16 casts)
        nt = int(os.environ.get("DSV41_HOST_THREADS", "0"))
        if nt > 0:
            torch.set_num_threads(nt)
        self.ctx, self.dspark, self.synthetic_al = ctx, dspark, synthetic_al
        # slots 0 .. active_slots - 1 serve requests (slot s = chip s); the other chips still run every step (MoE /
        # engram / head span all 64 ranks) on idle rows, with minimal caches (IDLE_CTX): their HBM is free for others
        na = active_slots if active_slots is not None else int(os.environ.get("DSV41_ACTIVE_SLOTS", str(NSLOT)))
        self.active_slots = max(1, min(NSLOT, na))
        self.cap = ctx if self.slot_id < self.active_slots else min(ctx, IDLE_CTX)
        self.dev = device or torch.device("neuron")
        self.tables = host.Tables()
        self.slots = [Slot() for _ in range(NSLOT)]
        self.resident = {}
        self.groups = groups
        self.store = store
        # device tensors owned by the caller (single-node: one copy shared with the prefill engine), used as the
        # resident inputs of the same names instead of this core's own copies (e.g. rgu_w_all, eng_wt0)
        self.shared = dict(shared or {})
        # engram rows: "host" (n-gram hashes + memmapped tables on the host, per-step upload) or "device" (the GK
        # hashes and looks up its world-sharded tables, engram_kernel; the host only builds the [128, 4] windows)
        self.engram_device = os.environ.get("DSV41_ENGRAM", "device") == "device"
        # packed step inputs (Hy4 item 10): the ~20 small per-step host inputs of the target (and of the drafter) go up
        # as ONE uint8 buffer each, the kernel reads typed views of it (default; DSV41_PACK=0: one upload an input)
        self.pack = os.environ.get("DSV41_PACK", "1") == "1"
        # single-call step (step_kernel: drafter + target in one GK call, verify rows built on the device): DSV41_FUSED=1
        self.fused = dspark and os.environ.get("DSV41_FUSED", "0") == "1"
        if self.fused:
            self.engram_device = True
        self._dk_next = None  # the next fused call's drafter inputs (this rank's slot), set at the commit
        # platform-sampler rows (top_k / top_p / min_p, Hy4's fallback): DSV41_EMIT_LOGITS=1 builds the GK with its
        # logit shard as an output; for slots admitted with such params rank 0 gathers their rows' full logits and
        # replaces their tokens with filter_sampler({slot: logits [8, V] fp32}) -> {slot: tokens [8]} before the
        # canonical broadcast (so the accept and every rank use them)
        self.emit_logits = os.environ.get("DSV41_EMIT_LOGITS", "1") == "1"
        self.filter_sampler = None
        # in-kernel top_k / top_p (head_sample; the target compiles with two more per-step inputs): DSV41_SAMPLE_FILTER=1
        self.sample_filter = os.environ.get("DSV41_SAMPLE_FILTER", "0") == "1"
        # DSV41_GK_SAMPLE=0: the greedy-only head (sampled requests are rejected at admission)
        self.sampling = os.environ.get("DSV41_GK_SAMPLE", "1") == "1"
        self._fn = self._dfn = None
        self._bufs, self._turn = {}, 0
        self.debug_log = []

    def _upload(self, name: str, v, turn=None):
        """Host value -> one of two fixed device buffers of this input (a fresh device tensor each step is a new IO
        address set, for each of which the runtime builds a DMA ring: Hy4's server died of that ~250 steps in)."""
        t = v if torch.is_tensor(v) else torch.from_numpy(np.ascontiguousarray(v))
        key = (name, tuple(t.shape), t.dtype)
        pair = self._bufs.get(key)
        if pair is None:
            pair = self._bufs[key] = [torch.empty(tuple(t.shape), dtype=t.dtype, device=self.dev) for _ in range(2)]
        if os.environ.get("DSV41_SINGLE_BUF") == "1":  # debug: one buffer an input (no turn alternation)
            turn = 0
        buf = pair[self._turn if turn is None else turn]
        buf.copy_(t)
        return buf

    def _step_names(self):
        st = [("eng_win" if n == "emb_rows" else n) for n in self.R.STEP] if self.engram_device else self.R.STEP
        if not self.sampling:  # the plain greedy head (no sampling inputs)
            return [n for n in st if not n.startswith("smp_")]
        return st + (["smp_topk", "smp_topp"] if self.sample_filter else [])

    def _weight_names(self):
        from .engram_dev import ENG_WEIGHTS
        w = self.R.WEIGHTS + (ENG_WEIGHTS if self.engram_device else [])
        if os.environ.get("DSV41_ATTN_FP8", "1") == "1":  # FP8 attention weights: + their column scales
            w = w + ["w1_s", "wq_b_s", "wo_a_s", "wo_b_s"]
            if os.environ.get("DSV41_ATTN_FP8_LAYERS"):  # debug bisect: the codes next to the bf16 weights
                w = w + ["w1_q", "wq_b_q", "wo_a_q", "wo_b_q"]
        return w if self.sampling else [n for n in w if not n.startswith("smp_")]

    def _step_template(self) -> dict:
        """The target's per-step host inputs with their fixed shapes / dtypes (packed layout)."""
        t = dict(self._slot_md(Slot()))
        t["x_shard"] = torch.zeros(2, H, dtype=torch.bfloat16)
        if self.engram_device:
            t["eng_win"] = np.zeros((NSLOT * ROWS, 4), np.int32)
        else:
            t["emb_rows"] = torch.zeros(2, 2, 6144, dtype=torch.bfloat16)
        t["carry_r2"] = np.zeros((3, 1, 1024), np.float32)
        if self.sampling:
            t.update(self._sample_inputs())
        return {n: t[n] for n in self._step_names()}

    def _dstep_template(self) -> dict:
        """The drafter's per-step host inputs (all but main_hidden, a device tensor)."""
        cm, sm = host.rope_rows(np.arange(ROWS), False)
        return {"dwin_slot": np.zeros((ROWS, 1), np.int32), "x_shard": torch.zeros(2, H, dtype=torch.bfloat16),
                "bwin_slot": np.zeros((ROWS, 1), np.int32), "bwin_mask": np.zeros((ROWS, 136), np.float32),
                "cos_m": cm, "sin_m": sm, "cos_b": cm, "sin_b": sm, "t_a": np.zeros((NSLOT, 1), np.int32)}

    def _packed(self, name, layout, vals: dict):
        """Upload vals as one packed uint8 buffer (layout from _pack_layout; shapes / dtypes must match)."""
        entries, total = layout
        buf = getattr(self, "_pk_" + name, None)
        if buf is None:
            buf = np.zeros((total,), np.uint8)
            setattr(self, "_pk_" + name, buf)
        for n, off, nb, shp, dt in entries:
            b, dt2, shp2 = _pack_bytes(vals[n])
            assert b.size == nb and dt2 == dt, (name, n, b.size, nb, dt2, dt)
            buf[off:off + nb] = b
        return self._upload(name, buf)

    def _sample_inputs(self) -> dict:
        """The target head's per-row sampling inputs for this step (identical on every rank): row j of slot si is
        the input token at position pos + j; greedy / idle rows: key 0, 1/T 1, noise sign 0 (exact argmax)."""
        keys = np.zeros((NSLOT, ROWS), np.int32)
        inv = np.ones((NSLOT, ROWS), np.float32)
        neg = np.zeros((NSLOT, ROWS), np.float32)
        for si, s in enumerate(self.slots):
            if s.active and s.temperature > 0.0:
                keys[si] = smp.row_keys(s.seed, s.pos + np.arange(ROWS))
                inv[si] = np.float32(1.0) / np.float32(s.temperature)
                neg[si] = -1.0
        out = {"smp_keys": keys.reshape(-1, 1), "smp_inv": inv.reshape(-1, 1), "smp_neg": neg.reshape(-1, 1)}
        if self.sample_filter:
            tk = np.full((NSLOT, ROWS), float(smp.POOL + 1), np.float32)  # POOL + 1: off
            tp = np.ones((NSLOT, ROWS), np.float32)
            for si, s in enumerate(self.slots):
                if s.active and s.temperature > 0.0:
                    tk[si] = float(s.top_k) if 0 < s.top_k <= smp.POOL else float(smp.POOL + 1)
                    tp[si] = float(s.top_p)
            out.update(smp_topk=tk.reshape(-1, 1), smp_topp=tp.reshape(-1, 1))
        return out

    def _preupload_md(self):
        """perf: the next step's position-only inputs (host.slot_step of this rank's slot), built and uploaded into the
        next turn's buffers while the drafter runs (they do not depend on the drafts)."""
        t0 = time.time()
        me = self.slots[self.slot_id]
        md = self._slot_md(me)
        t1 = time.time()
        nt = self._turn ^ 1
        self._pre_md = ((me.pos, me.active), {n: self._upload(n, v, nt) for n, v in md.items()})
        t2 = time.time()
        sk = self._sample_inputs()  # checked against the step's own values before use (admissions in between)
        self._pre_smp = (sk, {n: self._upload(n, v, nt) for n, v in sk.items()})
        self._pre_t = [round((t1 - t0) * 1e3, 2), round((t2 - t1) * 1e3, 2), round((time.time() - t2) * 1e3, 2)]

    @staticmethod
    def _slot_md(me: Slot) -> dict:
        """host.slot_step of a slot; an idle slot's rows write nothing (all cache slots OOB, skipped by the kernel's
        scatters), so a released slot keeps its caches for its session's next turn (admit with rows_from)."""
        md = host.slot_step(me.pos)
        if not me.active:
            for n in ("win_slot", "comp_slot_r2", "comp_slot_r1", "idxo_r2", "idxo_r1"):
                if n in md:
                    md[n] = np.full_like(md[n], OOB)
        return md

    # ---------------- build ----------------
    def load(self):
        from . import loaders as R  # weight / cache loaders and kernel argument lists
        if self.rank == 0 and os.environ.get("DSV41_PREFETCH_ENGRAM", "0") == "1":
            self.tables.prefetch_engram()  # perf: warm the engram tables' page cache (async readahead)
        st = R.load_static(self.rank, self.cap, 40)
        if _IDXK_FP8 and os.environ.get("DSV41_IDXW_DGE", "hw") == "hw":  # the FP8 idx writer's spare tile (OOB rows)
            host.IDX_SPARE_TILE.update({32: self.cap // 32, 16: self.cap // 2 // 16})
        if self.dspark:
            st.update(R.load_dspark(self.rank))
        if self.engram_device:
            from . import engram_dev
            st.update(engram_dev.gk_inputs(self.rank, tables=not all(f"eng_{x}{l}" in self.shared for x in ("wt", "st")
                                                                         for l in (0, 1))))
        if self.fused:  # this rank's vocab rows of the embedding (in-kernel verify-row embeddings)
            v0 = self.rank * 2020
            st["embed_shard"] = torch.from_numpy(np.ascontiguousarray(self.tables.embed[v0:v0 + 2020])).view(torch.bfloat16)
        self.resident = {k: (self.shared[k] if k in self.shared else v.contiguous().to(self.dev)) for k, v in st.items()}
        self.resident.update({k: v for k, v in self.shared.items() if k not in self.resident})
        self.R = R

    def compile(self):
        from sglang_neuron.backend.stack import wrap_nki
        from .loaders import make_shim
        R = self.R
        g = self.groups or R.groups()
        sc = dict(q_in_chip=self.q, num_layers=40, eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20, ep_size=RANKS,
                  tp_size=RANKS, top_k=6, routed_scaling_factor=1.5, swiglu_limit=10.0, vocab_size=129280)
        tsc = dict(sc, debug_sel=True) if os.environ.get("DSV41_DEBUG_SEL") else sc  # long-context selection dumps
        if os.environ.get("DSV41_DEBUG_ROUTE"):  # tests: every MoE layer's gathered affinities (routing study)
            tsc = dict(tsc, debug_route=True)
        if self.emit_logits:
            tsc = dict(tsc, emit_logits=True)
        if self.engram_device and os.environ.get("DSV41_ENG_CHECK"):
            tsc = dict(tsc, eng_debug=True)
        if os.environ.get("DSV41_TARGET_LOGITS"):  # tests: the head's logit shard (+ trace) as extra outputs
            tsc = dict(tsc, debug_trace=True)
        tnames = self._step_names() + self._weight_names() + R.CACHES
        tpack = None
        if self.pack and not self.fused:
            self._tpack = _pack_layout(self._step_template())
            tnames = ["step_pack"] + self._weight_names() + R.CACHES
            tpack = ("step_pack", self._tpack[0])
        k = wrap_nki(make_shim("dsv41gk.dsv41_gk:dsv41_decode_giga_kernel_trn2", tnames, tsc, g, pack=tpack),
                     alias_outputs_in_place=True)[2]
        if self.fused:
            fs = dict(tsc, d_top_k=3)
            fk = wrap_nki(make_shim("dsv41gk.step_kernel:dsv41_step_kernel", self._fused_names(), fs, g),
                          alias_outputs_in_place=True)[2]
            self._ffn = torch.compile(lambda *x: fk(*x), backend="neuron", fullgraph=True, dynamic=False)
            return
        self._fn = torch.compile(lambda *x: k(*x), backend="neuron", fullgraph=True, dynamic=False)
        if _XFER_FP8:  # FP8-KV Stage A admit conversion (kv_stage records -> the bf16 comp / idx caches)
            if _IDXK_FP8:
                raise ValueError("DSV41_XFER_FP8=1 (Stage A) converts into bf16 index-key caches: not with DSV41_KV_FP8=idx")
            ck = wrap_nki(make_shim("dsv41gk.kv_convert:kv_convert_all",
                                    ["kv_stage", "comp_r1", "comp_r2", "idxk_r1", "idxk_r2", "lohi"], dict(cap=self.cap),
                                    {}), alias_outputs_in_place=True)[2]
            self._conv = torch.compile(lambda *x: ck(*x), backend="neuron", fullgraph=True, dynamic=False)
            if "kv_stage" in self.resident:  # trace + load now (2.9 s measured), not on the first admit
                self._conv_warmup()
        if self.dspark:
            dsc = dict(sc, top_k=3)
            dsc.pop("num_layers")
            if os.environ.get("DSV41_DSPARK_TRACE"):
                dsc["debug_trace"] = True
            dnames, dpack = R.D_STEP + R.D_WEIGHTS + R.D_CACHES, None
            if self.pack:
                self._dpack = _pack_layout(self._dstep_template())
                dnames = ["main_hidden", "dstep_pack"] + R.D_WEIGHTS + R.D_CACHES
                dpack = ("dstep_pack", self._dpack[0])
            dk = wrap_nki(make_shim("dsv41gk.dspark:dsv41_dspark_kernel", dnames, dsc, g, pack=dpack),
                          alias_outputs_in_place=True)[2]
            self._dfn = torch.compile(lambda *x: dk(*x), backend="neuron", fullgraph=True, dynamic=False)

    # ---------------- slots ----------------
    def admit(self, slot: int, prompt_ids: list, handoff: dict | None, temperature: float = 0.0, rows_from: int = 0,
              top_p: float = 1.0, top_k: int = -1, min_p: float = 0.0, seed: int | None = None):
        """Activate a slot. handoff (host tensors) is written into this rank's caches when
        this rank serves the slot; without a handoff (tests) the prompt runs through the GK itself.
        rows_from (even): positions [0, rows_from) of the compressed KV / index keys are already in this slot's caches
        (the session's previous turn; idle slots write nothing) and are not copied; handoff["comp_*"/"idxk_*"] may then
        hold only the rows from rows_from (handoff["rows_from"] == rows_from) or all of them. The windows and the
        carry are always whole. dspark_win comes in the handoff's p % 136 ring and goes to the drafter's p % 128.
        Sampling (in the target GK's head, see sampling.py): temperature below sampling.GREEDY_TEMPERATURE (or
        top_k == 1) is greedy; otherwise Gumbel-max from softmax(logits / temperature) over the full vocabulary with
        noise keyed by (seed, position): ``seed`` is the request's int64 seed (SGLang sampling_seed, else e.g.
        sglang_neuron.sampling.request_seed of the request); None draws one from the slot and an admission counter.
        top_p < 1, 1 < top_k < vocab and min_p > 0 are not applied in the kernel: ValueError.
        Every rank must be given the same arguments."""
        if not 0 <= slot < self.active_slots:
            raise ValueError(f"admit: slot {slot} outside the {self.active_slots} active slots")
        platform = self.emit_logits and not smp.is_greedy(temperature, top_k) and (
            (top_p is not None and top_p < 1.0) or (top_k is not None and 1 < top_k < smp.TOP_K_ALL) or bool(min_p))
        if not platform:
            smp.validate(temperature, top_p, top_k, min_p, filter_pool=smp.POOL if self.sample_filter else 0)
        if not self.sampling and not smp.is_greedy(temperature, top_k):
            raise ValueError("this DSv41GKCore was built greedy-only (DSV41_GK_SAMPLE=0)")
        s = self.slots[slot]
        if s.active:  # a slot is released before it is re-admitted; anything else means two requests share it
            import logging
            self.bad_events = getattr(self, "bad_events", 0) + 1
            logging.getLogger(__name__).error(
                "DSv41 GK rank %d: BAD_EVENT %d admit into ACTIVE slot %d (pos %d, step %d, pending %d): two requests "
                "would share its caches", self.rank, self.bad_events, slot, s.pos, s.step, len(s.pending_prompt))
            if os.environ.get("DSV41_BAD_RAISE", "1") == "1":
                raise RuntimeError(f"DSv41 GK: admit into active slot {slot}")
        greedy = smp.is_greedy(temperature, top_k)
        s.active, s.temperature, s.step, s.drafts = True, (0.0 if greedy else float(temperature)), 0, []
        s.use_dev = False
        s.admit_n = getattr(self, "_admits", 0)
        s.platform = platform  # its rows' tokens come from filter_sampler on rank 0
        s.min_p = float(min_p or 0.0)
        if slot == self.slot_id:
            self._dk_next = None  # the fused drafter writes nothing of the slot's previous request
        self._admits = getattr(self, "_admits", 0) + 1
        s.seed = smp.fold_seed(seed if seed is not None else smp.default_seed((slot, self._admits)))
        s.top_k = -1 if (top_k is None or top_k <= 0 or top_k >= smp.TOP_K_ALL) else int(top_k)
        s.top_p = 1.0 if top_p is None else float(top_p)
        s.tail = [2, 2, 2] if handoff is None else ([2, 2, 2] + [int(x) for x in prompt_ids[-3:]])[-3:]
        if slot == self.slot_id and (not self.engram_device or os.environ.get("DSV41_ENG_CHECK")):  # one n-gram history a rank (its slot's), kept across requests: positions are rewritten
            if getattr(self, "_hasher", None) is None:
                self._hasher = host.SlotHash(self.ctx)
            s.hasher = self._hasher
        else:
            s.hasher = None
        if handoff is None:
            s.pos, s.last, s.carry = 0, prompt_ids[0], np.zeros((3, 1, 1024), np.float32)
            s.pending_prompt = list(prompt_ids)
            return
        P = len(prompt_ids)
        s.pos, s.last, s.pending_prompt = P, int(handoff["first_token"]), []
        s.carry = np.asarray(handoff["carry_r2"], dtype=np.float32).reshape(3, 1, 1024)
        if slot == self.slot_id:
            r = self.resident
            a = int(rows_from) & ~1
            h0 = int(handoff.get("rows_from", 0) or 0)  # the first row the handoff's comp / idxk regions hold
            if not h0 <= a <= P:
                raise ValueError(f"admit: rows_from {a} with a handoff from row {h0} of {P}")

            def part(t, lo, n):  # handoff rows [lo, n) of a region that starts at h0 (or h0 // 2)
                base = h0 // 2 if n != P else h0
                return torch.as_tensor(t)[..., lo - base:n - base, :] if t.dim() == 3 else torch.as_tensor(t)[lo - base:n - base]

            # host tensors copied straight into the device views: a .to(device) temporary per admission (its size
            # varies with P) cost 1-2.5 s a region in the allocator once the caches filled the HBM
            tt = [time.time()]
            if handoff.get("landed"):
                # the PD device push (dsv41serve.xfer_device) already wrote this rank's caches: rows [a, P) of the
                # compressed KV / index keys, the window ring and the drafter's p % 128 ring; only the host state here
                # (FP8-KV Stage A: the comp / idx rows came as FP8 records into kv_stage: converted here, exact)
                if bool(handoff.get("fp8")) != _XFER_FP8:
                    raise ValueError(f"admit: hand-off kv_fmt {'fp8' if handoff.get('fp8') else 'bf16'} but this decode "
                                     f"runs DSV41_XFER_FP8={int(_XFER_FP8)}")
                if _XFER_FP8:
                    self._convert_stage(a, P)
                if s.hasher is not None:
                    s.hasher.hashes(prompt_ids[a:], a) if a else s.hasher.hashes(prompt_ids, 0)
                self._dump_due = f"landed_rf{a}"
                self.admit_timing = [0.0, 0.0, 0.0, 0.0, round((time.time() - tt[0]) * 1e3, 1)]
                return
            r["win_cache"].copy_(torch.as_tensor(handoff["win"]).to(torch.bfloat16))
            tt.append(time.time())
            if _XFER_FP8:  # tests: the hand-off's comp / idx rows as Stage A records into kv_stage, then the conversion
                self._stage_put_host(handoff, part, a, P)
                self._convert_stage(a, P)
                tt += [time.time()] * 2
                if self.dspark:
                    dw = torch.as_tensor(handoff["dspark_win"])
                    n = min(P, 128)
                    pos = torch.arange(P - n, P)
                    ring = torch.zeros_like(r["dwin_cache"], device="cpu")
                    ring[:, pos % 128] = dw[:, pos % 136].to(ring.dtype)
                    r["dwin_cache"].copy_(ring)
                tt.append(time.time())
                if s.hasher is not None:
                    s.hasher.hashes(prompt_ids[a:], a) if a else s.hasher.hashes(prompt_ids, 0)
                tt.append(time.time())
                self.admit_timing = [round((y - x) * 1e3, 1) for x, y in zip(tt, tt[1:])]
                self._dump_due = f"hc8_rf{a}"
                return
            if a // 2 < P // 2:
                # one contiguous row range a source layer: a strided [3, rows] view's copy is a 2.3 s read-modify-write
                # of the whole 1M-row cache on the device
                c2, k2 = part(handoff["comp_r2"], a // 2, P // 2), part(handoff["idxk_r2"], a // 2, P // 2)
                for j in range(c2.shape[0]):
                    r["comp_r2"][j, a // 2: P // 2].copy_(c2[j])
                    if _IDXK_FP8:  # FP8 index-key records (contract v1): host-encoded, boundary blocks patched
                        kvrec.idx_put(r["idxk_r2"][j], k2[j], a // 2, 16)
                    else:
                        r["idxk_r2"][j, a // 2: P // 2].copy_(k2[j])
            tt.append(time.time())
            r["comp_r1"][a:P].copy_(part(handoff["comp_r1"], a, P))
            if _IDXK_FP8:
                kvrec.idx_put(r["idxk_r1"], part(handoff["idxk_r1"], a, P), a, 32)
            else:
                r["idxk_r1"][a:P].copy_(part(handoff["idxk_r1"], a, P))
            tt.append(time.time())
            if self.dspark:
                dw = torch.as_tensor(handoff["dspark_win"])
                n = min(P, 128)
                pos = torch.arange(P - n, P)
                ring = torch.zeros_like(r["dwin_cache"], device="cpu")
                ring[:, pos % 128] = dw[:, pos % 136].to(ring.dtype)
                r["dwin_cache"].copy_(ring)
            tt.append(time.time())
            # the n-gram history: positions < a still hold this slot's previous tokens (its session's last turn)
            if s.hasher is None:
                pass
            elif a:
                s.hasher.hashes(prompt_ids[a:], a)
            else:
                s.hasher.hashes(prompt_ids, 0)
            tt.append(time.time())
            self.admit_timing = [round((y - x) * 1e3, 1) for x, y in zip(tt, tt[1:])]  # win, r2, r1, dwin, hash ms
            self._dump_due = f"hc_rf{a}"

    # ---------------- single-call step (DSV41_FUSED=1) ----------------
    _DK = ("dwin_slot", "x_shard", "bwin_slot", "bwin_mask", "cos_m", "sin_m", "cos_b", "sin_b", "t_a")

    def _fused_names(self):
        R = self.R
        st = [n for n in self._step_names() if n not in ("x_shard", "eng_win")] + ["row_host_ids", "row_didx",
                                                                                      "row_tails"]
        st += ["dk_" + n for n in self._DK]
        w = self._weight_names() + ["embed_shard"]
        for n in R.D_WEIGHTS:
            n2 = "d" + n if n in R.D_MOE else n
            if n2 not in w:
                w.append(n2)
        return st + w + R.CACHES + R.D_CACHES

    def _dk_inputs(self, me: Slot, hold) -> dict:
        """The drafter inputs of the call after the one just committed (runtime _draft's values), this rank's slot."""
        kept = me.kept
        p_rows0 = me.pos - kept
        s0 = me.pos - 1
        posr = np.arange(p_rows0, p_rows0 + ROWS)
        dslot = np.where(np.arange(ROWS) < kept, posr % 128, OOB).astype(np.int32).reshape(ROWS, 1)
        if self.slot_id in hold or not me.active:
            dslot[:] = OOB
        brows = [me.last] + [NOISE] * 4 + [me.last] * 3
        held = np.array([s0 - ((s0 - j) % 128) for j in range(128)])
        vis = np.concatenate([held >= 0, np.array([True] * 5 + [False] * 3)])
        bmask = np.tile(np.where(vis, 0.0, -1e30).astype(np.float32), (ROWS, 1))
        cm, sm = host.rope_rows(posr, False)
        cb, sb_ = host.rope_rows(np.arange(s0 + 1, s0 + 1 + ROWS), False)
        own = slice(2 * self.q, 2 * self.q + 2)
        return {"dwin_slot": dslot, "x_shard": torch.from_numpy(self.tables.embed_rows(brows[own]).copy()).view(torch.bfloat16),
                "bwin_slot": np.where(np.arange(ROWS) < 5, 128 + np.arange(ROWS), OOB).astype(np.int32).reshape(ROWS, 1),
                "bwin_mask": bmask, "cos_m": cm, "sin_m": sm, "cos_b": cb, "sin_b": sb_}

    def _dk_idle(self) -> dict:
        """Drafter inputs that write nothing (no committed rows: every window slot OOB)."""
        me = Slot()
        me.pos, me.kept, me.last = 1, 1, 0
        d = self._dk_inputs(me, frozenset([self.slot_id]))
        return d

    # ---------------- FP8-KV Stage A: records in kv_stage -> the bf16 caches ----------------
    def _stage_view(self, name):
        from .kvstage import stage_layout
        off, ib, items = stage_layout(self.cap)[name]
        return self.resident["kv_stage"][off:off + ib * items]

    def _stage_put_host(self, handoff, part, a, P):
        """tests (host-copy admit under DSV41_XFER_FP8): write the hand-off's rows [a, P) as contract-v1.1 records
        into kv_stage where the PD push would (whole idx tiles; the tile holding P padded with zero keys)."""
        def rows_put(name, rows, lo):  # 64K-row chunks (host memory: 64 ranks encode at once)
            v = self._stage_view(name)
            rows = torch.as_tensor(rows)
            for i in range(0, rows.shape[0], 65536):
                b = torch.from_numpy(kvrec.comp_records(rows[i:i + 65536]))
                v[(lo + i) * 576:(lo + i + b.shape[0]) * 576].copy_(b.reshape(-1))

        def idx_put(name, keys, lo, kb):
            v = self._stage_view(name)
            k = torch.as_tensor(keys).float()
            n = k.shape[0]
            pad = (-(lo + n)) % kb
            if pad:
                k = torch.cat([k, torch.zeros(pad, k.shape[1])])
            t0 = lo // kb
            for i in range(0, k.shape[0], 65536):  # 65536 = a multiple of kb
                t = torch.from_numpy(kvrec.idx_pair_tiles(k[i:i + 65536].to(torch.bfloat16), kb))
                tb = t0 + i // kb
                v[tb * 132 * kb:(tb + t.shape[0]) * 132 * kb].copy_(t.reshape(-1))

        rows_put("cmp1", part(handoff["comp_r1"], a, P), a)
        idx_put("idx1", part(handoff["idxk_r1"], a, P), a, 32)
        if a // 2 < P // 2:
            c2, k2 = part(handoff["comp_r2"], a // 2, P // 2), part(handoff["idxk_r2"], a // 2, P // 2)
            for j in range(c2.shape[0]):
                rows_put(f"cmp2_{j}", c2[j], a // 2)
                idx_put(f"idx2_{j}", k2[j], a // 2, 16)

    def _conv_warmup(self):
        """The conversion kernel's first call traces + loads it: an empty range (writes nothing)."""
        r = self.resident
        t0 = time.time()
        z = self._upload("conv_lohi", np.zeros((1, 4), np.int32), turn=0)
        self._conv(r["kv_stage"], r["comp_r1"], r["comp_r2"], r["idxk_r1"], r["idxk_r2"], z)
        torch.neuron.synchronize()
        self._conv_warm, self.conv_load_ms = True, round((time.time() - t0) * 1e3, 1)

    def _convert_stage(self, a, P):
        """kv_stage records of rows [a, P) -> the resident bf16 comp / idx caches on the device (dsv41gk.kv_convert:
        one NKI call, runtime loops: exact, e4m3fn codes x scales of the checkpoint's fake-quant grids). Comp rows < a
        (reused) are never touched; idx keys from the tile holding a (whole pushed tiles)."""
        r = self.resident
        if not getattr(self, "_conv_warm", False):
            self._conv_warmup()
        t0 = time.time()
        lohi = self._upload("conv_lohi", np.array([[a, P, a // 2, P // 2]], np.int32), turn=0)
        self._conv(r["kv_stage"], r["comp_r1"], r["comp_r2"], r["idxk_r1"], r["idxk_r2"], lohi)
        if os.environ.get("DSV41_STAGE_SYNC", "1") == "1":  # stage_ms = the device conversion (else enqueue only)
            torch.neuron.synchronize()
        self.stage_ms = round((time.time() - t0) * 1e3, 1)

    @staticmethod
    def _idx_rows(cache, n, r2):
        """The first n index-key rows as bf16 (FP8 records decoded; bf16 caches as they are) - dumps / oracles."""
        if not _IDXK_FP8:
            return (cache[:, :n] if r2 else cache[:n]).cpu()
        kb = 16 if r2 else 32
        nb = -(-n // kb)
        pair = cache.dtype == torch.bfloat16
        unb = kvrec.idx_pair_untiles if pair else kvrec.idx_unblocks
        rd = (lambda t: t.cpu().view(torch.uint8).numpy()) if pair else (lambda t: t.cpu().numpy())
        if r2:
            return torch.stack([torch.from_numpy(unb(rd(cache[j, :nb]))[:n]).to(torch.bfloat16)
                                for j in range(cache.shape[0])])
        return torch.from_numpy(unb(rd(cache[:nb]))[:n]).to(torch.bfloat16)

    def _dump_slot_due(self):
        """Pushed-rows oracle (DSV41_DUMP_SLOT=dir): this rank's slot caches for rows [0, P) at the slot's first decode
        call (after a PD landed admission, or after the GK's own prompt path finished and its drafter ran): window
        rings (all layers), compressed KV / index keys of both ratios, the drafter window ring and the carry. Compare a
        landed dump with the prompt-path dump of the same prompt (tests/oracle_cmp.py)."""
        tag = getattr(self, "_dump_due", None)
        d = os.environ.get("DSV41_DUMP_SLOT")
        if not tag or not d:
            return
        self._dump_due = None
        me = self.slots[self.slot_id]
        if not me.active:
            return
        P = int(me.pos)
        r = self.resident
        os.makedirs(d, exist_ok=True)
        out = {"P": P, "tag": tag, "win": r["win_cache"].cpu(), "comp_r2": r["comp_r2"][:, :P // 2].cpu(),
               "comp_r1": r["comp_r1"][:P].cpu(), "idxk_r2": self._idx_rows(r["idxk_r2"], P // 2, True),
               "idxk_r1": self._idx_rows(r["idxk_r1"], P, False), "carry": torch.from_numpy(np.asarray(me.carry).copy()), "last": me.last}
        if "dwin_cache" in r:
            out["dwin"] = r["dwin_cache"].cpu()
        if os.environ.get("DSV41_DUMP_SLOT_HASH") == "1":  # tests: sha256 a tensor (bitwise compare of big caches)
            import hashlib
            out = {k: (hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                       if torch.is_tensor(v) else v) for k, v in out.items()}
        torch.save(out, f"{d}/slot{self.slot_id}_r{self.rank}_{tag}_P{P}.pt")

    def _mark(self, what):
        """perf / debug: this rank's progress marks (DSV41_RANK_TIMING dir, one line a mark, flushed)."""
        rt = os.environ.get("DSV41_RANK_TIMING")
        if not rt:
            return
        if getattr(self, "_mk_f", None) is None:
            os.makedirs(rt, exist_ok=True)
            self._mk_f = open(f"{rt}/marks_r{self.rank}.txt", "a")
        self._mk_f.write(f"{time.time():.4f} {what}\n")
        self._mk_f.flush()

    def _step_fused(self, hold=()):
        hold = frozenset(hold)
        self._mark(f"step_start {getattr(self, '_syn_calls', 0)}")
        T = [time.time()]
        me = self.slots[self.slot_id]
        md = self._slot_md(me)
        T.append(time.time())
        host_ids = np.zeros((NSLOT, ROWS), np.float32)
        didx = np.full((NSLOT, ROWS), -1, np.int32)
        for si, s in enumerate(self.slots):
            if not s.active:
                host_ids[si] = 2
                continue
            if s.use_dev:
                host_ids[si, 0] = s.last
                didx[si, 1:] = np.minimum(np.arange(ROWS - 1), 4)
            else:
                host_ids[si] = self._rows(s)[0]
        tails = np.array([s.tail for s in self.slots], np.int32)
        stp = dict(md)
        stp.update(row_host_ids=host_ids.reshape(-1, 1), row_didx=didx.reshape(-1, 1), row_tails=tails,
                   carry_r2=me.carry)
        stp.update(self._sample_inputs())
        dk = self._dk_next if self._dk_next is not None else self._dk_idle()
        dk = dict(dk, t_a=np.array([[s.last if s.active else 0] for s in self.slots], np.int32))
        stp.update({"dk_" + n: v for n, v in dk.items()})
        self._turn ^= 1
        names = self._fused_names()
        nst = len([n for n in names if n not in self.resident])
        ins = [self._upload(n, stp[n]) for n in names[:nst]]
        ins += [self.resident[n] for n in names[nst:]]
        T.append(time.time())
        self._dump_slot_due()
        self._mark("call")
        outs = self._ffn(*ins)
        self._mark("call_returned")
        outs = self._take_gather_bad(outs, fused=True)
        outs = self._take_idx_flags(outs, fused=True)
        self.last_outs = outs
        # ONE canonical broadcast for tokens + drafts: rank 0 rewrites the shared buffer at its next call, and without a
        # kernel call between two broadcasts (two-call: the drafter launch) a slow reader missed the first one and
        # waited forever (the fused step-2 "hang": 1-18 ranks stuck after a successful execution)
        tk = self._platform_tokens(outs, outs[0].cpu().view(NSLOT, ROWS).to(torch.int64).numpy())
        dr0 = outs[-2].cpu().numpy().astype(np.int64)
        both = self._canonical(np.concatenate([tk.reshape(-1), dr0.reshape(-1)]), "tokens+drafts",
                               ignore=self._platform_rows())
        toks_all = both[:tk.size].reshape(tk.shape)
        self._check_tokens(toks_all, "tokens")
        self._check_tokens(both[tk.size:].reshape(dr0.shape), "drafts")
        self._mark("tokens")
        dr = both[tk.size:].reshape(dr0.shape)
        state = outs[1].cpu().numpy()
        self._check_finite(state, "state")
        if os.environ.get("DSV41_NAN_CHECK", "0") == "1":
            self._check_finite(outs[2].cpu(), "main_hidden")
        self._mark("drafts_state")
        T.append(time.time())
        committed = {}
        self._syn_calls = getattr(self, "_syn_calls", 0) + 1
        for si, s in enumerate(self.slots):
            if s.active and s.use_dev:
                # the drafts this call's rows used (also for a held slot: it re-runs exactly these rows next call, as
                # the two-call path keeps the drafts it drafted before the hold; earlier a held slot fell back to
                # the previous call's drafts - stale for its position, lower acceptance than two-call)
                s.drafts = [int(x) for x in dr[si]]
            if not s.active or si in hold:
                continue
            srows, sk, spre = self._rows(s)
            t = toks_all[si]
            if spre:
                s.pending_prompt = s.pending_prompt[sk:]
                kept = sk
                s.pos += sk
                if not s.pending_prompt:
                    s.last = int(t[sk - 1])
                    committed[si] = [s.last]
                    if si == self.slot_id:
                        self._dump_due = "prompt"
                else:
                    s.last = s.pending_prompt[0]
            else:
                nd = sk - 1
                if self.synthetic_al > 0 and nd:
                    a = synthetic_accept(self.synthetic_al, self._syn_calls, si, nd)
                else:
                    a = 0
                    while a < nd and srows[1 + a] == int(t[a]):
                        a += 1
                new = [int(x) for x in srows[1:1 + a]] + [int(t[a])]
                if os.environ.get("DSV41_DEBUG_DRAFTS"):
                    self.debug_log.append((si, s.pos, list(srows[1:sk]), [int(x) for x in t[:sk]], a))
                committed[si] = new
                kept = a + 1
                s.pos += kept
                s.last = new[-1]
            if si == self.slot_id:
                s.carry = state[:, kept - 1:kept, :].copy()
            s.tail = (s.tail + [int(x) for x in srows[:kept]])[-3:]
            s.kept = kept
            s.step += 1
        # the next call: the drafter writes this call's committed rows (own slot) and drafts every slot; a slot uses
        # the device drafts if it would have taken the two-call drafter's (active, out of its prompt, not held)
        for si, s in enumerate(self.slots):
            if si in hold:
                s.use_dev = False  # its rows stay [last] + its old drafts (host ids), as the two-call path
                continue
            s.use_dev = s.active and not s.pending_prompt
            if s.use_dev and si not in committed:
                s.use_dev = False
        self._dk_next = self._dk_inputs(me, hold)
        T.append(time.time())
        self.timing = [round((b - a) * 1e3, 1) for a, b in zip(T, T[1:])]  # md, host rows+upload, call+readback, book
        self._mark("step_end")
        return committed

    def step_plan(self, plan: dict | None = None) -> StepOut:
        """The serving runtime's step: plan {"hold": slots that run their rows but commit nothing}; admissions and
        releases go through admit / release before the call. One GK call a step under DSV41_FUSED=1."""
        com = self.step((plan or {}).get("hold", ()))
        return StepOut(tokens=com, accept={s: len(t) - 1 for s, t in com.items()}, timing=list(self.timing))

    def release(self, slot: int):
        self.slots[slot] = Slot()
        if slot == self.slot_id:
            # fused: the next call's drafter inputs were built at the last commit, for the request being released; an
            # idle slot's drafter must write nothing (two-call decides at draft time: OOB for an inactive slot) - its
            # draft window may already be receiving the next request's PD push
            self._dk_next = None

    # ---------------- one step ----------------
    def _rows(self, s: Slot):
        if getattr(s, "pending_prompt", None):
            rows = s.pending_prompt[:ROWS]
            return rows + [rows[-1]] * (ROWS - len(rows)), len(rows), True
        rows = [s.last] + list(s.drafts)
        k = len(rows)
        return rows + [rows[-1]] * (ROWS - k), k, False

    def step(self, hold=()):
        """One target (+ drafter) call for every slot. Returns {slot: committed token list}.

        Slots in ``hold`` run their rows but commit nothing (no tokens, no state change: the same rows run again at the
        next step, rewriting the same KV positions); a server holds its decoding slots while new prompts run through
        the GK, so that no slot commits more tokens in one scheduler step than its verify width."""
        from . import nrt_prof as _nrt_prof  # DSV41_PROF_DIR: an in-process device profile window of chosen steps
        self._prof_steps = getattr(self, "_prof_steps", 0) + 1
        _nrt_prof.window(self._prof_steps, sum(1 for s in self.slots if s.active), self.rank)
        if self.fused:
            return self._step_fused(hold)
        hold = frozenset(hold)
        T = [time.time()]
        me = self.slots[self.slot_id]
        rows, k, prefilling = self._rows(me)
        pre = getattr(self, "_pre_md", None)
        self._pre_md = None
        if pre is not None and pre[0] != (me.pos, me.active):
            pre = None
        md = pre[1] if pre is not None else self._slot_md(me)
        T.append(time.time())
        own = slice(2 * self.q, 2 * self.q + 2)
        if self.engram_device:  # every slot's 8 row windows (every rank looks up all 128 rows of its table shard)
            from .engram_dev import windows_of_rows
            emb = None
            win = windows_of_rows([self._rows(s)[0] if s.active else None for s in self.slots],
                                  [s.tail for s in self.slots])
        elif me.hasher is not None:
            hs = me.hasher.hashes(rows, me.pos)
            emb = np.stack([self.tables.engram_rows(e, hs[own, e]) for e in range(2)])
        else:
            emb = np.zeros((2, 2, 6144), np.uint16)
        T.append(time.time())
        stp = dict(md)
        stp["x_shard"] = torch.from_numpy(self.tables.embed_rows(rows[own]).copy()).view(torch.bfloat16)
        if self.engram_device:
            stp["eng_win"] = win
        else:
            stp["emb_rows"] = torch.from_numpy(emb.copy()).view(torch.bfloat16)
        stp["carry_r2"] = me.carry
        sk = self._sample_inputs()
        presk = getattr(self, "_pre_smp", None)
        self._pre_smp = None
        self._turn ^= 1
        if presk is not None and all(np.array_equal(presk[0][n], sk[n]) for n in sk):
            stp.update(presk[1])  # uploaded during the drafter (same values)
            pre_names = set(presk[1])
        else:
            stp.update(sk)
            pre_names = set()
        if self.pack:  # one H2D copy for all the step inputs (the pre-uploads are not used)
            vals = dict(md if pre is None else self._slot_md(me))
            vals.update({n: v for n, v in stp.items() if n not in md})
            vals.update(sk)
            ins = [self._packed("step_pack", self._tpack, vals)]
        else:
            ins = [stp[n] if ((pre is not None and n in pre[1]) or n in pre_names) else self._upload(n, stp[n])
                   for n in self._step_names()]
        ins += [self.resident[n] for n in self._weight_names() + self.R.CACHES]
        T.append(time.time())
        self._fence("target")
        self._dump_slot_due()
        if os.environ.get("DSV41_HOST_ALIGN") == "1":  # experiment: align the 64 ranks' target launches (gloo barrier)
            import torch.distributed as _dist
            if _dist.is_initialized():
                _ta = time.time()
                _dist.barrier()
                self.align_ms = round((time.time() - _ta) * 1e3, 2)
        self._mark("target_submit")
        outs = self._fn(*ins)
        self._mark("target_returned")
        outs = self._take_gather_bad(outs, fused=False)
        outs = self._take_idx_flags(outs, fused=False)
        outs = self._take_route(outs)
        dtr = os.environ.get("DSV41_DUMP_TRACE")  # debug: the per-layer trace (DSV41_TARGET_LOGITS) of the first calls
        if dtr and str(self.rank) in os.environ.get("DSV41_DUMP_TRACE_RANKS", "0").split(","):
            self._trace_n = getattr(self, "_trace_n", 0) + 1
            calls = os.environ.get("DSV41_DUMP_TRACE_CALLS", "1,2,3").split(",")
            if str(self._trace_n) in calls:
                os.makedirs(dtr, exist_ok=True)
                d = {"call": self._trace_n, "logits": outs[-2].cpu()}
                if str(self.rank) in os.environ.get("DSV41_DUMP_TRACE_TRACE_RANKS", os.environ.get("DSV41_DUMP_TRACE_RANKS", "0")).split(","):
                    d["trace"] = outs[-1].cpu()
                torch.save(d, f"{dtr}/trace_r{self.rank}_c{self._trace_n}.pt")
        self.last_outs = outs  # tests (DSV41_TARGET_LOGITS: outs[-2] = this rank's [128, V_s] fp32 logit shard)
        self._fine = [time.time()]  # perf instrumentation: target dispatch returned
        self._pre_d = None
        if self.dspark and os.environ.get("DSV41_PREDRAFT", "1") == "1" and not self.pack:
            # perf: the drafter inputs that do not depend on the accept (row positions' rope, block slots), built and
            # uploaded while the target runs
            p0 = me.pos
            cm, sm = host.rope_rows(np.arange(p0, p0 + ROWS), False)
            bws = np.where(np.arange(ROWS) < 5, 128 + np.arange(ROWS), OOB).astype(np.int32).reshape(ROWS, 1)
            self._pre_d = (p0, {"cos_m": self._upload("d_cos_m", cm), "sin_m": self._upload("d_sin_m", sm),
                                "bwin_slot": self._upload("d_bwin_slot", bws)})
        toks_all = self._canonical(self._platform_tokens(outs, outs[0].cpu().view(NSLOT, ROWS).to(torch.int64).numpy()),
                                   "tokens", ignore=self._platform_rows())
        self._check_tokens(toks_all, "tokens")
        # perf: the compressor state is only needed for the NEXT target call's carry: read back after the drafter
        # launch (overlapping its device time) unless DSV41_LATE_STATE=0
        late = self.dspark and os.environ.get("DSV41_LATE_STATE", "0") == "1"
        state = None if late else outs[1].cpu().numpy()
        if state is not None:
            self._check_finite(state, "state")
        if os.environ.get("DSV41_NAN_CHECK", "0") == "1":
            self._check_finite(outs[2].cpu(), "main_hidden")
        self._carry_pending = None
        T.append(time.time())
        if self.engram_device and os.environ.get("DSV41_ENG_CHECK") and me.hasher is not None and me.step < 4:
            self._eng_check(outs, me, rows, win)
        self._dump_sel(outs, me, rows)
        committed = {}
        self._syn_calls = getattr(self, "_syn_calls", 0) + 1  # Hy4's synthetic-AL draw counter (one a step)
        for si, s in enumerate(self.slots):
            if not s.active or si in hold:
                continue
            srows, sk, spre = self._rows(s)
            t = toks_all[si]
            if spre:
                s.pending_prompt = s.pending_prompt[sk:]
                kept = sk
                s.pos += sk
                if not s.pending_prompt:
                    s.last = int(t[sk - 1])
                    committed[si] = [s.last]
                    if si == self.slot_id:
                        self._dump_due = "prompt"
                    lp = os.environ.get("DSV41_LOGIT_PROBE")
                    if lp:  # tests: this rank's vocab shard of the logits after the whole prompt (needs TARGET_LOGITS)
                        os.makedirs(lp, exist_ok=True)
                        torch.save({"slot": si, "P": s.pos, "row": 8 * si + sk - 1, "vbase": self.rank * 2020,
                                    "logits": outs[-2][8 * si + sk - 1].cpu().clone(), "token": s.last,
                                    "admit": getattr(s, "admit_n", 0)},
                                   f"{lp}/s{si}_a{getattr(s, 'admit_n', 0)}_r{self.rank}.pt")
                else:
                    s.last = s.pending_prompt[0]
            else:
                nd = sk - 1
                if self.synthetic_al > 0 and nd:
                    a = synthetic_accept(self.synthetic_al, self._syn_calls, si, nd)
                else:
                    a = 0
                    while a < nd and srows[1 + a] == int(t[a]):
                        a += 1
                new = [int(x) for x in srows[1:1 + a]] + [int(t[a])]
                if os.environ.get("DSV41_DEBUG_DRAFTS"):
                    self.debug_log.append((si, s.pos, list(srows[1:sk]), [int(x) for x in t[:sk]], a))
                committed[si] = new
                kept = a + 1
                s.pos += kept
                s.last = new[-1]
            if si == self.slot_id:
                if late:
                    self._carry_pending = (outs[1], kept)
                else:
                    s.carry = state[:, kept - 1:kept, :].copy()
            s.tail = (s.tail + [int(x) for x in srows[:kept]])[-3:]
            s.kept = kept
            s.step += 1
        T.append(time.time())
        dd = os.environ.get("DSV41_DUMP_MH")
        if dd:  # debug: this rank's main_hidden rows (own 2 rows) and their positions
            os.makedirs(dd, exist_ok=True)
            torch.save({"mh": outs[2].cpu(), "pos0": me.pos - me.kept, "q": self.q, "rows": rows},
                       f"{dd}/mh_r{self.rank}_s{me.step}.pt")
        if self.dspark:
            self._draft(outs[2], me, hold)
        T.append(time.time())
        self.timing = [round((b - a) * 1e3, 1) for a, b in zip(T, T[1:])]  # md, hash+engram, upload, target, book, draft
        if os.environ.get("DSV41_FINE_TIMING") and len(self._fine) == 5:
            f = self._fine  # target dispatch, drafter dispatch, drafter readback wait (ms)
            # target dispatch, drafter host prep, drafter dispatch, preupload+carry, drafts readback wait (ms)
            self.timing += [round((f[0] - T[3]) * 1e3, 2), round((f[1] - T[5]) * 1e3, 2), round((f[2] - f[1]) * 1e3, 2),
                            round((f[3] - f[2]) * 1e3, 2), round((f[4] - f[3]) * 1e3, 2)]
        rt = os.environ.get("DSV41_RANK_TIMING")  # perf: every rank's step split, one json line a step
        if rt:
            if getattr(self, "_rt_f", None) is None:
                os.makedirs(rt, exist_ok=True)
                self._rt_f = open(f"{rt}/r{self.rank}.jsonl", "a")
            self._rt_f.write(json.dumps({"step": me.step, "t": T[0], "timing": self.timing,
                                         "pre": getattr(self, "_pre_t", None),
                                         "fence_s": round(getattr(self, "_fence_s", 0.0), 4),
                                         "fence_n": getattr(self, "_fence_n", 0)}) + "\n")
            self._rt_f.flush()
        return committed

    def _eng_check(self, outs, me, rows, win):
        """DSV41_ENG_CHECK: the device engram rows / ids of this rank's 2 rows vs the host's (SlotHash + tables)."""
        import logging
        emb_d, ids_d = outs[-2].cpu(), outs[-1].cpu()  # [2 l, 2 t, 6144] bf16, [128, 2, 24] int32
        hs = me.hasher.hashes(rows, me.pos)  # [8, 2, 24]
        own = slice(2 * self.q, 2 * self.q + 2)
        emb_h = torch.from_numpy(np.stack([self.tables.engram_rows(e, hs[own, e]) for e in range(2)]).copy()).view(torch.bfloat16)
        g0 = 8 * self.slot_id
        idd = ids_d[g0:g0 + 8].numpy()
        bad_ids = int((idd != hs).sum())
        bad_emb = int((emb_d.view(torch.int16) != emb_h.view(torch.int16)).sum())
        nan = int(torch.isnan(emb_d.float()).sum())
        dd = os.environ.get("DSV41_ENG_CHECK_DIR")
        if dd and bad_emb:
            os.makedirs(dd, exist_ok=True)
            torch.save({"emb_d": emb_d, "emb_h": emb_h, "hs": hs, "own": (2 * self.q, 2 * self.q + 2), "win": win,
                        "ids_d": ids_d}, f"{dd}/r{self.rank}_s{me.step}.pt")
        logging.getLogger(__name__).warning(
            "ENG_CHECK rank %d step %d pos %d: ids bad %d/384 emb bad %d/24576 nan %d win %s ids0 %s host %s",
            self.rank, me.step, me.pos, bad_ids, bad_emb, nan, win[g0:g0 + 2].tolist(), idd[0, 0, :3].tolist(),
            hs[0, 0, :3].tolist())

    def _platform_tokens(self, outs, toks):
        """Rank 0 (after the platform sampler) holds the tokens of platform-sampled slots; every rank joins the logit
        gather when any active slot is platform-sampled (the same decision on every rank: admissions are global)."""
        slots = [si for si, s in enumerate(self.slots) if s.active and getattr(s, "platform", False)]
        if not slots or not self.emit_logits:
            return toks
        dist, grp = self._bc_group()
        rows = np.concatenate([np.arange(8 * si, 8 * si + 8) for si in slots])
        shard = outs[8].cpu()[torch.from_numpy(rows)].contiguous()  # [n, V_s] fp32, this rank's vocab columns
        parts = [torch.empty_like(shard) for _ in range(dist.get_world_size(group=grp))] if self.rank == 0 else None
        dist.gather(shard, parts, dst=0, group=grp)
        if self.rank != 0:
            return toks
        full = torch.cat(parts, dim=1)  # rank r holds columns r * V_s ..
        logits = {si: full[8 * j:8 * j + 8] for j, si in enumerate(slots)}
        if self.filter_sampler is None:
            raise RuntimeError("platform-sampled slots but no filter_sampler set")
        toks = toks.copy()
        for si, t in self.filter_sampler(logits).items():
            toks[si] = np.asarray(t, dtype=np.int64).reshape(ROWS)
        return toks

    def _bc_group(self):
        import torch.distributed as dist
        try:  # inside SGLang: the TP group's gloo group (all 64 decode ranks)
            from sglang.srt.distributed import parallel_state as sgl_ps
            return dist, sgl_ps.get_tp_group().cpu_group
        except Exception:  # noqa: BLE001 - standalone tests: the default (gloo) world group
            return dist, None

    def _fence(self, nxt: str):
        """Program-switch fence (Hy4 program_fence.wrap_compiled, DSV41_FENCE=1): before submitting a different NEFF
        than the last one (two-call: target <-> drafter), every rank meets on the host, so no rank starts the next
        program's collectives while a peer still runs the previous one (they share the runtime's collective buffers /
        semaphores; the platform runs with the runtime's per-execution barrier off). The device-side completion of
        the previous program is already ensured on this rank by its output readback (tokens / drafts) before the call.
        Meeting: a shared-memory slot per rank holding its fence count; wait until every slot reached ours."""
        if os.environ.get("DSV41_FENCE", "0") != "1":
            return
        last = getattr(self, "_last_prog", None)
        self._last_prog = nxt
        if last is None or last == nxt:
            return
        t0 = time.time()
        st = getattr(self, "_fence_st", None)
        if st is None:
            from multiprocessing import shared_memory
            dist, grp = self._bc_group()
            name = f"dsv41gk_fence_{os.getppid()}"
            if self.rank == 0:
                try:
                    old = shared_memory.SharedMemory(name=name)
                    old.close()
                    old.unlink()
                except FileNotFoundError:
                    pass
                shm = shared_memory.SharedMemory(name=name, create=True, size=8 * RANKS)
                np.ndarray((RANKS,), np.int64, buffer=shm.buf)[:] = 0
                import atexit
                atexit.register(_shm_unlink, shm)
            dist.barrier(group=grp)
            if self.rank != 0:
                shm = shared_memory.SharedMemory(name=name)
            arr = np.ndarray((RANKS,), np.int64, buffer=shm.buf)
            st = self._fence_st = [shm, arr, 0]
            dist.barrier(group=grp)
        shm, arr, n = st
        n += 1
        st[2] = n
        arr[self.rank] = n
        while int(arr.min()) < n:
            time.sleep(0)
        self._fence_n = getattr(self, "_fence_n", 0) + 1
        self._fence_s = getattr(self, "_fence_s", 0.0) + (time.time() - t0)

    def _platform_rows(self) -> np.ndarray:
        """Flat token-row indices of platform-sampled slots (rank 0 replaces them: not a disagreement)."""
        return np.array([8 * si + j for si, s in enumerate(self.slots) if s.active and getattr(s, "platform", False)
                         for j in range(ROWS)], np.int64)

    def _check_tokens(self, toks_all, where: str):
        """Every committed / drafted id must be a vocabulary id: an out-of-range id (the head's argmax of a NaN row
        reads as vocab_size) is a device fault; fail loudly with the evidence rather than crash later in a lookup."""
        bad = np.argwhere((toks_all < 0) | (toks_all >= 129280))
        if bad.size == 0:
            return
        import logging
        rows = sorted({int(r) for r in bad[:, 0]})
        info = {si: dict(active=self.slots[si].active, pos=self.slots[si].pos, step=self.slots[si].step,
                         use_dev=getattr(self.slots[si], "use_dev", None), pending=len(self.slots[si].pending_prompt),
                         toks=toks_all[si].tolist()) for si in rows if si < NSLOT}
        self.bad_events = getattr(self, "bad_events", 0) + 1
        logging.getLogger(__name__).error("DSv41 GK rank %d: BAD_EVENT %d out-of-vocab ids in %s at %s (call %d); slots %s",
                                          self.rank, self.bad_events, where, bad[:16].tolist(),
                                          getattr(self, "_syn_calls", 0), info)
        if os.environ.get("DSV41_BAD_RAISE", "1") == "1":
            raise RuntimeError(f"DSv41 GK: out-of-vocab token ids in {where} (rank {self.rank}): {bad[:8].tolist()}")

    def _check_finite(self, t, where: str):
        """DSV41_NAN_CHECK=1: a non-finite value in a readback (this rank's main_hidden / compressor state) is a
        BAD_EVENT (logged with the slot states, counted)."""
        if os.environ.get("DSV41_NAN_CHECK", "0") != "1":
            return
        a = t.float() if torch.is_tensor(t) else torch.from_numpy(np.asarray(t, np.float32))
        nf = ~torch.isfinite(a)
        if not bool(nf.any()):
            return
        import logging
        self.bad_events = getattr(self, "bad_events", 0) + 1
        me = self.slots[self.slot_id]
        logging.getLogger(__name__).error(
            "DSv41 GK rank %d: BAD_EVENT %d non-finite %s: %d of %d values (call %d); own slot %d active %s pos %d step "
            "%d use_dev %s", self.rank, self.bad_events, where, int(nf.sum()), nf.numel(), getattr(self, "_syn_calls", 0),
            self.slot_id, me.active, me.pos, me.step, getattr(me, "use_dev", None))

    def _canonical(self, a: np.ndarray, what: str, ignore=None) -> np.ndarray:
        """Rank 0's copy of ``a`` (int64) on every rank, through shared memory (hy4gk_dfly/runtime.py _shm_broadcast):
        layout int64 [seq, n, data...]; rank 0 writes data then seq = the call count, the others wait for seq. Rank 0
        writes again only after its next kernel call completed, which needs every rank's launch of that call, i.e.
        after every rank read this value: a reader never sees a half-overwritten buffer. Set up on the first call
        (rank 0 creates, barrier, the others attach, barrier). A differing rank's own value is logged (20 times)."""
        if os.environ.get("DSV41_CANON", "1") == "0":  # A/B timing only: each rank keeps its own values
            return a
        st = getattr(self, "_shm_bc", None)
        if st is None:
            from multiprocessing import shared_memory
            dist, grp = self._bc_group()
            name = f"dsv41gk_bc_{os.getppid()}"
            size = 8 * (2 + _BC_N)
            if self.rank == 0:
                try:
                    old = shared_memory.SharedMemory(name=name)
                    old.close()
                    old.unlink()
                except FileNotFoundError:
                    pass
                shm = shared_memory.SharedMemory(name=name, create=True, size=size)
                np.ndarray((2 + _BC_N,), np.int64, buffer=shm.buf)[:] = 0
                import atexit
                atexit.register(_shm_unlink, shm)
            dist.barrier(group=grp)
            if self.rank != 0:
                shm = shared_memory.SharedMemory(name=name)
            arr = np.ndarray((2 + _BC_N,), np.int64, buffer=shm.buf)
            st = self._shm_bc = [shm, arr, 0]
            dist.barrier(group=grp)
        shm, arr, seq = st
        seq += 1
        st[2] = seq
        flat = np.ascontiguousarray(a, dtype=np.int64).reshape(-1)
        n = flat.size
        assert n <= _BC_N, n
        if self.rank == 0:
            arr[2:2 + n] = flat
            arr[1] = n
            arr[0] = seq
            return a
        while int(arr[0]) != seq:
            time.sleep(0)
        canon = arr[2:2 + n].copy()
        differ = canon != flat
        if ignore is not None and len(ignore):
            differ[ignore[ignore < n]] = False
        if differ.any():
            self._noncanon = getattr(self, "_noncanon", 0) + 1
            if self._noncanon <= 20:
                bad = np.nonzero(differ)[0][:8].tolist()
                import logging
                logging.getLogger(__name__).warning(
                    "DSv41 GK: rank %d's %s differ from rank 0's at %s (own %s, rank 0 %s); rank 0's are used",
                    self.rank, what, bad, flat[bad].tolist(), canon[bad].tolist())
        return canon.reshape(a.shape)

    def _take_route(self, outs):
        """DSV41_DEBUG_ROUTE=dir (two-call): the GK's routing output [40, 128, 384] bf16 (after idx flags were taken off)
        -> rank 0 saves the nonzero mask (packed bits) + the slots' states per call to dir/route_<n>.npz."""
        d = os.environ.get("DSV41_DEBUG_ROUTE")
        if not d:
            return outs
        r, outs = outs[-1], tuple(outs[:-1])
        if self.rank == 0:
            os.makedirs(d, exist_ok=True)
            m = (r.cpu().view(torch.int16) != 0).numpy()
            self._route_n = getattr(self, "_route_n", 0) + 1
            st = np.array([[int(s.active), int(s.pos), int(s.step), len(s.drafts), int(getattr(s, "kept", 0) or 0)]
                           for s in self.slots], np.int64)
            np.savez(f"{d}/route_{self._route_n:05d}.npz", mask=np.packbits(m, axis=-1), slots=st)
        return outs

    def _take_gather_bad(self, outs, fused: bool):
        """Detector (DSV41_IDX_GATHER_CHECK=1, default): the GK's last output (fused: before the drafter's drafts /
        window) = per program and index layer the count of gathered candidate positions that are neither -1 nor in
        range (the lane-gather corruption). Taken off the tuple, counted every call, logged when nonzero."""
        if os.environ.get("DSV41_IDX_GATHER_CHECK", "1") != "1":
            return outs
        i = len(outs) - (3 if fused else 1)
        gb = outs[i]
        outs = tuple(outs[:i]) + tuple(outs[i + 1:])
        g = gb.cpu().view(2, gb.shape[1], -1).sum(-1)  # [program, index layer]
        n = int(g.sum())
        self.gather_bad_last = n
        self.gather_bad = getattr(self, "gather_bad", 0) + n
        if n:
            import logging
            logging.getLogger(__name__).warning(
                "DSv41 GK: rank %d GATHER_BAD %d corrupt gathered positions this call (program x index layer %s; total %d)",
                self.rank, n, (g > 0).nonzero().tolist()[:8], self.gather_bad)
        return outs

    def _take_idx_flags(self, outs, fused: bool):
        """DSV41_INDEXER_RERANK: the GK's last output (fused: before the drafter's drafts / window) = per index layer
        and row the stage-1 groups that did not prove the exact top-k exact (dsv41_gk idx_flags). Taken off the
        tuple; DSV41_IDX_FLAGS=1 (default) reads it every call and counts / logs any nonzero entry (never silent)."""
        if os.environ.get("DSV41_INDEXER_RERANK", "0") != "1":
            return outs
        i = len(outs) - (3 if fused else 1)
        fl = outs[i]
        outs = tuple(outs[:i]) + tuple(outs[i + 1:])
        if os.environ.get("DSV41_IDX_FLAGS", "1") == "1":
            f = fl.cpu().view(8, 8, 16)[:, :, 0]  # [index layer, row] (the row's 16 partitions agree)
            n = float(f.sum())
            if n:
                self.idx_incomplete = getattr(self, "idx_incomplete", 0) + int(n)
                import logging
                logging.getLogger(__name__).warning(
                    "DSv41 GK: rank %d indexer stage 1 not proven exact in %d group(s) (index layer x row %s; total %d)",
                    self.rank, int(n), (f > 0).nonzero().tolist()[:8], self.idx_incomplete)
        return outs

    def _dump_sel(self, outs, me: Slot, rows):
        """long-context debug (DSV41_DEBUG_SEL=dir): on the ranks of DSV41_DEBUG_SEL_RANKS (default 0) at the slot steps
        of DSV41_DEBUG_SEL_STEPS (default 2), save the index layers' inputs / selections (the GK's debug_sel outputs)
        with the slot's index-key caches as the call saw them (tests/lc_sel_check.py re-derives the selections)."""
        d = os.environ.get("DSV41_DEBUG_SEL")
        if not d or str(self.rank) not in os.environ.get("DSV41_DEBUG_SEL_RANKS", "0").split(","):
            return
        if str(me.step) not in os.environ.get("DSV41_DEBUG_SEL_STEPS", "2").split(","):
            return
        os.makedirs(d, exist_ok=True)
        qr, w, pos, blk = (t.cpu() for t in outs[-4:])
        torch.save({"qr": qr, "widx": w, "pos": pos, "blk": blk, "p0": me.pos, "rows": rows,
                    "idxk_r1": self.resident["idxk_r1"].cpu(), "idxk_r2": self.resident["idxk_r2"].cpu()},
                   f"{d}/sel_r{self.rank}_p{me.pos}.pt")

    def _draft(self, main_hidden, me: Slot, hold=frozenset()):
        kept = me.kept
        p_rows0 = me.pos - kept  # position of row 0 of the step just run
        s0 = me.pos - 1  # last kept position
        posr = np.arange(p_rows0, p_rows0 + ROWS)
        dslot = np.where(np.arange(ROWS) < kept, posr % 128, OOB).astype(np.int32).reshape(ROWS, 1)
        if self.slot_id in hold or not me.active:  # nothing of a held / idle slot's rows enters its draft window
            dslot[:] = OOB
        brows = [me.last] + [NOISE] * 4 + [me.last] * 3
        held = np.array([s0 - ((s0 - j) % 128) for j in range(128)])
        vis = np.concatenate([held >= 0, np.array([True] * 5 + [False] * 3)])
        bmask = np.tile(np.where(vis, 0.0, -1e30).astype(np.float32), (ROWS, 1))
        pre = getattr(self, "_pre_d", None)
        if pre is not None and pre[0] == p_rows0:
            cm, sm = pre[1]["cos_m"], pre[1]["sin_m"]
        else:
            pre = None
            cm, sm = host.rope_rows(posr, False)
        cb, sb_ = host.rope_rows(np.arange(s0 + 1, s0 + 1 + ROWS), False)
        t_a = np.array([[s.last if s.active else 0] for s in self.slots], np.int32)
        own = slice(2 * self.q, 2 * self.q + 2)
        dstep = {"main_hidden": main_hidden, "dwin_slot": dslot,
                 "bwin_slot": pre[1]["bwin_slot"] if pre is not None else
                 np.where(np.arange(ROWS) < 5, 128 + np.arange(ROWS), OOB).astype(np.int32).reshape(ROWS, 1),
                 "bwin_mask": bmask, "cos_m": cm, "sin_m": sm, "cos_b": cb, "sin_b": sb_, "t_a": t_a,
                 "x_shard": torch.from_numpy(self.tables.embed_rows(brows[own]).copy()).view(torch.bfloat16)}
        dins = []
        if self.pack:
            if pre is not None:  # the pre-uploaded rope / slots are device tensors: rebuild them on the host
                dstep["cos_m"], dstep["sin_m"] = host.rope_rows(posr, False)
                dstep["bwin_slot"] = np.where(np.arange(ROWS) < 5, 128 + np.arange(ROWS), OOB).astype(np.int32).reshape(ROWS, 1)
            dins = [main_hidden, self._packed("dstep_pack", self._dpack, {n: dstep[n] for n in self.R.D_STEP if n != "main_hidden"})]
        for n in (self.R.D_STEP if not self.pack else ()):
            v = dstep[n]
            dins.append(v if (torch.is_tensor(v) and v.device.type == "neuron") else self._upload("d_" + n, v))
        dins += [self.resident["d" + n] if n in self.R.D_MOE else self.resident[n] for n in self.R.D_WEIGHTS + self.R.D_CACHES]
        self._fine.append(time.time())  # drafter dispatch start
        self._fence("drafter")
        self._mark("drafter_submit")
        douts = self._dfn(*dins)
        self._mark("drafter_returned")
        self._fine.append(time.time())  # drafter dispatch returned
        if os.environ.get("DSV41_PREUPLOAD", "1") == "1" and not self.pack:
            self._preupload_md()  # overlaps the drafter's device time
        cp = getattr(self, "_carry_pending", None)
        if cp is not None:
            self._carry_pending = None
            me.carry = cp[0].cpu().numpy()[:, cp[1] - 1:cp[1], :].copy()
        self._fine.append(time.time())  # before the drafts readback
        dr = self._canonical(douts[0].cpu().numpy().astype(np.int64), "drafts")
        self._check_tokens(dr, "drafts")
        self._mark("drafts_read")
        self._fine.append(time.time())
        td = os.environ.get("DSV41_DSPARK_TRACE")
        if td:
            os.makedirs(td, exist_ok=True)
            torch.save({"logits": douts[2].cpu(), "trace": douts[3].cpu(), "drafts": dr, "dslot": dslot,
                        "pos": me.pos, "kept": kept, "brows": brows},
                       f"{td}/d_r{self.rank}_s{me.step}.pt")
        for si, s in enumerate(self.slots):
            if s.active and not s.pending_prompt and si not in hold:
                s.drafts = [int(x) for x in dr[si]]
