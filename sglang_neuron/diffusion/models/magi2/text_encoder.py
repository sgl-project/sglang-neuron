# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Base's text encoder (the Qwen3.5-27B language model) on the 64 NeuronCores, TP 8 x PP 8.

MAGI-2 conditions on block 61's output of the 64-layer Qwen3.5-27B (``Qwen3_5Model``'s language model with its layers
trimmed to 62 and the final norm replaced by the identity), over one prompt of a few hundred to a few thousand tokens:
one prefill, no KV cache, no decode, zero initial GDN / conv states. A layer is HF ``Qwen3_5DecoderLayer``: the
zero-centred input RMSNorm (``1 + w``), then a gated delta net (3 layers of 4) or a gated full attention (every 4th:
24 query / 4 KV heads of 256, partial mRoPE over 64 dims, a sigmoid output gate), then the post-attention norm and a
dense SwiGLU MLP (17408).

Layout (:mod:`.mesh`'s groups, so every collective's replica groups are the DiT's, legal at LNC 2):

- **stage** ``p`` (PP): the SP group ``p`` of the DiT, ranks ``[8p, 8p + 8)`` (devices ``2p, 2p + 1`` whole). It
  holds layers ``8p .. 8p + 7`` (stage 7: 56 .. 61) at TP 8, its member ``t = rank % 8`` the TP shard ``t``: GDN key
  heads ``2t, 2t + 1`` and value heads ``6t .. 6t + 5``; attention query heads ``3t .. 3t + 2`` plus an all-zero head
  (the prefill kernel takes an even count), KV head ``t // 2``; MLP columns ``2176 t .. 2176 (t + 1)``. Each mixer and
  each MLP return the shard's partial sum, all-reduced over the stage. ~0.84 GB of weights a rank.
- **handoff**: the DiT's TP group ``k`` has exactly one member in every stage, so after stage ``s`` runs, an
  all-reduce over the TP groups of ``hidden * (stage == s)`` gives every rank stage ``s``'s output: stage ``s + 1``
  takes it as its input, and after the last stage every rank holds the features (no host broadcast).

Rows: the prompt is right-padded to :data:`MIN_ROWS`, or past it to a multiple of :data:`BUCKET` (the prefill
kernels' 512-token blocks). Every op is row-wise except the two mixers, which are causal (the GDN's convolution and
recurrence run forward in time, the attention masks keys after the query), so a valid row never reads a pad row and
the valid outputs do not depend on the padding. The pad rows are zeros (finite all the way through).

Device: per bucket one graph a layer kind (GDN, attention: the layer's weights are graph inputs, shared by the 46 /
16 layers of the 62) and the handoff; the mixers are the Qwen3.5 prefill kernels of ``models/qwen35/kernels/giga``
(``gdn_prefill_tkg``, ``attn_prefill_tkg``), the norms and the MLP compiler ops. The host (CPU) runs the same layer
with the kernels' torch references (``gdn_prefill_torch``; :func:`attention_reference` is ``attn_prefill_torch`` with
the rotary tables an input, for mRoPE) over every TP shard, summing the partials: the check of the sharding and the
packing against HF (``magi2_port/scripts/te_check.py``).

The vision tower, the token embedding and the M-RoPE indices stay on rank 0's host (:func:`load_host_front`,
:func:`prepare_inputs`): it scatters the image / video features into the embeddings, as SGLang's MAGI-2 text encoder.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sglang_neuron.diffusion.models.magi2 import mesh as mesh_mod

logger = logging.getLogger(__name__)

#: the layers MAGI-2 uses: block 61's output (before the final norm) is the feature
NUM_USED_LAYERS = 62
TP = mesh_mod.SP  # a stage is one of the DiT's SP groups
STAGES = mesh_mod.WORLD // TP
LAYERS_PER_STAGE = -(-NUM_USED_LAYERS // STAGES)
#: rows are padded to a multiple of this: the prefill kernels' token block (attention: L % 512, GDN: L % min(512, L))
BUCKET = 512
#: the one bucket of every prompt up to 1024 tokens (template included): a new prompt compiles nothing
MIN_ROWS = 1024
GDN_HEAD = 128
ATTN_HEAD, ROT = 256, 64
COMPILER_ARGS = ("--model-type=transformer", "--auto-cast=none", "-O1")
PREFIX = "model.language_model."
#: 1: every stage runs its layers at every pipeline step (the idle stages on a finite stand-in), the collectives in
#: lockstep over all 64 ranks; 0: only the active stage runs (the others wait in the handoff)
LOCKSTEP = os.environ.get("MAGI2_TE_LOCKSTEP", "0") == "1"


@dataclass
class TextArch:
    hidden: int = 5120
    intermediate: int = 17408
    eps: float = 1e-6
    layer_types: tuple = ()
    num_k_heads: int = 16
    num_v_heads: int = 48
    conv_kernel: int = 4
    num_q_heads: int = 24
    num_kv_heads: int = 4
    head_dim: int = 256
    rope_theta: float = 1e7
    rotary_dim: int = 64
    mrope_section: tuple = (11, 11, 10)

    @classmethod
    def from_checkpoint(cls, path: str) -> "TextArch":
        with open(os.path.join(path, "config.json")) as f:
            t = json.load(f)["text_config"]
        rope = t["rope_parameters"]
        arch = cls(
            hidden=t["hidden_size"], intermediate=t["intermediate_size"], eps=t["rms_norm_eps"],
            layer_types=tuple(t["layer_types"]), num_k_heads=t["linear_num_key_heads"],
            num_v_heads=t["linear_num_value_heads"], conv_kernel=t["linear_conv_kernel_dim"],
            num_q_heads=t["num_attention_heads"], num_kv_heads=t["num_key_value_heads"], head_dim=t["head_dim"],
            rope_theta=float(rope["rope_theta"]), rotary_dim=int(t["head_dim"] * rope["partial_rotary_factor"]),
            mrope_section=tuple(rope.get("mrope_section", (11, 11, 10))),
        )
        arch.validate()
        return arch

    def validate(self) -> None:
        bad = []
        if self.head_dim != ATTN_HEAD or self.rotary_dim != ROT:
            bad.append(f"attention head {self.head_dim} / rotary {self.rotary_dim}: the kernel is built for 256 / 64")
        for name, n in (("GDN key heads", self.num_k_heads), ("GDN value heads", self.num_v_heads),
                        ("query heads", self.num_q_heads), ("MLP columns", self.intermediate)):
            if n % TP:
                bad.append(f"{n} {name} do not split over TP {TP}")
        if TP % self.num_kv_heads:
            bad.append(f"{self.num_kv_heads} KV heads do not replicate evenly over TP {TP}")
        if self.conv_kernel != 4:
            bad.append(f"conv kernel {self.conv_kernel}: the GDN kernel is built for 4")
        if len(self.layer_types) < NUM_USED_LAYERS:
            bad.append(f"{len(self.layer_types)} layers, MAGI-2 uses {NUM_USED_LAYERS}")
        if bad:
            raise ValueError("MAGI-2 text encoder on Neuron: " + "; ".join(bad))

    def is_attention(self, layer: int) -> bool:
        return self.layer_types[layer] == "full_attention"

    @property
    def kernel_q_heads(self) -> int:
        """Query heads a rank runs: its own, plus an all-zero one when odd (``attn_prefill_tkg`` takes pairs)."""
        nq = self.num_q_heads // TP
        return nq + nq % 2


def stage_of(rank: int) -> int:
    return rank // TP


def tp_rank_of(rank: int) -> int:
    return rank % TP


def stage_layers(stage: int) -> range:
    return range(LAYERS_PER_STAGE * stage, min(LAYERS_PER_STAGE * (stage + 1), NUM_USED_LAYERS))


def bucket(n: int) -> int:
    """The padded rows of an n-token prompt: MIN_ROWS for every prompt up to it (one graph set for the prompts a DiT
    sequence takes without a longer bucket: 540p leaves ~590 feature rows), then multiples of BUCKET."""
    return max(MIN_ROWS, -(-n // BUCKET) * BUCKET)


# ---------------------------------------------------------------------------
# Weights: one TP shard of a layer, in the kernels' layouts
# ---------------------------------------------------------------------------


def row_permute(w: Tensor) -> Tensor:
    """[H, cols] -> [128, H / 128, cols], ``out[p, h1] = w[128 h1 + p]`` (the kernels' projection operand)."""
    rows, cols = w.shape
    return w.reshape(rows // 128, 128, cols).transpose(0, 1).contiguous()


def row_unpermute(w: Tensor) -> Tensor:
    return w.transpose(0, 1).reshape(-1, w.shape[2])


class TextLayer(nn.Module):
    """One layer's weights, one TP shard (buffers, so a graph takes them as inputs and the layers of a kind share
    it). GDN: ``w_proj_p`` [128, H/128, q|k|v|z|a|b], ``conv_w`` [Cc, 4], ``a_log`` / ``dt_bias`` [vh] fp32,
    ``norm_w`` [128] fp32 (plain), ``w_out`` [Vd, H]. Attention: ``w_qkv`` [H, (nq + 2) d], ``w_gate_p``
    [128, H/128, nq d], ``q_norm_w`` / ``k_norm_w`` [1, d] fp32 (zero-centred), ``w_o`` [nq d, H]. Both:
    ``in_norm`` / ``post_norm`` [H] (zero-centred), ``w_gate_up`` [H, 2 I/TP] (gate | up), ``w_down`` [I/TP, H]."""

    def __init__(self, layer: int, attention: bool):
        super().__init__()
        self.layer = layer
        self.attention = attention

    def add(self, name: str, tensor: Tensor) -> None:
        self.register_buffer(name, tensor, persistent=False)


def load_layer(ckpt, arch: TextArch, layer: int, tp_rank: int, device) -> TextLayer:
    """TP shard ``tp_rank`` of ``layer`` from the checkpoint (``dit._Checkpoint``: read by slices)."""
    bf = torch.bfloat16
    pre = f"{PREFIX}layers.{layer}."
    w = TextLayer(layer, arch.is_attention(layer))

    def put(name, t, dtype=bf):
        w.add(name, t.to(dtype).contiguous().to(device))

    def rows(name, a, b):
        return ckpt.rows(pre + name, a, b)

    put("in_norm", ckpt.get(pre + "input_layernorm.weight"))
    put("post_norm", ckpt.get(pre + "post_attention_layernorm.weight"))
    i = arch.intermediate // TP
    gate = rows("mlp.gate_proj.weight", i * tp_rank, i * (tp_rank + 1)).T
    up = rows("mlp.up_proj.weight", i * tp_rank, i * (tp_rank + 1)).T
    put("w_gate_up", torch.cat([gate, up], 1))
    put("w_down", ckpt.slice(pre + "mlp.down_proj.weight")[:, i * tp_rank:i * (tp_rank + 1)].T)
    if w.attention:
        d, nq_own, nq = arch.head_dim, arch.num_q_heads // TP, arch.kernel_q_heads
        # q_proj [heads * 2d, H]: head h's query rows h*2d .. h*2d + d, then its gate rows
        q_heads = rows("self_attn.q_proj.weight", 2 * d * nq_own * tp_rank,
                       2 * d * nq_own * (tp_rank + 1)).reshape(nq_own, 2 * d, -1)
        pad = torch.zeros((nq - nq_own) * d, arch.hidden, dtype=q_heads.dtype)
        q = torch.cat([q_heads[:, :d].reshape(-1, arch.hidden), pad]).T
        g = torch.cat([q_heads[:, d:].reshape(-1, arch.hidden), pad]).T
        kv = tp_rank // (TP // arch.num_kv_heads)
        k = rows("self_attn.k_proj.weight", kv * d, (kv + 1) * d).T
        v = rows("self_attn.v_proj.weight", kv * d, (kv + 1) * d).T
        put("w_qkv", torch.cat([q, k, v], 1))
        put("w_gate_p", row_permute(g.contiguous()))
        o = ckpt.slice(pre + "self_attn.o_proj.weight")[:, d * nq_own * tp_rank:d * nq_own * (tp_rank + 1)].T
        put("w_o", torch.cat([o, pad.new_zeros((nq - nq_own) * d, arch.hidden)]))
        put("q_norm_w", ckpt.get(pre + "self_attn.q_norm.weight").view(1, -1), torch.float32)
        put("k_norm_w", ckpt.get(pre + "self_attn.k_norm.weight").view(1, -1), torch.float32)
    else:
        hd = GDN_HEAD
        kd, kh, vh = arch.num_k_heads * hd, arch.num_k_heads // TP, arch.num_v_heads // TP
        k0, v0 = kh * hd * tp_rank, vh * hd * tp_rank
        qkv = ckpt.slice(pre + "linear_attn.in_proj_qkv.weight")  # [2 kd + vd, H]: q | k | v, heads contiguous
        q = qkv[k0:k0 + kh * hd]
        k = qkv[kd + k0:kd + k0 + kh * hd]
        v = qkv[2 * kd + v0:2 * kd + v0 + vh * hd]
        z = rows("linear_attn.in_proj_z.weight", v0, v0 + vh * hd)
        a = rows("linear_attn.in_proj_a.weight", vh * tp_rank, vh * (tp_rank + 1))
        b = rows("linear_attn.in_proj_b.weight", vh * tp_rank, vh * (tp_rank + 1))
        put("w_proj_p", row_permute(torch.cat([q, k, v, z, a, b]).T.contiguous()))
        conv = ckpt.slice(pre + "linear_attn.conv1d.weight")  # [2 kd + vd, 1, K]
        put("conv_w", torch.cat([conv[k0:k0 + kh * hd], conv[kd + k0:kd + k0 + kh * hd],
                                 conv[2 * kd + v0:2 * kd + v0 + vh * hd]]).squeeze(1))
        put("a_log", ckpt.slice(pre + "linear_attn.A_log")[vh * tp_rank:vh * (tp_rank + 1)], torch.float32)
        put("dt_bias", ckpt.slice(pre + "linear_attn.dt_bias")[vh * tp_rank:vh * (tp_rank + 1)], torch.float32)
        put("norm_w", ckpt.get(pre + "linear_attn.norm.weight"), torch.float32)
        put("w_out", ckpt.slice(pre + "linear_attn.out_proj.weight")[:, v0:v0 + vh * hd].T)
    return w


# ---------------------------------------------------------------------------
# Rotary tables (HF Qwen3_5TextRotaryEmbedding, interleaved M-RoPE)
# ---------------------------------------------------------------------------


def rope_tables(positions: Tensor, arch: TextArch, rows: int | None = None) -> tuple[Tensor, Tensor]:
    """positions [3, n] (t, h, w; text-only: three equal rows) -> cos, sin [rows, rotary / 2] fp32 holding HF's
    bf16 values (HF casts the tables to the model dtype). Rows past n (padding): cos 1, sin 0."""
    n = positions.shape[-1]
    rows = n if rows is None else rows
    half = arch.rotary_dim // 2
    inv = 1.0 / arch.rope_theta ** (torch.arange(0, arch.rotary_dim, 2, dtype=torch.float32) / arch.rotary_dim)
    freqs = positions.reshape(3, n, 1).float() * inv  # [3, n, half]
    f = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):  # H, W interleaved into T's frequencies
        idx = slice(offset, arch.mrope_section[axis] * 3, 3)
        f[:, idx] = freqs[axis][:, idx]
    cos = torch.ones(rows, half)
    sin = torch.zeros(rows, half)
    cos[:n], sin[:n] = f.cos().to(torch.bfloat16).float(), f.sin().to(torch.bfloat16).float()
    return cos, sin


# ---------------------------------------------------------------------------
# The layer (host: torch references; device: kernels)
# ---------------------------------------------------------------------------


def _rms_zc(x: Tensor, w: Tensor, eps: float) -> Tensor:
    """HF Qwen3_5RMSNorm: ``x / rms * (1 + w)`` in fp32, cast back."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)


def _rotate(t: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate-half RoPE over the first ``2 cos.shape[-1]`` dims of t [L, h, d]; cos / sin [L, half]."""
    half = cos.shape[-1]
    c, s = torch.cat([cos, cos], -1)[:, None], torch.cat([sin, sin], -1)[:, None]
    tr, tp = t[..., :2 * half].float(), t[..., 2 * half:]
    rot = torch.cat([-tr[..., half:], tr[..., :half]], -1)
    return torch.cat([(tr * c + rot * s).to(t.dtype), tp], -1)


def attention_reference(x: Tensor, w: TextLayer, cos: Tensor, sin: Tensor) -> Tensor:
    """One shard's causal gated attention (``attn_prefill_torch``'s rounding points, the rotary tables an input):
    x [L, H] bf16 -> the shard's partial [L, H] bf16."""
    bf, d = torch.bfloat16, ATTN_HEAD
    L = x.shape[0]
    nq = w.w_o.shape[0] // d
    xf = x.to(bf).float()
    qkv = (xf @ w.w_qkv.float()).to(bf)
    q, k, v = qkv[:, :nq * d].view(L, nq, d), qkv[:, nq * d:(nq + 1) * d].view(L, 1, d), qkv[:, (nq + 1) * d:]
    gate = (xf @ row_unpermute(w.w_gate_p).float()).to(bf)
    q, k = _rotate(_rms_zc(q, w.q_norm_w.view(-1), 1e-6), cos, sin), _rotate(_rms_zc(k, w.k_norm_w.view(-1), 1e-6),
                                                                              cos, sin)
    s = torch.einsum("lhd,td->hlt", q.float(), k[:, 0].float()) * d ** -0.5
    # an additive causal mask (no select op: the device graph takes it too), exp(-1e30) == 0 as -inf
    causal = torch.ones(L, L, dtype=torch.float32, device=x.device).tril()
    p = torch.softmax(s + (causal - 1.0) * 1e30, -1)
    o = torch.einsum("hlt,td->lhd", p, v.float()).to(bf).reshape(L, nq * d)
    o = (o.float() * torch.sigmoid(gate.float())).to(bf)
    return (o.float() @ w.w_o.float()).to(bf)


def gdn_reference(x: Tensor, w: TextLayer, eps: float) -> Tensor:
    """One shard's gated delta net from zero states (``gdn_prefill_torch``): x [L, H] bf16 -> partial [L, H]."""
    from sglang_neuron.models.qwen35.kernels.giga.gdn_prefill_torch import gdn_prefill_torch

    vh = w.a_log.shape[0]
    flat = row_unpermute(w.w_proj_p)
    out, _, _ = gdn_prefill_torch(x, flat[:, :-2 * vh], flat[:, -2 * vh:-vh], flat[:, -vh:], w.conv_w, None,
                                  w.a_log, w.dt_bias, w.norm_w, None, w.w_out, seq_len=x.shape[0], eps=eps)
    return out


def mlp_partial(x: Tensor, w: TextLayer) -> Tensor:
    """SwiGLU over the shard's columns: x [L, H] bf16 -> partial [L, H] bf16."""
    gu = x @ w.w_gate_up
    i = gu.shape[1] // 2
    return (F.silu(gu[:, :i]) * gu[:, i:]) @ w.w_down


def host_layer_forward(shards: list[TextLayer], x: Tensor, cos: Tensor, sin: Tensor, eps: float) -> Tensor:
    """One layer over all its TP shards on the host (the partials summed in fp32, as the all-reduce)."""
    h = _rms_zc(x, shards[0].in_norm, eps)
    if shards[0].attention:
        parts = [attention_reference(h, w, cos, sin) for w in shards]
    else:
        parts = [gdn_reference(h, w, eps) for w in shards]
    x = x + torch.stack(parts).float().sum(0).to(x.dtype)
    h = _rms_zc(x, shards[0].post_norm, eps)
    return x + torch.stack([mlp_partial(h, w) for w in shards]).float().sum(0).to(x.dtype)


# device: the kernels, wrapped once at module level (a traced graph must not close over local cells)
_LAUNCH: dict = {}
#: the attention layers on the Qwen3.5 prefill kernel (attn_prefill_tkg) at LNC 1 only: it is a single-core program,
#: and at LNC 2 (both physical cores running it) its output is wrong (rel 2.6 against attention_reference, 2.8e-3 at
#: LNC 1; the GDN kernel is right at both). At LNC 2 the 16 attention layers are compiler ops (attention_reference,
#: a prompt of a few thousand rows over the shard's 3 heads)
_ATTN_KERNEL = os.environ.get("MAGI2_TE_ATTN_KERNEL", "1" if os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2") == "1"
                              else "0") == "1"


def _wrap_kernels() -> None:
    if _LAUNCH:
        return
    from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel
    from sglang_neuron.models.qwen35.kernels.giga.attn_prefill import attn_prefill_tkg
    from sglang_neuron.models.qwen35.kernels.giga import gdn_prefill as gdn_module
    from sglang_neuron.models.qwen35.kernels.giga.gdn_prefill import gdn_prefill_tkg

    # the GDN kernel puts up to QWEN35_GDNP_WIDE (2048, a gen4 PSUM) moving columns in a matmul; Trn2's PE takes 512
    if "QWEN35_GDNP_WIDE" not in os.environ and os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2") == "trn2":
        gdn_module._WIDE = min(gdn_module._WIDE, 512)

    # LNC 2: the kernels are single-core programs (no program_id); both physical cores of the logical core run the
    # whole body on the same inputs (identical writes), so this is correct at half the kernels' peak
    _LAUNCH["gdn"] = wrap_nki_kernel(gdn_prefill_tkg, supported_lnc=(1, 2))
    _LAUNCH["attn"] = wrap_nki_kernel(attn_prefill_tkg, supported_lnc=(1, 2))


def _all_reduce(x: Tensor, group) -> Tensor:
    from torch.distributed import _functional_collectives as funcol

    return funcol.all_reduce(x, "sum", group)


def device_layer_forward(w: TextLayer, x: Tensor, scratch: dict, group, eps: float) -> Tensor:
    """One layer, this rank's shard, the partials all-reduced over the stage (traced into a graph)."""
    h = _rms_zc(x, w.in_norm, eps)
    if w.attention and not _ATTN_KERNEL:
        part = attention_reference(h, w, scratch["cos"], scratch["sin"])
    elif w.attention:
        part, _, _ = _LAUNCH["attn"](h, w.w_qkv, w.q_norm_w, w.k_norm_w, w.w_gate_p, scratch["cos"], scratch["sin"],
                                     scratch["k_cache_t"], scratch["v_cache"], scratch["slot"], w.w_o)
    else:
        part, _, _ = _LAUNCH["gdn"](h, w.w_proj_p, w.conv_w, w.a_log, w.dt_bias, w.norm_w, w.w_out,
                                    seq_len=x.shape[0])
    x = x + _all_reduce(part, group)
    h = _rms_zc(x, w.post_norm, eps)
    return x + _all_reduce(mlp_partial(h, w), group)


def handoff_forward(x: Tensor, flag: Tensor, group) -> Tensor:
    """Stage s's rows on every rank: over a TP group (one member a stage) the sum of ``x * (stage == s)``."""
    return _all_reduce(x * flag, group)


# ---------------------------------------------------------------------------
# Host front (rank 0): token embedding, vision tower, M-RoPE indices
# ---------------------------------------------------------------------------


def load_host_front(text_path: str, dtype=torch.bfloat16):
    """HF ``Qwen3_5Model`` without its decoder layers (the embedding, the vision tower, ``get_rope_index``): the
    ~3.4 GB of the checkpoint the host keeps."""
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen3_5Model

    config = AutoConfig.from_pretrained(text_path, local_files_only=True)
    config.text_config.num_hidden_layers = 0
    config.text_config.layer_types = []
    with torch.device("meta"):
        model = Qwen3_5Model._from_config(config, attn_implementation="sdpa", dtype=dtype)
    with open(os.path.join(text_path, "model.safetensors.index.json")) as f:
        index = json.load(f)["weight_map"]
    wanted = {k: v for k, v in index.items()
              if k.startswith(("model.visual.", PREFIX + "embed_tokens.", PREFIX + "norm."))}
    state = {}
    for shard in sorted(set(wanted.values())):
        with safe_open(os.path.join(text_path, shard), framework="pt") as f:
            for k in (k for k, v in wanted.items() if v == shard):
                state[k[len("model."):]] = f.get_tensor(k).to(dtype)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"host front: missing {missing[:4]}, unexpected {unexpected[:4]}")
    # the non-persistent buffers (the rotary inv_freq tables) are still on meta: rebuild those modules on the host
    for name, module in list(model.named_modules()):
        if any(b.is_meta for b in module.buffers(recurse=False)):
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent) if parent else model, child, type(module)(module.config))
    left = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if left:
        raise RuntimeError(f"host front: {left[:4]} left on meta")
    return model.eval().requires_grad_(False)


@torch.no_grad()
def prepare_inputs(front, inputs: dict) -> tuple[Tensor, Tensor]:
    """``_prompt_inputs``' tensors -> (input embeddings [n, H] bf16, M-RoPE positions [3, n] int64), as SGLang's
    MAGI-2 text encoder feeds its language model: the token embeddings with each image / video's vision features
    (one reference at a time) in its placeholder rows, and ``get_rope_index``'s positions (text-only: 0 .. n-1)."""
    ids = inputs["input_ids"]
    embeds = front.language_model.embed_tokens(ids)  # [1, n, H]
    n = ids.shape[1]
    media = [(kind, key) for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos"))
             if key in inputs]
    if not media:
        return embeds[0], torch.arange(n).expand(3, n).contiguous()
    merge = front.visual.spatial_merge_size ** 2
    for kind, key in media:
        slots = (ids[0] == getattr(front.config, f"{kind}_token_id")).nonzero(as_tuple=True)[0]
        grids = inputs[f"{kind}_grid_thw"]
        sizes = grids.prod(-1).tolist()
        encode = getattr(front, f"get_{kind}_features")
        for raw, grid, at in zip(inputs[key].split(sizes), grids.split(1), slots.split([s // merge for s in sizes]),
                                 strict=True):
            embeds[0, at] = encode(raw, grid, return_dict=True).pooler_output[0].to(embeds.dtype)
    positions, _ = front.get_rope_index(input_ids=ids, attention_mask=inputs.get("attention_mask"),
                                        mm_token_type_ids=inputs["mm_token_type_ids"],
                                        image_grid_thw=inputs.get("image_grid_thw"),
                                        video_grid_thw=inputs.get("video_grid_thw"))
    return embeds[0], positions.reshape(3, n)


# ---------------------------------------------------------------------------
# The 64-rank encoder
# ---------------------------------------------------------------------------


class NeuronTextEncoder:
    """Every rank: ``encode(embeds, positions)`` (the host inputs, the same on every rank) -> the features [n, H]
    bf16 on the host, on every rank. A rank holds its stage's layers, its TP shard."""

    def __init__(self, text_path: str, device, mesh: mesh_mod.Mesh | None = None):
        import torch.distributed as dist

        from sglang_neuron.diffusion.models.magi2.dit import _Checkpoint

        self.arch = TextArch.from_checkpoint(text_path)
        self.device = device
        self.mesh = mesh or mesh_mod.build()
        rank = self.mesh.rank
        self.stage, self.tp_rank = stage_of(rank), tp_rank_of(rank)
        # the stage is the rank's SP group, its TP shard its place there (the groups' replica groups are the DiT's)
        if dist.get_process_group_ranks(self.mesh.sp_group) != list(range(TP * self.stage, TP * self.stage + TP)):
            raise ValueError("MAGI-2 text encoder: the SP groups are not the 8-rank blocks the stages assume")
        _wrap_kernels()
        t0 = time.time()
        ckpt = _Checkpoint(text_path)
        self.layers = [load_layer(ckpt, self.arch, i, self.tp_rank, device) for i in stage_layers(self.stage)]
        ckpt.close()
        logger.info("MAGI-2 text encoder rank %d: stage %d layers %s loaded in %.1f s", rank, self.stage,
                    list(stage_layers(self.stage)), time.time() - t0)
        self._flags = [torch.full((1, 1), float(self.stage == s), dtype=torch.bfloat16).to(device)
                       for s in range(STAGES)]
        self._graphs: dict = {}
        self._scratch: dict = {}

    def _graph(self, kind: str, rows: int):
        from sglang_neuron.diffusion.models.magi2.graphs import compile_graph

        key = (kind, rows)
        graph = self._graphs.get(key)
        if graph is not None:
            return graph
        stage_group, handoff_group, eps = self.mesh.sp_group, self.mesh.tp_group, self.arch.eps
        if kind == "layer":
            def fn(w, x, scratch):
                return device_layer_forward(w, x, scratch, stage_group, eps)
        elif kind == "handoff":
            def fn(x, flag):
                return handoff_forward(x, flag, handoff_group)
        else:
            raise KeyError(kind)
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        graph = self._graphs[key] = compile_graph(fn, COMPILER_ARGS, f"text encoder {kind} graph for {rows} tokens")
        return graph

    def _scratch_for(self, rows: int) -> dict:
        s = self._scratch.get(rows)
        if s is None:
            dev, d = self.device, ATTN_HEAD
            s = self._scratch[rows] = {
                # attn_prefill_tkg writes the prompt's K / V into a cache: one slot of the bucket's length
                "k_cache_t": torch.zeros(1, d, rows, dtype=torch.bfloat16).to(dev),
                "v_cache": torch.zeros(1, rows, d, dtype=torch.bfloat16).to(dev),
                "slot": torch.zeros(1, 1, dtype=torch.int32).to(dev),
            }
        return s

    @torch.no_grad()
    def encode(self, embeds: Tensor, positions: Tensor) -> Tensor:
        """embeds [n, H] bf16, positions [3, n] (host, every rank) -> block 61's output [n, H] bf16 (host)."""
        n = embeds.shape[0]
        rows = bucket(n)
        dev = self.device
        cos, sin = rope_tables(positions, self.arch, rows)
        scratch = dict(self._scratch_for(rows), cos=cos.to(dev), sin=sin.to(dev))
        x = torch.zeros(rows, self.arch.hidden, dtype=torch.bfloat16)
        if self.stage == 0:
            x[:n] = embeds.to(torch.bfloat16)
        x = x.to(dev)
        layer_graph, handoff = self._graph("layer", rows), self._graph("handoff", rows)
        for s in range(STAGES):
            if self.stage == s or LOCKSTEP:
                h = x
                for w in self.layers:
                    h = layer_graph(w, h, scratch)
            else:
                h = x  # not this rank's turn: its rows are masked out of the handoff
            out = handoff(h, self._flags[s])
            if self.stage == s + 1 or s == STAGES - 1:
                x = out
        return x[:n].cpu()
