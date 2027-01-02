# SPDX-License-Identifier: Apache-2.0
"""The MAGI-2 Base diffusion transformer on 64 NeuronCores, as fixed-shape Neuron graphs.

The math is MAGI-2's (``inference/model/magi2.py`` of SandAI-org/MAGI-2, the released reference): 40 layers of
hidden 6144 with four mHC residual streams; attention of 64 query / 8 key-value heads with sinks and a sigmoid
output gate; dense SwiGLU MLPs in layers 0, 1, 38, 39 and a 16-head x 256-expert top-8 MoE in the others; one
weight a modality (video, audio, text) in the layers of ``mm_layers``. The layout is :mod:`.mesh`'s TP8 x Ulysses8:

- a rank holds ``Lp / 64`` rows of the residual stream; norms and mHC run on them;
- a branch runs its TP shard of the projections over its TP group's rows (``Lp / 8``): FGCC kernels fuse the
  all-gather into the matmul after it and the reduce-scatter into the matmul before it;
- attention: each SP rank takes one of its TP shard's 8 query heads over every row (``all_to_all``) and the shard's
  key / value head over every row (``all_gather``), the sinks inside nkilib's flash attention;
- the MoE: an all-to-all sends each SP rank one MoE head of its TP shard's two over every row; it routes every row
  (a fused NKI router), runs its quarter of that head's experts (the expert-major kernel of
  ``kernels/magi2_experts.py``) and sends the sums back with a second all-to-all.

Per-modality weights apply by one-hot row masks (one matmul per modality over every row in the four
``mm_layers``), so every rank traces the same graphs: a rank's own data (its rows' masks and RoPE, its slots) are
graph inputs, not constants. One graph serves the dense layers and one the MoE layers; each compiles once per
sequence length ``Lp`` (a multiple of :data:`ROW_MULTIPLE`), the number of valid keys (which follows the prompt's
length) a runtime input of the attention.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import Tensor, nn

from sglang_neuron.diffusion.models.magi2 import kernels, mesh as mesh_mod

logger = logging.getLogger(__name__)

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3
#: the stage pads the sequence to a multiple of this (``transformer.size``): 64 ranks x 16 rows, so a TP group's
#: rows (Lp / 8) are a multiple of 128
ROW_MULTIPLE = 1024
COMPILER_ARGS = ("--model-type=transformer", "--auto-cast=none", "-O1", "--hbm-scratchpad-page-size=2048")
SINKHORN_ITERS = 20
EPS = 1e-6


@dataclass
class Magi2Arch:
    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    intermediate_size: int = 16384
    mm_layers: list = field(default_factory=lambda: [0, 1, 38, 39])
    num_stream: int = 4
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    moe_heads: int = 16
    moe_layers: list = field(default_factory=lambda: list(range(2, 38)))
    expert_intermediate_size: int = 2048
    shared_intermediate_size: int = 2048
    modality_intermediate_size: int = 2048
    split_merge_size: int = 8192
    time_channel_dim: int = 64

    @property
    def rope_dim(self) -> int:
        """The features of a head the rope rotates: the official FourierRope(hidden_size // num_heads_q)."""
        return self.hidden_size // self.num_heads_q

    @classmethod
    def from_checkpoint(cls, path: str) -> "Magi2Arch":
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        moe = cfg.get("moe_config", {})
        return cls(
            num_layers=cfg["num_layers"], hidden_size=cfg["hidden_size"], head_dim=cfg["head_dim"],
            num_heads_q=cfg["num_heads_q"], num_heads_kv=cfg["num_heads_kv"],
            video_in_channels=cfg["video_in_channels"], audio_in_channels=cfg["audio_in_channels"],
            text_in_channels=cfg["text_in_channels"], intermediate_size=cfg["intermediate_size"],
            mm_layers=list(cfg["mm_layers"]), num_stream=cfg.get("mhc_config", {}).get("num_stream", 4),
            num_experts=moe["num_experts"], top_k=moe["top_k"], route_scale=moe["route_scale"],
            moe_heads=moe["num_heads"], moe_layers=list(moe["moe_layers"]),
            expert_intermediate_size=moe["expert_intermediate_size"],
            shared_intermediate_size=moe["shared_expert_intermediate_size"],
            modality_intermediate_size=moe["modality_specific_expert_intermediate_size"],
            split_merge_size=moe["split_merge_intermediate_size"],
        )


# ---------------------------------------------------------------------------
# Collectives (traced into the graphs)
# ---------------------------------------------------------------------------


def _all_gather(x: Tensor, group, n: int) -> Tensor:
    out = x.new_empty(n * x.shape[0], *x.shape[1:])
    dist.all_gather_into_tensor(out, x.contiguous(), group=group)
    return out


def _reduce_scatter(x: Tensor, group, n: int) -> Tensor:
    out = x.new_empty(x.shape[0] // n, *x.shape[1:])
    dist.reduce_scatter_tensor(out, x.contiguous(), group=group)
    return out


def _all_to_all(x: Tensor, group) -> Tensor:
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x.contiguous(), group=group)
    return out


# ---------------------------------------------------------------------------
# Math shared by the graphs
# ---------------------------------------------------------------------------


def _rms(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


def _row_weight(w: Tensor, masks: list[Tensor]) -> Tensor:
    """``w`` [M, D] fp32 -> the weight of each row: ``w[0]`` for one modality, else ``sum_m mask_m * w[m]``."""
    if w.shape[0] == 1:
        return w[0]
    out = masks[0] * w[0]
    for m in range(1, w.shape[0]):
        out = out + masks[m] * w[m]
    return out


def _norm(x: Tensor, w: Tensor, masks: list[Tensor], out_dtype) -> Tensor:
    return (_rms(x.float()) * _row_weight(w, masks)).to(out_dtype)


def _blend(y: Tensor, out: int, masks: list[Tensor]) -> Tensor:
    """``y`` [rows, M * out], one block a modality -> each row's own modality's block [rows, out]."""
    if y.shape[-1] == out:
        return y
    res = y[:, :out] * masks[0].to(y.dtype)
    for m in range(1, y.shape[-1] // out):
        res = res + y[:, m * out:(m + 1) * out] * masks[m].to(y.dtype)
    return res


def _masked_cat(x: Tensor, masks: list[Tensor], m: int) -> Tensor:
    """``x`` [rows, k] -> [rows, m * k], modality block ``i`` holding the rows of modality ``i`` (else zeros):
    the input of a row-parallel projection with one weight a modality stacked along K."""
    if m == 1:
        return x
    return torch.cat([x * masks[i].to(x.dtype) for i in range(m)], dim=-1)


def _swiglu7(x: Tensor) -> Tensor:
    gate, up = x.chunk(2, dim=-1)
    return kernels.swiglu7(gate, up)


def _mhc_pre(s: Tensor, proj: Tensor | None, bias: Tensor, masks: list[Tensor], n: int, proj_t: Tensor | None = None):
    """MAGI-2's HyperConnection.pre on rows ``s`` [r, n, c] -> (h_post [r, n], h_res [r, n, n], input [r, c])."""
    rows = s.shape[0]
    fused = kernels.mhc_pre(s, proj_t, masks, bias, EPS)
    if fused is not None:
        h, mixed = fused
        pre, post, res = h.split([n, n, n * n], dim=-1)
        mix = torch.softmax(res.reshape(rows, n, n), dim=-1) + 1e-12
        for _ in range(SINKHORN_ITERS):
            mix = mix / (mix.sum(dim=-2, keepdim=True) + 1e-12)
            mix = mix / (mix.sum(dim=-1, keepdim=True) + 1e-12)
        return (2 * torch.sigmoid(post)).to(s.dtype), mix.to(s.dtype), mixed
    x = _rms(s.flatten(1).float())
    h = _blend(x @ proj.T, 2 * n + n * n, masks) + bias
    pre, post, res = h.split([n, n, n * n], dim=-1)
    mix = torch.softmax(res.view(rows, n, n), dim=-1) + 1e-12
    for _ in range(SINKHORN_ITERS):
        mix = mix / (mix.sum(dim=-2, keepdim=True) + 1e-12)
        mix = mix / (mix.sum(dim=-1, keepdim=True) + 1e-12)
    pre_w = torch.sigmoid(pre).to(s.dtype).float()
    mixed = (pre_w.unsqueeze(-1) * s.float()).sum(1)
    return (2 * torch.sigmoid(post)).to(s.dtype), mix.to(s.dtype), mixed.to(s.dtype)


def _mhc_post(s: Tensor, out: Tensor, h_post: Tensor, h_res: Tensor) -> Tensor:
    """``h_res @ s + h_post * out`` a row: the n x n mix of the n streams as n broadcast multiply-adds (element-wise
    work), not a batch of [n, n] @ [n, c] matmuls (thousands of tiny matmuls a layer)."""
    fused = kernels.mhc_post(s, out, h_post, h_res)
    if fused is not None:
        return fused
    h_res, s32 = h_res.float(), s.float()
    res = h_post.float().unsqueeze(-1) * out.float().unsqueeze(1)
    for j in range(s.shape[1]):
        res = res + h_res[:, :, j:j + 1] * s32[:, j:j + 1, :]
    return res.to(s.dtype)


def _rope(x: Tensor, cos: Tensor, sin: Tensor, scale: float) -> Tensor:
    """Rotate the first ``2 * cos.shape[-1]`` features of x [rows, heads, D] fp32 by each row's cos / sin
    [rows, half] (the rest pass through), scaled."""
    half = cos.shape[-1]
    cos, sin = cos[:, None], sin[:, None]
    x1, x2, rest = x[..., :half], x[..., half:2 * half], x[..., 2 * half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1)
    return (out * scale if scale != 1.0 else out).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Layer weights and graphs
# ---------------------------------------------------------------------------


class Magi2NeuronLayer(nn.Module):
    """One layer's weights, this rank's shards. ``m`` is 3 in ``mm_layers``, else 1 (the MoE's pre-norm and
    modality experts always have 3)."""

    def __init__(self, arch: Magi2Arch, layer: int):
        super().__init__()
        self.layer = layer
        self.m = NUM_MODALITY if layer in arch.mm_layers else 1
        self.moe = layer in arch.moe_layers
        self.fgcc = False
        self.fp8 = False
        self.f8_proj = False

    def add(self, name: str, tensor: Tensor) -> None:
        self.register_buffer(name, tensor, persistent=False)


def _attention_branch(w: Magi2NeuronLayer, inp: Tensor, p: dict, mesh: dict) -> Tensor:
    """inp [r, c] -> the attention branch's output [r, c]."""
    own, chunk = p["own_masks"], p["chunk_masks"]
    m, tp, sp = w.m, mesh["tp"], mesh["sp"]
    x = _norm(inp, w.attn_norm, own, torch.bfloat16)
    heads, d = 8, kernels.HEAD_DIM
    if w.fgcc:
        out = (kernels.gather_matmul_f8(x, w.qkv_g, w.qkv_g_scale, p["tp_ring"]) if w.f8_proj
               else kernels.gather_matmul(x, w.qkv_g, p["tp_ring"]))
        rows = out.shape[0]
        qkv, g = out[:, :(heads + 2) * d], out[:, (heads + 2) * d:(heads + 2) * d + heads].float()
    else:
        xg = _all_gather(x, tp, mesh_mod.TP)
        rows = xg.shape[0]
        g = _blend(xg.float() @ w.linear_g.T, heads, chunk)
        qkv = _blend(xg @ w.qkv.T, (heads + 2) * d, chunk)
    q = qkv[:, :heads * d].reshape(rows, heads, d).float()
    k = qkv[:, heads * d:(heads + 1) * d].reshape(rows, 1, d).float()
    v = qkv[:, (heads + 1) * d:]
    qw, kw = _row_weight(w.q_norm, chunk), _row_weight(w.k_norm, chunk)
    if m > 1:
        qw, kw = qw.unsqueeze(-2), kw.unsqueeze(-2)
    q = _rope(_rms(q) * qw, p["cos"], p["sin"], d ** -0.5)
    k = _rope(_rms(k) * kw, p["cos"], p["sin"], 1.0)
    # Ulysses: head s of this TP shard over every row; key / value: the shard's head over every row
    q = _all_to_all(q.transpose(0, 1), sp).reshape(-1, d)
    if rows * mesh_mod.SP > NKILIB_ATTENTION_ROWS:
        # past nkilib's flash attention: the blocked kernel, its code linear in the rows. The padding keys are
        # zeroed (the kernel takes their runtime count off every row), so the gather order is the query order
        keep = p["key_keep"]
        k = _all_gather(k.reshape(rows, d) * keep, sp, mesh_mod.SP)
        v = _all_gather((v * keep).contiguous(), sp, mesh_mod.SP)
        keep = _all_gather(keep, sp, mesh_mod.SP)
        if mesh.get("sol"):
            o = kernels.sol_attention(q, k, v, keep, w.sink, w.k_bound, p["sol_prot_k"], p["sol_prot_q"])
        else:
            o = kernels.blocked_attention(q, k, v, keep, w.sink, w.k_bound, p["n_pad"])
    else:
        # the keys in sequence order; the valid ones are every row before the last _key_tail (the padding is
        # shorter), then p["tail_used"] of those
        k = _sequence_order(_all_gather(k.reshape(rows, d), sp, mesh_mod.SP), p["sp_rotated"])
        v = _sequence_order(_all_gather(v.contiguous(), sp, mesh_mod.SP), p["sp_rotated"])
        o = kernels.attention(q, k, v, w.sink, _key_tail(k.shape[0]), p["tail_used"])
    o = _all_to_all(o.reshape(mesh_mod.SP, rows, d), sp).transpose(0, 1)
    o = (o.float() * torch.sigmoid(g)[..., None]).flatten(1).to(torch.bfloat16)
    if w.fgcc:
        return kernels.matmul_scatter(o, w.proj)
    y = _masked_cat(o, chunk, m) @ w.proj
    return _reduce_scatter(y, tp, mesh_mod.TP)


#: the text embedding graph's rows: every prompt up to them (the longest a 540p sequence takes) shares one graph
TEXT_ROWS = 1024
#: the longest sequence (rows) that runs nkilib's flash attention instead of the blocked kernel
#: (kernels/magi2_attention.py): none. With two key tiles a subtract / exp and 540p's keys in two SBUF blocks the
#: blocked kernel is faster at 540p too (one head 18.6 ms against attention_cte's 22.4; E2E BF16 41.93 -> 40.11 s)
#: and closer to the fp32 attention (rel. 8e-4 against 3.7e-3). attention_cte unrolls every query and key tile, so
#: its code grows with the square of the rows (no 720p); MAGI2_NKILIB_ATTENTION_ROWS (62464: up to 540p) for A/B
NKILIB_ATTENTION_ROWS = int(os.environ.get("MAGI2_NKILIB_ATTENTION_ROWS", "0"))
#: the longest padded sequences measured to run (rows): 720p at 25 fps for 10 s (227328 rows), with BF16 experts
#: dense, Cache-DiT or Sol (the caching allocator emptied before the decoders; with Cache-DiT, model.OFFLOAD_ROWS_BF16;
#: not both). FP8 experts (5.4 GB a rank freed): 74.5 GB of a device's 96 GB on device 0
MAX_ROWS_BF16 = 227328
MAX_ROWS_FP8 = 227328
#: Sol block-sparse attention (kernels/magi2_sol_attention.py; ``MAGI2_SOL=1``) with SGLang's MAGI-2 rules: from
#: SOL_MIN_ROWS valid rows (SGLang's min_seq_len: 720p, not 540p), the first SOL_DENSE_STEPS steps dense (the
#: cookbook's 8 x H200 profile, D4), every layer sparse
SOL_MIN_ROWS, SOL_DENSE_STEPS = 65536, 4


def _key_tail(total: int) -> int:
    """The keys at the end of a ``total``-row sequence that may be padding: ROW_MULTIPLE (the padding is shorter),
    or all but the first 128 of a one-multiple sequence."""
    return min(ROW_MULTIPLE, total - 128)


def _sequence_order(x: Tensor, rotated: Tensor) -> Tensor:
    """Rows gathered over an SP group, in sequence order. The group's gather order is the chunks in order, or
    rotated by half (:func:`mesh.sp_gather_order`; ``rotated`` [1, 1] bool says which): a blend of two static
    views keeps one graph for every rank, with no indexed copy."""
    half = x.shape[0] // 2
    # a 0 / 1 blend, not torch.where: the compiler's select fails on some shapes (NCC_IBVF027)
    flag = rotated.to(x.dtype)
    return torch.cat([x[half:], x[:half]]) * flag + x * (1 - flag)


def _dense_mlp_branch(w: Magi2NeuronLayer, inp: Tensor, p: dict, mesh: dict) -> Tensor:
    own, chunk = p["own_masks"], p["chunk_masks"]
    x = _norm(inp, w.mlp_norm, own, torch.bfloat16)
    xg = _all_gather(x, mesh["tp"], mesh_mod.TP)
    gu = xg @ w.gate_up.T  # [rows, m * 2 * f]
    f2 = w.gate_up.shape[0] // w.m
    acts = [_swiglu7(gu[:, i * f2:(i + 1) * f2]) for i in range(w.m)]
    if w.m == 1:
        hidden = acts[0].to(torch.bfloat16)
    else:
        hidden = torch.cat([a * chunk[i] for i, a in enumerate(acts)], dim=-1).to(torch.bfloat16)
    y = hidden @ w.down
    return _reduce_scatter(y, mesh["tp"], mesh_mod.TP)


def _route(biased: Tensor, top_k: int) -> Tensor:
    """The top-k mask of ``biased`` [rows, E] (fp32): above the k-th largest value, plus the first of the values
    equal to it (by expert index) up to k. Exactly k a row, as the kernel's static block count assumes, with no
    indexed copy: the ties' running count is a matmul with a triangular ones matrix."""
    kth = torch.topk(biased, top_k, dim=-1).values[:, -1:]
    above = biased > kth
    tie = (biased == kth).to(torch.bfloat16)
    upper = torch.triu(torch.ones(biased.shape[1], biased.shape[1], dtype=torch.bfloat16, device=biased.device))
    rank = torch.matmul(tie, upper).float()  # 1-based place of each tie among the row's ties
    room = top_k - above.float().sum(-1, keepdim=True)
    return above | ((tie > 0) & (rank <= room))


def _moe_branch(w: Magi2NeuronLayer, inp: Tensor, p: dict, mesh: dict, arch: Magi2Arch) -> Tensor:
    own, chunk = p["own_masks"], p["chunk_masks"]
    tp, sp = mesh["tp"], mesh["sp"]
    x = _norm(inp, w.mlp_norm, own, torch.bfloat16)
    d = arch.split_merge_size // arch.moe_heads
    fs2 = 2 * arch.shared_intermediate_size // mesh_mod.TP
    if w.fgcc:
        h = (kernels.gather_matmul_f8(x, w.moe_in, w.moe_in_scale, p["tp_ring"]) if w.f8_proj
             else kernels.gather_matmul(x, w.moe_in, p["tp_ring"]))
        u, sgu, mgu = h.split([2 * d, fs2, h.shape[1] - 2 * d - fs2], dim=-1)
    else:
        xg = _all_gather(x, tp, mesh_mod.TP)
        u, sgu, mgu = xg @ w.split.T, xg @ w.shared_gate_up.T, xg @ w.mod_gate_up.T
    # routed experts: this rank's head over every row; u [rows, 2 * d]: the TP shard's two MoE heads
    rows = u.shape[0]
    total = rows * mesh_mod.SP
    # an all-to-all sends each SP rank its head's columns of every member's rows (SP ranks 0-3 take head 0, 4-7
    # head 1)
    half = mesh_mod.SP // 2
    send = u.view(rows, 2, 1, d).expand(rows, 2, half, d).permute(1, 2, 0, 3).reshape(total, d)
    uh = _all_to_all(send, sp)
    # this rank's expert quarter is selected by a mask and the top-k by a threshold on the biased scores (the k-th
    # largest): dense element-wise work in place of indexed copies (gather / scatter / index_select run as
    # software-DGE DMAs). The device runs the fused router kernel, the host its torch form.
    packed = None
    if hasattr(w, "router_split"):
        pack = w.fp8 and kernels.expert_w8a8()
        aff = kernels.router(uh, w.router_split, w.router_bias, p["quarter_cols"], arch.top_k, arch.route_scale,
                             pack=pack)
        if pack:
            aff, packed = aff
    else:
        scores = torch.sigmoid(uh.float() @ w.router.T)  # [Lp, E]
        chosen = _route(scores + w.router_bias, arch.top_k)
        probs = torch.where(chosen, scores, torch.zeros_like(scores))
        probs = probs * (arch.route_scale / probs.sum(-1, keepdim=True).clamp_min(1e-12))
        quarters = arch.num_experts // w.expert_gate_up.shape[0]
        aff = (probs.view(total, quarters, -1) * p["expert_quarter_mask"]).sum(1)
    scales = (w.expert_gate_up_scale, w.expert_down_scale) if w.fp8 else (None, None)
    routed = kernels.routed_experts(uh, aff, w.expert_gate_up, w.expert_down, *scales, packed=packed).to(torch.bfloat16)
    # back: member j's rows of every rank's partial sums; the first half of the group holds head 0's quarters, the
    # second head 1's
    parts = _all_to_all(routed, sp).view(2, mesh_mod.SP // 2, rows, d).float().sum(1)
    routed = parts.permute(1, 0, 2).reshape(rows, 2 * d).to(torch.bfloat16)
    shared = _swiglu7(sgu).to(torch.bfloat16)
    f2 = mgu.shape[1] // NUM_MODALITY
    specific = torch.cat([_swiglu7(mgu[:, i * f2:(i + 1) * f2]) * chunk[i] for i in range(NUM_MODALITY)],
                         dim=-1).to(torch.bfloat16)
    if w.fgcc:
        y = kernels.matmul_scatter(torch.cat([routed, shared, specific], dim=-1), w.moe_out)
    else:
        y = _reduce_scatter(routed @ w.merge + (shared @ w.shared_down + specific @ w.mod_down), tp, mesh_mod.TP)
    return y


def layer_forward(w: Magi2NeuronLayer, s: Tensor, p: dict, mesh: dict, arch: Magi2Arch) -> Tensor:
    """One layer on this rank's residual rows ``s`` [r, n * c] bf16."""
    n = arch.num_stream
    s = s.view(s.shape[0], n, -1)
    h_post, h_res, inp = _mhc_pre(s, getattr(w, "mhc_attn", None), w.mhc_attn_bias, p["own_masks"], n, getattr(w, "mhc_attn_t", None))
    s = _mhc_post(s, _attention_branch(w, inp, p, mesh), h_post, h_res)
    h_post, h_res, inp = _mhc_pre(s, getattr(w, "mhc_mlp", None), w.mhc_mlp_bias, p["own_masks"], n, getattr(w, "mhc_mlp_t", None))
    branch = _moe_branch(w, inp, p, mesh, arch) if w.moe else _dense_mlp_branch(w, inp, p, mesh)
    s = _mhc_post(s, branch, h_post, h_res)
    return s.flatten(1)


def embed_forward(x: Tensor, time_features: Tensor, text_rows: Tensor, masks: list[Tensor], video_w: Tensor,
                  video_b: Tensor, audio_w: Tensor, audio_b: Tensor) -> Tensor:
    """MAGI-2's PreAdapter on this rank's rows: x [r, 64] fp32 latents, time_features [r, T] fp32, text_rows
    [r, n * c] bf16 (the request's text embedding of each text row, zeros elsewhere) -> [r, n * c] bf16."""
    video = (x[:, :video_w.shape[1]] @ video_w.T + video_b).to(torch.bfloat16)
    audio = (x[:, :audio_w.shape[1]] @ audio_w.T + audio_b).to(torch.bfloat16)
    out = video * masks[VIDEO].to(torch.bfloat16) + audio * masks[AUDIO].to(torch.bfloat16) + text_rows
    width = time_features.shape[-1]
    return torch.cat([time_features.to(torch.bfloat16), out[:, width:]], dim=-1)


def post_forward(s: Tensor, masks: list[Tensor], final_video: Tensor, final_audio: Tensor, world, order: Tensor
                 ) -> Tensor:
    """MAGI-2's PostAdapter on this rank's rows, then every rank's rows in sequence order: [Lp, 64] fp32."""
    x = _rms(s.float())
    video = x @ final_video.T
    audio = x @ final_audio.T
    width = final_audio.shape[0]
    video = torch.nn.functional.pad(video, (0, width - video.shape[1]))
    out = video * masks[VIDEO] + audio * masks[AUDIO]
    gathered = _all_gather(out, world, mesh_mod.WORLD)
    return gathered.index_select(0, order)


def text_embed_forward(text: Tensor, weight: Tensor, bias: Tensor, world) -> Tensor:
    """Every text row's embedding [n, n_stream * c] bf16 from the request's text features [n, 5120] fp32, each rank
    computing its 1/64 of the columns (weight [cols, 5120], bias [cols])."""
    y = text @ weight.T + bias
    gathered = _all_gather(y, world, mesh_mod.WORLD).view(mesh_mod.WORLD, text.shape[0], -1)
    return gathered.transpose(0, 1).reshape(text.shape[0], -1).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# RoPE (MAGI-2's FourierRope over the 4-axis coords)
# ---------------------------------------------------------------------------


def rope_tables(coords: Tensor, rope_dim: int) -> tuple[Tensor, Tensor]:
    """coords [L, 10] (text position, t, h, w, T, H, W, ref_T, ref_H, ref_W) -> (cos, sin) [L, rope_dim / 2].

    MAGI-2's rope covers ``hidden_size // num_heads_q`` = 96 of a head's 128 features (rope_dim / 8 bands an axis)."""
    n = rope_dim // 8
    bands = 1.0 / (10000.0 ** (torch.arange(0, n, dtype=torch.int64).to(torch.float32) / n))
    coords = coords.float()
    thw, sizes, refs = coords[:, 1:4], coords[:, 4:7], coords[:, 7:10]
    scales = (refs - 1) / (sizes - 1)
    scales[(refs == 1) & (sizes == 1)] = 1
    centers = (sizes - 1) / 2
    centers[:, 0] = 0
    pos = torch.cat([coords[:, :1], (thw - centers) * scales], dim=-1)
    proj = (pos.unsqueeze(-1) * bands).flatten(1)
    return proj.cos(), proj.sin()


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------


class _Checkpoint:
    """The released checkpoint's safetensors, read by slices (each rank reads only its shards' bytes)."""

    def __init__(self, path: str):
        from safetensors import safe_open

        self._open = safe_open
        self.path = path
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            self.index = json.load(f)["weight_map"]
        self._files = {}

    def _file(self, name: str):
        shard = self.index[name]
        if shard not in self._files:
            self._files[shard] = self._open(os.path.join(self.path, shard), framework="pt")
        return self._files[shard]

    def get(self, name: str) -> Tensor:
        return self._file(name).get_tensor(name)

    def has(self, name: str) -> bool:
        return name in self.index

    def rows(self, name: str, start: int, end: int) -> Tensor:
        return self._file(name).get_slice(name)[start:end]

    def slice(self, name: str):
        return self._file(name).get_slice(name)

    def close(self) -> None:
        self._files.clear()


def _rows_of(ckpt: _Checkpoint, name: str, m: int, ranges: list[tuple[int, int]]) -> Tensor:
    """For each of the ``m`` modality blocks of tensor ``name`` [m * out, ...], rows ``ranges`` of the block,
    stacked (read by slices)."""
    sl = ckpt.slice(name)
    out = sl.get_shape()[0] // m
    return torch.cat([sl[i * out + a:i * out + b] for i in range(m) for a, b in ranges])


def _cols_t(ckpt: _Checkpoint, name: str, m: int, start: int, end: int) -> Tensor:
    """For each modality block [out, in] of tensor ``name`` [m * out, in], columns [start, end) transposed,
    stacked along K: [m * (end - start), out]."""
    sl = ckpt.slice(name)
    out = sl.get_shape()[0] // m
    return torch.cat([sl[i * out:(i + 1) * out, start:end].T for i in range(m)]).contiguous()


def load_layer(ckpt: _Checkpoint, arch: Magi2Arch, layer: int, rank: int, device) -> Magi2NeuronLayer:
    t, s = mesh_mod.tp_shard_of(rank), mesh_mod.sp_index_of(rank)
    w = Magi2NeuronLayer(arch, layer)
    m = w.m
    pre = f"block.layers.{layer}."
    d, H = arch.head_dim, arch.num_heads_q // mesh_mod.TP
    q0, kv0 = arch.num_heads_q * d, arch.num_heads_kv * d

    def put(name, tensor, dtype=None):
        w.add(name, tensor.to(dtype or tensor.dtype).contiguous().to(device))

    # the mHC projections: on the device, only the fused pre pass's split weights (the same bytes as the fp32)
    for name in ("mhc_attn", "mhc_mlp"):
        proj = ckpt.get(pre + name + ".proj.weight")
        if str(device) != "cpu":
            put(name + "_t", kernels.split_mhc_weight(proj))
        else:
            put(name, proj)
    put("mhc_attn_bias", ckpt.get(pre + "mhc_attn.bias"))
    put("mhc_mlp_bias", ckpt.get(pre + "mhc_mlp.bias"))
    put("attn_norm", ckpt.get(pre + "attention.pre_norm.weight").view(m, -1))
    put("q_norm", ckpt.get(pre + "attention.q_norm.weight").view(m, -1))
    put("k_norm", ckpt.get(pre + "attention.k_norm.weight").view(m, -1))
    # FGCC (the MoE layers, on the device): the TP gather runs inside the matmul after it, the reduce-scatter
    # inside the one before it, each with one fused [K, N] weight
    w.fgcc = m == 1 and torch.device(device).type != "cpu"
    # an FP8 checkpoint's gathers (qkv_g, moe_in) on the e4m3 double-row matmul, a scale an output column (540p:
    # 2.72 -> 1.79 ms and 3.96 -> 2.22 ms a layer; MAGI2_F8_PROJ=0 keeps them BF16 for A/B). The reduce-scatters
    # (proj, moe_out) stay BF16: they are bound by the collective, an FP8 matmul gains 1%.
    w.f8_proj = (w.fgcc and ckpt.has(pre + "mlp.moe_mlp.W_gate_up.scale")
                 and os.environ.get("MAGI2_F8_PROJ", "1") == "1")

    def put_gather(name, tensor):
        if w.f8_proj:
            # zero columns to a multiple of 32: each LNC program's last 512-column group a multiple of 16 wide
            # (the double-row matmul's moving operand)
            tensor = torch.nn.functional.pad(tensor, (0, -tensor.shape[1] % 32))
            q, scale = kernels.quantize_fp8(tensor, 0)  # [K, N], a scale a column
            put(name, q.view(torch.uint8))
            put(name + "_scale", scale.view(1, -1))
        else:
            put(name, tensor)

    linear_g = _rows_of(ckpt, pre + "attention.linear_g.weight", m, [(H * t, H * (t + 1))])
    qkv = _rows_of(ckpt, pre + "attention.linear_qkv.weight", m, [(H * d * t, H * d * (t + 1)), (q0 + d * t, q0 + d * (t + 1)),
                                 (q0 + kv0 + d * t, q0 + kv0 + d * (t + 1))])
    if w.fgcc:
        put_gather("qkv_g", torch.cat([qkv, linear_g.to(qkv.dtype)]).T)  # [c, (H + 2) * d + H]
    else:
        put("linear_g", linear_g)
        put("qkv", qkv)
    del qkv, linear_g
    put("proj", _cols_t(ckpt, pre + "attention.linear_proj.weight", m, H * d * t, H * d * (t + 1)))
    put("sink", ckpt.get(pre + "attention.sinks")[H * t + s:H * t + s + 1])
    # the blocked attention's bound of every key's norm (RMS-normed keys: sqrt(D) * max|k_norm|), an input so the
    # layers share one graph
    put("k_bound", torch.tensor([kernels.key_bound(ckpt.get(pre + "attention.k_norm.weight"), d)]))
    if not w.moe:
        f = arch.intermediate_size // mesh_mod.TP
        put("mlp_norm", ckpt.get(pre + "mlp.pre_norm.weight").view(m, -1))
        put("gate_up", _rows_of(ckpt, pre + "mlp.gate_up_proj.weight", m,
                                [(f * t, f * (t + 1)), (arch.intermediate_size + f * t,
                                                        arch.intermediate_size + f * (t + 1))]))
        put("down", _cols_t(ckpt, pre + "mlp.down_proj.weight", m, f * t, f * (t + 1)))
        return w
    M = NUM_MODALITY
    put("mlp_norm", ckpt.get(pre + "mlp.pre_norm.weight").view(M, -1))
    width = arch.split_merge_size // mesh_mod.TP
    split = ckpt.rows(pre + "mlp.split_linear.weight", width * t, width * (t + 1))
    merge = _cols_t(ckpt, pre + "mlp.merge_linear.weight", 1, width * t, width * (t + 1))
    fs = arch.shared_intermediate_size // mesh_mod.TP
    shared_gate_up = _rows_of(ckpt, pre + "mlp.shared_gate_up_proj.weight", 1,
                              [(fs * t, fs * (t + 1)), (arch.shared_intermediate_size + fs * t,
                                                        arch.shared_intermediate_size + fs * (t + 1))])
    shared_down = _cols_t(ckpt, pre + "mlp.shared_down_proj.weight", 1, fs * t, fs * (t + 1))
    fm = arch.modality_intermediate_size // mesh_mod.TP
    mod_gate_up = _rows_of(ckpt, pre + "mlp.modality_gate_up_proj.weight", M,
                           [(fm * t, fm * (t + 1)), (arch.modality_intermediate_size + fm * t,
                                                     arch.modality_intermediate_size + fm * (t + 1))])
    mod_down = _cols_t(ckpt, pre + "mlp.modality_down_proj.weight", M, fm * t, fm * (t + 1))
    if w.fgcc:
        # in: [split | shared gate, up | each modality's gate, up]; out: [merge; shared down; modality downs]
        put_gather("moe_in", torch.cat([split, shared_gate_up, mod_gate_up]).T)
        put("moe_out", torch.cat([merge, shared_down, mod_down]))
    else:
        for name, tensor in (("split", split), ("merge", merge), ("shared_gate_up", shared_gate_up),
                             ("shared_down", shared_down), ("mod_gate_up", mod_gate_up), ("mod_down", mod_down)):
            put(name, tensor)
    del split, merge, shared_gate_up, shared_down, mod_gate_up, mod_down
    # this rank's MoE head (2t + s // 4) and its quarter (s % 4) of the head's experts
    E = arch.num_experts
    head, quarter = 2 * t + s // 4, s % 4
    local = E // 4
    router = ckpt.rows(pre + "mlp.moe_mlp.router.weight", head * E, (head + 1) * E)
    bias = ckpt.rows(pre + "mlp.moe_mlp.router.expert_bias", head * E, (head + 1) * E)
    if torch.device(device).type != "cpu":
        put("router_split", kernels.split_router_weight(router))
    else:
        put("router", router)
    put("router_bias", bias)
    f = arch.expert_intermediate_size

    def experts(name):
        first = head * E + quarter * local
        return ckpt.rows(name, first, first + local)

    gate_up = experts(pre + "mlp.moe_mlp.W_gate_up")  # [e, 2f, d] gate rows, then up
    down = experts(pre + "mlp.moe_mlp.W_down")  # [e, d, f]
    gate_up, down = gate_up.view(local, 2, f, -1).permute(0, 3, 1, 2), down.transpose(1, 2)  # [e, d, 2, f], [e, f, d]
    w.fp8 = ckpt.has(pre + "mlp.moe_mlp.W_gate_up.scale")
    if w.fp8:
        # an FP8 checkpoint (convert_fp8.py): the bits as uint8 (the kernel reads them as Trn2's e4m3)
        gu_s = experts(pre + "mlp.moe_mlp.W_gate_up.scale").view(local, 2, f)
        put("expert_gate_up_scale", gu_s if str(device) == "cpu" else kernels.kernel_scale_layout(gu_s))
        put("expert_down_scale", experts(pre + "mlp.moe_mlp.W_down.scale"))  # [e, d]
        gate_up, down = gate_up.contiguous().view(torch.uint8), down.contiguous().view(torch.uint8)
    put("expert_gate_up", gate_up)
    put("expert_down", down)
    return w


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


@dataclass
class StepPlan:
    """One request's per-rank inputs that stay the same over its denoising steps."""

    total: int
    valid: int
    start: int
    end: int
    tensors: dict
    text_rows: Tensor
    post_order: Tensor
    #: Sol block-sparse attention from this step on (None: dense every step)
    sol_from: int | None = None


class Magi2NeuronDiT(nn.Module):
    """MAGI-2 Base's DiT for SGLang's ``Magi2BaseDenoisingStage``: ``prepare_step_plan`` once a request, then
    ``forward(x, time_features=..., step_plan=...)`` every step, returning every row's velocity [Lp, 64] fp32."""

    #: the stage pads the sequence to a multiple of this
    size = ROW_MULTIPLE

    def __init__(self, path: str, device, num_layers: int | None = None):
        super().__init__()
        self.arch = Magi2Arch.from_checkpoint(path)
        self.device = device
        self.mesh = mesh_mod.build()
        if torch.device(device).type != "cpu":
            kernels._device()  # wrap the NKI kernels before any graph traces them
        self.rank = self.mesh.rank
        layers = self.arch.num_layers if num_layers is None else num_layers
        t0 = time.time()
        ckpt = _Checkpoint(path)
        self.layers = nn.ModuleList([load_layer(ckpt, self.arch, i, self.rank, device) for i in range(layers)])
        #: the longest sequence that fits a rank's HBM (measured): FP8 experts leave room for 720p and references
        self.fp8 = any(w.fp8 for w in self.layers)
        self.max_rows = MAX_ROWS_FP8 if self.fp8 else MAX_ROWS_BF16
        self._load_adapters(ckpt)
        ckpt.close()
        logger.info("MAGI-2 DiT rank %d: %d layers loaded in %.1f s", self.rank, layers, time.time() - t0)
        local = self.arch.num_experts // 4
        s = self.mesh.sp_index
        self._constants = {
            "expert_quarter_mask": (torch.arange(4) == s % 4).float().view(1, 4, 1).to(device),
            "quarter_cols": (torch.arange(self.arch.num_experts) // local == s % 4).float().view(1, -1).to(device),
            # the SP gather's chunk order is rotated by half (mesh.sp_gather_order)
            "sp_rotated": torch.tensor([[self._sp_rotated()]], device=device),
            # the FGCC gathers' ring: this rank's index in its TP group (its TP shard), then the ranks after it
            "tp_ring": ((self.mesh.tp_shard + torch.arange(mesh_mod.TP)) % mesh_mod.TP
                        ).to(torch.int32).view(1, -1).to(device),
        }
        self._graphs = {}

    def _sp_rotated(self) -> bool:
        order = mesh_mod.sp_gather_order(self.mesh.tp_shard)
        half = mesh_mod.SP // 2
        if order == list(range(mesh_mod.SP)):
            return False
        if order == list(range(half, mesh_mod.SP)) + list(range(half)):
            return True
        raise ValueError(f"SP gather order {order} is neither the chunks in order nor rotated by half")

    def _load_adapters(self, ckpt: _Checkpoint) -> None:
        dev = self.device
        self.video_w = ckpt.get("pre_adapter.video_embedder.weight").to(dev)
        self.video_b = ckpt.get("pre_adapter.video_embedder.bias").to(dev)
        self.audio_w = ckpt.get("pre_adapter.audio_embedder.weight").to(dev)
        self.audio_b = ckpt.get("pre_adapter.audio_embedder.bias").to(dev)
        cols = self.arch.hidden_size * self.arch.num_stream // mesh_mod.WORLD
        self.text_w = ckpt.rows("pre_adapter.text_embedder.weight", cols * self.rank, cols * (self.rank + 1)).to(dev)
        self.text_b = ckpt.get("pre_adapter.text_embedder.bias")[cols * self.rank:cols * (self.rank + 1)].to(dev)
        self.final_video = ckpt.get("post_adapter.final_linear_video.weight").to(dev)
        self.final_audio = ckpt.get("post_adapter.final_linear_audio.weight").to(dev)

    # graphs, one set per Lp

    def _graph(self, kind: str, total: int):
        from sglang_neuron.diffusion.models.magi2.graphs import compile_graph

        key = (kind, total)
        graph = self._graphs.get(key)
        if graph is not None:
            return graph
        consts = {"tp": self.mesh.tp_group, "sp": self.mesh.sp_group}
        arch, world = self.arch, self.mesh.world_group
        if kind == "layer":
            def fn(w, s, p):
                return layer_forward(w, s, p, consts, arch)
        elif kind == "layer_sol":
            sol_consts = {**consts, "sol": True}

            def fn(w, s, p):
                return layer_forward(w, s, p, sol_consts, arch)
        elif kind == "embed":
            fn = embed_forward
        elif kind == "post":
            def fn(s, masks, final_video, final_audio, order):
                return post_forward(s, masks, final_video, final_audio, world, order)
        elif kind == "text":
            def fn(text, weight, bias):
                return text_embed_forward(text, weight, bias, world)
        else:
            raise KeyError(kind)
        import torch._dynamo

        # the layer graph: one per layer kind (dense one-weight-a-modality, MoE), shared by its layers
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        graph = self._graphs[key] = compile_graph(fn, COMPILER_ARGS, f"DiT {kind} graph for {total} rows")
        return graph

    # per request

    @torch.no_grad()
    def prepare_step_plan(self, text: Tensor, coords: Tensor, modality: Tensor, valid: int, **_) -> StepPlan:
        total = int(modality.shape[0])
        if total % ROW_MULTIPLE or not 0 < valid - (total - _key_tail(total)) <= _key_tail(total):
            raise ValueError(f"MAGI-2 on Neuron needs the {valid} valid rows padded by less than {ROW_MULTIPLE} to a "
                             f"multiple of it, got {total}")
        dev, rank = self.device, self.rank
        modality = modality.cpu().long()
        coords = coords.cpu()
        start, end = mesh_mod.own_rows(rank, total)
        chunk_rows = total // mesh_mod.SP
        c = self.mesh.chunk
        cstart = c * chunk_rows

        def masks(rows):
            return [(rows == m).float().unsqueeze(1).to(dev) for m in range(NUM_MODALITY)]

        cos, sin = rope_tables(coords[cstart:cstart + chunk_rows], self.arch.rope_dim)
        tensors = {
            "own_masks": masks(modality[start:end]),
            "chunk_masks": masks(modality[cstart:cstart + chunk_rows]),
            "cos": cos.to(dev),
            "sin": sin.to(dev),
            # the valid keys among the last _key_tail rows (the padding is at the end, shorter than that)
            "tail_used": torch.tensor([valid - (total - _key_tail(total))], dtype=torch.int32).to(dev),
            **self._constants,
        }
        if total > NKILIB_ATTENTION_ROWS:
            # the blocked attention: which of the TP group's rows are real keys, and how many are padding in all
            tensors["key_keep"] = ((cstart + torch.arange(chunk_rows)) < valid).to(torch.bfloat16).unsqueeze(1).to(dev)
            tensors["n_pad"] = torch.tensor([[float(total - valid)]]).to(dev)
        sol_from = None
        if total > NKILIB_ATTENTION_ROWS and valid >= SOL_MIN_ROWS and os.environ.get("MAGI2_SOL", "0") == "1":
            # Sol (SGLang's magi2_sol_attn): the key tiles / query blocks holding a text or audio row, in this TP
            # shard's SP gather order (the attention's row order)
            order = mesh_mod.sp_gather_order(self.mesh.tp_shard)
            rows = torch.cat([torch.arange(ch * chunk_rows, (ch + 1) * chunk_rows) for ch in order])
            prot = ((modality[rows] == AUDIO) | (modality[rows] == TEXT)) & (rows < valid)
            tensors["sol_prot_k"] = prot.view(-1, kernels.SOL_KT).any(1).to(dev)
            tensors["sol_prot_q"] = prot.view(-1, kernels.SOL_QB).any(1).to(dev)
            sol_from = SOL_DENSE_STEPS
        # text rows: the request's text embedding (each rank 1/64 of the columns), then this rank's rows of it
        is_text = modality == TEXT
        n_text = int(is_text.sum())
        if text.shape[0] != n_text:
            raise ValueError(f"{text.shape[0]} text feature rows for {n_text} text rows")
        bucket = max(TEXT_ROWS, -(-n_text // 128) * 128)  # one graph for every prompt up to TEXT_ROWS
        feats = torch.zeros(bucket, text.shape[1], dtype=torch.float32)
        feats[:n_text] = text.float().cpu()
        emb = self._graph("text", bucket)(feats.to(dev), self.text_w, self.text_b)
        ordinal = torch.cumsum(is_text.long(), 0) - 1
        # a row that is not text takes the zero row appended after the n_text embeddings
        own_text = torch.where(is_text[start:end], ordinal[start:end], torch.full((end - start,), n_text))
        emb = torch.cat([emb[:n_text], emb.new_zeros(1, emb.shape[1])])
        text_rows = emb.index_select(0, own_text.to(dev))
        ranges = mesh_mod.world_gather_order(total)
        position = torch.empty(total, dtype=torch.long)
        offset = 0
        for a, b in ranges:
            position[a:b] = torch.arange(offset, offset + (b - a))
            offset += b - a
        return StepPlan(total=total, valid=valid, start=start, end=end, tensors=tensors, text_rows=text_rows,
                        post_order=position.to(dev), sol_from=sol_from)

    @torch.no_grad()
    def forward(self, x: Tensor, *args, time_features: Tensor = None, step_plan: StepPlan = None, cache_dit=None,
                step: int = 0, **kwargs):
        if step_plan is None:
            # SGLang's plain call: forward(x, text, coords, modality, time_features, valid)
            text, coords, modality, time_features, valid = args
            step_plan = self.prepare_step_plan(text, coords, modality, valid)
        plan, dev = step_plan, self.device
        p = plan.tensors
        x_own = x[plan.start:plan.end].float().to(dev)
        t_own = time_features[plan.start:plan.end].float().to(dev)
        s = self._graph("embed", plan.total)(x_own, t_own, plan.text_rows, p["own_masks"], self.video_w,
                                                self.video_b, self.audio_w, self.audio_b)
        sol = plan.sol_from is not None and step >= plan.sol_from
        layer_graph = self._graph("layer_sol" if sol else "layer", plan.total)
        if cache_dit is None:
            for layer in self.layers:
                s = layer_graph(layer, s, p)
        else:  # Cache-DiT: the first Fn / last Bn layers every step, the middle ones on the computed steps only
            s = cache_dit.run_layers(self.layers, lambda w, s: layer_graph(w, s, p), s, p["own_masks"])
        out = self._graph("post", plan.total)(s, p["own_masks"], self.final_video, self.final_audio,
                                                 plan.post_order)
        return out.to(x.device)
