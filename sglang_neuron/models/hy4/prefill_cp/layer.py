# SPDX-License-Identifier: Apache-2.0
"""Hy4's decoder layers on the TP4 x CP16 prefill layout (layout.py).

A rank holds the residual streams of its ``R = n / 64`` residual rows. Per layer:

1. attention input: the iHC pre and input norm on the residual rows, then a TP all-gather to the CP rows (``Q = n /
   16``); every TP rank projects the CP rows (q_a / kv_a replicated) and its 16 heads' queries (q_b, w_uk);
2. KV: TP rank ``t`` writes the packed rows (kv_rows.py) of sub-block ``t`` of each block; every TP rank writes the CP
   rows' index keys (full layers);
3. indexer (full layers): the CP index's keys of the context are CP all-gathered into position order, and each query
   row's top ``index_topk`` positions are selected over them (exact top-k), the query rows split over the TP group;
   a shared layer reuses the last full layer's selection;
4. attention: the context's packed rows are CP and then TP all-gathered (the context layout of ``context_rows``); the
   TP group reshards its heads into queries (each rank: every head of ``Q / 4`` queries), attends each query over its
   selected positions with the head's sink in the softmax (one local softmax, no merge) and reshards back;
5. the value up-projection, the sigmoid gate and the rank's o_proj columns, and a TP reduce-scatter to the residual
   rows; the iHC post;
6. MLP: the iHC pre and post-attention norm on the residual rows; MoE: routing on the residual rows, a world
   all-gather of the rows and their choices, CP index ``c``'s 16 experts (each sliced over the TP group on the
   intermediate dimension) over the tokens routed to them, a world reduce-scatter; the shared expert (and layer 0's
   dense MLP) at TP4 over the CP rows; the iHC post.

The attention and indexer cores take device kernels through ``Kernels`` (a hook the launcher fills); without them they
run as torch ops (the reference: slow, for checks at small sizes)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang_neuron.models.hy4 import weights as W
from sglang_neuron.models.hy4.config import DTYPE, Hy4Config
from sglang_neuron.models.hy4.prefill_cp import kv_rows as KR
from sglang_neuron.models.hy4.prefill_cp import layout as L
from sglang_neuron.utils.weight_loader import SafetensorsWeightLoader, get_weight_loader, set_weight_loader

MASKED = -1.0e30
# profiling only (wrong results): HY4CP_ABLATE=experts,moe,attn,index,ctx skips those parts of every layer
import os as _os

_ABLATE = set(filter(None, _os.environ.get("HY4CP_ABLATE", "").split(",")))
# accuracy A/B only: HY4CP_KV_BF16=1 keeps the MLA rows as bf16 [latent, k_pe] (576 wide, no FP8, no clamp) and runs
# the attention as torch ops over them; HY4CP_IDX_BF16=1 scores the indexer in torch over the bf16 keys (exact top-k)
KV_BF16 = _os.environ.get("HY4CP_KV_BF16", "0") == "1"
IDX_BF16 = _os.environ.get("HY4CP_IDX_BF16", "0") == "1"
# the block-FP8 gate / o_proj: XLA dequant + matmul (default; 64 ranks, 16K: groups 60 ms vs 75-79 with the kernel,
# which in the group program costs ~4 ms a layer) or HY4CP_LINEAR=kernel (fp8_block_linear)
LINEAR_XLA = _os.environ.get("HY4CP_LINEAR", "xla") == "xla"
# the context gathers in pieces of this many tokens (Kernels.extras ctx_gather / key_gather: HY4CP_LIVE_GATHER=1), only
# the pieces that hold a live position of the step: a big context bucket costs what its live context costs
PIECE_TOKENS = int(_os.environ.get("HY4CP_PIECE_TOKENS", "16384"))


def context_pieces(ctx_pages: int, kern=None) -> int:
    """The piece count of a context bucket's gathers: 1 without the live-gather kernels."""
    if kern is not None and "ctx_gather" not in kern.extras:
        return 1
    return max(1, ctx_pages * L.GRANULE // PIECE_TOKENS)


# -- collectives -------------------------------------------------------------------------------------------------------
class Comm:
    """The step's collectives on its three groups (torch.distributed process groups; None: one rank, identity)."""

    def __init__(self, tp_pg=None, cp_pg=None, world_pg=None, tp: int = L.TP, cp: int = L.CP):
        self.tp_pg, self.cp_pg, self.world_pg = tp_pg, cp_pg, world_pg
        self.tp, self.cp = tp, cp

    @staticmethod
    def _gather(pg, x, dim=0):
        if pg is None:
            return x
        import torch.distributed._functional_collectives as funcol

        dim = dim % x.dim()
        return funcol.all_gather_tensor(x.movedim(dim, 0).contiguous(), 0, pg).movedim(0, dim)

    @staticmethod
    def _scatter(pg, x, dim=0):
        if pg is None:
            return x
        import torch.distributed._functional_collectives as funcol

        dim = dim % x.dim()
        return funcol.reduce_scatter_tensor(x.movedim(dim, 0).contiguous(), "sum", 0, pg).movedim(0, dim)

    def tp_gather(self, x, dim=0):
        return self._gather(self.tp_pg, x, dim)

    def tp_scatter(self, x, dim=0):
        return self._scatter(self.tp_pg, x, dim)

    def cp_gather(self, x, dim=0):
        return self._gather(self.cp_pg, x, dim)

    def world_gather(self, x, dim=0):
        return self._gather(self.world_pg, x, dim)

    def tp_max(self, x):
        if self.tp_pg is None:
            return x
        import torch.distributed._functional_collectives as funcol

        return funcol.all_reduce(x, "max", self.tp_pg)

    def world_scatter(self, x, dim=0):
        return self._scatter(self.world_pg, x, dim)


@dataclass
class Kernels:
    """Device kernels of the attention and indexer cores (None: torch ops), and the fp8 -> bf16 bitcast the KV pack
    needs on the device.

    ``indexer(q [Qi, ih, idim] bf16, keys [K, idim] fp8, w [Qi, ih] fp32, qpos, qvalid [Qi] int32, vcs [1] int32)``
    -> [Qi, index_topk] int32 positions (rows with fewer eligible keys: any positions, the attention masks them).
    ``attention(context [K, 320] bf16 words, sel [Qa, topk] int32, q_abs [Qa, heads, 512], q_rope [Qa, heads, 64],
    qpos, qvalid [Qa] int32, vcs [1] int32, sinks [heads] fp32, scale)`` -> [Qa, heads, 512] bf16."""

    indexer: Optional[Callable] = None
    attention: Optional[Callable] = None
    # ``moe(x [n, H] bf16, aff [n, E] fp32, tpti, b2e, cond, gate_up [E, H, 2, I] bf16, down [E, I, H] bf16, B, limit)``
    # -> [n, H] bf16: the weights-outer routed experts over the block list of moe_map.blockwise_mapping
    moe: Optional[Callable] = None
    # ``linear(x [rows, in] bf16, w [in, out] FP8, s [in / 128, out / 128] fp32)`` -> [rows, out] bf16: a block-FP8
    # projection dequantized in SBUF
    linear: Optional[Callable] = None
    bitcast: Optional[Callable] = None
    extras: dict = field(default_factory=dict)


# -- the step's addressing ---------------------------------------------------------------------------------------------
def rope_cos_sin(positions, inv_freq):
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(DTYPE), emb.sin().to(DTYPE)


def rotate(x, cos, sin):
    shape = [cos.shape[0]] + [1] * (x.dim() - 2) + [cos.shape[1]]
    c, s = cos.view(shape), sin.view(shape)
    half = x.shape[-1] // 2
    return x * c + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * s


def build_step(positions, table, valid_len, rank, inv_freq, *, n: int, ctx_pages: int):
    """The step's per-rank addressing (graph ops; ``rank`` int64 [1]).

    positions [n] int (chunk order, padding rows continuing past the request), table [W] int32 (the request's pages,
    -1 past them), valid_len [1] int (the chunk's real rows). ``ctx_pages``: the context bucket's pages (each 512
    tokens: one block on every CP index), static."""
    dev = positions.device
    rank = rank.reshape(1).to(torch.int64)
    c = torch.div(rank, L.TP, rounding_mode="trunc")
    t = rank - c * L.TP
    q = n // L.CP
    r = q // L.TP
    cprow = L.cp_rows_t(n, c, dev)  # [Q] chunk rows of this CP index
    pos = positions.to(torch.int64).index_select(0, cprow)
    res = torch.arange(r, dtype=torch.int64, device=dev) + t * r  # this rank's residual rows among the CP rows
    kv = L.kv_rows_of(n, 0).to(dev) + t * L.SUB  # the CP rows whose packed row this rank writes
    cos, sin = rope_cos_sin(pos, inv_freq)
    lat_slots = L.latent_slots_t(pos.index_select(0, kv), table, t)
    idx_slots = L.index_slots_t(pos, table)
    pages = table.reshape(-1)[:ctx_pages].to(torch.int64).clamp(min=0)
    lat_ctx = (pages[:, None] * L.SUB + torch.arange(L.SUB, device=dev)[None, :]).reshape(-1)
    idx_ctx = (pages[:, None] * L.BLOCK + torch.arange(L.BLOCK, device=dev)[None, :]).reshape(-1)
    real_cp = (cprow < valid_len.reshape(1).to(torch.int64)).to(torch.int32)
    first = pos[:1] - cprow[:1]  # the chunk's first position (its prior)
    vcs = (first + valid_len.reshape(1).to(torch.int64)).to(torch.int32)
    # the pieces holding a live position (the same on every rank): ceil(vcs / piece), at least 1
    live = torch.div(vcs.to(torch.int64) + (PIECE_TOKENS - 1), PIECE_TOKENS, rounding_mode="trunc").clamp(min=1)
    return dict(live_pieces=live.to(torch.int32), c=c, t=t, cprow=cprow, res=res, kv=kv, pos=pos.to(torch.int32), cos=cos, sin=sin, lat_slots=lat_slots,
                idx_slots=idx_slots, lat_ctx=lat_ctx, idx_ctx=idx_ctx, real_cp=real_cp,
                real_res=real_cp.index_select(0, res).to(torch.float32), vcs=vcs)


def context_row(positions, ctx_pages: int, pieces: int = 1):
    """The row of each logical position in the gathered context: ``[pieces, TP, CP, ctx_pages / pieces, SUB]`` rows
    (each piece the TP all-gather of the CP all-gather of each rank's ``[ctx_pages / pieces, SUB]`` local rows; one
    piece without the live-gather kernels)."""
    p = positions.to(torch.int64)
    s = torch.div(p, L.BLOCK, rounding_mode="trunc")
    ib = p - s * L.BLOCK
    t = torch.div(ib, L.SUB, rounding_mode="trunc")
    j = ib - t * L.SUB
    k = torch.div(s, L.CP, rounding_mode="trunc")
    c = s - k * L.CP
    per = ctx_pages // pieces
    piece = torch.div(k, per, rounding_mode="trunc")
    return (((piece * L.TP + t) * L.CP + c) * per + (k - piece * per)) * L.SUB + j


# -- weights -----------------------------------------------------------------------------------------------------------
def _tp_rank(loader: SafetensorsWeightLoader) -> SafetensorsWeightLoader:
    """``loader`` at the TP rank (the load passes the global rank)."""
    return SafetensorsWeightLoader(transform=lambda slices, rank: loader.load(slices, rank % L.TP))


def _q_a_shard(q_lora: int):
    """q_a_proj [q_lora, H]: this TP rank's output rows as [H, q_lora / TP]."""
    w = q_lora // L.TP
    return SafetensorsWeightLoader(transform=lambda sl, rank: sl[0][(rank % L.TP) * w:(rank % L.TP + 1) * w].t())


def _kv_a_shard(latent: int, rope: int):
    """kv_a_proj_with_mqa [latent + rope, H] (RoPE rows in halves order, as weights.kv_a_loader): this TP rank's
    latent rows [t latent / TP, ...) then its RoPE rows [t rope / TP, ...) as [H, (latent + rope) / TP]."""
    lw, rw = latent // L.TP, rope // L.TP

    def transform(sl, rank):
        t = rank % L.TP
        halves = torch.cat([torch.arange(0, rope, 2), torch.arange(1, rope, 2)])
        rows = torch.cat([torch.arange(t * lw, (t + 1) * lw), latent + halves[t * rw:(t + 1) * rw]])
        return sl[0][:][rows].t()

    return SafetensorsWeightLoader(transform=transform)


def _fp8_rows_t(width: int, part: str):
    """An FP8 [out, in] projection's TP rank rows [w t, w t + w) as the resident [in, w] (halved for trn2) or its
    scale [in / 128, w / 128] (doubled): the gate's 16 heads x 256 outputs."""
    b = W.BLOCK

    def transform(sl, rank):
        t = rank % L.TP
        if part == "weight":
            return W._t8(W.trn2_fp8(sl[0][t * width:(t + 1) * width]))
        return sl[1][t * width // b:(t + 1) * width // b].t().to(torch.float32).contiguous() * 2.0

    return SafetensorsWeightLoader(transform=transform)


def _fp8_cols_t(width: int, part: str):
    """An FP8 [out, in] projection's TP rank input columns as the resident [w, out] or its scale [w / 128,
    out / 128]: o_proj's 16 heads x 256 inputs."""
    b = W.BLOCK

    def transform(sl, rank):
        t = rank % L.TP
        if part == "weight":
            return W._t8(W.trn2_fp8(sl[0][:, t * width:(t + 1) * width]))
        return sl[1][:, t * width // b:(t + 1) * width // b].t().to(torch.float32).contiguous() * 2.0

    return SafetensorsWeightLoader(transform=transform)


def _heads_shard(rows: int):
    """indexer.wq_b [heads x dim, q_lora]: this TP rank's heads' rows as [q_lora, rows]."""
    return SafetensorsWeightLoader(transform=lambda sl, rank: sl[0][(rank % L.TP) * rows:(rank % L.TP + 1) * rows].t())


class _TP4:
    """A stand-in attention group of the TP size: Hy4's Attention takes its heads from it (16 a rank)."""

    size = L.TP


def _wo_loaders(sw: int):
    """The weights-outer layout's loaders (rank (c, t): columns [sw t, sw t + sw) of each local expert's intermediate),
    halved for trn2 / scales doubled like weights.py's expert loaders."""
    b = W.BLOCK

    def gate_up(slices, rank):
        c0 = (rank % L.TP) * sw
        return torch.cat([torch.cat([W._t8(W.trn2_fp8(g[c0:c0 + sw])), W._t8(W.trn2_fp8(u[c0:c0 + sw]))], dim=1)
                          for g, u in zip(slices[0::2], slices[1::2])])  # [E H, 2 sw]

    def gate_up_scale(slices, rank):
        b0 = (rank % L.TP) * sw // b
        return torch.cat([torch.cat([g[b0:b0 + sw // b].t(), u[b0:b0 + sw // b].t()], dim=1)
                          for g, u in zip(slices[0::2], slices[1::2])]).to(torch.float32).contiguous() * 2.0

    def down(slices, rank):
        c0 = (rank % L.TP) * sw
        return torch.cat([W._t8(W.trn2_fp8(d[:, c0:c0 + sw])) for d in slices])  # [E sw, H]

    def down_scale(slices, rank):
        b0 = (rank % L.TP) * sw // b
        return torch.cat([d[:, b0:b0 + sw // b].t() for d in slices]).to(torch.float32).contiguous() * 2.0

    return tuple(SafetensorsWeightLoader(transform=f) for f in (gate_up, gate_up_scale, down, down_scale))


_E4M3_MAX, _E4M3FN_MAX = 240.0, 448.0


def _requant_channel(w, s, out_lo: int, out_hi: int, in_lo: int, in_hi: int):
    """Rows [out_lo, out_hi) x cols [in_lo, in_hi) of a block-FP8 [out, in] weight (scale s [out / 128, in / 128])
    as FP8 with one scale per output row: (FP8 values [rows, cols], scales [rows] fp32)."""
    b = W.BLOCK
    q = w[out_lo:out_hi, in_lo:in_hi].to(torch.float32)
    sb = s[out_lo // b:out_hi // b, in_lo // b:in_hi // b].to(torch.float32)
    m = sb.amax(dim=1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
    ratio = (sb / m).repeat_interleave(b, 0).repeat_interleave(b, 1)
    out = (q * ratio * (_E4M3_MAX / _E4M3FN_MAX)).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
    return out, (m[:, 0] * (_E4M3FN_MAX / _E4M3_MAX)).repeat_interleave(b)


def _channel_loaders(sw: int):
    """The per-channel FP8 experts of rank (c, t) (intermediate columns [sw t, sw t + sw) of each local expert):
    gate_up [E, H, 2, sw] + scales [E, 1, 2 sw]; down [E, sw, H] + scales [E, 1, H] (each output column's scale over
    this rank's input blocks)."""

    def gate_up(slices, rank):
        c0 = (rank % L.TP) * sw
        out = []
        for g, gs, u, us in zip(slices[0::4], slices[1::4], slices[2::4], slices[3::4]):
            h = g.get_shape()[1] if hasattr(g, "get_shape") else g.shape[1]
            qg, _ = _requant_channel(g, gs, c0, c0 + sw, 0, h)
            qu, _ = _requant_channel(u, us, c0, c0 + sw, 0, h)
            out.append(torch.stack([W._t8(qg), W._t8(qu)], dim=1))  # [H, 2, sw]
        return torch.stack(out)

    def gate_up_scale(slices, rank):
        c0 = (rank % L.TP) * sw
        out = []
        for g, gs, u, us in zip(slices[0::4], slices[1::4], slices[2::4], slices[3::4]):
            h = g.get_shape()[1] if hasattr(g, "get_shape") else g.shape[1]
            out.append(torch.cat([_requant_channel(g, gs, c0, c0 + sw, 0, h)[1],
                                  _requant_channel(u, us, c0, c0 + sw, 0, h)[1]]))
        return torch.stack(out)[:, None, :].contiguous()

    def down(slices, rank):
        c0 = (rank % L.TP) * sw
        out = []
        for d, ds in zip(slices[0::2], slices[1::2]):
            h = d.get_shape()[0] if hasattr(d, "get_shape") else d.shape[0]
            out.append(W._t8(_requant_channel(d, ds, 0, h, c0, c0 + sw)[0]))  # [sw, H]
        return torch.stack(out)

    def down_scale(slices, rank):
        c0 = (rank % L.TP) * sw
        out = []
        for d, ds in zip(slices[0::2], slices[1::2]):
            h = d.get_shape()[0] if hasattr(d, "get_shape") else d.shape[0]
            out.append(_requant_channel(d, ds, 0, h, c0, c0 + sw)[1])
        return torch.stack(out)[:, None, :].contiguous()

    return tuple(SafetensorsWeightLoader(transform=f) for f in (gate_up, gate_up_scale, down, down_scale))


class CPMoE(nn.Module):
    """The router, CP index c's 16 routed experts (each in 4 slices of 128 intermediate columns: TP rank t holds the
    slices [4 t, 4 t + 4) of the expert's 16, as kernels/moe_prefill_tp.py takes them: 64 slice-experts) and the
    shared expert at TP4."""

    SLICES = 4  # 128-column slices a rank of each expert
    # the weights-outer layout (HY4CP_MOE=wo, the default): the rank's 512-column slice of each of its 16 experts,
    # gate / up columns side by side [E H, 2 I] and down [E I, H], block-FP8 with their 128 x 128 scales (dequantized
    # to bf16 once a call, then each expert's weights read once for all of its tokens)
    # HY4CP_MOE: "channel" (default): the same slices as FP8 with one scale an output channel, requantized at load
    # from the 128 x 128 block scales (each weight times its block scale over the row's largest, x 240 / 448, so no
    # value clips; one extra FP8 rounding), read by the kernel as FP8; "wo": block-FP8, dequantized to bf16 a call;
    # "tp": 64 TP16-slice experts for kernels/moe_prefill_tp.py
    MODE = _os.environ.get("HY4CP_MOE", "channel")
    WO = MODE in ("wo", "channel")
    WO_BLOCK = 256

    def __init__(self, config: Hy4Config):
        super().__init__()
        from sglang_neuron.models.hy4.model import MLP

        self.config = config
        hidden, inner = config.hidden_size, config.moe_intermediate_size
        self.local = config.n_routed_experts // L.CP
        ev = self.local * self.SLICES
        b = W.BLOCK
        self.router = nn.Parameter(torch.empty(hidden, config.n_routed_experts, dtype=DTYPE))
        self.router_bias = nn.Parameter(torch.empty(config.n_routed_experts, dtype=torch.float32))
        set_weight_loader(self.router, W.transposed())
        set_weight_loader(self.router_bias, W.as_float())
        e, sw = self.local, inner // L.TP
        if self.MODE == "channel":
            self.gate_up = nn.Parameter(torch.empty(e, hidden, 2, sw, dtype=torch.float8_e4m3fn))
            self.gate_up_scale = nn.Parameter(torch.empty(e, 1, 2 * sw, dtype=torch.float32))
            self.down = nn.Parameter(torch.empty(e, sw, hidden, dtype=torch.float8_e4m3fn))
            self.down_scale = nn.Parameter(torch.empty(e, 1, hidden, dtype=torch.float32))
            for prm, ld in zip((self.gate_up, self.gate_up_scale, self.down, self.down_scale), _channel_loaders(sw)):
                set_weight_loader(prm, ld)
        elif self.WO:
            self.gate_up = nn.Parameter(torch.empty(e * hidden, 2 * sw, dtype=torch.float8_e4m3fn))
            self.gate_up_scale = nn.Parameter(torch.empty(e * hidden // b, 2 * sw // b, dtype=torch.float32))
            self.down = nn.Parameter(torch.empty(e * sw, hidden, dtype=torch.float8_e4m3fn))
            self.down_scale = nn.Parameter(torch.empty(e * sw // b, hidden // b, dtype=torch.float32))
            for prm, ld in zip((self.gate_up, self.gate_up_scale, self.down, self.down_scale), _wo_loaders(sw)):
                set_weight_loader(prm, ld)
        else:
            self.gate_up = nn.Parameter(torch.empty(ev, b, hidden // b, 2 * b, dtype=torch.float8_e4m3fn))
            self.gate_up_scale = nn.Parameter(torch.empty(ev, hidden // b, 2, dtype=torch.float32))
            self.down = nn.Parameter(torch.empty(ev, b, hidden, dtype=torch.float8_e4m3fn))
            self.down_scale = nn.Parameter(torch.empty(ev, hidden // b, dtype=torch.float32))
            # the TP-16 slice loaders (weights.experts_tp_loaders), four slices a rank, expert-major
            per16 = W.experts_tp_loaders(16, inner)
            for prm, ld in zip((self.gate_up, self.gate_up_scale, self.down, self.down_scale), per16):
                set_weight_loader(prm, SafetensorsWeightLoader(transform=self._slices(ld)))
        self.shared = MLP(config, inner * config.n_shared_experts, L.TP) if config.n_shared_experts else None
        if self.shared is not None:
            for p in self.shared.parameters():
                set_weight_loader(p, _tp_rank(get_weight_loader(p)))

    def _slices(self, ld):
        s = self.SLICES

        def transform(slices, rank):
            t = rank % L.TP
            parts = [ld.transform(slices, s * t + j) for j in range(s)]
            return torch.stack(parts, 1).reshape(-1, *parts[0].shape[1:]).contiguous()

        return transform

    def mappings(self, prefix: str, src: str, rank: int) -> dict:
        c = rank // L.TP
        experts = L.local_experts(c, self.config.n_routed_experts)
        m = {f"{prefix}.router": f"{src}.gate.weight", f"{prefix}.router_bias": f"{src}.gate.e_score_correction_bias",
             f"{prefix}.gate_up": [f"{src}.experts.{e}.{p}_proj.weight" for e in experts for p in ("gate", "up")],
             f"{prefix}.gate_up_scale": [f"{src}.experts.{e}.{p}_proj.weight_scale" for e in experts
                                         for p in ("gate", "up")],
             f"{prefix}.down": [f"{src}.experts.{e}.down_proj.weight" for e in experts],
             f"{prefix}.down_scale": [f"{src}.experts.{e}.down_proj.weight_scale" for e in experts]}
        if self.MODE == "channel":
            # each weight with its block scale: the per-channel requantization reads both
            pairs = [k for e in experts for p in ("gate", "up")
                     for k in (f"{src}.experts.{e}.{p}_proj.weight", f"{src}.experts.{e}.{p}_proj.weight_scale")]
            dpairs = [k for e in experts for k in (f"{src}.experts.{e}.down_proj.weight",
                                                   f"{src}.experts.{e}.down_proj.weight_scale")]
            m.update({f"{prefix}.gate_up": pairs, f"{prefix}.gate_up_scale": pairs, f"{prefix}.down": dpairs,
                      f"{prefix}.down_scale": dpairs})
        if self.shared is not None:
            m.update({f"{prefix}.shared.gate_up": [f"{src}.shared_experts.gate_proj.weight",
                                                    f"{src}.shared_experts.up_proj.weight"],
                      f"{prefix}.shared.down": f"{src}.shared_experts.down_proj.weight"})
        return m

    def route(self, x):
        cfg = self.config
        scores = torch.sigmoid(x.float() @ self.router.float())
        _, experts = torch.topk(scores + self.router_bias[None, :], cfg.num_experts_per_tok, dim=-1)
        chosen = scores.gather(1, experts)
        chosen = chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * cfg.routed_scaling_factor
        return experts, chosen


class CPDecoderLayer(nn.Module):
    """One layer's parameters, sharded for rank (c, t), built from Hy4's modules (model.py) with this layout's
    loaders."""

    def __init__(self, config: Hy4Config, layer_idx: int):
        super().__init__()
        from sglang_neuron.models.hy4 import model as M
        from sglang_neuron.models.transformer.model import RMSNorm

        self.layer_idx = layer_idx
        self.full = config.indexer_full[layer_idx]
        self.dense = config.mlp_dense[layer_idx]
        self.attn_hc = M.HyperConnection(config, 2 * config.hc_mult)
        self.mlp_hc = M.HyperConnection(config, 2 * config.hc_mult)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = a = M.Attention(config, layer_idx, _TP4())
        for name, p in a.named_parameters():
            set_weight_loader(p, _tp_rank(get_weight_loader(p)))
        # the TP layout's shards: q_a / kv_a output columns, the indexer query heads, the FP8 gate and o_proj
        hidden, b = config.hidden_size, W.BLOCK
        a.q_a = nn.Parameter(torch.empty(hidden, config.q_lora_rank // L.TP, dtype=DTYPE))
        set_weight_loader(a.q_a, _q_a_shard(config.q_lora_rank))
        a.kv_a = nn.Parameter(torch.empty(hidden, config.compact_dim // L.TP, dtype=DTYPE))
        set_weight_loader(a.kv_a, _kv_a_shard(config.kv_lora_rank, config.qk_rope_head_dim))
        if a.full:
            iw = config.index_n_heads * config.index_head_dim // L.TP
            a.idx_q = nn.Parameter(torch.empty(config.q_lora_rank, iw, dtype=DTYPE))
            set_weight_loader(a.idx_q, _heads_shard(iw))
        self.fp8_attn = layer_idx != 0  # the checkpoint's layer 0 attention is bf16
        if self.fp8_attn:
            gw = a.heads * config.v_head_dim
            del a.gate, a.o
            a.gate = nn.Parameter(torch.empty(hidden, gw, dtype=torch.float8_e4m3fn))
            a.gate_scale = nn.Parameter(torch.empty(hidden // b, gw // b, dtype=torch.float32))
            a.o = nn.Parameter(torch.empty(gw, hidden, dtype=torch.float8_e4m3fn))
            a.o_scale = nn.Parameter(torch.empty(gw // b, hidden // b, dtype=torch.float32))
            set_weight_loader(a.gate, _fp8_rows_t(gw, "weight"))
            set_weight_loader(a.gate_scale, _fp8_rows_t(gw, "scale"))
            set_weight_loader(a.o, _fp8_cols_t(gw, "weight"))
            set_weight_loader(a.o_scale, _fp8_cols_t(gw, "scale"))
        if self.dense:
            self.mlp = M.MLP(config, config.intermediate_size, L.TP)
            for p in self.mlp.parameters():
                set_weight_loader(p, _tp_rank(get_weight_loader(p)))
        else:
            self.mlp = CPMoE(config)

    def mappings(self, rank: int) -> dict:
        i = self.layer_idx
        src, dst = f"model.layers.{i}", f"layers.{i}"
        a = f"{src}.self_attn"
        fp8 = i != 0
        m = {}
        for hc, name in (("attn_hc", "hc_attn_layer"), ("mlp_hc", "hc_mlp_layer")):
            m.update({f"{dst}.{hc}.fn": f"{src}.{name}.hc_pre.hc_fn", f"{dst}.{hc}.fn_hilo": f"{src}.{name}.hc_pre.hc_fn",
                      f"{dst}.{hc}.base": f"{src}.{name}.hc_pre.hc_base",
                      f"{dst}.{hc}.scale": f"{src}.{name}.hc_pre.hc_scale"})
        m.update({
            f"{dst}.input_layernorm.weight": f"{src}.input_layernorm.weight",
            f"{dst}.post_attention_layernorm.weight": f"{src}.post_attention_layernorm.weight",
            f"{dst}.self_attn.q_a": f"{a}.q_a_proj.weight",
            f"{dst}.self_attn.q_a_layernorm.weight": f"{a}.q_a_layernorm.weight",
            f"{dst}.self_attn.q_b": f"{a}.q_b_proj.weight",
            f"{dst}.self_attn.kv_a": f"{a}.kv_a_proj_with_mqa.weight",
            f"{dst}.self_attn.kv_a_layernorm.weight": f"{a}.kv_a_layernorm.weight",
            f"{dst}.self_attn.w_uk": f"{a}.kv_b_proj.weight",
            f"{dst}.self_attn.w_uv": f"{a}.kv_b_proj.weight",
            f"{dst}.self_attn.gate": ([f"{a}.linear_gate.weight", f"{a}.linear_gate.weight_scale"] if fp8
                                      else [f"{a}.linear_gate.weight"]),
            f"{dst}.self_attn.o": [f"{a}.o_proj.weight", f"{a}.o_proj.weight_scale"] if fp8 else [f"{a}.o_proj.weight"],
            **({f"{dst}.self_attn.gate_scale": [f"{a}.linear_gate.weight", f"{a}.linear_gate.weight_scale"],
                f"{dst}.self_attn.o_scale": [f"{a}.o_proj.weight", f"{a}.o_proj.weight_scale"]} if fp8 else {}),
            f"{dst}.self_attn.sinks": f"{a}.learnable_sink_param",
        })
        if self.full:
            m.update({f"{dst}.self_attn.idx_q": f"{a}.indexer.wq_b.weight",
                      f"{dst}.self_attn.idx_k": f"{a}.indexer.wk.weight",
                      f"{dst}.self_attn.idx_k_norm_weight": f"{a}.indexer.k_norm.weight",
                      f"{dst}.self_attn.idx_k_norm_bias": f"{a}.indexer.k_norm.bias",
                      f"{dst}.self_attn.idx_w": f"{a}.indexer.weights_proj.weight"})
        if self.dense:
            m.update({f"{dst}.mlp.gate_up": [f"{src}.mlp.gate_proj.weight", f"{src}.mlp.up_proj.weight"],
                      f"{dst}.mlp.down": f"{src}.mlp.down_proj.weight"})
        else:
            m.update(self.mlp.mappings(f"{dst}.mlp", f"{src}.mlp", rank))
        return m


# -- the layer's forward -----------------------------------------------------------------------------------------------
def _perm(x, dim, idx):
    """x's channels in another order (HY4CP_ABLATE=perm: skipped, to time it)."""
    return x if "perm" in _ABLATE else x.index_select(dim, idx)


def _hc_pre(hc, streams, replicated):
    if "hc" in _ABLATE:
        return streams[:, 0].contiguous(), torch.ones(streams.shape[0], streams.shape[1], device=streams.device)
    return hc.pre(streams, replicated)


def _hc_post(streams, out, post):
    from sglang_neuron.models.hy4.model import HyperConnection

    if "hc" in _ABLATE:
        return streams + out[:, None, :]
    return HyperConnection.post(streams, out, post)


def _tp_heads_to_queries(x, comm: Comm, t):
    """[Q, h, D] (this rank's heads of every CP row) -> [Q / TP, TP h, D] (every head of this rank's query block)."""
    q, h = x.shape[0], x.shape[1]
    g = comm.tp_gather(x.contiguous(), 0).view(comm.tp, q, h, *x.shape[2:])
    qa = q // comm.tp
    mine = g.view(comm.tp, comm.tp, qa, h, *x.shape[2:]).index_select(1, t.reshape(1)).squeeze(1)
    return mine.transpose(0, 1).reshape(qa, comm.tp * h, *x.shape[2:])


def _tp_queries_to_heads(y, comm: Comm, t):
    """The inverse of _tp_heads_to_queries: [Q / TP, TP h, D] -> [Q, h, D]."""
    qa, hh = y.shape[0], y.shape[1]
    h = hh // comm.tp
    g = comm.tp_gather(y.contiguous(), 0)  # [Q, TP h, D]
    return g.view(qa * comm.tp, comm.tp, h, *y.shape[2:]).index_select(1, t.reshape(1)).squeeze(1)


def _index_torch(q, keys, w, qpos, qvalid, vcs, topk: int):
    """Exact top-k of sum_h w relu(q . k) over the eligible keys (position <= qpos, < vcs): [Qi, topk] int32."""
    s = torch.einsum("qhd,kd->qhk", q.float(), keys.float()).relu()
    scores = (s * w[:, :, None]).sum(1)
    kpos = torch.arange(keys.shape[0], device=q.device)
    ok = (kpos[None, :] <= qpos.to(torch.int64)[:, None]) & (kpos[None, :] < vcs.to(torch.int64).reshape(1, 1))
    scores = torch.where(ok, scores, torch.full_like(scores, MASKED))
    vals, idx = torch.topk(scores, min(topk, keys.shape[0]), dim=-1)
    idx = torch.where(vals > MASKED / 2, idx, torch.full_like(idx, -1)).to(torch.int32)
    if idx.shape[1] < topk:  # a context shorter than the selection: the rest empty
        idx = torch.cat([idx, idx.new_full((idx.shape[0], topk - idx.shape[1]), -1)], 1)
    return idx


def _attend_torch(context, sel, q_abs, q_rope, qpos, qvalid, vcs, sinks, scale, ctx_pages: int, tile: int = 16,
                  pieces: int = 1):
    """The sparse attention over the packed context rows, with the head sinks: [Qa, heads, 512] bf16."""
    outs = []
    kpad = context.shape[0]
    for s0 in range(0, sel.shape[0], tile):
        sl = sel[s0:s0 + tile].to(torch.int64)
        ok = (sl >= 0) & (sl <= qpos[s0:s0 + tile].to(torch.int64)[:, None]) & (sl < vcs.to(torch.int64).reshape(1, 1))
        rows = context_row(sl.clamp(min=0), ctx_pages, pieces).clamp(max=kpad - 1)
        got = context.index_select(0, rows.reshape(-1))
        keys = (got if got.shape[1] == KR.LATENT + KR.ROPE else KR.unpack_t(got)).view(sl.shape[0], sl.shape[1], -1)
        qq = torch.cat([q_abs[s0:s0 + tile], q_rope[s0:s0 + tile]], -1)
        sc = torch.einsum("qhd,qkd->qhk", qq, keys).float() * scale
        sc = torch.where(ok[:, None, :], sc, torch.full_like(sc, MASKED))
        m = torch.maximum(sc.amax(-1), sinks[None, :])
        p = torch.exp(sc - m[..., None])
        den = p.sum(-1) + torch.exp(sinks[None, :] - m)
        o = torch.einsum("qhk,qkd->qhd", p.to(DTYPE), keys[..., :KR.LATENT]).float() / den[..., None]
        outs.append(o.to(DTYPE))
    return torch.cat(outs) if len(outs) > 1 else outs[0]


def attention_block(layer: CPDecoderLayer, config: Hy4Config, streams, st, sel, comm: Comm, kern: Kernels,
                    lat_cache, idx_cache, *, n: int, ctx_pages: int, replicated: bool = False, probe=None):
    """The attention sublayer over this rank's residual streams [R, hc, H]: (streams, the selection [Q, topk])."""
    cfg = config
    attn = layer.self_attn
    x, post = _hc_pre(layer.attn_hc, streams, replicated)
    x = layer.input_layernorm(x)
    xa = comm.tp_gather(x, 0)  # [Q, H]
    q_cnt = xa.shape[0]
    cos, sin = st["cos"], st["sin"]
    # q_a / kv_a: this rank's output columns, then one TP all-gather each of q_a, the latent and the RoPE key
    q_lat = attn.q_a_layernorm(comm.tp_gather(xa @ attn.q_a, 1))
    kv_part = xa @ attn.kv_a
    lw = cfg.kv_lora_rank // comm.tp
    lat_pe = torch.cat([comm.tp_gather(kv_part[:, :lw].contiguous(), 1),
                        comm.tp_gather(kv_part[:, lw:].contiguous(), 1)], dim=1)
    q = (q_lat @ attn.q_b).view(q_cnt, attn.heads, cfg.q_head_dim)
    q_nope, q_pe = q.split([cfg.qk_nope_head_dim, cfg.qk_rope_head_dim], dim=-1)
    q_pe = rotate(q_pe, cos, sin)
    q_abs = torch.einsum("thd,hdr->thr", q_nope, attn.w_uk)
    latent, k_pe = lat_pe.split([cfg.kv_lora_rank, cfg.qk_rope_head_dim], dim=-1)
    lat = attn.kv_a_layernorm(latent)
    k_pe = rotate(k_pe, cos, sin)
    kv = st["kv"]
    # the row's RoPE channels are Hy4's halves order (KR.MLA_ROPE_TO_ROW is the identity): no channel gather
    if KV_BF16:
        rows = torch.cat([lat.index_select(0, kv), k_pe.index_select(0, kv)], 1).to(DTYPE)
    else:
        rows = KR.pack(lat.index_select(0, kv), k_pe.index_select(0, kv), kern.bitcast)
    lat_cache[st["lat_slots"]] = rows
    if probe is not None:
        probe["lat"], probe["k_pe"] = lat, k_pe
    if attn.full:
        ih, idim, rope = cfg.index_n_heads, cfg.index_head_dim, cfg.qk_rope_head_dim
        nope = idim - rope
        # the decode's channel order (KR.INDEX_TO_ROW = [rotated RoPE, pass-through]): two contiguous halves
        k = F.layer_norm((xa @ attn.idx_k).float(), (idim,), attn.idx_k_norm_weight, attn.idx_k_norm_bias,
                         cfg.rms_norm_eps).to(DTYPE)
        k = torch.cat([rotate(k[..., nope:], cos, sin), k[..., :nope]], dim=-1)
        idx_cache[st["idx_slots"]] = k
        iq = comm.tp_gather((q_lat @ attn.idx_q).view(q_cnt, ih // comm.tp, idim), 1)  # this rank's heads, gathered
        iq = torch.cat([rotate(iq[..., nope:], cos, sin), iq[..., :nope]], dim=-1)
        loc = idx_cache.index_select(0, st["idx_ctx"])  # [ctx_pages * BLOCK, idim]: this CP index's context keys
        pieces = context_pieces(ctx_pages, kern)
        if pieces > 1 and xa.device.type != "cpu":
            # the live pieces' keys in logical order; a skipped piece's rows hold stale data: zero past the context
            keys = kern.extras["key_gather"](loc.contiguous(), st["live_pieces"], pieces)
            kidx = torch.arange(keys.shape[0], device=xa.device)
            keys = torch.where((kidx < st["vcs"].to(torch.int64).reshape(1))[:, None], keys, torch.zeros_like(keys))
        else:
            keys = comm.cp_gather(loc, 0).view(comm.cp, ctx_pages, L.BLOCK, idim).transpose(0, 1).reshape(-1, idim)
        # the query rows split over the TP group in the kernel's 128-row tiles, TP-balanced: rank t scores tiles
        # t, t + TP, ... (the TP ranks' causal key scans even out); the selections go back to CP-row order.
        # HY4CP_ABLATE=nobal: contiguous quarters
        split = comm.tp if q_cnt % (128 * comm.tp) == 0 else 1
        back = None
        if split > 1 and "nobal" in _ABLATE:
            pick = torch.arange(q_cnt // split, device=xa.device) + st["t"] * (q_cnt // split)
        elif split > 1:
            tiles = q_cnt // 128
            mine_t = torch.arange(tiles // split, device=xa.device) * split + st["t"]
            pick = (mine_t[:, None] * 128 + torch.arange(128, device=xa.device)[None, :]).reshape(-1)
            j = torch.arange(tiles, device=xa.device)
            back = ((j % split) * (tiles // split) + j // split)[:, None] * 128 + torch.arange(128, device=xa.device)
            back = back.reshape(-1)
        qi = q_cnt // split
        part = (lambda v: v.index_select(0, pick)) if split > 1 else (lambda v: v)
        # this rank's query rows only (idim ** -0.5 inside the score's relu: the kernel's form)
        iw = (part(xa).float() @ attn.idx_w.float()) * (ih ** -0.5)
        if IDX_BF16:
            sel = _index_torch(part(iq), keys * (idim ** -0.5), iw, part(st["pos"]), part(st["real_cp"]),
                               st["vcs"], cfg.index_topk)
        elif "index" in _ABLATE:
            sel = torch.arange(cfg.index_topk, dtype=torch.int32, device=xa.device)[None].expand(qi, -1).contiguous()
        elif kern.indexer is not None:
            sel = kern.indexer(part(iq).contiguous(), keys.clamp(-240.0, 240.0).to(torch.float8_e4m3fn).contiguous(),
                               iw.contiguous(), part(st["pos"]).contiguous(), part(st["real_cp"]).contiguous(),
                               st["vcs"])
        else:
            sel = _index_torch(part(iq), keys * (idim ** -0.5), iw, part(st["pos"]), part(st["real_cp"]),
                               st["vcs"], cfg.index_topk)
        if split > 1:
            sel = comm.tp_gather(sel.contiguous(), 0)
            if back is not None:
                sel = sel.index_select(0, back)
    # attention: every head of this rank's query block over its selected positions
    ctx_local = lat_cache.index_select(0, st["lat_ctx"])  # [ctx_pages * SUB, 320]
    pieces = context_pieces(ctx_pages, kern)
    if "ctx" in _ABLATE:
        context = ctx_local.repeat(comm.tp * comm.cp, 1)
    elif pieces > 1 and xa.device.type != "cpu":
        # [pieces, TP, CP, ctx_pages / pieces, SUB] rows, the live pieces only (the kernel skips picks >= vcs)
        context = kern.extras["ctx_gather"](ctx_local.contiguous(), st["live_pieces"], pieces)
    else:
        pieces = 1
        context = comm.tp_gather(comm.cp_gather(ctx_local, 0), 0)  # [TP CP ctx_pages SUB, 320]
    t = st["t"]
    qa = _tp_heads_to_queries(q_abs.to(DTYPE), comm, t)
    qr = _tp_heads_to_queries(q_pe.to(DTYPE), comm, t)
    q4 = q_cnt // comm.tp
    mine = torch.arange(q4, device=xa.device) + t * q4
    sel4 = sel.index_select(0, mine)
    qpos4, qv4 = st["pos"].index_select(0, mine), st["real_cp"].index_select(0, mine)
    if "attn" in _ABLATE:
        out = qa[..., :KR.LATENT].contiguous()
    elif kern.attention is not None and not KV_BF16:
        out = kern.attention(context, sel4.contiguous(), qa.contiguous(), qr.contiguous(), qpos4.contiguous(),
                             qv4.contiguous(), st["vcs"], attn.sinks, cfg.softmax_scale, pieces=pieces)
    else:
        out = _attend_torch(context, sel4, qa, qr, qpos4, qv4, st["vcs"], attn.sinks, cfg.softmax_scale, ctx_pages,
                            pieces=pieces)
    attended = _tp_queries_to_heads(out, comm, t)  # [Q, heads, 512]
    values = torch.einsum("thr,hdr->thd", attended.to(DTYPE), attn.w_uv).reshape(q_cnt, -1)
    if "oproj" in _ABLATE:
        return _hc_post(streams, comm.tp_scatter(xa + values[:, :1].to(xa.dtype), 0), post), sel
    if layer.fp8_attn:
        if "gate" in _ABLATE:
            gated = values
        else:
            gated = values * torch.sigmoid(_linear(kern, xa, attn.gate, attn.gate_scale))
        if "o" in _ABLATE:
            o = comm.tp_scatter(torch.cat([gated, gated[:, :xa.shape[1] - gated.shape[1]]], 1).to(DTYPE), 0)
        else:
            o = comm.tp_scatter(_linear(kern, gated.to(DTYPE), attn.o, attn.o_scale), 0)  # [R, H]
    else:
        gated = values * torch.sigmoid(xa @ attn.gate)
        o = comm.tp_scatter(gated @ attn.o, 0)  # [R, H]
    return _hc_post(streams, o, post), sel


def _linear(kern: Kernels, x, w, s):
    """x @ (the block-FP8 resident weight w [in, out] times its scales s): the kernel on the device."""
    if kern.linear is not None and x.device.type != "cpu" and not LINEAR_XLA:
        return kern.linear(x.contiguous(), w, s)
    return x @ _dequant_block(w, s)


def mlp_block(layer: CPDecoderLayer, config: Hy4Config, streams, st, comm: Comm, kern: Kernels):
    x, post = _hc_pre(layer.mlp_hc, streams, False)
    x = layer.post_attention_layernorm(x)
    if layer.dense:
        out = comm.tp_scatter(layer.mlp(comm.tp_gather(x, 0)), 0)
        return _hc_post(streams, out, post)
    moe = layer.mlp
    if "moe" in _ABLATE:
        return _hc_post(streams, comm.tp_scatter(moe.shared(comm.tp_gather(x, 0)), 0), post)
    experts, chosen = moe.route(x)
    chosen = chosen * st["real_res"][:, None]  # padding rows route to no expert
    xw = comm.world_gather(x.contiguous(), 0)  # [n, H]
    ew = comm.world_gather(experts.to(torch.int32).contiguous(), 0)
    cw = comm.world_gather(chosen.contiguous(), 0)
    first = st["c"].reshape(()) * moe.local
    local = first + torch.arange(moe.local, device=x.device)
    aff = (cw[:, :, None] * (ew.to(torch.int64)[:, :, None] == local[None, None, :]).to(torch.float32)).sum(1)
    routed = (xw * aff.sum(1, keepdim=True).to(xw.dtype)) if "experts" in _ABLATE else _experts(moe, config, xw, aff,
                                                                                                  kern, comm, st["t"])
    out = comm.world_scatter(routed, 0)
    if moe.shared is not None and "shared" not in _ABLATE:
        out = out + comm.tp_scatter(moe.shared(comm.tp_gather(x, 0)), 0)
    return _hc_post(streams, out, post)


def _experts(moe: CPMoE, config: Hy4Config, x, aff, kern: Kernels, comm=None, t=None):
    """This rank's slices of its CP index's experts over every token (aff [n, 16] zero off a token's experts):
    [n, H] bf16 partial sums."""
    limit = float(config.swiglu_limit or 3.0e38)
    if moe.WO:
        return _experts_wo(moe, config, x, aff, kern, limit, comm, t)
    affv = aff.repeat_interleave(moe.SLICES, dim=1).contiguous()  # [n, 64] slice-experts, expert-major
    if x.device.type != "cpu":
        from sglang_neuron.backend.stack import wrap_nki
        from sglang_neuron.models.hy4.kernels.moe_prefill import moe_blocks
        from sglang_neuron.models.hy4.kernels.moe_prefill_tp import moe_prefill_tp
        from sglang_neuron.utils.hardware_config import get_logical_nc_config

        t = x.shape[0]
        tok, tok_out, a, bexp, nblk = moe_blocks(affv, top_k=config.num_experts_per_tok * moe.SLICES)
        out = wrap_nki(moe_prefill_tp)[get_logical_nc_config()](
            x.to(DTYPE), tok, tok_out, a, bexp, ((nblk + 1) // 2).to(torch.int32), moe.gate_up, moe.gate_up_scale,
            moe.down, moe.down_scale, limit=limit)
        return out.view(2, t, -1).sum(0).to(DTYPE)
    # host reference: each slice-expert dequantized (gate_up [128, H / 128, 2 x 128] partition-major)
    b = W.BLOCK
    hidden = config.hidden_size
    out = torch.zeros(x.shape[0], hidden, dtype=torch.float32)
    for e in range(affv.shape[1]):
        if not bool((affv[:, e] > 0).any()):
            continue
        gu = moe.gate_up[e].float().permute(1, 0, 2).reshape(hidden, 2 * b)  # [H, 256]
        sc = moe.gate_up_scale[e]  # [H / 128, 2]
        gu = gu * sc.repeat_interleave(b, 0).repeat_interleave(b, 1)
        h = (x.float() @ gu.to(DTYPE).float())
        g, u = h[:, :b].clamp(max=limit), h[:, b:].clamp(-limit, limit)
        act = (F.silu(g) * u).to(DTYPE)
        dn = moe.down[e].float() * moe.down_scale[e].repeat_interleave(b)[None, :]
        out += (act.float() @ dn.to(DTYPE).float()) * affv[:, e:e + 1]
    return out.to(DTYPE)


def _dequant_block(w, s):
    """A block-FP8 [K, N] weight times its [K / 128, N / 128] scales, bf16 (the NKI pass on the device)."""
    if w.device.type == "cpu":
        k, n = w.shape
        b = W.BLOCK
        return (w.float().view(k // b, b, n // b, b) * s[:, None, :, None]).to(DTYPE).view(k, n)
    from sglang_neuron.backend.stack import wrap_nki
    from sglang_neuron.models.hy4.kernels.dequant import dequant_fp8_block
    from sglang_neuron.utils.hardware_config import get_logical_nc_config

    return wrap_nki(dequant_fp8_block)[get_logical_nc_config()](w, s)


def _experts_wo(moe: CPMoE, config: Hy4Config, x, aff, kern: Kernels, limit: float, comm=None, t=None):
    from sglang_neuron.models.hy4.prefill_cp.moe_map import blockwise_mapping

    e, hidden = moe.local, config.hidden_size
    gu_s = dn_s = None
    if moe.MODE == "channel":
        sw = moe.gate_up.shape[-1]
        gu, dn, gu_s, dn_s = moe.gate_up, moe.down, moe.gate_up_scale, moe.down_scale
    else:
        sw = moe.gate_up.shape[1] // 2
        gu = _dequant_block(moe.gate_up, moe.gate_up_scale).view(e, hidden, 2, sw)
        dn = _dequant_block(moe.down, moe.down_scale).view(e, sw, hidden)
    # the on-device TP-sharded list by default; "compact" (decode_compact) is wrong past ~4K tokens (its [128, T]
    # SBUF rows overflow at 16K: the second group of 8 experts reads garbage), kept for small chunks only
    mode = _os.environ.get("HY4CP_MAP", "nki_tp")
    if mode == "compact" and x.shape[0] > 4096:
        raise ValueError(f"HY4CP_MAP=compact is wrong at {x.shape[0]} tokens (decode_compact's SBUF rows): use nki_tp")
    if mode == "nki_tp" and x.device.type != "cpu":
        from sglang_neuron.models.hy4.prefill_cp.moe_map import blockwise_mapping_nki_tp

        tpti, b2e, cond = blockwise_mapping_nki_tp(aff, moe.WO_BLOCK, config.num_experts_per_tok, comm.tp_gather,
                                                   comm.tp_max, t)
    else:
        if mode == "nki" and x.device.type != "cpu":
            from sglang_neuron.models.hy4.prefill_cp.moe_map import blockwise_mapping_nki as blockwise_mapping
        tpti, b2e, cond = blockwise_mapping(aff, moe.WO_BLOCK, top_k=config.num_experts_per_tok)
    if kern.moe is not None:
        return kern.moe(x.to(DTYPE).contiguous(), aff, tpti, b2e, cond, gu, dn, moe.WO_BLOCK, limit, gu_s, dn_s)
    if gu_s is not None:  # host reference of the per-channel FP8 experts
        gu = (gu.float() * gu_s.view(e, 1, 2, sw)).to(DTYPE)
        dn = (dn.float() * dn_s.view(e, 1, hidden)).to(DTYPE)
    out = torch.zeros(x.shape[0], hidden, dtype=torch.float32, device=x.device)
    for j in range(e):
        h = x.float() @ gu[j].float().reshape(hidden, 2 * sw)
        g, u = h[:, :sw].clamp(max=limit), h[:, sw:].clamp(-limit, limit)
        act = (F.silu(g) * u).to(DTYPE)
        out += (act.float() @ dn[j].float()) * aff[:, j:j + 1]
    return out.to(DTYPE)


def embed_world(weight, ids, rank, comm: Comm, vocab: int, n: int):
    """The residual rows' embeddings from this rank's 1/64 vocabulary shard: every rank looks up every token of the
    chunk (in the world all-gather's row order) and one world reduce-scatter leaves each rank its own rows."""
    per = weight.shape[0]
    order = L.world_order(n).to(ids.device)
    tok = ids.to(torch.int64).index_select(0, order)
    start = rank.reshape(()).to(torch.int64) * per
    mine = (tok >= start) & (tok < start + per) & (tok < vocab)
    rows = weight.index_select(0, torch.where(mine, tok - start, torch.zeros_like(tok)))
    rows = torch.where(mine[:, None], rows, torch.zeros_like(rows))
    return comm.world_scatter(rows, 0)


def embed(weight, ids_cp, rank_t, comm: Comm, vocab: int):
    """The CP rows' embeddings from this TP rank's vocabulary shard, reduce-scattered to the residual rows."""
    per = weight.shape[0]
    start = rank_t.reshape(()).to(torch.int64) * per
    ids = ids_cp.to(torch.int64)
    mine = (ids >= start) & (ids < start + per) & (ids < vocab)
    rows = weight.index_select(0, torch.where(mine, ids - start, torch.zeros_like(ids)))
    rows = torch.where(mine[:, None], rows, torch.zeros_like(rows))
    return comm.tp_scatter(rows, 0)
