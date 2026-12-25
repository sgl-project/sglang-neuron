"""Decode MoE block for Qwen3-VL-30B-A3B at low token counts (T = 1..16), one TP16 rank, bf16.

Same contract as the served nkilib moe_block_tkg call (selective.fused_moe_block): RMSNorm(x) with gamma, softmax
router over E = 128 experts, exactly top-8 (ties to the lower expert id), renormalised, then the routed experts. Out:
the fp32 partial [T, H] this rank adds to the layer's TP all-reduce.

The served kernel loops over tokens: every token loads its 8 experts and runs its own small matmuls, so an expert two
tokens picked is loaded twice. Here:

  1. norm (applied after the PE transposes x, in the feature-major layout), router and top-8 in-kernel; the experts any
     token picked are compacted into slots (prefix sum on the PE); core s of the LNC2 pair takes positions s, s+2, ...
  2. each distinct expert is one DMA of its packed weights (pack_expert_weights: gate_up rows, then the down rows of
     both H halves stacked on 2I = 96 partitions), applied once to all T tokens (affinity 0 for tokens that did not
     pick it);
  3. gate/up with x^T stationary (the tokens twice, 2T columns), slot k of a tile in PE column tile k % 4, so the four
     column tiles run side by side and each slot's sum over H stays in one partition group; h = silu(g) * u * aff on
     all 128 partitions at once, written so the transpose gives a block-diagonal [96, 2T] stationary: one 512-column
     matmul runs both H halves of the down projection. Every tile's down output accumulates in one PSUM bank;
  4. tiles: the expected number of slots (uniformly random routing) in tiles of 8, four weight buffers in flight, the
     next tile's gate/up issued before this tile's down; then a static path up to the worst case (min(E, 8T) experts):
     overflow tiles of 4 slots with their own buffer and load queue (GpSimd), placed between the first main tiles.
     Their loads are skipped unless routing is that wide; their compute (~2-3 us a tile) overlaps the weight stream.

Measured at T = 13 on one trn3 logical core (scripts/moe_decode_bench.py in the qwen3-vl repo, 16 chained layers):
~79 us a layer against ~152 us for the served kernel; the per-core timeline is ~20 us to the first weight DMA (of which
~6 us is the kernel's start), ~45 us of weight DMA at ~530 GB/s (25 MB a core, the padding included), then the last
tiles' compute and the cross-core sum and store (~15 us).

LNC2: the two physical cores split the slots, each produces a full [T, H] partial; one sendrecv of half the rows sums
them, and each core stores its half of H. With one program (LNC1) the core does every slot.
"""

import os
import sys

import nki
import nki.isa as nisa
import nki.language as nl


# QWEN3_VL_MOE_LOWC_SILU_EXP=1: silu from exp (read at trace time)
SILU_EXP = os.environ.get("QWEN3_VL_MOE_LOWC_SILU_EXP", "0") == "1"
# QWEN3_VL_MOE_LOWC_RSQRT_POOL=1: the norm's rsqrt as a GpSimd tensor_scalar, off the Scalar activation tables
RSQRT_POOL = os.environ.get("QWEN3_VL_MOE_LOWC_RSQRT_POOL", "0") == "1"
# QWEN3_VL_MOE_LOWC_OUT_BF16=1: the kernel returns x's dtype (rounded on Vector), not fp32 (the wide layout too)
OUT_BF16 = os.environ.get("QWEN3_VL_MOE_LOWC_OUT_BF16", "0") == "1"

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

P = 128
TOPK = 8
CW = 32  # PE column tile width (T <= 32)
CT = P // CW  # column tiles
HP = P // 2
# Main weight buffers (QWEN3_VL_LOWC_NBUF, default 4): main tile t + NBUF - 1's loads go out before tile t's compute.
NBUF = int(os.environ.get("QWEN3_VL_LOWC_NBUF", "4"))
OCH = 512  # down output columns per matmul / PSUM tile

# Slots per main tile (QWEN3_VL_LOWC_TS, default 4 for T <= 2, else 8; a multiple of 4).
_TS = os.environ.get("QWEN3_VL_LOWC_TS", "")
# Issue queue of slot k's weight DMA: QWEN3_VL_LOWC_QMAP[k % len] (default s), s = Sync, a = Scalar (both hardware
# DGE), p = GpSimd (software DGE). Each runtime-indexed DMA costs its issuing engine ~1 us (register load, address
# math, trigger); Sync does nothing else, while an issue on Scalar waits in line with its activations.
_QMAP = os.environ.get("QWEN3_VL_LOWC_QMAP", "s")
_QNAME = {"s": "sp", "a": "act", "p": "pool"}
# Slots per overflow tile (QWEN3_VL_LOWC_TSO, default 4): the tiles past the expected count, up to the worst case.
TSO = int(os.environ.get("QWEN3_VL_LOWC_TSO", "4"))
# Last main tile split into tiles of QWEN3_VL_LOWC_LAST slots (default 4; 0: no split): less compute after the last
# load lands.
LAST = int(os.environ.get("QWEN3_VL_LOWC_LAST", "4"))
# Overflow tiles: queue of their loads (QWEN3_VL_LOWC_OQ: p = GpSimd, default; s / a), the main tile the first one
# follows (QWEN3_VL_LOWC_OVAT, default 0; then every other position), the engine that clears their buffer once
# (QWEN3_VL_LOWC_OMS: gpsimd | vector | scalar).
_OQ = os.environ.get("QWEN3_VL_LOWC_OQ", "p")
# QWEN3_VL_LOWC_WIDE_OVNOB=<main tiles>:<step> (default off; the wide layout only, T > 16): the static plan with
# <main tiles> main tiles (QWEN3_VL_LOWC_STATIC for this layout), the rest up to the worst case as overflow tiles placed
# every <step> positions after main tile 0 (QWEN3_VL_LOWC_OVSTEP for this layout), each with its own buffer, so every
# overflow load (usually skipped) goes out at the start on its own queue and no overflow tile waits on a load issued
# after an earlier one's compute. Real routing at 26 rows fills ~39 slots a core, but the uniform-routing plan puts
# slots up to 55 in main tiles, whose (skipped) loads Sync issues one by one behind the real ones; as overflow tiles
# their compute fills the Tensor engine's waits for the stream instead. Byte-equal while at most 48 slots a core are
# routed (unused slots add exact zeros); wider routing moves slots into overflow tiles and changes the fp32 sum order.
# Bench at 26 rows 69.4 -> 64.1 us a layer with 6:2; refuted in serving (experts 70.7 -> 73.8 us, step +1.4%).
_OVNOB = os.environ.get("QWEN3_VL_LOWC_WIDE_OVNOB", "")
OVNOB = tuple(int(v) for v in _OVNOB.split(":")) if _OVNOB else None
# QWEN3_VL_LOWC_WSPLIT (main tiles' weight DMAs; default off: one DMA an expert): trim = two DMAs an expert, the
# gate/up columns on all 128 partitions and the down columns on the 2I rows the down matmul reads (the zero rows
# 2I..127 of pack_expert_weights' down part not moved: ~10% fewer bytes); half = two DMAs an expert, partitions 0..63
# and 64..127. The second DMA goes out on QWEN3_VL_LOWC_WSPLIT_Q2 (s = Sync, default; a = Scalar; p = GpSimd).
# Exact: the same bytes reach every SBUF location the matmuls read.
WSPLIT = os.environ.get("QWEN3_VL_LOWC_WSPLIT", "")
# QWEN3_VL_LOWC_ROUTE_EARLY=1: the router reads bf16(x * gamma) (no norm scale) and the expert ids come from those
# logits (the per-token norm scale rstd > 0 does not change a token's top-8), so the weight DMAs no longer wait for
# the norm; the affinities apply rstd inside the softmax's exp (exp(rstd * (l - max))). Numerics: the router input
# is rounded to bf16 before the norm scale instead of after (logits move by bf16 rounding; a near-tied 8th expert
# can flip); the experts still read bf16(normed x).
ROUTE_EARLY = os.environ.get("QWEN3_VL_LOWC_ROUTE_EARLY", "0") == "1"
_WQ2 = os.environ.get("QWEN3_VL_LOWC_WSPLIT_Q2", "s")
OVAT = int(os.environ.get("QWEN3_VL_LOWC_OVAT", "0"))
# QWEN3_VL_LOWC_OVSTEP (default 2): main tiles between two overflow tiles in the order, minus one (1: back to back)
OVSTEP = int(os.environ.get("QWEN3_VL_LOWC_OVSTEP", "2"))
# QWEN3_VL_LOWC_FIRST (default 0: off): the first main tile split into tiles of this many slots (the PE starts once
# that many slots landed, not a whole tile)
FIRST = int(os.environ.get("QWEN3_VL_LOWC_FIRST", "0"))
_OMS = os.environ.get("QWEN3_VL_LOWC_OMS", "gpsimd")
# fp8 experts (the kernel called with fp8_gu_scale / fp8_dn_scale, sglang_model's QWEN3_VL_MOE_LOWC_FP8): w_all holds
# float8_e4m3fn values, gate/up = fp8 * fp8_gu_scale and down = fp8 * fp8_dn_scale (one power of two per layer and
# region, the same on every rank: trace-time constants). QWEN3_VL_MOE_LOWC_FP8_DOUBLE_ROW=1: x^T is cast to fp8 as well
# (clamped to +-448, no scale) and gate/up runs in the Tensor Engine's fp8 double-row mode (256 H a matmul); that mode
# takes no column tiling, so each slot column tile's matmul writes all 128 PSUM partitions from a stationary whose
# other column tiles are zero. Down keeps the bf16 h stationary with the fp8 weights moving (mixed, normal mode).
FP8_DOUBLE_ROW = os.environ.get("QWEN3_VL_MOE_LOWC_FP8_DOUBLE_ROW", "0") == "1"
# Per-column fp8 scales (the kernel called with fp8_col_scale, QWEN3_VL_MOE_LOWC_FP8_SCALE=col): fp8_col_scale
# [E, 2, 2I] (both rows the same; quantize_packed_fp8_col) holds expert e's gate column scales (columns 0:I) and up column scale
# times down row scale (I:2I), powers of two in bf16. The gate's multiplies the gate/up PSUM before the silu, the other
# multiplies silu(g) * u; no constant scales.
FP8_MAX = 448.0
# QWEN3_VL_LOWC_WIDE=1 (read at trace time; default off): T = 17..64 on this kernel. The T <= 16 layout puts the tokens
# twice in one 32-row PE column tile (2T rows: the block-diagonal down stationary), so T > 16 does not fit. The wide
# layout takes the tokens once (chunks of up to 32 rows, one PE column tile each; two chunks above 32 rows, over the
# same loaded weights) and builds the down stationary as two blocks, [h; 0] and [0; h], one matmul a down half: the
# gate/up matmuls and the weight stream stay as at T <= 16 (per chunk), the down matmuls double. T <= 16 is unchanged.
WIDE = os.environ.get("QWEN3_VL_LOWC_WIDE", "0") == "1"
WIDE_MAX = 2 * CW
# QWEN3_VL_LOWC_C2FIRST=1 (read at trace time; default off; the wide layout only, T > 32): the experts any row past
# the first chunk (rows 32 ..) picked take the first compacted positions (then the rest, each group in expert-id
# order), so the second chunk's rows reach only this core's first ceil(min(E, 8 (T - 32)) / nc) slots (28 at 39 rows)
# and the second chunk's gate/up, h and down run only on the tiles holding those slots (4 of 8 tiles at 39 rows), with
# no runtime control flow. The fp32 down sums take the slots in another order, so not byte-identical to the default.
C2FIRST = os.environ.get("QWEN3_VL_LOWC_C2FIRST", "0") == "1"
# QWEN3_VL_LOWC_DYN=1 (read at trace time; default off): the tiles past the first fill of the main buffers (first slot
# >= NRAW: the main tiles whose unused slots' loads are skipped, and every overflow tile) compute only when this core
# has a routed expert in their first slot (0/1-trip nl.fori_loop on a flag row made from the slot matrix: the released
# neuronx-cc has no runtime IF, NCC_ICFG019), so an unused tile runs no gate/up, h or down at all. The overflow tiles go
# after the main tiles (no longer between the first ones). Unused slots add exact zeros today, so the output is
# byte-identical to the default whenever no overflow slot is routed; with an overflow slot routed only the order of
# the fp32 down sums changes. At 13 rows uniformly random routing reaches an overflow slot in ~1% of the layers.
# 1: default PE order, two loops a later tile; 2: one loop a later tile; 3: the main tiles as today, all overflow tiles in
# one loop
DYN_MODE = int(os.environ.get("QWEN3_VL_LOWC_DYN", "0"))
DYN = DYN_MODE > 0
# QWEN3_VL_LOWC_C2BD=1 (read at trace time; default off; with QWEN3_VL_LOWC_C2FIRST, the wide layout with two chunks
# and at most 16 rows in the second): the second chunk's rows go through the experts as the T <= 16 layout does, the
# tokens twice in one PE column tile, so h is a block-diagonal [2I, 2 rows] stationary and one 512-column down matmul
# runs both down halves (two a slot, not four), with one h transpose a slot column instead of two. Its down outputs
# accumulate by slot parity (column tiles 2 (k % 2) + b); the two parities are summed before the cross-core exchange.
# Rows 0..31 are byte-identical to C2FIRST; the second chunk's fp32 sums take another order.
C2BD = os.environ.get("QWEN3_VL_LOWC_C2BD", "0") == "1"
# QWEN3_VL_LOWC_TRIM=1 (read at trace time; default off; exact): with ROUTE_EARLY, the norm-scaled x^T (needed only by
# the first gate/up, which waits for the first weights) is made after the routing, so it no longer holds the Vector
# engine ahead of the expert ids; with C2FIRST, the compaction counts and prefix sums take 3 matmuls instead of 5
# (pick counts of all rows and of the second chunk in one, both prefix sums in one); on the wide layout with LNC2,
# the partial sent to the other core is copied out of PSUM on Scalar and Vector at once, and the received partial is
# added straight from PSUM into x's dtype (no separate copy and cast).
TRIM = os.environ.get("QWEN3_VL_LOWC_TRIM", "0") == "1"
# QWEN3_VL_LOWC_NOSKIP=1 (read at trace time; default off; diagnostic): every slot's weight DMA takes the id row whose
# unused slots are expert 0 (in range), so no runtime-indexed load is skipped; unused slots' affinities are 0, so their
# weights add exact zeros (more weight bytes a step)
NOSKIP = os.environ.get("QWEN3_VL_LOWC_NOSKIP", "0") == "1"
# QWEN3_VL_LOWC_SKIPQ=<s|a|p> (read at trace time; default: QWEN3_VL_LOWC_QMAP's queue): the issue queue of the main
# tiles' weight DMAs that may be skipped (slots past the first fill, whose unused slots carry the out-of-range id).
# p (GpSimd, software DGE) keeps skipped runtime-indexed loads off the hardware DGE queues: on Sync, a skipped load
# leaves the next program's first execution to hang on a sequencer BAD_OPCODE, depending on the programs run before
# it (the 32k decode ladder warm-up crash). Same bytes and order of math: exact.
_SKIPQ = os.environ.get("QWEN3_VL_LOWC_SKIPQ", "")


def tile_slots(T):
    if _TS:
        return int(_TS)
    return 4 if T <= 2 else 8


def _wdma(dst, src, q):
    """Runtime-indexed weight DMA; unused slots carry an out-of-range expert id and are skipped."""
    if q == "pool":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge, oob_mode=nisa.oob_mode.skip)
    else:
        eng = nisa.engine.sync if q == "sp" else nisa.engine.scalar
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=eng, oob_mode=nisa.oob_mode.skip)


def pack_expert_weights(gate_up, down):
    """Served layouts gate_up [E, H, 2, I], down [E, I, H] (torch) -> the packed [E, 128, H / 128 * 2I + H / 2] this
    kernel loads with one DMA an expert. Partition p holds gate_up rows h = h1 * 128 + p (h1 = 0 .. H1-1, gate | up
    each), then the down columns: rows p < I carry down[e, p, :H/2], rows I <= p < 2I carry down[e, p - I, H/2:], the
    rest zeros (~8% more bytes than the two served tensors)."""
    import torch

    E, H, _, I = gate_up.shape
    gu = gate_up.reshape(E, H // P, P, 2 * I).permute(0, 2, 1, 3).reshape(E, P, (H // P) * 2 * I)
    dn = torch.zeros(E, P, H // 2, dtype=down.dtype, device=down.device)
    dn[:, :I] = down[:, :, : H // 2]
    dn[:, I : 2 * I] = down[:, :, H // 2 :]
    return torch.cat([gu, dn], dim=2).contiguous()


def _pow2_scale(amax: float) -> float:
    """The smallest power of two s with amax / s <= 448 (a power of two: the TP group's max is an exact rescale)."""
    import math

    if amax <= 0.0:
        return 1.0
    return 2.0 ** math.ceil(math.log2(amax / FP8_MAX))


def quantize_packed_fp8(packed, gu_cols: int, scales=None):
    """pack_expert_weights' [E, 128, WC] tensor -> (float8_e4m3fn copy, (gate/up scale, down scale)): columns
    [0, gu_cols) divided by the gate/up scale, the rest by the down scale, rounded to nearest e4m3fn. ``scales``: the
    two scales to use (else the power of two above amax / 448 of each region of this tensor)."""
    import torch

    w = packed.float()
    regions = (w[..., :gu_cols], w[..., gu_cols:])
    if scales is None:
        scales = tuple(_pow2_scale(float(r.abs().amax())) for r in regions)
    q = torch.empty(w.shape, dtype=torch.float8_e4m3fn)
    q[..., :gu_cols] = (regions[0] / scales[0]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    q[..., gu_cols:] = (regions[1] / scales[1]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), (float(scales[0]), float(scales[1]))


def quantize_packed_gu_fp8(packed, gu_cols: int):
    """QWEN3_VL_MOE_LOWC_FP8_PART=gu: pack_expert_weights' [E, 128, WC] bf16 tensor -> ([E, 128, gu_cols + 2 (WC -
    gu_cols)] float8_e4m3fn bytes, (gate/up scale, 1.0)): the gate/up columns as e4m3fn at this tensor's power-of-two
    scale, then the down columns' bf16 bytes as they are (the kernels view that part of a loaded row as bf16)."""
    import torch

    q, (s_gu, _) = quantize_packed_fp8(packed, gu_cols)
    dn = packed[..., gu_cols:].to(torch.bfloat16).contiguous().view(torch.float8_e4m3fn)
    return torch.cat([q[..., :gu_cols], dn], dim=-1).contiguous(), (s_gu, 1.0)


def requantize_packed_fp8(q, gu_cols: int, local, group, down_bf16: bool = False):
    """An e4m3fn tensor quantized at the ``local`` scales -> the same at the (larger or equal) ``group`` scales. Both
    are powers of two, so the rescale is exact except for values it moves below e4m3fn's smallest normal."""
    import torch

    if down_bf16:  # quantize_packed_gu_fp8's layout: the down bytes are bf16, left as they are
        out = q.clone()
        out[..., :gu_cols] = (q[..., :gu_cols].float() * (local[0] / group[0])).to(torch.float8_e4m3fn)
        return out.contiguous()
    w = q.float()
    out = torch.empty(w.shape, dtype=torch.float8_e4m3fn)
    out[..., :gu_cols] = (w[..., :gu_cols] * (local[0] / group[0])).to(torch.float8_e4m3fn)
    out[..., gu_cols:] = (w[..., gu_cols:] * (local[1] / group[1])).to(torch.float8_e4m3fn)
    return out.contiguous()


def _pow2_scales(amax):
    """Elementwise _pow2_scale of a tensor of amax values (zeros -> 1)."""
    import torch

    a = amax.double()
    s = torch.exp2(torch.ceil(torch.log2(torch.where(a > 0, a, torch.full_like(a, FP8_MAX)) / FP8_MAX)))
    return s.float()


def col_scales(gate_up, down):
    """gate_up [E, H, 2, I], down [E, I, H] -> power-of-two scales: gate and up per output column per expert [E, I]
    each, down per input row per expert [E, I]."""
    s_g = _pow2_scales(gate_up[:, :, 0].float().abs().amax(dim=1))
    s_u = _pow2_scales(gate_up[:, :, 1].float().abs().amax(dim=1))
    s_d = _pow2_scales(down.float().abs().amax(dim=2))
    return s_g, s_u, s_d


def quantize_packed_fp8_col(gate_up, down, part="all"):
    """Per-column fp8 (QWEN3_VL_MOE_LOWC_FP8_SCALE=col) of the served gate_up [E, H, 2, I] / down [E, I, H]. part
    "all": (pack_expert_weights of the e4m3fn values, the kernel's fp8_col_scale [E, 2, 2I] bf16). part "gu" / "down":
    the bf16 packed tensor with only that part rounded through e4m3fn (exact: e4m3fn times a power of two), for the
    bf16 kernel (accuracy only)."""
    import torch

    s_g, s_u, s_d = col_scales(gate_up, down)
    s_gu = torch.stack([s_g, s_u], dim=1).unsqueeze(1)  # [E, 1, 2, I]
    q_gu = (gate_up.float() / s_gu).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    q_dn = (down.float() / s_d.unsqueeze(2)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if part == "all":
        packed = pack_expert_weights(q_gu.float(), q_dn.float()).to(torch.float8_e4m3fn)
        row = torch.cat([s_g, s_u * s_d], dim=1).to(torch.bfloat16)  # [E, 2I]
        return packed, row.unsqueeze(1).expand(-1, 2, -1).contiguous()
    gu = (q_gu.float() * s_gu).to(gate_up.dtype) if part == "gu" else gate_up
    dn = (q_dn.float() * s_d.unsqueeze(2)).to(down.dtype) if part == "down" else down
    return pack_expert_weights(gu, dn)


def fakequant_packed_fp8(packed, gu_cols: int, part: str):
    """The bf16 packed tensor with only the gate/up (part "gu") or down ("down") columns rounded through e4m3fn at
    this rank's per-layer power-of-two scale (accuracy only: the bf16 kernel runs on it)."""
    q, (s_gu, s_dn) = quantize_packed_fp8(packed, gu_cols)
    out = packed.clone()
    if part == "gu":
        out[..., :gu_cols] = (q[..., :gu_cols].float() * s_gu).to(packed.dtype)
    else:
        out[..., gu_cols:] = (q[..., gu_cols:].float() * s_dn).to(packed.dtype)
    return out


def fp8_aff_factor(fp8_gu_scale: float, fp8_dn_scale: float, silu_exp: bool) -> float:
    """The constant the slot affinities carry with fp8 weights: h = silu(s_gu g) * (s_gu u) * aff, then down = (fp8 *
    s_dn): s_gu * s_dn on the affinities, the gate's s_gu inside the silu (the activation's scale). SILU_EXP computes
    sigmoid(s_gu g) * g, which lacks one more s_gu."""
    return fp8_gu_scale * fp8_dn_scale * (fp8_gu_scale if silu_exp else 1.0)


def fp8_stationary_x(xT, H1, T2, dtype):
    """x^T [128, H1, T2] -> the fp8 double-row stationaries [128, 4, H1, 128]: column tile c holds x^T at columns
    32c .. 32c + T2 (clamped to +-448), zeros elsewhere, so each column tile's matmul writes its own partition group."""
    xq = nl.ndarray((P, CT, H1, P), dtype=dtype, buffer=nl.sbuf)
    nisa.memset(xq, 0.0, engine=nisa.engine.gpsimd)
    nisa.tensor_scalar(dst=xq.ap(pattern=[[CT * H1 * P, P], [H1 * P + CW, CT], [P, H1], [1, T2]], offset=0),
                       data=xT.ap(pattern=[[H1 * T2, P], [0, CT], [T2, H1], [1, T2]], offset=0), op0=nl.minimum,
                       operand0=FP8_MAX, op1=nl.maximum, operand1=-FP8_MAX)
    return xq


def capacity(T, E, nc):
    """Worst-case slots of core 0 (the larger share): min(E, 8T) distinct experts, positions 0, nc, 2nc, ..."""
    return -(-min(E, TOPK * T) // nc)


def tile_plan(T, E, nc, TS, static=None):
    """(main, overflow): (first slot, slots) of the unrolled tiles. Main: the expected count (static_tiles) in tiles of
    TS, the last one split into tiles of LAST (less compute left after the last load lands). Overflow: tiles of TSO up
    to the worst case; their loads are skipped unless routing is that wide, their compute always runs (between main
    tiles, where the PE has slack). QWEN3_VL_LOWC_CAP (measurement only) caps the slots, dropping experts past it."""
    cap = int(os.environ.get("QWEN3_VL_LOWC_CAP", capacity(T, E, nc)))
    U = min(-(-cap // TS), static if static else static_tiles(T, E, nc, TS))
    main = []
    for t in range(U):
        k0, ns = t * TS, min(TS, cap - t * TS)
        step = LAST if t == U - 1 and LAST else (FIRST if t == 0 and FIRST and U > 1 else ns)
        main += [(k, min(step, k0 + ns - k)) for k in range(k0, k0 + ns, step)]
    k = U * TS
    ovf = []
    while k < cap:
        ovf.append((k, min(TSO, cap - k)))
        k += TSO
    return main, ovf


def static_tiles(T, E, nc, TS):
    """Unrolled tiles a core runs: QWEN3_VL_LOWC_STATIC, else enough for the expected number of distinct experts at
    uniformly random routing, E (1 - (1 - 8/E)^T), split over the nc cores."""
    if os.environ.get("QWEN3_VL_LOWC_STATIC"):
        return int(os.environ["QWEN3_VL_LOWC_STATIC"])
    n = E * (1.0 - (1.0 - TOPK / E) ** T) / nc
    return max(1, -(-int(n + 0.999) // TS))


def rstd_rows(x_sb, T, H, eps, col=False):
    """rsqrt(mean(x^2) + eps) of every token, as a row on all 128 partitions: [128, T] fp32 in PSUM (the [T, 128]
    broadcast transposed on the PE, bit-exact), in SBUF."""
    # sum of squares: half the columns on Scalar, half on Vector
    Hh = H // 2
    sq = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((T, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=x_sb[:, 0:Hh], reduce_op=nl.add, reduce_res=ss[:, 0:1])
    sq2 = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=sq2, data=x_sb[:, Hh:H], op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                              operand1=x_sb[:, Hh:H], reduce_op=nl.add, reduce_res=ss[:, 1:2])
    ssq = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ssq, op=nl.add, data=ss, axis=1)
    rstd = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rstd, data=ssq, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=float(eps))
    if RSQRT_POOL:
        # on GpSimd: no Scalar activation-table switch from the attention's exp to rsqrt and back to the router's exp
        nisa.tensor_scalar(dst=rstd, data=rstd, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    else:
        nisa.activation(dst=rstd, op=nl.rsqrt, data=rstd)
    rb = nl.ndarray((T, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(rb, 1.0, engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=rb, data=rb, op0=nl.multiply, operand0=rstd)
    rT = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=rT, data=rb)
    r_sb = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=r_sb, src=rT, engine=nisa.engine.scalar)
    return (r_sb, rstd) if col else r_sb


def route_consts(T, E, NS, nc, s, wide=False, r2=None):
    """Routing / compaction constants (no inputs: scheduled off the critical path). r2 (QWEN3_VL_LOWC_C2FIRST): the
    first row of the second chunk (a 0/1 row selector and an all-ones [E, E] for the count of its experts)."""
    c = {}
    if r2 is not None and TRIM:
        # [all rows | second-chunk rows] selectors: both pick counts in one matmul
        c["onesT12"] = nl.ndarray((T, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(c["onesT12"], 1.0)
        nisa.memset(c["onesT12"][0:r2, 1:2], 0.0)
        c["onesT2"] = None
    elif r2 is not None:
        c["onesT2"] = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(c["onesT2"], 0.0)
        nisa.memset(c["onesT2"][r2:T], 1.0)
    if r2 is not None:
        c["onesEE"] = nl.ndarray((E, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(c["onesEE"], 1.0)
    i = nl.ndarray((1, E), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(i, pattern=[[1, E]], offset=0, channel_multiplier=0)
    c["nud"] = nl.ndarray((1, E), dtype=nl.bfloat16, buffer=nl.sbuf)  # -e * 2^-22: ties go to the lower id
    nisa.tensor_scalar(dst=c["nud"], data=i[0:1], op0=nl.multiply, operand0=-(2.0**-22))
    c["ones1"] = nl.ndarray((1, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(c["ones1"], 1.0)
    if not wide:
        c["selT2"] = nl.ndarray((E, 2, 2 * T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(c["selT2"], 0.0)
    c["onesT"] = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(c["onesT"], 1.0)
    tri_i = nl.ndarray((E, E), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(tri_i, pattern=[[1, E]], offset=0, channel_multiplier=-1)  # f - p
    c["tri"] = nl.ndarray((E, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=c["tri"], data=tri_i, op0=nl.greater, operand0=0)  # tri[l', l] = l' < l
    kk_i = nl.ndarray((E, NS), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(kk_i, pattern=[[nc, NS]], offset=s, channel_multiplier=0)  # this core's positions s, s + nc, ...
    c["kk"] = nl.ndarray((E, NS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c["kk"], src=kk_i)
    l2_i = nl.ndarray((E, 2), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(l2_i, pattern=[[-E, 2]], offset=0, channel_multiplier=1)  # [l, l - E]
    c["l2"] = nl.ndarray((E, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c["l2"], src=l2_i)
    b_i = nl.ndarray((2, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(b_i, pattern=[[0, 1]], offset=0, channel_multiplier=E)  # [0, E]
    c["badd"] = nl.ndarray((2, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c["badd"], src=b_i)
    return c


def route_slots(lg, c, T, E, NS, aff_scale=None, lg_scale=None, chunks=None, bd=False):
    """Router logits lg [T, E] (PSUM) -> exactly top-8 (ties to the lower id), the picked experts compacted; core s of
    nc takes compacted positions s, s + nc, ... Returns ids [2, NS] int32 (row 0: unused slots expert 0, for the first
    fill of each weight buffer; row 1: unused slots E, out of range, their loads skipped) and the renormalised slot
    affinities [128, 2, NS / 4] (see below). The id path runs on the 0/1 pick mask; the affinities follow off that
    path."""
    pt = lg  # the logits with the tie nudge (accumulated on the PE)
    top8 = nl.ndarray((T, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=pt)
    msk = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=msk, data=pt, op0=nl.greater_equal, operand0=top8[:, TOPK - 1 : TOPK])
    # picks per expert on the PE -> active mask, exclusive prefix (compacted position), one-hot slot matrix
    if c.get("onesT12") is not None:
        # QWEN3_VL_LOWC_TRIM with C2FIRST: [act | act2] from one count matmul; [prefix act1 + n2 | prefix act2] from
        # one prefix matmul over [act1 | act2] plus the n2 broadcast; pos = act2 ? prefix act2 : prefix act1 + n2. The
        # same integers as below (exact in fp32).
        ps_c = nl.ndarray((E, 2), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps_c, msk, c["onesT12"])
        a12 = nl.ndarray((E, 2), dtype=nl.float32, buffer=nl.sbuf)  # [act | act2]
        nisa.tensor_scalar(dst=a12, data=ps_c, op0=nl.greater, operand0=0.0)
        act, act2 = a12[:, 0:1], a12[:, 1:2]
        m2 = nl.ndarray((E, 2), dtype=nl.float32, buffer=nl.sbuf)  # [act1 | act2]
        nisa.tensor_tensor(dst=m2[:, 0:1], data1=act, data2=act2, op=nl.subtract)
        nisa.tensor_copy(dst=m2[:, 1:2], src=act2, engine=nisa.engine.gpsimd)
        ps_r = nl.ndarray((E, 2), dtype=nl.float32, buffer=nl.psum)  # [prefix act1 + n2 | prefix act2]
        nisa.nc_matmul(ps_r, c["tri"], m2, accumulate=False)
        nisa.nc_matmul(ps_r[:, 0:1], c["onesEE"], act2, accumulate=True)
        nact2 = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nact2, data=act2, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
        t2 = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t2, data=ps_r[:, 1:2], op0=nl.multiply, operand0=act2)
        pos = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)  # act2 ? p2 : q (0/1 weights: exact)
        nisa.tensor_scalar(dst=pos, data=ps_r[:, 0:1], op0=nl.multiply, operand0=nact2, op1=nl.add, operand1=t2)
    else:
        ps_cnt = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps_cnt, msk, c["onesT"])
        act = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=act, data=ps_cnt, op0=nl.greater, operand0=0.0)
        ps_pos = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.psum)
    if c.get("onesT12") is not None:
        pass
    elif "onesT2" in c:
        # QWEN3_VL_LOWC_C2FIRST: act2 = experts a second-chunk row picked, first (prefix over act2); the others after
        # them (n2 + prefix over act - act2). Integer counts in fp32: exact.
        ps_c2 = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps_c2, msk, c["onesT2"])
        act2 = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=act2, data=ps_c2, op0=nl.greater, operand0=0.0)
        act1 = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=act1, data1=act, data2=act2, op=nl.subtract)
        ps_p2 = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps_p2, c["tri"], act2)
        nisa.nc_matmul(ps_pos, c["tri"], act1, accumulate=False)  # q = prefix over act1 + n2
        nisa.nc_matmul(ps_pos, c["onesEE"], act2, accumulate=True)
        q = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=q, src=ps_pos)
        dq = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dq, data1=ps_p2, data2=q, op=nl.subtract)
        pos = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)  # act2 ? p2 : q
        nisa.tensor_scalar(dst=pos, data=dq, op0=nl.multiply, operand0=act2, op1=nl.add, operand1=q)
    else:
        nisa.nc_matmul(ps_pos, c["tri"], act)
        pos = ps_pos
    msl = nl.ndarray((E, NS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=msl, data=c["kk"], op0=nl.equal, operand0=pos, op1=nl.multiply, operand1=act)
    c["msl"] = msl
    # ids: sum_l msl[l, j] * [l, l - E] + [0, E]
    ps_id = nl.ndarray((2, NS), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(ps_id, c["l2"], msl)
    ids = nl.ndarray((2, NS), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ids, data=ps_id, op0=nl.add, operand0=c["badd"])
    # affinities: exp(lg - max) on the picks, renormalised (the softmax denominator cancels)
    nmx = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    ex = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    if lg_scale is None:
        nisa.tensor_scalar(dst=nmx, data=top8[:, 0:1], op0=nl.multiply, operand0=-1.0)
        nisa.activation(dst=ex, op=nl.exp, data=lg, bias=nmx)
    else:
        # unscaled logits (QWEN3_VL_LOWC_ROUTE_EARLY): exp(rstd * l - rstd * max)
        nisa.tensor_scalar(dst=nmx, data=top8[:, 0:1], op0=nl.multiply, operand0=lg_scale, op1=nl.multiply,
                           operand1=-1.0)
        nisa.activation(dst=ex, op=nl.exp, data=lg, bias=nmx, scale=lg_scale)
    sel = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    ksum = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=sel, data=msk, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=ex,
                              reduce_op=nl.add, reduce_res=ksum)
    rk = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rk, data=ksum)
    nisa.tensor_scalar(dst=sel, data=sel, op0=nl.multiply, operand0=rk)
    tp = nl.ndarray((E, T), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=tp, data=sel)
    if chunks is not None:
        return ids, _wide_affs(tp, c["msl"], E, NS, chunks, aff_scale, bd=bd)
    selT = c["selT2"]  # [E, 2, 2T]: [sel^T | 0] and [0 | sel^T]
    nisa.tensor_copy(dst=selT.ap(pattern=[[4 * T, E], [3 * T, 2], [1, T]], offset=0),
                     src=tp.ap(pattern=[[T, E], [0, 2], [1, T]], offset=0))
    # slot 4m + cc's affinities, layout of the gate/up output: [32cc + r, a, m] = aff of token r - aT for
    # aT <= r < aT + T, else 0 (a = 0: the rows that feed the first down half, a = 1: the second)
    NS4 = NS // CT
    ps_a = nl.ndarray((P, 2, NS4), dtype=nl.float32, buffer=nl.psum)
    for cc in range(CT):
        for a in range(2):
            nisa.nc_matmul(ps_a[CW * cc : CW * cc + 2 * T, a, :], selT[:, a, :],
                           msl.ap(pattern=[[NS, E], [CT, NS4]], offset=cc), tile_position=(0, CW * cc),
                           tile_size=(P, CW))
    affs = nl.ndarray((P, 2, NS4), dtype=nl.float32, buffer=nl.sbuf)
    if aff_scale is None:
        nisa.tensor_copy(dst=affs, src=ps_a)
    else:
        # fp8 weights: their scales ride on the affinities (fp8_aff_factor)
        nisa.tensor_scalar(dst=affs, data=ps_a, op0=nl.multiply, operand0=aff_scale)
    return ids, affs


def _wide_affs(tp, msl, E, NS, chunks, aff_scale, bd=False):
    """QWEN3_VL_LOWC_WIDE: the slot affinities in the wide gate/up layout, [128, NCH, NS / 4, 4]: [32cc + r, ch, m,
    2a + a'] = aff of token t0 + r of chunk ch (t0, tc), r < tc, for slot 4m + cc when a == a', else 0 (a = the down
    half, a' = the column half of h it multiplies: the [h; 0] / [0; h] down stationaries)."""
    NCH = len(chunks)
    NS4 = NS // CT
    selT = nl.ndarray((E, chunks[-1][0] + chunks[-1][1]), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=selT, src=tp)
    ps_a = nl.ndarray((P, NCH, NS4), dtype=nl.float32, buffer=nl.psum)
    for ch, (t0, tc) in enumerate(chunks):
        for cc in range(CT):
            nisa.nc_matmul(ps_a[CW * cc : CW * cc + tc, ch, :], selT[:, t0 : t0 + tc],
                           msl.ap(pattern=[[NS, E], [CT, NS4]], offset=cc), tile_position=(0, CW * cc),
                           tile_size=(P, CW))
    affs = nl.ndarray((P, NCH, NS4, 4), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(affs, 0.0)
    nisa.tensor_scalar(dst=affs.ap(pattern=[[NCH * NS4 * 4, P], [4, NCH * NS4], [3, 2]], offset=0),
                       data=ps_a.ap(pattern=[[NCH * NS4, P], [1, NCH * NS4], [0, 2]], offset=0), op0=nl.multiply,
                       operand0=1.0 if aff_scale is None else aff_scale)
    if not bd:
        return affs
    # QWEN3_VL_LOWC_C2BD: the second chunk in the T <= 16 layout, [32cc + r, a, m] = aff of token t0 + r - a tc for
    # a tc <= r < (a + 1) tc, else 0 (a = the down half that row feeds)
    t0, tc = chunks[1]
    selT2 = nl.ndarray((E, 2, 2 * tc), dtype=nl.float32, buffer=nl.sbuf)  # [sel^T | 0] and [0 | sel^T]
    nisa.memset(selT2, 0.0)
    nisa.tensor_copy(dst=selT2.ap(pattern=[[4 * tc, E], [3 * tc, 2], [1, tc]], offset=0),
                     src=selT.ap(pattern=[[selT.shape[1], E], [0, 2], [1, tc]], offset=t0))
    ps_a1 = nl.ndarray((P, 2, NS4), dtype=nl.float32, buffer=nl.psum)
    for cc in range(CT):
        for a in range(2):
            nisa.nc_matmul(ps_a1[CW * cc : CW * cc + 2 * tc, a, :], selT2[:, a, :],
                           msl.ap(pattern=[[NS, E], [CT, NS4]], offset=cc), tile_position=(0, CW * cc),
                           tile_size=(P, CW))
    affs1 = nl.ndarray((P, 2, NS4), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=affs1, data=ps_a1, op0=nl.multiply, operand0=1.0 if aff_scale is None else aff_scale)
    return affs, affs1


@nki.jit
def moe_lowc_bf16(x, gamma, router_w, w_all, eps=1e-6, fp8_gu_scale=None, fp8_dn_scale=None, fp8_col_scale=None,
                  fp8_down_bf16=False, h=None):
    """x [T, H] bf16 (pre-norm), gamma [1, H], router_w [H, E] bf16, w_all [E, 128, H / 128 * 2I + H / 2] bf16
    (pack_expert_weights of the served gate_up / down), or float8_e4m3fn (quantize_packed_fp8) with its two scales as
    fp8_gu_scale / fp8_dn_scale, or with its per-column scales as fp8_col_scale [E, 2, 2I] (quantize_packed_fp8_col).
    fp8_down_bf16 (with the constant scales): w_all is quantize_packed_gu_fp8's layout, e4m3fn gate/up and the down
    rows' bf16 bytes (viewed as bf16 in SBUF; fp8_dn_scale 1.0). Returns the fp32 partial [T, H]. With ``h`` [T, H]
    (QWEN3_VL_LOWC_RESID): the block's input is x + h, and the kernel returns (partial, x + h)."""
    T, H = x.shape
    E = router_w.shape[1]
    H1 = H // P
    MIX = fp8_down_bf16  # fp8 gate/up, bf16 down bytes (H bytes: H / 2 bf16 columns)
    GU = w_all.shape[2] - (H if MIX else H // 2)  # gate/up columns of a packed row
    W = GU // H1
    I = W // 2
    WC = GU + (H if MIX else H // 2)
    WD = WIDE and T > CW // 2  # the wide layout (QWEN3_VL_LOWC_WIDE)
    kernel_assert(T <= (WIDE_MAX if WD else CW // 2) and E == P and w_all.shape[1] == P and GU == H1 * W and W <= P,
                  f"need T <= 16 (64 with QWEN3_VL_LOWC_WIDE=1), E == 128, 2I <= 128 (T={T}, E={E}, I={I})")
    # wide: token chunks (first row, rows) of up to 32, one PE column tile's rows each
    chunks = [(t0, min(CW, T - t0)) for t0 in range(0, T, CW)] if WD else None
    NCH = len(chunks) if WD else 1
    _, nc, s = get_verified_program_sharding_info("moe_lowc_bf16", (0, 1))
    TS = tile_slots(T)
    TPAD = (T + 15) // 16 * 16
    main, ovf = tile_plan(T, E, nc, TS, static=OVNOB[0] if (WD and OVNOB) else None)
    NRAW = sum(ns for _, ns in main[:NBUF])  # the first fill of each main weight buffer
    TMAX = max(ns for _, ns in main)
    TJ = -(-max(ns for _, ns in main + ovf) // CT)  # slot columns per PE column tile
    kernel_assert(H == CT * OCH and all(k0 % CT == 0 for k0, _ in main + ovf), "need H == 2048, tiles 4-aligned")
    NS = E // nc
    FP8 = fp8_gu_scale is not None  # one constant scale per layer and region
    COL = fp8_col_scale is not None  # per-column scales
    DR = (FP8 or COL) and FP8_DOUBLE_ROW
    if FP8 or COL:
        kernel_assert(not (FP8 and COL), "fp8 experts take constant or per-column scales, not both")
        kernel_assert(not MIX or (FP8 and GU % 2 == 0), "bf16 down rows need the constant gate/up scale")
        kernel_assert(not FP8 or fp8_dn_scale is not None, "fp8 experts need both scales")
        kernel_assert(not DR or H1 % 2 == 0, "fp8 double-row gate/up pairs the H tiles")
        kernel_assert(not WD or not (COL or DR), "QWEN3_VL_LOWC_WIDE: constant fp8 scales only, not double-row")
        print(f"MOE_LOWC trace: T={T} wide={int(WD)} fp8=1 scale={'col' if COL else 'layer'} down_bf16={int(MIX)} "
              f"double_row={int(DR)} "
              f"gu_scale={fp8_gu_scale} dn_scale={fp8_dn_scale}", file=sys.stderr, flush=True)

    # NBUF main weight buffers (main tile t in buffer t % NBUF) and one overflow buffer, cleared once (its loads are
    # usually skipped); one packed [128, WC] row set a slot, one DMA an expert
    bufs = [nl.ndarray((P, TMAX, WC), dtype=w_all.dtype, buffer=nl.sbuf) for _ in range(NBUF)]
    rw = nl.ndarray((P, H1, E), dtype=router_w.dtype, buffer=nl.sbuf)  # rw[p, h1] = router_w[h1 * 128 + p]
    nisa.dma_copy(dst=rw, src=router_w.ap(pattern=[[E, P], [P * E, H1], [1, E]], offset=0),
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    # QWEN3_VL_LOWC_C2FIRST: the second chunk's experts first; its rows only on this core's first C2S slots
    C2S = -(-min(E, TOPK * (T - CW)) // nc) if (WD and C2FIRST and NCH == 2) else None
    if C2S is not None and C2S >= capacity(T, E, nc):
        C2S = None
    BD = C2BD and C2S is not None and 2 * chunks[1][1] <= CW  # QWEN3_VL_LOWC_C2BD
    cs = route_consts(T, E, NS, nc, s, wide=WD, r2=CW if C2S is not None else None)
    if WD and C2FIRST:
        print(f"MOE_LOWC trace: T={T} c2first second-chunk slots {C2S} of {capacity(T, E, nc)} c2bd={int(BD)} "
              f"trim={int(TRIM)}", file=sys.stderr, flush=True)
    if COL:
        # every expert's scale row (partition = expert), and the constants that spread the slots' rows (no inputs)
        NS4U = -(-max(k0 + ns for k0, ns in main + ovf) // CT)  # slot columns of a column tile, up to the worst case
        rsc = nl.ndarray((E, W), dtype=fp8_col_scale.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rsc, src=fp8_col_scale.ap(pattern=[[2 * W, E], [1, W]], offset=0),
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
        sones = nl.ndarray((E, 2 * T), dtype=fp8_col_scale.dtype, buffer=nl.sbuf)
        nisa.memset(sones, 1.0, engine=nisa.engine.gpsimd)
        SS = nl.ndarray((P, NS4U * W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(SS, 0.0, engine=nisa.engine.gpsimd)

    # norm, feature-major x^T [128, H1, T] (h = h1 * 128 + p, the weights' row order), router logits
    x_sb = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
    xo = None
    if h is None:
        nisa.dma_copy(dst=x_sb, src=x, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    else:
        # QWEN3_VL_LOWC_RESID: the layer's first residual add here (x + h, the all-reduced attention output), both
        # operands loaded at once on the two hardware queues, summed on Vector (fp32 sum rounded to x's dtype, as the
        # graph's add, as moe_lowc_t1 does), the sum stored (each core its H half) for the second add
        kernel_assert(tuple(h.shape) == (T, H), f"h must be [T, H] (got {tuple(h.shape)})")
        xr_sb = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
        h_sb = nl.ndarray((T, H), dtype=h.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xr_sb, src=x, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        nisa.dma_copy(dst=h_sb, src=h, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
        nisa.tensor_tensor(dst=x_sb, data1=xr_sb, data2=h_sb, op=nl.add)
        xo = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
    g16 = nl.ndarray((H1, P), dtype=gamma.dtype, buffer=nl.sbuf)  # gamma as H1 rows of 128
    nisa.dma_copy(dst=g16, src=gamma.reshape((H1, P)), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    if xo is not None:  # behind the gamma load on its queue (gamma is on the router's path)
        Hc = H // nc
        nisa.dma_copy(dst=xo[:, s * Hc : (s + 1) * Hc], src=x_sb[:, s * Hc : (s + 1) * Hc],
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    tpg = nl.ndarray((P, H1), dtype=gamma.dtype, buffer=nl.psum)
    nisa.nc_transpose(dst=tpg, data=g16)
    gT = nl.ndarray((P, H1), dtype=gamma.dtype, buffer=nl.sbuf)  # gT[p, h1] = gamma[h1 * 128 + p]
    nisa.tensor_copy(dst=gT, src=tpg)
    # x^T first (exact bf16 transposes, not waiting for the norm), then bf16((x * rstd) * gamma) in that layout, the
    # tokens twice: [128, H1, 2T]. Router and experts both read bf16(normed x), as the HF model does. (Routing from
    # bf16(x * gamma) with the norm scale applied inside the softmax moved the affinities by ~4e-3 rel-RMS.)
    tpx = nl.ndarray((P, H1, TPAD), dtype=nl.bfloat16, buffer=nl.psum)
    for h1 in range(H1):
        nisa.nc_transpose(dst=tpx[:, h1, 0:T], data=x_sb[:, h1 * P : (h1 + 1) * P])
    ps_lg = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.psum)
    rcol = None
    if ROUTE_EARLY:
        # the router on bf16(x * gamma) first, off the norm's path (the ids do not need rstd)
        xg = nl.ndarray((P, H1, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=xg, data1=tpx[:, :, 0:T], data2=gT.ap(pattern=[[H1, P], [1, H1], [0, T]], offset=0),
                           op=nl.multiply)
        nisa.nc_matmul(ps_lg, cs["ones1"], cs["nud"], accumulate=False)
        for h1 in range(H1):
            nisa.nc_matmul(ps_lg, xg[:, h1, :], rw[:, h1, :], accumulate=True)
        rT, rcol = rstd_rows(x_sb, T, H, eps, col=True)
    else:
        rT = rstd_rows(x_sb, T, H, eps)
    def norm_x():
        xr = nl.ndarray((P, H1, T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=xr, data1=tpx[:, :, 0:T], data2=rT.ap(pattern=[[T, P], [0, H1], [1, T]], offset=0),
                           op=nl.multiply)
        xT1 = None
        if WD:  # the tokens once: [128, H1, T]
            xT = nl.ndarray((P, H1, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=xT, data1=xr, data2=gT.ap(pattern=[[H1, P], [1, H1], [0, T]], offset=0),
                               op=nl.multiply)
            if BD:  # QWEN3_VL_LOWC_C2BD: the second chunk's tokens twice [128, H1, 2 tc] (the same bf16 values)
                t1_, tc1 = chunks[1]
                xT1 = nl.ndarray((P, H1, 2 * tc1), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=xT1.ap(pattern=[[H1 * 2 * tc1, P], [2 * tc1, H1], [tc1, 2], [1, tc1]], offset=0),
                                   data1=xr.ap(pattern=[[H1 * T, P], [T, H1], [0, 2], [1, tc1]], offset=t1_),
                                   data2=gT.ap(pattern=[[H1, P], [1, H1], [0, 2], [0, tc1]], offset=0), op=nl.multiply)
        else:
            xT = nl.ndarray((P, H1, 2 * T), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=xT.ap(pattern=[[H1 * 2 * T, P], [2 * T, H1], [T, 2], [1, T]], offset=0),
                               data1=xr.ap(pattern=[[H1 * T, P], [T, H1], [0, 2], [1, T]], offset=0),
                               data2=gT.ap(pattern=[[H1, P], [1, H1], [0, 2], [0, T]], offset=0), op=nl.multiply)
        return xT, xT1

    LATE_X = TRIM and ROUTE_EARLY  # QWEN3_VL_LOWC_TRIM: x^T after the routing (it waits for the first weights anyway)
    if not LATE_X:
        xT, xT1 = norm_x()
    if not ROUTE_EARLY:
        nisa.nc_matmul(ps_lg, cs["ones1"], cs["nud"], accumulate=False)
        for h1 in range(H1):
            nisa.nc_matmul(ps_lg, xT[:, h1, 0:T], rw[:, h1, :], accumulate=True)
    ids, affs = route_slots(ps_lg, cs, T, E, NS,
                            aff_scale=fp8_aff_factor(fp8_gu_scale, fp8_dn_scale, SILU_EXP) if FP8 else None,
                            lg_scale=rcol, chunks=chunks, bd=BD)
    affs1 = None
    if BD:
        affs, affs1 = affs
    if LATE_X:
        xT, xT1 = norm_x()
    xq = fp8_stationary_x(xT, H1, 2 * T, w_all.dtype) if DR else None
    if COL:
        # SS[32c + r, 2I j + n] = scale row n of slot 4j + c (r < 2T), the gate/up output layout: the one-hot slot
        # matrix times the scale rows on the PE (exact: 0/1 times powers of two), 5 slot columns a PSUM bank
        SCH = OCH // W
        ps_s = nl.ndarray((P, SCH * W), dtype=nl.float32, buffer=nl.psum)
        for c in range(CT):
            mv = nl.ndarray((E, NS4U, W), dtype=fp8_col_scale.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=mv, data1=cs["msl"].ap(pattern=[[NS, E], [CT, NS4U], [0, W]], offset=c),
                               data2=rsc.ap(pattern=[[W, E], [0, NS4U], [1, W]], offset=0), op=nl.multiply)
            for j0 in range(0, NS4U, SCH):
                nj_ = min(SCH, NS4U - j0)
                nisa.nc_matmul(ps_s[CW * c : CW * c + 2 * T, 0 : nj_ * W], sones,
                               mv.ap(pattern=[[NS4U * W, E], [1, nj_ * W]], offset=j0 * W),
                               tile_position=(0, CW * c), tile_size=(P, CW))
                nisa.tensor_copy(dst=SS[CW * c : CW * c + 2 * T, j0 * W : (j0 + nj_) * W],
                                 src=ps_s[CW * c : CW * c + 2 * T, 0 : nj_ * W])
    tb = {"ids": ids, "affs": affs, "affs1": affs1}
    # overflow tile i follows main tile OVAT + i; two overflow buffers (alternating) when two overflow tiles are
    # adjacent in that order, else one
    order = [("m", t) for t in range(len(main))]
    DY = DYN and (len(ovf) > 0 or any(k0 >= NRAW for k0, _ in main))
    if DY:
        order += [("o", i) for i in range(len(ovf))]  # in slot order, after the main tiles
    else:
        for i in range(len(ovf)):
            order.insert(min(OVAT + 1 + (OVNOB[1] if (WD and OVNOB) else OVSTEP) * i, len(order)), ("o", i))
    NOB = 2 if any(order[i][0] == order[i + 1][0] == "o" for i in range(len(order) - 1)) else 1
    if WD and OVNOB and ovf:  # QWEN3_VL_LOWC_WIDE_OVNOB: one buffer per overflow tile
        NOB = len(ovf)
    obufs = []
    for _ in range(NOB if ovf else 0):  # (after the routing in program order: off its path)
        obufs.append(nl.ndarray((P, max(ns for _, ns in ovf), WC), dtype=w_all.dtype, buffer=nl.sbuf))
        nisa.memset(obufs[-1], 0.0, engine=getattr(nisa.engine, _OMS))

    # the down output of every tile accumulates in one PSUM bank, [32q + aT + t, j] = token t, column
    # 1024a + 512(q % 2) + j: PE column tile q takes the slots of parity q // 2, 512 columns of both down halves
    if WD:
        # wide: [32q + t, ch, j] = token t0 + t of chunk ch, column 512q + j (q = 2a + b: down half a, 512-column
        # block b of it); gate/up [32c + t, ch, ...] per chunk; transposes [r, ch, j, a, 32c + t]
        acc = nl.ndarray((P, NCH, OCH), dtype=nl.float32, buffer=nl.psum)
        ps_g = [nl.ndarray((P, NCH, TJ * W), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
        ps_t = [nl.ndarray((W, NCH, TJ, 2, P), dtype=nl.bfloat16, buffer=nl.psum) for _ in range(2)]
    else:
        acc = nl.ndarray((P, OCH), dtype=nl.float32, buffer=nl.psum)
        ps_g = [nl.ndarray((P, TJ * W), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
        ps_t = [nl.ndarray((W, TJ, P), dtype=nl.bfloat16, buffer=nl.psum) for _ in range(2)]
    nisa.memset(acc, 0.0, engine=nisa.engine.vector)
    NS4 = NS // CT

    def issue(wb, k0, ns, qmap=_QMAP, split=False):
        for k in range(ns):
            r = nisa.register_alloc()
            row = 0 if (k0 + k < NRAW or NOSKIP) else 1
            nisa.register_load(r, tb["ids"][row : row + 1, k0 + k : k0 + k + 1])
            src = w_all.select(dim=0, index=r)
            q1 = _QNAME[_SKIPQ if (_SKIPQ and row == 1) else qmap[k % len(qmap)]]
            if split and WSPLIT == "trim":
                _wdma(wb[:, k, 0:GU], src[:, 0:GU], q1)
                _wdma(wb[0:W, k, GU:WC], src[0:W, GU:WC], _QNAME[_WQ2])
            elif split and WSPLIT == "half":
                _wdma(wb[0:HP, k, :], src[0:HP, :], q1)
                _wdma(wb[HP:P, k, :], src[HP:P, :], _QNAME[_WQ2])
            else:
                _wdma(wb[:, k, :], src, q1)

    # Slot k of a tile sits in PE column tile c = k % 4 (column j = k // 4): gate/up accumulates every H tile into
    # partitions 32c .. 32c + 2T (the tokens twice), the four column tiles side by side, so the elementwise ops run on
    # all 128 partitions (four slots at once) and nothing is summed across partitions.
    def chunks_at(k0):  # the chunks a tile from slot k0 runs (QWEN3_VL_LOWC_C2FIRST: chunk 1 only on slots < C2S)
        return chunks if (C2S is None or k0 < C2S) else chunks[:1]

    def gate_up(wb, ns, ps, k0=0):
        if DR:
            # H tiles 2i, 2i + 1 in one matmul (rows W apart in a slot's packed row, a multiple of 32), no column
            # tiling: column tile c's stationary is zero outside columns 32c .. 32c + 2T, so its slots land on
            # partitions 32c .. 32c + 2T as in the bf16 layout and add zeros elsewhere
            for i in range(H1 // 2):
                for c in range(min(CT, ns)):
                    nj = len(range(c, ns, CT))
                    nisa.nc_matmul(ps[:, 0 : nj * W], xq[:, c, 2 * i : 2 * i + 2, :],
                                   wb.ap(pattern=[[wb.shape[1] * WC, P], [W, 2], [CT * WC, nj], [1, W]],
                                         offset=c * WC + 2 * i * W),
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=(i > 0 or c > 0))
            return
        if WD:
            for ch, (t0, tc) in enumerate(chunks_at(k0)):
                bd = BD and ch == 1  # QWEN3_VL_LOWC_C2BD: the second chunk's tokens twice
                rows = 2 * tc if bd else tc
                for h1 in range(H1):
                    for c in range(min(CT, ns)):
                        nj = len(range(c, ns, CT))
                        nisa.nc_matmul(ps[CW * c : CW * c + rows, ch, 0 : nj * W],
                                       xT1[:, h1, :] if bd else xT[:, h1, t0 : t0 + tc],
                                       wb.ap(pattern=[[wb.shape[1] * WC, P], [CT * WC, nj], [1, W]],
                                             offset=c * WC + h1 * W),
                                       tile_position=(0, CW * c), tile_size=(P, CW), accumulate=(h1 > 0))
            return
        for h1 in range(H1):
            for c in range(min(CT, ns)):
                nj = len(range(c, ns, CT))
                nisa.nc_matmul(ps[CW * c : CW * c + 2 * T, 0 : nj * W], xT[:, h1, :],
                               wb.ap(pattern=[[wb.shape[1] * WC, P], [CT * WC, nj], [1, W]], offset=c * WC + h1 * W),
                               tile_position=(0, CW * c), tile_size=(P, CW), accumulate=(h1 > 0))

    def down_wide(wb, k0, ns, ps, pt):
        nj = -(-ns // CT)
        NS4A = NS // CT
        for ch, (t0, tc) in enumerate(chunks_at(k0)):
            o = ch * TJ * W
            sg = nl.ndarray((P, nj, I), dtype=nl.float32, buffer=nl.sbuf)
            gate = ps.ap(pattern=[[NCH * TJ * W, P], [W, nj], [1, I]], offset=o)
            if SILU_EXP:
                nisa.activation(dst=sg, op=nl.exp, data=gate, scale=-fp8_gu_scale if FP8 else -1.0)
                nisa.tensor_scalar(dst=sg, data=sg, op0=nl.add, operand0=1.0)
                nisa.reciprocal(dst=sg, data=sg)
                nisa.tensor_tensor(dst=sg, data1=sg, data2=gate, op=nl.multiply)
            elif FP8:
                nisa.activation(dst=sg, op=nl.silu, data=gate, scale=fp8_gu_scale)
            else:
                nisa.activation(dst=sg, op=nl.silu, data=gate)
            nisa.tensor_tensor(dst=sg, data1=sg, data2=ps.ap(pattern=[[NCH * TJ * W, P], [W, nj], [1, I]],
                                                              offset=o + I), op=nl.multiply)
            if BD and ch == 1:
                # QWEN3_VL_LOWC_C2BD: h [128, j, 2I], row 32c + a tc + t = token t0 + t for down half a (columns a I ..),
                # zeros elsewhere: the transposed rows 32c .. 32c + 2 tc are a block-diagonal [2I, 2 tc] stationary
                h2b = nl.ndarray((P, nj, W), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=h2b.ap(pattern=[[nj * W, P], [W, nj], [I, 2], [1, I]], offset=0),
                                   data1=sg.ap(pattern=[[nj * I, P], [I, nj], [0, 2], [1, I]], offset=0),
                                   data2=tb["affs1"].ap(pattern=[[2 * NS4A, P], [1, nj], [NS4A, 2], [0, I]],
                                                        offset=k0 // CT), op=nl.multiply)
                for j in range(nj):
                    nisa.nc_transpose(dst=pt[:, ch, j, 0, :], data=h2b[:, j, :])
                hT1 = nl.ndarray((W, nj, P), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=hT1, src=pt[:, ch, 0:nj, 0, :])
                for k in range(ns):
                    c, j = k % CT, k // CT
                    for b in range(2):
                        q = 2 * (k % 2) + b  # by slot parity: [32q + a tc + t, 1, j] = token t0 + t, column 1024a + 512b + j
                        col = (GU // 2 if MIX else GU) + b * OCH
                        wd = wb.view(nl.bfloat16) if MIX else wb
                        nisa.nc_matmul(acc[CW * q : CW * q + 2 * tc, ch, :], hT1[:, j, CW * c : CW * c + 2 * tc],
                                       wd[0:W, k, col : col + OCH], tile_position=(0, CW * q), tile_size=(P, CW),
                                       accumulate=True)
                continue
            # h2[32c + t, j, a, :] = [h, 0] (a = 0) or [0, h] (a = 1), h = silu(g) * u * aff of token t0 + t
            h2 = nl.ndarray((P, nj, 2, W), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=h2.ap(pattern=[[nj * 4 * I, P], [4 * I, nj], [I, 4], [1, I]], offset=0),
                               data1=sg.ap(pattern=[[nj * I, P], [I, nj], [0, 4], [1, I]], offset=0),
                               data2=tb["affs"].ap(pattern=[[NCH * NS4A * 4, P], [4, nj], [1, 4], [0, I]],
                                                   offset=(ch * NS4A + k0 // CT) * 4),
                               op=nl.multiply)
            for j in range(nj):
                for a in range(2):
                    nisa.nc_transpose(dst=pt[:, ch, j, a, :], data=h2[:, j, a, :])
            hT = nl.ndarray((W, nj, 2, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=hT, src=pt[:, ch, 0:nj])
            for k in range(ns):
                c, j = k % CT, k // CT
                for a in range(2):
                    for b in range(2):
                        q = 2 * a + b
                        col = (GU // 2 if MIX else GU) + b * OCH
                        wd = wb.view(nl.bfloat16) if MIX else wb
                        nisa.nc_matmul(acc[CW * q : CW * q + tc, ch, :], hT[:, j, a, CW * c : CW * c + tc],
                                       wd[0:W, k, col : col + OCH], tile_position=(0, CW * q), tile_size=(P, CW),
                                       accumulate=True)

    def down(wb, k0, ns, ps, pt):
        if WD:
            return down_wide(wb, k0, ns, ps, pt)
        nj = -(-ns // CT)
        # h = silu(g) * u * aff [128, j, 2I] bf16: row 32c + t (t < T) has h of token t at columns 0:I, row
        # 32c + T + t at columns I:2I, zeros elsewhere, so the transposed rows 32c .. 32c + 2T are a block-diagonal
        # stationary [2I, 2T] and one matmul runs both down halves (rows 0:I and I:2I of the packed weights)
        sg = nl.ndarray((P, nj, I), dtype=nl.float32, buffer=nl.sbuf)
        gate = ps.ap(pattern=[[TJ * W, P], [W, nj], [1, I]], offset=0)
        if COL:
            gs = nl.ndarray((P, nj, I), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gs, data1=gate, data2=SS.ap(pattern=[[NS4U * W, P], [W, nj], [1, I]],
                                                                offset=(k0 // CT) * W), op=nl.multiply)
            gate = gs
        if SILU_EXP:
            # silu(g) = g / (1 + exp(-g)) on the exp table the attention softmax and the router already hold: no
            # Scalar activation-table switch between them and this layer's silu
            nisa.activation(dst=sg, op=nl.exp, data=gate, scale=-fp8_gu_scale if FP8 else -1.0)
            nisa.tensor_scalar(dst=sg, data=sg, op0=nl.add, operand0=1.0)
            nisa.reciprocal(dst=sg, data=sg)
            nisa.tensor_tensor(dst=sg, data1=sg, data2=gate, op=nl.multiply)
        elif FP8:
            nisa.activation(dst=sg, op=nl.silu, data=gate, scale=fp8_gu_scale)
        else:
            nisa.activation(dst=sg, op=nl.silu, data=gate)
        nisa.tensor_tensor(dst=sg, data1=sg, data2=ps.ap(pattern=[[TJ * W, P], [W, nj], [1, I]], offset=I),
                           op=nl.multiply)
        if COL:  # the up column scale times the down row scale
            nisa.tensor_tensor(dst=sg, data1=sg, data2=SS.ap(pattern=[[NS4U * W, P], [W, nj], [1, I]],
                                                              offset=(k0 // CT) * W + I), op=nl.multiply)
        h2 = nl.ndarray((P, nj, W), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=h2.ap(pattern=[[nj * W, P], [W, nj], [I, 2], [1, I]], offset=0),
                           data1=sg.ap(pattern=[[nj * I, P], [I, nj], [0, 2], [1, I]], offset=0),
                           data2=tb["affs"].ap(pattern=[[2 * NS4, P], [1, nj], [NS4, 2], [0, I]], offset=k0 // CT),
                           op=nl.multiply)
        for j in range(nj):
            nisa.nc_transpose(dst=pt[:, j, :], data=h2[:, j, :])
        hT = nl.ndarray((W, nj, P), dtype=nl.bfloat16, buffer=nl.sbuf)  # hT[r, j, 32c + t]
        nisa.tensor_copy(dst=hT, src=pt[:, 0:nj, :])
        for k in range(ns):
            c, j = k % CT, k // CT
            for b in range(2):
                q = 2 * (k % 2) + b
                col = (GU // 2 if MIX else GU) + b * OCH
                wd = wb.view(nl.bfloat16) if MIX else wb  # bf16 down rows: the row's bytes past GU as bf16
                nisa.nc_matmul(acc[CW * q : CW * q + 2 * T], hT[:, j, CW * c : CW * c + 2 * T],
                               wd[0:W, k, col : col + OCH], tile_position=(0, CW * q), tile_size=(P, CW),
                               accumulate=True)

    # every tile unrolled. Main tile t + NBUF - 1's loads go out (into another buffer) before main tile t's compute;
    # overflow tile i's loads (on their own queue) go out after overflow tile i - NOB's compute. PE order: the next
    # tile's gate/up before this tile's transposes and down, so the PE works while Scalar / Vector make h.
    if WSPLIT:
        kernel_assert(WSPLIT in ("trim", "half") and not MIX, f"QWEN3_VL_LOWC_WSPLIT={WSPLIT!r}: trim or half (not with bf16 down rows)")
    for t in range(min(len(main), NBUF - 1)):
        issue(bufs[t % NBUF], *main[t], split=bool(WSPLIT))
    for t in range(min(len(ovf), NOB)):
        issue(obufs[t], *ovf[t], qmap=_OQ)

    def tile(i):
        kind, t = order[i]
        return (bufs[t % NBUF], *main[t]) if kind == "m" else (obufs[t % NOB], *ovf[t])

    def pre(i):
        kind, t = order[i]
        if kind == "m" and t + NBUF - 1 < len(main):
            issue(bufs[(t + NBUF - 1) % NBUF], *main[t + NBUF - 1], split=bool(WSPLIT))

    def gu_at(i):
        nb, nk0, nns = tile(i)
        gate_up(nb, nns, ps_g[i % 2], nk0)

    def dn_at(i):
        kind, t = order[i]
        wb, k0, ns = tile(i)
        down(wb, k0, ns, ps_g[i % 2], ps_t[i % 2])
        if kind == "o" and t + NOB < len(ovf):
            issue(obufs[t % NOB], *ovf[t + NOB], qmap=_OQ)

    gate_up(tile(0)[0], tile(0)[2], ps_g[0], tile(0)[1])
    if not DY:
        for i in range(len(order)):
            pre(i)
            if i + 1 < len(order):
                gu_at(i + 1)
            dn_at(i)
    else:
        # used[0, j] = 1 when this core's slot j holds a routed expert (column sums of the one-hot slot matrix)
        ones_e = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(ones_e, 1.0, engine=nisa.engine.gpsimd)
        ps_u = nl.ndarray((1, NS), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps_u, ones_e, cs["msl"])
        used = nl.ndarray((1, NS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=used, src=ps_u, engine=nisa.engine.scalar)
        ND = sum(1 for kind, t in order if (main[t][0] if kind == "m" else ovf[t][0]) < NRAW)  # always-run tiles

        def trips(i):  # 1 if tile i's first slot is routed on this core, else 0 (a 0/1-trip loop: no runtime IF)
            r = nisa.register_alloc()
            nisa.register_load(r, used[0:1, tile(i)[1] : tile(i)[1] + 1])
            return r

        if DYN_MODE == 3:
            # every main tile in the default PE order; all the overflow tiles in one 0/1-trip loop at the end
            NM = len(main)
            for i in range(NM):
                pre(i)
                if i + 1 < NM:
                    gu_at(i + 1)
                dn_at(i)
            if NM < len(order):
                def body3(_it):
                    gu_at(NM)
                    for i in range(NM, len(order)):
                        if i + 1 < len(order):
                            gu_at(i + 1)
                        dn_at(i)
                nl.fori_loop(0, trips(NM), body3)
        elif DYN_MODE == 2:
            # each later tile's gate/up and down back to back in one 0/1-trip loop
            for i in range(ND - 1):
                pre(i)
                gu_at(i + 1)
                dn_at(i)
            pre(ND - 1)
            dn_at(ND - 1)
            for i in range(ND, len(order)):
                def body(_it, i=i):
                    pre(i)
                    gu_at(i)
                    dn_at(i)
                nl.fori_loop(0, trips(i), body)
        else:
            # the default PE order (the next tile's gate/up before this tile's down); a later tile's gate/up and its
            # down each in a 0/1-trip loop on the same register
            regs = {}
            for i in range(len(order)):
                pre(i)
                if i + 1 < len(order):
                    if i + 1 >= ND:
                        regs[i + 1] = trips(i + 1)
                        nl.fori_loop(0, regs[i + 1], lambda _it, j=i + 1: gu_at(j))
                    else:
                        gu_at(i + 1)
                if i >= ND:
                    nl.fori_loop(0, regs[i], lambda _it, j=i: dn_at(j))
                else:
                    dn_at(i)

    out = nl.ndarray((T, H), dtype=x.dtype if OUT_BF16 else nl.float32, buffer=nl.shared_hbm)
    if WD:
        def store_w(src, a, cast=True):  # src rows 32b + t (down half a) -> out[t0 + t, 1024a + 512b + j]
            if OUT_BF16 and cast:
                # QWEN3_VL_MOE_LOWC_OUT_BF16 on the wide layout: the fp32 sum rounded to x's dtype on Vector (as the
                # T <= 16 store does), so the graph's fp32 -> bf16 convert before the all-reduce goes
                b16 = nl.ndarray((HP, NCH, OCH), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=b16, src=src, engine=nisa.engine.vector)
                src = b16
            for ch, (t0, tc) in enumerate(chunks):
                for b in range(2):
                    # QWEN3_VL_LOWC_C2BD: the second chunk's half a at rows 32b + a tc
                    r0 = CW * b + (a * tc if (BD and ch == 1) else 0)
                    nisa.dma_copy(dst=out[t0 : t0 + tc, (2 * a + b) * OCH : (2 * a + b + 1) * OCH],
                                  src=src[r0 : r0 + tc, ch, :], dge_mode=nisa.dge_mode.hwdge,
                                  engine=nisa.engine.sync)

        if not (BD or (TRIM and nc == 2)):
            if nc == 1:
                for a in range(2):
                    half = nl.ndarray((HP, NCH, OCH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=half, src=acc[HP * a : HP * a + HP], engine=nisa.engine.scalar)
                    store_w(half, a)
                return out if xo is None else (out, xo)
            # LNC2: core s keeps down half s (rows 64s .. 64s + 64) and adds the other core's partial of it
            mine = nl.ndarray((HP, NCH, OCH), dtype=nl.float32, buffer=nl.sbuf)
            oth = nl.ndarray((HP, NCH, OCH), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=oth, src=acc[HP * (1 - s) : HP * (1 - s) + HP], engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=mine, src=acc[HP * s : HP * s + HP], engine=nisa.engine.scalar)
            recv = nl.ndarray((HP, NCH, OCH), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=oth, dst=recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
            nisa.tensor_tensor(dst=mine, data1=mine, data2=recv, op=nl.add)
            store_w(mine, s)
            return out if xo is None else (out, xo)
        # QWEN3_VL_LOWC_C2BD / QWEN3_VL_LOWC_TRIM. oth: what this core sends, [:, 0] the other core's down half of the
        # first chunk; [:, 1] the same of the second chunk, or with C2BD this core's whole second-chunk partial (both
        # slot parities summed, rows 32b + a tc + t), which both cores then add up and store their half of
        oth = nl.ndarray((HP, NCH, OCH), dtype=nl.float32, buffer=nl.sbuf)
        if BD:
            hi1 = nl.ndarray((HP, OCH), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=hi1, src=acc[HP:P, 1, :], engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=oth[:, 0, :], src=acc[HP * (1 - s) : HP * (1 - s) + HP, 0, :],
                             engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=oth[:, 1, :], data1=acc[0:HP, 1, :], data2=hi1, op=nl.add)
        else:
            # the two chunks' copies on Scalar and Vector at once
            for ch in range(NCH):
                nisa.tensor_copy(dst=oth[:, ch, :], src=acc[HP * (1 - s) : HP * (1 - s) + HP, ch, :],
                                 engine=nisa.engine.vector if ch % 2 else nisa.engine.scalar)
        if nc == 1:  # (C2BD here: TRIM changes only the LNC2 exchange)
            for a in range(2):
                half = nl.ndarray((HP, NCH, OCH), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=half[:, 0, :], src=acc[HP * a : HP * a + HP, 0, :], engine=nisa.engine.scalar)
                nisa.tensor_copy(dst=half[:, 1, :], src=oth[:, 1, :], engine=nisa.engine.vector)
                store_w(half, a)
            return out if xo is None else (out, xo)
        recv = nl.ndarray((HP, NCH, OCH), dtype=nl.float32, buffer=nl.sbuf)
        nisa.sendrecv(src=oth, dst=recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
        if TRIM and OUT_BF16:
            # mine + recv from PSUM straight into x's dtype (the fp32 sum rounded once, as the copy and cast do)
            res = nl.ndarray((HP, NCH, OCH), dtype=x.dtype, buffer=nl.sbuf)
        else:
            res = nl.ndarray((HP, NCH, OCH), dtype=nl.float32, buffer=nl.sbuf)
        if BD:
            nisa.tensor_tensor(dst=res[:, 0, :], data1=acc[HP * s : HP * s + HP, 0, :], data2=recv[:, 0, :], op=nl.add)
            nisa.tensor_tensor(dst=res[:, 1, :], data1=oth[:, 1, :], data2=recv[:, 1, :], op=nl.add)
        else:
            nisa.tensor_tensor(dst=res, data1=acc[HP * s : HP * s + HP], data2=recv, op=nl.add)
        store_w(res, s, cast=not (TRIM and OUT_BF16))
        return out if xo is None else (out, xo)
    # the two slot parities: rows 64 .. 128 moved onto 0 .. 64 and added -> [32b + aT + t, j] = token t, column
    # 1024a + 512b + j
    hi = nl.ndarray((HP, OCH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hi, src=acc[HP:P], engine=nisa.engine.scalar)
    accs = nl.ndarray((HP, OCH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=accs, data1=acc[0:HP], data2=hi, op=nl.add)

    def store(a):
        src = accs
        if OUT_BF16:
            # the output in x's dtype here (the graph's separate fp32 -> bf16 convert and its gap gone)
            # the whole tile in one copy (a 1-partition access must start at a 32-aligned row)
            src = nl.ndarray((HP, OCH), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=src, src=accs, engine=nisa.engine.vector)
        for b in range(2):
            r = CW * b + a * T
            nisa.dma_copy(dst=out[:, (2 * a + b) * OCH : (2 * a + b + 1) * OCH], src=src[r : r + T],
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)

    if nc == 1:
        store(0)
        store(1)
        return out if xo is None else (out, xo)
    # LNC2: core s keeps down half s and adds the other core's partial of it
    recv = nl.ndarray((HP, OCH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.sendrecv(src=accs[0:HP], dst=recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
    nisa.tensor_tensor(dst=accs, data1=accs, data2=recv, op=nl.add)  # (both halves: ops start at 32-aligned rows)
    store(s)
    return out if xo is None else (out, xo)
