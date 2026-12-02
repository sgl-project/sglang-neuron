# SPDX-License-Identifier: Apache-2.0
"""Ergo routed experts on one device: EP16 over devices x TP8 inside the device (NKI, LNC1).

The device owns E_L = 16 experts; rank j of its 8 holds, for every one of them, up_proj[:, I-slice j] (512 columns)
and down_proj[:, H-slice j] (1024 columns). Every rank sees all T dispatched rows (xg, bf16) and their meta (mg,
[w_0..w_7 | id_0..id_7] fp32). For the rows routed to the device's experts:

  1. lists: per-expert row lists from the meta (moe_lists.route_lists, exact runtime counts n_e). Expert e's routes
     take h/o slots base_e .. base_e + n_e - 1, base_e = sum of the earlier experts' counts rounded up to UB.
  2. up (this rank's I-slice): blocks of UB = 128 routes (runtime trip count), rows gathered by index, MX-quantized
     (consecutive x4), tokens-stationary up over the slice's 512 columns (plain consecutive pack), bf16(GEMM) ->
     relu^2 -> bf16 -> quantize_mx (K-major, 4 stride-4 transposes) -> h slots (HBM).
  3. all_gather of the h slices over the device (static: C slots) -> every rank has the full h of every route.
  4. down (this rank's H-slice): 128-route blocks, tokens stationary, full I contraction -> bf16 o (the reference's
     GEMM output rounding) -> o slots, and the per-route partial sum of squares.
  5. the partial sums of squares summed over the device (static: C floats): all_gather (bytes) + a local fp32 sum in
     rank order, so a route's sum does not depend on its slot (an all_reduce's order did: rows of a padded chunk then
     moved against a full chunk's).
  6. expert RMSNorm y = bf16(o * rsqrt(ss / H + eps) * scale_e[H-slice]), times the route weight (fp32), scatter-added
     into e_full[row, H-slice] (fp32; rows not routed to the device stay 0).

C (static slot capacity) must hold sum_e ceilUB(n_e) + UB. When it does not, every expert's count and slot base are
clamped to the capacity and ``flag`` (int32 [1, 1]) is the number of routes left out (0: none); the served runtime logs
every non-zero flag (serve/runtime.py). Served text stays far below it (1M prompt: 0); a long run of one repeated
token can reach it. Compute loops run the exact counts.
"""
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from .moe_lists import NMETA, P, TOPK, _count_reg, _dma_indirect, _gather, _zero_hbm, route_lists
from .mx_common import XQ_DMA, Q, TILE, load_mx_scale, quant_rows_kmajor, quant_rows_kmajor_t, w_x4

import os as _os

# DGE of the run-time-offset DMAs (list reads, h / o / ss slots): hwdge keeps them off the GpSimd descriptor queue
_DYN_DGE = _os.environ.get("ERGO_MOE_DYN_DGE", "hwdge")


def _ddma(dst, src):
    if _DYN_DGE == "hwdge":
        return nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge)
    return nisa.dma_copy(dst=dst, src=src)


UB = 128  # routes per block (expert regions are padded to it)
UNROLL = int(__import__("os").environ.get("ERGO_MOE_UNROLL", "4"))
# T > SMALL_T path: SURPLUS pads every expert's blocks to a multiple of UNROLL (one loop); off (the default): an
# UNROLL-block main loop + a one-block rest loop. The padding was ~30% of a 16K chunk's routed blocks (device 0, layer
# 0: 120 run, 83 real), each a full gather / up / down / finalize: chunk device 851 -> 809 ms (MXFP4), 854 -> 820 ms
# (MXFP8), bit-identical (hardware). The small path does not read it
SURPLUS = _os.environ.get("ERGO_MOE_SURPLUS", "0") == "1"
# Per phase (SURPLUS off): an expert's last r = nb % UNROLL blocks run as one surplus-padded UNROLL-block iteration
# when r >= ERGO_MOE_THR_<UP|DN|FIN>, else as r one-block rest iterations (UNROLL: never padded). A main-loop block
# cost ~16 / 6 / 8 us (up / down / finalize) on a 16K chunk, a rest-loop block ~48 / 30 / 30 us. Padding every
# remainder (thr 1) loses (751 -> 782 ms); padding r >= 3 in every phase wins: 16K chunk 701/709/701 -> 693/698/693
# ms (MXFP4; 11 repeats 693-698, no NaN), 710 -> 704 ms (MXFP8), bit-identical (hardware; up / down /
# finalize alone at 3: -1..-3 ms, all at 2: no gain)
_THR = {k: int(_os.environ.get(f"ERGO_MOE_THR_{k.upper()}", str(min(3, UNROLL)))) for k in ("up", "dn", "fin")}
# the routes' sums of squares summed over the device in a fixed rank order (pad independence); 0: the old all_reduce
SS_FIXED_ORDER = _os.environ.get("ERGO_MOE_SS_ALLREDUCE", "0") != "1"
# Small-T prefill path (the prefill layer opts in with small=True; T <= SMALL_T): the up and down run HEAD static blocks
# of every expert (no loop barriers: the experts' weight loads, gathers and matmuls pipeline) and one loop over the
# overflow items (an expert's blocks past the head, ITEM blocks an item, weights by run-time expert index); the
# finalize is one loop over the slot blocks in slot order. Per-route math and every sum order are the per-expert
# loops' (bit-identical). ERGO_MOE_SMALL=0 at compile time: the per-expert loops at every T.
SMALL = _os.environ.get("ERGO_MOE_SMALL", "1") == "1"
SMALL_T = int(_os.environ.get("ERGO_MOE_SMALL_T", "8192"))
# T > SMALL_T path, down as one item loop (DN_ITEMS): items of ITEM blocks of one expert in expert order (the small
# path's overflow items with no static heads, weights at the run-time expert index, two items an iteration on
# double-buffered weights) instead of 16 per-expert loops (each opened by an all-engine barrier with its 4 MB weight
# load exposed). An item's blocks past its expert's last compute the dump block. The partial sums of squares go by
# compute position (ssU [128, NSS], column ITEM it + b: an expert's blocks hold consecutive columns from
# ITEM cumprev_e), which the per-expert finalize reads at its own column counter. Same values (byte-identical rows)
DN_ITEMS = _os.environ.get("ERGO_MOE_DN_ITEMS", "1") == "1"
# T > SMALL_T path, up as item loops with no surplus blocks (UP_ITEMS): one loop of full items (4 real blocks of one
# expert) and one loop each for the experts' 3-, 2- and 1-block tails, weights at the run-time expert index, instead of
# 16 per-expert loops. Every computed block is a real one (the padded 4-block items cost what the expert boundaries
# did). Same values
UP_ITEMS = _os.environ.get("ERGO_MOE_UP_ITEMS", "1") == "1"
# UP_ITEMS: two items an iteration, the weights double-buffered (the next item's 2 MB load under this item's compute)
UP_PAIR = _os.environ.get("ERGO_MOE_UP_PAIR", "1") == "1"
# the T > SMALL_T path's h / hs / ss gathers read static copies too (section 3 notes); 0 restores the direct gathers
STAGE_ALL = _os.environ.get("ERGO_MOE_STAGE_ALL", "1") == "1"
# fences (one-trip run-time loops: their entry barrier waits for every engine and the in-flight DMAs / collectives)
# before the h / hs device all_gathers (after their staged copies) and, on the small path, before the static down
# heads (which read the gathered h at run-time offsets outside any loop). Neither the collectives nor those reads are
# otherwise ordered after the writes they depend on: a resume span's trace had the staged copies still
# being issued ~40 us into the h all_gather and the heads' down matmuls starting ~45 us into it, i.e. stale h:
# wrong rows, NaN when the stale bytes were not finite (about half of the executions of a cold 3000-token span).
# Explicit dependencies on a collective crash the compiler's dependency reduction, hence the loop barrier. The same
# fence goes before the sums-of-squares all_gather (after its staged copy): the small path with no overflow items
# (few tokens: the heads' ss store, the staged copy and the gather back to back) gathered stale ss on some executions:
# rstd NaN, every routed row of the device NaN (MXFP4 300-token span, ~1 in 25 executions; hardware).
STAGE_DEP = _os.environ.get("ERGO_MOE_STAGE_DEP", "1") == "1"
# the sums-of-squares fence (above): measured not helpful (a fence right after in-flight collectives can make the
# small path worse), off; ERGO_MOE_SS_FENCE=1
SS_FENCE = _os.environ.get("ERGO_MOE_SS_FENCE", "0") == "1"
_HEAD = _os.environ.get("ERGO_MOE_HEAD", "")
# small path, static heads: the expert weight + scale loads on the hardware-DGE queues (_ddma, as the overflow items
# load theirs) instead of compiler-generated static descriptors. With the static loads the up heads' MX matmuls were
# not reliably ordered after their expert's loads: on a 300-token MXFP4 span (no overflow items: head after head)
# some executions read stale weights / scales, every routed row of one device NaN (~1 in 25 executions, ~1 in 2
# with debug taps; a fence after each up head's loads, or these loads: 50 / 50 clean; hardware). A
# MITIGATION (the rate drops; the same NEFF later failed 1 + 2 of 20 untapped runs): the cause is not yet
# understood. "up" (default): the up heads; "all": the down heads
# too (measured worse: 3 / 100 NaN, 8 runs differing from the first); "": the static loads
HEAD_HW = _os.environ.get("ERGO_MOE_HEAD_HW", "")
# small path, down heads (experiment, off): their MX scales (static load_mx_scale) all loaded before the h gathers'
# fence (STAGE_DEP's hfence). Measured much worse (MXFP8 300-token span: 29 of 30 runs differing, 9 NaN)
DN_SC_HOIST = _os.environ.get("ERGO_MOE_DN_SC_HOIST", "0") == "1"
# small path: a fence (one-trip loop barrier) after every static head's weight + scale loads, both phases (serving-safe
# candidate: orders each head's matmuls after its loads whatever dependencies the compiler drops; ~+30 ms a span)
HEAD_FENCE = _os.environ.get("ERGO_MOE_HEAD_FENCE", "0") == "1"
ITEM = int(_os.environ.get("ERGO_MOE_ITEM", "4"))
FIN_U = int(_os.environ.get("ERGO_MOE_FIN_U", "4"))
# Weight loads of the small path. Static (head) loads keep the compiler's static descriptors, split into
# ERGO_MOE_WSTATIC partition ranges; run-time-indexed (item) loads go over the hardware-DGE queues of ERGO_MOE_WENGS
# (an engine generates a hardware-DGE DMA's descriptors itself: ~20 us of Sync time per 4 MB slice when the static head
# loads went that way, hardware).
_WSTATIC = int(_os.environ.get("ERGO_MOE_WSTATIC", "1"))
_WENGS = [getattr(nisa.engine, e) for e in _os.environ.get("ERGO_MOE_WENGS", "").split(",") if e]
# Small path, finalize (FIN_PIPE): the next iteration's blocks are prepared (list rows, meta, o, sum of squares, norm,
# route weight) while this iteration's chained scatter-adds run
FIN_PIPE = _os.environ.get("ERGO_MOE_FIN_PIPE", "1") == "1"
# Small path, down overflow items two an iteration with double-buffered weights (the next item's 4.5 MB streams while
# this one computes; one item an iteration waited for its own load)
DN_PAIR = _os.environ.get("ERGO_MOE_DN_PAIR", "1") == "1"
# T > SMALL_T path, down (DN_PF): an iteration's h / scale loads are issued by the previous iteration (or the
# expert's prologue) into loop-carried tiles, block b's right after its matmuls read it, so they stream under the
# remaining blocks' matmuls; a loop iteration waited ~40-60 us for its own loads (16K chunk, hardware).
# The last iteration's loads read blocks past the expert's run (unused; in bounds: the UNROLL pad blocks)
# measured slower (16K chunk, MXFP4, on top of SURPLUS off: 809 -> 818 ms; DN_PF + FIN_PF 829; with UP_PF 876):
# kept off
DN_PF = _os.environ.get("ERGO_MOE_DN_PF", "0") == "1"
# T > SMALL_T path, finalize (FIN_PF): an iteration scatter-adds the blocks the previous iteration (or the expert's
# prologue) prepared into loop-carried tiles, then prepares the next iteration's (list rows, meta, o, sum of squares,
# norm, route weight) while its scatter-adds run. Scatter-adds keep their order (block order within an expert, expert
# order across experts); the last iteration prepares blocks past the expert's run (invalid rows: unused)
# measured slower (809 -> 819 ms): kept off
FIN_PF = _os.environ.get("ERGO_MOE_FIN_PF", "0") == "1"
# T > SMALL_T path, up (UP_PF): the next iteration's list reads + row gathers are issued after this iteration's
# computes, into loop-carried row tiles (the rest loop's one-block iterations waited for their own gather)
# measured slower (809 -> 856 ms): kept off
UP_PF = _os.environ.get("ERGO_MOE_UP_PF", "0") == "1"
# T > SMALL_T path, partial sums of squares partition-major (SS_PM): ss_buf [128, NBX] (partition p of slot block k
# at [p, k]) written once a down iteration ([128, UNROLL] at column k: 16-byte runs) instead of a [128, 1] write a
# block at its slot (128 four-byte descriptors after each o write; the small path measured the same pattern at 2x its
# down). The device sum and the finalize read the same values in the new layout (bit-identical). 16K chunk device
# 809 -> 761 ms (MXFP4), 820 -> 770 ms (MXFP8), no NaN over 11 repeats (hardware)
SS_PM = _os.environ.get("ERGO_MOE_SS_PM", "1") == "1"
# T > SMALL_T path, list reads (LIST_T): the routing lists transposed once a layer (L2T [128, NR]: list element
# 128 r + p at [p, r], PE transposes of fp32 integers: exact), so an up / finalize iteration reads its UNROLL blocks'
# 128-entry lists as one [128, UNROLL] DMA (16-byte runs) instead of a [128, 1] read a block (128 four-byte
# descriptors); the finalize reads its blocks' sums of squares the same way (with SS_PM). Same values (bit-identical).
# 16K chunk device 761 -> 751 ms (MXFP4), 770 -> 759 ms (MXFP8), no NaN over 11 repeats (hardware)
LIST_T = _os.environ.get("ERGO_MOE_LIST_T", "1") == "1"
# T > SMALL_T path (with LIST_T and SS_PM), route weights in the up phase (WR_UP): the up gathers each block's routing
# meta rows and computes the route weights there (the up is PE-bound, its GpSimd queue has room), stored
# partition-major [128, NBX] once an iteration; the finalize reads its iteration's weights with its lists and sums of
# squares instead of a meta-row gather a block (an indirect DMA on the GpSimd queue, in series with the scatter-adds).
# Same ops on the same values (bit-identical). 16K chunk ~751 -> ~748 ms (MXFP4), 762 -> 754 ms (MXFP8), no NaN over
# 11 repeats (hardware)
WR_UP = _os.environ.get("ERGO_MOE_WR_UP", "1") == "1"
# T > SMALL_T dense path, x quantized at the source (XQ_SRC): each rank MX-quantizes its own rows once (the
# quant_rows_kmajor of every routed block, same bytes) and stores them token-major (xq_rows_pack: the fp8x4 words by
# fp32 PE transposes, which are bit-exact; the scales of the 16 scale partitions packed 4 K tiles a word); the world
# all_gather sends those rows instead of bf16 x, and an up block gathers 128 of them and rebuilds the K-major operand
# and its scales with 20 fp32 PE transposes (xq_rows_unpack) instead of 68 bf16 transposes + 16 quantizations.
# 16K chunk ~748 -> ~704 ms (MXFP4), ~752 -> 709 ms (MXFP8), bit-identical, no NaN over 11 repeats (hardware)
XQ_SRC = _os.environ.get("ERGO_MOE_XQ_SRC", "1") == "1"
# the same for the small path (T <= SMALL_T: the resume spans and the small program): its up gathers the quantized
# rows and unpacks them (xq_rows_unpack) instead of quantizing the gathered bf16 rows. Needs the cc_keep alias guard:
# without it the changed allocation put collective destinations over live buffers (resume span NaN every run). With it
# (hardware, 4 procs x 25 per case, resume + small x MXFP4 / MXFP8 x N 300 / 3000): 0 NaN, byte-identical
# to the flag off; resume N 300 ~296-302 -> ~282-296 ms, small N 300 ~411-416 -> ~386-395 ms.
# ERGO_MOE_XQ_SMALL=0 restores the bf16 rows
XQ_SMALL = XQ_SRC and _os.environ.get("ERGO_MOE_XQ_SMALL", "1") == "1"


def _wsplit(dst, src_rows, dyn):
    """dst [128, ...] <- src_rows(p0, p1) (the source rows p0 .. p1 - 1)."""
    if not dyn:
        for i in range(_WSTATIC):
            p0, p1 = i * P // _WSTATIC, (i + 1) * P // _WSTATIC
            nisa.dma_copy(dst=dst[p0:p1], src=src_rows(p0, p1))
    elif not _WENGS:
        _ddma(dst=dst, src=src_rows(0, P))
    else:
        k = len(_WENGS)
        for i, eng in enumerate(_WENGS):
            p0, p1 = i * P // k, (i + 1) * P // k
            nisa.dma_copy(dst=dst[p0:p1], src=src_rows(p0, p1), dge_mode=nisa.dge_mode.hwdge, engine=eng)


def _head_blocks(T):
    """Static head blocks an expert at T rows (env ERGO_MOE_HEAD overrides)."""
    if _HEAD:
        return int(_HEAD)
    # T <= 2048 (the 2048 resume span): one head block (128 slots: an expert's mean share of a 2048-row span's
    # routes is 64); the overflow items take the rest. Same values (a route's slot does not change its result)
    return 1 if T <= 2048 else 2 if T <= 4096 else 4


def _bases(cnt, E_L, T):
    """cnt fp32 [128, E_L] (counts on every partition) -> (base fp32 [1, E_L] slot offsets, total fp32 [1, 1]).
    Every expert's region is rounded up to UB slots: an up batch writes UB slots, and a batch that ran past its
    expert's region would race the next expert's writes (DMAs to the same HBM are not ordered across batches)."""
    M = (T + UB - 1) // UB + 1
    thr_i = nl.ndarray((1, E_L, M), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(thr_i, pattern=[[0, E_L], [UB, M]], offset=0, channel_multiplier=0)
    thr = nl.ndarray((1, E_L, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=thr, src=thr_i)
    lt = nl.ndarray((1, E_L, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=lt, data1=thr, data2=cnt[0:1, :].ap(pattern=[[E_L, 1], [1, E_L], [0, M]], offset=0),
                       op=nl.less)
    nch = nl.ndarray((1, E_L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nch, op=nl.add, data=lt, axis=2)
    pad = nl.ndarray((1, E_L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pad, data=nch, op0=nl.multiply, operand0=float(UB))
    ones = nl.ndarray((1, E_L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(ones, 1.0)
    incl = nl.ndarray((1, E_L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=incl, data0=ones, data1=pad, initial=0.0, op0=nl.multiply, op1=nl.add)
    base = nl.ndarray((1, E_L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=base, data1=incl, data2=pad, op=nl.subtract)
    return base, incl[0:1, E_L - 1: E_L]


def _zero_of(tiles):
    """int32 [1, 1] zero that data-depends on every tile in ``tiles`` (loop counters a fence updated last)."""
    z = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=z, data=tiles[0], op0=nl.multiply, operand0=0)
    for t in tiles[1:]:
        z2 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=z2, data=t, op0=nl.multiply, operand0=0, op1=nl.add, operand1=0)
        z3 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=z3, data1=z, data2=z2, op=nl.add)
        z = z3
    return z


def _staged(src, dtype, name, after=None):
    """A private_hbm copy of the 2-D HBM tensor src made with static DMAs through SBUF (128-row blocks, 8 KB column
    chunks): its reads wait for every earlier write of src, whatever the writes' run-time offsets."""
    R_, W_ = src.shape
    dst = nl.ndarray((R_, W_), dtype=dtype, buffer=nl.private_hbm, name=name)
    step = max(1, 8192 // max(1, {nl.uint8: 1, nl.uint16: 2, nl.uint32: 4}.get(dtype, 4)))
    for r0 in range(0, R_, P):
        n = min(P, R_ - r0)
        for c0 in range(0, W_, step):
            cw = min(step, W_ - c0)
            t = nl.ndarray((P, step), dtype=dtype, buffer=nl.sbuf)
            if after is None:
                nisa.dma_copy(dst=t[:n, 0:cw], src=src[r0: r0 + n, c0: c0 + cw])
            else:  # the read takes its (zero) offset from ``after``: it waits for the fence that produced it
                nisa.dma_copy(dst=t[:n, 0:cw], src=src.ap(pattern=[[W_, n], [1, cw]], offset=r0 * W_ + c0,
                                                          scalar_offset=after, indirect_dim=0))
            nisa.dma_copy(dst=dst[r0: r0 + n, c0: c0 + cw], src=t[:n, 0:cw])
    return dst


def _fence(name):
    """A one-trip nl.fori_loop: its entry barrier waits for every engine and the in-flight DMAs / collectives."""
    one = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(one, 1)
    reg = nisa.register_alloc()
    nisa.register_load(reg, one)
    z = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)

    def body(_):
        nisa.memset(z, 0.0)

    nl.fori_loop(0, reg, body)


def _head_loads(w, sc, w_hbm, s_hbm, j, hw):
    """A static head's expert j weights -> w and MX scales -> sc (load_mx_scale's layout): on the hardware-DGE queues
    (hw, HEAD_HW) or the weights by the compiler's static descriptors and the scales by load_mx_scale."""
    if hw:
        _ddma(dst=w, src=w_hbm[j])
        for q in range(4):
            _ddma(dst=sc[32 * q: 32 * q + 4], src=s_hbm[j][4 * q: 4 * q + 4])
        return
    _wsplit(w, lambda p0, p1: w_hbm[j][p0:p1], False)
    load_mx_scale(sc, s_hbm[j])


def _reg_of(f11):
    """Register holding the exact integer in fp32 SBUF [1, 1]."""
    i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=i, src=f11)
    reg = nisa.register_alloc()
    nisa.register_load(reg, i)
    return reg


def _unrolled_trips(n_sb, n_max, U):
    """(main, rest) registers for nb = ceil(n / 128) blocks run U per iteration: main = nb // U, rest = nb - U main."""
    M = n_max // P + 1
    thr_i = nl.ndarray((1, M), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(thr_i, pattern=[[P, M]], offset=0, channel_multiplier=0)
    thr = nl.ndarray((1, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=thr, src=thr_i)
    lt = nl.ndarray((1, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lt, data=thr, op0=nl.less, operand0=n_sb)               # 128 k < n
    nb = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nb, op=nl.add, data=lt, axis=1)
    K = M // U + 1
    tk_i = nl.ndarray((1, K), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(tk_i, pattern=[[U, K]], offset=U, channel_multiplier=0)              # U, 2U, ...
    tk = nl.ndarray((1, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tk, src=tk_i)
    le = nl.ndarray((1, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=le, data=tk, op0=nl.less_equal, operand0=nb)             # U k <= nb
    main = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=main, op=nl.add, data=le, axis=1)
    rest = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rest, data=main, op0=nl.multiply, operand0=-float(U), op1=nl.add, operand1=nb)
    return _reg_of(main), _reg_of(rest)


def _ceil_trips(n_sb, n_max, U):
    """Register: ceil(ceil(n / 128) / U) = #{k : 128 U k < n}, the iterations of U blocks covering n routes."""
    M = n_max // (U * P) + 2
    thr_i = nl.ndarray((1, M), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(thr_i, pattern=[[U * P, M]], offset=0, channel_multiplier=0)
    thr = nl.ndarray((1, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=thr, src=thr_i)
    lt = nl.ndarray((1, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lt, data=thr, op0=nl.less, operand0=n_sb)
    nit = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nit, op=nl.add, data=lt, axis=1)
    return _reg_of(nit)


def _hyb_trips(n_sb, n_max, U, thr):
    """(main, rest) registers: nb = ceil(n / 128), r = nb % U; main = nb // U + (r >= thr), rest = nb - U main
    if positive else 0."""
    M = n_max // P + 1
    thr_i = nl.ndarray((1, M), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(thr_i, pattern=[[P, M]], offset=0, channel_multiplier=0)
    thf = nl.ndarray((1, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=thf, src=thr_i)
    lt = nl.ndarray((1, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lt, data=thf, op0=nl.less, operand0=n_sb)               # 128 k < n
    nb = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nb, op=nl.add, data=lt, axis=1)
    K = M // U + 2
    tk_i = nl.ndarray((1, K), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(tk_i, pattern=[[U, K]], offset=thr, channel_multiplier=0)            # U (k - 1) + thr, k >= 1
    tk = nl.ndarray((1, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tk, src=tk_i)
    le = nl.ndarray((1, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=le, data=tk, op0=nl.less_equal, operand0=nb)
    main = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=main, op=nl.add, data=le, axis=1)
    rest = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rest, data=main, op0=nl.multiply, operand0=-float(U), op1=nl.add, operand1=nb)
    nisa.tensor_scalar(dst=rest, data=rest, op0=nl.maximum, operand0=0.0)
    return _reg_of(main), _reg_of(rest)


def _trips(n_sb, n_max, phase=None):
    """(main, rest) loop registers of an expert's blocks. SURPLUS: one loop of UNROLL-block iterations, the last one
    padded with surplus blocks (their list reads are invalid routes; their slot writes land past the expert's region:
    in the next expert's region, which that expert's loop rewrites after this loop has drained, or in the UNROLL pad
    blocks after the last region). A remainder loop ran one block per iteration, each paying the whole
    fetch -> compute -> write latency (32 of the 58 down iterations of a T = 16K device were remainders)."""
    if SURPLUS:
        return _ceil_trips(n_sb, n_max, UNROLL), None
    if phase is not None and _THR[phase] < UNROLL:
        return _hyb_trips(n_sb, n_max, UNROLL, _THR[phase])
    return _unrolled_trips(n_sb, n_max, UNROLL)


def _loops(r_main, r_rest, main, rest):
    nl.fori_loop(0, r_main, main)
    if r_rest is not None:
        nl.fori_loop(0, r_rest, rest)


def _plus(t_i, k):
    o = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o, data=t_i, op0=nl.add, operand0=k)
    return o


def xq_row_words(H):
    """32-bit words of a token-major quantized row: H / 4 x4 words (tile t, partition p) + 4 x 16 scale words."""
    return H // Q + 4 * 16


# the 16 partitions holding nc_matmul_mx scales (load_mx_scale's layout): scale group s at 32 (s // 4) + s % 4
def _sg_ap(t, rows, width):
    """[rows, 16] view of columns 32 (s // 4) + s % 4 of a [rows, width] tile."""
    return t.ap(pattern=[[width, rows], [32, 4], [1, 4]], offset=0)


def xq_rows_pack(xb, H, row):
    """xb SBUF [m, H] bf16 token rows -> row SBUF [m, xq_row_words(H)] uint32: quant_rows_kmajor's x4 words
    (word t 128 + p of token c = xq[p, t, c]) and scales (word H/4 + 16 tq + s of token c holds xs[32 (s // 4) +
    s % 4, 4 tq + i, c] in byte i)."""
    m = xb.shape[0]
    NT = H // TILE
    XW = H // Q
    xq, xs = quant_rows_kmajor([xb], H)
    for t in range(NT):
        tp = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[:m, :], data=xq[:, t, :].view(nl.float32))
        nisa.tensor_copy(dst=row[:, t * P:(t + 1) * P], src=tp[:m, :].view(nl.uint32))
    # scales: S[p, tq, c, i] = xs[p, 4 tq + i, c] (bytes), so word (p, tq, c) holds K tiles 4 tq .. 4 tq + 3
    S = nl.ndarray((P, 4, m, 4), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.tensor_copy(dst=S, src=xs.ap(pattern=[[NT * m, P], [4 * m, 4], [1, m], [m, 4]], offset=0))
    for tq in range(4):
        tp = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[:m, :], data=S[:, tq].reshape((P, m * 4)).view(nl.float32).reshape((P, m)))
        xqw = nl.ndarray((P, P), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xqw[:m, :], src=tp[:m, :].view(nl.uint32))
        nisa.tensor_copy(dst=row[:, XW + 16 * tq: XW + 16 * (tq + 1)], src=_sg_ap(xqw, m, P))


def xq_rows_unpack(rq, H):
    """rq SBUF [128, xq_row_words(H)] uint32 (128 gathered rows) -> (xqt [128, H/512, 128] fp8x4 as uint32 words, xs
    [128, H/512, 128] uint8): quant_rows_kmajor's operand bytes; the 112 non-scale partitions of xs are 0."""
    NT = H // TILE
    XW = H // Q
    xqt = nl.ndarray((P, NT, P), dtype=nl.uint32, buffer=nl.sbuf)
    for t in range(NT):
        tp = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=rq[:, t * P:(t + 1) * P].view(nl.float32))
        nisa.tensor_copy(dst=xqt[:, t, :], src=tp.view(nl.uint32))
    xqe = nl.ndarray((P, 4, P), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.memset(xqe, 0)
    xs = nl.ndarray((P, NT, P), dtype=nl.uint8, buffer=nl.sbuf)
    for tq in range(4):
        nisa.tensor_copy(dst=xqe.ap(pattern=[[4 * P, P], [32, 4], [1, 4]], offset=tq * P),
                         src=rq[:, XW + 16 * tq: XW + 16 * (tq + 1)])
        tp = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=xqe[:, tq, :].view(nl.float32))
        w8 = nl.ndarray((P, 4 * P), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.tensor_copy(dst=w8.view(nl.uint32), src=tp.view(nl.uint32))
        # word c of partition p, byte i = xs[p, 4 tq + i, c]
        nisa.tensor_copy(dst=xs[:, 4 * tq: 4 * tq + 4, :], src=w8.ap(pattern=[[4 * P, P], [1, 4], [4, P]], offset=0))
    return xqt, xs


def _i32(src_f, name=None):
    t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=t, src=src_f)
    return t



# ---------------------------------------------------------------------------- small-T path helpers
def _instr(handle):
    return handle if isinstance(handle, nisa.NkiInstruction) else nisa.NkiInstruction(handle)


def _after(later, earlier):
    """``later`` waits for ``earlier`` to complete (a run-time dependency; none when ``earlier`` is None), and is
    scheduled after it: with the run-time dependency alone the scheduler could place ``later`` first (its inputs
    ready sooner), and the backend then failed (NCC_IXDR001 "No state for predecessor instruction")."""
    if earlier is not None:
        _instr(later).depends_on(_instr(earlier), kind=nisa.dependency.schedule)
        _instr(later).depends_on(_instr(earlier), kind=nisa.dependency.runtime)


def _bc_from_row(row1, E_L, name):
    """[1, E_L] fp32 SBUF -> [128, E_L] (every partition) through a private_hbm row (static DMAs)."""
    h = nl.ndarray((1, E_L), dtype=nl.float32, buffer=nl.private_hbm, name=name)
    nisa.dma_copy(dst=h, src=row1)
    t = nl.ndarray((P, E_L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=h.ap(pattern=[[0, P], [1, E_L]], offset=0))
    return t


def _count_lt(cnt, E_L, M, step, off):
    """[128, E_L] fp32: #{m < M : off + step m < cnt[:, e]} (cnt [128, E_L], exact integers)."""
    thr_i = nl.ndarray((P, E_L, M), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(thr_i, pattern=[[0, E_L], [step, M]], offset=off, channel_multiplier=0)
    thr = nl.ndarray((P, E_L, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=thr, src=thr_i)
    lt = nl.ndarray((P, E_L, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=lt, data1=thr, data2=cnt.ap(pattern=[[E_L, P], [1, E_L], [0, M]], offset=0), op=nl.less)
    out = nl.ndarray((P, E_L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=out, op=nl.add, data=lt, axis=2)
    return out


def _sel(oh, tab):
    """[128, 1] fp32 = sum_e oh[:, e] tab[:, e] (oh one-hot or zero; exact)."""
    m = nl.ndarray(tab.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=m, data1=oh, data2=tab, op=nl.multiply)
    r = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=r, op=nl.add, data=m, axis=1)
    return r


def _onehot(lo, hi, k):
    """[128, E_L] fp32: lo[:, e] <= k < hi[:, e] (k [128, 1])."""
    a = nl.ndarray(lo.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=a, data=lo, op0=nl.less_equal, operand0=k)
    b = nl.ndarray(lo.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=b, data=hi, op0=nl.greater, operand0=k)
    nisa.tensor_tensor(dst=a, data1=a, data2=b, op=nl.multiply)
    return a


def _ts(data, op0, operand0, op1=None, operand1=None, shape=None):
    t = nl.ndarray(shape or data.shape, dtype=nl.float32, buffer=nl.sbuf)
    if op1 is None:
        nisa.tensor_scalar(dst=t, data=data, op0=op0, operand0=operand0)
    else:
        nisa.tensor_scalar(dst=t, data=data, op0=op0, operand0=operand0, op1=op1, operand1=operand1)
    return t


def _tt(a, b, op):
    t = nl.ndarray(a.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t, data1=a, data2=b, op=op)
    return t


def _col_or_dump(col0, nreal, b, dump):
    """int32 [1, 1]: col0 + b when b < nreal, else the dump block (col0, nreal fp32 [1, 1])."""
    v = _ts(nreal, nl.greater, float(b))
    c = _ts(col0, nl.add, float(b - dump))
    nisa.tensor_tensor(dst=c, data1=c, data2=v, op=nl.multiply)
    nisa.tensor_scalar(dst=c, data=c, op0=nl.add, operand0=float(dump))
    return _i32(c)


def _small_tables(cnt, base, E_L, T, HB, CAPL, name):
    """Per-expert tables on every partition ([128, E_L] fp32) for the small-T path."""
    f32 = nl.float32
    base_bc = _bc_from_row(base, E_L, name + "_base")
    nb = _count_lt(cnt, E_L, T // P + 2, P, 0)                           # blocks of expert e
    nov = _count_lt(cnt, E_L, T // (ITEM * P) + 2, ITEM * P, HB * P)    # overflow items of expert e
    ones = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones, 1.0)
    cum = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=cum, data0=ones, data1=nov, initial=0.0, op0=nl.multiply, op1=nl.add)
    cumprev = _tt(cum, nov, nl.subtract)
    bblk = _ts(base_bc, nl.multiply, 1.0 / P)                           # first slot block (base % 128 == 0)
    ei = nl.ndarray((P, E_L), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(ei, pattern=[[1, E_L]], offset=0, channel_multiplier=0)
    eidx = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=eidx, src=ei)
    ecapl = _ts(eidx, nl.multiply, float(CAPL))
    return dict(lmax=E_L * CAPL, base=base_bc, nb=nb, cum=cum, cumprev=cumprev, bblk=bblk, bend=_tt(bblk, nb, nl.add), eidx=eidx,
                ecapl=ecapl, ecb=_tt(ecapl, base_bc, nl.subtract), send=_tt(base_bc, cnt, nl.add), cnt=cnt)


def _item_of(tb, it_f, HB):
    """The overflow item it_f ([128, 1] fp32, same on every partition) -> (e int32 [1, 1], list offset int32 [1, 1],
    koff [128, 1] list position of its first route, cnt_e [128, 1], col0 [1, 1] its first slot block, nreal [1, 1] its
    real blocks (b < nreal))."""
    oh = _onehot(tb["cumprev"], tb["cum"], it_f)
    g = _tt(it_f, _sel(oh, tb["cumprev"]), nl.subtract)
    fb = _ts(g, nl.multiply, float(ITEM), nl.add, float(HB))            # first block of the item in its expert
    koff = _ts(fb, nl.multiply, float(P))
    lo = _tt(_sel(oh, tb["ecapl"]), koff, nl.add)
    nisa.tensor_scalar(dst=lo, data=lo, op0=nl.minimum, operand0=float(tb["lmax"]))
    col0 = _tt(_sel(oh, tb["bblk"]), fb, nl.add)
    nreal = _tt(_sel(oh, tb["nb"]), fb, nl.subtract)
    return (_i32(_sel(oh, tb["eidx"])[0:1, :]), _i32(lo[0:1, :]), koff, _sel(oh, tb["cnt"]), col0[0:1, :],
            nreal[0:1, :])


FW = 8  # fields a slot block in the finalize table


def _fin_table(tb, gid_bc, E_L, NK, CAPL, HB, NSSH, NSS, name):
    """The finalize's per-slot-block scalars -> HBM fp32 [NK / FIN_U, FIN_U FW] (row group k // FIN_U): block k's FW
    fields (list offset lof = min(first list slot of k, E_L CAPL), valid limit lim = slot end - 128 k (row p of k is
    a route when p < lim), global expert id, local expert, ssU column (section 4), k, 0, 0) for the expert whose
    region holds k (no expert past the last: id 0, lim <= 0). One pass over every k on one partition (k along the
    free axis): the loop did ~25 small Vector ops a block for them. Same exact small integers as the per-block form."""
    f32 = nl.float32
    ki = nl.ndarray((1, NK), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(ki, pattern=[[1, NK]], offset=0, channel_multiplier=0)
    kv = nl.ndarray((1, NK), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kv, src=ki)
    k3 = kv.ap(pattern=[[NK, 1], [1, NK], [0, E_L]], offset=0)                  # [1, NK, E_L]: k

    def e3(t):      # a [128, E_L] table's row 0 over every k: [1, NK, E_L]
        return t[0:1, :].ap(pattern=[[E_L, 1], [0, NK], [1, E_L]], offset=0)

    oh = nl.ndarray((1, NK, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=oh, data1=e3(tb["bblk"]), data2=k3, op=nl.less_equal)
    lt = nl.ndarray((1, NK, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=lt, data1=k3, data2=e3(tb["bend"]), op=nl.less)
    nisa.tensor_tensor(dst=oh, data1=oh, data2=lt, op=nl.multiply)

    def sel(t):
        m = nl.ndarray((1, NK, E_L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=m, data1=oh, data2=e3(t), op=nl.multiply)
        r = nl.ndarray((1, NK), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=r, op=nl.add, data=m, axis=2)
        return r

    s128 = _ts(kv, nl.multiply, float(P))
    lof = _tt(sel(tb["ecb"]), s128, nl.add)
    nisa.tensor_scalar(dst=lof, data=lof, op0=nl.minimum, operand0=float(E_L * CAPL))
    lim = _tt(sel(tb["send"]), s128, nl.subtract)
    ek = sel(tb["eidx"])
    bi = _tt(kv, sel(tb["bblk"]), nl.subtract)
    colh = _tt(_ts(ek, nl.multiply, float(HB)), bi, nl.add)
    coli = _tt(_ts(sel(tb["cumprev"]), nl.multiply, float(ITEM), nl.add, float(NSSH - HB)), bi, nl.add)
    ish = _ts(bi, nl.less, float(HB))
    d_ = _tt(colh, coli, nl.subtract)
    nisa.tensor_tensor(dst=d_, data1=d_, data2=ish, op=nl.multiply)
    col = _tt(coli, d_, nl.add)
    nisa.tensor_scalar(dst=col, data=col, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=float(NSS - 1))
    tab = nl.ndarray((1, NK, FW), dtype=f32, buffer=nl.sbuf)
    nisa.memset(tab, 0.0)
    for c, v in enumerate((lof, lim, sel(gid_bc), ek, col, kv)):
        nisa.tensor_copy(dst=tab.ap(pattern=[[NK * FW, 1], [FW, NK]], offset=c), src=v)
    tabh = nl.ndarray((NK // FIN_U, FIN_U * FW), dtype=f32, buffer=nl.private_hbm, name=name)
    nisa.dma_copy(dst=tabh.reshape((1, NK * FW)), src=tab.reshape((1, NK * FW)))
    return tabh


def moe_device_lists(mg, gid, C, flag_sb, tag="emd", small=False):
    """Step 1 of moe_device_body (lists, counts, slot bases, the capacity clamp, the overflow flag ``flag_sb``): reads
    only the gathered meta mg, so the layer runs it right after mg's gather, ahead of the shared expert, and passes the
    result to moe_device_body(lists=...). Same instructions in the same order as the inline step 1."""
    T = mg.shape[0]
    E_L = gid.shape[1]
    CAPL = ((T + P) + P - 1) // P * P
    LPAD = UNROLL * P    # list reads of the last expert's surplus blocks
    f32 = nl.float32

    # ---- constants ----
    ip = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(ip, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    ip_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ip_f, src=ip)
    dump_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=dump_f, data=ip_f, op0=nl.add, operand0=float(T))
    gid_bc = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gid_bc, src=gid.ap(pattern=[[0, P], [1, E_L]], offset=0))

    # ---- 1. lists, counts, slot bases, overflow flag ----
    L2d = nl.ndarray((E_L * CAPL + LPAD, 1), dtype=f32, buffer=nl.private_hbm, name=tag + "_lists")
    _zero_hbm(L2d.reshape((P, (E_L * CAPL + LPAD) // P)), f32)
    cnt_raw = route_lists(mg, gid_bc, L2d, CAPL)
    lt_on = LIST_T and not (small and SMALL and T <= SMALL_T)
    NR = (E_L * CAPL + LPAD) // P
    L2T = None
    if lt_on:
        L2T = nl.ndarray((P, NR), dtype=f32, buffer=nl.private_hbm, name=tag + "_l2t")
        L2r = L2d.reshape((NR, P))
        for r0 in range(0, NR, P):
            n = min(P, NR - r0)
            a = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=a[:n], src=L2r[r0: r0 + n])
            tp = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[:, 0:n], data=a[:n])
            at = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=at[:, 0:n], src=tp[:, 0:n])
            nisa.dma_copy(dst=L2T[:, r0: r0 + n], src=at[:, 0:n])
    base, total = _bases(cnt_raw, E_L, T)
    # over capacity (sum of the experts' UB-rounded regions + UB > C): every expert's count is clamped so no slot write
    # passes C, and ``flag`` counts the routes the clamp leaves out (the served runtime logs it: serve/runtime.py)
    lim = nl.ndarray((1, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lim, data=base, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(C - UB))
    nisa.tensor_scalar(dst=lim, data=lim, op0=nl.maximum, operand0=0.0)
    lim_h = nl.ndarray((1, E_L), dtype=f32, buffer=nl.private_hbm, name=tag + "_lim")
    nisa.dma_copy(dst=lim_h, src=lim)
    lim_bc = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lim_bc, src=lim_h.ap(pattern=[[0, P], [1, E_L]], offset=0))
    cnt = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=cnt, data1=cnt_raw, data2=lim_bc, op=nl.minimum)
    # and every expert's slot base too: an expert past the capacity (count clamped to 0) kept its raw base >= C, and
    # the slot / table accesses at that base went out of bounds (NRT OOB in moe_device _ddma, hardware, C
    # 12288 on a warm-up chunk). Within capacity every base is <= C - UB already: unchanged
    nisa.tensor_scalar(dst=base, data=base, op0=nl.minimum, operand0=float(C - UB))
    dd = nl.ndarray((1, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=dd, data1=cnt_raw[0:1, :], data2=cnt[0:1, :], op=nl.subtract)
    nisa.tensor_reduce(dst=flag_sb, op=nl.add, data=dd, axis=1)
    return dict(T=T, E_L=E_L, C=C, ip_f=ip_f, dump_f=dump_f, gid_bc=gid_bc, L2d=L2d, L2T=L2T, NR=NR, lt_on=lt_on,
                cnt=cnt, base=base)


def moe_device_body(xg, mg, gid, up_w, up_s, dn_w, dn_s, esc, grp, ndev_ranks, C, eps, e_full, flag_sb, dbg=None,
                    tag="emd", Hx=None, small=False, tap_items=None, lists=None):
    # xg rows may be wider than H (Hx): the route-sparse dispatch packs each row's meta after its H values
    # lists: moe_device_lists(mg, gid, C, flag_sb, tag, small) run earlier by the caller (None: run here, in place)
    T = xg.shape[0]
    H = xg.shape[1] if Hx is None else Hx
    xq_in = xg.dtype == nl.uint32       # XQ_SRC: token-major quantized rows (xq_rows_pack)
    E_L = gid.shape[1]
    nt_h = H // TILE
    Isl = up_w.shape[3]
    n_g = Isl // P
    nt_i = dn_w.shape[2]
    Hs = dn_w.shape[3]
    # expert weight words: uint32 = MXFP8 x4, uint16 = MXFP4 x4 (mx_common.w_x4); same element shapes either way
    WDT = up_w.dtype
    if dn_w.dtype != WDT:
        raise ValueError(f"up_w {up_w.dtype} and dn_w {dn_w.dtype} must share one MX format")
    WX4 = w_x4(WDT)
    CAPL = ((T + P) + P - 1) // P * P
    LPAD = UNROLL * P    # list reads of the last expert's surplus blocks
    f32, bf16 = nl.float32, nl.bfloat16

    if lists is None:
        lists = moe_device_lists(mg, gid, C, flag_sb, tag=tag, small=small)
    assert lists["T"] == T and lists["E_L"] == E_L and lists["C"] == C, "lists of another shape"
    ip_f, dump_f, gid_bc, L2d, L2T, NR = (lists[k] for k in ("ip_f", "dump_f", "gid_bc", "L2d", "L2T", "NR"))
    lt_on, cnt, base = lists["lt_on"], lists["cnt"], lists["base"]

    # h slots block-major: [slot block, partition, slot in block]; run-time offsets index dim 0 (the form the Qwen3.5
    # kernels' run-time page writes use; a scalar offset on an inner dim of a reshaped view was not ordered before the
    # collective that read the buffer: stale words in the gathered copy, hardware)
    NB = C // P
    small = small and SMALL and T <= SMALL_T
    assert not (xq_in and small and not XQ_SMALL), "XQ_SRC rows feed the small path only with XQ_SMALL"
    NBX = NB + UNROLL    # slot blocks + the surplus pad (the small path's dump block NBX - 1)
    # o slot blocks: the small path's finalize reads blocks up to FIN_U - 1 past the last region (kmax <= NB - 1), and
    # with FIN_PIPE prepares one more iteration's
    NBO = max(NBX, NB + (2 if FIN_PIPE else 1) * FIN_U) if small else NBX
    CX = NBX * P
    # h moves as raw bytes: an all_gather of 4-byte words is NOT byte-exact on trn3 (uint32 random bits: ~25% of
    # bytes changed, float32: NaN payloads changed; uint8 exact -- test/integration/ergo_ag_exact.py)
    h_buf = nl.ndarray((NBX, P, P * 4), dtype=nl.uint8, buffer=nl.private_hbm, name=tag + "_h")
    hs_buf = nl.ndarray((NBX, P, P), dtype=nl.uint8, buffer=nl.private_hbm, name=tag + "_hs")
    wr_pm = WR_UP and SS_PM and LIST_T and not small and not UP_PF and not FIN_PF
    wr_buf = nl.ndarray((P, NBX), dtype=f32, buffer=nl.private_hbm, name=tag + "_wr") if wr_pm else None

    def lread(lcol_i, n):
        """[128, n] fp32: the lists' 128-entry blocks lcol .. lcol + n - 1 (L2T columns), one DMA."""
        tq = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        _ddma(dst=tq, src=L2T.ap(pattern=[[NR, P], [1, n]], offset=0, scalar_offset=lcol_i, indirect_dim=1))
        return tq

    def lcol0(j):
        """int32 [1, 1] counter: L2T column of list j's first block."""
        t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(t, j * CAPL // P)
        return t

    def list_rows(j, koff_i, koff_f, b, tq=None):
        """(gather row ids int32 [128, 1] (0 where invalid), valid fp32 [128, 1], list rows fp32) of slots
        koff + 128 b .. of list j (tq: the iteration's lread, column b)."""
        if tq is not None:
            tl = tq[:, b: b + 1]
        else:
            o_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o_i, data=koff_i, op0=nl.add, operand0=b * P)
            tl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            _ddma(dst=tl, src=L2d.ap(pattern=[[1, P], [1, 1]], offset=j * CAPL, scalar_offset=o_i, indirect_dim=0))
        pos = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=pos, data=ip_f, op0=nl.add, operand0=koff_f, op1=nl.add, operand1=float(b * P))
        valid = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=valid, data1=pos, data2=cnt[:, j: j + 1], op=nl.less)
        tg = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tg, data1=tl, data2=valid, op=nl.multiply)
        tg_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tg_i, src=tg)
        return tg_i, valid, tl

    # ---- 2. up on the I-slice -> h slots ----
    if small:
        HB = _head_blocks(T)
        DUMPB = NBX - 1      # surplus blocks of the small path write here (never a route's slot)
        tb = _small_tables(cnt, base, E_L, T, HB, CAPL, tag + "_tb")
        zi = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(zi, 0)
        zf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(zf, 0.0)
        n_items = _reg_of(tb["cum"][0:1, E_L - 1: E_L])
        if tap_items is not None:       # debug: this rank's overflow item count (layer.py DBG_NANTAP)
            tap_items(tb["cum"][0:1, E_L - 1: E_L])

    def up_gather(tg_i):
        if xq_in:       # XQ_SMALL: the quantized rows (xq_rows_pack), unpacked in up_math
            xqr = nl.ndarray((P, xg.shape[1]), dtype=nl.uint32, buffer=nl.sbuf)
            _gather(xqr, xg, tg_i, P)
            return xqr
        xb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
        _gather(xb, xg, tg_i, P, W=H)
        return xb

    def up_math(xb, wup, sup):
        # tokens stationary: x (16 contraction tiles) stays, the slice's 512 weight columns stream through one
        # PSUM bank -> token-major h, quantized K-major for the down projection
        if xq_in:
            xq, xs = xq_rows_unpack(xb, H)
            xqv = lambda t: xq[:, t, :].view(nl.float8_e4m3fn_x4)
        else:
            xq, xs = quant_rows_kmajor_t(xb, H) if XQ_DMA else quant_rows_kmajor([xb], H)
            xqv = lambda t: xq[:, t, :]
        ps = nl.ndarray((P, Isl), dtype=f32, buffer=nl.psum)
        for t in range(nt_h):
            nisa.nc_matmul_mx(dst=ps, stationary=xqv(t), moving=wup[:, t, :].view(WX4),
                              stationary_scale=xs[:, t, :], moving_scale=sup[:, t, :])
        r = nl.ndarray((P, Isl), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=r, op=nl.relu, data=ps)           # the reference's bf16 GEMM output, relu
        hb_ = nl.ndarray((P, Isl), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=hb_, data1=r, data2=r, op=nl.multiply)   # square on DVE (no ACT table switch)
        return quant_rows_kmajor([hb_], Isl)                  # [128, 1, UB] x4 + scales

    def up_store(cb, hq, hs):
        hq8 = hq.view(nl.uint8).reshape((P, 4 * P))
        _ddma(dst=h_buf.ap(pattern=[[4 * P, P], [1, 4 * P]], offset=0, scalar_offset=cb, indirect_dim=0), src=hq8)
        _ddma(dst=hs_buf.ap(pattern=[[P, P], [1, P]], offset=0, scalar_offset=cb, indirect_dim=0),
              src=hs.reshape((P, P)))

    def w_dyn(dst, src4, e_i, rows):
        """dst [128, a, b] <- src4[e] ([E, rows, a, b] HBM) at the run-time expert e_i (MX scale rows: rows 16)."""
        a_, b_ = src4.shape[2], src4.shape[3]
        if rows == P:
            _wsplit(dst, lambda p0, p1: src4.ap(pattern=[[a_ * b_, p1 - p0], [b_, a_], [1, b_]], offset=p0 * a_ * b_,
                                                scalar_offset=e_i, indirect_dim=0), True)
        else:       # load_mx_scale's layout: row s at partition 32 (s // 4) + s % 4
            for q in range(4):
                _ddma(dst=dst[32 * q: 32 * q + 4], src=src4.ap(pattern=[[a_ * b_, 4], [b_, a_], [1, b_]],
                                                                offset=4 * q * a_ * b_, scalar_offset=e_i,
                                                                indirect_dim=0))

    if small:
        # static heads: blocks 0 .. HB - 1 of every expert (a block past the expert's last goes to the dump block)
        for j in range(E_L):
            wup = nl.ndarray((P, nt_h, Isl), dtype=WDT, buffer=nl.sbuf)
            sup = nl.ndarray((P, nt_h, Isl), dtype=nl.uint8, buffer=nl.sbuf)
            _head_loads(wup, sup, up_w, up_s, j, HEAD_HW in ("up", "all"))
            if HEAD_FENCE:
                _fence(f"{tag}_hfu{j}")
            xbs = []
            for b in range(HB):
                tg_i, _v, _tl = list_rows(j, zi, zf, b)
                xbs.append(up_gather(tg_i))
            for b in range(HB):
                hq, hs = up_math(xbs[b], wup, sup)
                up_store(_col_or_dump(tb["bblk"][0:1, j: j + 1], tb["nb"][0:1, j: j + 1], b, DUMPB), hq, hs)
        # overflow items: ITEM blocks of one expert past its head, weights at the run-time expert index
        it_up = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(it_up, 0.0)
        # the loop's weight tiles are defined outside it (loop-carried otherwise); the scales use 16 of the 128
        # partitions (load_mx_scale's layout), the rest stay 0
        wup_l = nl.ndarray((P, nt_h, Isl), dtype=WDT, buffer=nl.sbuf)
        sup_l = nl.ndarray((P, nt_h, Isl), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.memset(sup_l, 0)

        def up_item(_):
            e_i, lo_i, koff, cnt_e, col0, nreal = _item_of(tb, it_up, HB)
            xbs = []
            for b in range(ITEM):
                tl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=tl, src=L2d.ap(pattern=[[1, P], [1, 1]], offset=b * P, scalar_offset=lo_i,
                                                 indirect_dim=0), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                pos = _ts(ip_f, nl.add, koff, nl.add, float(b * P))
                valid = _tt(pos, cnt_e, nl.less)
                tg = _tt(tl, valid, nl.multiply)
                tg_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tg_i, src=tg)
                xbs.append(up_gather(tg_i))
            wup = wup_l
            w_dyn(wup, up_w, e_i, P)
            sup = sup_l
            w_dyn(sup, up_s, e_i, 16)
            outs = [up_math(xbs[b], wup, sup) for b in range(ITEM)]
            for b in range(ITEM):
                up_store(_col_or_dump(col0, nreal, b, DUMPB), *outs[b])
            nisa.tensor_scalar(dst=it_up, data=it_up, op0=nl.add, operand0=1.0)

        nl.fori_loop(0, n_items, up_item)

    def route_w(tg_i, valid, j, dst, gcol=None):
        """dst [128, 1] <- the route weights of list j's rows tg_i (0 where invalid); gcol: the expert's global id
        [128, 1] (run-time expert) instead of gid_bc's column j."""
        mrow = nl.ndarray((P, NMETA), dtype=f32, buffer=nl.sbuf)
        _gather(mrow, mg, tg_i, P)
        eq = nl.ndarray((P, TOPK), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=eq, data=mrow[:, TOPK:NMETA], op0=nl.equal,
                           operand0=gid_bc[:, j: j + 1] if gcol is None else gcol)
        nisa.tensor_tensor(dst=eq, data1=eq, data2=mrow[:, 0:TOPK], op=nl.multiply)
        nisa.tensor_reduce(dst=dst, op=nl.add, data=eq, axis=1)
        nisa.tensor_tensor(dst=dst, data1=dst, data2=valid, op=nl.multiply)

    up_it = UP_ITEMS and not small and lt_on and wr_pm and xq_in and not UP_PF
    if up_it:
        # tables [128, E_L]: blocks nb_e, full 4-block items nf_e = #{m >= 1 : 4 m <= nb_e}, tail r_e = nb_e - 4 nf_e
        nbk = _count_lt(cnt, E_L, T // P + 2, P, 0)
        nfu = _count_lt(cnt, E_L, T // (4 * P) + 2, 4 * P, 3 * P)
        rem = _tt(nbk, _ts(nfu, nl.multiply, 4.0), nl.subtract)
        ones_u = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)
        nisa.memset(ones_u, 1.0)

        def _cum(v):
            c = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor_scan(dst=c, data0=ones_u, data1=v, initial=0.0, op0=nl.multiply, op1=nl.add)
            return c, _tt(c, v, nl.subtract)
        base_u = _bc_from_row(base, E_L, tag + "_ubase")
        bblk_u = _ts(base_u, nl.multiply, 1.0 / P)
        ei_u = nl.ndarray((P, E_L), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(ei_u, pattern=[[1, E_L]], offset=0, channel_multiplier=0)
        eidx_u = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=eidx_u, src=ei_u)
        lcl_u = _ts(eidx_u, nl.multiply, float(CAPL // P))         # L2T column of list e's first block
        wup_u = nl.ndarray((P, nt_h, Isl), dtype=WDT, buffer=nl.sbuf)
        sup_u = nl.ndarray((P, nt_h, Isl), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.memset(sup_u, 0)

        if UP_PAIR:
            wup_v = nl.ndarray((P, nt_h, Isl), dtype=WDT, buffer=nl.sbuf)
            sup_v = nl.ndarray((P, nt_h, Isl), dtype=nl.uint8, buffer=nl.sbuf)
            nisa.memset(sup_v, 0)

        def up_items(U, cum, cumprev, fb_of):
            """One loop over the items of U blocks: item k -> expert e (cumprev_e <= k < cum_e), first block fb.
            UP_PAIR: two items an iteration, the weights double-buffered (item 2m on wup_u, loaded by the previous
            iteration or the prologue, while item 2m + 1's load into wup_v streams; then item 2m + 2's load into wup_u
            streams under item 2m + 1). An item past the last (odd count) has no routes and writes the pad blocks."""
            n_it = _reg_of(cum[0:1, E_L - 1: E_L])
            it = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.memset(it, 0.0)

            def info(itf):
                oh = _onehot(cumprev, cum, itf)
                fb = fb_of(oh, _tt(itf, _sel(oh, cumprev), nl.subtract))      # [128, 1] first block in the expert
                col_f = _tt(_sel(oh, bblk_u), fb, nl.add)
                if UP_PAIR:     # an item past the last (oh 0): the pad blocks NB .. NB + U - 1 (no route's slot)
                    vit = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=vit, op=nl.add, data=oh, axis=1)
                    col_f = _ts(col_f, nl.add, -float(NB))
                    nisa.tensor_tensor(dst=col_f, data1=col_f, data2=vit, op=nl.multiply)
                    nisa.tensor_scalar(dst=col_f, data=col_f, op0=nl.add, operand0=float(NB))
                return dict(e_i=_i32(_sel(oh, eidx_u)[0:1, :]), cnt_e=_sel(oh, cnt), gcol=_sel(oh, gid_bc),
                            koff=_ts(fb, nl.multiply, float(P)), col_i=_i32(col_f[0:1, :]),
                            lcol_i=_i32(_tt(_sel(oh, lcl_u), fb, nl.add)[0:1, :]))

            def fetch(d):
                tq = lread(d["lcol_i"], U)
                wrI = nl.ndarray((P, U), dtype=f32, buffer=nl.sbuf)
                xbs = []
                for b in range(U):
                    pos = _ts(ip_f, nl.add, d["koff"], nl.add, float(b * P))
                    valid = _tt(pos, d["cnt_e"], nl.less)
                    tg = _tt(tq[:, b: b + 1], valid, nl.multiply)
                    tg_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=tg_i, src=tg)
                    route_w(tg_i, valid, 0, wrI[:, b: b + 1], gcol=d["gcol"])
                    xqr = nl.ndarray((P, xg.shape[1]), dtype=nl.uint32, buffer=nl.sbuf)
                    _gather(xqr, xg, tg_i, P)
                    xbs.append(xqr)
                return xbs, wrI

            def wload(d, w, sc):
                w_dyn(w, up_w, d["e_i"], P)
                w_dyn(sc, up_s, d["e_i"], 16)

            def compute(d, xbs, wrI, w, sc):
                outs = [up_math(xbs[b], w, sc) for b in range(U)]
                for b in range(U):
                    up_store(_plus(d["col_i"], b), *outs[b])
                _ddma(dst=wr_buf.ap(pattern=[[NBX, P], [1, U]], offset=0, scalar_offset=d["col_i"], indirect_dim=1),
                      src=wrI[:, 0:U])

            if not UP_PAIR:
                def body(_):
                    d = info(it)
                    xbs, wrI = fetch(d)
                    wload(d, wup_u, sup_u)
                    compute(d, xbs, wrI, wup_u, sup_u)
                    nisa.tensor_scalar(dst=it, data=it, op0=nl.add, operand0=1.0)

                nl.fori_loop(0, n_it, body)
                return
            wload(info(it), wup_u, sup_u)
            n_pr = _ceil_trips(_ts(cum[0:1, E_L - 1: E_L], nl.multiply, float(P)), 2 * (T // P + 2) * P, 2)

            def pair(_):
                da, db = info(it), info(_ts(it, nl.add, 1.0))
                xa, wa = fetch(da)
                wload(db, wup_v, sup_v)
                xb_, wb = fetch(db)
                compute(da, xa, wa, wup_u, sup_u)
                wload(info(_ts(it, nl.add, 2.0)), wup_u, sup_u)
                compute(db, xb_, wb, wup_v, sup_v)
                nisa.tensor_scalar(dst=it, data=it, op0=nl.add, operand0=2.0)

            nl.fori_loop(0, n_pr, pair)

        cF, cpF = _cum(nfu)
        up_items(4, cF, cpF, lambda oh, g: _ts(g, nl.multiply, 4.0))
        for r in (3, 2, 1):
            ind = _ts(rem, nl.equal, float(r))
            cR, cpR = _cum(ind)
            up_items(r, cR, cpR, lambda oh, g: _ts(_sel(oh, nfu), nl.multiply, 4.0))
    elif not small:
        up_ctrs = []
        for j in range(E_L):
            wup = nl.ndarray((P, nt_h, Isl), dtype=WDT, buffer=nl.sbuf)
            nisa.dma_copy(dst=wup, src=up_w[j])
            sup = nl.ndarray((P, nt_h, Isl), dtype=nl.uint8, buffer=nl.sbuf)
            load_mx_scale(sup, up_s[j])
            r_main, r_rest = _trips(cnt[0:1, j: j + 1], T, "up")
            koff_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.memset(koff_f, 0.0)
            koff_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.memset(koff_i, 0)
            col_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=col_f, data=base[0:1, j: j + 1], op0=nl.multiply, operand0=1.0 / P)
            col_i = _i32(col_f)
            lcol = lcol0(j) if lt_on else None

            def up_fetch(b, j=j, koff_f=koff_f, koff_i=koff_i, xb=None, tq=None, wrI=None):
                tg_i, valid, _tl = list_rows(j, koff_i, koff_f, b, tq)
                if wrI is not None:
                    route_w(tg_i, valid, j, wrI[:, b: b + 1])
                if xq_in:
                    xqr = nl.ndarray((P, xg.shape[1]), dtype=nl.uint32, buffer=nl.sbuf)
                    _gather(xqr, xg, tg_i, P)
                    return xqr
                if xb is None:
                    xb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
                if _os.environ.get("ERGO_MOE_EXPT_NOGATHER") == "1":   # timing experiment only (wrong rows)
                    nisa.dma_copy(dst=xb, src=xg.ap(pattern=[[xg.shape[1], P], [1, H]], offset=0))
                else:
                    _gather(xb, xg, tg_i, P, W=H)
                return xb

            def up_compute(b, xb, wup=wup, sup=sup, col_i=col_i):
                # tokens stationary: x (16 contraction tiles) stays, the slice's 512 weight columns stream through one
                # PSUM bank -> token-major h, quantized K-major for the down projection
                if xq_in:
                    xq, xs = xq_rows_unpack(xb, H)
                    xqv = lambda t: xq[:, t, :].view(nl.float8_e4m3fn_x4)
                else:
                    xq, xs = quant_rows_kmajor_t(xb, H) if XQ_DMA else quant_rows_kmajor([xb], H)
                    xqv = lambda t: xq[:, t, :]
                ps = nl.ndarray((P, Isl), dtype=f32, buffer=nl.psum)
                for t in range(nt_h):
                    nisa.nc_matmul_mx(dst=ps, stationary=xqv(t), moving=wup[:, t, :].view(WX4),
                                      stationary_scale=xs[:, t, :], moving_scale=sup[:, t, :])
                r = nl.ndarray((P, Isl), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=r, op=nl.relu, data=ps)           # the reference's bf16 GEMM output, relu
                hb_ = nl.ndarray((P, Isl), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=hb_, data1=r, data2=r, op=nl.multiply)   # square on DVE (no ACT table switch)
                hq, hs = quant_rows_kmajor([hb_], Isl)                # [128, 1, UB] x4 + scales
                return hq, hs

            def up_write(b, hq, hs, col_i=col_i):
                hq8 = hq.view(nl.uint8).reshape((P, 4 * P))
                cb = _plus(col_i, b)
                _ddma(dst=h_buf.ap(pattern=[[4 * P, P], [1, 4 * P]], offset=0, scalar_offset=cb, indirect_dim=0), src=hq8)
                _ddma(dst=hs_buf.ap(pattern=[[P, P], [1, P]], offset=0, scalar_offset=cb, indirect_dim=0),
                      src=hs.reshape((P, P)))

            def wr_store(wrI, n, col_i=col_i):
                _ddma(dst=wr_buf.ap(pattern=[[NBX, P], [1, n]], offset=0, scalar_offset=col_i, indirect_dim=1),
                      src=wrI[:, 0:n])

            def up_block(b, up_fetch=up_fetch, up_compute=up_compute, up_write=up_write, lcol=lcol,
                         wr_store=wr_store):
                tq = lread(lcol, 1) if lcol is not None else None
                wrI = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf) if wr_pm else None
                hq, hs = up_compute(b, up_fetch(b, tq=tq, wrI=wrI))
                up_write(b, hq, hs)
                if wr_pm:
                    wr_store(wrI, 1)

            def _advance(nblk, koff_f=koff_f, koff_i=koff_i, col_i=col_i, lcol=lcol):
                nisa.tensor_scalar(dst=koff_f, data=koff_f, op0=nl.add, operand0=float(nblk * UB))
                nisa.tensor_scalar(dst=koff_i, data=koff_i, op0=nl.add, operand0=nblk * UB)
                nisa.tensor_scalar(dst=col_i, data=col_i, op0=nl.add, operand0=nblk)
                if lcol is not None:
                    nisa.tensor_scalar(dst=lcol, data=lcol, op0=nl.add, operand0=nblk)

            def up_main(_, up_fetch=up_fetch, up_compute=up_compute, up_write=up_write, _advance=_advance, lcol=lcol):
                # phase order: every block's list read + gather first (the DMA queues are FIFO: a gather issued after
                # the previous block's slot write waits for it), then the compute, then the writes
                tq = lread(lcol, UNROLL) if lcol is not None else None
                wrI = nl.ndarray((P, UNROLL), dtype=f32, buffer=nl.sbuf) if wr_pm else None
                xbs = [up_fetch(b, tq=tq, wrI=wrI) for b in range(UNROLL)]
                outs = [up_compute(b, xbs[b]) for b in range(UNROLL)]
                for b in range(UNROLL):
                    up_write(b, *outs[b])
                if wr_pm:
                    wr_store(wrI, UNROLL)
                _advance(UNROLL)

            def up_rest(_, up_block=up_block, _advance=_advance):
                up_block(0)
                _advance(1)

            if UP_PF:
                xb_c = [nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf) for _ in range(UNROLL)]
                for b in range(UNROLL):
                    up_fetch(b, xb=xb_c[b])

                def up_main(_, up_fetch=up_fetch, up_compute=up_compute, up_write=up_write, _advance=_advance,
                            xb_c=xb_c):
                    outs = [up_compute(b, xb_c[b]) for b in range(UNROLL)]
                    for b in range(UNROLL):
                        up_write(b, *outs[b])
                    _advance(UNROLL)
                    for b in range(UNROLL):
                        up_fetch(b, xb=xb_c[b])

                def up_rest(_, up_fetch=up_fetch, up_compute=up_compute, up_write=up_write, _advance=_advance,
                            xb_c=xb_c):
                    up_write(0, *up_compute(0, xb_c[0]))
                    _advance(1)
                    up_fetch(0, xb=xb_c[0])

            _loops(r_main, r_rest, up_main, up_rest)
            up_ctrs.append(col_i)

    # ---- 3. the full h of every route on every rank of the device ----
    # The up loops write h_buf at run-time offsets inside nl.fori_loop; a collective reading h_buf directly is not
    # ordered after those writes (hardware: the gathered copy held stale words). A static copy reads every word of
    # h_buf, so it waits for all of them, and the gathers send the copy.
    h_src, hs_src = h_buf, hs_buf
    if small or STAGE_ALL:
        # the static heads write h_buf at run-time offsets outside any loop, and the overflow loop may run no trip:
        # a static copy (reads every word, so it waits for every write) feeds the gathers (a span with few routes
        # gathered stale words otherwise: NaN rows, hardware). The per-expert loops of the T > SMALL_T
        # path write h_buf / hs_buf at run-time offsets inside nl.fori_loop, the same hazard: gathered directly, a
        # 16384 chunk got stale words in a few routes' h on some executions (wrong / NaN routed rows, every row NaN
        # after the next global layer; hardware, ERGO_MOE_STAGE_ALL=0 restores the direct gathers)
        h_src = _staged(h_buf.reshape((NBX * P, 4 * P)), nl.uint8, tag + "_hst").reshape((NBX, P, 4 * P))
        hs_src = _staged(hs_buf.reshape((NBX * P, P)), nl.uint8, tag + "_hsst").reshape((NBX, P, P))
    h_all = nl.ndarray((ndev_ranks * NBX, P, 4 * P), dtype=nl.uint8, buffer=nl.private_hbm, name=tag + "_h_all")
    hs_all = nl.ndarray((ndev_ranks * NBX, P, P), dtype=nl.uint8, buffer=nl.private_hbm, name=tag + "_hs_all")
    if STAGE_DEP and (small or STAGE_ALL):
        _fence(tag + "_sfence")         # the staged copies above are complete
    ncc.all_gather(dsts=[h_all], srcs=[h_src], replica_group=grp, collective_dim=0)
    ncc.all_gather(dsts=[hs_all], srcs=[hs_src], replica_group=grp, collective_dim=0)
    from . import cc_keep
    cc_keep.after(tag + "_h_all")
    cc_keep.after(tag + "_hs_all")
    sdn_h = None
    if small and DN_SC_HOIST and STAGE_DEP and HEAD_HW != "all":
        sdn_h = []
        for j in range(E_L):        # the down heads' scales, ordered by the fence below (DN_SC_HOIST)
            t_ = nl.ndarray((P, nt_i, Hs), dtype=nl.uint8, buffer=nl.sbuf)
            load_mx_scale(t_, dn_s[j])
            sdn_h.append(t_)
    if STAGE_DEP and small:
        _fence(tag + "_hfence")         # the gathers are complete before the static down heads read h_all

    # ---- 4. down on the H-slice -> o slots + partial sum of squares ----
    o_buf = nl.ndarray((NBO * P, Hs), dtype=bf16, buffer=nl.private_hbm, name=tag + "_o")
    ss_pm = SS_PM and not small
    ss_it = DN_ITEMS and ss_pm and lt_on and not small and not FIN_PF     # down items, ss by compute position (DN_ITEMS)
    ss_buf = None if (small or ss_pm) else nl.ndarray((CX, 1), dtype=f32, buffer=nl.private_hbm, name=tag + "_ss")
    assert not (ss_pm and DN_PF), "ERGO_MOE_SS_PM does not cover ERGO_MOE_DN_PF"
    if ss_pm and not ss_it:
        ss_buf = nl.ndarray((P, NBX), dtype=f32, buffer=nl.private_hbm, name=tag + "_ss")
    if small:
        # The small path keeps the partial sums of squares out of the per-block DMAs (a [128, 1] fp32 write a block at
        # its run-time slot, 128 four-byte descriptors after the o write: the down ran 1110 us at T = 4096 with it,
        # 509 without): ssU [128, NSS] holds them by compute position, the heads' in columns
        # j HB + b (an SBUF tile, one static store after the heads), the overflow items' in columns NSSH + ITEM it + b
        # (one [128, ITEM] write an item). The finalize reads a slot block's column (_fin_table). Values and the
        # rank-order sum are unchanged.
        NSSH = E_L * HB
        assert NSSH % ITEM == 0, (E_L, HB, ITEM)
        # >= the overflow items: m experts past their head hold at most NB - 1 - m HB blocks past it, in at most
        # (NB - 1 + m (ITEM - 1 - HB)) / ITEM items; + 1 for DN_PAIR's item past the last
        NIT = max((NB - 1 + m * (ITEM - 1 - HB)) // ITEM for m in range(E_L + 1)) + 1
        NSS = NSSH + ITEM * NIT
        ssU = nl.ndarray((P, NSS), dtype=f32, buffer=nl.private_hbm, name=tag + "_ssu")
        ssH = nl.ndarray((P, NSSH), dtype=f32, buffer=nl.sbuf)
        # the finalize's per-block table (only the routing counts needed: built here, off the finalize's path)
        assert NBO % FIN_U == 0, (NBO, FIN_U)
        ftab = _fin_table(tb, gid_bc, E_L, NBO, CAPL, HB, NSSH, NSS, tag + "_ftab")

    def dn_load(cb):
        hb = nl.ndarray((P, nt_i, 4 * P), dtype=nl.uint8, buffer=nl.sbuf)
        hsb = nl.ndarray((P, nt_i, P), dtype=nl.uint8, buffer=nl.sbuf)
        _ddma(dst=hb, src=h_all.ap(pattern=[[4 * P, P], [NBX * P * 4 * P, nt_i], [1, 4 * P]], offset=0,
                                   scalar_offset=cb, indirect_dim=0))
        _ddma(dst=hsb, src=hs_all.ap(pattern=[[P, P], [NBX * P * P, nt_i], [1, P]], offset=0, scalar_offset=cb,
                                     indirect_dim=0))
        return hb, hsb

    def dn_math(cb, hb, hsb, wdn, sdn, ssp):
        """One slot block's down: o (bf16) -> o_buf block cb; its partial sum of squares -> ssp (SBUF [128, 1])."""
        o = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)
        sq = nl.ndarray((P, Hs // 512), dtype=f32, buffer=nl.sbuf)
        for c in range(Hs // 512):
            ps = nl.ndarray((P, 512), dtype=f32, buffer=nl.psum)
            for s_ in range(nt_i):
                nisa.nc_matmul_mx(dst=ps, stationary=hb[:, s_, :].view(nl.float8_e4m3fn_x4).reshape((P, P)),
                                  moving=wdn[:, s_, c * 512: (c + 1) * 512].view(WX4),
                                  stationary_scale=hsb[:, s_, :], moving_scale=sdn[:, s_, c * 512: (c + 1) * 512])
            nisa.tensor_copy(dst=o[:, c * 512: (c + 1) * 512], src=ps)
            junk = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=junk, op=nl.square, data=o[:, c * 512: (c + 1) * 512], reduce_op=nl.add,
                            reduce_res=sq[:, c: c + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
        nisa.tensor_reduce(dst=ssp, op=nl.add, data=sq, axis=1)
        ov = o_buf.reshape((NBO, P, Hs))
        return _ddma(dst=ov.ap(pattern=[[Hs, P], [1, Hs]], offset=0, scalar_offset=cb, indirect_dim=0), src=o)

    dn_ctrs = []
    if small:
        o_heads = []
        for j in range(E_L):
            wdn = nl.ndarray((P, nt_i, Hs), dtype=WDT, buffer=nl.sbuf)
            if sdn_h is not None:
                sdn = sdn_h[j]
                _wsplit(wdn, lambda p0, p1, j=j: dn_w[j][p0:p1], False)
            else:
                sdn = nl.ndarray((P, nt_i, Hs), dtype=nl.uint8, buffer=nl.sbuf)
                _head_loads(wdn, sdn, dn_w, dn_s, j, HEAD_HW == "all")
            if HEAD_FENCE:
                _fence(f"{tag}_hfd{j}")
            cbs = [_col_or_dump(tb["bblk"][0:1, j: j + 1], tb["nb"][0:1, j: j + 1], b, DUMPB) for b in range(HB)]
            hbs = [dn_load(cb) for cb in cbs]
            for b in range(HB):
                o_heads.append(dn_math(cbs[b], *hbs[b], wdn, sdn, ssH[:, j * HB + b: j * HB + b + 1]))
        nisa.dma_copy(dst=ssU[:, 0:NSSH], src=ssH)
        # The heads write o_buf at run-time offsets outside any loop, and the overflow loop may run no trip (few
        # routes): nothing else orders the finalize's o reads after those writes (the sums of squares no longer
        # follow them in the same DMA queue). One join waits for every head write (run-time dependencies); every
        # finalize o read waits for the join.
        # (the join's target is SBUF: an HBM one is a buffer the collectives' destinations may alias, cc_keep.py)
        ojoin = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        o_join = nisa.dma_copy(dst=ojoin, src=zf[0:1, :])
        _instr(o_join).depends_on(*[_instr(w) for w in o_heads], kind=nisa.dependency.runtime)
        it_dn = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(it_dn, 0.0)
        wdn_l = nl.ndarray((P, nt_i, Hs), dtype=WDT, buffer=nl.sbuf)
        sdn_l = nl.ndarray((P, nt_i, Hs), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.memset(sdn_l, 0)
        ssU3 = ssU.reshape((P, NSS // ITEM, ITEM))

        def item_h(info):
            """(slot blocks, their h / scale loads) of an overflow item (info: _item_of)."""
            col0, nreal = info[4], info[5]
            cbs = [_col_or_dump(col0, nreal, b, DUMPB) for b in range(ITEM)]
            return cbs, [dn_load(cb) for cb in cbs]

        def item_w(info, wdn, sdn):
            w_dyn(wdn, dn_w, info[0], P)
            w_dyn(sdn, dn_s, info[0], 16)

        def dn_blocks(it_f, cbs, hbs, wdn, sdn):
            """Overflow item it_f's ITEM blocks; its partial sums of squares -> its ssU column group."""
            ssI = nl.ndarray((P, ITEM), dtype=f32, buffer=nl.sbuf)
            for b in range(ITEM):
                dn_math(cbs[b], *hbs[b], wdn, sdn, ssI[:, b: b + 1])
            gi = _i32(_ts(it_f[0:1, :], nl.add, float(NSSH // ITEM)))      # the item's column group
            _ddma(dst=ssU3.ap(pattern=[[NSS, P], [1, ITEM]], offset=0, scalar_offset=gi, indirect_dim=1), src=ssI)

        if DN_PAIR:
            # two items an iteration, the weights double-buffered: item 2m runs on wdn_l (loaded by the previous
            # iteration or the prologue) while item 2m + 1's load into wB streams; item 2m + 1 runs on wB while the
            # next iteration's first item's load into wdn_l streams. An item past the last (odd count) computes dump
            # blocks only (nreal <= 0) on expert 0's weights
            wB = nl.ndarray((P, nt_i, Hs), dtype=WDT, buffer=nl.sbuf)
            sB = nl.ndarray((P, nt_i, Hs), dtype=nl.uint8, buffer=nl.sbuf)
            nisa.memset(sB, 0)
            item_w(_item_of(tb, it_dn, HB), wdn_l, sdn_l)
            n_pairs = _ceil_trips(_ts(tb["cum"][0:1, E_L - 1: E_L], nl.multiply, float(P)), 2 * NIT * P, 2)

            def dn_pair(_):
                it_b = _ts(it_dn, nl.add, 1.0)
                inf_a, inf_b = _item_of(tb, it_dn, HB), _item_of(tb, it_b, HB)
                cbs_a, hbs_a = item_h(inf_a)
                item_w(inf_b, wB, sB)
                cbs_b, hbs_b = item_h(inf_b)
                dn_blocks(it_dn, cbs_a, hbs_a, wdn_l, sdn_l)
                item_w(_item_of(tb, _ts(it_dn, nl.add, 2.0), HB), wdn_l, sdn_l)
                dn_blocks(it_b, cbs_b, hbs_b, wB, sB)
                nisa.tensor_scalar(dst=it_dn, data=it_dn, op0=nl.add, operand0=2.0)

            nl.fori_loop(0, n_pairs, dn_pair)
        else:
            def dn_item(_):
                info = _item_of(tb, it_dn, HB)
                cbs, hbs = item_h(info)
                item_w(info, wdn_l, sdn_l)
                dn_blocks(it_dn, cbs, hbs, wdn_l, sdn_l)
                nisa.tensor_scalar(dst=it_dn, data=it_dn, op0=nl.add, operand0=1.0)

            nl.fori_loop(0, n_items, dn_item)
        # The overflow items write o_buf at run-time offsets inside the loop, and nothing ordered the finalize's o
        # reads after those writes but their sums of squares (the ssU write after them, which the finalize waits
        # for through the gather) landing after them, which one DMA queue's order does not promise for
        # multi-descriptor [128, Hs] blocks. A static read of o_buf after the loop waits for every earlier write of
        # it, whatever its run-time offset (as _staged's reads do), and every finalize o read waits for that read
        # too. Explicit dependencies on the loop's writes failed to compile (NCC_IXDR001 "No state for predecessor
        # instruction").
        ofen = nl.ndarray((1, Hs), dtype=bf16, buffer=nl.sbuf)
        o_fence = nisa.dma_copy(dst=ofen, src=o_buf[0:1, :])
    elif ss_it:
        # DN_ITEMS: one loop of (expert, ITEM-block) items, two an iteration (the small path's DN_PAIR schedule)
        tbd = _small_tables(cnt, base, E_L, T, 0, CAPL, tag + "_tbd")
        DUMPD = NBX - 1     # a pad block past every region (C - UB caps the bases): an item's surplus blocks
        NIT = max((NB - 1 + m * (ITEM - 1)) // ITEM for m in range(E_L + 1)) + 1     # + 1: the pair's item past the last
        NSS = ITEM * NIT
        ssU = nl.ndarray((P, NSS), dtype=f32, buffer=nl.private_hbm, name=tag + "_ssu")
        ssU3 = ssU.reshape((P, NIT, ITEM))
        it_dn = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(it_dn, 0.0)
        wA = nl.ndarray((P, nt_i, Hs), dtype=WDT, buffer=nl.sbuf)
        sA = nl.ndarray((P, nt_i, Hs), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.memset(sA, 0)
        wB = nl.ndarray((P, nt_i, Hs), dtype=WDT, buffer=nl.sbuf)
        sB = nl.ndarray((P, nt_i, Hs), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.memset(sB, 0)

        def d_item_h(info):
            cbs = [_col_or_dump(info[4], info[5], b, DUMPD) for b in range(ITEM)]
            return cbs, [dn_load(cb) for cb in cbs]

        def d_item_w(info, wdn, sdn):
            w_dyn(wdn, dn_w, info[0], P)
            w_dyn(sdn, dn_s, info[0], 16)

        def d_blocks(it_f, cbs, hbs, wdn, sdn):
            ssI = nl.ndarray((P, ITEM), dtype=f32, buffer=nl.sbuf)
            for b in range(ITEM):
                dn_math(cbs[b], *hbs[b], wdn, sdn, ssI[:, b: b + 1])
            gi = _i32(it_f[0:1, :])
            _ddma(dst=ssU3.ap(pattern=[[NSS, P], [1, ITEM]], offset=0, scalar_offset=gi, indirect_dim=1), src=ssI)

        d_item_w(_item_of(tbd, it_dn, 0), wA, sA)
        n_dpairs = _ceil_trips(_ts(tbd["cum"][0:1, E_L - 1: E_L], nl.multiply, float(P)), 2 * NIT * P, 2)

        def d_pair(_):
            it_b = _ts(it_dn, nl.add, 1.0)
            inf_a, inf_b = _item_of(tbd, it_dn, 0), _item_of(tbd, it_b, 0)
            cbs_a, hbs_a = d_item_h(inf_a)
            d_item_w(inf_b, wB, sB)
            cbs_b, hbs_b = d_item_h(inf_b)
            d_blocks(it_dn, cbs_a, hbs_a, wA, sA)
            d_item_w(_item_of(tbd, _ts(it_dn, nl.add, 2.0), 0), wA, sA)
            d_blocks(it_b, cbs_b, hbs_b, wB, sB)
            nisa.tensor_scalar(dst=it_dn, data=it_dn, op0=nl.add, operand0=2.0)

        nl.fori_loop(0, n_dpairs, d_pair)
        dn_ctrs.append(_i32(it_dn[0:1, :]))
    else:
        for j in range(E_L):
            wdn = nl.ndarray((P, nt_i, Hs), dtype=WDT, buffer=nl.sbuf)
            nisa.dma_copy(dst=wdn, src=dn_w[j])
            sdn = nl.ndarray((P, nt_i, Hs), dtype=nl.uint8, buffer=nl.sbuf)
            load_mx_scale(sdn, dn_s[j])
            r_main, r_rest = _trips(cnt[0:1, j: j + 1], T, "dn")
            col_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=col_f, data=base[0:1, j: j + 1], op0=nl.multiply, operand0=1.0 / P)
            col_i = _i32(col_f)

            def dn_fetch(b, col_i=col_i):
                cb = _plus(col_i, b)
                hb = nl.ndarray((P, nt_i, 4 * P), dtype=nl.uint8, buffer=nl.sbuf)
                hsb = nl.ndarray((P, nt_i, P), dtype=nl.uint8, buffer=nl.sbuf)
                # all 8 slices of the block in one DMA each (h_all is [rank][block][partition][bytes])
                _ddma(dst=hb, src=h_all.ap(pattern=[[4 * P, P], [NBX * P * 4 * P, nt_i], [1, 4 * P]], offset=0,
                                           scalar_offset=cb, indirect_dim=0))
                _ddma(dst=hsb, src=hs_all.ap(pattern=[[P, P], [NBX * P * P, nt_i], [1, P]], offset=0, scalar_offset=cb,
                                             indirect_dim=0))
                return hb, hsb

            def dn_compute(b, hb, hsb, wdn=wdn, sdn=sdn, col_i=col_i, ssI=None):
                cb = _plus(col_i, b)
                o = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)
                sq = nl.ndarray((P, Hs // 512), dtype=f32, buffer=nl.sbuf)
                for c in range(Hs // 512):
                    ps = nl.ndarray((P, 512), dtype=f32, buffer=nl.psum)
                    for s in range(nt_i):
                        nisa.nc_matmul_mx(dst=ps, stationary=hb[:, s, :].view(nl.float8_e4m3fn_x4).reshape((P, P)),
                                          moving=wdn[:, s, c * 512: (c + 1) * 512].view(WX4),
                                          stationary_scale=hsb[:, s, :], moving_scale=sdn[:, s, c * 512: (c + 1) * 512])
                    nisa.tensor_copy(dst=o[:, c * 512: (c + 1) * 512], src=ps)
                    junk = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(dst=junk, op=nl.square, data=o[:, c * 512: (c + 1) * 512], reduce_op=nl.add,
                                    reduce_res=sq[:, c: c + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
                ssp = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf) if ssI is None else ssI[:, b: b + 1]
                nisa.tensor_reduce(dst=ssp, op=nl.add, data=sq, axis=1)
                ov = o_buf.reshape((NBX, P, Hs))
                w1 = _ddma(dst=ov.ap(pattern=[[Hs, P], [1, Hs]], offset=0, scalar_offset=cb, indirect_dim=0),
                                   src=o)
                if ss_pm:
                    return
                sv = ss_buf.reshape((NBX, P, 1))
                w2 = _ddma(dst=sv.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=cb, indirect_dim=0),
                                   src=ssp)
            def dn_block(b, dn_fetch=dn_fetch, dn_compute=dn_compute):
                dn_compute(b, *dn_fetch(b))

            if DN_PF:
                hb_c = [nl.ndarray((P, nt_i, 4 * P), dtype=nl.uint8, buffer=nl.sbuf) for _ in range(UNROLL)]
                hsb_c = [nl.ndarray((P, nt_i, P), dtype=nl.uint8, buffer=nl.sbuf) for _ in range(UNROLL)]

                def dn_into(b, col_i=col_i, hb_c=hb_c, hsb_c=hsb_c):
                    cb = _plus(col_i, b)
                    _ddma(dst=hb_c[b], src=h_all.ap(pattern=[[4 * P, P], [NBX * P * 4 * P, nt_i], [1, 4 * P]],
                                                    offset=0, scalar_offset=cb, indirect_dim=0))
                    _ddma(dst=hsb_c[b], src=hs_all.ap(pattern=[[P, P], [NBX * P * P, nt_i], [1, P]], offset=0,
                                                      scalar_offset=cb, indirect_dim=0))

                for b in range(UNROLL):
                    dn_into(b)

                def dn_main(_, dn_compute=dn_compute, dn_into=dn_into, col_i=col_i, hb_c=hb_c, hsb_c=hsb_c):
                    for b in range(UNROLL):
                        dn_compute(b, hb_c[b], hsb_c[b])
                    nisa.tensor_scalar(dst=col_i, data=col_i, op0=nl.add, operand0=UNROLL)
                    for b in range(UNROLL):
                        dn_into(b)

                def dn_rest(_, dn_compute=dn_compute, dn_into=dn_into, col_i=col_i, hb_c=hb_c, hsb_c=hsb_c):
                    # block 0's tile holds this block (the main loop's or the previous rest iteration's load)
                    dn_compute(0, hb_c[0], hsb_c[0])
                    nisa.tensor_scalar(dst=col_i, data=col_i, op0=nl.add, operand0=1)
                    dn_into(0)

                _loops(r_main, r_rest, dn_main, dn_rest)
                dn_ctrs.append(col_i)
                continue

            def ss_store(ssI, n, col_i=col_i):
                _ddma(dst=ss_buf.ap(pattern=[[NBX, P], [1, n]], offset=0, scalar_offset=col_i, indirect_dim=1),
                      src=ssI[:, 0:n])

            def dn_main(_, dn_fetch=dn_fetch, dn_compute=dn_compute, col_i=col_i, ss_store=ss_store):
                hs_ = [dn_fetch(b) for b in range(UNROLL)]
                ssI = nl.ndarray((P, UNROLL), dtype=f32, buffer=nl.sbuf) if ss_pm else None
                for b in range(UNROLL):
                    dn_compute(b, *hs_[b], ssI=ssI)
                if ss_pm:
                    ss_store(ssI, UNROLL)
                nisa.tensor_scalar(dst=col_i, data=col_i, op0=nl.add, operand0=UNROLL)

            def dn_rest(_, dn_fetch=dn_fetch, dn_compute=dn_compute, col_i=col_i, ss_store=ss_store):
                ssI = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf) if ss_pm else None
                dn_compute(0, *dn_fetch(0), ssI=ssI)
                if ss_pm:
                    ss_store(ssI, 1)
                nisa.tensor_scalar(dst=col_i, data=col_i, op0=nl.add, operand0=1)

            _loops(r_main, r_rest, dn_main, dn_rest)
            dn_ctrs.append(col_i)

    # ---- 5. full sum of squares of every route (staged like h: ss_buf / ssU are written at run-time offsets) ----
    z_dn = _zero_of(dn_ctrs) if dn_ctrs else None
    if small:   # [128, NSS] by compute position (section 4)
        SSR, SSW = P, NSS
        ss_src = _staged(ssU, f32, tag + "_ssst")
    elif ss_it:     # [128, NSS] by compute position (DN_ITEMS)
        SSR, SSW = P, NSS
        ss_src = _staged(ssU, f32, tag + "_ssst")
    elif ss_pm:     # [128, NBX] partition-major (written at run-time columns inside the down loops: staged)
        SSR, SSW = P, NBX
        ss_src = _staged(ss_buf, f32, tag + "_ssst")
    else:       # [CX, 1] by slot
        SSR, SSW = CX, 1
        # written at run-time offsets inside the down loops: staged as h above (read as [NBX, 128] rows)
        ss_src = _staged(ss_buf.reshape((NBX, P)), f32, tag + "_ssst").reshape((CX, 1)) if STAGE_ALL else ss_buf
    wr_src = _staged(wr_buf, f32, tag + "_wrst") if wr_pm else None
    ss_all = nl.ndarray((SSR, SSW), dtype=f32, buffer=nl.private_hbm, name=tag + "_ss_all")
    if SS_FIXED_ORDER:
        # all_gather of the 8 partials (bytes: exact) + a local fp32 sum in rank order 0..7. An all_reduce sums a
        # slot's partials in an order set by the slot's position in the ring's chunks, and a route's slot moves with
        # the other rows' routing: the real rows of a padded chunk then differed from a full chunk's (pad probe).
        # Here a route's sum of squares depends on its own partials only.
        ss_g = nl.ndarray((ndev_ranks * SSR, 4 * SSW), dtype=nl.uint8, buffer=nl.private_hbm, name=tag + "_ss_g")
        if SS_FENCE and STAGE_DEP and (small or ss_pm or STAGE_ALL):
            _fence(tag + "_ssfence")    # the staged copy above is complete
        ncc.all_gather(dsts=[ss_g], srcs=[ss_src.view(nl.uint8).reshape((SSR, 4 * SSW))], replica_group=grp,
                       collective_dim=0)
        from . import cc_keep
        cc_keep.after(tag + "_ss_g")
        NW = SSR * SSW // P
        ssg = ss_g.view(f32).reshape((ndev_ranks, P, NW))
        ssa = ss_all.reshape((P, NW))
        acc = nl.ndarray((P, NW), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=acc, src=ssg[0])
        for k in range(1, ndev_ranks):
            part = nl.ndarray((P, NW), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=part, src=ssg[k])
            nisa.tensor_tensor(dst=acc, data1=acc, data2=part, op=nl.add)
        nisa.dma_copy(dst=ssa, src=acc)
    else:
        ncc.all_reduce(dsts=[ss_all], srcs=[ss_src], op=nl.add, replica_group=grp)
    if dbg is not None:
        dbg.update(h_all=h_all, hs_all=hs_all, o_buf=o_buf, base=base, cnt=cnt, h_buf=h_buf)
        if not small:
            dbg.update(ss_all=ss_all)

    # ---- 6. norm, route weight, scatter-add into e_full[row, H-slice] ----
    if small:
        # one loop over the slot blocks in slot order (= expert order): block k belongs to the expert whose region
        # holds it (none past the last: every row invalid); a row's adds into e_full run in expert order, as in the
        # per-expert loops (the scatter-adds of an iteration are chained, iterations do not overlap)
        kmax = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=kmax, op=nl.max, data=tb["bend"][0:1, :], axis=1)
        n_fin = _ceil_trips(_ts(kmax, nl.multiply, float(P)), C, FIN_U)
        kf = _ts(it_dn, nl.multiply, 0.0)          # 0, after the down loop's last update
        ov = o_buf.reshape((NBO, P, Hs))
        sv = ss_all.reshape((P, NSS, 1))

        def fin_tab(kbase):
            """[128, FIN_U FW] fp32: blocks kbase .. kbase + FIN_U - 1's table rows on every partition (one DMA)."""
            tq = nl.ndarray((P, FIN_U * FW), dtype=f32, buffer=nl.sbuf)
            kq = _i32(_ts(kbase[0:1, :], nl.multiply, 1.0 / FIN_U))
            _ddma(dst=tq, src=ftab.ap(pattern=[[0, P], [1, FIN_U * FW]], offset=0, scalar_offset=kq, indirect_dim=0))
            return tq

        def fin_prep(kbase, b, yw, ts_i, tq):
            """Block k = kbase + b (tq: fin_tab(kbase)): its scatter rows -> ts_i (int32 [128, 1]; the dump row T + p
            if invalid) and route-weighted normed rows -> yw (fp32 [128, Hs])."""
            c0 = b * FW
            tl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            _ddma(dst=tl, src=L2d.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=_i32(tq[0:1, c0: c0 + 1]),
                                     indirect_dim=0))
            valid = _tt(ip_f, tq[:, c0 + 1: c0 + 2], nl.less)
            tg = _tt(tl, valid, nl.multiply)
            tg_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tg_i, src=tg)
            ts = _tt(tl, dump_f, nl.subtract)    # scatter row: the token, dump row T + p if invalid
            nisa.tensor_tensor(dst=ts, data1=ts, data2=valid, op=nl.multiply)
            nisa.tensor_tensor(dst=ts, data1=ts, data2=dump_f, op=nl.add)
            nisa.tensor_copy(dst=ts_i, src=ts)
            mrow = nl.ndarray((P, NMETA), dtype=f32, buffer=nl.sbuf)
            _gather(mrow, mg, tg_i, P)
            eq = nl.ndarray((P, TOPK), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=eq, data=mrow[:, TOPK:NMETA], op0=nl.equal, operand0=tq[:, c0 + 2: c0 + 3])
            nisa.tensor_tensor(dst=eq, data1=eq, data2=mrow[:, 0:TOPK], op=nl.multiply)
            wr = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=wr, op=nl.add, data=eq, axis=1)
            nisa.tensor_tensor(dst=wr, data1=wr, data2=valid, op=nl.multiply)
            # the block index (< NBO: the pad holds the blocks the finalize reads) from the table too: computed on
            # Vector from kbase + b, the serving segments failed to compile (NCC_IXDR001 "No state for predecessor
            # instruction" on the scatter-add chain, as a min() on that index did before)
            kb = _i32(tq[0:1, c0 + 5: c0 + 6])
            o = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)
            o_rd = _ddma(dst=o, src=ov.ap(pattern=[[Hs, P], [1, Hs]], offset=0, scalar_offset=kb, indirect_dim=0))
            _instr(o_rd).depends_on(_instr(o_join), _instr(o_fence), kind=nisa.dependency.runtime)
            ss = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            _ddma(dst=ss, src=sv.ap(pattern=[[NSS, P], [1, 1]], offset=0, scalar_offset=_i32(tq[0:1, c0 + 4: c0 + 5]),
                                    indirect_dim=1))
            escb = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)
            _ddma(dst=escb, src=esc.ap(pattern=[[0, P], [1, Hs]], offset=0, scalar_offset=_i32(tq[0:1, c0 + 3: c0 + 4]),
                                       indirect_dim=0))
            rstd = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rstd, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=eps)
            y = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=y, data=o, op0=nl.multiply, operand0=rstd, op1=nl.multiply, operand1=escb)
            nisa.tensor_scalar(dst=yw, data=y, op0=nl.multiply, operand0=wr)

        def fin_scatter(b, yw, ts_i, prev):
            """yw added into e_full rows ts_i, after the scatter-add ``prev`` (a row's adds in expert order). Two
            column halves on two chains did not compile (NCC_IXDR001, "No state for predecessor instruction")."""
            dst = e_full.ap(pattern=[[Hs, P], [1, Hs]], offset=0, vector_offset=ts_i, indirect_dim=0)
            sc = nisa.dma_compute(dst=dst, srcs=[dst, yw], reduce_op=nl.add, scales=[1.0, 1.0], name=f"{tag}_fsc{b}")
            _after(sc, prev)
            return sc

        if FIN_PIPE:
            # software pipelined: an iteration scatters the blocks the previous one (or the prologue) prepared, then
            # prepares the next iteration's into the same (loop-carried) tiles
            yw_c = [nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf) for _ in range(FIN_U)]
            ts_c = [nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(FIN_U)]
            tq = fin_tab(kf)
            for b in range(FIN_U):
                fin_prep(kf, b, yw_c[b], ts_c[b], tq)

            def fin_iter(_):
                prev = None
                for b in range(FIN_U):
                    prev = fin_scatter(b, yw_c[b], ts_c[b], prev)
                kn = _ts(kf, nl.add, float(FIN_U))
                tq = fin_tab(kn)
                for b in range(FIN_U):
                    fin_prep(kn, b, yw_c[b], ts_c[b], tq)
                nisa.tensor_scalar(dst=kf, data=kf, op0=nl.add, operand0=float(FIN_U))
        else:
            def fin_iter(_):
                prev = None
                tq = fin_tab(kf)
                for b in range(FIN_U):
                    yw = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)
                    ts_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
                    fin_prep(kf, b, yw, ts_i, tq)
                    prev = fin_scatter(b, yw, ts_i, prev)
                nisa.tensor_scalar(dst=kf, data=kf, op0=nl.add, operand0=float(FIN_U))

        nl.fori_loop(0, n_fin, fin_iter)
        return
    def fin_sc(yw, ts_i):
        dst = e_full.ap(pattern=[[Hs, P], [1, Hs]], offset=0, vector_offset=ts_i, indirect_dim=0)
        nisa.dma_compute(dst=dst, srcs=[dst, yw], reduce_op=nl.add)

    for j in range(E_L):
        escb = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=escb, src=esc.ap(pattern=[[0, P], [1, Hs]], offset=j * Hs))
        r_main, r_rest = _trips(cnt[0:1, j: j + 1], T, "fin")
        koff_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(koff_f, 0.0)
        koff_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(koff_i, 0)
        col_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=col_f, data=base[0:1, j: j + 1], op0=nl.multiply, operand0=1.0 / P)
        col_i0 = _i32(col_f)
        col_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=col_i, data1=col_i0, data2=z_dn, op=nl.add)
        lcol = lcol0(j) if lt_on else None
        ssc = None
        if ss_it:       # the expert's first ssU column: ITEM x its items before it
            ssc = _i32(_ts(tbd["cumprev"][0:1, j: j + 1], nl.multiply, float(ITEM)))

        def fin_block(b, j=j, escb=escb, koff_f=koff_f, koff_i=koff_i, col_i=col_i, yw=None, ts_i=None, sc=True,
                      tq=None, ssq=None):
            cb = _plus(col_i, b)
            tg_i, valid, tl = list_rows(j, koff_i, koff_f, b, tq)
            ts = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)  # scatter row: the token, dump row T + p if invalid
            nisa.tensor_tensor(dst=ts, data1=tl, data2=dump_f, op=nl.subtract)
            nisa.tensor_tensor(dst=ts, data1=ts, data2=valid, op=nl.multiply)
            nisa.tensor_tensor(dst=ts, data1=ts, data2=dump_f, op=nl.add)
            if ts_i is None:
                ts_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ts_i, src=ts)
            if isinstance(ssq, tuple):      # WR_UP: (sums of squares, route weights) of the iteration
                ssq, wrq = ssq
                wr = wrq[:, b: b + 1]
            else:
                wr = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                route_w(tg_i, valid, j, wr)
            o = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)
            ov = o_buf.reshape((NBX, P, Hs))
            _ddma(dst=o, src=ov.ap(pattern=[[Hs, P], [1, Hs]], offset=0, scalar_offset=cb, indirect_dim=0))
            ss = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            if ssq is not None:
                ss = ssq[:, b: b + 1]
            elif ss_pm:
                _ddma(dst=ss, src=ss_all.ap(pattern=[[NBX, P], [1, 1]], offset=0, scalar_offset=cb, indirect_dim=1))
            else:
                sv = ss_all.reshape((NBX, P, 1))
                _ddma(dst=ss, src=sv.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=cb, indirect_dim=0))
            rstd = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rstd, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=eps)
            y = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=y, data=o, op0=nl.multiply, operand0=rstd, op1=nl.multiply, operand1=escb)
            if yw is None:
                yw = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=yw, data=y, op0=nl.multiply, operand0=wr)
            if sc:
                fin_sc(yw, ts_i)

        def _fadv(nblk, koff_f=koff_f, koff_i=koff_i, col_i=col_i, lcol=lcol, ssc=ssc):
            nisa.tensor_scalar(dst=koff_f, data=koff_f, op0=nl.add, operand0=float(nblk * P))
            nisa.tensor_scalar(dst=koff_i, data=koff_i, op0=nl.add, operand0=nblk * P)
            nisa.tensor_scalar(dst=col_i, data=col_i, op0=nl.add, operand0=nblk)
            if lcol is not None:
                nisa.tensor_scalar(dst=lcol, data=lcol, op0=nl.add, operand0=nblk)
            if ssc is not None:
                nisa.tensor_scalar(dst=ssc, data=ssc, op0=nl.add, operand0=nblk)

        def fin_batch(n, col_i=col_i, lcol=lcol, ssc=ssc):
            """(lists, sums of squares) of the iteration's n blocks, one DMA each (LIST_T)."""
            if lcol is None:
                return None, None
            ssq = None
            if ssc is not None:
                ssq = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
                _ddma(dst=ssq, src=ss_all.ap(pattern=[[NSS, P], [1, n]], offset=0, scalar_offset=ssc, indirect_dim=1))
            elif ss_pm:
                ssq = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
                _ddma(dst=ssq, src=ss_all.ap(pattern=[[NBX, P], [1, n]], offset=0, scalar_offset=col_i,
                                             indirect_dim=1))
            if wr_pm:
                wrq = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
                _ddma(dst=wrq, src=wr_src.ap(pattern=[[NBX, P], [1, n]], offset=0, scalar_offset=col_i,
                                             indirect_dim=1))
                return lread(lcol, n), (ssq, wrq)
            return lread(lcol, n), ssq

        if FIN_PF:
            yw_c = [nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf) for _ in range(UNROLL)]
            ts_c = [nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(UNROLL)]
            for b in range(UNROLL):
                fin_block(b, yw=yw_c[b], ts_i=ts_c[b], sc=False)

            def fin_main(_, fin_block=fin_block, _fadv=_fadv, yw_c=yw_c, ts_c=ts_c):
                for b in range(UNROLL):
                    fin_sc(yw_c[b], ts_c[b])
                _fadv(UNROLL)
                for b in range(UNROLL):
                    fin_block(b, yw=yw_c[b], ts_i=ts_c[b], sc=False)

            def fin_rest(_, fin_block=fin_block, _fadv=_fadv, yw_c=yw_c, ts_c=ts_c):
                fin_sc(yw_c[0], ts_c[0])
                _fadv(1)
                fin_block(0, yw=yw_c[0], ts_i=ts_c[0], sc=False)

            _loops(r_main, r_rest, fin_main, fin_rest)
            continue

        def fin_main(_, fin_block=fin_block, _fadv=_fadv, fin_batch=fin_batch):
            tq, ssq = fin_batch(UNROLL)
            for b in range(UNROLL):
                fin_block(b, tq=tq, ssq=ssq)
            _fadv(UNROLL)

        def fin_rest(_, fin_block=fin_block, _fadv=_fadv, fin_batch=fin_batch):
            tq, ssq = fin_batch(1)
            fin_block(0, tq=tq, ssq=ssq)
            _fadv(1)

        _loops(r_main, r_rest, fin_main, fin_rest)




@nki.jit
def ergo_moe_device(xg, mg, gid, up_w, up_s, dn_w, dn_s, esc, grp=None, ndev_ranks=8, C=8192, eps=1e-12, debug=False,
                    tag="emd", small=False):
    """Test entry: the routed experts of one device for all T rows -> (e_slice [T, Hs] fp32, flag [1, 1] int32).
    Shapes: xg [T, H] bf16, mg [T, 16] fp32, gid [1, 16] fp32, up_w [16, 128, H/512, 512] uint32,
    up_s [16, 16, H/512, 512] uint8, dn_w [16, 128, I/512, Hs] uint32, dn_s [16, 16, I/512, Hs] uint8, esc [16, Hs] fp32."""
    T, H = xg.shape
    Hs = dn_w.shape[3]
    e_full = nl.ndarray((T + P, Hs), dtype=nl.float32, buffer=nl.private_hbm, name=tag + "_efull")
    _zero_hbm(e_full, nl.float32)
    flag_sb = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    dbg = {} if debug else None
    moe_device_body(xg, mg, gid, up_w, up_s, dn_w, dn_s, esc, grp, ndev_ranks, C, eps, e_full, flag_sb, dbg, tag=tag,
                    small=small)
    out = nl.ndarray((T, Hs), dtype=nl.float32, buffer=nl.shared_hbm)
    for r0 in range(0, T, P):
        t = nl.ndarray((P, Hs), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=e_full[r0: r0 + P])
        nisa.dma_copy(dst=out[r0: r0 + P], src=t)
    flag = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    fi = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=fi, src=flag_sb)
    nisa.dma_copy(dst=flag, src=fi)
    if debug:
        def _copy2d(src, dtype):
            R_, W_ = src.shape
            dst = nl.ndarray((R_, W_), dtype=dtype, buffer=nl.shared_hbm)
            for r0 in range(0, R_, P):
                t = nl.ndarray((P, W_), dtype=dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=src[r0: r0 + P])
                nisa.dma_copy(dst=dst[r0: r0 + P], src=t)
            return dst
        h_o = _copy2d(dbg["h_all"].reshape((ndev_ranks * (C + UNROLL * P), 4 * P)), nl.uint8)
        nbx = C // P + UNROLL
        ss_o = nl.ndarray((nbx, P), dtype=nl.float32, buffer=nl.shared_hbm)
        sst = nl.ndarray((P, nbx), dtype=nl.float32, buffer=nl.sbuf)
        if "ss_all" in dbg and dbg["ss_all"].shape[0] == P:     # SS_PM: already [128, NBX]
            nisa.dma_copy(dst=sst, src=dbg["ss_all"])
        elif "ss_all" in dbg:     # slot layout (the small path's is by compute position: zeros here)
            nisa.dma_copy(dst=sst, src=dbg["ss_all"].reshape((nbx, P)).ap(pattern=[[1, P], [P, nbx]], offset=0))
        else:
            nisa.memset(sst, 0.0)
        nisa.dma_copy(dst=ss_o.ap(pattern=[[1, P], [P, nbx]], offset=0), src=sst)
        bo = nl.ndarray((1, 16), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=bo, src=dbg["base"])
        hb_o = _copy2d(dbg["h_buf"].reshape((C + UNROLL * P, 4 * P)), nl.uint8)
        return out, flag, h_o, ss_o, bo, hb_o
    return out, flag
