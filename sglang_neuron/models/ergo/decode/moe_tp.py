# SPDX-License-Identifier: Apache-2.0
"""Ergo routed experts for a decode step, expert-TP: every expert split over the 128 ranks (NKI, LNC1).

The EP16 x TP8 decode MoE (decode/moe.py) gives device d the routes of its 16 experts; at a small batch that load is
balls in bins (R = 4: 32 routes, the busiest device ~4.1 experts vs a mean of 1.8) and the combine all-reduce waits for
the busiest device. Here rank q = 8 d + j holds 1/128 of EVERY expert (pack_dec.py), so each rank streams 1/128 of
every touched expert: the work is the same on every rank by construction.

Rows and pairs: the step's B (even) rows each route to 8 experts; pair p = k B + b is row b's k-th route
(NP = 8 B <= 128 pairs). The touched experts get slots 0 .. T - 1 (list L, same on every rank; NS = min(NP, 256)
static slots, slots >= T hold an out-of-bounds expert: their weight fetches are skipped, their results never selected).

  1. up (rank q: intermediate columns t * 512 + 4 q + s, c = 4 t + s): the x rows replicated per pair, K-major MX,
     stationary; GU = 16 slots' [128, 32] weight columns side by side (one 512-column moving tile per K tile).
     Each pair selects its own slot's 32 columns (predicated copies: slots of other pairs, and skipped slots'
     stale weights, never reach a pair) -> fp32 h -> bf16 relu -> bf16 square: exactly the EP path's h values.
  2. all_gather[world] of h [NP, 32] bf16: rank q's columns become partition q of every K-major MX tile of the
     down contraction, so each rank quantizes the full h [NP, 4096] with 8 quantize_mx (same MX groups, same bytes
     as the EP path).
  3. down (rank (d, j): hidden columns j * 1024 + 64 d + c): h stationary, GD = 8 slots' [128, 64] columns per
     moving tile; per-pair selection -> o [NP, 64] (bf16), partial sums of squares.
  4. sum[world] of the sums of squares [NP, 1] (full H; all_gather + rank-order sum) -> y = bf16(o rsqrt(ss / H + eps) scale_e) w,
     summed over the row's 8 routes in fp32 (k order) -> e [B, 64].
  5. own rows: all_to_all[device] (rows j Tr .. to rank j) + all_gather[head] (the 16 devices' column blocks)
     -> [8 Tr, H / 8] in the layer's row-ownership view (partition 8 r + s = own row r, H-slice s).

Numerics vs the EP path: h, its MX bytes and o are the same values (the same contractions, PSUM accumulation per
element in the same K order); the sums of squares (64-column partials, world reduction) and the route sum (k order
instead of the device's expert order + the head all-reduce) round in a different order (fp32).
"""
import os as _os

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ..kernels.fixed_order import all_gather_world, ar_fixed, ar_fixed_chunks
from ..kernels.layer import _u8
from ..kernels.mx_common import P, TILE, quant_rows_kmajor, w_x4
from .moe import _ddma, _fan

f32, bf16, u8, u16, u32, i32 = nl.float32, nl.bfloat16, nl.uint8, nl.uint16, nl.uint32, nl.int32
FP8X4 = nl.float8_e4m3fn_x4
NO_EXPERT = 1024.0      # slot past the touched experts: an out-of-bounds expert (fetch skipped); exact in bf16
NBU = int(_os.environ.get("ERGO_TP_NBU", "2"))     # up weight buffer sets (16 slots each) in flight
# down weight buffer sets (8 slots each) in flight. "auto": 4 up to 8 sets (R <= 8), 6 beyond (R 16, 16 sets: step
# 34.0 -> 32.7 ms, byte-identical; NBD 5 / 7 / 8: 34.1 / 33.7 / 33.2; at R 8 NBD 5 / 6 are slower: 22.3 -> 22.6 / 23.2)
NBD = _os.environ.get("ERGO_TP_NBD", "auto")
REG = _os.environ.get("ERGO_TP_REG", "1") == "1"   # one register per slot for its fetches
SEL = _os.environ.get("ERGO_TP_SEL", "group")     # per-pair selection: "slot" (one predicated copy per slot)
#                                                   or "group" (one per moving tile, broadcast destination)
# weight fetch per phase: "slot" = two run-time-offset hardware-DGE DMAs a slot (weights, scales) straight into the
# matmul layout + the scale fan-out; "gather" = per buffer set ONE batched indirect DMA (GpSimd software DGE, a
# [128, M] index tile) for its slots' weights and one for their scales, slot-major (2 KB / 512 B rows), then an
# on-chip permute to the matmul layout. The slot DMAs write 128 / 256 B runs (a slot's columns of every K tile):
# their descriptors, not the DMA count, bound the hardware-DGE stream (hardware)
# "auto" (up): gather when the up weights stream through rotating buffer sets (R > 7), stage when every slot is
# resident (R <= 7: layer 3 at R = 4 0.354 -> 0.330 ms with the SBUF row chain, bit-identical; down staged: 0.341)
# "stage" = per slot ONE run-time-offset hardware-DGE DMA of its weights into a slot-major staging tile (one 2 KB run
# a partition: 16x (up) / 8x (down) fewer descriptors than the matmul layout's 128 / 256 B runs), then one Vector
# permute a buffer set into the matmul layout (same bytes: bit-identical); the scales as in "slot". With up staged,
# the queues are bound by the DMA count: each run-time-offset DMA holds its issuing engine ~0.6 us (hardware)
FETCH_UP = _os.environ.get("ERGO_TP_FETCH_UP", "auto")
# down: "slot" (per-slot DMAs), "gather" (as up; slower), "stage", or "sgather" = weights per slot, a set's scales by one
# GpSimd gather straight to load_mx_scale's partitions + a word permute (no fan-out; R 8 step 36.7-36.8 vs 35.6-36.0
# ms slot, the gathers queue behind the collectives on GpSimd; not adopted)
# "auto": "stage" for MXFP4 words (the per-slot DMA into the matmul layout writes 128 B runs: half the MXFP8 run for the
# same descriptor count), "slot" for MXFP8 (staged down measured slower there: R 4 step 27.7 -> 28.3 ms)
FETCH_DN = _os.environ.get("ERGO_TP_FETCH_DN", "auto")
NSTG_U = int(_os.environ.get("ERGO_TP_NSTG_U", "2"))   # staging tiles (rotating) of the staged up / down fetches
NSTG_D = int(_os.environ.get("ERGO_TP_NSTG_D", "2"))
PERM_W = _os.environ.get("ERGO_TP_PERM_W", "vector").split(",")   # engines of the weight permutes (cycled); GpSimd
PERM_S = _os.environ.get("ERGO_TP_PERM_S", "vector").split(",")   # permutes stall the gathers behind them
ORDER = _os.environ.get("ERGO_TP_ORDER", "phase")   # all slots resident: "slot" (a slot's up and down fetches
#                                                   together) or "phase" (every up fetch, then every down fetch)
_pri = lambda v: None if v in ("", "none") else int(v)
PRI_UP = _pri(_os.environ.get("ERGO_TP_PRI_UP", "0"))    # DMA QoS of the up / down weight fetches (0 = highest)
PRI_DN = _pri(_os.environ.get("ERGO_TP_PRI_DN", "3"))
OOB_ROW = 1.0e6     # gather index of a scale row nobody reads (partitions 32 q + 4 ..): out of bounds, skipped
# slot-blob pack (pack_dec.py --blob: a slot's up + down weights one 4 KB run a partition, its up + down scales one
# 1 KB run a row). With every slot resident (B <= 4), ONE run-time-offset DMA a slot for its weights and one for its
# scales (half the DMAs of the separate arrays):
#   "stage" = into a slot-major staging tile (one 4 KB run a partition: 128 descriptors a slot instead of 1152), then
#             Vector permutes per 8-slot chunk into the up and down matmul layouts (scales: 16 partitions, as words)
#   "split" = straight into a buffer whose down half is already the down matmul layout (256 B runs); only the up half
#             permuted
#   "four"  = the separate-array fetches (stage / slot / gather) at offsets into the blob (also at B > 4): the default
# Same bytes either way: bit-identical. Not adopted (layer 3, R = 4, hardware: four 344 us, stage 381,
# split 402): halving the DMAs halves the issue time (Sync + Scalar busy 67 -> 33 us, stage) but the stream is bound by
# the DMA engines' bytes (~17 MB at ~170-250 GB/s either way), and a slot's up weights then arrive only with its down
# weights: the up matmuls wait for the whole stream instead of its up half (phase order, up at DMA QoS 0). Split's
# 256 B runs also slowed the engines and stalled the issuing queues on DMA completion semaphores (up to 6 us a DMA).
BLOB = _os.environ.get("ERGO_TP_BLOB", "four")
NSTG_B = int(_os.environ.get("ERGO_TP_NSTG_B", "2"))   # staging tiles (rotating, 8 slots each) of the "stage" blob
# touched-expert list: "pair" = one compare on the pair layout + the ones matmul; "rows" = 8 serial compares on the
# B rows (the list is the same either way: exact counts)
TOUCH = _os.environ.get("ERGO_TP_TOUCH", "pair")
# gathered scale permute (slot-major -> matmul layout) on 4-byte words instead of bytes: the Vector engine's cost is
# per element, and a slot's scale run of a K tile (C = 32 / 64 bytes) is whole words; same bytes moved (bit-identical)
SCALE_WORDS = _os.environ.get("ERGO_TP_SCALE_WORDS", "1") == "1"
# where the shared expert's FFN (mid) is issued among the routed fetches: "set0" after the first up set's fetches
# (the earlier default); "last" after every initially issued up and down fetch (at R > 7: after the last up set's
# gather); "up" after the up matmuls; "hag" after the h all_gather is triggered (its GEMMs under the gather, its
# collectives after it). Its collectives are triggered from the GpSimd queue, which also issues the up gathers: issued
# early they held the next gathers back ~20 us each and the h all_gather waited behind its all_reduce (collectives run
# one at a time; R 8 profile). 64-layer step, row probe, nrt_execute median (alternating):
# R 8 set0 36.6-36.7 / hag 35.6-36.0 / last 35.0-35.5 / up 36.7-36.9 ms (base 36.8-37.1); R 4 set0 29.2-29.7 /
# hag 29.2 / last 31.9 / up 30.4 ms. Bit-identical outputs (only the issue order changes).
MID = _os.environ.get("ERGO_TP_MID", "hag")
# the placement when the up weights are staged (every up set resident, R <= 7): "set0". There the up stream is the
# DMA engines' bytes from the start and no gather shares GpSimd; on top of the D4-D7 tails the R 4 step measured
# set0 27.97 / 28.02 vs hag 28.21 / 28.42 ms (base 28.19 / 28.23), and served 4 requests 23.9 (set0) vs 24.1 ms (hag)
MID_STAGE = _os.environ.get("ERGO_TP_MID_STAGE", "set0")
# the placement when every up set is resident but gathered (MXFP4, R 4 .. 7, res_gat): "set0". Issued after the h
# all_gather ("hag") its all_to_all + all_reduce sat between the h gather and the sums-of-squares gather (collectives
# run one at a time): the gathered up stream ended ~30 us earlier but the step did not move (27.95 vs 27.65 ms)
MID_RES = _os.environ.get("ERGO_TP_MID_RES", "set0")
# the chain's small HBM hops (h store / gathered-h load, sums-of-squares store, route-weighted rows store / reload,
# e store): with the compiler's default (hardware DGE on Sync / Scalar) they queue on the same DMA rings as the expert
# weight fetches still in flight (R 8 profile: the gathered-h load waited ~18 us behind the down fetches, the ss
# store ~6 us). "none": static descriptors on the static queues; "default": as before
SMALL_DGE = _os.environ.get("ERGO_TP_SMALL_DGE", "none")
# moving-tile width (columns) of the up / down MX matmuls: one buffer set = MOV / C slots. A 512-column MX matmul takes
# ~0.45 us, a 256-column one ~0.33 us (~0.21 us fixed + ~0.47 ns a column), so wider tiles amortize the fixed part;
# up to 4096 columns (8 PSUM banks of fp32)
SC_QUAD = _os.environ.get("ERGO_TP_SC_QUAD", "0") == "1"   # does not compile (index tile must match dst partitions)
MOV_U = int(_os.environ.get("ERGO_TP_MOV_U", "512"))
MOV_D = int(_os.environ.get("ERGO_TP_MOV_D", "512"))


def _cp(dst, src):
    if SMALL_DGE == "default":
        nisa.dma_copy(dst=dst, src=src)
    else:
        nisa.dma_copy(dst=dst, src=src, dge_mode=getattr(nisa.dge_mode, SMALL_DGE))
# up weights streaming by gather (R > 7): the first down buffer sets' per-slot fetches issued with the first up
# gathers (the down fetches are on the Sync / Scalar queues, the gathers on GpSimd) instead of after the last up gather.
# Measured slower (layer 3, R 8: 415 -> 505 us): the down bytes then compete with the up stream for the DMA engines
DN_EARLY = _os.environ.get("ERGO_TP_DN_EARLY", "0") == "1"
# up weights by gather (R > 7): only the first down buffer sets' scale fetches (8 KB a slot) and their fan-out issued
# with the first up gathers, the weights where they were: the fan-outs (GpSimd queue) then no longer wait behind the
# shared expert's collective triggers
# (R 8 step: hag 35.6-36.0 -> hag + early scales 34.9-35.3 ms; last + early scales 35.7; bit-identical)
DN_SC_EARLY = _os.environ.get("ERGO_TP_DN_SC_EARLY", "1") == "1"
# the up matmuls' stationary x (K-major MX, a column a pair): "pair" = the B rows copied 8x (one DMA a route k) and
# all 8 B copies transposed + quantized; "row" = the B distinct rows loaded once, transposed + quantized once, then the
# quantized words and scales copied 8x into the pair columns. quantize_mx's scale group is 8 partitions x 4 slots of
# ONE column (a token's 32 consecutive contraction indices), so a row's bytes do not depend on the other columns:
# bit-identical
XQ = _os.environ.get("ERGO_TP_XQ", "row")
# MXFP4 staged / gathered weight permutes on 4-byte words (two uint16 columns a word; C even): half the Vector elements
PERM_WORDS = _os.environ.get("ERGO_TP_PERM_WORDS", "1") == "1"
# per-slot scale fetches staged: a slot's [16, nt C] scale rows as 16 contiguous runs (512 B) into a slot-major staging
# tile, then one Vector word permute a buffer set into the fan-out source [16, nt, M C] (instead of 16 nt runs of C
# bytes a slot: 256 x 32 B (up) / 128 x 64 B (down)). Same bytes: bit-identical
SC_STAGE = _os.environ.get("ERGO_TP_SC_STAGE", "1") == "1"
# static slots from the real rows: NS = 8 b_real (an odd step's pad row routes nowhere, so its 8 pairs touch no
# expert) instead of 8 (b_real + 1); the moving tiles shrink to the largest power of two of slots dividing NS. R 1:
# 8 slots (one 256-column up tile, one down tile) instead of 16 (one 512-column up tile, two down tiles). Same
# selected values: bit-identical
NS_REAL = _os.environ.get("ERGO_TP_NS_REAL", "1") == "1"
# the touched list by GpSimd nonzero_with_count (id order, NO_EXPERT padding) instead of the scan / [NS, E] compare /
# reduce sequence. ERGO_TP_NZC=1
NZC = _os.environ.get("ERGO_TP_NZC", "0") == "1"


def _select(dst, ps, msk, s0, n, C):
    """dst [NP, C] (fp32) <- ps[:, i C:(i + 1) C] for the pairs whose slot is s0 + i (msk [NP, NS] uint8)."""
    if SEL == "group":
        nisa.tensor_copy_predicated(dst=dst.expand_dim(1).broadcast(1, n), src=ps.reshape((ps.shape[0], n, C)),
                                    predicate=msk[:, s0:s0 + n].expand_dim(2).broadcast(2, C))
        return
    for i in range(n):
        nisa.tensor_copy_predicated(dst=dst, src=ps[:, i * C:(i + 1) * C],
                                    predicate=msk[:, s0 + i:s0 + i + 1].broadcast(1, C))


def _chunks(n):
    """(start, size) partition chunks of n rows (<= 128 each)."""
    return [(c0, min(P, n - c0)) for c0 in range(0, n, P)]


def _touched_list(mg, B, E, NS, idp=None):
    """The touched experts in id order: Li [1, NS] int32 (slots >= T: NO_EXPERT), Lrow [1, NS] fp32 and Lcol, the
    column form: a list of [<= 128, 1] fp32 tiles, slots c0 .. (one tile up to 128 slots).
    idp (a list of pair tiles [TP, 1], pair p = k B + b: row b's k-th expert id; one tile up to 128 pairs) given:
    one compare on the pair layout (a one-hot row a pair, exact 0 / 1 in bf16) and the ones matmul counts routes per
    expert (a tile each, summed: exact counts); else 8 serial compares on the B rows."""
    eio_i = nl.ndarray((P, E), dtype=i32, buffer=nl.sbuf)
    nisa.iota(eio_i, pattern=[[1, E]], offset=0, channel_multiplier=0)
    eio = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=eio, src=eio_i)                            # e on every partition
    if idp is not None:
        cpss = []
        for idt in idp:
            tp = idt.shape[0]
            mkb = nl.ndarray((P, E), dtype=bf16, buffer=nl.sbuf)[:tp]
            nisa.tensor_scalar(dst=mkb, data=eio[:tp], op0=nl.equal, operand0=idt)
            ones = nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf)[:tp]
            nisa.memset(ones, 1.0)
            cps = nl.ndarray((1, E), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(cps, ones, mkb)                          # routes per expert (exact: counts <= 128)
            cpss.append(cps)
    else:
        ms = nl.ndarray((P, 16), dtype=f32, buffer=nl.sbuf)[:B]
        nisa.dma_copy(dst=ms, src=mg[0:B, :])
        mk = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)[:B]
        nisa.memset(mk, 0.0)
        for k in range(8):
            nisa.scalar_tensor_tensor(dst=mk, data=eio[:B], op0=nl.equal, operand0=ms[:, 8 + k:9 + k], op1=nl.add,
                                      operand1=mk)
        mkb = nl.ndarray((P, E), dtype=bf16, buffer=nl.sbuf)[:B]
        nisa.tensor_copy(dst=mkb, src=mk)
        ones = nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf)[:B]
        nisa.memset(ones, 1.0)
        cps = nl.ndarray((1, E), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(cps, ones, mkb)                              # routes per expert (exact: counts <= 128)
        cpss = [cps]
    tch = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    if len(cpss) == 1:
        nisa.tensor_scalar(dst=tch, data=cpss[0], op0=nl.greater, operand0=0.0)
    else:   # the pair tiles' counts summed (exact integers), then touched
        csum = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=csum, src=cpss[0])
        for c_ in cpss[1:]:
            nisa.tensor_tensor(dst=csum, data1=csum, data2=c_, op=nl.add)
        nisa.tensor_scalar(dst=tch, data=csum, op0=nl.greater, operand0=0.0)
    NW = max(P, NS)     # row-form width (slots along the free axis)
    if NZC:
        assert NS <= P, NS
        # GpSimd nonzero_with_count on partition 0: the touched ids in id order, then NO_EXPERT; the column form by a
        # K = 1 matmul (exact: integers <= 1024)
        nz = nl.ndarray((1, E + 1), dtype=i32, buffer=nl.sbuf)
        nisa.nonzero_with_count(dst=nz, src=tch, index_offset=0, padding_val=int(NO_EXPERT))
        li = nl.ndarray((1, P), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=li[:, 0:NS], src=nz[:, 0:NS])
        lrow = nl.ndarray((1, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lrow[:, 0:NS], src=nz[:, 0:NS])
        one1 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(one1, 1.0)
        lc = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum)[:NS]
        nisa.nc_matmul(lc, lrow[:, 0:NS], one1)
        lcol = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:NS]
        nisa.tensor_copy(dst=lcol, src=lc)
        return li, lrow, [lcol]
    one_r = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.memset(one_r, 1.0)
    incl = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=incl, data0=one_r, data1=tch, initial=0.0, op0=nl.multiply, op1=nl.add)
    v = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)                 # touched: its slot + 1, else 0
    nisa.tensor_tensor(dst=v, data1=incl, data2=tch, op=nl.multiply)
    # slot s (partition s - c0 of its chunk of 128) finds the expert with v == s + 1: [ns, E] broadcast by a K = 1
    # outer product
    on = nl.ndarray((1, P), dtype=f32, buffer=nl.sbuf)
    nisa.memset(on, 1.0)
    lr = nl.ndarray((1, NW), dtype=f32, buffer=nl.psum)
    lcols = []
    for c0, nsc in _chunks(NS):
        vb = nl.ndarray((P, E), dtype=f32, buffer=nl.psum)[:nsc]
        nisa.nc_matmul(vb, on[:, 0:nsc], v)
        sp_i = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:nsc]
        nisa.iota(sp_i, pattern=[[0, 1]], offset=1 + c0, channel_multiplier=1)
        sp = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_copy(dst=sp, src=sp_i)
        eqm = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_scalar(dst=eqm, data=vb, op0=nl.equal, operand0=sp)
        pr = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_tensor(dst=pr, data1=eqm, data2=eio[:nsc], op=nl.multiply)
        lsum = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_reduce(dst=lsum, op=nl.add, data=pr, axis=1)
        has = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_reduce(dst=has, op=nl.add, data=eqm, axis=1)
        lcol = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_scalar(dst=lcol, data=has, op0=nl.multiply, operand0=-NO_EXPERT, op1=nl.add, operand1=NO_EXPERT)
        nisa.tensor_tensor(dst=lcol, data1=lcol, data2=lsum, op=nl.add)
        # column -> row: an identity moving tile
        di = nl.ndarray((P, P), dtype=i32, buffer=nl.sbuf)[:nsc]
        nisa.iota(di[:, 0:nsc], pattern=[[1, nsc]], offset=0, channel_multiplier=-1)          # f - p
        idn = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_scalar(dst=idn[:, 0:nsc], data=di[:, 0:nsc], op0=nl.equal, operand0=0.0)
        nisa.nc_matmul(lr[:, c0:c0 + nsc], lcol, idn[:, 0:nsc])
        lcols.append(lcol)
    lrow = nl.ndarray((1, NW), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lrow[:, 0:NS], src=lr[:, 0:NS])
    li = nl.ndarray((1, NW), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=li[:, 0:NS], src=lrow[:, 0:NS])
    return li, lrow, lcols


def _gather_idx(lcols, NS, M):
    """DMA-batching indices of the NG = NS / M buffer sets (M slots each), for gathers whose destination is
    [128, M, row] (partition p, slot m): destination row r = p M + m reads index[r % 128, r // 128] (column-major).
    Returns (iw, is_) [128, NG, M] int32: iw the weight row L[g M + m] * 128 + p of the [E * 128, row] view, is_
    the scale row L[g M + m] * 16 + 4 (p >> 5) + (p & 31) of the [E * 16, row] view for p & 31 < 4 (load_mx_scale's
    partitions 32 q .. 32 q + 3), else out of bounds (skipped). Slots >= T (L = NO_EXPERT): out of bounds.
    lcols: the slot list's column tiles (_touched_list), slots c0 .. of each."""
    NG, sh = NS // M, M.bit_length() - 1
    assert M == 1 << sh and NS % M == 0 and P % M == 0
    # Lm [128, NG] = L[g M + (i & (M - 1))] on partition i: sel^T A, sel[s, i] = (s & (M-1) == i & (M-1)),
    # A[s, g] = L[s] (s // M == g); the contraction over the slots in chunks of 128 (each slot in one chunk: the
    # chunk sums are exact)
    lms = []
    for (c0, nsc), lcol in zip(_chunks(NS), lcols):
        t_i = nl.ndarray((P, P), dtype=i32, buffer=nl.sbuf)[:nsc]
        nisa.iota(t_i, pattern=[[1, P]], offset=0, channel_multiplier=0)
        nisa.tensor_scalar(dst=t_i, data=t_i, op0=nl.bitwise_and, operand0=M - 1)
        im = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_copy(dst=im, src=t_i)
        s_i = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:nsc]
        nisa.iota(s_i, pattern=[[0, 1]], offset=c0, channel_multiplier=1)
        nisa.tensor_scalar(dst=s_i, data=s_i, op0=nl.bitwise_and, operand0=M - 1)
        sm = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_copy(dst=sm, src=s_i)
        sel = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_scalar(dst=sel, data=im, op0=nl.equal, operand0=sm)
        v_i = nl.ndarray((P, NG), dtype=i32, buffer=nl.sbuf)[:nsc]
        nisa.iota(v_i, pattern=[[-M, NG]], offset=c0, channel_multiplier=1)                # s - g M
        v = nl.ndarray((P, NG), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_copy(dst=v, src=v_i)
        a1 = nl.ndarray((P, NG), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_scalar(dst=a1, data=v, op0=nl.greater_equal, operand0=0.0, op1=nl.multiply, operand1=lcol)
        a2 = nl.ndarray((P, NG), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_scalar(dst=a2, data=v, op0=nl.less, operand0=float(M))
        A = nl.ndarray((P, NG), dtype=f32, buffer=nl.sbuf)[:nsc]
        nisa.tensor_tensor(dst=A, data1=a1, data2=a2, op=nl.multiply)
        lm_c = nl.ndarray((P, NG), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(lm_c, sel, A)
        lms.append(lm_c)
    if len(lms) == 1:
        lm_ps = lms[0]
    else:
        lm_ps = nl.ndarray((P, NG), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lm_ps, src=lms[0])
        for l_ in lms[1:]:
            nisa.tensor_tensor(dst=lm_ps, data1=lm_ps, data2=l_, op=nl.add)
    lw = nl.ndarray((P, NG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lw, data=lm_ps, op0=nl.multiply, operand0=float(P))
    ls = nl.ndarray((P, NG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ls, data=lm_ps, op0=nl.multiply, operand0=16.0)
    # destination partition p of index (i, j): (j 128 + i) >> log2 M
    p_i = nl.ndarray((P, M), dtype=i32, buffer=nl.sbuf)
    nisa.iota(p_i, pattern=[[P, M]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=p_i, data=p_i, op0=nl.right_shift, operand0=sh)
    pw = nl.ndarray((P, M), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pw, src=p_i)
    lo_i = nl.ndarray((P, M), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo_i, data=p_i, op0=nl.bitwise_and, operand0=31)
    hi_i = nl.ndarray((P, M), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hi_i, data=p_i, op0=nl.right_shift, operand0=5)
    lo = nl.ndarray((P, M), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lo, src=lo_i)
    hi = nl.ndarray((P, M), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hi, src=hi_i)
    bad = nl.ndarray((P, M), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bad, data=lo, op0=nl.greater_equal, operand0=4.0, op1=nl.multiply, operand1=OOB_ROW)
    qs = nl.ndarray((P, M), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=qs, data=hi, op0=nl.multiply, operand0=4.0, op1=nl.add, operand1=lo)
    nisa.tensor_tensor(dst=qs, data1=qs, data2=bad, op=nl.add)
    iw = nl.ndarray((P, NG, M), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=iw, data1=pw.expand_dim(1).broadcast(1, NG), data2=lw.expand_dim(2).broadcast(2, M),
                       op=nl.add)
    is_ = nl.ndarray((P, NG, M), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=is_, data1=qs.expand_dim(1).broadcast(1, NG), data2=ls.expand_dim(2).broadcast(2, M),
                       op=nl.add)
    return iw, is_


def moe_tp_body(x_blk, mg, up_w, up_s, dn_w, dn_s, esc, G, B, Tr, eps, tag, mid=None, view128=False, b_real=None):
    """x_blk [>= B, H] bf16 HBM, mg [>= B, 16] fp32 meta (w_0..7 | id_0..7 global ids; id -1: no route), B (static,
    even) rows; rank q's expert-TP slices (pack_dec.py): up_w [256, 128, 16, 32] uint32, up_s [256, 16, 16, 32]
    uint8, dn_w [256, 128, 8, 64] uint32, dn_s [256, 16, 8, 64] uint8, esc [256, 64] fp32. G: dev / head / world
    replica groups. Returns SBUF [8 Tr, H / 8] fp32 (partition 8 r + s = own row r, H-slice s; rows >= B zero).
    mid(): independent work (the shared expert) issued after the first weight fetches."""
    H = x_blk.shape[1]
    nt_h = H // TILE
    blob = len(up_w.shape) == 3       # slot-blob pack: up_w / up_s [E, rows, up | down], dn_w / dn_s shape only
    nt_i, CD = dn_w.shape[2], dn_w.shape[3]
    if blob:
        E, CU = up_w.shape[0], nt_i * CD // nt_h
        assert up_w.shape[2] == 2 * nt_h * CU and up_s.shape[2] == up_w.shape[2] and 2 * CU == CD, (up_w.shape, CD)
    else:
        E, _, _, CU = up_w.shape
    # expert weight words: uint32 = MXFP8 x4, uint16 = MXFP4 x4 (mx_common.w_x4); the slot blob is MXFP8 only
    WDT = up_w.dtype
    WX4 = w_x4(WDT)
    assert dn_w.dtype == WDT and (not blob or WDT == u32), (up_w.dtype, dn_w.dtype, blob)
    Bp = 8 * Tr
    NP = 8 * B
    NS = min(NP, E)
    GU, GD = MOV_U // CU, MOV_D // CD
    if NS_REAL and b_real is not None and b_real < B and not blob:
        NS = min(8 * b_real, E)
        while NS % GU:
            GU //= 2
        while NS % GD:
            GD //= 2
    NGU, NGD = NS // GU, NS // GD
    nbu, nbd = min(NBU, NGU), min((4 if NGD <= 8 else 6) if NBD == "auto" else int(NBD), NGD)
    n = lambda s: f"{tag}_{s}"
    # pair tiles: the pairs live on partitions, NPT tiles of TPn = 8 B / NPT pairs (routes k KPT t .. of every row;
    # one tile up to B = 16, two up to B = 32). The slots (NS = min(NP, E)) past 128 go in chunks of 128 partitions
    # where they are partitions (_touched_list, _gather_idx); along the free axis they are plain columns
    NPT = 1 if NP <= P else 2
    TPn, KPT = NP // NPT, 8 // NPT
    tiles = [(t * TPn, TPn) for t in range(NPT)]
    one = NPT == 1
    assert B % 2 == 0 and NP % NPT == 0 and TPn <= P and NS % GU == 0 and NS % GD == 0, (B, NS)
    assert one or (XQ == "row" and not blob), (B, XQ, blob)
    NW = max(P, NS)

    # ---- 1. route list, pair metadata ----
    idps = [nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:TPn] for _ in range(NPT)]
    wps = [nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:TPn] for _ in range(NPT)]
    for t in range(NPT):
        for k in range(KPT):
            kk = t * KPT + k
            nisa.dma_copy(dst=idps[t][k * B:(k + 1) * B], src=mg[0:B, 8 + kk:9 + kk])
    li, lrow, lcols = _touched_list(mg, B, E, NS, idps if TOUCH == "pair" else None)
    for t in range(NPT):
        for k in range(KPT):
            kk = t * KPT + k
            nisa.dma_copy(dst=wps[t][k * B:(k + 1) * B], src=mg[0:B, kk:kk + 1])
    on = nl.ndarray((1, P), dtype=f32, buffer=nl.sbuf)
    nisa.memset(on, 1.0)
    msks = []
    for t, (p0, tp) in enumerate(tiles):
        lbc = nl.ndarray((P, NW), dtype=f32, buffer=nl.psum)[:tp]
        nisa.nc_matmul(lbc[:, 0:NS], on[:, 0:tp], lrow[:, 0:NS])         # L on every pair's partition
        msk = nl.ndarray((P, NW), dtype=u8, buffer=nl.sbuf)[:tp]           # pair p's slot is s
        nisa.tensor_scalar(dst=msk[:, 0:NS], data=lbc[:, 0:NS], op0=nl.equal, operand0=idps[t])
        msks.append(msk[:, 0:NS])

    # ---- weight buffers (round robin) and fetches: one run-time-offset DMA each for a slot's weights and scales,
    # the scales then fanned out to load_mx_scale's partitions per buffer set ----
    # MXFP4 with every up set resident and NS >= 32 (R 4 .. 7): the up weights by gather too (one GpSimd indirect DMA
    # a 16-slot set instead of 2 hardware-DGE DMAs a slot: the slot DMAs' issue, ~0.7 us each, bound the up stream),
    # with the shared expert after the first up set (MID_RES below). R 4 step 26.96 -> 26.34 ms, byte-identical;
    # MXFP8 R 4 slower (27.2 -> 28.0: twice the gathered bytes and permute), MXFP4 R 1 neutral
    res_gat = FETCH_UP == "auto" and nbu == NGU and WDT == u16 and NS >= 32
    gat_u = FETCH_UP == "gather" or (FETCH_UP == "auto" and nbu < NGU) or res_gat
    gat_d = FETCH_DN == "gather"
    stg_u = FETCH_UP == "stage" or (FETCH_UP == "auto" and nbu == NGU and not res_gat)
    stg_d = FETCH_DN == "stage" or (FETCH_DN == "auto" and WDT == u16)
    # slot blob, every slot resident: one weight + one scale DMA a slot (BLOB "stage" / "split"); else the paths
    # below
    bres = (blob and BLOB in ("stage", "split") and nbu == NGU and nbd == NGD and not gat_u and not gat_d
            and GU == 2 * GD)
    split, bstage = bres and BLOB == "split", bres and BLOB == "stage"
    if bres:
        gat_u = gat_d = stg_u = stg_d = False
        nbu = nbd = 0
    mid_at = MID_RES if res_gat else MID if gat_u else MID_STAGE

    def bufs_(gat, M, nt, C):
        """(w, scale staging, scales, weight staging): the matmul layout [128, K tile, (slot, column)]; the
        gathers' staging slot-major [128, slot, (K tile, column)], the slot DMAs' scale staging [16, tile, ..]"""
        return (nl.ndarray((P, nt, M * C), dtype=WDT, buffer=nl.sbuf),
                nl.ndarray((P, M, nt * C) if gat else (16, nt, M * C), dtype=u8, buffer=nl.sbuf),
                nl.ndarray((P, nt, M * C), dtype=u8, buffer=nl.sbuf),
                nl.ndarray((P, M, nt * C), dtype=WDT, buffer=nl.sbuf) if gat else None)

    UB = [bufs_(gat_u, GU, nt_h, CU) for _ in range(nbu)]
    sg_d = FETCH_DN == "sgather" and not gat_d and not bres
    DB = [bufs_(gat_d, GD, nt_i, CD) for _ in range(nbd)]
    if sg_d:     # per-slot weights, gathered scales: (w, scale staging slot-major [128, slot, ..], scales, None)
        DB = [(b[0], nl.ndarray((P, GD, nt_i * CD), dtype=u8, buffer=nl.sbuf), b[2], None) for b in DB]
    SU = [nl.ndarray((P, GU, nt_h * CU), dtype=WDT, buffer=nl.sbuf) for _ in range(min(NSTG_U, nbu))] if stg_u else []
    SD = [nl.ndarray((P, GD, nt_i * CD), dtype=WDT, buffer=nl.sbuf) for _ in range(min(NSTG_D, nbd))] if stg_d else []
    gidx = {}
    if gat_u:
        gidx["u"] = _gather_idx(lcols, NS, GU)
    if gat_d:
        gidx["d"] = _gather_idx(lcols, NS, GD)
    elif sg_d:
        gidx["d"] = _gather_idx(lcols, NS, GD)
    # HBM row length and offset of each phase's part of a slot's rows (the blob holds up, then down, in a row)
    if blob:
        RL = up_w.shape[2]
        OFF = dict(u=0, d=nt_h * CU)
        views = dict(u=(up_w.reshape((E * P, RL)), up_s.reshape((E * 16, RL))),
                     d=(up_w.reshape((E * P, RL)), up_s.reshape((E * 16, RL))))
        hbm = dict(u=(up_w, up_s), d=(up_w, up_s))
    else:
        RL = None
        OFF = dict(u=0, d=0)
        views = dict(u=(up_w.reshape((E * P, nt_h * CU)), up_s.reshape((E * 16, nt_h * CU))),
                     d=(dn_w.reshape((E * P, nt_i * CD)), dn_s.reshape((E * 16, nt_i * CD))))
        hbm = dict(u=(up_w, up_s), d=(dn_w, dn_s))
    nperm = [0, 0]

    def _eng(names, i):
        return getattr(nisa.engine, names[i % len(names)])

    def gather_set(ph, g, bufs, M, nt, C):
        """Buffer set g of phase ph: two batched gathers (weights, scales) + the permutes to the matmul layout."""
        w, sst, sc, wst = bufs
        iw, is_ = gidx[ph]
        pri = PRI_UP if ph == "u" else PRI_DN
        pairs = ((wst, views[ph][0], iw), (sst, views[ph][1], is_)) if wst is not None else ((sst, views[ph][1], is_),)
        for dst, src2, idx in pairs:
            row = nt * C
            kw = {} if pri is None else dict(priority=pri)
            if SC_QUAD and idx is is_ and dst is sst and (32 * M) % P == 0:
                # the scale gather only where load_mx_scale reads (partitions 32 q .. 32 q + 3): four gathers of 4 M
                # rows instead of one of 128 M mostly out-of-bounds rows (the software DGE walks every row, ~2 ns
                # each: a 16-slot set's scale gather cost as much GpSimd time as its weight gather, ~4 us). Dst row
                # p M + m of the full gather reads index (r % 128, r // 128): partitions 32 q .. 32 q + 3 are column
                # 32 q M / 128, rows 0 .. 4 M - 1, in the same order as the quadrant gather's rows
                for q in range(4):
                    j = 32 * q * M // P
                    nisa.dma_copy(dst=sst[32 * q:32 * q + 4],
                                  src=src2.ap(pattern=[[src2.shape[1], 4 * M], [1, row]], offset=OFF[ph],
                                              vector_offset=idx[0:4 * M, g, j:j + 1], indirect_dim=0),
                                  dge_mode=nisa.dge_mode.swdge, oob_mode=nisa.oob_mode.skip, **kw)
                continue
            nisa.dma_copy(dst=dst, src=src2.ap(pattern=[[src2.shape[1], P * M], [1, row]], offset=OFF[ph],
                                               vector_offset=idx[:, g, :], indirect_dim=0),
                          dge_mode=nisa.dge_mode.swdge, oob_mode=nisa.oob_mode.skip, **kw)
        if wst is not None:
            w_, s_, cw = (w.view(u32), wst.view(u32), C // 2) if (WDT == u16 and PERM_WORDS) else (w, wst, C)
            nisa.tensor_copy(dst=w_.reshape((P, nt, M, cw)), src=s_.reshape((P, M, nt, cw)).permute((0, 2, 1, 3)),
                             engine=_eng(PERM_W, nperm[0]))
            nperm[0] += 1
        if SCALE_WORDS:     # the scale bytes moved as 4-byte words: a quarter of the elements, the same bytes
            cw = C // 4
            nisa.tensor_copy(dst=sc[0:100].view(u32).reshape((100, nt, M, cw)),
                             src=sst[0:100].view(u32).reshape((100, M, nt, cw)).permute((0, 2, 1, 3)),
                             engine=_eng(PERM_S, nperm[1]))
        else:
            nisa.tensor_copy(dst=sc[0:100].reshape((100, nt, M, C)),
                             src=sst[0:100].reshape((100, M, nt, C)).permute((0, 2, 1, 3)),
                             engine=_eng(PERM_S, nperm[1]))
        nperm[1] += 1

    regs = {}

    def reg_of(s):
        """Slot s's expert index in a register, loaded once for the slot's four fetches (a run-time-offset DMA
        with an SBUF offset reloads it: ~0.3-0.5 us of its issuing engine each, hardware)."""
        if s not in regs:
            if REG:
                r_ = nisa.register_alloc()
                nisa.register_load(r_, li[0:1, s:s + 1])
                regs[s] = r_
            else:
                regs[s] = li[0:1, s:s + 1]
        return regs[s]

    def fetch_slot(s, bufs, ph, nt, C, i, wst=None, scales=True, weights=True):
        w, stg = bufs[0], bufs[1]
        w_hbm, s_hbm = hbm[ph]
        rl, off = RL or nt * C, OFF[ph]
        so = reg_of(s)
        pri = PRI_UP if ph == "u" else PRI_DN
        kw = dict(oob_mode=nisa.oob_mode.skip) if pri is None else dict(oob_mode=nisa.oob_mode.skip, priority=pri)
        if not weights:
            pass
        elif wst is not None:     # staged: the slot's [128, nt C] block, one contiguous run a partition
            _ddma(wst[:, i, :], w_hbm.ap(pattern=[[rl, P], [1, nt * C]], offset=off, scalar_offset=so,
                                         indirect_dim=0), s, **kw)
        else:
            _ddma(w[:, :, i * C:(i + 1) * C], w_hbm.ap(pattern=[[rl, P], [C, nt], [1, C]], offset=off,
                                                       scalar_offset=so, indirect_dim=0), s, **kw)
        if scales and SC_STAGE and not blob:
            _ddma(sstg_of(bufs, nt, C)[:, i, :], s_hbm.ap(pattern=[[rl, 16], [1, nt * C]], offset=off,
                                                          scalar_offset=so, indirect_dim=0), s, **kw)
        elif scales:
            _ddma(stg[:, :, i * C:(i + 1) * C], s_hbm.ap(pattern=[[rl, 16], [C, nt], [1, C]], offset=off,
                                                         scalar_offset=so, indirect_dim=0), s, **kw)

    sstg = {}

    def sstg_of(bufs, nt, C):
        """The slot-major scale staging tile [16, M, nt C] of a buffer set (SC_STAGE)."""
        k = id(bufs[1])
        if k not in sstg:
            M = bufs[1].shape[2] // C
            sstg[k] = (nl.ndarray((16, M, nt * C), dtype=u8, buffer=nl.sbuf), M, nt, C)
        return sstg[k][0]

    def fan(bufs):
        _, stg, sc, _ = bufs
        if id(stg) in sstg:     # staged scales: slot-major -> [16, nt, M C] as 4-byte words, then the fan-out
            t_, M, nt, C = sstg[id(stg)]
            nisa.tensor_copy(dst=stg.view(u32).reshape((16, nt, M, C // 4)),
                             src=t_.view(u32).reshape((16, M, nt, C // 4)).permute((0, 2, 1, 3)),
                             engine=nisa.engine.vector)
        for q in range(4):      # (a compute-engine copy cannot do this: a 4-partition source must start on a
            _fan(sc[32 * q:32 * q + 4], stg[4 * q:4 * q + 4])     # quadrant, 0 / 32 / 64 / 96; MLIR verifier)

    def unstage(bufs, wst, M, nt, C):
        """slot-major staging [128, M, nt C] -> the matmul layout [128, nt, M C] (Vector: idle in the stream)."""
        w_, s_ = bufs[0], wst
        if WDT == u16 and PERM_WORDS:     # MXFP4: a slot's C uint16 columns of a K tile moved as C / 2 4-byte words
            w_, s_, C = w_.view(u32), s_.view(u32), C // 2
        nisa.tensor_copy(dst=w_.reshape((P, nt, M, C)), src=s_.reshape((P, M, nt, C)).permute((0, 2, 1, 3)),
                         engine=nisa.engine.vector)

    def up_f(g):
        if gat_u:
            gather_set("u", g, UB[g % nbu], GU, nt_h, CU)
            return
        wst = SU[g % len(SU)] if stg_u else None
        for i in range(GU):
            fetch_slot(g * GU + i, UB[g % nbu], "u", nt_h, CU, i, wst)
        if stg_u:
            unstage(UB[g % nbu], wst, GU, nt_h, CU)
        fan(UB[g % nbu])

    sc_early = set()

    def dn_scales(g):
        """Set g's per-slot scale fetches and fan-out ahead of its weights (DN_SC_EARLY)."""
        for i in range(GD):
            fetch_slot(g * GD + i, DB[g % nbd], "d", nt_i, CD, i, scales=True, weights=False)
        fan(DB[g % nbd])
        sc_early.add(g)

    def dn_f(g):
        if gat_d:
            gather_set("d", g, DB[g % nbd], GD, nt_i, CD)
            return
        wst = SD[g % len(SD)] if stg_d else None
        early = g in sc_early
        for i in range(GD):
            fetch_slot(g * GD + i, DB[g % nbd], "d", nt_i, CD, i, wst, scales=not (sg_d or early))
        if early:
            if stg_d:
                unstage(DB[g % nbd], wst, GD, nt_i, CD)
            return
        if sg_d:     # the set's scales by one gather straight to load_mx_scale's partitions, then a word permute
            gather_set("d", g, DB[g % nbd], GD, nt_i, CD)
            return
        if stg_d:
            unstage(DB[g % nbd], wst, GD, nt_i, CD)
        fan(DB[g % nbd])

    # slot blob, every slot resident ("split"): per up set g (GU slots) a weight buffer TG [128, 2 nt_i, GU CD]
    # (a slot's 2 nt_i chunks of CD: up chunk t = K tiles 2 t, 2 t + 1 (CU columns each), then down K tile t) and a
    # scale buffer SG [16, 2 nt_i, GU CD]; slot i's chunks land at columns i CD .., so each down K tile of GD slots is
    # one contiguous 512-column moving tile. The up half is permuted (Vector) to the up matmul layout, its scales too
    # (16 partitions), then fanned out; the down scales fan out as they are.
    NCH = 2 * nt_i
    if split:
        TG = [nl.ndarray((P, NCH, GU * CD), dtype=u32, buffer=nl.sbuf) for _ in range(NGU)]
        SG = [nl.ndarray((16, NCH, GU * CD), dtype=u8, buffer=nl.sbuf) for _ in range(NGU)]
        UW = [nl.ndarray((P, nt_h, GU * CU), dtype=u32, buffer=nl.sbuf) for _ in range(NGU)]
        SU16 = [nl.ndarray((16, nt_h, GU * CU), dtype=u8, buffer=nl.sbuf) for _ in range(NGU)]
        USC = [nl.ndarray((P, nt_h, GU * CU), dtype=u8, buffer=nl.sbuf) for _ in range(NGU)]
        DSC = [nl.ndarray((P, nt_i, GU * CD), dtype=u8, buffer=nl.sbuf) for _ in range(NGU)]
        UB = [(UW[g], None, USC[g], None) for g in range(NGU)]

    def blob_set(g):
        kw = dict(oob_mode=nisa.oob_mode.skip) if PRI_UP is None else dict(oob_mode=nisa.oob_mode.skip,
                                                                          priority=PRI_UP)
        for i in range(GU):
            s = g * GU + i
            so = reg_of(s)
            _ddma(TG[g][:, :, i * CD:(i + 1) * CD], up_w.ap(pattern=[[RL, P], [CD, NCH], [1, CD]], offset=0,
                                                             scalar_offset=so, indirect_dim=0), s, **kw)
            _ddma(SG[g][:, :, i * CD:(i + 1) * CD], up_s.ap(pattern=[[RL, 16], [CD, NCH], [1, CD]], offset=0,
                                                             scalar_offset=so, indirect_dim=0), s, **kw)
        k2 = CD // CU
        nisa.tensor_copy(dst=UW[g].reshape((P, nt_i, k2, GU, CU)),
                         src=TG[g][:, 0:nt_i, :].reshape((P, nt_i, GU, k2, CU)).permute((0, 1, 3, 2, 4)),
                         engine=nisa.engine.vector)
        nisa.tensor_copy(dst=SU16[g].reshape((16, nt_i, k2, GU, CU)),
                         src=SG[g][:, 0:nt_i, :].reshape((16, nt_i, GU, k2, CU)).permute((0, 1, 3, 2, 4)),
                         engine=nisa.engine.vector)
        for q in range(4):
            _fan(USC[g][32 * q:32 * q + 4], SU16[g][4 * q:4 * q + 4])
        for q in range(4):
            _fan(DSC[g][32 * q:32 * q + 4], SG[g][4 * q:4 * q + 4, nt_i:NCH, :])

    # slot blob "stage": chunk c = slots c GD .. (down group c, half h = c % 2 of up set g = c // 2): GD slot DMAs
    # into a staging tile [128, GD, RL] (a partition: up (K 16, 32) | down (K 8, 64) words) and its scales into
    # [16, GD, RL] bytes, then Vector permutes: up words -> UW[g] (slots h GD ..), down words -> DW[c], the scale
    # rows the same way (as 4-byte words), then the scale fan-out (down per chunk, up per set)
    if bstage:
        TS = [nl.ndarray((P, GD, RL), dtype=u32, buffer=nl.sbuf) for _ in range(min(NSTG_B, NGD))]
        SS = [nl.ndarray((16, GD, RL), dtype=u8, buffer=nl.sbuf) for _ in range(min(NSTG_B, NGD))]
        UW = [nl.ndarray((P, nt_h, GU * CU), dtype=u32, buffer=nl.sbuf) for _ in range(NGU)]
        DW = [nl.ndarray((P, nt_i, GD * CD), dtype=u32, buffer=nl.sbuf) for _ in range(NGD)]
        SU16 = [nl.ndarray((16, nt_h, GU * CU), dtype=u8, buffer=nl.sbuf) for _ in range(NGU)]
        SD16 = [nl.ndarray((16, nt_i, GD * CD), dtype=u8, buffer=nl.sbuf) for _ in range(NGD)]
        USC = [nl.ndarray((P, nt_h, GU * CU), dtype=u8, buffer=nl.sbuf) for _ in range(NGU)]
        DSC = [nl.ndarray((P, nt_i, GD * CD), dtype=u8, buffer=nl.sbuf) for _ in range(NGD)]
        UB = [(UW[g], None, USC[g], None) for g in range(NGU)]
        DB = [(DW[c], None, DSC[c], None) for c in range(NGD)]

    def blob_chunk(c):
        g, h = divmod(c, GU // GD)
        ts, ss = TS[c % len(TS)], SS[c % len(SS)]
        kw = dict(oob_mode=nisa.oob_mode.skip) if PRI_UP is None else dict(oob_mode=nisa.oob_mode.skip,
                                                                          priority=PRI_UP)
        for i in range(GD):
            s_ = c * GD + i
            so = reg_of(s_)
            _ddma(ts[:, i, :], up_w.ap(pattern=[[RL, P], [1, RL]], offset=0, scalar_offset=so, indirect_dim=0),
                  s_, **kw)
            _ddma(ss[:, i, :], up_s.ap(pattern=[[RL, 16], [1, RL]], offset=0, scalar_offset=so, indirect_dim=0),
                  s_, **kw)
        nisa.tensor_copy(dst=UW[g].reshape((P, nt_h, GU, CU))[:, :, h * GD:(h + 1) * GD, :],
                         src=ts.reshape((P, GD, 2, nt_h, CU))[:, :, 0, :, :].permute((0, 2, 1, 3)),
                         engine=nisa.engine.vector)
        nisa.tensor_copy(dst=DW[c].reshape((P, nt_i, GD, CD)),
                         src=ts.reshape((P, GD, 2, nt_i, CD))[:, :, 1, :, :].permute((0, 2, 1, 3)),
                         engine=nisa.engine.vector)
        ssw = ss.view(u32)                                             # [16, GD, RL / 4]: the scale bytes as words
        wu, wd = CU // 4, CD // 4
        nisa.tensor_copy(dst=SU16[g].view(u32).reshape((16, nt_h, GU, wu))[:, :, h * GD:(h + 1) * GD, :],
                         src=ssw.reshape((16, GD, 2, nt_h, wu))[:, :, 0, :, :].permute((0, 2, 1, 3)),
                         engine=nisa.engine.vector)
        nisa.tensor_copy(dst=SD16[c].view(u32).reshape((16, nt_i, GD, wd)),
                         src=ssw.reshape((16, GD, 2, nt_i, wd))[:, :, 1, :, :].permute((0, 2, 1, 3)),
                         engine=nisa.engine.vector)
        for q in range(4):
            _fan(DSC[c][32 * q:32 * q + 4], SD16[c][4 * q:4 * q + 4])
        if h == GU // GD - 1:
            for q in range(4):
                _fan(USC[g][32 * q:32 * q + 4], SU16[g][4 * q:4 * q + 4])

    # issue order on the DMA queues: the x rows (every up matmul needs them), the first up group, the shared
    # expert's operands (its collectives precede the h all_gather), the other up groups, the down groups in flight
    if XQ == "row":
        xr = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:B]           # the B distinct x rows
        _ddma(xr, x_blk[0:B], 0)
    else:
        xr = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:NP]          # the x rows replicated per pair
        for k in range(8):
            _ddma(xr[k * B:(k + 1) * B], x_blk[0:B], k)
    mid_done = False
    if split:
        for g in range(NGU):
            blob_set(g)
            if g == 0 and mid is not None:
                mid()
                mid_done = True
    elif bstage:
        for c in range(NGD):
            blob_chunk(c)
            if c == GU // GD - 1 and mid is not None:
                mid()
                mid_done = True
    elif nbu == NGU and nbd == NGD and not (gat_u or gat_d or stg_u or stg_d) and ORDER == "slot":
        # every slot's buffers exist up front: a slot's up and down fetches together (one register load)
        for g in range(NGU):
            for i in range(GU):
                s_ = g * GU + i
                fetch_slot(s_, UB[g], "u", nt_h, CU, i)
                fetch_slot(s_, DB[s_ // GD], "d", nt_i, CD, s_ % GD)
            fan(UB[g])
            for gd in range(g * GU // GD, (g + 1) * GU // GD):
                fan(DB[gd])
            if g == 0 and mid is not None:
                mid()
                mid_done = True
    else:
        for g in range(nbu):
            up_f(g)
            if g == 0 and mid is not None and mid_at == "set0":
                mid()
                mid_done = True
        if nbu == NGU or DN_EARLY:
            for g in range(nbd):
                dn_f(g)
        elif DN_SC_EARLY and not (gat_d or sg_d or stg_d):
            for g in range(nbd):
                dn_scales(g)
        if nbu == NGU:
            if mid is not None and mid_at == "last":
                mid()
                mid_done = True

    # ---- 2. x quantized once (K-major MX, pair columns) ----
    if XQ == "row":     # B columns quantized, then pair p = k B + b <- column b (words and scales as they are)
        xq1, xs1 = quant_rows_kmajor([xr], H)                         # [128, 16, B]
        xq = nl.ndarray((P, nt_h, NP), dtype=FP8X4, buffer=nl.sbuf)
        xs = nl.ndarray((P, nt_h, NP), dtype=u8, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xq.view(u32).reshape((P, nt_h, 8, B)),
                         src=xq1.view(u32).expand_dim(2).broadcast(2, 8))
        nisa.tensor_copy(dst=xs.reshape((P, nt_h, 8, B)), src=xs1.expand_dim(2).broadcast(2, 8))
    else:
        xq, xs = quant_rows_kmajor([xr], H)                           # [128, 16, NP]

    # ---- 3. up per group of GU slots (and pair tile), each pair's slot selected ----
    hsels = []
    for p0, tp in tiles:
        hsel = nl.ndarray((P, CU), dtype=f32, buffer=nl.sbuf)[:tp]
        nisa.memset(hsel, 0.0)
        hsels.append(hsel)
    for g in range(NGU):
        w, _, sc, _ = UB[g] if bres else UB[g % nbu]
        for t, (p0, tp) in enumerate(tiles):
            ps = nl.ndarray((P, MOV_U), dtype=f32, buffer=nl.psum)[:tp, :GU * CU]
            for k in range(nt_h):
                nisa.nc_matmul_mx(dst=ps, stationary=xq[:, k, :] if one else xq[:, k, p0:p0 + tp],
                                  moving=w[:, k, :].view(WX4),
                                  stationary_scale=xs[:, k, :] if one else xs[:, k, p0:p0 + tp],
                                  moving_scale=sc[:, k, :])
            _select(hsels[t], ps, msks[t], g * GU, GU, CU)
        if not bres and g + nbu < NGU:
            up_f(g + nbu)
            if g + nbu == NGU - 1:
                if not DN_EARLY:
                    for g2 in range(nbd):
                        dn_f(g2)
                if mid is not None and mid_at == "last":
                    mid()
                    mid_done = True
    if mid is not None and not mid_done and mid_at != "hag":
        mid()
        mid_done = True
    hbs = []
    for t, (p0, tp) in enumerate(tiles):
        r = nl.ndarray((P, CU), dtype=bf16, buffer=nl.sbuf)[:tp]
        nisa.activation(dst=r, op=nl.relu, data=hsels[t])              # bf16 GEMM output, relu
        hb = nl.ndarray((P, CU), dtype=bf16, buffer=nl.sbuf)[:tp]
        nisa.tensor_tensor(dst=hb, data1=r, data2=r, op=nl.multiply)
        hbs.append(hb)

    # ---- 4. h over the world: rank q's columns -> partition q of every down contraction tile ----
    hsend = nl.ndarray((NP, CU), dtype=bf16, buffer=nl.private_hbm, name=n("hs"))
    for t, (p0, tp) in enumerate(tiles):
        _cp(hsend if one else hsend[p0:p0 + tp], hbs[t])
    hall = nl.ndarray((P * NP, CU), dtype=bf16, buffer=nl.private_hbm, name=n("ha"))
    all_gather_world(hall, hsend, G, n("hag"))        # one world all_gather (fixed_order.AG2: two levels)
    if mid is not None and not mid_done:   # MID "hag": the shared expert behind the h all_gather
        mid()
    hg = nl.ndarray((P, NP * CU), dtype=bf16, buffer=nl.sbuf)
    _cp(hg, hall.reshape((P, NP * CU)))
    swz = nl.ndarray((P, nt_i, NP, 4), dtype=bf16, buffer=nl.sbuf)      # [p, t, pair, s]
    nisa.tensor_copy(dst=swz, src=hg.reshape((P, NP, nt_i, 4)).permute((0, 2, 1, 3)))
    hq = nl.ndarray((P, nt_i, NP), dtype=FP8X4, buffer=nl.sbuf)
    hs = nl.ndarray((P, nt_i, NP), dtype=u8, buffer=nl.sbuf)
    for t in range(nt_i):
        nisa.quantize_mx(dst=hq[:, t, :], src=swz[:, t, :, :].reshape((P, NP * 4)), dst_scale=hs[:, t, :])

    # ---- 5. down per group of GD slots (and pair tile), each pair's slot selected ----
    osels = []
    for p0, tp in tiles:
        osel = nl.ndarray((P, CD), dtype=f32, buffer=nl.sbuf)[:tp]
        nisa.memset(osel, 0.0)
        osels.append(osel)
    for g in range(NGD):
        for ti, (p0, tp) in enumerate(tiles):
            ps = nl.ndarray((P, MOV_D), dtype=f32, buffer=nl.psum)[:tp, :GD * CD]
            hq_t = (lambda t: hq[:, t, :]) if one else (lambda t: hq[:, t, p0:p0 + tp])
            hs_t = (lambda t: hs[:, t, :]) if one else (lambda t: hs[:, t, p0:p0 + tp])
            if split:       # down K tile t of slots h GD .. of up set gu: one contiguous run of TG / DSC
                gu, h = divmod(g, GU // GD)
                c0 = h * GD * CD
                for t in range(nt_i):
                    nisa.nc_matmul_mx(dst=ps, stationary=hq_t(t),
                                      moving=TG[gu][:, nt_i + t, c0:c0 + GD * CD].view(FP8X4),
                                      stationary_scale=hs_t(t), moving_scale=DSC[gu][:, t, c0:c0 + GD * CD])
            else:
                w, _, sc, _ = DB[g] if bres else DB[g % nbd]
                for t in range(nt_i):
                    nisa.nc_matmul_mx(dst=ps, stationary=hq_t(t), moving=w[:, t, :].view(WX4),
                                      stationary_scale=hs_t(t), moving_scale=sc[:, t, :])
            _select(osels[ti], ps, msks[ti], g * GD, GD, CD)
        if not bres and g + nbd < NGD:
            dn_f(g + nbd)
    os_, sqs = [], []
    for t, (p0, tp) in enumerate(tiles):
        o = nl.ndarray((P, CD), dtype=bf16, buffer=nl.sbuf)[:tp]
        nisa.tensor_copy(dst=o, src=osels[t])
        junk = nl.ndarray((P, CD), dtype=f32, buffer=nl.sbuf)[:tp]
        sq = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:tp]
        nisa.activation(dst=junk, op=nl.square, data=o, reduce_op=nl.add, reduce_res=sq,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
        os_.append(o)
        sqs.append(sq)

    # ---- 6. full sums of squares; expert norm, route weight, sum over the row's routes ----
    ssh = nl.ndarray((NP, 1), dtype=f32, buffer=nl.private_hbm, name=n("ss"))
    for t, (p0, tp) in enumerate(tiles):
        _cp(ssh if one else ssh[p0:p0 + tp], sqs[t])
    # rank order: a pair's sum does not depend on its row; the sums come back in SBUF (no HBM store / reload)
    if one:
        sss = [ar_fixed(None, ssh, G["world"], 128, n("ssr"), G=G)]
    else:
        sss = ar_fixed_chunks(ssh, G["world"], 128, n("ssr"), tiles, G=G)
    yh = nl.ndarray((NP, CD), dtype=f32, buffer=nl.private_hbm, name=n("yw"))
    for t, (p0, tp) in enumerate(tiles):
        idc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:tp]
        nisa.tensor_scalar(dst=idc, data=idps[t], op0=nl.maximum, operand0=0.0)  # no route (-1): any row, weight 0
        idi = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:tp]
        nisa.tensor_copy(dst=idi, src=idc)
        scl = nl.ndarray((P, CD), dtype=f32, buffer=nl.sbuf)[:tp]
        nisa.dma_copy(dst=scl, src=esc.ap(pattern=[[CD, tp], [1, CD]], offset=0, vector_offset=idi, indirect_dim=0))
        rstd = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:tp]
        nisa.activation(dst=rstd, op=nl.rsqrt, data=sss[t], scale=1.0 / H, bias=eps)
        y = nl.ndarray((P, CD), dtype=bf16, buffer=nl.sbuf)[:tp]
        nisa.scalar_tensor_tensor(dst=y, data=os_[t], op0=nl.multiply, operand0=rstd, op1=nl.multiply,
                                  operand1=scl)
        yw = nl.ndarray((P, CD), dtype=f32, buffer=nl.sbuf)[:tp]
        nisa.tensor_scalar(dst=yw, data=y, op0=nl.multiply, operand0=wps[t])
        _cp(yh if one else yh[p0:p0 + tp], yw)
    ek = nl.ndarray((P, 8, CD), dtype=f32, buffer=nl.sbuf)[:B]           # row b on partition b, route k
    _cp(ek, yh.ap(pattern=[[CD, B], [B * CD, 8], [1, CD]], offset=0))
    et = nl.ndarray((P, CD), dtype=f32, buffer=nl.sbuf)[:Bp]
    nisa.memset(et, 0.0)
    nisa.tensor_tensor(dst=et[0:B], data1=ek[:, 0, :], data2=ek[:, 1, :], op=nl.add)
    for k in range(2, 8):
        nisa.tensor_tensor(dst=et[0:B], data1=et[0:B], data2=ek[:, k, :], op=nl.add)
    e_tp = nl.ndarray((Bp, CD), dtype=f32, buffer=nl.private_hbm, name=n("e"))
    _cp(e_tp, et)

    # ---- 7. own rows: rows j Tr .. to rank (d, j), then the 16 devices' column blocks ----
    ea = nl.ndarray((Bp, CD), dtype=f32, buffer=nl.private_hbm, name=n("ea"))          # [s, r, c]
    ncc.all_to_all(srcs=[_u8(e_tp)], dsts=[_u8(ea)], replica_group=G["dev"], collective_dim=0)
    eg = nl.ndarray((16 * Bp, CD), dtype=f32, buffer=nl.private_hbm, name=n("eg"))     # [d, s, r, c]
    ncc.all_gather(dsts=[_u8(eg)], srcs=[_u8(ea)], replica_group=G["head"], collective_dim=0)
    if view128:
        # straight into the layer's own-row view [128, Tr H / 128] (decode/layer.py: partition K r + k = row r,
        # columns k C ..; K = 128 / Tr, C = Tr H / 128): column s 1024 + 64 d + c of row r is eg[d, s, r, c], so
        # the K / 8 partitions of (r, s) take Tr consecutive devices' 64 columns each (8 Tr DMAs on both queues)
        K = P // Tr
        acc = nl.ndarray((P, Tr * CD), dtype=f32, buffer=nl.sbuf)
        q_ = 0
        for r_ in range(Tr):
            for s_ in range(8):
                p0 = K * r_ + s_ * (K // 8)
                nisa.dma_copy(dst=acc[p0:p0 + K // 8],
                              src=eg.ap(pattern=[[Tr * Bp * CD, 16 // Tr], [Bp * CD, Tr], [1, CD]],
                                        offset=s_ * Tr * CD + r_ * CD),
                              dge_mode=nisa.dge_mode.hwdge, engine=(nisa.engine.sync, nisa.engine.scalar)[q_ % 2])
                q_ += 1
        return acc
    acc = nl.ndarray((P, 16 * CD), dtype=f32, buffer=nl.sbuf)[:Bp]
    for r_ in range(Tr):
        nisa.dma_copy(dst=acc[8 * r_:8 * r_ + 8], src=eg.ap(pattern=[[Tr * CD, 8], [Bp * CD, 16], [1, CD]],
                                                             offset=r_ * CD))
    return acc
