"""Decode MoE block for Qwen3-VL-30B-A3B at ONE token, one TP16 rank, bf16 (QWEN3_VL_MOE_LOWC_T1=1).

Same contract and weights as moe_lowc_bf16 (RMSNorm with gamma, softmax router over E = 128, exactly top-8 with ties to
the lower id, renormalised, the 8 experts from pack_expert_weights' packed copy; out: the fp32 partial [1, H]), laid
out for one token. In moe_lowc_bf16's 1-token profile the token-major [1, H] layout runs the norm on one partition
(~1 us an op), the compaction of picked experts is a chain of ~10 small ops, the four weight DMAs issue one after the
other on Sync (~0.7 us each), and the cross-core sum moves a [64, 512] fp32 tile. Here:

  1. x is loaded as [16, 128] and transposed once: the feature-major x^T [128, 16]; its sum of squares reduces on all
     partitions and one PE matmul with a ones matrix broadcasts the total (no transposes of a broadcast row);
  2. max8 + find_index8 give the 8 expert ids in descending order; core s of nc takes positions s, s + nc, ...;
  3. per slot one register load and two DMAs: its gate/up rows (issued first, every slot) and its down rows (the 96
     used partitions only, after every gate/up), alternating the Sync and Scalar queues (QWEN3_VL_LOWC_T1_Q);
  4. slot k's 16 gate/up matmuls accumulate in PE column tile k % 4 as soon as its rows land; then h = silu(g) * u * aff
     on all slots at once, one transpose, and two 512-column down matmuls a slot (block-diagonal [96, 2] stationary:
     both H halves at once), every slot into the same rows of one PSUM bank (block b in column tile b);
  5. down: one matmul per H half (column [h; 0] or [0; h] of that stationary), half a / block b into PE column tile
     2a + b, so each half's rows start 32-aligned; LNC2: one sendrecv of the 33 rows of the half the other core stores,
     and the DMA engines add the two partials as they store (dma_compute).

Measured (scripts/moe_decode_bench.py in the qwen3-vl repo, 16 chained layers, same job): ~19 us a layer (17.7-21.0
over runs) against 25-27.5 for moe_lowc_bf16 at T = 1, output within 6.5e-8 rel-RMS of it. The remaining time: ~6 us
from the kernel's start to the expert ids (x load ~1.5, norm ~1.5, 16 router matmuls ~2.2, top-8 ~0.7), ~7 us of
expert weight DMA (2.4 MB a core at ~330 GB/s, the rate this DMA size reaches whatever the queue split: Sync only,
Sync + Scalar, gate/up in two chunks all measured the same), ~2 us of compute after the last rows land, ~2.7 us for
the sendrecv (its latency, not its size: 2 rows and 34 rows cost the same) and ~1.3 us for the store.
"""

import os
import sys

import nki
import nki.isa as nisa
import nki.collectives as ncc
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

from sglang_neuron.models.qwen3_vl_moe.moe_lowc_bf16 import FP8_DOUBLE_ROW, fp8_aff_factor, fp8_stationary_x

P = 128
TOPK = 8
CW = 32
OCH = 512
# weight DMA queue of slot k: QWEN3_VL_LOWC_T1_Q[k % len] (s = Sync, a = Scalar, p = GpSimd software DGE)
_Q = os.environ.get("QWEN3_VL_LOWC_T1_Q", "sa")
# QWEN3_VL_LOWC_T1_SPLIT=0: one DMA a slot (the whole packed row set, as moe_lowc_bf16) instead of gate/up then down
SPLIT = os.environ.get("QWEN3_VL_LOWC_T1_SPLIT", "1") == "1"
# down-row DMA queue of slot k: QWEN3_VL_LOWC_T1_QD[k % len] (default: the slot's gate/up queue, one register load)
_QD = os.environ.get("QWEN3_VL_LOWC_T1_QD", "") or _Q
# QWEN3_VL_LOWC_T1_GUS=n: each slot's gate/up rows as n column-chunk DMAs, chunk i on queue Q[(k + i) % len]
GUS = int(os.environ.get("QWEN3_VL_LOWC_T1_GUS", "1"))
# QWEN3_VL_LOWC_T1_OOB=0: weight DMAs without the out-of-range check (the ids are always in range)
OOB = os.environ.get("QWEN3_VL_LOWC_T1_OOB", "1") == "1"
# cross-core exchange (QWEN3_VL_LOWC_T1_X): q4 (default) = H half a, block b of the down output in PE column tile
# 2a + b (one matmul per half), so each half's rows start 32-aligned: one sendrecv of the 33 rows of the half the
# other core stores, and the DMA engines add the two partials as they store (dma_compute, no Vector add);
# rows = the other core's 2 rows, one sendrecv each; rows1 = both
# down blocks in column tile 0 (two PSUM banks), so that is one [1, 1024] row; full = the 34 used rows; a "gp" suffix:
# the same as sendrecvs of <= 256 columns on the GpSimd DMA (SBUF to SBUF)
XMODE = os.environ.get("QWEN3_VL_LOWC_T1_X", "q4")
# QWEN3_VL_LOWC_T1_R4=1: the router's 16 matmuls in the 4 PE column tiles (h1 % 4), the 4 partial rows summed on the PE
R4 = os.environ.get("QWEN3_VL_LOWC_T1_R4", "0") == "1"
# QWEN3_VL_LOWC_T1_R4Z=1 (default on, with R4): zero the partial-logit PSUM rows before the router matmuls
R4Z = os.environ.get("QWEN3_VL_LOWC_T1_R4Z", "1") == "1"
# QWEN3_VL_LOWC_T1_R4V=1 (default on, with R4): the R4 constants (the nudge's fp32 copy, the 0/1 column's single-row
# memsets at partitions 32, 64, 96) on Vector instead of GpSimd
R4V = os.environ.get("QWEN3_VL_LOWC_T1_R4V", "1") == "1"
# QWEN3_VL_LOWC_T1_N16=0: the norm's sum of squares from the transposed x (else from the loaded [16, 128] x, beside the
# transpose)
N16 = os.environ.get("QWEN3_VL_LOWC_T1_N16", "1") == "1"
# QWEN3_VL_LOWC_T1_LGP=1: max8 / find_index8 read the router logits in PSUM (no SBUF copy)
LGP = os.environ.get("QWEN3_VL_LOWC_T1_LGP", "0") == "1"
# QWEN3_VL_MOE_T1_OUT_BF16=1 (LNC2, q4 exchange): each core sums its H half's two partials on Vector into x's dtype
# (bf16: the same round as the graph's convert) and stores that, so the decode graph has no fp32 -> bf16 convert
# between the kernel and the all-reduce (a GpSimd DMA and one more core barrier, ~2.6 us a layer in the 1-stream
# profile)
OUT16 = os.environ.get("QWEN3_VL_MOE_T1_OUT_BF16", "0") == "1"
# QWEN3_VL_MOE_T1_TAIL (with OUT_BF16): the tail after the exchange. "" (default) = one Vector add and one Sync store
# per row of this core's half, one after the other; "1" = one Vector add over the 33 partitions that span both rows
# (Vector's cost is the free size, not the partition count; the rows in between are never stored) and the two stores
# on the Sync and Scalar queues; "split" = the two adds on Vector and GpSimd at once, stores on Sync and Scalar
TAIL = os.environ.get("QWEN3_VL_MOE_T1_TAIL", "")
# QWEN3_VL_MOE_T1_NOX=1 (LNC2, q4, OUT_BF16): no cross-core exchange; each core stores its own bf16 partial of the
# whole [1, H] as row s of a [2, H] output, and the graph's all-reduce (8 KB instead of 4, latency-bound) sums the
# 32 partials, the two rows added after it (the sendrecv is ~2.7 us of latency a layer)
NOX = os.environ.get("QWEN3_VL_MOE_T1_NOX", "0") == "1"


def nox_enabled() -> bool:
    return NOX


def resid_enabled() -> bool:
    """QWEN3_VL_MOE_T1_RESID=1: the kernel takes the residual stream and the all-reduced attention output and adds them
    itself (bf16 round of the fp32 sum, as the graph's add), returning that sum too for the layer's second residual add,
    so the decode graph has no add (a DMA and a core barrier) between the attention all-reduce and this kernel."""
    return os.environ.get("QWEN3_VL_MOE_T1_RESID", "0") == "1"


def ar_enabled() -> bool:
    """QWEN3_VL_MOE_T1_AR=1 (LNC2, q4 exchange, OUT_BF16): the kernel also does the block's all-reduce over the TP
    group (each core its H half, nki.collectives on private HBM) and the residual add after it, returning the layer's
    output, so the decode graph has no all-reduce of its own after the MoE block (attention's stays in the graph)."""
    return os.environ.get("QWEN3_VL_MOE_T1_AR", "0") == "1"


def _wdma(dst, src, q):
    kw = dict(oob_mode=nisa.oob_mode.skip) if OOB else {}
    if q == "p":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge, **kw)
    else:
        eng = nisa.engine.sync if q == "s" else nisa.engine.scalar
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=eng, **kw)


@nki.jit
def moe_lowc_t1(x, gamma, router_w, w_all, eps=1e-6, h=None, ar_mesh=None, fp8_gu_scale=None, fp8_dn_scale=None,
                fp8_col_scale=None, fp8_down_bf16=False):
    """x [1, H] bf16 (pre-norm), gamma [1, H], router_w [H, E] bf16, w_all [E, 128, H / 128 * 2I + H / 2] bf16
    (pack_expert_weights), or float8_e4m3fn with its two scales (as moe_lowc_bf16; QWEN3_VL_MOE_LOWC_FP8_DOUBLE_ROW
    also runs gate/up in the fp8 double-row mode), or with per-column scales fp8_col_scale [E, 2, 2I] (one more DMA a
    slot: its row onto the slot's two PSUM rows), or with fp8_down_bf16 quantize_packed_gu_fp8's fp8 gate/up and bf16
    down bytes (moe_lowc_bf16). Returns the fp32 partial [1, H] (x's dtype with
    QWEN3_VL_MOE_T1_OUT_BF16=1 at LNC2). With
    ``h`` [1, H] (resid_enabled): the block's input is x + h, and the kernel returns (partial, x + h). With ``ar_mesh``
    (ar_enabled; every TP group's ranks as a tuple of tuples, since a ReplicaGroup cannot cross into the trace): the
    layer's output, x (+ h) + the block output all-reduced over the group, in x's dtype."""
    T, H = x.shape
    E = router_w.shape[1]
    H1 = H // P
    MIX = fp8_down_bf16  # fp8 gate/up, the down rows' bf16 bytes (H bytes a row)
    GU = w_all.shape[2] - (H if MIX else H // 2)
    W = GU // H1
    I = W // 2
    WC = GU + (H if MIX else H // 2)
    kernel_assert(T == 1 and E == P and H == 4 * OCH and W <= P and GU == H1 * W, "need T == 1, E == 128, H == 2048")
    _, nc, s = get_verified_program_sharding_info("moe_lowc_t1", (0, 1))
    AR = ar_mesh is not None
    kernel_assert(not AR or (nc == 2 and OUT16 and XMODE == "q4"), "the in-kernel all-reduce needs LNC2, q4, OUT_BF16")
    NSL = TOPK // nc  # slots of this core
    NJ = -(-NSL // 4)  # slot columns per PE column tile
    FP8 = fp8_gu_scale is not None  # one constant scale per layer and region
    COL = fp8_col_scale is not None  # per-column scales
    DR = (FP8 or COL) and FP8_DOUBLE_ROW
    if FP8 or COL:
        kernel_assert(not (FP8 and COL), "fp8 experts take constant or per-column scales, not both")
        kernel_assert(not MIX or (FP8 and GU % 2 == 0), "bf16 down rows need the constant gate/up scale")
        kernel_assert(not FP8 or fp8_dn_scale is not None, "fp8 experts need both scales")
        kernel_assert(not DR or H1 % 2 == 0, "fp8 double-row gate/up pairs the H tiles")
        print(f"MOE_LOWC_T1 trace: fp8=1 scale={'col' if COL else 'layer'} down_bf16={int(MIX)} double_row={int(DR)} "
              f"gu_scale={fp8_gu_scale} dn_scale={fp8_dn_scale}", file=sys.stderr, flush=True)

    # loads: x and gamma as [16, 128] rows (h = h1 * 128 + p after the transpose), the router weights
    x16 = nl.ndarray((H1, P), dtype=x.dtype, buffer=nl.sbuf)
    xo = None
    if h is None:
        nisa.dma_copy(dst=x16, src=x.reshape((H1, P)), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    else:
        # the residual add: both operands at once on the two hardware queues, summed on Vector, the sum stored for
        # the layer's second residual add (each core its 8 rows), off the critical path
        xr16 = nl.ndarray((H1, P), dtype=x.dtype, buffer=nl.sbuf)
        h16 = nl.ndarray((H1, P), dtype=h.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xr16, src=x.reshape((H1, P)), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        if h.shape[0] == 2:
            # h [2, H]: the two per-core rows of an all-reduced attention output (QWEN3_VL_MOE_ATTN_HEADSPLIT), added
            # here (bf16 round of their sum, as the graph's add) instead of in the graph
            h16b = nl.ndarray((H1, P), dtype=h.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=h16b, src=h.reshape((2 * H1, P))[0:H1, :], dge_mode=nisa.dge_mode.hwdge,
                          engine=nisa.engine.scalar)
            nisa.dma_copy(dst=h16, src=h.reshape((2 * H1, P))[H1 : 2 * H1, :], dge_mode=nisa.dge_mode.hwdge,
                          engine=nisa.engine.sync)
            nisa.tensor_tensor(dst=h16, data1=h16b, data2=h16, op=nl.add)
        else:
            nisa.dma_copy(dst=h16, src=h.reshape((H1, P)), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
        nisa.tensor_tensor(dst=x16, data1=xr16, data2=h16, op=nl.add)
        xo = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
    g16 = nl.ndarray((H1, P), dtype=gamma.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=g16, src=gamma.reshape((H1, P)), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    rw = nl.ndarray((P, H1, E), dtype=router_w.dtype, buffer=nl.sbuf)  # rw[p, h1] = router_w[h1 * 128 + p]
    nisa.dma_copy(dst=rw, src=router_w.ap(pattern=[[E, P], [P * E, H1], [1, E]], offset=0),
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    if AR:
        xo = None  # the layer's output replaces x + h
    if xo is not None:
        hr = H1 // nc  # issued behind the gamma and router loads
        nisa.dma_copy(dst=xo.reshape((H1, P))[s * hr : (s + 1) * hr, :], src=x16[s * hr : (s + 1) * hr, :],
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)

    # constants (no inputs)
    ones = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(ones, 1.0, engine=nisa.engine.gpsimd)
    i_e = nl.ndarray((1, E), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(i_e, pattern=[[1, E]], offset=0, channel_multiplier=0)
    nud = nl.ndarray((1, E), dtype=nl.bfloat16, buffer=nl.sbuf)  # -e * 2^-22: ties go to the lower id
    nisa.tensor_scalar(dst=nud, data=i_e, op0=nl.multiply, operand0=-(2.0**-22), engine=nisa.engine.gpsimd)
    if R4:
        nudf = nl.ndarray((1, E), dtype=nl.float32, buffer=nl.sbuf)  # the nudge as the PE path rounds it (bf16)
        r4e = nisa.engine.vector if R4V else nisa.engine.gpsimd
        nisa.tensor_copy(dst=nudf, src=nud, engine=r4e)
        sel4 = nl.ndarray((3 * CW + 1, 1), dtype=nl.float32, buffer=nl.sbuf)  # 1 on rows 0, 32, 64, 96
        nisa.memset(sel4, 0.0, engine=r4e)
        for c in range(4):
            nisa.memset(sel4[CW * c : CW * c + 1], 1.0, engine=r4e)
    one1 = nl.ndarray((1, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(one1, 1.0, engine=nisa.engine.gpsimd)
    onef = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(onef, 1.0, engine=nisa.engine.gpsimd)
    # slot affinity rows: arow[a][0, j, 32c + a] = slot 4j + c's affinity, zero elsewhere
    arow = [nl.ndarray((1, NJ, P), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]
    for a in range(2):
        nisa.memset(arow[a], 0.0, engine=nisa.engine.gpsimd)
    ONE = XMODE.startswith("rows1")
    Q4 = XMODE == "q4"
    acc = nl.ndarray((P, 2 if ONE else 1, OCH), dtype=nl.float32, buffer=nl.psum)  # [row, bank, column]
    nisa.memset(acc, 0.0, engine=nisa.engine.vector)

    # norm: x^T [128, 16] (exact bf16 transpose), sum of squares per partition, total broadcast by the PE
    tpx = nl.ndarray((P, H1), dtype=x.dtype, buffer=nl.psum)
    ps_t = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
    if N16:
        # sum of squares of the loaded rows (16 partitions) while the PE transposes x; the ones matmul sums the 16
        sq = nl.ndarray((H1, P), dtype=nl.float32, buffer=nl.sbuf)
        ss = nl.ndarray((H1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=sq, data=x16, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=x16,
                                  reduce_op=nl.add, reduce_res=ss)
        nisa.nc_transpose(dst=tpx, data=x16)
        nisa.nc_matmul(ps_t, ones[0:H1, :], ss)
        xs = tpx
    else:
        nisa.nc_transpose(dst=tpx, data=x16)
        xs = nl.ndarray((P, H1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xs, src=tpx, engine=nisa.engine.vector)
        sq = nl.ndarray((P, H1), dtype=nl.float32, buffer=nl.sbuf)
        ss = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=sq, data=xs, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=xs,
                                  reduce_op=nl.add, reduce_res=ss)
        nisa.nc_matmul(ps_t, ones, ss)
    # gamma's transpose after the norm's matmul in PE order (its load may land later than x's)
    tpg = nl.ndarray((P, H1), dtype=gamma.dtype, buffer=nl.psum)
    nisa.nc_transpose(dst=tpg, data=g16)
    gT = nl.ndarray((P, H1), dtype=gamma.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gT, src=tpg, engine=nisa.engine.vector)
    rstd = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    if N16:
        nisa.activation(dst=rstd, op=nl.rsqrt, data=ps_t, scale=1.0 / H, bias=float(eps))
    else:
        nisa.tensor_scalar(dst=rstd, data=ps_t, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=float(eps),
                           engine=nisa.engine.vector)
        nisa.activation(dst=rstd, op=nl.rsqrt, data=rstd)
    # bf16((x * rstd) * gamma), the token twice (the two columns of the block-diagonal down stationary)
    xn = nl.ndarray((P, H1, 2), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=xn, data=xs.ap(pattern=[[H1, P], [1, H1], [0, 2]], offset=0), op0=nl.multiply,
                              operand0=rstd, op1=nl.multiply,
                              operand1=gT.ap(pattern=[[H1, P], [1, H1], [0, 2]], offset=0))

    # router logits (+ the tie nudge), top-8 values and ids
    lg = nl.ndarray((1, E), dtype=nl.float32, buffer=nl.sbuf)
    if R4:
        # h1 % 4 picks the column tile: partial logits on rows 0, 32, 64, 96; one fp32 matmul with a 0/1 column
        # sums them; the nudge is added after
        ps_l4 = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.psum)
        # the copy below reads rows 0..96; only 0, 32, 64, 96 get matmul output, and stale PSUM there (NaN or
        # Inf times sel4's 0) would poison the logits, the top-8 ids and so the expert DMA addresses
        if R4Z:
            nisa.memset(ps_l4[0 : 3 * CW + 1], 0.0, engine=nisa.engine.vector)
        for h1 in range(H1):
            c = h1 % 4
            nisa.nc_matmul(ps_l4[CW * c : CW * c + 1], xn[:, h1, 0:1], rw[:, h1, :], tile_position=(0, CW * c),
                           tile_size=(P, CW), accumulate=(h1 >= 4))
        l4 = nl.ndarray((3 * CW + 1, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=l4, src=ps_l4[0 : 3 * CW + 1], engine=nisa.engine.vector)
        ps_lg = nl.ndarray((1, E), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps_lg, sel4, l4)
        nisa.tensor_tensor(dst=lg, data1=ps_lg, data2=nudf, op=nl.add)
    else:
        ps_lg = nl.ndarray((1, E), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps_lg, one1, nud, accumulate=False)
        for h1 in range(H1):
            nisa.nc_matmul(ps_lg, xn[:, h1, 0:1], rw[:, h1, :], accumulate=True)
        if LGP:
            lg = ps_lg
        else:
            nisa.tensor_copy(dst=lg, src=ps_lg, engine=nisa.engine.vector)
    top8 = nl.ndarray((1, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=lg)
    idx8 = nl.ndarray((1, 8), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.nc_find_index8(dst=idx8, data=lg, vals=top8)

    # weight DMAs: slot k = position s + nc * k; gate/up rows of every slot first, then the down rows
    wgu = nl.ndarray((P, NSL, GU if SPLIT else WC), dtype=w_all.dtype, buffer=nl.sbuf)
    wdn = nl.ndarray((W, NSL, H if MIX else H // 2), dtype=w_all.dtype, buffer=nl.sbuf) if SPLIT else None
    regs = []
    for k in range(NSL):
        r = nisa.register_alloc()
        nisa.register_load(r, idx8[0:1, s + nc * k : s + nc * k + 1])
        regs.append(r)
        src = w_all.select(dim=0, index=r)
        if SPLIT and GUS > 1:
            cw = GU // GUS
            for i in range(GUS):
                _wdma(wgu[:, k, i * cw : (i + 1) * cw], src[:, i * cw : (i + 1) * cw], _Q[(k + i) % len(_Q)])
            continue
        _wdma(wgu[:, k, :], src[:, 0:GU] if SPLIT else src, _Q[k % len(_Q)])
    if COL:
        # slot k's scale row (both copies) onto rows 32c, 32c + 1 of its slot column, on its gate/up queue
        SS = nl.ndarray((P, NJ * W), dtype=fp8_col_scale.dtype, buffer=nl.sbuf)
        nisa.memset(SS, 0.0, engine=nisa.engine.gpsimd)
        for k in range(NSL):
            c, j = k % 4, k // 4
            _wdma(SS[CW * c : CW * c + 2, j * W : (j + 1) * W], fp8_col_scale.select(dim=0, index=regs[k]),
                  _Q[k % len(_Q)])
    if SPLIT:
        for k in range(NSL):
            q = _QD[k % len(_QD)]
            r = regs[k]
            if q != _Q[k % len(_Q)]:  # another engine's register
                r = nisa.register_alloc()
                nisa.register_load(r, idx8[0:1, s + nc * k : s + nc * k + 1])
            _wdma(wdn[:, k, :], w_all.select(dim=0, index=r)[0:W, GU:WC], q)

    def dn(k, b):
        if MIX:  # the bf16 down bytes viewed as bf16
            if SPLIT:
                return wdn.view(nl.bfloat16)[:, k, b * OCH : (b + 1) * OCH]
            return wgu.view(nl.bfloat16)[0:W, k, GU // 2 + b * OCH : GU // 2 + (b + 1) * OCH]
        if SPLIT:
            return wdn[:, k, b * OCH : (b + 1) * OCH]
        return wgu[0:W, k, GU + b * OCH : GU + (b + 1) * OCH]

    # affinities: exp(top8 - max) renormalised, slot k's on rows 32 (k % 4) + a of column block k // 4
    nmx = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nmx, data=top8[:, 0:1], op0=nl.multiply, operand0=-1.0)
    ex = nl.ndarray((1, 8), dtype=nl.float32, buffer=nl.sbuf)
    ksum = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=ex, op=nl.exp, data=top8, bias=nmx, reduce_op=nl.add, reduce_res=ksum)
    rk = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rk, data=ksum)
    aff = nl.ndarray((1, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=aff, data=ex, op0=nl.multiply, operand0=rk)
    # row of H half a: a (the exchange sends rows [32b, 32b + 2): 1-partition accesses must start 32-aligned)
    XR = nc == 2 and XMODE.startswith("rows")
    ro = [0, 1]
    for a in range(2):
        for j in range(NJ):
            nk = min(4, NSL - 4 * j)
            nisa.tensor_copy(dst=arow[a].ap(pattern=[[NJ * P, 1], [CW, nk]], offset=j * P + ro[a]),
                             src=aff.ap(pattern=[[8, 1], [nc, nk]], offset=s + nc * 4 * j))
    ps_a = nl.ndarray((P, NJ, 2), dtype=nl.float32, buffer=nl.psum)  # [32c + ro[a], j, a] = slot aff
    for a in range(2):
        for j in range(NJ):
            nisa.nc_matmul(ps_a[:, j, a : a + 1], arow[a][:, j, :], onef)
    affs = nl.ndarray((P, NJ, 2), dtype=nl.float32, buffer=nl.sbuf)
    if FP8:
        # the weights' scales ride on the affinities (fp8_aff_factor; the silu takes the gate's)
        nisa.tensor_scalar(dst=affs, data=ps_a, op0=nl.multiply,
                           operand0=fp8_aff_factor(fp8_gu_scale, fp8_dn_scale, False), engine=nisa.engine.vector)
    else:
        nisa.tensor_copy(dst=affs, src=ps_a, engine=nisa.engine.vector)

    # gate/up: slot k in column tile k % 4, columns (k // 4) * W; each slot's 16 matmuls together (it lands whole)
    ps_g = nl.ndarray((P, NJ * W), dtype=nl.float32, buffer=nl.psum)
    if DR:
        # fp8 double-row: H tiles 2i, 2i + 1 a matmul, no column tiling (moe_lowc_bf16's zero-padded stationaries:
        # slot k lands on partitions 32c, 32c + 1 and adds zeros to the other slots' rows)
        xq = fp8_stationary_x(xn, H1, 2, w_all.dtype)
        GW = wgu.shape[2]
    for k in range(NSL if DR else 0):
        c, j = k % 4, k // 4
        for i in range(H1 // 2):
            nisa.nc_matmul(ps_g[:, j * W : (j + 1) * W], xq[:, c, 2 * i : 2 * i + 2, :],
                           wgu.ap(pattern=[[NSL * GW, P], [W, 2], [1, W]], offset=k * GW + 2 * i * W),
                           perf_mode=nisa.matmul_perf_mode.double_row, accumulate=(i > 0 or c > 0))
    for k in range(0 if DR else NSL):
        c, j = k % 4, k // 4
        for h1 in range(H1):
            nisa.nc_matmul(ps_g[CW * c : CW * c + 2, j * W : (j + 1) * W], xn[:, h1, :], wgu[:, k, h1 * W : (h1 + 1) * W],
                           tile_position=(0, CW * c), tile_size=(P, CW), accumulate=(h1 > 0))
    # h2[32c + a, j, a * I : (a + 1) * I] = silu(g) * u * aff (rows 32c and 32c + 1 hold the token), else 0
    sg = nl.ndarray((P, NJ, I), dtype=nl.float32, buffer=nl.sbuf)
    gate = ps_g.ap(pattern=[[NJ * W, P], [W, NJ], [1, I]], offset=0)
    if COL:
        gs = nl.ndarray((P, NJ, I), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gs, data1=gate, data2=SS.ap(pattern=[[NJ * W, P], [W, NJ], [1, I]], offset=0),
                           op=nl.multiply)
        gate = gs
    nisa.activation(dst=sg, op=nl.silu, data=gate, **({"scale": fp8_gu_scale} if FP8 else {}))
    nisa.tensor_tensor(dst=sg, data1=sg, data2=ps_g.ap(pattern=[[NJ * W, P], [W, NJ], [1, I]], offset=I),
                       op=nl.multiply)
    if COL:  # the up column scale times the down row scale
        nisa.tensor_tensor(dst=sg, data1=sg, data2=SS.ap(pattern=[[NJ * W, P], [W, NJ], [1, I]], offset=I),
                           op=nl.multiply)
    h2 = nl.ndarray((P, NJ, W), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h2.ap(pattern=[[NJ * W, P], [W, NJ], [I, 2], [1, I]], offset=0),
                       data1=sg.ap(pattern=[[NJ * I, P], [I, NJ], [0, 2], [1, I]], offset=0),
                       data2=affs.ap(pattern=[[2 * NJ, P], [2, NJ], [1, 2], [0, I]], offset=0), op=nl.multiply)
    pt = nl.ndarray((W, NJ, P), dtype=nl.bfloat16, buffer=nl.psum)
    for j in range(NJ):
        nisa.nc_transpose(dst=pt[:, j, :], data=h2[:, j, :])
    hT = nl.ndarray((W, NJ, P), dtype=nl.bfloat16, buffer=nl.sbuf)  # hT[r, j, 32c + a]
    nisa.tensor_copy(dst=hT, src=pt)
    # down: block b of both H halves in column tile b, rows 32b + a (a = the H half), every slot accumulating
    for k in range(NSL):
        c, j = k % 4, k // 4
        for b in range(2):
            if Q4:
                for a in range(2):  # stationary column [h; 0] / [0; h]: H half a only, into row 32 (2a + b)
                    q = 2 * a + b
                    nisa.nc_matmul(acc[CW * q : CW * q + 1, 0, :], hT[:, j, CW * c + a : CW * c + a + 1], dn(k, b),
                                   tile_position=(0, CW * q), tile_size=(P, CW), accumulate=True)
                continue
            q, bank = (0, b) if ONE else (b, 0)
            nisa.nc_matmul(acc[CW * q : CW * q + 2, bank, :], hT[:, j, CW * c : CW * c + 2], dn(k, b),
                           tile_position=(0, CW * q), tile_size=(P, CW), accumulate=True)

    O16 = OUT16 and nc == 2 and Q4
    if NOX and O16 and ar_mesh is None:
        # [2, H]: row s = this core's partial; block q = 2a + b of the down output sits on PSUM row 32q
        out = nl.ndarray((2, H), dtype=x.dtype, buffer=nl.shared_hbm)
        ysb = nl.ndarray((3 * CW + 1, OCH), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ysb, src=acc[0 : 3 * CW + 1, 0, :], engine=nisa.engine.vector)
        qs = (nisa.engine.sync, nisa.engine.scalar)
        for q in range(4):
            nisa.dma_copy(dst=out[s : s + 1, q * OCH : (q + 1) * OCH], src=ysb[CW * q : CW * q + 1, :],
                          dge_mode=nisa.dge_mode.hwdge, engine=qs[q % 2])
        return out if xo is None else (out, xo)
    out = nl.ndarray((T, H), dtype=x.dtype if O16 else nl.float32, buffer=nl.shared_hbm)
    # SBUF copy: [row, column] with row 32b + ro[a], column j: H column (2a + b) * 512 + j; rows1: row ro[a], column
    # 512b + j
    R, NB = (2, 2) if ONE else ((3 * CW + 1) if Q4 else (CW + 2), 1)
    accs = nl.ndarray((R, NB * OCH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=accs, src=acc.ap(pattern=[[NB * OCH, R], [1, NB * OCH]], offset=0),
                     engine=nisa.engine.vector)

    def rows(a):  # (SBUF row, first column, H column, width) of H half a
        if Q4:
            return [(CW * (2 * a + b), 0, (2 * a + b) * OCH, OCH) for b in range(2)]
        if ONE:
            return [(ro[a], 0, a * 2 * OCH, 2 * OCH)]
        return [(CW * b + ro[a], 0, (2 * a + b) * OCH, OCH) for b in range(2)]

    def store(a):
        for r, c0, h0, wd in rows(a):
            nisa.dma_copy(dst=out[:, h0 : h0 + wd], src=accs[r : r + 1, c0 : c0 + wd], dge_mode=nisa.dge_mode.hwdge,
                          engine=nisa.engine.sync)

    if nc == 1:
        store(0)
        store(1)
        return out if xo is None else (out, xo)
    recv = nl.ndarray((R, NB * OCH), dtype=nl.float32, buffer=nl.sbuf)
    if Q4:
        # send the 33 rows of the other core's half, receive this core's half's rows from it; store mine + theirs
        h0 = 2 * CW * (1 - s)
        h1_ = 2 * CW * s
        if AR:
            # every row both ways: each core sums the whole [1, H] (the collective's source is one shared tensor)
            nisa.sendrecv(src=accs, dst=recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
        else:
            nisa.sendrecv(src=accs[h0 : h0 + CW + 1], dst=recv[h1_ : h1_ + CW + 1], send_to_rank=1 - s,
                          recv_from_rank=1 - s, pipe_id=0)
        if O16:
            ysb = nl.ndarray((R, OCH), dtype=out.dtype, buffer=nl.sbuf)
            if AR:
                return _ar_tail(out, x16, ysb, accs, recv, rows(0) + rows(1), s, ar_mesh)
            if TAIL in ("1", "split"):
                rs_ = rows(s)
                qs = (nisa.engine.sync, nisa.engine.scalar)
                if TAIL == "1":
                    r0, r1 = rs_[0][0], rs_[-1][0] + 1
                    nisa.tensor_tensor(dst=ysb[r0:r1, 0:OCH], data1=accs[r0:r1, 0:OCH], data2=recv[r0:r1, 0:OCH],
                                       op=nl.add)
                else:
                    for i, (r, c0, hc, wd) in enumerate(rs_):
                        nisa.tensor_tensor(dst=ysb[r : r + 1, 0:wd], data1=accs[r : r + 1, c0 : c0 + wd],
                                           data2=recv[r : r + 1, c0 : c0 + wd], op=nl.add,
                                           engine=nisa.engine.vector if i == 0 else nisa.engine.gpsimd)
                for i, (r, c0, hc, wd) in enumerate(rs_):
                    nisa.dma_copy(dst=out[:, hc : hc + wd], src=ysb[r : r + 1, 0:wd], dge_mode=nisa.dge_mode.hwdge,
                                  engine=qs[i % 2])
                return out if xo is None else (out, xo)
            for r, c0, hc, wd in rows(s):
                nisa.tensor_tensor(dst=ysb[r : r + 1, 0:wd], data1=accs[r : r + 1, c0 : c0 + wd],
                                   data2=recv[r : r + 1, c0 : c0 + wd], op=nl.add)
                nisa.dma_copy(dst=out[:, hc : hc + wd], src=ysb[r : r + 1, 0:wd], dge_mode=nisa.dge_mode.hwdge,
                              engine=nisa.engine.sync)
            return out if xo is None else (out, xo)
        for r, c0, hc, wd in rows(s):
            nisa.dma_compute(dst=out[:, hc : hc + wd], srcs=[accs[r : r + 1, c0 : c0 + wd], recv[r : r + 1, c0 : c0 + wd]],
                             scales=[1.0, 1.0], reduce_op=nl.add)
        return out if xo is None else (out, xo)
    gp = XMODE.endswith("gp")
    if XR:
        # both rows of every block: the other core's half sits in the same row there
        pieces = [(r - ro[s], r - ro[s], c0, wd) for r, c0, _, wd in rows(s)]
    else:
        pieces = [(None, None, 0, NB * OCH)]
    kw = dict(dma_engine=nisa.dma_engine.gpsimd_dma) if gp else {}
    pipe = 0
    for rs, rd, c0, wd in pieces:
        step = 256 if gp else wd
        for cc in range(c0, c0 + wd, step):
            if rs is None:
                src, dst = accs[:, cc : cc + step], recv[:, cc : cc + step]
            else:
                src, dst = accs[rs : rs + 2, cc : cc + step], recv[rd : rd + 2, cc : cc + step]
            nisa.sendrecv(src=src, dst=dst, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=pipe, **kw)
            pipe += 1
    nisa.tensor_tensor(dst=accs, data1=accs, data2=recv, op=nl.add)
    store(s)
    return out if xo is None else (out, xo)


def _ar_tail(out, x16, ysb, accs, recv, all_rows, s, ar_mesh):
    """The block output summed over the two cores (bf16, the whole [1, H] on each core: both write the same values),
    all-reduced over the TP group from one shared HBM tensor (as nkilib's LNC2 kernels: a collective on private HBM
    runs on the first core only, the second core's result stays unwritten), plus the residual (x16's rows of this
    core's half), stored to out."""
    H1 = x16.shape[0]
    NR = H1 // 2  # rows of [16, 128] in this core's half
    H = H1 * P
    src = nl.ndarray((1, H), dtype=out.dtype, buffer=nl.shared_hbm, name="t1ar_src")
    qs = (nisa.engine.sync, nisa.engine.scalar)
    for i, (r, c0, hc, wd) in enumerate(all_rows):
        nisa.tensor_tensor(dst=ysb[r : r + 1, 0:wd], data1=accs[r : r + 1, c0 : c0 + wd],
                           data2=recv[r : r + 1, c0 : c0 + wd], op=nl.add)
        nisa.dma_copy(dst=src[:, hc : hc + wd], src=ysb[r : r + 1, 0:wd], dge_mode=nisa.dge_mode.hwdge,
                      engine=qs[i % 2])
    cells = []
    for cell in ar_mesh:  # the tracer takes no list comprehension
        c = []
        for r in cell:
            c.append(r)
        cells.append(c)
    red = nl.ndarray((1, H), dtype=out.dtype, buffer=nl.shared_hbm, name="t1ar_dst")
    ncc.all_reduce(srcs=[src], dsts=[red], op=nl.add, replica_group=ncc.ReplicaGroup(cells))
    # the add runs on all 16 partitions (an 8-partition access must start 32-aligned; core 1's rows start at 8): the
    # sum lands in this half's rows, the other rows (zeros + x) are never stored
    rsb = nl.ndarray((H1, P), dtype=out.dtype, buffer=nl.sbuf)
    nisa.memset(rsb, 0.0, engine=nisa.engine.gpsimd)
    nisa.dma_copy(dst=rsb[s * NR : (s + 1) * NR, :], src=red.reshape((H1, P))[s * NR : (s + 1) * NR, :],
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    ysum = nl.ndarray((H1, P), dtype=out.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ysum, data1=x16, data2=rsb, op=nl.add)
    nisa.dma_copy(dst=out.reshape((H1, P))[s * NR : (s + 1) * NR, :], src=ysum[s * NR : (s + 1) * NR, :],
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    return out
