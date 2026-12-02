# SPDX-License-Identifier: Apache-2.0
"""Per-expert routing lists for the Ergo device MoE (NKI, LNC1).

route_lists and its helpers are Qwen3.5's (sglang_neuron/models/qwen35/kernels/giga/moe_prefill.py, validated on
hardware there) with Ergo's meta row [w_0..w_7 | id_0..id_7] fp32 (TOPK 8); _count_reg is moe_lowc's. From the gathered
meta of all T rows and the global ids of a device's experts, list j holds the rows routed to expert j in row order,
with exact runtime counts."""
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert

P = 128
TOPK = 8
NMETA = 2 * TOPK
OC = 512
_SCAN_CHUNK = 128
_GATHER_DGE = "swdge"  # indirect (vector-offset) DMAs only support SWDGE


def _dma_indirect(dst, src):
    if _GATHER_DGE.startswith("hwdge"):
        eng = nisa.engine.scalar if _GATHER_DGE.endswith("act") else nisa.engine.sync
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=eng)
    else:
        nisa.dma_copy(dst=dst, src=src, dge_mode=getattr(nisa.dge_mode, _GATHER_DGE))


def _gather(dst, src_hbm, idx, n, W=None):
    """dst[j, :] = src_hbm[idx[j], 0:W] for j < n (idx int32 [n, 1] SBUF; W defaults to the row length)."""
    RS = src_hbm.shape[1]
    W = RS if W is None else W
    _dma_indirect(dst, src_hbm.ap(pattern=[[RS, n], [1, W]], offset=0, vector_offset=idx, indirect_dim=0))


def _zero_hbm(dst2d, dtype):
    """Zero an HBM [R, W] tensor (R a multiple of 128 or <= 128) with DMAs from one zero tile."""
    R, W = dst2d.shape
    for c0 in range(0, W, 4096):
        cw = min(4096, W - c0)
        z = nl.ndarray((P, cw), dtype=dtype, buffer=nl.sbuf)
        nisa.memset(z, 0.0)
        for r0 in range(0, R, P):
            n = min(P, R - r0)
            nisa.dma_copy(dst=dst2d[r0 : r0 + n, c0 : c0 + cw], src=z[:n])



def route_lists(mg, gid_bc, L2d, CAPL):
    """Per-local-expert token lists from the gathered routing meta.

    mg: HBM fp32 [T, 16] gathered meta (T % 128 == 0). gid_bc: fp32 [128, E_L] SBUF, global expert id of local
    expert j on every partition. L2d: HBM fp32 [E_L * CAPL, 1] (zeroed), list j occupies elements
    j*CAPL .. j*CAPL + CAPL - 1; CAPL >= T + 128. Returns cnt fp32 [128, E_L] (n_j on every partition).

    Batched over blocks (the per-block chain of ~25 small PE -> DVE -> DMA ops was the cost, not the volume):
    everything but the window DMAs runs for GB = 128 // E_L blocks at a time with (block, expert) on the
    partitions. Same windows, same DMAs in the same order as the per-block version (QWEN35_MOEP_LISTS=old),
    so L2d is bit-identical (incl. the stale window tails).
    """
    T = mg.shape[0]
    E_L = gid_bc.shape[1]
    nb = T // P
    kernel_assert(T % P == 0, f"gathered rows must be a multiple of 128, got {T}")
    kernel_assert(CAPL >= T + P, "list capacity must cover T + 128")
    kernel_assert(E_L <= 32, "at most 32 local experts")
    NE = nb * E_L  # (block, expert) pairs; block-major layouts everywhere below
    GB = P // E_L  # blocks per group: a group's (block, expert) rows fill <= 128 partitions
    NG = (nb + GB - 1) // GB
    EGm = 4 if E_L % 4 == 0 else (2 if E_L % 2 == 0 else 1)  # experts per window matmul (EGm * 128 columns)
    OB = max(1, min(GB, 4096 // (E_L * P)))  # blocks per one-hot op (<= 8 KB bf16 per partition)

    # ---- constants ----
    iu = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(iu, pattern=[[1, P]], offset=0, channel_multiplier=-1)  # column - partition
    upper = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)  # upper[k, t] = k < t
    nisa.tensor_scalar(dst=upper, data=iu, op0=nl.greater, operand0=0)
    ident = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ident, data=iu, op0=nl.equal, operand0=0)
    ones = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(ones, 1.0)
    isl = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(isl, pattern=[[1, P]], offset=0, channel_multiplier=0)
    iota_s = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)  # iota_s[t, s] = s
    nisa.tensor_copy(dst=iota_s, src=isl)
    ip = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(ip, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    # shifted stationary: wsh[:, P-1-k : P-1-k+R] holds the row index t (exact in bf16) in columns k..k+EGm-1
    wsh = nl.ndarray((P, 2 * P + EGm), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(wsh, 0.0)
    for i in range(EGm):
        nisa.tensor_copy(dst=wsh[:, P - 1 + i : P + i], src=ip)
    # row p = bi*E_L + j of group g: boff[p, g] = 128 (g*GB + bi)
    iq = nl.ndarray((P, GB), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(iq, pattern=[[-E_L, GB]], offset=0, channel_multiplier=1)  # p - E_L*q
    geq = nl.ndarray((P, GB), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=geq, data=iq, op0=nl.greater_equal, operand0=0)
    bi1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)  # sum_q (p >= E_L*q) = bi + 1 -> 128 bi
    nisa.tensor_reduce(dst=bi1, op=nl.add, data=geq, axis=1)
    nisa.tensor_scalar(dst=bi1, data=bi1, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=float(P))
    ig = nl.ndarray((P, NG), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(ig, pattern=[[GB * P, NG]], offset=0, channel_multiplier=0)
    boff = nl.ndarray((P, NG), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=boff, src=ig)
    nisa.tensor_scalar(dst=boff, data=boff, op0=nl.add, operand0=bi1)
    irb = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(irb, pattern=[[0, 1]], offset=0, channel_multiplier=CAPL)
    rowbase = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)  # rowbase[j] = j * CAPL
    nisa.tensor_copy(dst=rowbase, src=irb)
    if EGm > 1:  # wmask[p, i] = (p % EGm == i): row p keeps window i of its EGm-wide matmul output
        wmask = nl.ndarray((P, EGm), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(
            dst=wmask, op=nl.add, data=ident.ap(pattern=[[P, P], [1, EGm], [EGm, P // EGm]], offset=0), axis=2
        )

    # ---- routed masks M[t, b, j] = any_k id[b*128 + t, k] == gid_j ----
    Mf = nl.ndarray((P, nb, E_L), dtype=nl.float32, buffer=nl.sbuf)
    for s0 in range(0, nb, _SCAN_CHUNK):
        sn = min(_SCAN_CHUNK, nb - s0)
        ids = nl.ndarray((P, sn, TOPK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=ids, src=mg.ap(pattern=[[NMETA, P], [P * NMETA, sn], [1, TOPK]], offset=s0 * P * NMETA + TOPK)
        )
        for j in range(E_L):
            eq = nl.ndarray((P, sn, TOPK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=eq, data=ids, op0=nl.equal, operand0=gid_bc[:, j : j + 1])
            nisa.tensor_reduce(dst=Mf[:, s0 : s0 + sn, j], op=nl.max, data=eq, axis=2)
    Mf2 = Mf.ap(pattern=[[NE, P], [1, NE]], offset=0)
    Mb = nl.ndarray((P, NE), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=Mb, src=Mf2)
    # unrouted tokens get a negative slot (never matches a one-hot column): mneg = (M - 1) * 1024
    mneg = nl.ndarray((P, NE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mneg, data=Mf2, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=1024.0)

    # ---- block-local exclusive prefix (upper^T M) and block totals (ones^T M), all (block, expert) at once ----
    idxm = nl.ndarray((P, NE), dtype=nl.float32, buffer=nl.sbuf)  # slot of (t, b, j), < 0 when not routed
    tot = nl.ndarray((P, nb, E_L), dtype=nl.float32, buffer=nl.sbuf)
    for c0 in range(0, NE, OC):
        cw = min(OC, NE - c0)
        ps = nl.ndarray((P, OC), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps[:, 0:cw], upper, Mb[:, c0 : c0 + cw])
        nisa.tensor_tensor(dst=idxm[:, c0 : c0 + cw], data1=ps[:, 0:cw], data2=mneg[:, c0 : c0 + cw], op=nl.add)
        ps2 = nl.ndarray((P, OC), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps2[:, 0:cw], ones, Mb[:, c0 : c0 + cw])
        nisa.tensor_copy(dst=tot.ap(pattern=[[NE, P], [1, cw]], offset=c0), src=ps2[:, 0:cw])
    # ---- block bases: inclusive scan of the totals along blocks, minus the totals ----
    ones_nb = nl.ndarray((P, nb), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(ones_nb, 1.0)
    incl = nl.ndarray((P, nb, E_L), dtype=nl.float32, buffer=nl.sbuf)
    for j in range(E_L):
        nisa.tensor_tensor_scan(
            dst=incl[:, :, j], data0=ones_nb, data1=tot[:, :, j], initial=0.0, op0=nl.multiply, op1=nl.add
        )
    cnt = nl.ndarray((P, E_L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnt, src=incl[:, nb - 1, :])
    base = nl.ndarray((P, nb, E_L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=base, data1=incl, data2=tot, op=nl.subtract)
    # destination element of window (b, j) for every block at once, expert j on partition j (the vector-DGE index
    # tensor must start at partition 0): doff[j, b] = j*CAPL + base[j, b] (diagonal of the broadcast base tile)
    dsel = nl.ndarray((P, nb, E_L), dtype=nl.float32, buffer=nl.sbuf)[:E_L]
    nisa.tensor_tensor(
        dst=dsel, data1=base[0:E_L], data2=ident.ap(pattern=[[P, E_L], [0, nb], [1, E_L]], offset=0), op=nl.multiply
    )
    doff = nl.ndarray((P, nb), dtype=nl.float32, buffer=nl.sbuf)[:E_L]
    nisa.tensor_reduce(dst=doff, op=nl.add, data=dsel, axis=2)
    nisa.tensor_scalar(dst=doff, data=doff, op0=nl.add, operand0=rowbase[0:E_L])
    doff_i = nl.ndarray((P, nb), dtype=nl.int32, buffer=nl.sbuf)[:E_L]
    nisa.tensor_copy(dst=doff_i, src=doff)

    # ---- per group of GB blocks: one-hot slot windows (OB blocks per op) -> token ids in PSUM with (block,
    # expert) on the partitions (shifted stationary, EGm windows per matmul) -> one vector-offset DMA per block ----
    for g in range(NG):
        b0 = g * GB
        gn = min(GB, nb - b0)
        R = gn * E_L
        ps = nl.ndarray((P, EGm * P), dtype=nl.float32, buffer=nl.psum)[:R]
        for o0 in range(0, gn, OB):
            on = min(OB, gn - o0)
            # oh[t, (bl, j), s] = (s == idxm[t, b0 + o0 + bl, j])
            oh = nl.ndarray((P, OB * E_L, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=oh[:, 0 : on * E_L, :],
                data1=iota_s.ap(pattern=[[P, P], [0, on * E_L], [1, P]], offset=0),
                data2=idxm.ap(pattern=[[NE, P], [1, on * E_L], [0, P]], offset=(b0 + o0) * E_L),
                op=nl.equal,
            )
            oh2 = oh.reshape((P, OB * E_L * P))
            for bl in range(on):
                for j0 in range(0, E_L, EGm):
                    k = (o0 + bl) * E_L + j0  # first output row of this matmul
                    c = (bl * E_L + j0) * P
                    nisa.nc_matmul(ps[:, 0 : EGm * P], wsh[:, P - 1 - k : P - 1 - k + R], oh2[:, c : c + EGm * P])
        # row p = (bi, j) keeps window p % EGm of its matmul output; + 128 b
        win = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)[:R]
        if EGm > 1:
            msk = nl.ndarray((P, EGm, P), dtype=nl.float32, buffer=nl.sbuf)[:R]
            nisa.tensor_tensor(
                dst=msk, data1=ps.ap(pattern=[[EGm * P, R], [P, EGm], [1, P]], offset=0),
                data2=wmask.ap(pattern=[[EGm, R], [1, EGm], [0, P]], offset=0), op=nl.multiply,
            )
            nisa.tensor_reduce(
                dst=win, op=nl.add, data=msk.ap(pattern=[[EGm * P, R], [1, P], [P, EGm]], offset=0), axis=2
            )
            nisa.tensor_scalar(dst=win, data=win, op0=nl.add, operand0=boff[:R, g : g + 1])
        else:
            nisa.tensor_scalar(dst=win, data=ps[:, 0:P], op0=nl.add, operand0=boff[:R, g : g + 1])
        # windows in block order (block b's stale tail is overwritten by block b+1's window, as before)
        for bl in range(gn):
            b = b0 + bl
            dst = L2d.ap(pattern=[[1, E_L], [1, P]], offset=0, vector_offset=doff_i[:, b : b + 1], indirect_dim=0)
            _dma_indirect(dst, win[bl * E_L : (bl + 1) * E_L])
    return cnt


def _count_reg(n_sb, n_max, step, skip=0):
    """Register holding max(ceil(n / step) - skip, 0) for an exact-integer fp32 n in SBUF [1, 1]."""
    m = n_max // step
    thr_i = nl.ndarray((1, m), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(thr_i, pattern=[[step, m]], offset=step * skip, channel_multiplier=0)
    thr = nl.ndarray((1, m), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=thr, src=thr_i)
    lt = nl.ndarray((1, m), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lt, data=thr, op0=nl.less, operand0=n_sb)  # step*i < n
    cnt = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=cnt, op=nl.add, data=lt, axis=1)
    cnt_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnt_i, src=cnt)
    reg = nisa.register_alloc()
    nisa.register_load(reg, cnt_i)
    return reg
