# SPDX-License-Identifier: Apache-2.0
"""Ergo decode bf16 projections split over the 16 devices (NKI, LNC1).

At decode a bf16 GEMM costs the weight stream through the PE (~350 GB/s), whatever the row count, and every device
holds the same TP8 weights (prefill's layout: rank (d, j) has head j's QKV / o_proj rows and the shared expert's
I-slice j). So device d computes only its 1/16 column (or contraction) slice of those weights and the head group
(the 16 ranks with the same j, one per device) exchanges the slices: 1/16 of the PE time for one collective.

  qkv:    raw[:, 80 d .. 80 d + 80] = x @ w_qkv_j[:, slice]      -> all_gather[head] -> raw [Bp, 1280] on every rank
  o_proj: part[:, 512 d ..] = attn_j @ w_o_j[:, slice] (fp32)    -> reduce_scatter[device] (sum over j, own rows)
                                                                   -> all_gather[head] -> own rows, all columns
  shared: part = relu2(x @ up_j[:, sub d]) @ down_j[sub d, :]    -> reduce_scatter[device] -> all_reduce[head]
  (the reductions in a fixed rank order, kernels/fixed_order.py: a row's sums do not depend on its batch row)
          (sub d = 64 of the rank's 1024 intermediate columns; dense layer 0: 256 of 4096)

The per-rank device index d enters as data (rinfo), never as a Python scalar: one NEFF serves every rank.
"""
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ..kernels import fixed_order as _fo
from ..kernels.fixed_order import ar_fixed, rs_fixed
from ..kernels.layer import _u8

P = 128
ND = 16
# o_proj (Tr 1, row view out): ordered sum + head all_gather on SBUF tensors (no HBM store, its ~4 us completion wait
# before the trigger, or reload): byte-identical; step R 1 -0.3, R 4 -0.15, R 8 +-0 ms (ERGO_OP_SBUF=0 restores)
OP_SBUF = __import__("os").environ.get("ERGO_OP_SBUF", "1") == "1"
# x / x2 K-major by a DMA transpose straight from the gathered rows (no SBUF load + 64 PE transposes + copies on the
# chain before the QKV / router / shared GEMMs). Byte-identical; step R 1 / 4 / 8 -0.6 / -1.2 / -0.7 ms (served shape);
# the x2 transpose is not held behind the MoE weight fetches (its consumer starts ~1.9 us after issue). ERGO_XT_DMA=0
XT_DMA = __import__("os").environ.get("ERGO_XT_DMA", "1") == "1"
# the QKV head all_gather SBUF -> SBUF straight into qkv_post's rows: byte-identical; on top of XT_DMA step R 1 / 4
# -0.2 / -0.3 ms, R 8 +-0 (ERGO_QKV_SBUF=0 restores the HBM gather + reloads)
QKV_SBUF = __import__("os").environ.get("ERGO_QKV_SBUF", "1") == "1"
# the shared expert's head-group sum at Tr > 1 as one ring all_reduce a row (each a one-row buffer: an element's
# order is set by its column, never by its row, as at Tr = 1) instead of the all_gather of every device's [Tr, H] +
# the 16-block ordered sum. ERGO_AR_ROWS = the largest Tr that takes it (0: off)
AR_ROWS = int(__import__("os").environ.get("ERGO_AR_ROWS", "2"))
f32, bf16 = nl.float32, nl.bfloat16


def _hw(dst, src, k=0):
    nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=(nisa.engine.sync, nisa.engine.scalar)[k % 2])


def x_kmajor(x_rows, H, n):
    """[n, H] bf16 HBM rows -> SBUF [128, H / 128, n] bf16 (K on partitions) via PE transposes (XT_DMA: one
    hardware-DGE DMA transpose of the rows viewed [n, H / 128, 128] -> [128, H / 128, n], the same bytes)."""
    H1 = H // P
    if XT_DMA and n in (1, 2, 4, 8, 16):
        xT = nl.ndarray((P, H1, n), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_transpose(dst=xT, src=x_rows[0:n].reshape((n, H1, P)), dge_mode=nisa.dge_mode.hwdge)
        return xT
    xs = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:n]
    nisa.dma_copy(dst=xs, src=x_rows[0:n])
    xT = nl.ndarray((P, H1, n), dtype=bf16, buffer=nl.sbuf)
    for g0 in range(0, H1, 4):
        tp = nl.ndarray((P, 4, n), dtype=bf16, buffer=nl.psum)
        for k in range(4):
            nisa.nc_transpose(dst=tp[:, k, :], data=xs[:, (g0 + k) * P:(g0 + k + 1) * P])
        nisa.tensor_copy(dst=xT[:, g0:g0 + 4, :], src=tp)
    return xT


def qkv_split(xT, w_qkv, d_sb, head, tag):
    """xT SBUF [128, H1, Bp] bf16; w_qkv [H, NQKV] bf16 (this rank's head j: q heads | k | v). Returns raw
    [Bp, NQKV] bf16 HBM (the projection, every column) on every rank."""
    _, H1, Bp = xT.shape
    H, NQKV = w_qkv.shape
    W = NQKV // ND
    w3 = w_qkv.reshape((H, ND, W))
    wt = nl.ndarray((P, H1, W), dtype=bf16, buffer=nl.sbuf)
    half = H1 // 2
    for h_ in range(2):
        _hw(wt[:, h_ * half:(h_ + 1) * half, :],
            w3.ap(pattern=[[NQKV, P], [P * NQKV, half], [1, W]], offset=h_ * half * P * NQKV, scalar_offset=d_sb,
                  indirect_dim=1), h_)
    ps = nl.ndarray((P, W), dtype=f32, buffer=nl.psum)[:Bp]
    for k in range(H1):
        nisa.nc_matmul(ps, xT[:, k, :], wt[:, k, :])
    sl = nl.ndarray((P, W), dtype=bf16, buffer=nl.sbuf)[:Bp]
    nisa.tensor_copy(dst=sl, src=ps)                      # projections leave the PE in bf16 (the reference)
    if QKV_SBUF:
        # head all_gather SBUF -> SBUF along the columns: device d's slice lands at columns d W .., i.e. the raw
        # [Bp, NQKV] rows qkv_post reads (no store / reload / re-store / reload around it)
        rs_ = nl.ndarray((P, NQKV), dtype=bf16, buffer=nl.sbuf)[:Bp]
        ncc.all_gather(dsts=[rs_], srcs=[sl], replica_group=head, collective_dim=1)
        return rs_
    send = nl.ndarray((Bp, W), dtype=bf16, buffer=nl.private_hbm, name=tag + "_qs")
    nisa.dma_copy(dst=send, src=sl)
    recv = nl.ndarray((ND * Bp, W), dtype=bf16, buffer=nl.private_hbm, name=tag + "_qr")
    ncc.all_gather(dsts=[_u8(recv)], srcs=[_u8(send)], replica_group=head, collective_dim=0)
    raw = nl.ndarray((Bp, NQKV), dtype=bf16, buffer=nl.private_hbm, name=tag + "_raw")
    t = nl.ndarray((P, ND, W), dtype=bf16, buffer=nl.sbuf)[:Bp]
    nisa.dma_copy(dst=t, src=recv.reshape((ND, Bp, W)).ap(pattern=[[W, Bp], [Bp * W, ND], [1, W]], offset=0))
    nisa.dma_copy(dst=raw, src=t.reshape((Bp, NQKV)))
    return raw


def qkv_post(raw, q_norm_w, k_norm_w, cos, sin, rope, eps, tag):
    """raw [Bp, (nq + 2) d] bf16 -> q [nq, Bp, d], k [1, Bp, d] (token-major), v [1, Bp, d] bf16 HBM: q / k RMSNorm
    (fp32, fp32 weights -> bf16), interleaved-pair RoPE (fp32 -> bf16) when ``rope`` (attn_block's numerics)."""
    Bp, NQKV = raw.shape
    d = q_norm_w.shape[1]
    nq = NQKV // d - 2
    half = d // 2
    q_hbm = nl.ndarray((nq, Bp, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_q")
    k_blk = nl.ndarray((1, Bp, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_k")
    v_blk = nl.ndarray((1, Bp, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_v")
    if QKV_SBUF:            # qkv_split returned the rows in SBUF
        rs_ = raw
    else:
        rs_ = nl.ndarray((P, NQKV), dtype=bf16, buffer=nl.sbuf)[:Bp]
        nisa.dma_copy(dst=rs_, src=raw)
    wnq = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)[:Bp]
    wnk = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)[:Bp]
    nisa.dma_copy(dst=wnq, src=q_norm_w.ap(pattern=[[0, Bp], [1, d]], offset=0))
    nisa.dma_copy(dst=wnk, src=k_norm_w.ap(pattern=[[0, Bp], [1, d]], offset=0))
    if rope:
        cc = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)[:Bp]
        sn = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)[:Bp]
        nisa.dma_copy(dst=cc, src=cos[0:Bp, :])
        nisa.dma_copy(dst=sn, src=sin[0:Bp, :])
    for hidx in range(nq + 2):
        src = rs_[:, hidx * d:(hidx + 1) * d]
        if hidx == nq + 1:
            nisa.dma_copy(dst=v_blk[0, 0:Bp, :], src=src)
            continue
        is_k = hidx == nq
        ss = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Bp]
        jk = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)[:Bp]
        nisa.activation(dst=jk, op=nl.square, data=src, reduce_op=nl.add, reduce_res=ss,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
        rr = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Bp]
        nisa.activation(dst=rr, op=nl.rsqrt, data=ss, scale=1.0 / d, bias=eps)
        nb = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:Bp]
        nisa.scalar_tensor_tensor(dst=nb, data=src, op0=nl.multiply, operand0=rr, op1=nl.multiply,
                                  operand1=wnk if is_k else wnq)
        if rope:
            x0 = nb[:, 0:d:2]
            x1 = nb[:, 1:d:2]
            t1 = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)[:Bp]
            t2 = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)[:Bp]
            r0 = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)[:Bp]
            r1 = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)[:Bp]
            nisa.tensor_tensor(dst=t1, data1=x0, data2=cc, op=nl.multiply)
            nisa.tensor_tensor(dst=t2, data1=x1, data2=sn, op=nl.multiply)
            nisa.tensor_tensor(dst=r0, data1=t1, data2=t2, op=nl.subtract)
            nisa.tensor_tensor(dst=t1, data1=x0, data2=sn, op=nl.multiply)
            nisa.tensor_tensor(dst=t2, data1=x1, data2=cc, op=nl.multiply)
            nisa.tensor_tensor(dst=r1, data1=t1, data2=t2, op=nl.add)
            rb = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:Bp]
            nisa.tensor_copy(dst=rb[:, 0:d:2], src=r0)
            nisa.tensor_copy(dst=rb[:, 1:d:2], src=r1)
            nb = rb
        if is_k:
            nisa.dma_copy(dst=k_blk[0, 0:Bp, :], src=nb)
        else:
            nisa.dma_copy(dst=q_hbm[hidx, 0:Bp, :], src=nb)
    return q_hbm, k_blk, v_blk


def _zero_rows(dst2d, r0, r1, W, dtype):
    """dst2d[r0:r1, :] = 0 (pad rows that later matmuls / reductions read: 0 x NaN of stale HBM is NaN)."""
    if r1 <= r0:
        return
    z = nl.ndarray((P, W), dtype=dtype, buffer=nl.sbuf)[:r1 - r0]
    nisa.memset(z, 0.0)
    nisa.dma_copy(dst=dst2d[r0:r1, :], src=z)


def oproj_split(attn, w_o, d_sb, dev, head, Tr, tag, n=None, ret128=False, a_sb=None):
    """attn [nq, Bp, d] bf16 (head j), w_o [nq d, H] bf16 (head j's rows) -> own rows [Tr, H] fp32 HBM of the full
    o_proj (sum over the device's 8 heads j). ret128: SBUF [128, Tr H / 128] fp32 instead (decode/layer.py's row
    view; at Tr = 1 straight from the gathered blocks, which are then the row in column order)."""
    nq, Bp, d = attn.shape
    Bf = Bp
    Bp = n or Bp           # rows computed (the step's real rows); the partial's pad rows are zero
    _, H = w_o.shape
    nd_ = nq * d
    n_ot = nd_ // P
    Wc = H // ND
    # attn^T [128, n_ot, Bp]
    if a_sb is None:        # else: the rows already in SBUF ([Bp, nq, d], decode/attn.py ATT_SB)
        a_sb = nl.ndarray((P, nq, d), dtype=bf16, buffer=nl.sbuf)[:Bp]
        nisa.dma_copy(dst=a_sb, src=attn.ap(pattern=[[d, Bp], [Bf * d, nq], [1, d]], offset=0))
    af = a_sb.reshape((Bp, nd_))
    oT = nl.ndarray((P, n_ot, Bp), dtype=bf16, buffer=nl.sbuf)
    tpo = nl.ndarray((P, n_ot, Bp), dtype=bf16, buffer=nl.psum)
    for k in range(n_ot):
        nisa.nc_transpose(dst=tpo[:, k, :], data=af[:, k * P:(k + 1) * P])
    nisa.tensor_copy(dst=oT, src=tpo)
    w3 = w_o.reshape((nd_, ND, Wc))
    wo = nl.ndarray((P, n_ot, Wc), dtype=bf16, buffer=nl.sbuf)
    _hw(wo, w3.ap(pattern=[[H, P], [P * H, n_ot], [1, Wc]], offset=0, scalar_offset=d_sb, indirect_dim=1))
    ps = nl.ndarray((P, Wc), dtype=f32, buffer=nl.psum)[:Bp]
    for k in range(n_ot):
        nisa.nc_matmul(ps, oT[:, k, :], wo[:, k, :])
    o_sb = nl.ndarray((P, Wc), dtype=f32, buffer=nl.sbuf)[:Bp]
    nisa.tensor_copy(dst=o_sb, src=ps)
    part = nl.ndarray((Bf, Wc), dtype=f32, buffer=nl.private_hbm, name=tag + "_op")
    nisa.dma_copy(dst=part[0:Bp], src=o_sb)
    _zero_rows(part, Bp, Bf, Wc, f32)
    if OP_SBUF and ret128 and Tr == 1 and not _fo.RING and Wc % 8 == 0 and Wc // 8 == H // P:
        # the rank-order sum computed on the [8, Wc / 8] layout of the slice (the same adds in the same block order)
        # and gathered over the head group SBUF -> SBUF: device d's slice lands on partitions 8 d .. 8 d + 7, i.e.
        # the [128, H / 128] row view itself (no HBM store / completion wait / reload around the all_gather)
        rcv = nl.ndarray((8 * Tr, Wc), dtype=f32, buffer=nl.private_hbm, name=tag + "_rs_a2a")
        ncc.all_to_all(srcs=[_u8(part)], dsts=[_u8(rcv)], replica_group=dev, collective_dim=0)
        F8 = Wc // 8
        o8 = nl.ndarray((P, F8), dtype=f32, buffer=nl.sbuf)[:8]
        if _fo.DMAC_OP:    # the same adds in the same order by one DMA-engine reduction (fixed_order.DMAC)
            nisa.dma_compute(dst=o8, srcs=[rcv[k:k + 1, :].reshape((8, F8)) for k in range(8)], reduce_op=nl.add)
        else:
            t = nl.ndarray((P, 8, F8), dtype=f32, buffer=nl.sbuf)[:8]
            for k in range(8):
                nisa.dma_copy(dst=t[:, k, :], src=rcv[k:k + 1, :].reshape((8, F8)))
            for k in range(1, 8):
                nisa.tensor_tensor(dst=o8 if k == 7 else t[:, 0, :], data1=t[:, 0, :], data2=t[:, k, :],
                                   op=nl.add, engine=nisa.engine.vector)
        v = nl.ndarray((P, H // P), dtype=f32, buffer=nl.sbuf)
        ncc.all_gather(dsts=[v], srcs=[o8], replica_group=head, collective_dim=0)
        return v
    own = nl.ndarray((Tr, Wc), dtype=f32, buffer=nl.private_hbm, name=tag + "_oo")
    rs_fixed(own, part, dev, 8, tag + "_rs", dmac=_fo.DMAC_RS)          # rank-order sum: independent of the row's owner rank
    allc = nl.ndarray((ND * Tr, Wc), dtype=f32, buffer=nl.private_hbm, name=tag + "_oa")
    ncc.all_gather(dsts=[_u8(allc)], srcs=[_u8(own)], replica_group=head, collective_dim=0)
    if ret128 and Tr == 1:
        v = nl.ndarray((P, H // P), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=v, src=allc.reshape((P, H // P)))
        return v
    rows = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=tag + "_or")
    t = nl.ndarray((P, ND, Wc), dtype=f32, buffer=nl.sbuf)[:Tr]
    nisa.dma_copy(dst=t, src=allc.reshape((ND, Tr, Wc)).ap(pattern=[[Wc, Tr], [Tr * Wc, ND], [1, Wc]], offset=0))
    nisa.dma_copy(dst=rows, src=t.reshape((Tr, H)))
    if ret128:
        v = nl.ndarray((P, Tr * H // P), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=v, src=rows.reshape((P, Tr * H // P)))
        return v
    return rows


def ffn_split(xT, w_up, w_dn, d_sb, dev, head, Tr, tag, Bfull=None):
    """ReLU^2 FFN (shared expert / dense layer 0) over the device-split intermediate: xT SBUF [128, H1, Bp] bf16,
    w_up [H, Is] (x @ w), w_dn [Is, H] bf16 (rank j's I-slice). Returns own rows [Tr, H] fp32 HBM of the full sum
    (partial_j of shared_tp's numerics: bf16(relu(bf16(x up))^2) @ down, fp32 sums)."""
    _, H1, Bp = xT.shape      # rows computed (xT's columns); the partial has Bfull rows, the rest zero
    Bf = Bfull or Bp
    H, Is = w_up.shape
    Isub = Is // ND
    n_k2 = (Isub + P - 1) // P
    u3 = w_up.reshape((H, ND, Isub))
    wu = nl.ndarray((P, H1, Isub), dtype=bf16, buffer=nl.sbuf)
    half = H1 // 2
    for h_ in range(2):
        _hw(wu[:, h_ * half:(h_ + 1) * half, :],
            u3.ap(pattern=[[Is, P], [P * Is, half], [1, Isub]], offset=h_ * half * P * Is, scalar_offset=d_sb,
                  indirect_dim=1), h_)
    hT = nl.ndarray((P, n_k2, Bp), dtype=bf16, buffer=nl.sbuf)
    for c in range(n_k2):
        cw = min(P, Isub - c * P)
        # weights stationary: h^T [cw, Bp] straight out of the PE (the down GEMM's contraction layout)
        ps = nl.ndarray((P, Bp), dtype=f32, buffer=nl.psum)[:cw]
        for k in range(H1):
            nisa.nc_matmul(ps, wu[:, k, c * P:c * P + cw], xT[:, k, :])
        r = nl.ndarray((P, Bp), dtype=bf16, buffer=nl.sbuf)[:cw]
        nisa.activation(dst=r, op=nl.relu, data=ps)                       # bf16 GEMM output, relu
        nisa.tensor_tensor(dst=hT[0:cw, c, :], data1=r, data2=r, op=nl.multiply)
    # down rows sub d of the rank's slice: [Isub, H] at row offset Isub d
    d3 = w_dn.reshape((ND, Isub, H))
    part = nl.ndarray((Bf, H), dtype=f32, buffer=nl.private_hbm, name=tag + "_fp")
    _zero_rows(part, Bp, Bf, H, f32)
    for c0 in range(0, H, 2048):
        wd = nl.ndarray((P, n_k2, 2048), dtype=bf16, buffer=nl.sbuf)
        for c in range(n_k2):
            cw = min(P, Isub - c * P)
            _hw(wd[0:cw, c, :], d3.ap(pattern=[[H, cw], [1, 2048]], offset=c * P * H + c0, scalar_offset=d_sb,
                                       indirect_dim=0), c)
        for c1 in range(0, 2048, 512):
            ps = nl.ndarray((P, 512), dtype=f32, buffer=nl.psum)[:Bp]
            for c in range(n_k2):
                cw = min(P, Isub - c * P)
                nisa.nc_matmul(ps, hT[0:cw, c, :], wd[0:cw, c, c1:c1 + 512])
            o = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf)[:Bp]
            nisa.tensor_copy(dst=o, src=ps)
            nisa.dma_copy(dst=part[0:Bp, c0 + c1:c0 + c1 + 512], src=o)
    own = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=tag + "_fo")
    # the DMA-engine sum (fixed_order.DMAC) only above 4 computed rows: at R 4 it ran +0.55 ms (18.17 -> 18.72), at R 8
    # -0.15 ms, R 16 -0.4 ms with the o_proj's (byte-identical everywhere)
    rs_fixed(own, part, dev, 8, tag + "_rs", dmac=_fo.DMAC_RS and Bp > 4)    # rank-order sums (kernels/fixed_order.py): a row's result
    tot = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=tag + "_ft")
    if 1 < Tr <= AR_ROWS and _fo.ONE_ROW_RING and not _fo.RING:
        for r in range(Tr):
            ncc.all_reduce(srcs=[own[r:r + 1, :]], dsts=[tot[r:r + 1, :]], replica_group=head, op=nl.add)
        return tot
    ar_fixed(tot, own, head, ND, tag + "_ar", one_row=Tr == 1)         # does not depend on its batch row
    return tot
