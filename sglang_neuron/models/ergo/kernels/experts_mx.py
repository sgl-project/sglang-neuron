# SPDX-License-Identifier: Apache-2.0
"""Ergo routed experts on one rank, MXFP8 (NKI, LNC1).

For the rows ``x [R, H]`` routed to one expert (bf16, the ffn-normed hidden state):

    h = bf16(relu(bf16(mx(x) @ mx(up)))^2)      [R, I]  fp32 accumulate, GEMM output bf16, relu^2 fp32 -> bf16
    o = bf16(mx(h) @ mx(down))                  [R, H]
    y = bf16(o * rsqrt(mean(o^2) + eps) * scale) the expert's output RMSNorm (scale fp32 [H])

mx(.) of an activation is the hardware quantize_mx rule, of a weight the recipe's ROUND_UP rule (pack.py), both in
groups of 32 consecutive contraction indices. y is returned unweighted: the token's owner multiplies by its route
weight and sums its 8 routes in fp32 (the reference's order).

Schedule of a super-block of R rows (R <= 512, a multiple of 128):
* up, weight stationary: the packed up weight's columns are in pack.up_column_order, so output group g (128 PSUM
  partitions) holds slot j' = g % 4 of the down contraction tile t' = g // 4; 8 groups (8 PSUM banks) accumulate over
  the 16 contraction tiles at a time, each weight slab [128, 1024] is DMAd once; the moving operand is all R rows.
* relu^2 lands straight in the x4 swizzle of h; quantize_mx gives the down projection's stationary operand.
* down, tokens stationary: per 512-column chunk of H (one PSUM bank per 128-row block), the weight slab
  [128, I/512, 512] is DMAd once and serves every block; PSUM -> bf16 rows.
* norm per block: sum of squares on ACT (reduce), rsqrt, (o * rstd) * scale on DVE, bf16.
"""
import nki
import nki.isa as nisa
import nki.language as nl

from .mx_common import P, Q, TILE, load_mx_scale, quant_rows_kmajor

UP_ROUND = 8      # PSUM banks of up groups in flight
DN_CH = 512       # down output columns per PSUM bank


def expert_body(x_blocks, up_wq, up_ws, dn_wq, dn_ws, scale_row, eps, y_blocks, apply_norm=True):
    """x_blocks: SBUF bf16 [128, H] row blocks (one super-block); y_blocks: SBUF bf16 [128, H] outputs (same count).
    Weights: HBM up_wq [128, H/512, I] uint32, up_ws [16, H/512, I] uint8, dn_wq [128, I/512, H] uint32,
    dn_ws [16, I/512, H] uint8. scale_row: SBUF fp32 [128, H] (the expert's norm scale on every partition)."""
    H = x_blocks[0].shape[1]
    nt_h = H // TILE
    I = up_wq.shape[2]
    nt_i = I // TILE
    n_g = I // P
    nb = len(x_blocks)
    R = nb * P

    xq, xs = quant_rows_kmajor(x_blocks, H)

    # ---- up (weight stationary) -> relu^2 -> x4 swizzle of h ----
    swz = nl.ndarray((P, nt_i, R, Q), dtype=nl.bfloat16, buffer=nl.sbuf)
    for g0 in range(0, n_g, UP_ROUND):
        ng = min(UP_ROUND, n_g - g0)
        pss = []
        for gi in range(ng):
            pss.append(nl.ndarray((P, R), dtype=nl.float32, buffer=nl.psum))
        for t in range(nt_h):
            wt = nl.ndarray((P, ng * P), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.dma_copy(dst=wt, src=up_wq[:, t, g0 * P: (g0 + ng) * P])
            st = nl.ndarray((P, ng * P), dtype=nl.uint8, buffer=nl.sbuf)
            load_mx_scale(st, up_ws[:, t, g0 * P: (g0 + ng) * P])
            for gi in range(ng):
                nisa.nc_matmul_mx(
                    dst=pss[gi], stationary=wt[:, gi * P: (gi + 1) * P].view(nl.float8_e4m3fn_x4),
                    moving=xq[:, t, :], stationary_scale=st[:, gi * P: (gi + 1) * P], moving_scale=xs[:, t, :],
                )
        for gi in range(ng):
            g = g0 + gi
            # the reference rounds the up GEMM output to bf16 before relu^2 (bf16 GEMM output)
            r = nl.ndarray((P, R), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=r, op=nl.relu, data=pss[gi])
            nisa.activation(dst=swz[:, g // Q, :, g % Q], op=nl.square, data=r)
    hq = nl.ndarray((P, nt_i, R), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
    hs = nl.ndarray((P, nt_i, R), dtype=nl.uint8, buffer=nl.sbuf)
    for ti in range(nt_i):
        nisa.quantize_mx(dst=hq[:, ti, :], src=swz[:, ti, :, :].reshape((P, R * Q)), dst_scale=hs[:, ti, :])

    # ---- down (tokens stationary), PSUM -> bf16 rows, sum of squares per chunk ----
    n_ch = H // DN_CH
    sq = []
    for b in range(nb):
        sq.append(nl.ndarray((P, n_ch), dtype=nl.float32, buffer=nl.sbuf))
    for c in range(n_ch):
        wd = nl.ndarray((P, nt_i, DN_CH), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wd, src=dn_wq[:, :, c * DN_CH: (c + 1) * DN_CH])
        sd = nl.ndarray((P, nt_i, DN_CH), dtype=nl.uint8, buffer=nl.sbuf)
        load_mx_scale(sd, dn_ws[:, :, c * DN_CH: (c + 1) * DN_CH])
        for b in range(nb):
            ps = nl.ndarray((P, DN_CH), dtype=nl.float32, buffer=nl.psum)
            for ti in range(nt_i):
                nisa.nc_matmul_mx(
                    dst=ps, stationary=hq[:, ti, b * P: (b + 1) * P], moving=wd[:, ti, :].view(nl.float8_e4m3fn_x4),
                    stationary_scale=hs[:, ti, b * P: (b + 1) * P], moving_scale=sd[:, ti, :],
                )
            ob = y_blocks[b][:, c * DN_CH: (c + 1) * DN_CH]
            nisa.tensor_copy(dst=ob, src=ps)  # the bf16 rounding of the reference's bf16 matmul output
            junk = nl.ndarray((P, DN_CH), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=junk, op=nl.square, data=ob, reduce_op=nl.add, reduce_res=sq[b][:, c: c + 1],
                            reduce_cmd=nisa.reduce_cmd.reset_reduce)

    # ---- output RMSNorm: y = bf16((o * rstd) * scale) ----
    for b in range(nb if apply_norm else 0):
        tot = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tot, op=nl.add, data=sq[b], axis=1)
        rstd = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rstd, op=nl.rsqrt, data=tot, scale=1.0 / H, bias=eps)
        for c in range(n_ch):
            ob = y_blocks[b][:, c * DN_CH: (c + 1) * DN_CH]
            nisa.scalar_tensor_tensor(dst=ob, data=ob, op0=nl.multiply, operand0=rstd, op1=nl.multiply,
                                      operand1=scale_row[:, c * DN_CH: (c + 1) * DN_CH])


@nki.jit
def ergo_expert_mx(x, up_wq, up_ws, dn_wq, dn_ws, scale, eps=1e-12, apply_norm=True):
    """One expert over x [R, H] bf16 (R a multiple of 128, <= 512) -> y [R, H] bf16 (module docstring).
    scale: [1, H] fp32."""
    R, H = x.shape
    nb = R // P
    xb, yb = [], []
    for b in range(nb):
        t = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=x[b * P: (b + 1) * P])
        xb.append(t)
        yb.append(nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf))
    srow = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=srow, src=scale.ap(pattern=[[0, P], [1, H]], offset=0))
    expert_body(xb, up_wq, up_ws, dn_wq, dn_ws, srow, eps, yb, apply_norm)
    out = nl.ndarray((R, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    for b in range(nb):
        nisa.dma_copy(dst=out[b * P: (b + 1) * P], src=yb[b])
    return out
