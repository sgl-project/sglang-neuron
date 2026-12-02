# SPDX-License-Identifier: Apache-2.0
"""Ergo MoE router for one rank's rows (NKI, LNC1).

    logits = x . gate_kernel                fp32 (bf16 operands: every product exact, fp32 PSUM accumulate)
    s      = sigmoid(logits)                fp32
    ids    = top8(s + router_bias)          the aux-loss-free (DeepSeek) selection; router_bias fp32
    w      = s[ids] / sum(s[ids]) * rsf     unbiased scores of the chosen experts, renormalized, * 2.8284

meta row = [w_0 .. w_7 | id_0 .. id_7] fp32 (ids < 2^24 are exact), weights in descending score order.
The weights pair with their ids by value matching (nc_match_replace8 on the masked scores), so exact ties of the
biased choice do not mis-pair them.
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128
TOPK = 8
NMETA = 2 * TOPK


def router_meta(xT, n, wr, bias_bc, rsf, meta_sb):
    """xT: SBUF bf16 [128, H/128, n] (feature-major rows); wr: SBUF bf16 [128, H/128, E]; bias_bc: SBUF fp32
    [128, E]; meta_sb: SBUF fp32 [n, 16] (out)."""
    H1, E = wr.shape[1], wr.shape[2]
    ps = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.psum)[:n]
    for h1 in range(H1):
        nisa.nc_matmul(ps, xT[:, h1, :], wr[:, h1, :])
    s = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)[:n]
    nisa.activation(dst=s, op=nl.sigmoid, data=ps)
    ch = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)[:n]
    nisa.tensor_tensor(dst=ch, data1=s, data2=bias_bc[:n], op=nl.add)
    top = nl.ndarray((P, 8), dtype=nl.float32, buffer=nl.sbuf)[:n]
    nisa.max8(dst=top, src=ch)
    keep = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)[:n]
    nisa.tensor_scalar(dst=keep, data=ch, op0=nl.greater_equal, operand0=top[:, 7:8])
    sel = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)[:n]
    nisa.tensor_tensor(dst=sel, data1=s, data2=keep, op=nl.multiply)
    a8 = nl.ndarray((P, 8), dtype=nl.float32, buffer=nl.sbuf)[:n]
    nisa.max8(dst=a8, src=sel)
    i8 = nl.ndarray((P, 8), dtype=nl.uint32, buffer=nl.sbuf)[:n]
    junk = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)[:n]
    nisa.nc_match_replace8(dst=junk, data=sel, vals=a8, imm=-1.0, dst_idx=i8)
    tot = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:n]
    nisa.tensor_reduce(dst=tot, op=nl.add, data=a8, axis=1)
    rt = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:n]
    nisa.reciprocal(dst=rt, data=tot)
    # w = a / sum * rsf (the reference divides, then scales)
    nisa.tensor_scalar(dst=meta_sb[:, 0:TOPK], data=a8, op0=nl.multiply, operand0=rt, op1=nl.multiply, operand1=rsf)
    nisa.tensor_copy(dst=meta_sb[:, TOPK:NMETA], src=i8)


@nki.jit
def ergo_router(x, gate_kernel, router_bias, rsf=2.8284271247461903):
    """x [T, H] bf16 (ffn-normed rows), gate_kernel [H, E] bf16, router_bias [1, E] fp32 -> meta [T, 16] fp32."""
    T, H = x.shape
    E = gate_kernel.shape[1]
    H1 = H // P
    wr = nl.ndarray((P, H1, E), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wr, src=gate_kernel.ap(pattern=[[E, P], [P * E, H1], [1, E]], offset=0))
    bias_bc = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias_bc, src=router_bias.ap(pattern=[[0, P], [1, E]], offset=0))
    out = nl.ndarray((T, NMETA), dtype=nl.float32, buffer=nl.shared_hbm)
    for r0 in range(0, T, P):
        n = min(P, T - r0)
        xs = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf)[:n]
        nisa.dma_copy(dst=xs, src=x[r0: r0 + n])
        xT = nl.ndarray((P, H1, n), dtype=nl.bfloat16, buffer=nl.sbuf)
        for h1 in range(H1):
            tp = nl.ndarray((P, n), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xs[:, h1 * P: (h1 + 1) * P])
            nisa.tensor_copy(dst=xT[:, h1, :], src=tp)
        meta = nl.ndarray((P, NMETA), dtype=nl.float32, buffer=nl.sbuf)[:n]
        router_meta(xT, n, wr, bias_bc, rsf, meta)
        nisa.dma_copy(dst=out[r0: r0 + n], src=meta)
    return out
