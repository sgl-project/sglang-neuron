# SPDX-License-Identifier: Apache-2.0
"""Ergo shared expert, intermediate tensor-parallel over the 8 ranks of a device (NKI, LNC1), bf16 (the recipe keeps
it unquantized).

    partial_j = bf16(relu(bf16(x @ up[:, I_j]))^2) @ down[I_j, :]      fp32, rank j of 8 (I_j = 1024 columns)
    shared    = bf16(rms(bf16(sum_j partial_j), scale))                 after the device reduce-scatter (caller)

x is the device's token block (rows of the dispatch all-gather), tokens stationary on both GEMMs; the weight slices
stream once per super-block of SB tokens.
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128
MCH = 512
SB = 512  # tokens per weight pass (256 for intermediates wider than 1024: the dense layer's 4096-wide slice keeps
# x^T, h and a w_up chunk of a 512-token block at ~170 KB per partition, which left no SBUF for a segment's
# looped global attention)


def shared_partial_body(x, w_up, w_dn, out):
    """x [T, H] bf16 HBM, w_up [H, Is] bf16 (x @ w), w_dn [Is, H] bf16, out [T, H] fp32 HBM (partial)."""
    T, H = x.shape
    Is = w_up.shape[1]
    H1, I1 = H // P, Is // P
    bf16, f32 = nl.bfloat16, nl.float32
    sb = SB if Is <= 1024 else SB // 2
    for s0 in range(0, T, sb):
        nb = min(sb, T - s0) // P
        # x^T of the super-block
        xT = nl.ndarray((P, H1, nb * P), dtype=bf16, buffer=nl.sbuf)
        for b in range(nb):
            xs = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xs, src=x[s0 + b * P: s0 + (b + 1) * P])
            for g0 in range(0, H1, 8):
                tp = nl.ndarray((P, 8, P), dtype=bf16, buffer=nl.psum)
                for k in range(8):
                    nisa.nc_transpose(dst=tp[:, k, :], data=xs[:, (g0 + k) * P: (g0 + k + 1) * P])
                nisa.tensor_copy(dst=xT[:, g0: g0 + 8, b * P: (b + 1) * P], src=tp)
        # up: h [tok, Is] per block, weight chunks of 512 columns streamed once per super-block
        hs = []
        for b in range(nb):
            hs.append(nl.ndarray((P, Is), dtype=bf16, buffer=nl.sbuf))
        for c0 in range(0, Is, MCH):
            wu = nl.ndarray((P, H1, MCH), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wu, src=w_up.ap(pattern=[[Is, P], [P * Is, H1], [1, MCH]], offset=c0))
            for b in range(nb):
                ps = nl.ndarray((P, MCH), dtype=f32, buffer=nl.psum)
                for h1 in range(H1):
                    nisa.nc_matmul(ps, xT[:, h1, b * P: (b + 1) * P], wu[:, h1, :])
                r = nl.ndarray((P, MCH), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=r, op=nl.relu, data=ps)          # bf16 GEMM output, relu
                nisa.activation(dst=hs[b][:, c0: c0 + MCH], op=nl.square, data=r)
        # h^T per block
        hTs = []
        for b in range(nb):
            hT = nl.ndarray((P, I1, P), dtype=bf16, buffer=nl.sbuf)
            for g0 in range(0, I1, 8):
                gn = min(8, I1 - g0)
                tp = nl.ndarray((P, 8, P), dtype=bf16, buffer=nl.psum)
                for k in range(gn):
                    nisa.nc_transpose(dst=tp[:, k, :], data=hs[b][:, (g0 + k) * P: (g0 + k + 1) * P])
                nisa.tensor_copy(dst=hT[:, g0: g0 + gn, :], src=tp[:, 0:gn, :])
            hTs.append(hT)
        # down partial (fp32), weight chunks streamed once per super-block
        for c0 in range(0, H, MCH):
            wd = nl.ndarray((P, I1, MCH), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wd, src=w_dn.ap(pattern=[[H, P], [P * H, I1], [1, MCH]], offset=c0))
            for b in range(nb):
                ps = nl.ndarray((P, MCH), dtype=f32, buffer=nl.psum)
                for i1 in range(I1):
                    nisa.nc_matmul(ps, hTs[b][:, i1, :], wd[:, i1, :])
                o = nl.ndarray((P, MCH), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o, src=ps)
                nisa.dma_copy(dst=out[s0 + b * P: s0 + (b + 1) * P, c0: c0 + MCH], src=o)


@nki.jit
def ergo_shared_partial(x, w_up, w_dn):
    T, H = x.shape
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    shared_partial_body(x, w_up, w_dn, out)
    return out
