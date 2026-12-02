# SPDX-License-Identifier: Apache-2.0
"""MXFP8 building blocks of the Ergo prefill kernels (NKI, LNC1), in the "consecutive x4" order of
``sglang_neuron/models/ergo/pack.py``: x4 slot j of partition p of contraction tile t holds contraction index
t * 512 + 4 p + j, so one hardware scale group (8 partitions x 4 slots) is 32 consecutive contraction indices, the
serving recipe's MX group."""
import os as _os

import nki.isa as nisa
import nki.language as nl

P = 128
Q = 4
TILE = P * Q

# Routed-expert weights reach the kernels as raw x4 words (torch/xla cannot pass MX dtypes): a uint32 word is one
# float8_e4m3fn_x4 element (MXFP8 pack), a uint16 word one float4_e2m1fn_x4 element (MXFP4 pack: four E2M1 codes,
# contraction element 4 p + j in nibble j, low nibble first). The activations stay MXFP8 either way.
_WORD_TO_X4 = {nl.uint32: nl.float8_e4m3fn_x4, nl.uint16: nl.float4_e2m1fn_x4}


def w_x4(word_dtype):
    """The MX x4 dtype of an expert weight word dtype (uint32 -> MXFP8, uint16 -> MXFP4)."""
    if word_dtype not in _WORD_TO_X4:
        raise ValueError(f"expert weight words must be uint32 (MXFP8) or uint16 (MXFP4), got {word_dtype}")
    return _WORD_TO_X4[word_dtype]


# load_mx_scale's four partition-slice DMAs: static descriptors (the compiler's default). UNDER INVESTIGATION
#: the prefill small path's heads read stale scales / weights on a few executions; the static DMAs are
# ordered before their matmuls by queue semaphores (qSyncIO0's round-robin semaphores, shared by every head's up /
# down scale loads), not as listed predecessors, and an earlier reading of the traces as a dropped dependency was wrong.
# ERGO_MX_SCALE_HW=1 issues them on the hardware-DGE queues (measured worse on the down heads: off)
SCALE_HW = _os.environ.get("ERGO_MX_SCALE_HW", "0") == "1"


def load_mx_scale(dst, src_rows):
    """[16, ...] HBM scale rows (row s = partition group 8 s .. 8 s + 7) -> SBUF [128, ...]: row s at partition
    32 (s // 4) + s % 4, where nc_matmul_mx reads the scale of partitions 8 s .. 8 s + 7."""
    for q in range(4):
        if SCALE_HW:
            nisa.dma_copy(dst=dst[32 * q: 32 * q + 4], src=src_rows[4 * q: 4 * q + 4], dge_mode=nisa.dge_mode.hwdge)
        else:
            nisa.dma_copy(dst=dst[32 * q: 32 * q + 4], src=src_rows[4 * q: 4 * q + 4])


# ERGO_XQ_DMA=1: the MoE's routed rows come column-permuted (xperm_cols: within each 512-column tile, column
# t 512 + 4 p + j stored at t 512 + 128 j + p), so a hardware-DGE DMA transpose of 16 rows puts contraction partition
# p on partition p directly (no PE transposes); one Vector copy then orders (token, slot) for quantize_mx. Same bf16
# values into the same quantize_mx: bit-identical
XQ_DMA = _os.environ.get("ERGO_XQ_DMA", "0") == "1"


def xperm_cols(dst, src, K):
    """SBUF [n, K] bf16: dst[:, t 512 + 128 j + p] = src[:, t 512 + 4 p + j] (the XQ_DMA column order)."""
    nt = K // TILE
    nisa.tensor_copy(dst=dst.reshape((dst.shape[0], nt, Q, P)),
                     src=src.reshape((src.shape[0], nt, P, Q)).permute((0, 1, 3, 2)))


XQ_DMA_TILES = int(_os.environ.get("ERGO_XQ_DMA_TILES", "16"))   # K tiles by DMA transpose (the rest by PE)


def quant_rows_kmajor_t(xb, K):
    """xb SBUF [128, K] bf16 token rows in the XQ_DMA column order -> (xq [128, K/512, 128] fp8x4, xs uint8): the
    same bytes as quant_rows_kmajor([unpermuted rows]). The first XQ_DMA_TILES K tiles by 8 DMA transposes of 16 rows
    ([16, nd, 4, 128] -> [128, nd, 4, 16]) + one Vector copy to (tile, token, slot); the rest by PE transposes of the
    (now contiguous) 128-column slot ranges, as quant_rows_kmajor; quantize_mx per tile."""
    nt = K // TILE
    T = xb.shape[0]
    G = T // 16
    nd = min(nt, XQ_DMA_TILES)
    swz = nl.ndarray((P, nt, T, Q), dtype=nl.bfloat16, buffer=nl.sbuf)
    if nd:
        xT = nl.ndarray((P, G, nd, Q, 16), dtype=nl.bfloat16, buffer=nl.sbuf)
        for g in range(G):
            nisa.dma_transpose(dst=xT[:, g], src=xb[g * 16:(g + 1) * 16, 0:nd * TILE].reshape((16, nd, Q, P)),
                               dge_mode=nisa.dge_mode.hwdge)
        nisa.tensor_copy(dst=swz[:, 0:nd].reshape((P, nd, G, 16, Q)), src=xT.permute((0, 2, 1, 4, 3)))
    for t in range(nd, nt):
        tp = nl.ndarray((P, Q, T), dtype=nl.bfloat16, buffer=nl.psum)
        for j in range(Q):
            nisa.nc_transpose(dst=tp[:, j, :], data=xb[:, t * TILE + j * P: t * TILE + (j + 1) * P])
        nisa.tensor_copy(dst=swz[:, t], src=tp.ap(pattern=[[Q * T, P], [1, T], [T, Q]], offset=0))
    xq = nl.ndarray((P, nt, T), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
    xs = nl.ndarray((P, nt, T), dtype=nl.uint8, buffer=nl.sbuf)
    for t in range(nt):
        nisa.quantize_mx(dst=xq[:, t, :], src=swz[:, t, :, :].reshape((P, T * Q)), dst_scale=xs[:, t, :])
    return xq, xs


def quant_rows_kmajor(x_blocks, K, xq=None, xs=None):
    """Token-major bf16 row blocks (SBUF views [T_b <= 128, K], T_b even) -> (xq [128, K/512, T] fp8x4,
    xs [128, K/512, T] uint8), T = sum T_b: the activation operand in the consecutive x4 order, quantized by the
    hardware rule (quantize_mx). Block b's rows land at columns sum(T_<b) .. of the token axis."""
    nt = K // TILE
    T = 0
    for xb in x_blocks:
        T += xb.shape[0]
    if xq is None:
        xq = nl.ndarray((P, nt, T), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
        xs = nl.ndarray((P, nt, T), dtype=nl.uint8, buffer=nl.sbuf)
    for t in range(nt):
        swz = nl.ndarray((P, T, Q), dtype=nl.bfloat16, buffer=nl.sbuf)
        r0 = 0
        for xb in x_blocks:
            tb = xb.shape[0]
            # the 4 slots of tile t transposed into one PSUM tile [P, Q, tb] (bf16 PE transposes: 32-bit ones of bf16
            # pairs were exact but slower), then one strided copy into (token, slot)
            tp = nl.ndarray((P, Q, tb), dtype=nl.bfloat16, buffer=nl.psum)
            for j in range(Q):
                nisa.nc_transpose(dst=tp[:, j, :], data=xb[:, t * TILE + j: (t + 1) * TILE: Q])
            nisa.tensor_copy(dst=swz[:, r0: r0 + tb, :], src=tp.ap(pattern=[[Q * tb, P], [1, tb], [tb, Q]], offset=0))
            r0 += tb
        nisa.quantize_mx(dst=xq[:, t, :], src=swz.reshape((P, T * Q)), dst_scale=xs[:, t, :])
    return xq, xs
