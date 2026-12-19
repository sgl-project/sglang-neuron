# SPDX-License-Identifier: Apache-2.0
"""``x @ w`` with ``w`` stored as Trainium2 e4m3 (W8A16): BF16 rows, e4m3 weights one scale a column (``w`` its bits as
uint8 [K, N], ``w_scale`` [128, N] fp32 replicated over partitions), BF16 matmul, FP32 accumulation.

For few rows (a text encoder's prompt) the matmul is the weight's HBM read; e4m3 halves it, and the rows stay BF16
(the row-quantized ``fp8_row_matmul`` loses a long prompt's outlier tokens). The weight loads into SBUF as e4m3; each
128-deep k-tile of a pass's columns converts to BF16 on the vector / scalar engines just before its matmuls, and the
PSUM eviction applies the column scales. LNC programs take alternate 128-row tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

_P = 128
_GROUP = 512
#: PSUM banks the 512-column accumulators may take: the rest hold the transposes.
_PSUM_BANKS = 6
#: Column groups a pass accumulates.
_PASS_GROUPS = 3


@nki.jit
def fp8_weight_matmul(x: nl.NkiTensor, w: nl.NkiTensor, w_scale: nl.NkiTensor) -> nl.NkiTensor:
    """[S, K] BF16 @ ([K, N] e4m3 bits, [128, N] column scales) -> [S, N] BF16; K a multiple of 128, N at most
    ``_PSUM_BANKS * 512``."""
    rows_total, contraction = x.shape
    w_rows, cols = w.shape
    kernel_assert(w_rows == contraction, f"x is [S, {contraction}] but w is [{w_rows}, N]")
    kernel_assert(contraction % _P == 0, f"K={contraction} is not a multiple of {_P}")
    kernel_assert(cols <= _PSUM_BANKS * _GROUP, f"N={cols} exceeds the PSUM banks")
    k_tiles = contraction // _P
    groups = [(g0, min(_GROUP, cols - g0)) for g0 in range(0, cols, _GROUP)]
    out = nl.ndarray((rows_total, cols), dtype=x.dtype, buffer=nl.shared_hbm)

    sharded = nl.program_ndim() == 1
    programs = nl.num_programs(0) if sharded else 1
    program = nl.program_id(0) if sharded else 0

    # The e4m3 weight, k-tile k at columns k * N .., and the column scales, resident.
    w_sb = nl.ndarray((_P, k_tiles * cols), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    for k in range(k_tiles):
        nisa.dma_copy(dst=w_sb[:, k * cols : (k + 1) * cols],
                      src=w.ap(pattern=[[cols, _P], [1, cols]], offset=k * _P * cols, dtype=nl.float8_e4m3),
                      dge_mode=nisa.dge_mode.hwdge)
    cs_sb = nl.ndarray((_P, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs_sb, src=w_scale)

    tiles = [(r0, min(_P, rows_total - r0)) for r0 in range(0, rows_total, _P)]
    for t, (r0, rows) in enumerate(tiles):
        if t % programs != program:
            continue
        x_sb = nl.ndarray((_P, contraction), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb[:rows, :], src=x.ap(pattern=[[contraction, rows], [1, contraction]], offset=r0 * contraction),
                      dge_mode=nisa.dge_mode.hwdge)
        # K-major BF16 rows: k-tile k's rows at columns k * 128 .., one PE transpose a k-tile.
        xt = nl.ndarray((_P, k_tiles * _P), dtype=x.dtype, buffer=nl.sbuf)
        for k in range(k_tiles):
            tp = nl.ndarray((_P, _P), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(tp[:, :rows], x_sb[:rows, k * _P : (k + 1) * _P])
            nisa.tensor_copy(dst=xt[:, k * _P : k * _P + rows], src=tp[:, :rows],
                             engine=nisa.engine.scalar if k % 2 else nisa.engine.vector)
        res = nl.ndarray((_P, cols), dtype=x.dtype, buffer=nl.sbuf)
        for p0 in range(0, len(groups), _PASS_GROUPS):
            passes = groups[p0 : p0 + _PASS_GROUPS]
            c0 = passes[0][0]
            width_all = passes[-1][0] + passes[-1][1] - c0
            accs = [nl.ndarray((_P, _GROUP), dtype=nl.float32, buffer=nl.psum) for _ in passes]
            for k in range(k_tiles):
                wk = nl.ndarray((_P, width_all), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=wk, src=w_sb[:, k * cols + c0 : k * cols + c0 + width_all],
                                 engine=nisa.engine.vector if k % 2 else nisa.engine.scalar)
                for (g0, width), acc in zip(passes, accs):
                    nisa.nc_matmul(dst=acc[:rows, :width], stationary=xt[:, k * _P : k * _P + rows],
                                   moving=wk[:, g0 - c0 : g0 - c0 + width], accumulate=k > 0)
            for (g0, width), acc in zip(passes, accs):
                nisa.tensor_tensor(dst=res[:rows, g0 : g0 + width], data1=acc[:rows, :width],
                                   data2=cs_sb[:rows, g0 : g0 + width], op=nl.multiply)
        nisa.dma_copy(dst=out.ap(pattern=[[cols, rows], [1, cols]], offset=r0 * cols), src=res[:rows, :],
                      dge_mode=nisa.dge_mode.hwdge)
    return out
