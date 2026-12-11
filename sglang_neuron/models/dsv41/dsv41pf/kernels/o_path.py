"""Attention output path on the CP rows (NKI, LNC2: program p takes rows [p Q/2, (p+1) Q/2)):

    og[:, g] = bf16(o[:, g] @ wo_a[g])           o [Q, G, 4096] bf16 (this TP rank's heads after the a2a), G = 2
    y = bf16(act_quant(og.flatten) @ wo_b)       [Q, 5120] bf16 (the TP partial; the caller reduce-scatters)
(layer.attn_block's o-path). Weight-stationary order: each weight chunk is loaded once per program and used by all
of the program's row tiles (their transposed inputs stay in SBUF).
"""
import nki
import nki.isa as nisa
import nki.language as nl

from dsv41pf.kernels.lnc import sync_inputs

from dsv41pf.kernels.actq import _quant_tile
from dsv41pf.kernels.hc import _entry_sync

F32, BF16 = nl.float32, nl.bfloat16
_P = 128
NW = 512


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


@nki.jit
def o_path_kernel(o, wo_a, wo_b):
    """o [Q, G * DA] bf16, wo_a [G, DA, NA] bf16, wo_b [G * NA, NB] bf16 -> [Q, NB] bf16."""
    Q, GD = o.shape
    G, DA, NA = wo_a.shape
    NB = wo_b.shape[1]
    KB = G * NA
    assert GD == G * DA and Q % 2 == 0 and DA % _P == 0 and NA % NW == 0 and NB % NW == 0 and KB % 1024 == 0
    half = Q // 2
    pid = nl.program_id(0)
    tiles = [(pid * half + r, min(_P, half - r)) for r in range(0, half, _P)]
    T = len(tiles)
    sync_inputs(o)
    out = nl.ndarray((Q, NB), dtype=BF16, buffer=nl.shared_hbm, name="o_path_out")
    _entry_sync(out)
    KA = DA // _P
    # og (bf16, act-quantized next) for every tile of the program: [P, T, KB]
    og = _sb((_P, T, KB), BF16)
    for g in range(G):
        oT = _sb((_P, T, KA, _P), BF16)  # o[:, g] transposed: [k, tile, k-chunk, row]
        for ti, (r0, nr) in enumerate(tiles):
            ot = _sb((_P, DA), BF16)
            nisa.dma_copy(dst=ot[0:nr], src=o.ap(pattern=[[GD, nr], [1, DA]], offset=r0 * GD + g * DA),
                          name=f"op_o{g}_{ti}")
            for kc in range(KA):
                tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:_P, 0:nr], data=ot[0:nr, kc * _P:(kc + 1) * _P])
                nisa.tensor_copy(dst=oT[0:_P, ti, kc, 0:nr], src=tp[0:_P, 0:nr])
        for n0 in range(0, NA, NW):
            ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
            for kc in range(KA):
                w = _sb((_P, NW), BF16)
                nisa.dma_copy(dst=w, src=wo_a.ap(pattern=[[NA, _P], [1, NW]], offset=g * DA * NA + kc * _P * NA + n0),
                              name=f"op_wa{g}_{n0}_{kc}")
                for ti, (r0, nr) in enumerate(tiles):
                    nisa.nc_matmul(dst=ps[ti][0:nr, 0:NW], stationary=oT[0:_P, ti, kc, 0:nr], moving=w)
            for ti, (r0, nr) in enumerate(tiles):
                nisa.tensor_copy(dst=og[0:nr, ti, g * NA + n0:g * NA + n0 + NW], src=ps[ti][0:nr, 0:NW])
    # act_quant(og) and its transpose [k, tile, k-chunk, row]
    KBC = KB // _P
    ogT = _sb((_P, T, KBC, _P), BF16)
    for ti, (r0, nr) in enumerate(tiles):
        for c0 in range(0, KB, 1024):
            piece = _sb((_P, 1024), BF16)
            nisa.tensor_copy(dst=piece[0:nr], src=og[0:nr, ti, c0:c0 + 1024])
            y = _quant_tile(piece, nr, 1024)
            for j in range(1024 // _P):
                kc = (c0 // _P) + j
                tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:_P, 0:nr], data=y[0:nr, j * _P:(j + 1) * _P])
                nisa.tensor_copy(dst=ogT[0:_P, ti, kc, 0:nr], src=tp[0:_P, 0:nr])
    for n0 in range(0, NB, NW):
        ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
        for kc in range(KBC):
            w = _sb((_P, NW), BF16)
            nisa.dma_copy(dst=w, src=wo_b.ap(pattern=[[NB, _P], [1, NW]], offset=kc * _P * NB + n0),
                          name=f"op_wb{n0}_{kc}")
            for ti, (r0, nr) in enumerate(tiles):
                nisa.nc_matmul(dst=ps[ti][0:nr, 0:NW], stationary=ogT[0:_P, ti, kc, 0:nr], moving=w)
        for ti, (r0, nr) in enumerate(tiles):
            yb = _sb((_P, NW), BF16)
            nisa.tensor_copy(dst=yb[0:nr], src=ps[ti][0:nr, 0:NW])
            nisa.dma_copy(dst=out.ap(pattern=[[NB, nr], [1, NW]], offset=r0 * NB + n0), src=yb[0:nr],
                          name=f"op_y{n0}_{ti}")
    nisa.core_barrier(out, (0, 1))
    return out
