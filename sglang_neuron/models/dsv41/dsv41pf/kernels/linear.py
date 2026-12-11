"""Row-tile GEMMs of the prefill (NKI, LNC2: program p takes rows [p M/2, (p+1) M/2)), weight-stationary: every
weight chunk [128 k, <=512 n] is loaded once per program and used by all of the program's row tiles (their
transposed, optionally act-quantized inputs stay in SBUF).

linear_kernel(x, w, quant)          y = bf16(act_quant?(x) @ w)                       (ops.linear_q / rb(x @ w))
shared_mlp_kernel(x, w1, w3, w2, L) y = bf16(act_quant(bf16(swiglu(bf16(x@w1), bf16(x@w3)))) @ w2)
                                    (layer.ffn_block's shared expert TP shard; x already act-quantized)
"""
import nki
import nki.isa as nisa
import nki.language as nl

from dsv41pf.kernels.actq import _quant_tile
from dsv41pf.kernels.lnc import sync_inputs

F32, BF16 = nl.float32, nl.bfloat16
_P = 128
NW = 512


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _tiles(M):
    half = M // 2
    pid = nl.program_id(0)
    return [(pid * half + r, min(_P, half - r)) for r in range(0, half, _P)]


def _load_xT(x, tiles, K, quant, tag):
    """x [M, K] bf16 rows of `tiles` -> xT [128 (k), T, K / 128, 128 (row)] bf16 (act_quant first if quant)."""
    T, KT = len(tiles), K // _P
    xT = _sb((_P, T, KT, _P), BF16)
    for ti, (r0, nr) in enumerate(tiles):
        xt = _sb((_P, K), BF16)
        nisa.dma_copy(dst=xt[0:nr], src=x.ap(pattern=[[K, nr], [1, K]], offset=r0 * K), name=f"{tag}_x{ti}")
        if quant:
            KC = 1024 if K % 1024 == 0 else K
            for c0 in range(0, K, KC):
                piece = _sb((_P, KC), BF16)
                nisa.tensor_copy(dst=piece[0:nr], src=xt[0:nr, c0:c0 + KC])
                y = _quant_tile(piece, nr, KC)
                nisa.tensor_copy(dst=xt[0:nr, c0:c0 + KC], src=y[0:nr])
        for kc in range(KT):
            tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:_P, 0:nr], data=xt[0:nr, kc * _P:(kc + 1) * _P])
            nisa.tensor_copy(dst=xT[0:_P, ti, kc, 0:nr], src=tp[0:_P, 0:nr])
    return xT


def _gemm(xT, w, tiles, K, N, sink, tag):
    """For each 512-column chunk n0: psum[tile] = x_tile @ w[:, n0:n0+512] (fp32), then sink(ti, n0, nw, psum)."""
    KT = K // _P
    for n0 in range(0, N, NW):
        nw = min(NW, N - n0)
        ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
        for kc in range(KT):
            wt = _sb((_P, NW), BF16)
            nisa.dma_copy(dst=wt[0:_P, 0:nw], src=w.ap(pattern=[[N, _P], [1, nw]], offset=kc * _P * N + n0),
                          name=f"{tag}_w{n0}_{kc}")
            for ti, (r0, nr) in enumerate(tiles):
                nisa.nc_matmul(dst=ps[ti][0:nr, 0:nw], stationary=xT[0:_P, ti, kc, 0:nr], moving=wt[0:_P, 0:nw])
        for ti, (r0, nr) in enumerate(tiles):
            sink(ti, r0, nr, n0, nw, ps[ti])


@nki.jit
def linear_kernel(x, w, quant: bool):
    """x [M, K] bf16, w [K, N] bf16 -> [M, N] bf16 (M % 2 == 0, K % 128 == 0; up to 8 row tiles a program)."""
    M, K = x.shape
    N = w.shape[1]
    assert M % 2 == 0 and K % _P == 0 and len(_tiles(M)) <= 8
    sync_inputs(x)
    out = nl.ndarray((M, N), dtype=BF16, buffer=nl.shared_hbm, name="linear_out")
    tiles = _tiles(M)
    xT = _load_xT(x, tiles, K, quant, "ln")

    def sink(ti, r0, nr, n0, nw, ps):
        yb = _sb((_P, NW), BF16)
        nisa.tensor_copy(dst=yb[0:nr, 0:nw], src=ps[0:nr, 0:nw])
        nisa.dma_copy(dst=out.ap(pattern=[[N, nr], [1, nw]], offset=r0 * N + n0), src=yb[0:nr, 0:nw],
                      name=f"ln_y{n0}_{ti}")

    _gemm(xT, w, tiles, K, N, sink, "ln")
    nisa.core_barrier(out, (0, 1))
    return out


@nki.jit
def shared_mlp_kernel(x, w1, w3, w2, limit: float):
    """x [M, K] bf16 (act-quantized), w1 / w3 [K, I] bf16, w2 [I, K] bf16 -> [M, K] bf16 (the TP partial)."""
    M, K = x.shape
    I = w1.shape[1]
    assert M % 2 == 0 and K % _P == 0 and I % 32 == 0 and len(_tiles(M)) <= 8
    sync_inputs(x)
    out = nl.ndarray((M, K), dtype=BF16, buffer=nl.shared_hbm, name="linear_out")
    tiles = _tiles(M)
    T = len(tiles)
    xT = _load_xT(x, tiles, K, False, "sm")
    g = _sb((_P, T, I), BF16)
    u = _sb((_P, T, I), BF16)

    def sink_to(buf):
        def sink(ti, r0, nr, n0, nw, ps):
            nisa.tensor_copy(dst=buf[0:nr, ti, n0:n0 + nw], src=ps[0:nr, 0:nw])  # bf16 rounding (rb)
        return sink

    _gemm(xT, w1, tiles, K, I, sink_to(g), "sm1")
    _gemm(xT, w3, tiles, K, I, sink_to(u), "sm3")
    # h = act_quant(bf16(silu(min(g, L)) * clamp(u, -L, L))), transposed for the down projection
    IT = -(-I // _P)
    hT = _sb((_P, T, IT, _P), BF16)
    for ti, (r0, nr) in enumerate(tiles):
        gf = _sb((_P, I))
        nisa.tensor_scalar(dst=gf[0:nr], data=g[0:nr, ti, 0:I], op0=nl.minimum, operand0=float(limit))
        sg = _sb((_P, I))
        nisa.activation(dst=sg[0:nr], op=nl.silu, data=gf[0:nr])
        uf = _sb((_P, I))
        nisa.tensor_scalar(dst=uf[0:nr], data=u[0:nr, ti, 0:I], op0=nl.minimum, operand0=float(limit), op1=nl.maximum,
                           operand1=-float(limit))
        nisa.tensor_tensor(dst=sg[0:nr], data1=sg[0:nr], data2=uf[0:nr], op=nl.multiply)
        hb = _sb((_P, I), BF16)
        nisa.tensor_copy(dst=hb[0:nr], src=sg[0:nr])
        hq = _quant_tile(hb, nr, I)
        for it in range(IT):
            ni = min(_P, I - it * _P)
            tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:ni, 0:nr], data=hq[0:nr, it * _P:it * _P + ni])
            nisa.tensor_copy(dst=hT[0:ni, ti, it, 0:nr], src=tp[0:ni, 0:nr])
    # down projection (contraction over I in 128-row chunks; the last may be partial)
    for n0 in range(0, K, NW):
        ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
        for it in range(IT):
            ni = min(_P, I - it * _P)
            wt = _sb((_P, NW), BF16)
            nisa.dma_copy(dst=wt[0:ni], src=w2.ap(pattern=[[K, ni], [1, NW]], offset=it * _P * K + n0),
                          name=f"sm2_w{n0}_{it}")
            for ti, (r0, nr) in enumerate(tiles):
                nisa.nc_matmul(dst=ps[ti][0:nr, 0:NW], stationary=hT[0:ni, ti, it, 0:nr], moving=wt[0:ni, 0:NW])
        for ti, (r0, nr) in enumerate(tiles):
            yb = _sb((_P, NW), BF16)
            nisa.tensor_copy(dst=yb[0:nr], src=ps[ti][0:nr])
            nisa.dma_copy(dst=out.ap(pattern=[[K, nr], [1, NW]], offset=r0 * K + n0), src=yb[0:nr],
                          name=f"sm_y{n0}_{ti}")
    nisa.core_barrier(out, (0, 1))
    return out
