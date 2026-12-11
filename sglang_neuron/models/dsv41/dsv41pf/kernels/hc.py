"""mHC of a sublayer on the prefill row layout (rows on partitions), NKI, LNC2 (program p: rows [p R/2, (p+1) R/2)).

hc_front_kernel (ops.hc_mixes + ops.hc_pre + ops.rmsnorm of one sublayer, the reference's math in fp32):
    flat = h.flatten(1) (fp32) [R, 4 D];  m = (flat @ fn) * rsqrt(mean(flat^2) + eps)      fn [4 D, 24] fp32
    pre_next = sigmoid(m[:4] s0 + b[:4]) + hc_eps ; post = 2 sigmoid(m[4:8] s1 + b[4:8])
    comb = softmax_k(m[8:] s2 + b[8:]) + hc_eps ; comb /= colsum + hc_eps ; 19 x (rowsum, colsum)   [R, 4 (i), 4 (j)]
    x = bf16(rmsnorm(bf16(sum_s pre_prev_s h_s)) * w)
  -> x [R, D] bf16, mix [R, 24] fp32 (pre_next | post | comb row-major).
  flat @ fn runs on the PE: bf16 transposes of the h tile (exact), fp32 matmuls accumulated in PSUM.
hc_post_kernel (ops.hc_post): new_j = bf16(post_j y + sum_i comb[i, j] h_i) -> [R, 4, D] bf16.
"""
import nki
import nki.isa as nisa
import nki.language as nl

from dsv41pf.kernels.lnc import sync_inputs

F32, BF16 = nl.float32, nl.bfloat16
_P = 128
HC = 4
NMIX = (2 + HC) * HC
KENTRY_SYNC = __import__("os").environ.get("DSV41PF_KENTRY_SYNC", "1") == "1"


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _entry_sync(*outs):
    """Both programs reach the kernel before either writes an output (DSV41PF_KENTRY_SYNC, default on): LNC2 runs
    the two halves of the preceding XLA op on the two cores, and a buffer XLA reuses for this kernel's output may
    still be read by the other core."""
    if KENTRY_SYNC:
        for o in outs:
            nisa.core_barrier(o, (0, 1))


def _row_tiles(R):
    half = R // 2
    pid = nl.program_id(0)
    base = pid * half
    return [(base + r0, min(_P, half - r0)) for r0 in range(0, half, _P)]


@nki.jit
def hc_front_kernel(h, pre_prev, fn, scale, base, normw, eps: float, hc_eps: float, iters: int):
    """h [R, 4 D] bf16 (flat streams), pre_prev [R, 4] fp32, fn [4 D, 24] fp32, scale [1, 3] fp32, base [1, 24] fp32, normw [1, D]
    fp32 -> x [R, D] bf16, mix [R, 24] fp32."""
    R, W = h.shape
    D = normw.shape[1]
    n = W // D
    NC = W // _P
    assert R % 2 == 0 and W % _P == 0
    sync_inputs(h, pre_prev)
    x_out = nl.ndarray((R, D), dtype=BF16, buffer=nl.shared_hbm, name="hc_x_out")
    mix_out = nl.ndarray((R, NMIX), dtype=F32, buffer=nl.shared_hbm, name="hc_mix_out")
    _entry_sync(x_out, mix_out)
    # constants: fn as [128, NC, 24] (chunk c: rows c 128 .. c 128 + 127), scale / base / norm broadcast to all rows
    fn_sb = _sb((_P, NC, NMIX))
    nisa.dma_copy(dst=fn_sb, src=fn.ap(pattern=[[NMIX, _P], [_P * NMIX, NC], [1, NMIX]], offset=0), name="hf_fn")
    sc = _sb((_P, 3))
    nisa.dma_copy(dst=sc, src=scale.ap(pattern=[[0, _P], [1, 3]], offset=0), name="hf_sc")
    bs = _sb((_P, NMIX))
    nisa.dma_copy(dst=bs, src=base.ap(pattern=[[0, _P], [1, NMIX]], offset=0), name="hf_bs")
    nw = _sb((_P, D))
    nisa.dma_copy(dst=nw, src=normw.ap(pattern=[[0, _P], [1, D]], offset=0), name="hf_nw")
    for ti, (r0, nr) in enumerate(_row_tiles(R)):
        ht = _sb((_P, n, D), BF16)
        nisa.dma_copy(dst=ht[0:nr], src=h.ap(pattern=[[W, nr], [1, W]], offset=r0 * W), name=f"hf_h{ti}")
        pp = _sb((_P, n))
        nisa.dma_copy(dst=pp[0:nr], src=pre_prev.ap(pattern=[[n, nr], [1, n]], offset=r0 * n), name=f"hf_pp{ti}")
        hflat = ht.reshape((_P, W))
        # ---- m = flat @ fn (PE, fp32)
        mps = nl.ndarray((_P, NMIX), dtype=F32, buffer=nl.psum)
        for c in range(NC):
            tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:_P, 0:nr], data=hflat[0:nr, c * _P:(c + 1) * _P])
            hT = _sb((_P, _P))
            nisa.tensor_copy(dst=hT[0:_P, 0:nr], src=tp[0:_P, 0:nr])
            nisa.nc_matmul(dst=mps[0:nr, 0:NMIX], stationary=hT[0:_P, 0:nr], moving=fn_sb[0:_P, c, 0:NMIX])
        m = _sb((_P, NMIX))
        nisa.tensor_copy(dst=m[0:nr], src=mps[0:nr])
        # ---- rsqrt(mean(flat^2) + eps), in D-wide pieces
        part = _sb((_P, n))
        sq = _sb((_P, D))
        for s in range(n):
            nisa.tensor_tensor(dst=sq[0:nr], data1=ht[0:nr, s, 0:D], data2=ht[0:nr, s, 0:D], op=nl.multiply)
            nisa.tensor_reduce(dst=part[0:nr, s:s + 1], op=nl.add, data=sq[0:nr], axis=1, keepdims=True)
        rs = _sb((_P, 1))
        nisa.tensor_reduce(dst=rs[0:nr], op=nl.add, data=part[0:nr], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=rs[0:nr], data=rs[0:nr], op0=nl.multiply, operand0=1.0 / W, op1=nl.add, operand1=eps)
        nisa.activation(dst=rs[0:nr], op=nl.rsqrt, data=rs[0:nr])
        nisa.tensor_scalar(dst=m[0:nr], data=m[0:nr], op0=nl.multiply, operand0=rs[0:nr])
        # ---- affine, pre / post / comb
        g = _sb((_P, NMIX))
        for k, (a, b) in enumerate(((0, HC), (HC, 2 * HC), (2 * HC, NMIX))):
            nisa.tensor_scalar(dst=g[0:nr, a:b], data=m[0:nr, a:b], op0=nl.multiply, operand0=sc[0:nr, k:k + 1])
        nisa.tensor_tensor(dst=g[0:nr], data1=g[0:nr], data2=bs[0:nr], op=nl.add)
        mix = _sb((_P, NMIX))
        nisa.activation(dst=mix[0:nr, 0:HC], op=nl.sigmoid, data=g[0:nr, 0:HC])
        nisa.tensor_scalar(dst=mix[0:nr, 0:HC], data=mix[0:nr, 0:HC], op0=nl.add, operand0=hc_eps)
        nisa.activation(dst=mix[0:nr, HC:2 * HC], op=nl.sigmoid, data=g[0:nr, HC:2 * HC])
        nisa.tensor_scalar(dst=mix[0:nr, HC:2 * HC], data=mix[0:nr, HC:2 * HC], op0=nl.multiply, operand0=2.0)
        cb = _sb((_P, HC, HC))
        nisa.tensor_copy(dst=cb[0:nr].reshape((nr, HC * HC)), src=g[0:nr, 2 * HC:NMIX])
        mx = _sb((_P, HC, 1))
        nisa.tensor_reduce(dst=mx[0:nr], op=nl.maximum, data=cb[0:nr], axis=2, keepdims=True)
        nisa.tensor_tensor(dst=cb[0:nr], data1=cb[0:nr], data2=mx[0:nr].broadcast(2, HC), op=nl.subtract)
        nisa.activation(dst=cb[0:nr], op=nl.exp, data=cb[0:nr])
        rsum = _sb((_P, HC, 1))
        nisa.tensor_reduce(dst=rsum[0:nr], op=nl.add, data=cb[0:nr], axis=2, keepdims=True)
        nisa.reciprocal(dst=rsum[0:nr], data=rsum[0:nr])  # (tensor_tensor divide fails ISA validation)
        nisa.tensor_tensor(dst=cb[0:nr], data1=cb[0:nr], data2=rsum[0:nr].broadcast(2, HC), op=nl.multiply)
        nisa.tensor_scalar(dst=cb[0:nr], data=cb[0:nr], op0=nl.add, operand0=hc_eps)
        csum = _sb((_P, 1, HC))

        def _colnorm():
            nisa.tensor_tensor(dst=csum[0:nr, 0, 0:HC], data1=cb[0:nr, 0, 0:HC], data2=cb[0:nr, 1, 0:HC], op=nl.add)
            for i in range(2, HC):
                nisa.tensor_tensor(dst=csum[0:nr, 0, 0:HC], data1=csum[0:nr, 0, 0:HC], data2=cb[0:nr, i, 0:HC],
                                   op=nl.add)
            nisa.tensor_scalar(dst=csum[0:nr], data=csum[0:nr], op0=nl.add, operand0=hc_eps)
            nisa.reciprocal(dst=csum[0:nr], data=csum[0:nr])
            nisa.tensor_tensor(dst=cb[0:nr], data1=cb[0:nr], data2=csum[0:nr].broadcast(1, HC), op=nl.multiply)

        def _rownorm():
            nisa.tensor_reduce(dst=rsum[0:nr], op=nl.add, data=cb[0:nr], axis=2, keepdims=True)
            nisa.tensor_scalar(dst=rsum[0:nr], data=rsum[0:nr], op0=nl.add, operand0=hc_eps)
            nisa.reciprocal(dst=rsum[0:nr], data=rsum[0:nr])
            nisa.tensor_tensor(dst=cb[0:nr], data1=cb[0:nr], data2=rsum[0:nr].broadcast(2, HC), op=nl.multiply)

        _colnorm()
        for _ in range(iters - 1):
            _rownorm()
            _colnorm()
        nisa.tensor_copy(dst=mix[0:nr, 2 * HC:NMIX], src=cb[0:nr].reshape((nr, HC * HC)))
        nisa.dma_copy(dst=mix_out.ap(pattern=[[NMIX, nr], [1, NMIX]], offset=r0 * NMIX), src=mix[0:nr],
                      name=f"hf_mix{ti}")
        # ---- x = rmsnorm(bf16(sum_s pre_prev_s h_s)) * w
        acc = _sb((_P, D))
        nisa.tensor_scalar(dst=acc[0:nr], data=ht[0:nr, 0, 0:D], op0=nl.multiply, operand0=pp[0:nr, 0:1])
        for s in range(1, n):
            nisa.scalar_tensor_tensor(dst=acc[0:nr], data=ht[0:nr, s, 0:D], op0=nl.multiply, operand0=pp[0:nr, s:s + 1],
                                      op1=nl.add, operand1=acc[0:nr])
        xb = _sb((_P, D), BF16)
        nisa.tensor_copy(dst=xb[0:nr], src=acc[0:nr])  # hc_pre output (bf16)
        nisa.tensor_copy(dst=acc[0:nr], src=xb[0:nr])
        nisa.tensor_tensor(dst=sq[0:nr], data1=acc[0:nr], data2=acc[0:nr], op=nl.multiply)
        vr = _sb((_P, 1))
        nisa.tensor_reduce(dst=vr[0:nr], op=nl.add, data=sq[0:nr], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=vr[0:nr], data=vr[0:nr], op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=eps)
        nisa.activation(dst=vr[0:nr], op=nl.rsqrt, data=vr[0:nr])
        nisa.tensor_scalar(dst=acc[0:nr], data=acc[0:nr], op0=nl.multiply, operand0=vr[0:nr])
        nisa.tensor_tensor(dst=acc[0:nr], data1=acc[0:nr], data2=nw[0:nr], op=nl.multiply)
        nisa.tensor_copy(dst=xb[0:nr], src=acc[0:nr])
        nisa.dma_copy(dst=x_out.ap(pattern=[[D, nr], [1, D]], offset=r0 * D), src=xb[0:nr], name=f"hf_x{ti}")
    nisa.core_barrier(x_out, (0, 1))
    nisa.core_barrier(mix_out, (0, 1))
    return x_out, mix_out


@nki.jit
def hc_post_kernel(y, h, mix):
    """y [R, D] bf16, h [R, 4 D] bf16 (the streams flat: 2D in and out, XLA re-lays out 3D custom-call operands),
    mix [R, 24] fp32 (post at 4:8, comb at 8:24) -> [R, 4 D] bf16.
    In column halves: fp32 copies of the inputs on ACT, the 5 multiply-adds of output stream j on DVE (j even) /
    Pool (j odd)."""
    R, W = h.shape
    D = y.shape[1]
    n = W // D
    DH = D // 2
    sync_inputs(y, h, mix)
    out = nl.ndarray((R, W), dtype=BF16, buffer=nl.shared_hbm, name="hc_out")
    _entry_sync(out)
    for ti, (r0, nr) in enumerate(_row_tiles(R)):
        mx = _sb((_P, NMIX))
        nisa.dma_copy(dst=mx[0:nr], src=mix.ap(pattern=[[NMIX, nr], [1, NMIX]], offset=r0 * NMIX), dge_mode=nisa.dge_mode.hwdge, name=f"hp_m{ti}")
        for c0 in (0, DH):
            ht = _sb((_P, n, DH), BF16)
            nisa.dma_copy(dst=ht[0:nr], src=h.ap(pattern=[[W, nr], [D, n], [1, DH]], offset=r0 * W + c0),
                          dge_mode=nisa.dge_mode.hwdge, name=f"hp_h{ti}_{c0}")
            yt = _sb((_P, DH), BF16)
            nisa.dma_copy(dst=yt[0:nr], src=y.ap(pattern=[[D, nr], [1, DH]], offset=r0 * D + c0), dge_mode=nisa.dge_mode.hwdge, name=f"hp_y{ti}_{c0}")
            hf = _sb((_P, n, DH))
            for i in range(n):
                nisa.tensor_copy(dst=hf[0:nr, i, 0:DH], src=ht[0:nr, i, 0:DH], engine=nisa.scalar_engine)
            yf = _sb((_P, DH))
            nisa.tensor_copy(dst=yf[0:nr], src=yt[0:nr], engine=nisa.scalar_engine)
            ob = _sb((_P, n, DH), BF16)
            for j in range(n):
                eng = nisa.vector_engine if j % 2 == 0 else nisa.gpsimd_engine
                acc = _sb((_P, DH))
                nisa.tensor_scalar(dst=acc[0:nr], data=yf[0:nr], op0=nl.multiply,
                                   operand0=mx[0:nr, HC + j:HC + j + 1], engine=eng)
                for i in range(n):
                    c = 2 * HC + i * HC + j
                    nisa.scalar_tensor_tensor(dst=acc[0:nr] if i < n - 1 else ob[0:nr, j, 0:DH],
                                              data=hf[0:nr, i, 0:DH], op0=nl.multiply, operand0=mx[0:nr, c:c + 1],
                                              op1=nl.add, operand1=acc[0:nr])
            nisa.dma_copy(dst=out.ap(pattern=[[W, nr], [D, n], [1, DH]], offset=r0 * W + c0), src=ob[0:nr],
                          dge_mode=nisa.dge_mode.hwdge, name=f"hp_o{ti}_{c0}")
    nisa.core_barrier(out, (0, 1))
    return out
