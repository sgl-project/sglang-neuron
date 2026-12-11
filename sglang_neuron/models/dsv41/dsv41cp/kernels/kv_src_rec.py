"""FP8 KV records emitted AT the quantization point (no re-derivation of codes from bf16 rows).

kv_src_rec_kernel = dsv41pf/kernels/kv_src.kv_src_kernel with the two fake-quant outputs replaced by their records
(contract v1 / v1.1):
* comp [G, 288] bf16-typed: 512 e4m3fn code bytes (the e2m1 grid value of the quantizer, sign of x) + 32 bf16 per-16
  scales (the quantizer's own s). The code byte is accumulated in the quantizer's own grid-step loop (code deltas
  0x30, 8, 4, 4, 4, 4, 4), so it is exact by construction (no compare / decode check).
* idx [G / 16, 1056] bf16-typed IDX2 tiles: [8 key pairs][128 d][2] code bytes + 16 fp32 row scales. Writer rule
  (v1.1): code = key * 2^5 when every element of the row is exact there (|code| <= 240), else the row's own scale
  2^ceil(log2(rowmax / 224)). The codes come from an fp8 cast of the exactly scaled value (pow2 multiply: exact);
  exactness is read back from the cast.
* flags [G, 2] fp32: (own-scale row, non-exact row) per key (the writer counters; v1.2's fallback flag).
Bytes are built as 16-bit words in fp32 (integers < 2^16, exact) and stored through uint16 tiles viewed as bf16.
"""
import nki
import nki.isa as nisa
import nki.language as nl

from dsv41pf.kernels.attn_front import _rmsnorm_rows
from dsv41pf.kernels.fq import _pow2, fp4_tile, rne
from dsv41pf.kernels.kv_src import GRID, NC, NI, _P, _rope_tail
from dsv41pf.kernels.linear import _gemm
from dsv41pf.kernels.lnc import sync_inputs

F32, BF16, U16, U8, I32 = nl.float32, nl.bfloat16, nl.uint16, nl.uint8, nl.int32
F8 = nl.float8_e4m3
KB = 16  # IDX2 tile keys
CREC = 288  # comp record, 16-bit words
IREC = 66 * KB  # idx tile record, 16-bit words
CODE_D = (0x30, 8, 4, 4, 4, 4, 4)  # e4m3fn code of GRID[k + 1] minus that of GRID[k]


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def comp_rec_tile(xt, rows, K=NC, block=16):
    """fp4_e4m3_fq of bf16 xt[0:rows, 0:K] (dsv41pf kv_src.fp4_e4m3_tile's math) -> uint16 record tile [rows, 288]."""
    nb = K // block
    xf = _sb((rows, nb, block))
    nisa.tensor_copy(dst=xf.reshape((rows, K)), src=xt[0:rows, 0:K])
    a = _sb((rows, nb, block))
    nisa.activation(dst=a, op=nl.abs, data=xf)
    amax = _sb((rows, nb, 1))
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=a, axis=2, keepdims=True)
    nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=6.0 * 2.0 ** -9)
    v = _sb((rows, nb, 1))
    nisa.tensor_scalar(dst=v, data=amax, op0=nl.multiply, operand0=1.0 / 6.0)
    vc = _sb((rows, nb, 1))
    nisa.tensor_scalar(dst=vc, data=v, op0=nl.maximum, operand0=2.0 ** -6)
    q2 = _sb((rows, nb, 1))
    _pow2(q2, vc)
    iq = _sb((rows, nb, 1))
    nisa.reciprocal(dst=iq, data=q2)
    s = _sb((rows, nb, 1))
    nisa.tensor_tensor(dst=s, data1=v, data2=iq, op=nl.multiply)
    nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=8.0)
    rne(s, s)
    nisa.tensor_tensor(dst=s, data1=s, data2=q2, op=nl.multiply)
    nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=0.125)
    # the grid-step loop of the quantizer, accumulating the e4m3fn code byte (magnitude) instead of the grid value
    code = _sb((rows, nb // 2, 2 * block))  # [rows, 256 pairs, 2] after the reshape below
    cflat = code.reshape((rows, nb, block))
    nisa.memset(dst=cflat, value=0.0)
    m = _sb((rows, nb, 1))
    up = _sb((rows, nb, block))
    eq = _sb((rows, nb, block))
    for k in range(7):
        nisa.tensor_scalar(dst=m, data=s, op0=nl.multiply, operand0=(GRID[k] + GRID[k + 1]) * 0.5)
        mb = m.broadcast(2, block)
        nisa.tensor_tensor(dst=up, data1=a, data2=mb, op=nl.greater)
        if (k + 1) % 2 == 0:
            nisa.tensor_tensor(dst=eq, data1=a, data2=mb, op=nl.equal)
            nisa.tensor_tensor(dst=up, data1=up, data2=eq, op=nl.add)
        nisa.scalar_tensor_tensor(dst=cflat, data=up, op0=nl.multiply, operand0=float(CODE_D[k]), op1=nl.add,
                                  operand1=cflat)
    # sign bit: + 128 [x < 0] (the quantizer's sign: q * (1 - 2 [x < 0]); -0 there is code 0x80, as the bf16 row's)
    sg = _sb((rows, nb, block))
    nisa.tensor_scalar(dst=sg, data=xf, op0=nl.less, operand0=0.0, op1=nl.multiply, operand1=128.0)
    nisa.tensor_tensor(dst=cflat, data1=cflat, data2=sg, op=nl.add)
    # 16-bit words: byte 2i | byte 2i+1 << 8 (little-endian)
    pairs = code.reshape((rows, K // 2, 2))
    w = _sb((rows, K // 2))
    nisa.scalar_tensor_tensor(dst=w, data=pairs[0:rows, 0:K // 2, 1], op0=nl.multiply, operand0=256.0, op1=nl.add,
                              operand1=pairs[0:rows, 0:K // 2, 0])
    rec = _sb((rows, CREC), U16)
    nisa.tensor_copy(dst=rec[0:rows, 0:K // 2], src=w)
    sbf = _sb((rows, nb), BF16)
    nisa.tensor_copy(dst=sbf, src=s.reshape((rows, nb)))
    nisa.tensor_copy(dst=rec[0:rows, K // 2:CREC], src=sbf.view(U16))
    return rec


def idx_codes_tile(iy, rows):
    """bf16 keys iy[0:rows, 0:128] (fp4_tile output) -> (codes fp32 [rows, 128] in 0..255, scale-word hi fp32
    [rows, 1] (fp32 bits >> 16 of the row scale; low word 0), flags fp32 [rows, 2] = (own scale, non-exact))."""
    y = _sb((rows, NI))
    nisa.tensor_copy(dst=y, src=iy[0:rows, 0:NI])
    # under 2^-5: v5 = y * 32 (exact), cast, read back
    v5 = _sb((rows, NI))
    nisa.tensor_scalar(dst=v5, data=y, op0=nl.multiply, operand0=32.0)
    c5 = _sb((rows, NI), F8)
    nisa.tensor_copy(dst=c5, src=v5)
    b5 = _sb((rows, NI))
    nisa.tensor_copy(dst=b5, src=c5)
    e5 = _sb((rows, NI))
    nisa.tensor_tensor(dst=e5, data1=b5, data2=v5, op=nl.equal)
    ok = _sb((rows, 1))
    nisa.tensor_reduce(dst=ok, op=nl.minimum, data=e5, axis=1, keepdims=True)
    # own scale: sc = 2^ceil(log2(a / 224)), a = row amax (1 for a zero row)
    ab = _sb((rows, NI))
    nisa.activation(dst=ab, op=nl.abs, data=y)
    am = _sb((rows, 1))
    nisa.tensor_reduce(dst=am, op=nl.maximum, data=ab, axis=1, keepdims=True)
    z = _sb((rows, 1))
    nisa.tensor_scalar(dst=z, data=am, op0=nl.equal, operand0=0.0)
    nisa.tensor_tensor(dst=am, data1=am, data2=z, op=nl.add)  # zero row -> 1
    r = _sb((rows, 1))
    nisa.tensor_scalar(dst=r, data=am, op0=nl.multiply, operand0=1.0 / 224.0)
    p = _sb((rows, 1))
    _pow2(p, r)  # 2^floor(log2 r)
    lt = _sb((rows, 1))
    nisa.tensor_tensor(dst=lt, data1=p, data2=r, op=nl.less)  # p < r -> 2p
    nisa.tensor_scalar(dst=lt, data=lt, op0=nl.add, operand0=1.0)
    sc = _sb((rows, 1))
    nisa.tensor_tensor(dst=sc, data1=p, data2=lt, op=nl.multiply)
    isc = _sb((rows, 1))
    nisa.reciprocal(dst=isc, data=sc)  # exact: pow2
    vo = _sb((rows, NI))
    nisa.tensor_tensor(dst=vo, data1=y, data2=isc.broadcast(1, NI), op=nl.multiply)
    co = _sb((rows, NI), F8)
    nisa.tensor_copy(dst=co, src=vo)
    bo = _sb((rows, NI))
    nisa.tensor_copy(dst=bo, src=co)
    eo = _sb((rows, NI))
    nisa.tensor_tensor(dst=eo, data1=bo, data2=vo, op=nl.equal)
    oko = _sb((rows, 1))
    nisa.tensor_reduce(dst=oko, op=nl.minimum, data=eo, axis=1, keepdims=True)
    # byte values of both casts, select per row: c = co + ok (c5 - co)
    u5 = _sb((rows, NI))
    nisa.tensor_copy(dst=u5, src=c5.view(U8))
    uo = _sb((rows, NI))
    nisa.tensor_copy(dst=uo, src=co.view(U8))
    dc = _sb((rows, NI))
    nisa.tensor_tensor(dst=dc, data1=u5, data2=uo, op=nl.subtract)
    c = _sb((rows, NI))
    nisa.scalar_tensor_tensor(dst=c, data=dc, op0=nl.multiply, operand0=ok, op1=nl.add, operand1=uo)
    # row scale fp32 = ok ? 2^-5 : sc; its bits are (E << 23) -> high word E << 7 = bits / 2^16 (exact in fp32)
    d = _sb((rows, 1))
    nisa.tensor_scalar(dst=d, data=sc, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=2.0 ** -5)
    rs = _sb((rows, 1))
    nisa.scalar_tensor_tensor(dst=rs, data=d, op0=nl.multiply, operand0=ok, op1=nl.add, operand1=sc)
    rbits = _sb((rows, 1), I32)
    nisa.tensor_scalar(dst=rbits, data=rs.view(I32), op0=nl.bitwise_and, operand0=0x7F800000)
    hi = _sb((rows, 1))
    nisa.tensor_copy(dst=hi, src=rbits)
    nisa.tensor_scalar(dst=hi, data=hi, op0=nl.multiply, operand0=2.0 ** -16)
    # flags: own = 1 - ok; non-exact = own * (1 - oko)
    fl = _sb((rows, 2))
    nisa.tensor_scalar(dst=fl[0:rows, 0:1], data=ok, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    nb_ = _sb((rows, 1))
    nisa.tensor_scalar(dst=nb_, data=oko, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=fl[0:rows, 1:2], data1=nb_, data2=fl[0:rows, 0:1], op=nl.multiply)
    return c, hi, fl


@nki.jit
def kv_src_rec_kernel(x, wkv, wgate, cmp_norm, idx_wk, idx_knorm, cos, sin, eps: float):
    """As dsv41pf kv_src_kernel -> comp records [G, 288] bf16, idx tiles [G / 16, 1056] bf16, flags [G, 2] fp32,
    carry [R, 1024] fp32."""
    R, K = x.shape
    G = R // 2
    assert R % 4 == 0 and K % _P == 0 and wkv.shape[1] == NC and idx_wk.shape[1] == NI
    half = G // 2
    assert half % KB == 0, "each LNC program's keys must be whole IDX2 tiles"
    KT = K // _P
    sync_inputs(x, cos, sin)
    crec_out = nl.ndarray((G, CREC), dtype=BF16, buffer=nl.shared_hbm, name="kv_src_crec_out")
    irec_out = nl.ndarray((G // KB, IREC), dtype=BF16, buffer=nl.shared_hbm, name="kv_src_irec_out")
    flags_out = nl.ndarray((G, 2), dtype=F32, buffer=nl.shared_hbm, name="kv_src_flags_out")
    carry = nl.ndarray((R, 2 * NC), dtype=F32, buffer=nl.shared_hbm, name="kv_src_rec_carry")
    pid = nl.program_id(0)
    gtiles = [(pid * half + g, min(_P, half - g)) for g in range(0, half, _P)]
    T = len(gtiles)
    xT = _sb((_P, 2 * T, KT, _P), BF16)
    for par in range(2):
        for ti, (g0, ng) in enumerate(gtiles):
            xt = _sb((_P, K), BF16)
            nisa.dma_copy(dst=xt[0:ng], src=x.ap(pattern=[[2 * K, ng], [1, K]], offset=(2 * g0 + par) * K),
                          name=f"kr_x{par}_{ti}")
            for kc in range(KT):
                tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:_P, 0:ng], data=xt[0:ng, kc * _P:(kc + 1) * _P])
                nisa.tensor_copy(dst=xT[0:_P, par * T + ti, kc, 0:ng], src=tp[0:_P, 0:ng])
    vt = [gt for gt in gtiles] + [gt for gt in gtiles]
    kvs = _sb((_P, 2 * T, NC))
    scs = _sb((_P, 2 * T, NC))

    def sink_to(buf, col):
        def sink(vi, g0, ng, n0, nw, ps):
            nisa.tensor_copy(dst=buf[0:ng, vi, 0:NC], src=ps[0:ng, 0:NC])
            par = vi // T
            nisa.dma_copy(dst=carry.ap(pattern=[[4 * NC, ng], [1, NC]], offset=(2 * g0 + par) * 2 * NC + col),
                          src=buf[0:ng, vi, 0:NC], name=f"kr_c{col}_{vi}")
        return sink

    _gemm(xT, wkv, vt, K, NC, sink_to(kvs, 0), "kr_kv")
    _gemm(xT, wgate, vt, K, NC, sink_to(scs, NC), "kr_sc")
    cw = _sb((_P, NC))
    nisa.dma_copy(dst=cw, src=cmp_norm.ap(pattern=[[0, _P], [1, NC]], offset=0), name="kr_cw")
    kw = _sb((_P, NI))
    nisa.dma_copy(dst=kw, src=idx_knorm.ap(pattern=[[0, _P], [1, NI]], offset=0), name="kr_kw")
    wk = _sb((_P, NC // _P, NI), BF16)
    nisa.dma_copy(dst=wk, src=idx_wk.ap(pattern=[[NI, _P], [_P * NI, NC // _P], [1, NI]], offset=0), name="kr_wk")
    for ti, (g0, ng) in enumerate(gtiles):
        e, o = ti, T + ti
        mx = _sb((_P, NC))
        nisa.tensor_tensor(dst=mx[0:ng], data1=scs[0:ng, e], data2=scs[0:ng, o], op=nl.maximum)
        ee = _sb((_P, NC))
        eo = _sb((_P, NC))
        nisa.tensor_tensor(dst=ee[0:ng], data1=scs[0:ng, e], data2=mx[0:ng], op=nl.subtract)
        nisa.activation(dst=ee[0:ng], op=nl.exp, data=ee[0:ng])
        nisa.tensor_tensor(dst=eo[0:ng], data1=scs[0:ng, o], data2=mx[0:ng], op=nl.subtract)
        nisa.activation(dst=eo[0:ng], op=nl.exp, data=eo[0:ng])
        den = _sb((_P, NC))
        nisa.tensor_tensor(dst=den[0:ng], data1=ee[0:ng], data2=eo[0:ng], op=nl.add)
        nisa.reciprocal(dst=den[0:ng], data=den[0:ng])
        nisa.tensor_tensor(dst=ee[0:ng], data1=ee[0:ng], data2=den[0:ng], op=nl.multiply)
        nisa.tensor_tensor(dst=eo[0:ng], data1=eo[0:ng], data2=den[0:ng], op=nl.multiply)
        pe = _sb((_P, NC))
        nisa.tensor_tensor(dst=pe[0:ng], data1=kvs[0:ng, e], data2=ee[0:ng], op=nl.multiply)
        nisa.tensor_tensor(dst=eo[0:ng], data1=kvs[0:ng, o], data2=eo[0:ng], op=nl.multiply)
        nisa.tensor_tensor(dst=pe[0:ng], data1=pe[0:ng], data2=eo[0:ng], op=nl.add)
        lat = _sb((_P, NC), BF16)
        nisa.tensor_copy(dst=lat[0:ng], src=pe[0:ng])
        _rmsnorm_rows(lat, cw, ng, NC, eps)
        cs = _sb((_P, 32))
        sn = _sb((_P, 32))
        nisa.dma_copy(dst=cs[0:ng], src=cos.ap(pattern=[[32, ng], [1, 32]], offset=g0 * 32), name=f"kr_cs{ti}")
        nisa.dma_copy(dst=sn[0:ng], src=sin.ap(pattern=[[32, ng], [1, 32]], offset=g0 * 32), name=f"kr_sn{ti}")
        latT = _sb((_P, NC // _P, _P), BF16)
        for kc in range(NC // _P):
            tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:_P, 0:ng], data=lat[0:ng, kc * _P:(kc + 1) * _P])
            nisa.tensor_copy(dst=latT[0:_P, kc, 0:ng], src=tp[0:_P, 0:ng])
        pk = nl.ndarray((_P, NI), dtype=F32, buffer=nl.psum)
        for kc in range(NC // _P):
            nisa.nc_matmul(dst=pk[0:ng, 0:NI], stationary=latT[0:_P, kc, 0:ng], moving=wk[0:_P, kc, 0:NI])
        ikb = _sb((_P, NI), BF16)
        nisa.tensor_copy(dst=ikb[0:ng], src=pk[0:ng])
        _rmsnorm_rows(ikb, kw, ng, NI, eps)
        _rope_tail(ikb, NI, cs[0:ng], sn[0:ng], ng)
        iy = fp4_tile(ikb, ng, NI)
        # ---- idx records: codes / scale words / flags; key pairs from the transposed codes ----
        c, hi, fl = idx_codes_tile(iy, ng)
        nisa.dma_copy(dst=flags_out.ap(pattern=[[2, ng], [1, 2]], offset=g0 * 2), src=fl[0:ng], name=f"kr_fl{ti}")
        cb = _sb((_P, NI), BF16)
        nisa.tensor_copy(dst=cb[0:ng], src=c[0:ng])  # 0..255: exact in bf16
        ctp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
        nisa.nc_transpose(dst=ctp[0:NI, 0:ng], data=cb[0:ng, 0:NI])
        cT = _sb((NI, ng // 2, 2))  # [128 d][key pairs][2]
        nisa.tensor_copy(dst=cT.reshape((NI, ng)), src=ctp[0:NI, 0:ng])
        wT = _sb((NI, ng // 2))
        nisa.scalar_tensor_tensor(dst=wT, data=cT[0:NI, 0:ng // 2, 1], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=cT[0:NI, 0:ng // 2, 0])
        wTu = _sb((NI, ng // 2), U16)
        nisa.tensor_copy(dst=wTu, src=wT)
        sw = _sb((_P, 2), U16)  # fp32 row scale as (low word 0, high word)
        nisa.memset(dst=sw[0:ng], value=0)
        nisa.tensor_copy(dst=sw[0:ng, 1:2], src=hi[0:ng])
        for t in range(ng // KB):
            tile = (g0 + t * KB) // KB
            nisa.dma_copy(dst=irec_out.ap(pattern=[[1, NI], [NI, KB // 2]], offset=tile * IREC),
                          src=wTu[0:NI, t * (KB // 2):(t + 1) * (KB // 2)].view(BF16), name=f"kr_ic{ti}_{t}")
            nisa.dma_copy(dst=irec_out.ap(pattern=[[2, KB], [1, 2]], offset=tile * IREC + 64 * KB),
                          src=sw[t * KB:(t + 1) * KB, 0:2].view(BF16), name=f"kr_is{ti}_{t}")
        # ---- comp records ----
        _rope_tail(lat, NC, cs[0:ng], sn[0:ng], ng)
        crec = comp_rec_tile(lat, ng, NC)
        nisa.dma_copy(dst=crec_out.ap(pattern=[[CREC, ng], [1, CREC]], offset=g0 * CREC), src=crec[0:ng].view(BF16),
                      name=f"kr_ck{ti}")
    nisa.core_barrier(crec_out, (0, 1))
    nisa.core_barrier(irec_out, (0, 1))
    nisa.core_barrier(flags_out, (0, 1))
    nisa.core_barrier(carry, (0, 1))
    return crec_out, irec_out, flags_out, carry


def _idx_tiles_out(out, c, hi, ng, g0, kb, tag):
    """Store the idx codes c [ng keys, 128] / scale words of keys [g0, g0 + ng) as v1.1 pair tiles of kb keys."""
    rec_w = 66 * kb
    cb = _sb((_P, NI), BF16)
    nisa.tensor_copy(dst=cb[0:ng], src=c[0:ng])
    ctp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
    nisa.nc_transpose(dst=ctp[0:NI, 0:ng], data=cb[0:ng, 0:NI])
    cT = _sb((NI, ng // 2, 2))
    nisa.tensor_copy(dst=cT.reshape((NI, ng)), src=ctp[0:NI, 0:ng])
    wT = _sb((NI, ng // 2))
    nisa.scalar_tensor_tensor(dst=wT, data=cT[0:NI, 0:ng // 2, 1], op0=nl.multiply, operand0=256.0, op1=nl.add,
                              operand1=cT[0:NI, 0:ng // 2, 0])
    wTu = _sb((NI, ng // 2), U16)
    nisa.tensor_copy(dst=wTu, src=wT)
    sw = _sb((_P, 2), U16)
    nisa.memset(dst=sw[0:ng], value=0)
    nisa.tensor_copy(dst=sw[0:ng, 1:2], src=hi[0:ng])
    for t in range(ng // kb):
        tile = (g0 + t * kb) // kb
        nisa.dma_copy(dst=out.ap(pattern=[[1, NI], [NI, kb // 2]], offset=tile * rec_w),
                      src=wTu[0:NI, t * (kb // 2):(t + 1) * (kb // 2)].view(BF16), name=f"{tag}c{t}")
        nisa.dma_copy(dst=out.ap(pattern=[[2, kb], [1, 2]], offset=tile * rec_w + 64 * kb),
                      src=sw[t * kb:(t + 1) * kb, 0:2].view(BF16), name=f"{tag}s{t}")


@nki.jit
def rec_quant_kernel(ck_pre, ik_pre, kb: int):
    """L20's writers at the quant point: ck_pre [Q, 512] bf16 (rope(lat), before fp4_e4m3_fq) and ik_pre [Q, 128] bf16
    (before fp4_fq) -> comp records [Q, 288] bf16, idx tiles [Q / kb, 66 kb] bf16, flags [Q, 2] fp32."""
    Q = ck_pre.shape[0]
    half = Q // 2
    assert half % kb == 0 and ik_pre.shape[0] == Q
    sync_inputs(ck_pre, ik_pre)
    crec_out = nl.ndarray((Q, CREC), dtype=BF16, buffer=nl.shared_hbm, name="rq_crec_out")
    irec_out = nl.ndarray((Q // kb, 66 * kb), dtype=BF16, buffer=nl.shared_hbm, name="rq_irec_out")
    flags_out = nl.ndarray((Q, 2), dtype=F32, buffer=nl.shared_hbm, name="rq_flags_out")
    pid = nl.program_id(0)
    for ti, g in enumerate(range(0, half, _P)):
        g0, ng = pid * half + g, min(_P, half - g)
        xt = _sb((_P, NC), BF16)
        nisa.dma_copy(dst=xt[0:ng], src=ck_pre.ap(pattern=[[NC, ng], [1, NC]], offset=g0 * NC), name=f"rq_x{ti}")
        crec = comp_rec_tile(xt, ng, NC)
        nisa.dma_copy(dst=crec_out.ap(pattern=[[CREC, ng], [1, CREC]], offset=g0 * CREC), src=crec[0:ng].view(BF16),
                      name=f"rq_c{ti}")
        kt = _sb((_P, NI), BF16)
        nisa.dma_copy(dst=kt[0:ng], src=ik_pre.ap(pattern=[[NI, ng], [1, NI]], offset=g0 * NI), name=f"rq_k{ti}")
        iy = fp4_tile(kt, ng, NI)
        c, hi, fl = idx_codes_tile(iy, ng)
        nisa.dma_copy(dst=flags_out.ap(pattern=[[2, ng], [1, 2]], offset=g0 * 2), src=fl[0:ng], name=f"rq_f{ti}")
        _idx_tiles_out(irec_out, c, hi, ng, g0, kb, f"rq_i{ti}")
    nisa.core_barrier(crec_out, (0, 1))
    nisa.core_barrier(irec_out, (0, 1))
    nisa.core_barrier(flags_out, (0, 1))
    return crec_out, irec_out, flags_out


GRID_CODE = ((0.5, 0x30), (1.0, 0x38), (1.5, 0x3C), (2.0, 0x40), (3.0, 0x44), (4.0, 0x48), (6.0, 0x4C))


def comp_enc_tile(yt, st_, rows, K=NC, block=16):
    """The XLA quantizer's outputs -> uint16 record tile [rows, 288] + non-exact flag [rows, 1]: y bf16 [rows, K] (= q s)
    and its scale s fp32 [rows, K / 16]; code = e4m3fn(q) with q = |y| / s found by exact compares |y| == g s (g on the
    e2m1 grid; fp32 products of <= 3 + 3 significant bits are exact), sign from y's bf16 sign bit (keeps -0)."""
    nb = K // block
    y = _sb((rows, nb, block))
    nisa.tensor_copy(dst=y.reshape((rows, K)), src=yt[0:rows, 0:K])
    a = _sb((rows, nb, block))
    nisa.activation(dst=a, op=nl.abs, data=y)
    s = _sb((rows, nb, 1))
    if st_ is not None:
        nisa.tensor_copy(dst=s.reshape((rows, nb)), src=st_[0:rows, 0:nb])
    else:  # re-derived from y: s = e4m3 RNE of max(amax|y|, 6 2^-9) / 6 (the quantizer's rule; amax|y| = 6 s_q)
        amax = _sb((rows, nb, 1))
        nisa.tensor_reduce(dst=amax, op=nl.maximum, data=a, axis=2, keepdims=True)
        nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=6.0 * 2.0 ** -9)
        v = _sb((rows, nb, 1))
        nisa.tensor_scalar(dst=v, data=amax, op0=nl.multiply, operand0=1.0 / 6.0)
        vc = _sb((rows, nb, 1))
        nisa.tensor_scalar(dst=vc, data=v, op0=nl.maximum, operand0=2.0 ** -6)
        q2 = _sb((rows, nb, 1))
        _pow2(q2, vc)
        iq = _sb((rows, nb, 1))
        nisa.reciprocal(dst=iq, data=q2)
        nisa.tensor_tensor(dst=s, data1=v, data2=iq, op=nl.multiply)
        nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=8.0)
        rne(s, s)
        nisa.tensor_tensor(dst=s, data1=s, data2=q2, op=nl.multiply)
        nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=0.125)
    code = _sb((rows, K // 2, 2))
    cflat = code.reshape((rows, nb, block))
    nisa.memset(dst=cflat, value=0.0)
    hit = _sb((rows, nb, block))
    nisa.tensor_scalar(dst=hit, data=a, op0=nl.equal, operand0=0.0)  # zero: code 0, exact
    m = _sb((rows, nb, 1))
    eq = _sb((rows, nb, block))
    for g, cv in GRID_CODE:
        nisa.tensor_scalar(dst=m, data=s, op0=nl.multiply, operand0=g)
        nisa.tensor_tensor(dst=eq, data1=a, data2=m.broadcast(2, block), op=nl.equal)
        nisa.scalar_tensor_tensor(dst=cflat, data=eq, op0=nl.multiply, operand0=float(cv), op1=nl.add, operand1=cflat)
        nisa.tensor_tensor(dst=hit, data1=hit, data2=eq, op=nl.add)
    # sign bit of y (bf16 bits >= 0x8000, -0 included) -> + 128
    yu = _sb((rows, K), U16)
    nisa.tensor_copy(dst=yu[0:rows], src=yt.view(U16)[0:rows, 0:K])
    sgn = _sb((rows, nb, block))
    nisa.tensor_scalar(dst=sgn.reshape((rows, K)), data=yu, op0=nl.greater_equal, operand0=32768.0, op1=nl.multiply,
                       operand1=128.0)
    nisa.tensor_tensor(dst=cflat, data1=cflat, data2=sgn, op=nl.add)
    # elements on no e2m1 grid point (re-derived scale off the quantizer's, e.g. a block whose max quantized to 4 s):
    # the general e4m3 code of |y| / s (fp8 cast of the near-exact quotient, accepted only if code * s == |y|)
    rs = _sb((rows, nb, 1))
    nisa.reciprocal(dst=rs, data=s)
    t = _sb((rows, nb, block))
    nisa.tensor_tensor(dst=t, data1=a, data2=rs.broadcast(2, block), op=nl.multiply)
    c8 = _sb((rows, K), F8)
    nisa.tensor_copy(dst=c8, src=t.reshape((rows, K)))
    cb = _sb((rows, nb, block))
    nisa.tensor_copy(dst=cb.reshape((rows, K)), src=c8)
    nisa.tensor_tensor(dst=cb, data1=cb, data2=s.broadcast(2, block), op=nl.multiply)
    ok2 = _sb((rows, nb, block))
    nisa.tensor_tensor(dst=ok2, data1=cb, data2=a, op=nl.equal)
    miss = _sb((rows, nb, block))
    nisa.tensor_scalar(dst=miss, data=hit, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=miss, data1=miss, data2=ok2, op=nl.multiply)  # unmatched and exact under the cast
    c8u = _sb((rows, nb, block))
    nisa.tensor_copy(dst=c8u.reshape((rows, K)), src=c8.view(U8))
    nisa.tensor_tensor(dst=c8u, data1=c8u, data2=miss, op=nl.multiply)
    nisa.tensor_tensor(dst=cflat, data1=cflat, data2=c8u, op=nl.add)
    nisa.tensor_tensor(dst=hit, data1=hit, data2=miss, op=nl.add)
    # non-exact row: some element matched neither
    nh = _sb((rows, 1))
    nisa.tensor_reduce(dst=nh, op=nl.minimum, data=hit.reshape((rows, K)), axis=1, keepdims=True)
    bad = _sb((rows, 1))
    nisa.tensor_scalar(dst=bad, data=nh, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    w = _sb((rows, K // 2))
    nisa.scalar_tensor_tensor(dst=w, data=code[0:rows, 0:K // 2, 1], op0=nl.multiply, operand0=256.0, op1=nl.add,
                              operand1=code[0:rows, 0:K // 2, 0])
    rec = _sb((rows, CREC), U16)
    nisa.tensor_copy(dst=rec[0:rows, 0:K // 2], src=w)
    sbf = _sb((rows, nb), BF16)
    nisa.tensor_copy(dst=sbf, src=s.reshape((rows, nb)))
    nisa.tensor_copy(dst=rec[0:rows, K // 2:CREC], src=sbf.view(U16))
    return rec, bad


@nki.jit
def rec_enc_kernel(yc, sc, yi, kb: int):
    """Records from the XLA quantizers' outputs (bitwise the bf16 build's values): yc [Q, 512] bf16 = fp4_e4m3_fq rows,
    sc [Q, 32] fp32 their per-16 scales, yi [Q, 128] bf16 = fp4_fq keys -> comp records [Q, 288] bf16, idx tiles
    [Q / kb, 66 kb] bf16, flags [Q, 3] fp32 (idx own-scale, idx non-exact, comp non-exact)."""
    Q = yc.shape[0]
    half = Q // 2
    assert half % kb == 0 and yi.shape[0] == Q and sc.shape[1] == NC // 16
    sync_inputs(yc, sc, yi)
    crec_out = nl.ndarray((Q, CREC), dtype=BF16, buffer=nl.shared_hbm, name="re_crec_out")
    irec_out = nl.ndarray((Q // kb, 66 * kb), dtype=BF16, buffer=nl.shared_hbm, name="re_irec_out")
    flags_out = nl.ndarray((Q, 3), dtype=F32, buffer=nl.shared_hbm, name="re_flags_out")
    pid = nl.program_id(0)
    for ti, g in enumerate(range(0, half, _P)):
        g0, ng = pid * half + g, min(_P, half - g)
        yt = _sb((_P, NC), BF16)
        nisa.dma_copy(dst=yt[0:ng], src=yc.ap(pattern=[[NC, ng], [1, NC]], offset=g0 * NC), name=f"re_y{ti}")
        stt = _sb((_P, NC // 16))
        nisa.dma_copy(dst=stt[0:ng], src=sc.ap(pattern=[[NC // 16, ng], [1, NC // 16]], offset=g0 * (NC // 16)),
                      name=f"re_s{ti}")
        crec, cbad = comp_enc_tile(yt, stt, ng, NC)
        nisa.dma_copy(dst=crec_out.ap(pattern=[[CREC, ng], [1, CREC]], offset=g0 * CREC), src=crec[0:ng].view(BF16),
                      name=f"re_c{ti}")
        kt = _sb((_P, NI), BF16)
        nisa.dma_copy(dst=kt[0:ng], src=yi.ap(pattern=[[NI, ng], [1, NI]], offset=g0 * NI), name=f"re_k{ti}")
        c, hi, fl = idx_codes_tile(kt, ng)
        f3 = _sb((_P, 3))
        nisa.tensor_copy(dst=f3[0:ng, 0:2], src=fl[0:ng])
        nisa.tensor_copy(dst=f3[0:ng, 2:3], src=cbad[0:ng])
        nisa.dma_copy(dst=flags_out.ap(pattern=[[3, ng], [1, 3]], offset=g0 * 3), src=f3[0:ng], name=f"re_f{ti}")
        _idx_tiles_out(irec_out, c, hi, ng, g0, kb, f"re_i{ti}")
    nisa.core_barrier(crec_out, (0, 1))
    nisa.core_barrier(irec_out, (0, 1))
    nisa.core_barrier(flags_out, (0, 1))
    return crec_out, irec_out, flags_out


@nki.jit
def rec_enc_y_kernel(yc, yi, kb: int):
    """rec_enc_kernel with the comp scales re-derived from yc (the bf16 build's exact quantizer outputs only)."""
    Q = yc.shape[0]
    half = Q // 2
    assert half % kb == 0 and yi.shape[0] == Q
    sync_inputs(yc, yi)
    crec_out = nl.ndarray((Q, CREC), dtype=BF16, buffer=nl.shared_hbm, name="ry_crec_out")
    irec_out = nl.ndarray((Q // kb, 66 * kb), dtype=BF16, buffer=nl.shared_hbm, name="ry_irec_out")
    flags_out = nl.ndarray((Q, 3), dtype=F32, buffer=nl.shared_hbm, name="ry_flags_out")
    pid = nl.program_id(0)
    for ti, g in enumerate(range(0, half, _P)):
        g0, ng = pid * half + g, min(_P, half - g)
        yt = _sb((_P, NC), BF16)
        nisa.dma_copy(dst=yt[0:ng], src=yc.ap(pattern=[[NC, ng], [1, NC]], offset=g0 * NC), name=f"ry_y{ti}")
        crec, cbad = comp_enc_tile(yt, None, ng, NC)
        nisa.dma_copy(dst=crec_out.ap(pattern=[[CREC, ng], [1, CREC]], offset=g0 * CREC), src=crec[0:ng].view(BF16),
                      name=f"ry_c{ti}")
        kt = _sb((_P, NI), BF16)
        nisa.dma_copy(dst=kt[0:ng], src=yi.ap(pattern=[[NI, ng], [1, NI]], offset=g0 * NI), name=f"ry_k{ti}")
        c, hi, fl = idx_codes_tile(kt, ng)
        f3 = _sb((_P, 3))
        nisa.tensor_copy(dst=f3[0:ng, 0:2], src=fl[0:ng])
        nisa.tensor_copy(dst=f3[0:ng, 2:3], src=cbad[0:ng])
        nisa.dma_copy(dst=flags_out.ap(pattern=[[3, ng], [1, 3]], offset=g0 * 3), src=f3[0:ng], name=f"ry_f{ti}")
        _idx_tiles_out(irec_out, c, hi, ng, g0, kb, f"ry_i{ti}")
    nisa.core_barrier(crec_out, (0, 1))
    nisa.core_barrier(irec_out, (0, 1))
    nisa.core_barrier(flags_out, (0, 1))
    return crec_out, irec_out, flags_out
