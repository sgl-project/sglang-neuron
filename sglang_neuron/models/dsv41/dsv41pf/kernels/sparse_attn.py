"""DSv4.1 sparse MQA prefill attention (Trn2, LNC2), derived from the GLM-5.2 bf16 sparse_mla_prefill kernel.

Each query (64 heads x 512) attends to K = 640 keys: 128 window rows of `win` [W, 512] (key slots 0..127) and 512
compressed rows of `comp` [C, 512] (slots 128..639). K = V = the 512-dim row (RoPE already inside; the caller undoes
the query RoPE on the output). Per-head attention sink in the softmax denominator:

    s[q, h, k] = (q[q, h] . kv[k]) * scale   (fp32)     (invalid key: -1e30)
    o[q, h]    = sum_k bf16(exp(s - m) / (sum_k exp(s - m) + exp(sink_h - m))) kv[k]    (m = max(max_k s, sink_h))

Inputs
    q     [R, 64, 512] bf16          sel  [R, 640] int32 (row of each slot in its source, -1 none; validity only)
    win   [W, 512] bf16              goff [R, 128, 5] int32 gather offsets (host/XLA-built from sel, see gather_offsets;
    comp  [C, 512] bf16                    invalid slots point past both sources so the DMA skips them)
    sinks [128] fp32 (the 64 head sinks, twice: the two queries of a group), softmax_scale float.
Output [R, 64, 512] bf16. R % 4 == 0.

Schedule (as GLM): the two LNC programs take half of the queries each; queries in groups of 2 (two PE column bands);
stage A (QK + bias), S (softmax) and B (PV) pipelined; the gathers of each query run 2 queries ahead.
"""
import nki
import nki.isa as nisa
import nki.language as nl

from dsv41pf.kernels.lnc import sync_inputs
import torch
SAFE_BARRIERS = __import__("os").environ.get("DSV41PF_SAFE_BARRIERS", "1") == "1"

_P = 128
_LNC = 2
_D = 512
_NLB = _D // _P  # 4 feature blocks
_NKT = 5  # key tiles of 128: 1 window + 4 compressed
_K = _NKT * _P
_SUBS = ((0, 4), (4, 1))  # QK sub-tiles (first key tile, tiles)
_MASK = -1.0e30
_MAX_FLOOR = -1.0e20
_SUM_FLOOR = 1.0e-30
_GROUP = 2
_LOOKAHEAD = 2
_NBUF = _LOOKAHEAD + 2 * _GROUP
OOB = float((1 << 24) - 1)


def gather_offsets(sel: torch.Tensor) -> torch.Tensor:
    """[R, 640] int32 (-1 none) -> [R, 128, 5] int32 DMA offsets (torch, XLA-lowerable).

    A batched indirect gather of NT rows a partition reads its [128, NT] offsets column-major and writes rows in
    order: gathered[p, t] gets V[(p NT + t) % 128, (p NT + t) // 128]. We want gathered[p, t] = key 128 (t0 + t) + p:
    window (t0 0, NT 1): V[p, 0] = sel[p]; compressed (t0 1, NT 4): V[r, c] = sel[128 (1 + r % 4) + 32 c + r // 4]."""
    r = torch.arange(128)
    c = torch.arange(4)
    comp_idx = 128 * (1 + (r[:, None] % 4)) + 32 * c[None, :] + r[:, None] // 4  # [128, 4]
    perm = torch.cat([r[:, None], comp_idx], 1).reshape(-1).to(sel.device)  # [640]
    safe = torch.where(sel >= 0, sel, torch.full_like(sel, int(OOB)))
    return safe.index_select(1, perm).view(sel.shape[0], 128, 5)


_F32, _I32 = nl.float32, nl.int32


def _sbt(shape, dtype=_F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _rope_rows(o_bf, cos_sb, sin_sb, rows, inverse):
    """In place on SBUF bf16 o_bf [rows, 512]: RoPE of the last 64 channels (interleaved pairs; fp32 math, bf16
    out, as model.apply_rotary_emb). cos_sb / sin_sb fp32 [rows, 32]."""
    h = 32
    tail = o_bf[0:rows, _D - 64:_D].reshape((rows, h, 2))
    a = _sbt((rows, h))
    b = _sbt((rows, h))
    nisa.tensor_copy(dst=a, src=tail[0:rows, 0:h, 0])
    nisa.tensor_copy(dst=b, src=tail[0:rows, 0:h, 1])
    t1 = _sbt((rows, h))
    t2 = _sbt((rows, h))
    ra = _sbt((rows, h))
    rbv = _sbt((rows, h))
    # forward: (a c - b s, a s + b c); inverse: (a c + b s, b c - a s)
    nisa.tensor_tensor(dst=t1, data1=a, data2=cos_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=t2, data1=b, data2=sin_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=ra, data1=t1, data2=t2, op=nl.add if inverse else nl.subtract)
    nisa.tensor_tensor(dst=t1, data1=b, data2=cos_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=t2, data1=a, data2=sin_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=rbv, data1=t1, data2=t2, op=nl.subtract if inverse else nl.add)
    nisa.tensor_copy(dst=tail[0:rows, 0:h, 0], src=ra)
    nisa.tensor_copy(dst=tail[0:rows, 0:h, 1], src=rbv)


def _epilogue(o_bf, cos_sb, sin_sb, rows):
    """In place on SBUF bf16 o_bf [rows, 512]: the inverse RoPE of the last 64 channels then the reference
    act_quant (e4m3fn, ue8m0 block 32) of every row. cos_sb / sin_sb: fp32 [rows, 32] (the row's query position)."""
    _rope_rows(o_bf, cos_sb, sin_sb, rows, True)
    # act_quant of each row: 16 blocks of 32
    nb, blk = _D // 32, 32
    xf = _sbt((rows, nb, blk))
    nisa.tensor_copy(dst=xf.reshape((rows, _D)), src=o_bf[0:rows, 0:_D])
    ab = _sbt((rows, nb, blk))
    nisa.activation(dst=ab, op=nl.abs, data=xf)
    amax = _sbt((rows, nb, 1))
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=ab, axis=2, keepdims=True)
    nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=1e-4, op1=nl.multiply, operand1=1.0 / 448.0)
    sc = _sbt((rows, nb, 1))
    nisa.tensor_scalar(dst=sc.view(_I32), data=amax.view(_I32), op0=nl.bitwise_and, operand0=0x7F800000)
    man = _sbt((rows, nb, 1), _I32)
    nisa.tensor_scalar(dst=man, data=amax.view(_I32), op0=nl.bitwise_and, operand0=0x7FFFFF)
    nz = _sbt((rows, nb, 1))
    nisa.tensor_scalar(dst=nz, data=man, op0=nl.greater, operand0=0.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=sc, data1=sc, data2=nz, op=nl.multiply)
    inv = _sbt((rows, nb, 1))
    nisa.reciprocal(dst=inv, data=sc)
    v = _sbt((rows, nb, blk))
    nisa.tensor_tensor(dst=v, data1=xf, data2=inv.broadcast(2, blk), op=nl.multiply)
    lo = _sbt((rows, nb, blk))
    nisa.tensor_scalar(dst=lo, data=v, op0=nl.minimum, operand0=239.0, op1=nl.maximum, operand1=-239.0)
    q8 = _sbt((rows, nb, blk), nl.float8_e4m3)
    nisa.tensor_copy(dst=q8, src=lo)
    qlo = _sbt((rows, nb, blk))
    nisa.tensor_copy(dst=qlo, src=q8)
    hi = _sbt((rows, nb, blk))
    nisa.tensor_scalar(dst=hi, data=v, op0=nl.multiply, operand0=0.5)
    nisa.tensor_copy(dst=q8, src=hi)
    qhi = _sbt((rows, nb, blk))
    nisa.tensor_copy(dst=qhi, src=q8)
    nisa.tensor_scalar(dst=qhi, data=qhi, op0=nl.multiply, operand0=2.0)
    m = _sbt((rows, nb, blk))
    nisa.activation(dst=m, op=nl.abs, data=v)
    nisa.tensor_scalar(dst=m, data=m, op0=nl.less, operand0=240.0)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=qhi, op=nl.subtract)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=m, op=nl.multiply)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=qhi, op=nl.add)
    nisa.tensor_tensor(dst=o_bf.reshape((rows, nb, blk)), data1=qlo, data2=sc.broadcast(2, blk), op=nl.multiply)


def _body(q, win, comp, sel, goff, sinks, softmax_scale, cosr=None, sinr=None):
    # q [R, 64, 512] (rows layout) or [4, R, 16, 512] ("split4": head group s of query r at (s, r); the TP
    # all-to-all's natural layout, so neither side needs an XLA transpose). The output has q's layout.
    sync_inputs(q, win, comp, sel, goff, sinks, cosr, sinr)
    split4 = len(q.shape) == 4
    if split4:
        ng, query_count, hg, d = q.shape
        ht = ng * hg
    else:
        query_count, ht, d = q.shape
    assert ht == 64 and d == _D
    assert nl.num_programs(axes=0) == _LNC
    assert query_count % (_LNC * _GROUP) == 0
    slot = ht
    g_size = _GROUP
    qpp = query_count // _LNC
    pb_size = qpp if qpp < _P else _P
    assert qpp % pb_size == 0
    n_pb = qpp // pb_size
    n_groups = qpp // g_size
    n_gl = pb_size // g_size
    rows = g_size * ht
    sm_rows = g_size * slot
    n_buf = _NBUF

    pid = nl.program_id(0)
    q_base = pid * qpp
    output = nl.ndarray(q.shape, dtype=nl.bfloat16, buffer=nl.shared_hbm, name="sparse_attn_output")

    def _q_dma(sb, t, q0, nq, load):
        """rows (j, h) of nq consecutive queries from q0 (h = s * hg + hl) between SBUF sb [nq * ht, D] and t (either
        layout); split4: one DMA per (query, head group) of hg rows (a DMA's outer dim must map partitions)."""
        if not split4:
            ap = t.ap(pattern=[[_D, nq * ht], [1, _D]], offset=q0 * ht * _D)
            if load:
                nisa.dma_copy(dst=sb, src=ap)
            else:
                nisa.dma_copy(dst=ap, src=sb)
            return
        for j in range(nq):
            for sgi in range(ng):
                r0 = j * ht + sgi * hg
                ap = t.ap(pattern=[[_D, hg], [1, _D]], offset=((sgi * query_count + q0 + j) * hg) * _D)
                if load:
                    nisa.dma_copy(dst=sb[r0:r0 + hg, 0:_D], src=ap)
                else:
                    nisa.dma_copy(dst=ap, src=sb[r0:r0 + hg, 0:_D])

    def _cs_rows(qg):
        """fp32 [2 * Ht, 32] cos / sin: each query's Ht head rows take its position's table row (broadcast DMA)."""
        cs = _sbt((sm_rows, 32))
        sn = _sbt((sm_rows, 32))
        for j in range(g_size):
            nisa.dma_copy(dst=cs[j * ht:(j + 1) * ht, 0:32], src=cosr.ap(pattern=[[0, ht], [1, 32]], offset=(qg + j) * 32),
                          dge_mode=nisa.dge_mode.none)
            nisa.dma_copy(dst=sn[j * ht:(j + 1) * ht, 0:32], src=sinr.ap(pattern=[[0, ht], [1, 32]], offset=(qg + j) * 32),
                          dge_mode=nisa.dge_mode.none)
        return cs, sn

    sink_col = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sink_col, src=sinks.ap(pattern=[[1, sm_rows], [1, 1]], offset=0))

    # group selector: gsel[p, gl, c] = 1 when p == gl * G + c // slot (adds query p's bias row to its Ht rows)
    gsel = nl.ndarray((_P, n_gl, sm_rows), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=gsel, value=0.0)
    gsel_iota = nl.ndarray((_P, n_gl, g_size, ht), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=gsel_iota, pattern=[[-g_size, n_gl], [-1, g_size], [0, ht]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=gsel.reshape_dim(2, (g_size, slot))[0:_P, 0:n_gl, 0:g_size, 0:ht], data=gsel_iota,
                       op0=nl.equal, operand0=0.0)

    qpad = []
    for _par in range(2):
        qrow = []
        for _j in range(g_size):
            tq = nl.ndarray((_P, _NLB, sm_rows), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.memset(dst=tq, value=0.0)
            qrow.append(tq)
        qpad.append(qrow)

    # ---- per position block: bias [pb, K] and gather offsets [128, pb, 5] (uint32)
    bias_blocks = []
    index_blocks = []
    for pb in range(n_pb):
        q0 = q_base + pb * pb_size
        sel_i = nl.ndarray((pb_size, _K), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sel_i, src=sel.ap(pattern=[[_K, pb_size], [1, _K]], offset=q0 * _K))
        valid = nl.ndarray((pb_size, _K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=valid, data=sel_i, op0=nl.greater_equal, operand0=0.0)
        bias = nl.ndarray((pb_size, _K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=bias, data=valid, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=-_MASK)
        bias_blocks.append(bias)
        gi = nl.ndarray((_P, pb_size, _NKT), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gi, src=goff.ap(pattern=[[_NKT, _P], [_P * _NKT, pb_size], [1, _NKT]],
                                          offset=q0 * _P * _NKT))
        index = nl.ndarray((_P, pb_size, _NKT), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=index, src=gi)
        index_blocks.append(index)

    # ---- gathers
    gath = []
    for _b in range(n_buf):
        tb = nl.ndarray((_P, _NKT * _D), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=tb, value=0.0)
        gath.append(tb)
    issued = [False] * qpp

    def ensure_gather(upto):
        for n in range(upto if upto < qpp else qpp):
            if not issued[n]:
                issued[n] = True
                idx = index_blocks[n // pb_size]
                nb = gath[n % n_buf]
                nisa.dma_copy(dst=nb[0:_P, 0:_D],
                              src=win.ap(pattern=[[_D, _P], [1, _D]], offset=0,
                                         vector_offset=idx[0:_P, n % pb_size, 0:1], indirect_dim=0),
                              oob_mode=nisa.oob_mode.skip)
                nisa.dma_copy(dst=nb[0:_P, _D:_NKT * _D],
                              src=comp.ap(pattern=[[_D, _P * 4], [1, _D]], offset=0,
                                          vector_offset=idx[0:_P, n % pb_size, 1:_NKT], indirect_dim=0),
                              oob_mode=nisa.oob_mode.skip)

    ensure_gather(_LOOKAHEAD)
    state = {}

    def stage_a_prologue(g):
        qg = q_base + g * g_size
        par = g % 2
        ensure_gather((g + 1) * g_size + _LOOKAHEAD)
        qa_sb = nl.ndarray((rows, _D), dtype=nl.bfloat16, buffer=nl.sbuf)
        _q_dma(qa_sb, q, qg, g_size, True)
        if cosr is not None:
            cs, sn = _cs_rows(qg)
            _rope_rows(qa_sb, cs, sn, rows, False)
        qt_ps = nl.ndarray((_P, _NLB, rows), dtype=nl.bfloat16, buffer=nl.psum)
        for blk in range(_NLB):
            nisa.nc_transpose(dst=qt_ps[0:_P, blk, 0:rows], data=qa_sb[0:rows, blk * _P:(blk + 1) * _P])
        for j in range(g_size):
            c0 = j * slot
            nisa.tensor_copy(dst=qpad[par][j][0:_P, 0:_NLB, c0:c0 + ht], src=qt_ps[0:_P, 0:_NLB, j * ht:(j + 1) * ht],
                             engine=nisa.engine.vector)
        # fp32 scores (the GLM kernel rounds them to bf16; with 512-dim heads that moves logits by ~0.05)
        state[g] = {"lat": nl.ndarray((sm_rows, _K), dtype=nl.float32, buffer=nl.sbuf)}

    def key_block(gq, t0, nt, blk):
        ps = nl.ndarray((_P, nt * _P), dtype=nl.bfloat16, buffer=nl.psum)
        for tl in range(nt):
            col = (t0 + tl) * _D + blk * _P
            nisa.nc_transpose(dst=ps[0:_P, tl * _P:(tl + 1) * _P], data=gq[0:_P, col:col + _P])
        sb = nl.ndarray((_P, nt * _P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sb, src=ps, engine=nisa.engine.scalar if blk % 2 else nisa.engine.vector)
        return sb

    def stage_a_tile(g, s):
        t0, nt = _SUBS[s]
        w = nt * _P
        k0 = t0 * _P
        par = g % 2
        gl = g % n_gl
        pb = (g * g_size) // pb_size
        st = state[g]
        lat_ps = nl.ndarray((sm_rows, w), dtype=nl.float32, buffer=nl.psum)
        for j in range(g_size):
            gq = gath[(g * g_size + j) % n_buf]
            for blk in range(_NLB):
                kt = key_block(gq, t0, nt, blk)
                nisa.nc_matmul(dst=lat_ps, stationary=qpad[par][j][0:_P, blk, 0:sm_rows], moving=kt,
                               accumulate=(j > 0 or blk > 0))
        nisa.nc_matmul(dst=lat_ps, stationary=gsel[0:pb_size, gl, 0:sm_rows],
                       moving=bias_blocks[pb][0:pb_size, k0:k0 + w], accumulate=True)
        nisa.activation(dst=st["lat"][0:sm_rows, k0:k0 + w], op=nl.copy, data=lat_ps)

    def stage_s(g, step):
        st = state[g]
        if step == 0:
            st["scores"] = nl.ndarray((sm_rows, _K), dtype=nl.float32, buffer=nl.sbuf)
            st["row_max"] = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=st["scores"], data=st["lat"], op0=nl.multiply, operand0=softmax_scale,
                                      reduce_op=nl.maximum, reduce_res=st["row_max"])
            nisa.tensor_tensor(dst=st["row_max"], data1=st["row_max"], data2=sink_col, op=nl.maximum)
        elif step == 1:
            neg_max = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_max, data=st["row_max"], op0=nl.maximum, operand0=_MAX_FLOOR,
                               op1=nl.multiply, operand1=-1.0)
            st["row_sum"] = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=st["scores"], op=nl.exp, data=st["scores"], bias=neg_max, reduce_op=nl.add,
                            reduce_res=st["row_sum"], reduce_cmd=nisa.reduce_cmd.reset_reduce)
            sink_e = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sink_e, op=nl.exp, data=sink_col, bias=neg_max)
            nisa.tensor_tensor(dst=st["row_sum"], data1=st["row_sum"], data2=sink_e, op=nl.add)
        elif step == 2:
            nisa.tensor_scalar(dst=st["row_sum"], data=st["row_sum"], op0=nl.maximum, operand0=_SUM_FLOOR)
            recip = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=recip, data=st["row_sum"])
            st["prob"] = nl.ndarray((sm_rows, _K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=st["prob"], data=st["scores"], op0=nl.multiply, operand0=recip)
        else:
            st["pt"] = nl.ndarray((_P, _NKT, sm_rows), dtype=nl.bfloat16, buffer=nl.sbuf)
            for c0, cn in ((0, 4), (4, 1)):
                pt_ps = nl.ndarray((_P, cn, sm_rows), dtype=nl.bfloat16, buffer=nl.psum)
                for i in range(cn):
                    tt = c0 + i
                    nisa.nc_transpose(dst=pt_ps[0:_P, i, 0:sm_rows], data=st["prob"][0:sm_rows, tt * _P:(tt + 1) * _P])
                nisa.tensor_copy(dst=st["pt"][0:_P, c0:c0 + cn, 0:sm_rows], src=pt_ps, engine=nisa.engine.vector)

    def stage_b(g):
        st = state[g]
        out_ps = nl.ndarray((sm_rows, _D), dtype=nl.float32, buffer=nl.psum)
        for tt in range(_NKT):
            for j in range(g_size):
                gq = gath[(g * g_size + j) % n_buf]
                r0 = j * slot
                nisa.nc_matmul(dst=out_ps[r0:r0 + ht, 0:_D], stationary=st["pt"][0:_P, tt, r0:r0 + ht],
                               moving=gq[0:_P, tt * _D:(tt + 1) * _D], accumulate=(tt > 0),
                               tile_position=(0, r0), tile_size=(_P, slot))
        out_sb = nl.ndarray((sm_rows, _D), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.activation(dst=out_sb, op=nl.copy, data=out_ps)
        if cosr is not None:
            cs, sn = _cs_rows(q_base + g * g_size)
            _epilogue(out_sb, cs, sn, sm_rows)
        _q_dma(out_sb, output, q_base + g * g_size, g_size, False)
        del state[g]

    # softmax steps spread over the two QK sub-tiles of the next group
    s_steps = ((0, 1), (2, 3))
    for g in range(n_groups + 1):
        if g < n_groups:
            stage_a_prologue(g)
        for s in range(len(_SUBS)):
            if g < n_groups:
                stage_a_tile(g, s)
            if g > 0:
                for step in s_steps[s]:
                    stage_s(g - 1, step)
        if g > 0:
            stage_b(g - 1)
    if SAFE_BARRIERS:  # DSV41PF_SAFE_BARRIERS (precautionary exit sync)
        nisa.core_barrier(output, (0, 1))  # LNC2 consumers may split rows differently from the programs
    return output


@nki.jit
def sparse_attn_prefill(q, win, comp, sel, goff, sinks, softmax_scale):
    return _body(q, win, comp, sel, goff, sinks, softmax_scale)


@nki.jit
def sparse_attn_prefill_epi(q, win, comp, sel, goff, sinks, cosr, sinr, softmax_scale):
    """sparse_attn_prefill with the query RoPE in the prologue and the inverse RoPE + act_quant of the output in the
    epilogue (cosr / sinr fp32 [R, 32] per query; q passed un-rotated)."""
    return _body(q, win, comp, sel, goff, sinks, softmax_scale, cosr, sinr)
