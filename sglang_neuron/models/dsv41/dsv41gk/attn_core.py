"""DeepSeek-V4.1 decode attention, part C ("core"): sparse attention + grouped LoRA output projection.

Head-split over the chip's 8 lanes: lane l = 2 * (rank in chip) + program owns o_group l = heads 8l .. 8l+7 for all
8 rows of the slot (inference/model.py Attention.forward, kernel.sparse_attn):

    q      = rope(wq_b_l(act_quant(qr)))                      [8 rows, 8 heads, 512]
    keys   = window ring (136 slots, per-row additive mask) + 512 compressed keys per row (indexer positions)
    o      = softmax_sink(q k^T / sqrt(512)) v   (v = k; sink adds exp(sink - max) to the denominator)
    o      = act_quant(rope^-1(o))                             (FP8 block 32)
    lora_l = o_l @ wo_a_l^T                                    [8, 1024] bf16 (group-local, no exchange)
    part_l = act_quant(lora_l) @ wo_b[:, 1024 l : 1024 (l+1)]^T  [8, 5120] fp32 partial
    out    = sum over lanes: program pair swaps column halves, then a row ReduceScatter over the chip
             -> this rank's 2 rows, this program's column half (lane-owned rows in shared HBM)

Compressed keys of a row are gathered key-major by one batched indirect DMA (offsets offs[p, c] = L[c*128 + p]);
the gather flattens its offset tile column-major and walks the destination row-major per partition, so tile
(p', c') holds L[p'*4 + c'] and the validity mask is loaded in that order. Invalid slots (-1) are clamped to row 0
and masked in the score.
"""



import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc
from nki.collectives import ReplicaGroup

from . import fq

P_MAX = 128
ROWS = 8
T_SHARD = 2
H = 5120
QL = 1280
HD = 512
RD = 64
NH_LANE = 8
OL = 1024  # o_lora_rank
TOPK = 512
WIN = 136
BIG = 1.0e30
_DMA = {"dge_mode": nisa.dge_mode.none}
_PIPE_OUT = 23
# debug only (DSV41_DBG_OOB_SKIP=1): the compressed-key gather skips out-of-range offsets instead of faulting, so a
# call with a bad selection completes and its DSV41_DEBUG_SEL dumps can be inspected (never in serving)
_OOB_DBG = {"oob_mode": nisa.oob_mode.skip} if __import__("os").environ.get("DSV41_DBG_OOB_SKIP") == "1" else {}


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _transpose_into(dst_ps, src_sb, rows: int, cols: int):
    """dst_ps [cols, rows] <- src_sb [rows, cols] (cols <= 128) on the PE."""
    nisa.nc_transpose(dst=dst_ps[0:cols, 0:rows], data=src_sb[0:rows, 0:cols])


def _scale_rows(s_hbm: nl.NkiTensor, n: int):
    """DSV41_ATTN_FP8: an output-column scale row [n] fp32 HBM broadcast to the 8 rows [8, n] SBUF."""
    t = _sb((ROWS, n))
    nisa.dma_copy(dst=t, src=s_hbm.ap(pattern=[[0, ROWS], [1, n]]), **_DMA)
    return t


def _evac(dst, ps, sc, cols):
    """PSUM -> SBUF; with FP8 weights times the column scales (powers of two: exact)."""
    if sc is None:
        nisa.tensor_copy(dst=dst, src=ps)
    else:
        nisa.tensor_tensor(dst=dst, data1=ps, data2=sc[0:ROWS, cols], op=nl.multiply)


def _q_proj(qr: nl.NkiTensor, wq_b: nl.NkiTensor, cos_q, sin_q, w_pre=None, w_s=None):
    """q [8 rows, 8 heads, 512] bf16 SBUF = rope(wq_b(act_quant(qr))). wq_b [128, 10, 4096] bf16 HBM."""
    KQ = QL // P_MAX
    xq = fq.fq_fp8_block(qr, 32)
    pst = nl.ndarray((P_MAX, KQ, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KQ):
        nisa.nc_transpose(dst=pst[0:P_MAX, c, 0:ROWS], data=xq[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    xt = _sb((P_MAX, KQ, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=xt, src=pst)
    if w_pre is not None:  # perf: prefetched
        assert w_s is None, "FP8 attention weights: no prefetch path"
        w = w_pre
    else:
        w = _sb((P_MAX, KQ, NH_LANE * HD), nl.float8_e4m3 if w_s is not None else nl.bfloat16)
        nisa.dma_copy(dst=w, src=wq_b, **_DMA)
    sc = _scale_rows(w_s, NH_LANE * HD) if w_s is not None else None
    q = _sb((ROWS, NH_LANE, HD), nl.bfloat16)
    qf = q.reshape((ROWS, NH_LANE * HD))
    for n in range(NH_LANE * HD // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KQ):
            nisa.nc_matmul(dst=ps, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c, n * 512:(n + 1) * 512],
                           accumulate=(c > 0))
        _evac(qf[0:ROWS, n * 512:(n + 1) * 512], ps, sc, slice(n * 512, (n + 1) * 512))
    fq.rope_tail(q, cos_q, sin_q, RD)
    return q


def _key_major_to_kt(k_sb, ntiles: int, nkeys_last: int = P_MAX):
    """k_sb [128 keys, ntiles, 512] bf16 -> K^T [128 dims, 4 chunks, ntiles*128 keys] bf16 SBUF."""
    kt = _sb((P_MAX, HD // P_MAX, ntiles * P_MAX), nl.bfloat16)
    for tl in range(ntiles):
        nk = nkeys_last if tl == ntiles - 1 else P_MAX
        ps = nl.ndarray((P_MAX, HD // P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
        for d in range(HD // P_MAX):
            nisa.nc_transpose(dst=ps[0:P_MAX, d, 0:nk], data=k_sb[0:nk, tl, d * P_MAX:(d + 1) * P_MAX])
        nisa.tensor_copy(dst=kt[0:P_MAX, 0:HD // P_MAX, tl * P_MAX:tl * P_MAX + nk], src=ps[0:P_MAX, 0:HD // P_MAX, 0:nk])
    return kt


def attn_core(
    qr: nl.NkiTensor,  # [8, 1280] bf16 SBUF (front)
    cos_q: nl.NkiTensor, sin_q: nl.NkiTensor,  # [8, 32] fp32 HBM: the rows' RoPE
    wq_b: nl.NkiTensor,  # [2, 128, 10, 4096] bf16 HBM (this rank's two lanes)
    sinks: nl.NkiTensor,  # [2, 8] fp32 HBM (this rank's two lanes' heads)
    win_cache: nl.NkiTensor,  # [136, 512] bf16 HBM
    win_mask: nl.NkiTensor,  # [8, 136] fp32 HBM additive (0 visible, -BIG not)
    wo_a: nl.NkiTensor,  # [2, 128, 32, 1024] bf16 HBM (k = head*512 + d)
    wo_b: nl.NkiTensor,  # [2, 128, 8, 5120] bf16 HBM (k = lora dim of the lane's group)
    out_rows: nl.NkiTensor,  # [2, 5120] bf16 shared HBM (written: this rank's rows, lane-owned halves)
    chip_group: ReplicaGroup,
    softmax_scale: float,
    comp_cache: nl.NkiTensor = None,  # [Nc + 1, 512] bf16 HBM; row Nc is all zeros (the null key)
    positions_km: nl.NkiTensor = None,  # [128, 8, 4] int32 HBM: row t's 512 selected keys key-major (-1 none)
    rs_hook=None,  # perf: callable emitted right after the out ReduceScatter trigger (independent work fills its wait)
    row_hook=None,  # perf: callable emitted after each row's attention (independent background work)
    wq_pre=None,  # perf: this lane's wq_b [128, 10, 4096] already in SBUF (prefetched)
    wq_b_s=None, wo_a_s=None, wo_b_s=None,  # DSV41_ATTN_FP8: [2, N] fp32 output-column scales (weights = e4m3 codes)
):
    prg = nl.program_id(0)
    cq = _sb((ROWS, RD // 2)); nisa.dma_copy(dst=cq, src=cos_q, **_DMA)
    sq = _sb((ROWS, RD // 2)); nisa.dma_copy(dst=sq, src=sin_q, **_DMA)
    q = _q_proj(qr, wq_b[prg], cq, sq, w_pre=wq_pre, w_s=wq_b_s[prg] if wq_b_s is not None else None)
    # q^T per row: qt[d, t, c, h] = q[t, h, c*128 + d]
    qt = _sb((P_MAX, ROWS, HD // P_MAX, NH_LANE), nl.bfloat16)
    qps = nl.ndarray((P_MAX, NH_LANE, HD // P_MAX, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for h in range(NH_LANE):
        for c in range(HD // P_MAX):
            nisa.nc_transpose(dst=qps[0:P_MAX, h, c, 0:ROWS], data=q[0:ROWS, h, c * P_MAX:(c + 1) * P_MAX])
    # one permuted evacuation: qt[d, t, c, h] = qps[d, h, c, t]
    nisa.tensor_copy(dst=qt.reshape((P_MAX, ROWS * (HD // P_MAX) * NH_LANE)).ap(
        pattern=[[ROWS * (HD // P_MAX) * NH_LANE, P_MAX], [1, NH_LANE], [NH_LANE, HD // P_MAX],
                 [(HD // P_MAX) * NH_LANE, ROWS]], offset=0), src=qps)
    sk = _sb((NH_LANE, 1))
    nisa.dma_copy(dst=sk, src=sinks[prg].reshape((NH_LANE, 1)), **_DMA)
    # window keys: key-major [128, 2, 512] (slots 0..127, 128..135) and K^T
    wk = _sb((P_MAX, 2, HD), nl.bfloat16)
    from .attn_front import CACHE_FENCE_ON, CACHE_FENCE
    for rd in (nisa.dma_copy(dst=wk[0:P_MAX, 0, 0:HD], src=win_cache[0:P_MAX, 0:HD], **_DMA),
               nisa.dma_copy(dst=wk[0:WIN - P_MAX, 1, 0:HD], src=win_cache[P_MAX:WIN, 0:HD], **_DMA)):
        if CACHE_FENCE_ON and CACHE_FENCE.get("win") is not None:
            rd.depends_on(CACHE_FENCE["win"], kind=nisa.dependency.runtime)
    wkt = _key_major_to_kt(wk, 2, WIN - P_MAX)
    # every row's window mask on the 8 head partitions, one DMA
    wmr = _sb((NH_LANE, ROWS, WIN))
    nisa.dma_copy(dst=wmr, src=win_mask.ap(pattern=[[0, NH_LANE], [WIN, ROWS], [1, WIN]], offset=0), **_DMA)
    has_comp = positions_km is not None
    ntile = TOPK // P_MAX
    if has_comp:
        # gather offsets; a missing selection (-1) reads the null row Nc (all zeros: score 0, value 0), whose
        # exp(0 - max) the denominator then subtracts exactly (no score mask needed, any slot order is fine)
        nc0 = comp_cache.shape[0] - 1
        offs = _sb((P_MAX, ROWS, ntile), nl.int32)
        nisa.dma_copy(dst=offs, src=positions_km, **_DMA)
        bad = _sb((P_MAX, ROWS, ntile))
        nisa.tensor_scalar(dst=bad, data=offs, op0=nl.less, operand0=0)
        offf = _sb((P_MAX, ROWS, ntile))
        nisa.tensor_copy(dst=offf, src=offs)
        # off = off + bad * (nc0 + 1)  (-1 -> nc0)
        nisa.scalar_tensor_tensor(dst=offf, data=bad, op0=nl.multiply, operand0=float(nc0 + 1), op1=nl.add,
                                  operand1=offf)
        offu = _sb((P_MAX, ROWS, ntile), nl.uint32)
        nisa.tensor_copy(dst=offu, src=offf)
        # per row count of null slots, on the 8 head partitions: ones[128, 8]^T @ bad
        ones = _sb((P_MAX, NH_LANE), nl.bfloat16)
        nisa.memset(dst=ones, value=1.0)
        badb = _sb((P_MAX, ROWS * ntile), nl.bfloat16)
        nisa.tensor_copy(dst=badb, src=bad.reshape((P_MAX, ROWS * ntile)))
        cnt_ps = nl.ndarray((NH_LANE, ROWS * ntile), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=cnt_ps, stationary=ones, moving=badb)
        ninv = _sb((NH_LANE, ROWS, 1))
        nisa.tensor_reduce(dst=ninv, op=nl.add, data=cnt_ps.reshape((NH_LANE, ROWS, ntile)), axis=2, keepdims=True)
    o_all = _sb((NH_LANE, ROWS, HD), nl.bfloat16)
    nk = WIN + (TOPK if has_comp else 0)
    def _score(t):
        nk = WIN + (TOPK if has_comp else 0)
        s_ps = nl.ndarray((NH_LANE, WIN), dtype=nl.float32, buffer=nl.psum)
        for c in range(HD // P_MAX):
            nisa.nc_matmul(dst=s_ps, stationary=qt[0:P_MAX, t, c, 0:NH_LANE], moving=wkt[0:P_MAX, c, 0:WIN],
                           accumulate=(c > 0))
        s = _sb((NH_LANE, nk))
        nisa.scalar_tensor_tensor(dst=s[0:NH_LANE, 0:WIN], data=s_ps, op0=nl.multiply, operand0=softmax_scale,
                                  op1=nl.add, operand1=wmr[0:NH_LANE, t, 0:WIN])
        if has_comp:
            kg = _sb((P_MAX, ntile, HD), nl.bfloat16)
            gk = nisa.dma_copy(
                dst=kg,
                src=comp_cache.ap(pattern=[[HD, TOPK], [1, HD]], offset=0, vector_offset=offu[0:P_MAX, t, 0:ntile],
                                  indirect_dim=0),
                **_OOB_DBG,
            )
            if CACHE_FENCE_ON and CACHE_FENCE.get("comp") is not None:
                gk.depends_on(CACHE_FENCE["comp"], kind=nisa.dependency.runtime)
            kgt = _key_major_to_kt(kg, ntile)
            c_ps = nl.ndarray((NH_LANE, TOPK), dtype=nl.float32, buffer=nl.psum)
            for c in range(HD // P_MAX):
                nisa.nc_matmul(dst=c_ps, stationary=qt[0:P_MAX, t, c, 0:NH_LANE], moving=kgt[0:P_MAX, c, 0:TOPK],
                               accumulate=(c > 0))
            nisa.tensor_scalar(dst=s[0:NH_LANE, WIN:nk], data=c_ps, op0=nl.multiply, operand0=softmax_scale)
        return s, (kg if has_comp else None)

    def _rest(t, s, kg):
        # softmax with sink: m = max(-1e30, max_k s); p = exp(s - m); den = sum p + exp(sink - m) - ninv exp(-m)
        m = _sb((NH_LANE, 1))
        nisa.tensor_reduce(dst=m, op=nl.maximum, data=s, axis=1, keepdims=True)
        nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=-1e30)
        nm = _sb((NH_LANE, 1))
        nisa.tensor_scalar(dst=nm, data=m, op0=nl.multiply, operand0=-1.0)
        p = _sb((NH_LANE, nk))
        den = _sb((NH_LANE, 1))
        nisa.activation(dst=p, op=nl.exp, data=s, bias=nm, reduce_op=nl.add, reduce_res=den)
        es = _sb((NH_LANE, 1))
        nisa.activation(dst=es, op=nl.exp, data=sk, bias=nm)
        nisa.tensor_tensor(dst=den, data1=den, data2=es, op=nl.add)
        if has_comp:
            e0 = _sb((NH_LANE, 1))
            nisa.activation(dst=e0, op=nl.exp, data=nm)
            nisa.tensor_tensor(dst=e0, data1=e0, data2=ninv[0:NH_LANE, t, 0:1], op=nl.multiply)
            nisa.tensor_tensor(dst=den, data1=den, data2=e0, op=nl.subtract)
        nisa.reciprocal(dst=den, data=den)
        pb = _sb((NH_LANE, nk), nl.bfloat16)
        nisa.tensor_copy(dst=pb, src=p)
        # PV: transpose P per key tile -> [keys, heads], moving = keys (key-major)
        o_ps = nl.ndarray((NH_LANE, HD), dtype=nl.float32, buffer=nl.psum)
        tiles = [(0, P_MAX, wk, 0), (P_MAX, WIN - P_MAX, wk, 1)]
        if has_comp:
            tiles += [(WIN + i * P_MAX, P_MAX, kg, i) for i in range(ntile)]
        pt_ps = nl.ndarray((P_MAX, len(tiles), NH_LANE), dtype=nl.bfloat16, buffer=nl.psum)
        for i, (k0, kn, src, ti) in enumerate(tiles):
            nisa.nc_transpose(dst=pt_ps[0:kn, i, 0:NH_LANE], data=pb[0:NH_LANE, k0:k0 + kn])
        pt = _sb((P_MAX, len(tiles), NH_LANE), nl.bfloat16)
        nisa.tensor_copy(dst=pt[0:P_MAX, 0:1, 0:NH_LANE], src=pt_ps[0:P_MAX, 0:1, 0:NH_LANE])
        nisa.tensor_copy(dst=pt[0:WIN - P_MAX, 1:2, 0:NH_LANE], src=pt_ps[0:WIN - P_MAX, 1:2, 0:NH_LANE])
        if has_comp:
            nisa.tensor_copy(dst=pt[0:P_MAX, 2:len(tiles), 0:NH_LANE], src=pt_ps[0:P_MAX, 2:len(tiles), 0:NH_LANE])
        for i, (k0, kn, src, ti) in enumerate(tiles):
            nisa.nc_matmul(dst=o_ps, stationary=pt[0:kn, i, 0:NH_LANE], moving=src[0:kn, ti, 0:HD], accumulate=(i > 0))
        nisa.tensor_scalar(dst=o_all[0:NH_LANE, t, 0:HD], data=o_ps, op0=nl.multiply, operand0=den)
        if row_hook is not None:
            row_hook()

    # perf: software pipeline over the rows - row t+1's scores (gather, K^T transposes, QK matmuls) are emitted
    # before row t's softmax / PV, so the in-order PE works on t+1 while Vector / Scalar run t's softmax
    cur = _score(0)
    for t in range(ROWS):
        nxt = _score(t + 1) if t + 1 < ROWS else None
        _rest(t, *cur)
        cur = nxt
    # every row at once: inverse RoPE at the row's position (all heads), then FP8 act-quant (block 32)
    ct = _sb((NH_LANE, ROWS, RD // 2)); st = _sb((NH_LANE, ROWS, RD // 2))
    nisa.dma_copy(dst=ct, src=cos_q.ap(pattern=[[0, NH_LANE], [RD // 2, ROWS], [1, RD // 2]], offset=0), **_DMA)
    nisa.dma_copy(dst=st, src=sin_q.ap(pattern=[[0, NH_LANE], [RD // 2, ROWS], [1, RD // 2]], offset=0), **_DMA)
    fq.rope_tail(o_all, ct, st, RD, inverse=True)
    # perf: on 128 partitions (HBM bounce), exact
    oq = fq.fq_fp8_block_wide(o_all.reshape((NH_LANE, ROWS * HD)), P_MAX, 32).reshape((NH_LANE, ROWS, HD))
    # all rows' outputs, transposed for wo_a: oT[d, c = head*4 + d//128, t]
    oT = _sb((P_MAX, NH_LANE * HD // P_MAX, ROWS), nl.bfloat16)
    tq = nl.ndarray((P_MAX, ROWS, HD // P_MAX, NH_LANE), dtype=nl.bfloat16, buffer=nl.psum)
    for t in range(ROWS):
        for c in range(HD // P_MAX):
            nisa.nc_transpose(dst=tq[0:P_MAX, t, c, 0:NH_LANE], data=oq[0:NH_LANE, t, c * P_MAX:(c + 1) * P_MAX])
    # one permuted evacuation: oT[d, h*4 + c, t] = tq[d, t, c, h]
    NC4 = HD // P_MAX
    nisa.tensor_copy(dst=oT.reshape((P_MAX, NH_LANE * NC4 * ROWS)).ap(
        pattern=[[NH_LANE * NC4 * ROWS, P_MAX], [1, ROWS], [ROWS, NC4], [NC4 * ROWS, NH_LANE]], offset=0), src=tq)
    # wo_a (group-local): lora [8, 1024]
    KA = NH_LANE * HD // P_MAX  # 32
    wa = _sb((P_MAX, KA, OL), nl.float8_e4m3 if wo_a_s is not None else nl.bfloat16)
    nisa.dma_copy(dst=wa, src=wo_a[prg], **_DMA)
    sca = _scale_rows(wo_a_s[prg], OL) if wo_a_s is not None else None
    lora = _sb((ROWS, OL), nl.bfloat16)
    for n in range(OL // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KA):
            nisa.nc_matmul(dst=ps, stationary=oT[0:P_MAX, c, 0:ROWS], moving=wa[0:P_MAX, c, n * 512:(n + 1) * 512],
                           accumulate=(c > 0))
        _evac(lora[0:ROWS, n * 512:(n + 1) * 512], ps, sca, slice(n * 512, (n + 1) * 512))
    # wo_b partial over this group's 1024 lora dims (the Linear act-quantizes its input, block 32)
    lq = fq.fq_fp8_block(lora, 32)
    KB = OL // P_MAX
    lt_ps = nl.ndarray((P_MAX, KB, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KB):
        nisa.nc_transpose(dst=lt_ps[0:P_MAX, c, 0:ROWS], data=lq[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    lt = _sb((P_MAX, KB, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=lt, src=lt_ps)
    wb = _sb((P_MAX, KB, H), nl.float8_e4m3 if wo_b_s is not None else nl.bfloat16)
    nisa.dma_copy(dst=wb, src=wo_b[prg], **_DMA)
    scb = _scale_rows(wo_b_s[prg], H) if wo_b_s is not None else None
    part = _sb((ROWS, H))
    for n in range(H // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KB):
            nisa.nc_matmul(dst=ps, stationary=lt[0:P_MAX, c, 0:ROWS], moving=wb[0:P_MAX, c, n * 512:(n + 1) * 512],
                           accumulate=(c > 0))
        _evac(part[0:ROWS, n * 512:(n + 1) * 512], ps, scb, slice(n * 512, (n + 1) * 512))
    # sum over the 8 lanes: swap column halves with the peer program, then ReduceScatter rows over the chip
    half = H // 2
    mine = prg * half
    other = (1 - prg) * half
    recv = _sb((ROWS, half))
    send = _sb((ROWS, half))
    nisa.tensor_copy(dst=send, src=part[0:ROWS, other:other + half])
    nisa.sendrecv(src=send, dst=recv, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=_PIPE_OUT)
    acc = _sb((ROWS, half))
    nisa.tensor_tensor(dst=acc, data1=part[0:ROWS, mine:mine + half], data2=recv, op=nl.add)
    red = _sb((T_SHARD, half))
    ncc.reduce_scatter(srcs=[acc], dsts=[red], op=nl.add, replica_group=chip_group, collective_dim=0)
    if rs_hook is not None:
        rs_hook()
    rb = _sb((T_SHARD, half), nl.bfloat16)
    nisa.tensor_copy(dst=rb, src=red)
    nisa.dma_copy(dst=out_rows[0:T_SHARD, mine:mine + half], src=rb, **_DMA)
    nisa.core_barrier(data=out_rows, cores=(0, 1))
    return out_rows

