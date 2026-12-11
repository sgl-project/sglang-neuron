"""DeepSeek-V4.1 decode attention, part A ("front"): norm -> projections -> KV / compressed-KV / index-K writes.

Per chip one slot (sequence), 4 ranks x 2 LNC programs = 8 lanes, lane l = 2 * (rank in chip) + program. Each rank
owns T_SHARD = 2 of the slot's ROWS = 8 verify rows (row = 2 * rank + t). Every rank keeps a full replica of its
slot's caches (kernel tensors are per rank), so after one row gather every rank holds everything it needs.

Steps (inference/model.py Attention.forward / Compressor / Indexer, decode, one token per row):
 1. attn_norm of the rank's 2 rows; all-gather -> X [8, H] (raw, for the bf16 projections) and act-quantized Xq
    (FP8 block 32, ue8m0: the input of every FP8 Linear).
 2. Down projections, lane-split by output columns (w1 on Xq: wq_a 1280/8 | wkv 512/8; w2 on X: compressor
    wkv 512/8 (| wgate 512/8 at ratio 2) | indexer weights_proj 32/8), then one sendrecv + one lane-local
    all-gather over the chip assemble every column on every lane.
 3. qr = q_norm(qr); kv = fakequant_fp8(rope(kv_norm(kv))) -> the window rows.
 4. KV-source layers: ratio 1 latent = norm(ckv); ratio 2 latent = norm(softmax-pooled (prev, cur) pair), prev =
    the row before (row 0: the carried state). Index-K owners: k = fakequant_fp4_ue8m0(rope(k_norm(wk latent)));
    compressed row = fakequant_fp4_e4m3(rope(latent)). Rope of a compressed row is at its group's first position.
 5. Program 0 scatters the window rows (ring slot, host-computed), compressed rows and index-K rows (compressed
    index, out-of-range sentinel for rows that complete no group) into the caches; core barrier.

Layouts: weights are host-prepared per rank: w1/w2 [2 programs, 128, H/128, N] bf16 (k = c * 128 + p),
idx_wk_t [512, 128] bf16 (= wk^T). Rope tables are per row, host-computed (YaRN etc.), [8, 32] fp32.
"""



import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup
import nki.collectives as ncc

from . import fq

P_MAX = 128
H = 5120
KC = H // P_MAX  # 40 contraction chunks
ROWS = 8
T_SHARD = 2
LANES = 8
QL = 1280  # q_lora_rank
HD = 512  # head_dim (= kv width)
RD = 64  # rope dim
IDX_H = 32
IDX_D = 128
OOB = 1 << 30
_DMA = {"dge_mode": nisa.dge_mode.none}
_PIPE_FRONT = 21


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def front_widths(ratio: int, kv_source: bool, index_source: bool):
    """(N1, N2, column offsets) of one lane's projection slice."""
    n1 = QL // LANES + HD // LANES  # 160 + 64
    n2 = 0
    if kv_source:
        n2 += HD // LANES * (2 if ratio == 2 else 1)
    if index_source:
        n2 += IDX_H // LANES
    return n1, n2


def _transpose_rows(rows_sb: nl.NkiTensor, dtype=nl.bfloat16):
    """rows [8, H] SBUF -> feature-major [128, KC, 8] SBUF (chunk c holds features c*128 .. c*128+127)."""
    R = rows_sb.shape[0]
    ps = nl.ndarray((P_MAX, KC, R), dtype=dtype, buffer=nl.psum)
    for c in range(KC):
        nisa.nc_transpose(dst=ps[0:P_MAX, c, 0:R], data=rows_sb[0:R, c * P_MAX:(c + 1) * P_MAX])
    t = _sb((P_MAX, KC, R), dtype)
    nisa.tensor_copy(dst=t, src=ps)
    return t


def _scale_rows(s_hbm: nl.NkiTensor, n: int):
    """DSV41_ATTN_FP8: an output-column scale row [n] fp32 HBM broadcast to the 8 rows [8, n] SBUF."""
    t = _sb((ROWS, n))
    nisa.dma_copy(dst=t, src=s_hbm.ap(pattern=[[0, ROWS], [1, n]]), **_DMA)
    return t


def _proj(xt: nl.NkiTensor, w_hbm: nl.NkiTensor, n: int, w_pre=None, w_s=None):
    """[8, n] fp32 PSUM -> SBUF of X @ W for one lane: xt [128, KC, 8], w_hbm [128, KC, n] bf16 (w_pre: the weights
    already loaded, perf prefetch)."""
    if w_pre is not None:
        assert w_s is None, "FP8 attention weights: no prefetch path"
        w = w_pre
    else:
        w = _sb((P_MAX, KC, n), nl.float8_e4m3 if w_s is not None else nl.bfloat16)
        nisa.dma_copy(dst=w, src=w_hbm, **_DMA)
    ps = nl.ndarray((ROWS, n), dtype=nl.float32, buffer=nl.psum)
    for c in range(KC):
        nisa.nc_matmul(dst=ps, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c, 0:n], accumulate=(c > 0))
    o = _sb((ROWS, n))
    if w_s is not None:  # e4m3 codes x the column's power-of-two scale: exact, = today's bf16 weights' product
        nisa.tensor_tensor(dst=o, data1=ps, data2=_scale_rows(w_s, n), op=nl.multiply)
    else:
        nisa.tensor_copy(dst=o, src=ps)
    return o


# DSV41_CACHE_FENCE=1 (debug / candidate fix, default OFF): the latest win / comp / idxk cache scatter -> its
# core_barrier depends on it (runtime semaphore), and every later read of that cache (attention window loads, the
# compressed gather, the indexer's in-loop key reads) depends on the barrier instruction. CACHE_FENCE holds the
# latest fence per cache kind for the readers (reset per kernel trace by dsv41_gk).
CACHE_FENCE_ON = __import__("os").environ.get("DSV41_CACHE_FENCE", "0") == "1"
CACHE_FENCE = {}
_CF_VARIANT = __import__("os").environ.get("DSV41_CF_VARIANT", "1")  # fence form (compile bisect)


def _scatter_rows(cache: nl.NkiTensor, rows_sb: nl.NkiTensor, slots_hbm: nl.NkiTensor):
    """cache [N, D] (HBM, same dtype as rows_sb [8, D]) row slots[t] <- rows_sb[t]; slot >= N skipped."""
    N, D = cache.shape
    sl = _sb((ROWS, 1), nl.int32)
    nisa.dma_copy(dst=sl, src=slots_hbm, **_DMA)
    slu = _sb((ROWS, 1), nl.uint32)
    nisa.tensor_copy(dst=slu, src=sl)
    return nisa.dma_copy(
        dst=cache.ap(pattern=[[D, ROWS], [1, D]], offset=0, vector_offset=slu[0:ROWS, 0:1], indirect_dim=0),
        src=rows_sb[0:ROWS, 0:D],
        oob_mode=nisa.oob_mode.skip,
    )


_IDXK_FP8 = "idx" in __import__("os").environ.get("DSV41_KV_FP8", "")
_IDXK_CONST = __import__("os").environ.get("DSV41_KV_FP8_IDX_CONST", "")
# the FP8 idx writer's indirect code scatter: DSV41_IDXW_DGE=hw puts its descriptors on the hardware DGE (profile:
# the default software DGE on GpSimd cost +0.57 ms a step at the pair layout's 2-byte d stride)
_IDXW_HW = __import__("os").environ.get("DSV41_IDXW_DGE", "hw") == "hw"  # default hw (+0.57 -> +0.1 ms a step)


def _scatter_idx_fp8(cache: nl.NkiTensor, rows_sb: nl.NkiTensor, offs_hbm: nl.NkiTensor):
    """DSV41_KV_FP8=idx (contract v1 idx record): the 8 rows' index keys [8, 128] bf16 (the
    MXFP4 fake-quant) -> e4m3 codes against a per-row pow2 scale S = 2^ceil(log2(rowmax / 224)) (zero rows: rowmax 1,
    as tests/kvfp8_ref.py), written into the pre-transposed record cache uint8 [NB, 132 KB]: codes at byte
    offs[t, 0] + d KB, the fp32 scale at fp32 element offs[t, 1]. Exact (codes x S == the key). OOB offsets skip."""
    D = rows_sb.shape[1]
    NB = int(cache.shape[0])
    REC = int(cache.shape[1]) * (2 if cache.dtype == nl.bfloat16 else 1)  # bytes a record (pair caches: bf16-typed)
    KB = REC // (D + 4)
    dstep = 2 if cache.dtype == nl.bfloat16 else KB  # pair layout [KB/2][128 d][2]: d stride 2 B; plain [d][KB]
    xf = _sb((ROWS, D))
    nisa.tensor_copy(dst=xf, src=rows_sb[0:ROWS, 0:D])
    ab = _sb((ROWS, D))
    nisa.activation(dst=ab, op=nl.abs, data=xf)
    am = _sb((ROWS, 1))
    nisa.tensor_reduce(dst=am, op=nl.maximum, data=ab, axis=1, keepdims=True)
    # zero row -> rowmax 1 (kvfp8_ref _pow2_scale); amax / 224 > 0 is normal for every nonzero key
    z = _sb((ROWS, 1))
    nisa.tensor_scalar(dst=z, data=am, op0=nl.equal, operand0=0.0)
    nisa.tensor_tensor(dst=am, data1=am, data2=z, op=nl.add)
    nisa.tensor_scalar(dst=am, data=am, op0=nl.multiply, operand0=1.0 / 224.0)
    if _IDXK_CONST:  # contract v1.2 candidate: every key at the ONE scale 2^k (the score loop folds it into head_w)
        sk = 2.0 ** int(_IDXK_CONST)
        s = _sb((ROWS, 1))
        nisa.memset(dst=s, value=sk)
        c8 = _sb((ROWS, D), nl.float8_e4m3)
        nisa.tensor_scalar(dst=c8, data=xf, op0=nl.multiply, operand0=1.0 / sk)
        # exactness under 2^k (codes x 2^k == key, |code| <= 240): rows that miss -> the integrity counter (gbad)
        dq = _sb((ROWS, D))
        nisa.tensor_scalar(dst=dq, data=c8, op0=nl.multiply, operand0=sk)
        ne = _sb((ROWS, D))
        nisa.tensor_tensor(dst=ne, data1=dq, data2=xf, op=nl.not_equal)
        miss = _sb((P_MAX, 1))
        nisa.memset(dst=miss, value=0.0)
        nisa.tensor_reduce(dst=miss[0:ROWS, 0:1], op=nl.add, data=ne, axis=1, keepdims=True)
        from . import indexer as _ix
        if _ix.GATHER_CHECK:
            _ix.LAST_BAD.append(miss)
    else:
        s, inv = fq._pow2_ceil_and_inv(am.reshape((ROWS, 1, 1)))
        c8 = _sb((ROWS, D), nl.float8_e4m3)
        nisa.tensor_tensor(dst=c8, data1=xf, data2=inv.reshape((ROWS, 1)).broadcast(1, D), op=nl.multiply)
    off = _sb((ROWS, 2), nl.int32)
    nisa.dma_copy(dst=off, src=offs_hbm, **_DMA)
    # bit reinterpretation, NOT a tensor_copy: the engines convert int32 through fp32, and the record byte offsets pass
    # 2^24 beyond ~127K keys (1M: up to 1.4e8), so the copy rounded odd offsets (the newest ratio-2 key's codes
    # landed on its pair neighbour at 1M; 16K was exact)
    offu = off.view(nl.uint32)
    flat8 = cache.view(nl.float8_e4m3).reshape((NB * REC, 1))
    flat32 = cache.view(nl.float32).reshape((NB * REC // 4, 1))
    if _IDXW_HW:
        # one HWDGE DMA a row with a runtime scalar offset (hardware descriptors; the indirect form is SWDGE-only and
        # its per-element descriptors on GpSimd cost +0.57 ms a step). No OOB skip here: the host maps OOB rows to the
        # cache's spare last tile (host.IDX_SPARE_TILE), which no reader touches.
        o1 = _sb((1, 2 * ROWS), nl.int32)
        nisa.dma_copy(dst=o1, src=offs_hbm.reshape((1, 2 * ROWS)), **_DMA)
        w = None
        for t in range(ROWS):
            rc = nisa.scalar_load(o1[0:1, 2 * t:2 * t + 1])
            rs = nisa.scalar_load(o1[0:1, 2 * t + 1:2 * t + 2])
            w = nisa.dma_copy(dst=flat8.ap(pattern=[[1, 1], [dstep, D]], offset=0, scalar_offset=rc, indirect_dim=0),
                              src=c8[t:t + 1, 0:D], dge_mode=nisa.dge_mode.hwdge)
            nisa.dma_copy(dst=flat32.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=rs, indirect_dim=0),
                          src=s.reshape((ROWS, 1))[t:t + 1, 0:1], dge_mode=nisa.dge_mode.hwdge)
        return w
    w = nisa.dma_copy(
        dst=flat8.ap(pattern=[[1, ROWS], [dstep, D]], offset=0, vector_offset=offu[0:ROWS, 0:1], indirect_dim=0),
        src=c8[0:ROWS, 0:D], oob_mode=nisa.oob_mode.skip)
    nisa.dma_copy(
        dst=flat32.ap(pattern=[[1, ROWS], [1, 1]], offset=0, vector_offset=offu[0:ROWS, 1:2], indirect_dim=0),
        src=s.reshape((ROWS, 1)), oob_mode=nisa.oob_mode.skip)
    return w


def attn_front(
    x_rows: nl.NkiTensor,  # [2, H] bf16: this rank's attention input rows (hc_pre output, before attn_norm)
    norm_w: nl.NkiTensor,  # [H] fp32
    w1: nl.NkiTensor,  # [2, 128, KC, N1] bf16
    w2: nl.NkiTensor,  # [2, 128, KC, N2] bf16 or None
    q_norm_w: nl.NkiTensor,  # [1280] fp32
    kv_norm_w: nl.NkiTensor,  # [512] fp32
    cos_q: nl.NkiTensor, sin_q: nl.NkiTensor,  # [8, 32] fp32: row positions, this layer's rope
    win_slot: nl.NkiTensor,  # [8, 1] int32 ring slot per row (OOB: padding row)
    win_cache: nl.NkiTensor,  # [W, 512] bf16
    chip_group: ReplicaGroup,
    ratio: int,
    kv_source: bool,
    index_source: bool,
    eps: float,
    comp_norm_w: nl.NkiTensor = None,  # [512] fp32
    idx_wk_t: nl.NkiTensor = None,  # [512, 128] bf16
    idx_k_norm_w: nl.NkiTensor = None,  # [128] fp32
    cos_g: nl.NkiTensor = None, sin_g: nl.NkiTensor = None,  # [8, 32] fp32: group-start positions, compress rope
    comp_slot: nl.NkiTensor = None,  # [8, 1] int32 compressed index per row (OOB: no group completes)
    carry_in: nl.NkiTensor = None,  # [1, 1024] fp32: ratio 2 pending (kv | gate) of the row before row 0
    comp_cache: nl.NkiTensor = None,  # [Nc, 512] bf16
    idxk_cache: nl.NkiTensor = None,  # [Nc, 128] bf16
    pre_normed: bool = False,  # x_rows is already normalized (DSpark main_x): skip attn_norm
    w1_pre=None,  # perf: this lane's w1 [128, KC, N1] already in SBUF (prefetched)
    w1_s=None,  # DSV41_ATTN_FP8: [2, N1] fp32 output-column scales (w1 then holds e4m3 codes)
    idxo=None,  # DSV41_KV_FP8=idx: [8, 2] int32 record offsets of each row's index key (code byte, scale fp32)
):
    """Returns dict of SBUF tiles: qr [8,1280] bf16, widx [8,32] bf16 (index sources), kv [8,512] bf16 (window rows),
    latent [8,512] bf16 (kv sources), state [8,1024] fp32 (ratio 2: each row's (kv|gate), the next carry)."""
    prg = nl.program_id(0)
    owns_k = kv_source and index_source
    n1, n2 = front_widths(ratio, kv_source, index_source)

    # 1. attn_norm on the rank's rows, then gather the slot's 8 rows (raw and act-quantized)
    xo = _sb((T_SHARD, H), nl.bfloat16)
    nisa.dma_copy(dst=xo, src=x_rows, **_DMA)
    both = _sb((T_SHARD, 2, H), nl.bfloat16)
    if pre_normed:
        nisa.tensor_copy(dst=both[0:T_SHARD, 0, 0:H], src=xo)
        xsrc = (xo, H, 0)
    else:
        nw = fq.load_row_bcast(norm_w, T_SHARD, H)
        fq.rmsnorm_rows(xo, nw, eps, out=both[0:T_SHARD, 0, 0:H])
        xsrc = (both, 2 * H, 0)
    # perf: the act-quant spread over 80 partitions (HBM bounce) and written straight into the gather source (exact);
    # (on the 2 row partitions instead: measured slower, e13)
    fq.fq_fp8_block_wide(both[0:T_SHARD, 0, 0:H], 80, 32, src=xsrc, dst=(both, 2 * H, H, both[0:T_SHARD, 1, 0:H]))
    allr = _sb((ROWS, 2, H), nl.bfloat16)
    ncc.all_gather(srcs=[both.reshape((T_SHARD, 2 * H))], dsts=[allr.reshape((ROWS, 2 * H))],
                   replica_group=chip_group, collective_dim=0)
    X = allr[0:ROWS, 0, 0:H]
    Xq = allr[0:ROWS, 1, 0:H]

    # 2. lane-split down projections
    xqt = _transpose_rows(Xq)
    p1 = _proj(xqt, w1[prg] if w1 is not None else None, n1, w_pre=w1_pre,
               w_s=w1_s[prg] if w1_s is not None else None)
    W = n1 + n2
    lane = _sb((ROWS, W))
    nisa.tensor_copy(dst=lane[0:ROWS, 0:n1], src=p1)
    if n2:
        xt = _transpose_rows(X)
        p2 = _proj(xt, w2[prg], n2)
        nisa.tensor_copy(dst=lane[0:ROWS, n1:W], src=p2)
    pair = _sb((ROWS, 2, W))
    nisa.tensor_copy(dst=pair[0:ROWS, prg, 0:W], src=lane)
    nisa.sendrecv(src=lane, dst=pair[0:ROWS, 1 - prg, 0:W], send_to_rank=1 - prg, recv_from_rank=1 - prg,
                  pipe_id=_PIPE_FRONT)
    full = _sb((ROWS, 4, 2, W))
    ncc.all_gather(srcs=[pair.reshape((ROWS, 2 * W))], dsts=[full.reshape((ROWS, 8 * W))],
                   replica_group=chip_group, collective_dim=1)
    lanes = full.reshape((ROWS, LANES, W))

    def assemble(c0, width, dtype):
        out = _sb((ROWS, LANES, width), dtype)
        nisa.tensor_copy(dst=out, src=lanes[0:ROWS, 0:LANES, c0:c0 + width])
        return out.reshape((ROWS, LANES * width))

    qw, kw = QL // LANES, HD // LANES
    res = {}
    # 3. q / window kv
    qr_raw = assemble(0, qw, nl.bfloat16)  # wq_a output is bf16 in the reference
    res["qr"] = fq.rmsnorm_rows(qr_raw, fq.load_row_bcast(q_norm_w, ROWS, QL), eps)
    kv_raw = assemble(qw, kw, nl.bfloat16)
    kvn = fq.rmsnorm_rows(kv_raw, fq.load_row_bcast(kv_norm_w, ROWS, HD), eps)
    cq = _sb((ROWS, RD // 2)); nisa.dma_copy(dst=cq, src=cos_q, **_DMA)
    sq = _sb((ROWS, RD // 2)); nisa.dma_copy(dst=sq, src=sin_q, **_DMA)
    fq.rope_tail(kvn, cq, sq, RD)
    res["kv"] = fq.fq_fp8_block(kvn, 32)
    res["cos_q"], res["sin_q"] = cq, sq
    col = n1
    if kv_source:
        if ratio == 1:
            ckv = assemble(col, kw, nl.bfloat16)  # bf16 Linear
            col += kw
            pooled = ckv
        else:
            ckv = assemble(col, kw, nl.float32)
            cg = assemble(col + kw, kw, nl.float32)
            col += 2 * kw
            state = _sb((ROWS, 2 * HD))
            nisa.tensor_copy(dst=state[0:ROWS, 0:HD], src=ckv)
            nisa.tensor_copy(dst=state[0:ROWS, HD:2 * HD], src=cg)
            res["state"] = state
            prev = _sb((ROWS, 2 * HD))
            nisa.dma_copy(dst=prev[0:1, 0:2 * HD], src=carry_in, **_DMA)
            nisa.dma_copy(dst=prev[1:ROWS, 0:2 * HD], src=state[0:ROWS - 1, 0:2 * HD])
            # softmax over the pair (prev, cur) per feature, then the weighted sum
            m = _sb((ROWS, HD))
            nisa.tensor_tensor(dst=m, data1=prev[0:ROWS, HD:2 * HD], data2=cg, op=nl.maximum)
            ep = _sb((ROWS, HD))
            ec = _sb((ROWS, HD))
            nisa.tensor_tensor(dst=ep, data1=prev[0:ROWS, HD:2 * HD], data2=m, op=nl.subtract)
            nisa.activation(dst=ep, op=nl.exp, data=ep)
            nisa.tensor_tensor(dst=ec, data1=cg, data2=m, op=nl.subtract)
            nisa.activation(dst=ec, op=nl.exp, data=ec)
            den = _sb((ROWS, HD))
            nisa.tensor_tensor(dst=den, data1=ep, data2=ec, op=nl.add)
            nisa.reciprocal(dst=den, data=den)
            num = _sb((ROWS, HD))
            nisa.tensor_tensor(dst=ep, data1=ep, data2=prev[0:ROWS, 0:HD], op=nl.multiply)
            nisa.tensor_tensor(dst=ec, data1=ec, data2=ckv, op=nl.multiply)
            nisa.tensor_tensor(dst=num, data1=ep, data2=ec, op=nl.add)
            pooled = _sb((ROWS, HD), nl.bfloat16)  # kv.to(dtype) before the norm
            nisa.tensor_tensor(dst=pooled, data1=num, data2=den, op=nl.multiply)
        latent = fq.rmsnorm_rows(pooled, fq.load_row_bcast(comp_norm_w, ROWS, HD), eps)
        res["latent"] = latent
        cg_ = _sb((ROWS, RD // 2)); nisa.dma_copy(dst=cg_, src=cos_g, **_DMA)
        sg_ = _sb((ROWS, RD // 2)); nisa.dma_copy(dst=sg_, src=sin_g, **_DMA)
        if owns_k:
            # index key: k_norm(wk latent) -> rope -> fp4 (ue8m0, 32)
            lt = _sb((P_MAX, HD // P_MAX, ROWS), nl.bfloat16)
            pst = nl.ndarray((P_MAX, HD // P_MAX, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
            for c in range(HD // P_MAX):
                nisa.nc_transpose(dst=pst[0:P_MAX, c, 0:ROWS], data=latent[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
            nisa.tensor_copy(dst=lt, src=pst)
            wk = _sb((P_MAX, HD // P_MAX, IDX_D), nl.bfloat16)
            nisa.dma_copy(dst=wk, src=idx_wk_t.reshape((HD // P_MAX, P_MAX, IDX_D)).ap(
                pattern=[[IDX_D, P_MAX], [P_MAX * IDX_D, HD // P_MAX], [1, IDX_D]], offset=0), **_DMA)
            psk = nl.ndarray((ROWS, IDX_D), dtype=nl.float32, buffer=nl.psum)
            for c in range(HD // P_MAX):
                nisa.nc_matmul(dst=psk, stationary=lt[0:P_MAX, c, 0:ROWS], moving=wk[0:P_MAX, c, 0:IDX_D],
                               accumulate=(c > 0))
            kraw = _sb((ROWS, IDX_D), nl.bfloat16)
            nisa.tensor_copy(dst=kraw, src=psk)
            kn = fq.rmsnorm_rows(kraw, fq.load_row_bcast(idx_k_norm_w, ROWS, IDX_D), eps)
            fq.rope_tail(kn, cg_, sg_, RD)
            res["idxk"] = fq.fq_fp4_block(kn, 32, False)
        lr = _sb((ROWS, HD), nl.bfloat16)
        nisa.tensor_copy(dst=lr, src=latent)
        fq.rope_tail(lr, cg_, sg_, RD)
        res["comp"] = fq.fq_fp4_block(lr, 16, True)
    if index_source:
        ww = IDX_H // LANES
        wraw = assemble(col, ww, nl.bfloat16)
        res["widx"] = wraw
        col += ww

    # 5. cache writes (program 0), then order them before any read
    ws = {}
    if prg == 0:
        ws["win"] = _scatter_rows(win_cache, res["kv"], win_slot)
        if kv_source:
            ws["comp"] = _scatter_rows(comp_cache, res["comp"], comp_slot)
            if owns_k:
                if _IDXK_FP8:
                    ws["idxk"] = _scatter_idx_fp8(idxk_cache, res["idxk"], idxo)
                else:
                    ws["idxk"] = _scatter_rows(idxk_cache, res["idxk"], comp_slot)

    def _bar(kind, data):
        # DSV41_CACHE_FENCE: neuronx-cc rejects runtime dependencies to or from a core_barrier (NCC_IXDR001), so the
        # fence is two GpSimd memsets around it (the barrier's engine, in order): m0 waits (semaphore) for this
        # program's scatter, the barrier is scheduled after m0, m1 after the barrier; readers wait (semaphore) on m1.
        m0 = None
        if CACHE_FENCE_ON:
            m0 = nisa.memset(dst=_sb((1, 1)), value=0.0, engine=nisa.engine.gpsimd)
            if kind in ws:  # program 0 signals only after its scatter has landed
                m0.depends_on(ws[kind], kind=nisa.dependency.runtime)
        b = nisa.core_barrier(data=data, cores=(0, 1))
        if CACHE_FENCE_ON:
            v = _CF_VARIANT
            if v in ("1", "3"):  # 2: GpSimd program order only
                b.depends_on(m0, kind=nisa.dependency.schedule)
            m1 = nisa.memset(dst=_sb((1, 1)), value=0.0, engine=nisa.engine.gpsimd)
            if v == "3":
                m1.depends_on(b, kind=nisa.dependency.schedule)
            CACHE_FENCE[kind] = m1

    _bar("win", win_cache)
    if kv_source:
        _bar("comp", comp_cache)
        if owns_k:
            _bar("idxk", idxk_cache)
    return res


def _out(t, name):
    o = nl.ndarray(t.shape, dtype=t.dtype, buffer=nl.shared_hbm, name=name)
    if nl.program_id(0) == 0:
        nisa.dma_copy(dst=o, src=t, **_DMA)
    return o


def attn_front_test(x_rows, norm_w, w1, w2, q_norm_w, kv_norm_w, cos_q, sin_q, win_slot, win_cache, comp_norm_w,
                    idx_wk_t, idx_k_norm_w, cos_g, sin_g, comp_slot, carry_in, comp_cache, idxk_cache, chip_group,
                    ratio, kv_source, index_source, eps):
    """Unit-test entry: runs attn_front and returns its tiles plus the (aliased) caches."""
    r = attn_front(x_rows, norm_w, w1, w2 if w2.shape[-1] > 1 else None, q_norm_w, kv_norm_w, cos_q, sin_q,
                   win_slot, win_cache, chip_group, ratio, kv_source, index_source, eps, comp_norm_w=comp_norm_w,
                   idx_wk_t=idx_wk_t, idx_k_norm_w=idx_k_norm_w, cos_g=cos_g, sin_g=sin_g, comp_slot=comp_slot,
                   carry_in=carry_in, comp_cache=comp_cache, idxk_cache=idxk_cache)
    outs = [_out(r["qr"], "o_qr"), _out(r["kv"], "o_kv")]
    outs.append(_out(r["latent"], "o_lat") if "latent" in r else _out(r["kv"], "o_lat"))
    outs.append(_out(r["widx"], "o_widx") if "widx" in r else _out(r["kv"][0:ROWS, 0:IDX_H], "o_widx"))
    outs.append(_out(r["state"], "o_state") if "state" in r else _out(carry_in, "o_state"))
    return tuple(outs) + (win_cache, comp_cache, idxk_cache)
