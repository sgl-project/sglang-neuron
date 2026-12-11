"""Exact FP32 top-k of the decode indexer's candidate union, ties by the lowest key position (DSV41_INDEXER_RERANK).

The lanes' BF16 stage-1 candidates (indexer.idx_select) arrive with their exact FP32 scores and global positions in the
merge's row-snake layout: row t on partitions 16t .. 16t+15, F columns each (16 F candidates a row). Here, on chip:

  1. t = the k-th largest FP32 value of each row: a 32-step radix search on the order-preserving uint32 key of the
     FP32 bits (key = bits ^ 0x80000000 for a non-negative value, ~bits for a negative one), each step one compare +
     count over the row (the key -> FP32 inverse map is applied to the [128, 1] threshold only, so every compare is
     an FP32 compare; -0 is folded into +0 first);
  2. n_gt / n_ge = per-row counts of values > t / >= t; when some row has n_ge > k (an FP32 tie at the k-th value)
     a 21-step radix search (one runtime branch) finds the (k - n_gt)-th smallest position P* among that row's ties;
  3. sel = (v > t) or (v == t and pos <= P*): exactly k a row (fewer only when the row has fewer than k candidates).

Returned as the merge's ranking values (bf16): 1.0 for a selected live candidate, 0.5 for a selected dead one (pos
-1: only when the row has fewer than k live candidates), -1.0 otherwise, so indexer_topk_merge's top-k (a set: every
selected value outranks every unselected one) recovers exactly the selection. Row sums run on the PE as FP32
(counts < 2^24: exact); every bit operation is on uint32 / int32 tiles, every comparison of scores on FP32."""

import nki.isa as nisa
import nki.language as nl

P_MAX = 128
SNAKE = 16
POS_BITS = 21  # positions < 2^21 (ratio-1 keys at a 1M capacity: < 2^20)


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _sbz(shape, dtype=nl.float32):
    t = _sb(shape, dtype)
    nisa.memset(dst=t, value=0)
    return t


def consts():
    """Per-trace constants: ones_blk fp32 [128, 128] (1 where both partitions are in the same 16-row block),
    bitc uint32 [128, 32] (column b = 1 << b), c80 / cff uint32 [128, 1] (0x80000000 / 0xFFFFFFFF), part16 fp32
    [128, 1] (partition % 16)."""
    pi = _sb((P_MAX, 1), nl.int32)
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    pb = _sb((P_MAX, 1), nl.int32)
    nisa.tensor_scalar(dst=pb, data=pi, op0=nl.right_shift, operand0=4)
    pbf = _sb((P_MAX, 1))
    nisa.tensor_copy(dst=pbf, src=pb)
    ji = _sb((P_MAX, P_MAX), nl.int32)
    nisa.iota(dst=ji, pattern=[[1, P_MAX]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=ji, data=ji, op0=nl.right_shift, operand0=4)
    jf = _sb((P_MAX, P_MAX))
    nisa.tensor_copy(dst=jf, src=ji)
    ones_blk = _sb((P_MAX, P_MAX))
    nisa.tensor_scalar(dst=ones_blk, data=jf, op0=nl.equal, operand0=pbf)
    one = _sb((P_MAX, 32), nl.uint32)
    nisa.memset(dst=one, value=1)
    sh = _sb((P_MAX, 32), nl.uint32)
    nisa.iota(dst=sh, pattern=[[1, 32]], offset=0, channel_multiplier=0)
    bitc = _sb((P_MAX, 32), nl.uint32)
    nisa.tensor_tensor(dst=bitc, data1=one, data2=sh, op=nl.left_shift)
    c80 = _sb((P_MAX, 1), nl.uint32)
    nisa.tensor_copy(dst=c80, src=bitc[0:P_MAX, 31:32])
    cff = _sb((P_MAX, 1), nl.int32)
    nisa.memset(dst=cff, value=-1)
    p16 = _sb((P_MAX, 1), nl.int32)
    nisa.tensor_scalar(dst=p16, data=pi, op0=nl.bitwise_and, operand0=SNAKE - 1)
    part16 = _sb((P_MAX, 1))
    nisa.tensor_copy(dst=part16, src=p16)
    return dict(ones_blk=ones_blk, bitc=bitc, c80=c80, cff=cff.view(nl.uint32), part16=part16)


def row_sum(dst_sb, src_sb, c, ncols=1):
    """dst [128, n] fp32 SBUF = per-row (16-partition block) sums of src [128, n] fp32, on every partition of the row."""
    ps = nl.ndarray((P_MAX, ncols), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=c["ones_blk"], moving=src_sb, is_stationary_onezero=True, accumulate=False)
    nisa.tensor_copy(dst=dst_sb, src=ps)


def key_to_f32(dst_u, key_u, c, w):
    """dst = FP32 bits of the order-preserving uint32 key (inverse map) on [128, 1] tiles; w = scratch dict."""
    nisa.tensor_tensor(dst=w["a"], data1=key_u, data2=c["c80"], op=nl.bitwise_xor)  # non-negative: key ^ 2^31
    nisa.tensor_tensor(dst=dst_u, data1=key_u, data2=c["cff"], op=nl.bitwise_xor)  # negative: ~key
    nisa.tensor_scalar(dst=w["t"], data=key_u, op0=nl.right_shift, operand0=31)
    nisa.tensor_copy(dst=w["p"], src=w["t"])
    nisa.tensor_copy_predicated(dst=dst_u, src=w["a"], predicate=w["p"])


def exact_topk(v, pos, k: int, c, dbg=None):
    """v [128, F] fp32 SBUF (modified: -0 -> +0), pos [128, F] fp32 SBUF (exact ints, -1 dead) -> selv [128, F] bf16
    SBUF (1.0 / 0.5 / -1.0, see the module doc)."""
    F = v.shape[1]
    nisa.tensor_scalar(dst=v, data=v, op0=nl.add, operand0=0.0)
    w = dict(a=_sb((P_MAX, 1), nl.uint32), t=_sb((P_MAX, 1), nl.uint32), p=_sb((P_MAX, 1), nl.uint8))
    T = _sbz((P_MAX, 1), nl.uint32)
    cand = _sb((P_MAX, 1), nl.uint32)
    fb = _sb((P_MAX, 1), nl.uint32)
    junk = _sb((P_MAX, F))
    cnt = _sb((P_MAX, 1))
    tot = _sb((P_MAX, 1))
    cond = _sb((P_MAX, 1))
    cu = _sb((P_MAX, 1), nl.uint32)
    for b in range(31, -1, -1):
        nisa.tensor_tensor(dst=cand, data1=T, data2=c["bitc"][0:P_MAX, b:b + 1], op=nl.bitwise_or)
        key_to_f32(fb, cand, c, w)
        nisa.tensor_scalar_reduce(dst=junk, data=v, op0=nl.greater_equal, operand0=fb.view(nl.float32),
                                  reduce_op=nl.add, reduce_res=cnt)
        row_sum(tot, cnt, c)
        nisa.tensor_scalar(dst=cond, data=tot, op0=nl.greater_equal, operand0=float(k))
        nisa.tensor_copy(dst=cu, src=cond)
        if b:
            nisa.tensor_scalar(dst=cu, data=cu, op0=nl.left_shift, operand0=b)
        nisa.tensor_tensor(dst=T, data1=T, data2=cu, op=nl.bitwise_or)
    tb = _sb((P_MAX, 1), nl.uint32)
    key_to_f32(tb, T, c, w)
    t = tb.view(nl.float32)
    # counts > t / >= t, and the tie mask
    gt = _sb((P_MAX, F))
    nisa.tensor_scalar(dst=gt, data=v, op0=nl.greater, operand0=t)
    eq = _sb((P_MAX, F))
    nisa.tensor_scalar(dst=eq, data=v, op0=nl.equal, operand0=t)
    c_gt, c_eq = _sb((P_MAX, 1)), _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=c_gt, op=nl.add, data=gt, axis=1)
    nisa.tensor_reduce(dst=c_eq, op=nl.add, data=eq, axis=1)
    n_gt, n_eq = _sb((P_MAX, 1)), _sb((P_MAX, 1))
    row_sum(n_gt, c_gt, c)
    row_sum(n_eq, c_eq, c)
    # need = k - n_gt ties a row; branch iff some row has n_gt + n_eq > k
    need = _sb((P_MAX, 1))
    nisa.tensor_scalar(dst=need, data=n_gt, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(k))
    over = _sb((P_MAX, 1))
    nisa.tensor_tensor(dst=over, data1=n_eq, data2=need, op=nl.greater)
    anyo = _sb((1, 1))
    nisa.tensor_partition_reduce(dst=anyo, op=nl.maximum, data=over)
    fi = _sb((1, 1), nl.int32)
    nisa.tensor_copy(dst=fi, src=anyo)
    flag = nisa.scalar_load(fi)
    # P*: default 2^23 - 1 (every tie selected: tie positions are < 2^21, non-ties sit at 2^23); the branch finds the
    # need-th smallest tie position
    pstar = _sb((P_MAX, 1))
    nisa.memset(dst=pstar, value=float((1 << 23) - 1))
    pt = _sb((P_MAX, F))  # tie positions, 2^23 elsewhere
    nisa.tensor_scalar(dst=pt, data=pos, op0=nl.subtract, operand0=float(1 << 23))
    nisa.tensor_tensor(dst=pt, data1=pt, data2=eq, op=nl.multiply)
    nisa.tensor_scalar(dst=pt, data=pt, op0=nl.add, operand0=float(1 << 23))
    Pu = _sbz((P_MAX, 1), nl.uint32)
    pc_u = _sbz((P_MAX, 1), nl.uint32)
    pc_f = _sbz((P_MAX, 1))
    pj = _sbz((P_MAX, F))
    pcnt = _sbz((P_MAX, 1))
    ptot = _sbz((P_MAX, 1))
    pcond = _sbz((P_MAX, 1))
    pcu = _sbz((P_MAX, 1), nl.uint32)

    def ties(_):
        for b in range(POS_BITS - 1, -1, -1):
            # cand = P | 2^b: keep it if fewer than `need` ties lie below it
            nisa.tensor_tensor(dst=pc_u, data1=Pu, data2=c["bitc"][0:P_MAX, b:b + 1], op=nl.bitwise_or)
            nisa.tensor_copy(dst=pc_f, src=pc_u)
            nisa.tensor_scalar_reduce(dst=pj, data=pt, op0=nl.less, operand0=pc_f, reduce_op=nl.add, reduce_res=pcnt)
            row_sum(ptot, pcnt, c)
            nisa.tensor_tensor(dst=pcond, data1=ptot, data2=need, op=nl.less)
            nisa.tensor_copy(dst=pcu, src=pcond)
            if b:
                nisa.tensor_scalar(dst=pcu, data=pcu, op0=nl.left_shift, operand0=b)
            nisa.tensor_tensor(dst=Pu, data1=Pu, data2=pcu, op=nl.bitwise_or)
        nisa.tensor_copy(dst=pstar, src=Pu, engine=nisa.engine.vector)

    nl.fori_loop(0, flag, ties)
    # sel = gt + eq * (pos <= P*)
    sel = _sb((P_MAX, F))
    nisa.tensor_scalar(dst=sel, data=pt, op0=nl.less_equal, operand0=pstar)
    nisa.tensor_tensor(dst=sel, data1=sel, data2=gt, op=nl.add)
    live = _sb((P_MAX, F))
    nisa.tensor_scalar(dst=live, data=pos, op0=nl.greater_equal, operand0=0.0, op1=nl.multiply, operand1=0.5)
    nisa.tensor_scalar(dst=live, data=live, op0=nl.add, operand0=1.5)
    nisa.tensor_tensor(dst=live, data1=live, data2=sel, op=nl.multiply)
    selv = _sb((P_MAX, F), nl.bfloat16)
    nisa.tensor_scalar(dst=selv, data=live, op0=nl.subtract, operand0=1.0)
    if dbg is not None:
        dbg.update(t=t, n_gt=n_gt, n_eq=n_eq, pstar=pstar, flag=fi)
    return selv


def lane_consts(c):
    """Adds snake_index uint32 [128, 512] (column c of partition p -> 16 (c % 32) + p % 16 within its 512-slab ...
    built per call width in lane_fp32) and lane16 fp32 [128, 16] (1 at column p % 16)."""
    if "lane16" in c:
        return c
    j = _sb((P_MAX, SNAKE))
    nisa.iota(dst=j, pattern=[[1, SNAKE]], offset=0, channel_multiplier=0)
    lane16 = _sb((P_MAX, SNAKE))
    nisa.tensor_scalar(dst=lane16, data=j, op0=nl.equal, operand0=c["part16"])
    c["lane16"] = lane16
    hm = _sb((P_MAX, 1), nl.uint32)  # 0xFFFF0000
    nisa.tensor_scalar(dst=hm, data=c["cff"], op0=nl.left_shift, operand0=16)
    c["hi_mask"] = hm
    return c


def lane_fp32(vs, sidx, pos, slo, c, name="lf"):
    """Exact FP32 scores of a lane's stage-1 candidates.

    vs [128, C] bf16 SBUF: the candidates' stage-1 values = the high 16 bits of their FP32 scores (truncation);
    sidx [128, C] int32 SBUF: each candidate's place in the lane buffer, col * 16 + q (lane-buffer column col, row
    partition q = 0..15; row t's candidates sit on partitions 16t..16t+15); pos [128, C] int32 SBUF: global position,
    -1 dead; slo [128, RS] uint16 SBUF: the low 16 bits of every lane-buffer score (the bf16 snake's layout).
    -> v32 [128, C] fp32 (dead: -1e30).

    The low half lives on another partition of the row: per group of 32 candidate columns (one 512-wide PE slab) the
    column and partition of every candidate are broadcast to all 16 partitions of its row by a PE block sum
    (x[k, 16 c + j] = val[16 t + j, c] (k % 16 == j)), each partition gathers that column of its own low halves
    (nc_n_gather), a mask keeps the owning partition and a second PE block sum brings the value to every partition of
    the row, from where partition 16 t + j takes its own column 16 c + j (nc_n_gather by a constant index). Integers
    < 2^24 through FP32 PSUM: exact."""
    lane_consts(c)
    C = vs.shape[1]
    G = min(32, C)  # candidate columns a slab (<= 512 PE columns)
    assert C % G == 0, C
    S = G * SNAKE
    col_u = _sb((P_MAX, C), nl.int32)
    nisa.tensor_scalar(dst=col_u, data=sidx, op0=nl.right_shift, operand0=4)
    q_u = _sb((P_MAX, C), nl.int32)
    nisa.tensor_scalar(dst=q_u, data=sidx, op0=nl.bitwise_and, operand0=SNAKE - 1)
    col_f, q_f = _sb((P_MAX, C)), _sb((P_MAX, C))
    nisa.tensor_copy(dst=col_f, src=col_u)
    nisa.tensor_copy(dst=q_f, src=q_u)
    si = _sb((P_MAX, G), nl.int32)
    nisa.iota(dst=si, pattern=[[SNAKE, G]], offset=0, channel_multiplier=0)
    sif = _sb((P_MAX, G))
    nisa.tensor_copy(dst=sif, src=si)
    nisa.tensor_scalar(dst=sif, data=sif, op0=nl.add, operand0=c["part16"])
    siu = _sb((P_MAX, G), nl.uint32)
    nisa.tensor_copy(dst=siu, src=sif)
    lo = _sb((P_MAX, C))
    xc, xq, bc, bq, gf, lr = (_sb((P_MAX, S)) for _ in range(6))
    bcu = _sb((P_MAX, S), nl.uint32)
    g = _sb((P_MAX, S), nl.uint16)
    l16 = c["lane16"]
    for m in range(C // G):
        cs = slice(m * G, (m + 1) * G)
        for src, dst in ((col_f, xc), (q_f, xq)):
            sv = src[0:P_MAX, cs]
            nisa.tensor_tensor(
                dst=dst.ap(pattern=[[dst.strides[0], P_MAX], [SNAKE, G], [1, SNAKE]], offset=0),
                data1=src.ap(pattern=[[src.strides[0], P_MAX], [1, G], [0, SNAKE]], offset=m * G),
                data2=l16.ap(pattern=[[l16.strides[0], P_MAX], [0, G], [1, SNAKE]], offset=0),
                op=nl.multiply)
        for x, d in ((xc, bc), (xq, bq)):
            ps = nl.ndarray((P_MAX, S), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=c["ones_blk"], moving=x, is_stationary_onezero=True, accumulate=False)
            nisa.tensor_copy(dst=d, src=ps)
        nisa.tensor_copy(dst=bcu, src=bc)
        nisa.nc_n_gather(dst=g, data=slo, indices=bcu)
        nisa.tensor_copy(dst=gf, src=g)
        nisa.scalar_tensor_tensor(dst=gf, data=bq, op0=nl.equal, operand0=c["part16"], op1=nl.multiply, operand1=gf)
        ps = nl.ndarray((P_MAX, S), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=c["ones_blk"], moving=gf, is_stationary_onezero=True, accumulate=False)
        nisa.tensor_copy(dst=lr, src=ps)
        nisa.nc_n_gather(dst=lo[0:P_MAX, cs], data=lr, indices=siu)
    lou = _sb((P_MAX, C), nl.uint32)
    nisa.tensor_copy(dst=lou, src=lo)
    hi = _sb((P_MAX, C), nl.uint32)
    nisa.tensor_copy(dst=hi, src=vs.view(nl.uint16))
    nisa.tensor_scalar(dst=hi, data=hi, op0=nl.left_shift, operand0=16)
    v32 = _sb((P_MAX, C), nl.uint32)
    nisa.tensor_tensor(dst=v32, data1=hi, data2=lou, op=nl.bitwise_or)
    dead = _sb((P_MAX, C), nl.uint8)
    nisa.tensor_scalar(dst=dead, data=pos, op0=nl.less, operand0=0)
    nbig = _sb((P_MAX, C))
    nisa.memset(dst=nbig, value=-1.0e30)
    out = v32.view(nl.float32)
    nisa.tensor_copy_predicated(dst=out, src=nbig, predicate=dead)
    return out


def incomplete_groups(v, pos_f, t, sc: int, kg: int, c):
    """Stage-1 completeness: v [128, F] fp32 / pos_f [128, F] fp32 SBUF = the union in its gathered layout (groups of
    sc consecutive columns = one lane's (chunk's) kg = 16 sc candidates), t [128, 1] fp32 = the row's exact k-th value.
    A group whose kg candidates ALL have a truncated (stage-1) value >= trunc(t) may have left out a key >= t (one more
    key of that bucket than it could offer): its stage 1 did not prove the selection exact. -> [128, 1] fp32 number
    of such groups in the row (0 = the exact top-k of the union is the exact top-k of the row)."""
    lane_consts(c)
    F = v.shape[1]
    ng = F // sc
    ht = _sb((P_MAX, 1), nl.uint32)
    nisa.tensor_tensor(dst=ht, data1=t.view(nl.uint32), data2=c["hi_mask"], op=nl.bitwise_and)
    hv = _sb((P_MAX, F), nl.uint32)
    nisa.tensor_tensor(dst=hv, data1=v.view(nl.uint32), data2=c["hi_mask"].ap(
        pattern=[[c["hi_mask"].strides[0], P_MAX], [0, F]], offset=0), op=nl.bitwise_and)
    m = _sb((P_MAX, F))
    nisa.tensor_scalar(dst=m, data=hv.view(nl.float32), op0=nl.greater_equal, operand0=ht.view(nl.float32))
    lv = _sb((P_MAX, F))
    nisa.tensor_scalar(dst=lv, data=pos_f, op0=nl.greater_equal, operand0=0.0)
    nisa.tensor_tensor(dst=m, data1=m, data2=lv, op=nl.multiply)
    pg = _sb((P_MAX, ng))
    nisa.tensor_reduce(dst=pg, op=nl.add, data=m.reshape((P_MAX, ng, sc)), axis=2)
    rg = _sb((P_MAX, ng))
    row_sum(rg, pg, c, ng)
    full = _sb((P_MAX, ng))
    nisa.tensor_scalar(dst=full, data=rg, op0=nl.greater_equal, operand0=float(kg))
    out = _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=out, op=nl.add, data=full, axis=1)
    return out
