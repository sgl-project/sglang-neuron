"""Decoder-tail indexer of the candidate-source layer (L20) over the whole ratio-1 index-key cache (NKI, LNC2).

For the tail rows (<= 128, one query tile; `ngroups` groups of 8 real rows) and the keys [Kp, 128] bf16:
  score(q, k) = sum_h w[q, h] relu(q_h . k) (w pre-multiplied by sqrt(128): the scoring helpers scale by 1/sqrt(128)),
  keys beyond the row's bound masked to -inf;
  (1) per key segment of SEG keys: the top-512 scores of each row (GpSimd top-k over the BF16 scores);
  (2) the block maxima (blocks of 8 keys; the block holding the row's last visible key forced to +BIG, as
      model.select_candidate_blocks), then per block segment the top-2048 blocks.
The final merges (top-512 of the NS x 512 segment winners, top-2048 of the block winners) run outside (small).

Program p takes the key segments s = p, p + 2, ...; its block maxima go to a private scratch in its own segment
order (block segment = BSEG blocks of its segments; the global block id is recovered outside).
Outputs (snake order inside each 512 / 2048 group, see tail_index_fn):
  kv [128, NS 512] bf16, ki [128, NS 512] i32 (top-k snake index inside the segment),
  bv [128, 2 NBS 2048] bf16, bi [128, 2 NBS 2048] i32 (program p at columns [p NBS 2048, ...)).
"""
import nki
import nki.isa as nisa
import nki.language as nl

from dsv41pf.kernels.lnc import sync_inputs

from dsv41pf.kernels.indexer import FP32_MIN, HEAD_DIM, KEY_TILE_SIZE, NUM_HEADS, P_MAX, _score_keys

F32, I32, BF16, U32 = nl.float32, nl.int32, nl.bfloat16, nl.uint32
TOPK = 512
TOPB = 2048
BS = 8
BIG = 3.0e38
KCH = 128  # keys a transpose
KDMA = 1024  # keys a DMA


def geometry(Kp):
    """SEG (power of 2, 4096..32768, divides Kp), NS, SB = SEG / 8, n0 (segments of program 0), BSEG, NBS."""
    seg = 32768
    while seg > KEY_TILE_SIZE and (Kp % seg or Kp // seg < 2):  # >= 2 segments: a fori_loop runs at least once
        seg //= 2
    assert Kp % seg == 0 and seg >= KEY_TILE_SIZE and Kp // seg >= 2, Kp
    ns = Kp // seg
    sb = seg // BS
    n0 = (ns + 1) // 2
    bseg = sb * min(max(1, 32768 // sb), max(n0, -(-TOPB // sb)))  # >= TOPB blocks (the unused part stays -inf)
    nbs = -(-(n0 * sb) // bseg)
    return seg, ns, sb, n0, bseg, nbs


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _load_keys_tile(keys, key_transposed, seg_reg, row0, tag):
    """keys rows [seg_reg + row0, + 4096) (bf16) -> key_transposed [128 dim, 4096]."""
    per = KDMA // KCH
    for d in range(KEY_TILE_SIZE // KDMA):
        grp = nl.ndarray((KCH, per, HEAD_DIM), dtype=BF16, buffer=nl.sbuf)
        nisa.dma_copy(dst=grp, src=keys.ap(pattern=[[HEAD_DIM, KCH], [KCH * HEAD_DIM, per], [1, HEAD_DIM]],
                                           offset=(row0 + d * KDMA) * HEAD_DIM, scalar_offset=seg_reg,
                                           indirect_dim=0),
                      dge_mode=nisa.dge_mode.hwdge, name=f"{tag}_k{d}")
        for j in range(per):
            col = (d * per + j) * KCH
            ps = nl.ndarray((HEAD_DIM, KCH), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=ps, data=grp[0:KCH, j, 0:HEAD_DIM])
            nisa.tensor_copy(dst=key_transposed[0:HEAD_DIM, col:col + KCH], src=ps, engine=nisa.scalar_engine)


def _snake_topk(src_hbm, row_stride, col0, n, k, grp, vals, idx, tag, scalar_offset=None):
    """Rows [8 grp, 8 grp + 8) of src_hbm columns [col0, col0 + n) -> snake SBUF (partition 16 g + c: row 8 grp + g,
    columns [c n / 16, (c + 1) n / 16)) -> nisa.topk (k = vals free size)."""
    w = n // 16
    sn = nl.ndarray((P_MAX, w), dtype=BF16, buffer=nl.sbuf)
    kw = dict(scalar_offset=scalar_offset, indirect_dim=1) if scalar_offset is not None else {}
    nisa.dma_copy(dst=sn, src=src_hbm.ap(pattern=[[row_stride, 8], [w, 16], [1, w]],
                                         offset=grp * 8 * row_stride + col0, **kw),
                  dge_mode=nisa.dge_mode.hwdge, name=f"{tag}_snake")
    nisa.topk(val_dst=vals, idx_dst=idx, src=sn, n=n)


def _store_winners(vals, idx, k, out_v, out_i, row_stride, col0, grp, tag, scalar_offset=None):
    """The k winners of each of the 8 rows (snake: partition 16 g + c, columns [0, k / 16)) -> out rows 8 grp + g,
    columns col0 + c k / 16 + m."""
    m = k // 16
    ii = nl.ndarray((P_MAX, m), dtype=I32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ii, src=idx[0:P_MAX, 0:m], engine=nisa.vector_engine)
    kw = dict(scalar_offset=scalar_offset, indirect_dim=1) if scalar_offset is not None else {}
    for g in range(8):
        r = grp * 8 + g
        for dst, src, nm in ((out_v, vals, "v"), (out_i, ii, "i")):
            nisa.dma_copy(dst=dst.ap(pattern=[[m, 16], [1, m]], offset=r * row_stride + col0, **kw),
                          src=src[16 * g:16 * g + 16, 0:m], dge_mode=nisa.dge_mode.hwdge, name=f"{tag}_{nm}{g}")


@nki.jit
def tail_l20_kernel(q, keys, w, bound, ngroups: int):
    """q [128, 32, 128] bf16, keys [Kp, 128] bf16, w [128, 32] fp32 (x sqrt(128)), bound [128, 1] fp32 (the row's
    last visible key, -1: none) -> kv, ki, bv, bi (module docstring)."""
    return _tail_scan(q, keys, w, bound, ngroups, None)


@nki.jit
def tail_cand_kernel(q, keys, w, bound, cand, ngroups: int):
    """Candidate users (L24..36): as tail_l20_kernel's key part, with the keys outside the row's candidate blocks
    cand [128, 2048] i32 (-1: none) masked to -inf (a per-row block mask built in-kernel by indirect scatter)
    -> kv, ki."""
    return _tail_scan(q, keys, w, bound, ngroups, cand)


def _tail_scan(q, keys, w, bound, ngroups, cand):
    Kp = keys.shape[0]
    sync_inputs(q, keys, w, bound, cand)
    SEG, NS, SB, n0, BSEG, NBS = geometry(Kp)
    TPS = SEG // KEY_TILE_SIZE
    pid = nl.program_id(0)
    n_mine = n0 if pid == 0 else NS // 2
    kv = nl.ndarray((P_MAX, NS * TOPK), dtype=BF16, buffer=nl.shared_hbm, name="tail_index_kv")
    ki = nl.ndarray((P_MAX, NS * TOPK), dtype=I32, buffer=nl.shared_hbm, name="tail_index_ki")
    blocks = cand is None
    if blocks:
        bv = nl.ndarray((P_MAX, 2 * NBS * TOPB), dtype=BF16, buffer=nl.shared_hbm, name="tail_index_bv")
        bi = nl.ndarray((P_MAX, 2 * NBS * TOPB), dtype=I32, buffer=nl.shared_hbm, name="tail_index_bi")
    WBP = NBS * BSEG  # this program's local blocks (block segment b: scratch rows [128 b, 128 b + 128))
    MSEG = BSEG // SB  # key segments a block segment
    assert NBS == 1 or MSEG & (MSEG - 1) == 0
    skey = nl.ndarray((P_MAX, SEG), dtype=BF16, buffer=nl.private_hbm, name="tail_index_skey")
    NB = Kp // BS
    if blocks:
        sblk = nl.ndarray((NBS * P_MAX, BSEG), dtype=BF16, buffer=nl.private_hbm, name="tail_index_sblk")
    else:
        cmask = nl.ndarray((P_MAX * NB, 1), dtype=BF16, buffer=nl.private_hbm, name="tail_index_cmask")  # row-major [128, NB]: 0 / -inf

    # ---- query tile, weights, bounds
    q_t = _sb((HEAD_DIM, NUM_HEADS, P_MAX), BF16)
    for h in range(NUM_HEADS):
        qh = _sb((P_MAX, HEAD_DIM), BF16)
        nisa.dma_copy(dst=qh, src=q.ap(pattern=[[NUM_HEADS * HEAD_DIM, P_MAX], [1, HEAD_DIM]], offset=h * HEAD_DIM),
                      dge_mode=nisa.dge_mode.hwdge, name=f"tq{h}")
        ps = nl.ndarray((HEAD_DIM, P_MAX), dtype=BF16, buffer=nl.psum)
        nisa.nc_transpose(dst=ps, data=qh)
        nisa.tensor_copy(dst=q_t[0:HEAD_DIM, h, 0:P_MAX], src=ps)
    w_sb = _sb((P_MAX, NUM_HEADS))
    nisa.dma_copy(dst=w_sb, src=w, name="tw")
    bnd = _sb((P_MAX, 1))
    nisa.dma_copy(dst=bnd, src=bound, name="tb")
    # floor(bound / 8) (bound >= -1: -1 -> -1): (bound + 8) / 8 truncated, - 1
    bi32 = _sb((P_MAX, 1), I32)
    nisa.tensor_scalar(dst=bnd, data=bnd, op0=nl.add, operand0=8.0)
    nisa.tensor_copy(dst=bi32, src=bnd)
    nisa.tensor_scalar(dst=bnd, data=bnd, op0=nl.add, operand0=-8.0)
    nisa.tensor_scalar(dst=bi32, data=bi32, op0=nl.right_shift, operand0=3)
    lastb = _sb((P_MAX, 1))
    nisa.tensor_copy(dst=lastb, src=bi32)
    nisa.tensor_scalar(dst=lastb, data=lastb, op0=nl.add, operand0=-1.0)
    zero1 = _sb((P_MAX, 1))
    nisa.memset(dst=zero1, value=0.0)
    biota = _sb((P_MAX, KEY_TILE_SIZE // BS))
    nisa.iota(dst=biota, pattern=[[1, KEY_TILE_SIZE // BS]], offset=0, channel_multiplier=0)

    # ---- block scratch := -inf (same instruction structure on both programs: LNC2 needs equal control flow)
    negt = _sb((P_MAX, SB), BF16)
    nisa.memset(dst=negt, value=FP32_MIN)
    if blocks:
        for c in range(0, WBP, SB):
            nisa.dma_copy(dst=sblk.ap(pattern=[[BSEG, P_MAX], [1, SB]], offset=(c // BSEG) * P_MAX * BSEG + c % BSEG),
                          src=negt, name=f"tneg{c}")
    else:
        # candidate mask: -inf, then 0 at row r's candidate blocks (flat index r NB + id; id < 0 -> out of range)
        for c in range(0, NB, SB):
            nisa.dma_copy(dst=cmask.ap(pattern=[[NB, P_MAX], [1, SB]], offset=c), src=negt, name=f"tcm{c}")
        NC = cand.shape[1]
        cid = _sb((P_MAX, NC), I32)
        nisa.dma_copy(dst=cid, src=cand, name="tcid")
        rbase = _sb((P_MAX, NC), I32)  # r NB on every column (int per-partition scalars are not allowed)
        nisa.iota(dst=rbase, pattern=[[0, NC]], offset=0, channel_multiplier=NB)
        neg = _sb((P_MAX, NC), I32)
        nisa.tensor_scalar(dst=neg, data=cid, op0=nl.less, operand0=0)  # 1 where id < 0
        nisa.tensor_scalar(dst=neg, data=neg, op0=nl.left_shift, operand0=30)  # -> 2^30 (out of range)
        nisa.tensor_tensor(dst=cid, data1=cid, data2=rbase, op=nl.add)
        nisa.tensor_tensor(dst=cid, data1=cid, data2=neg, op=nl.add)
        zt = _sb((P_MAX, 1), BF16)
        nisa.memset(dst=zt, value=0.0)
        for j in range(NC):
            nisa.dma_copy(dst=cmask.ap(pattern=[[1, P_MAX], [1, 1]], offset=0, vector_offset=cid[0:P_MAX, j:j + 1],
                                       indirect_dim=0), src=zt, oob_mode=nisa.oob_mode.skip, name=f"tcs{j}")

    if True:  # the segment loop runs n_mine times (0 allowed), on both programs
        # loop state: key row s SEG, key-winner column s 512, block scratch column i SB, s SEG as fp32
        segrow = _sb((1, 1), I32)
        nisa.memset(dst=segrow, value=pid * SEG)
        kcol = _sb((1, 1), I32)
        nisa.memset(dst=kcol, value=pid * TOPK)
        bcol = _sb((1, 1), I32)  # element offset of local segment i's blocks in the scratch
        nisa.memset(dst=bcol, value=0)
        iseg = _sb((1, 1), I32)
        nisa.memset(dst=iseg, value=0)
        btmp = _sb((1, 1), I32)
        segf = _sb((P_MAX, 1))
        nisa.memset(dst=segf, value=float(pid * SEG))
        nseg = _sb((1, 1), I32)
        nisa.memset(dst=nseg, value=n_mine)
        seg_reg, kcol_reg, bcol_reg, n_reg = (nisa.register_alloc() for _ in range(4))
        nisa.register_load(dst=n_reg, src=nseg)
        key_t = _sb((HEAD_DIM, KEY_TILE_SIZE), BF16)
        scores = _sb((P_MAX, KEY_TILE_SIZE))
        store = _sb((P_MAX, KEY_TILE_SIZE), BF16)
        rel = _sb((P_MAX, 1))
        relb = _sb((P_MAX, 1))
        bmax = _sb((P_MAX, KEY_TILE_SIZE // BS))
        eq = _sb((P_MAX, KEY_TILE_SIZE // BS))
        bmb = _sb((P_MAX, KEY_TILE_SIZE // BS), BF16)
        mcol = _sb((1, 1), I32)  # candidate mask column of the segment: s SEG / 8
        nisa.memset(dst=mcol, value=pid * SB)
        mcol_reg = nisa.register_alloc()
        mt = _sb((P_MAX, KEY_TILE_SIZE // BS, 1), BF16)
        mtf = _sb((P_MAX, KEY_TILE_SIZE // BS, 1))

        def _segment(_):
            nisa.register_load(dst=seg_reg, src=segrow)
            nisa.register_load(dst=kcol_reg, src=kcol)
            nisa.register_load(dst=bcol_reg, src=bcol)
            nisa.register_load(dst=mcol_reg, src=mcol)
            for t in range(TPS):
                _load_keys_tile(keys, key_t, seg_reg, t * KEY_TILE_SIZE, f"ts{t}")
                _score_keys(key_transposed=key_t, q_transposed=q_t, weights_sbuf=w_sb, scores=scores, rows=P_MAX)
                if not blocks:  # + the candidate mask (0 / -inf a block of 8 keys)
                    nisa.dma_copy(dst=mt.reshape((P_MAX, KEY_TILE_SIZE // BS)),
                                  src=cmask.ap(pattern=[[NB, P_MAX], [1, KEY_TILE_SIZE // BS]],
                                               offset=t * (KEY_TILE_SIZE // BS), scalar_offset=mcol_reg,
                                               indirect_dim=1), name=f"tcm_ld{t}")
                    nisa.tensor_copy(dst=mtf, src=mt)
                    s3 = scores.reshape((P_MAX, KEY_TILE_SIZE // BS, BS))
                    nisa.tensor_tensor(dst=s3, data1=s3, data2=mtf.broadcast(2, BS), op=nl.add)
                # keys j of the tile are visible when j <= bound - (s SEG + t 4096)
                nisa.tensor_tensor(dst=rel, data1=bnd, data2=segf, op=nl.subtract)
                nisa.tensor_scalar(dst=rel, data=rel, op0=nl.add, operand0=-float(t * KEY_TILE_SIZE))
                nisa.range_select(dst=store, on_true_tile=scores, comp_op0=nl.greater_equal,
                                  comp_op1=nl.less_equal, bound0=zero1, bound1=rel,
                                  reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_res=None, reduce_op=nl.maximum,
                                  range_start=0, on_false_value=FP32_MIN)
                nisa.dma_copy(dst=skey.ap(pattern=[[SEG, P_MAX], [1, KEY_TILE_SIZE]], offset=t * KEY_TILE_SIZE),
                              src=store, dge_mode=nisa.dge_mode.hwdge, name=f"tsk{t}")
                if not blocks:
                    continue
                # block maxima; the block of the last visible key -> +BIG
                nisa.tensor_reduce(dst=bmax, op=nl.maximum, data=store.reshape((P_MAX, KEY_TILE_SIZE // BS, BS)),
                                   axis=2)
                nisa.tensor_scalar(dst=relb, data=segf, op0=nl.multiply, operand0=1.0 / BS,
                                   op1=nl.add, operand1=float(t * KEY_TILE_SIZE // BS))
                nisa.tensor_tensor(dst=relb, data1=lastb, data2=relb, op=nl.subtract)
                nisa.tensor_scalar(dst=eq, data=biota, op0=nl.equal, operand0=relb)
                nisa.tensor_scalar(dst=eq, data=eq, op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=-1.0)
                nisa.tensor_scalar(dst=eq, data=eq, op0=nl.multiply, operand0=BIG)  # +-BIG
                nisa.tensor_tensor(dst=bmax, data1=bmax, data2=eq, op=nl.maximum)
                nisa.tensor_copy(dst=bmb, src=bmax)
                nisa.dma_copy(dst=sblk.ap(pattern=[[BSEG, P_MAX], [1, KEY_TILE_SIZE // BS]],
                                          offset=t * (KEY_TILE_SIZE // BS), scalar_offset=bcol_reg, indirect_dim=1),
                              src=bmb, dge_mode=nisa.dge_mode.hwdge, name=f"tsb{t}")
            for grp in range(ngroups):
                vals = _sb((P_MAX, TOPK), BF16)
                idx = _sb((P_MAX, TOPK), U32)
                _snake_topk(skey, SEG, 0, SEG, TOPK, grp, vals, idx, f"tk{grp}")
                _store_winners(vals, idx, TOPK, kv, ki, NS * TOPK, 0, grp, f"tkw{grp}", scalar_offset=kcol_reg)
            nisa.tensor_scalar(dst=segrow, data=segrow, op0=nl.add, operand0=2 * SEG)
            nisa.tensor_scalar(dst=kcol, data=kcol, op0=nl.add, operand0=2 * TOPK)
            nisa.tensor_scalar(dst=iseg, data=iseg, op0=nl.add, operand0=1)
            if NBS == 1:
                nisa.tensor_scalar(dst=bcol, data=bcol, op0=nl.add, operand0=SB)
            else:  # (i // MSEG) 128 BSEG + (i % MSEG) SB
                sh = MSEG.bit_length() - 1
                nisa.tensor_scalar(dst=bcol, data=iseg, op0=nl.right_shift, operand0=sh, op1=nl.left_shift,
                                   operand1=(P_MAX * BSEG).bit_length() - 1)
                nisa.tensor_scalar(dst=btmp, data=iseg, op0=nl.bitwise_and, operand0=MSEG - 1, op1=nl.left_shift,
                                   operand1=SB.bit_length() - 1)
                nisa.tensor_tensor(dst=bcol, data1=bcol, data2=btmp, op=nl.add)
            nisa.tensor_scalar(dst=segf, data=segf, op0=nl.add, operand0=float(2 * SEG))
            nisa.tensor_scalar(dst=mcol, data=mcol, op0=nl.add, operand0=2 * SB)

        nl.fori_loop(0, n_reg, _segment, step=1)

    if not blocks:
        # both programs wrote columns of every row: sync before either returns (on LNC2 the consumers' row halves
        # run on the two cores; without this, one core read the other program's columns before they were written)
        nisa.core_barrier(kv, (0, 1))
        nisa.core_barrier(ki, (0, 1))
        return kv, ki
    # ---- top-2048 blocks of each block segment of this program
    for b in range(NBS):
        for grp in range(ngroups):
            vals = _sb((P_MAX, TOPB), BF16)
            idx = _sb((P_MAX, TOPB), U32)
            _snake_topk(sblk, BSEG, b * P_MAX * BSEG, BSEG, TOPB, grp, vals, idx, f"tb{b}_{grp}")
            _store_winners(vals, idx, TOPB, bv, bi, 2 * NBS * TOPB, (pid * NBS + b) * TOPB, grp, f"tbw{b}_{grp}")
    for t_ in (kv, ki, bv, bi):  # cross-program sync before returning (see above)
        nisa.core_barrier(t_, (0, 1))
    return kv, ki, bv, bi
