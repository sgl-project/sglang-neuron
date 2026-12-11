# SPDX-License-Identifier: Apache-2.0
"""S3: the decoder-tail indexer kernels (dsv41pf/kernels/tail_index.py) with the key-segment loop bounded by the live
context at RUN time, for one resident context bucket (Kp = 1M keys) serving every request.

Changes from dsv41pf (the scan itself is copied verbatim):
* input live [1, 2] int32: the number of key segments each LNC program scans (program p: segments p, p + 2, ...),
  ceil(ceil(vcs / SEG) / 2) on BOTH programs (equal trip counts: see live_counts); the fori_loop count is loaded
  from it, not the static n_mine.
* the kv / ki columns of unscanned segments are stale (never written): the wrappers mask them to -inf before the
  merges. The block scratch is -inf initialised over the static Kp, so unscanned blocks are -inf as a fully scanned
  block past the bound is (FP32_MIN): the candidate blocks are unchanged.
* every shared_hbm / private_hbm buffer is named from a per-call tag.
The result equals the dsv41pf kernel's at any Kp >= the live context (tests_cp/tail_index_gate.py)."""
import nki
import nki.isa as nisa
import nki.language as nl
import torch

from dsv41pf.kernels.indexer import FP32_MIN, HEAD_DIM, KEY_TILE_SIZE, NUM_HEADS, P_MAX, _score_keys  # noqa: F401
from dsv41pf.kernels.lnc import sync_inputs
from dsv41pf.kernels.tail_index import (BIG, BS, TOPB, TOPK, _load_keys_tile, _sb, _snake_topk, _store_winners,  # noqa: F401
                                        geometry)

F32, I32, BF16, U32 = nl.float32, nl.int32, nl.bfloat16, nl.uint32
LNC = 2


@nki.jit
def tail_l20_rt_kernel(q, keys, w, bound, live, ngroups: int, tag: str):
    return _tail_scan_rt(q, keys, w, bound, live, ngroups, None, tag)


@nki.jit
def tail_cand_rt_kernel(q, keys, w, bound, live, cand, ngroups: int, tag: str):
    return _tail_scan_rt(q, keys, w, bound, live, ngroups, cand, tag)



def _load_keys_tile8(keys, key_transposed, seg_reg, row0, tag):
    """As tail_index._load_keys_tile for fp8 keys (the IDX1 codes, scale 2^-5 folded into w by the caller): the
    rows are DMAed as fp8, widened to bf16 in SBUF (exact: |code| <= 240), then transposed as before."""
    from dsv41pf.kernels.tail_index import KCH, KDMA
    per = KDMA // KCH
    for d in range(KEY_TILE_SIZE // KDMA):
        g8 = nl.ndarray((KCH, per, HEAD_DIM), dtype=keys.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=g8, src=keys.ap(pattern=[[HEAD_DIM, KCH], [KCH * HEAD_DIM, per], [1, HEAD_DIM]],
                                          offset=(row0 + d * KDMA) * HEAD_DIM, scalar_offset=seg_reg,
                                          indirect_dim=0),
                      dge_mode=nisa.dge_mode.hwdge, name=f"{tag}_k8{d}")
        grp = nl.ndarray((KCH, per, HEAD_DIM), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=grp, src=g8)
        for j in range(per):
            col = (d * per + j) * KCH
            ps = nl.ndarray((HEAD_DIM, KCH), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=ps, data=grp[0:KCH, j, 0:HEAD_DIM])
            nisa.tensor_copy(dst=key_transposed[0:HEAD_DIM, col:col + KCH], src=ps, engine=nisa.scalar_engine)

def _tail_scan_rt(q, keys, w, bound, live, ngroups, cand, tag, cmask_in=None):  # cmask_in: CMASK_ONCE (prebuilt mask, no per-layer build)
    Kp = keys.shape[0]
    sync_inputs(q, keys, w, bound, live, cand)
    SEG, NS, SB, n0, BSEG, NBS = geometry(Kp)
    TPS = SEG // KEY_TILE_SIZE
    pid = nl.program_id(0)
    n_mine = n0 if pid == 0 else NS // 2
    kv = nl.ndarray((P_MAX, NS * TOPK), dtype=BF16, buffer=nl.shared_hbm, name=f"{tag}_kv")
    ki = nl.ndarray((P_MAX, NS * TOPK), dtype=I32, buffer=nl.shared_hbm, name=f"{tag}_ki")
    blocks = cand is None
    if blocks:
        bv = nl.ndarray((P_MAX, 2 * NBS * TOPB), dtype=BF16, buffer=nl.shared_hbm, name=f"{tag}_bv")
        bi = nl.ndarray((P_MAX, 2 * NBS * TOPB), dtype=I32, buffer=nl.shared_hbm, name=f"{tag}_bi")
    WBP = NBS * BSEG  # this program's local blocks (block segment b: scratch rows [128 b, 128 b + 128))
    MSEG = BSEG // SB  # key segments a block segment
    assert NBS == 1 or MSEG & (MSEG - 1) == 0
    skey = nl.ndarray((P_MAX, SEG), dtype=BF16, buffer=nl.private_hbm, name=f"{tag}_skey")
    NB = Kp // BS
    if blocks:
        sblk = nl.ndarray((NBS * P_MAX, BSEG), dtype=BF16, buffer=nl.private_hbm, name=f"{tag}_sblk")
    else:
        cmask = cmask_in if cmask_in is not None else nl.ndarray((P_MAX * NB, 1), dtype=BF16, buffer=nl.private_hbm, name=f"{tag}_cmask")  # row-major [128, NB]: 0 / -inf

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
    elif cmask_in is None:  # (CMASK_ONCE: the mask is an input, built once by cand_mask_kernel)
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

    if True:  # the segment loop runs live[pid] times (0 allowed), on both programs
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
        # runtime trip count (live [1, 2] i32, both entries equal: live_counts): a static slice, the same on both
        # programs (no program-id-dependent addressing)
        nisa.dma_copy(dst=nseg, src=live[0:1, 0:1], name=f"{tag}_nseg")
        # the register is loaded from a COMPUTE-engine output (as the MoE / indexer kernels do), never straight from a
        # DMA destination: register_load is not ordered after the DMA write, so it could read the tile's stale value
        # (the previous call's count) on one core -> unequal trip counts on the two programs -> barrier deadlock
        nsegc = _sb((1, 1), I32)
        nisa.tensor_scalar(dst=nsegc, data=nseg, op0=nl.add, operand0=0)
        seg_reg, kcol_reg, bcol_reg, n_reg = (nisa.register_alloc() for _ in range(4))
        nisa.register_load(dst=n_reg, src=nsegc)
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
                (_load_keys_tile8 if keys.dtype in (nl.float8_e4m3, nl.float8_e4m3fn) else _load_keys_tile)(
                    keys, key_t, seg_reg, t * KEY_TILE_SIZE, f"ts{t}")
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


def live_segments(vcs, Kp: int):
    """[1] int64 (graph op): the key segments holding a live key, ceil(vcs / SEG) in [1, NS]."""
    SEG, NS = geometry(Kp)[:2]
    v = vcs.reshape(1).to(torch.int64)
    return torch.div(v + (SEG - 1), SEG, rounding_mode="trunc").clamp(min=1, max=NS)


def live_counts(vcs, Kp: int):
    """[1, 2] int32 (graph op): each program's segment-loop trip count, THE SAME on both programs: ceil(nsl / 2)
    (program 1's last segment may be one past the live ones: scanned and masked). Unequal trip counts (ceil / floor)
    hung the device at nsl = 1 (one program 1 iteration, the other 0: the LNC2 cores' DMA / semaphore state diverges;
    dsv41pf/kernels/lnc.py). NS is even (Kp a power of two), so ceil(nsl / 2) <= NS / 2 = each program's segments."""
    c0 = torch.div(live_segments(vcs, Kp) + 1, 2, rounding_mode="trunc")
    return torch.stack([c0, c0], 1).to(torch.int32)


FP8_KEYS = [False]  # set by the engine when the tail keys buffer is fp8 (DSV41CP_KV8_READ8)


def _pad(q, w, bound, cand=None):
    R, dev = q.shape[0], q.device
    assert R <= 128
    pad = 128 - R
    qp = torch.cat([q, torch.zeros(pad, *q.shape[1:], dtype=q.dtype, device=dev)]) if pad else q
    wp = w.float() * (128 ** 0.5)
    if FP8_KEYS[0]:  # fp8 IDX1 codes = key * 2^5 (v1.2 const): fold 2^-5 into the weights (pow2: exact)
        wp = wp * (2.0 ** -5)
    wp = torch.cat([wp, torch.zeros(pad, wp.shape[1], dtype=wp.dtype, device=dev)]) if pad else wp
    bp = bound.float()
    bp = torch.cat([bp, torch.full((pad,), -1.0, device=dev)]) if pad else bp
    out = [qp.contiguous(), wp.contiguous(), bp.reshape(128, 1).contiguous()]
    if cand is not None:
        cp = torch.cat([cand, torch.full((pad, cand.shape[1]), -1, dtype=cand.dtype, device=dev)]) if pad else cand
        out.append(cp.to(torch.int32).contiguous())
    return out


def _sel(kv, ki, nsl, SEG, NS, dev):
    col = torch.arange(NS * TOPK, device=dev) // TOPK  # the segment of each winner column
    pos = (ki % 16) * (SEG // 16) + ki // 16 + (col * SEG)[None]
    kv = torch.where((col < nsl.reshape(1))[None], kv.float(), torch.full_like(kv, -3.0e38, dtype=torch.float32))
    v, j = kv.topk(TOPK, dim=-1)
    return torch.where(v > -1e38, pos.gather(1, j), torch.full_like(j, -1)).to(torch.int32)


_W = {}


def make_tail_index_rt():
    """{"tail_index_rt", "tail_cand_rt"} Kern.extras (tail.TailKern binds vcs and a per-call tag and installs them
    as dsv41pf's "tail_index" / "tail_cand"): dsv41pf's call signatures plus vcs (the live context):
    tail_index(q, keys, w, bound, vcs=None, tag=...) -> sel, cand; tail_cand(q, keys, w, bound, cand, vcs=None, tag=...)
    -> sel. vcs None: the whole Kp (dsv41pf behaviour)."""
    from torch_neuronx.nki_hop import wrap_nki

    if not _W:
        _W["l20"], _W["cand"] = wrap_nki(tail_l20_rt_kernel), wrap_nki(tail_cand_rt_kernel)

    def _live(vcs, Kp, dev):
        if vcs is None:
            vcs = torch.tensor([Kp], dtype=torch.int32, device=dev)
        return live_counts(vcs, Kp), live_segments(vcs, Kp)

    def tail_index(q, keys, w, bound, vcs=None, tag="tail_l20"):
        R, dev, Kp = q.shape[0], q.device, keys.shape[0]
        SEG, NS, SB, n0, BSEG, NBS = geometry(Kp)
        lv, nsl = _live(vcs, Kp, dev)
        qp, wp, bp = _pad(q, w, bound)
        kv, ki, bv, bi = _W["l20"][LNC](qp, keys.contiguous(), wp, bp, lv.contiguous(), -(-R // 8), tag=tag)
        kv, ki, bv, bi = kv[:R], ki[:R].long(), bv[:R], bi[:R].long()
        sel = _sel(kv, ki, nsl, SEG, NS, dev)
        c = torch.arange(2 * NBS * TOPB, device=dev)
        p, b = c // (NBS * TOPB), (c // TOPB) % NBS
        lb = (bi % 16) * (BSEG // 16) + bi // 16 + (b * BSEG)[None]
        gb = (p[None] + 2 * (lb // SB)) * SB + lb % SB
        v, j = bv.float().topk(TOPB, dim=-1)
        cand = torch.where(v > -1e38, gb.gather(1, j), torch.full_like(j, -1))
        return sel, cand.to(torch.int32)

    def tail_cand(q, keys, w, bound, cand, vcs=None, tag="tail_cand"):
        R, dev, Kp = q.shape[0], q.device, keys.shape[0]
        SEG, NS = geometry(Kp)[:2]
        lv, nsl = _live(vcs, Kp, dev)
        qp, wp, bp, cp = _pad(q, w, bound, cand) if cand.dtype != torch.bfloat16 else (*_pad(q, w, bound), cand)  # CMASK_ONCE: cand is the prebuilt mask
        kv, ki = (_W["cand"][LNC](qp, keys.contiguous(), wp, bp, lv.contiguous(), cp, -(-R // 8), tag=tag) if cp.dtype != torch.bfloat16 else _cand_m()[LNC](qp, keys.contiguous(), wp, bp, lv.contiguous(), cp, -(-R // 8), tag=tag))
        return _sel(kv[:R], ki[:R].long(), nsl, SEG, NS, dev)

    return {"tail_index_rt": tail_index, "tail_cand_rt": tail_cand}



# DSV41CP_CMASK_ONCE=1: the candidate mask of the L24 / 28 / 32 / 36 scans
# (-inf, 0 at each row's candidate blocks; the same for all four: it depends only on L20's cand) is built ONCE, right
# after L20 (tail.tail_group), by cand_mask_kernel, and passed to tail_cand_m_rt_kernel in place of cand (the
# per-layer build - 2048 indirect DMAs a program, serialized, ~6 ms a layer - is skipped). Same mask bytes: the -inf
# fill and the 0 scatter at r NB + id (id < 0 -> out of range, skipped), as the in-kernel build; the two LNC programs
# split the columns (each a half: disjoint DMA chains), with a cross-program barrier after the fill and at the end.
CMASK_ONCE = __import__("os").environ.get("DSV41CP_CMASK_ONCE", "1") == "1"


@nki.jit
def cand_mask_kernel(cand, nb: int):
    """cand [128, NC] i32 block ids (-1 none; pad rows -1) -> cmask [128 nb, 1] bf16 (row-major [128, nb]: 0 / -inf)."""
    P, NC = cand.shape
    SB = 512
    pid = nl.program_id(0)
    sync_inputs(cand)
    cmask = nl.ndarray((P_MAX * nb, 1), dtype=BF16, buffer=nl.shared_hbm, name="cmask_once")
    negt = _sb((P_MAX, SB), BF16)
    nisa.memset(dst=negt, value=FP32_MIN)
    half = nb // 2
    for c in range(pid * half, (pid + 1) * half, SB):
        w_ = min(SB, (pid + 1) * half - c)
        nisa.dma_copy(dst=cmask.ap(pattern=[[nb, P_MAX], [1, w_]], offset=c), src=negt[0:P_MAX, 0:w_], name=f"cmo_f{c}")
    nisa.core_barrier(cmask, (0, 1))
    cid = _sb((P_MAX, NC), I32)
    nisa.dma_copy(dst=cid, src=cand, name="cmo_cid")
    rbase = _sb((P_MAX, NC), I32)
    nisa.iota(dst=rbase, pattern=[[0, NC]], offset=0, channel_multiplier=nb)
    neg = _sb((P_MAX, NC), I32)
    nisa.tensor_scalar(dst=neg, data=cid, op0=nl.less, operand0=0)
    nisa.tensor_scalar(dst=neg, data=neg, op0=nl.left_shift, operand0=30)
    nisa.tensor_tensor(dst=cid, data1=cid, data2=rbase, op=nl.add)
    nisa.tensor_tensor(dst=cid, data1=cid, data2=neg, op=nl.add)
    zt = _sb((P_MAX, 1), BF16)
    nisa.memset(dst=zt, value=0.0)
    for j in range(pid, NC, 2):
        nisa.dma_copy(dst=cmask.ap(pattern=[[1, P_MAX], [1, 1]], offset=0, vector_offset=cid[0:P_MAX, j:j + 1],
                                   indirect_dim=0), src=zt, oob_mode=nisa.oob_mode.skip, name=f"cmo_s{j}")
    nisa.core_barrier(cmask, (0, 1))
    return cmask


@nki.jit
def tail_cand_m_rt_kernel(q, keys, w, bound, live, cmask, ngroups: int, tag: str):
    """tail_cand_rt_kernel with the prebuilt candidate mask (CMASK_ONCE)."""
    return _tail_scan_rt(q, keys, w, bound, live, ngroups, cmask, tag, cmask_in=cmask)


def _cand_m():
    if "cand_m" not in _W:
        from torch_neuronx.nki_hop import wrap_nki
        _W["cand_m"] = wrap_nki(tail_cand_m_rt_kernel)
    return _W["cand_m"]


def cand_mask(cand, Kp):
    """cand [R, NC] i32 (R <= 128) -> the prebuilt mask [128 NB, 1] bf16 for tail_cand (CMASK_ONCE)."""
    from torch_neuronx.nki_hop import wrap_nki
    if "cmask" not in _W:
        _W["cmask"] = wrap_nki(cand_mask_kernel)
    R = cand.shape[0]
    cp = torch.cat([cand, torch.full((128 - R, cand.shape[1]), -1, dtype=cand.dtype, device=cand.device)]) if R < 128 else cand
    return _W["cmask"][LNC](cp.to(torch.int32).contiguous(), Kp // BS)
