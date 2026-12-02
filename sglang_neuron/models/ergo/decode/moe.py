# SPDX-License-Identifier: Apache-2.0
"""Ergo routed experts for a decode step on one device: EP16 x TP8, every rank holds the step's B rows (NKI, LNC1).

Same math and weights as the prefill device MoE (kernels/moe_device.py: rank j holds up[:, I-slice j] and
down[:, H-slice j] of the device's 16 experts, MXFP8 "consecutive x4"), scheduled for a few rows: at decode a
token-stationary GEMM costs the weight stream whatever the row count, so every touched expert runs over ALL B rows
(rows not routed to it get route weight 0) and nothing is gathered or compacted per expert.

  1. x: the B rows quantized once (K-major MX) -> HBM (reloaded inside the loops).
  2. route weights W [B, 16] of the device's experts from the meta, counts, the list of touched experts (T of them).
  3. loop over the T touched experts (run-time trips, the expert index read from the list): up over the I-slice ->
     bf16 -> relu^2 -> bf16 -> K-major MX -> h slot s (HBM).
  4. all_gather of the h slots over the device (static: 16 slots x B rows) -> the full I of every slot.
  5. loop: down over the H-slice -> bf16 o slot, per-row partial sum of squares.
  6. the sums of squares summed over the device in rank order (kernels/fixed_order.py).
  7. loop: y = bf16(o * rsqrt(ss / H + eps) * scale_e) * W[:, e], summed in fp32 -> e_out [B, H-slice].

Runtime-offset writes inside the loops are staged (static copies) before a collective or a static read reads them:
a collective reading the loop-written buffer directly was not ordered after the writes (prefill, hardware).
"""
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ..kernels.fixed_order import ar_fixed
from ..kernels.moe_device import _reg_of, _staged
from ..kernels.mx_common import P, TILE, quant_rows_kmajor, w_x4

import os as _os

f32, bf16, u8, u32 = nl.float32, nl.bfloat16, nl.uint8, nl.uint32
FP8X4 = nl.float8_e4m3fn_x4
E_L = 16
U = int(_os.environ.get("ERGO_DEC_MOE_U", "3"))   # expert slots per loop iteration = weight buffers in flight


# hardware-DGE queues the weight streams rotate over (one queue moved ~120 GB/s of the 614 GB/s, hardware)
_ENGS = [getattr(nisa.engine, e) for e in _os.environ.get("ERGO_DEC_DMA_ENGS", "sync,scalar").split(",")]


def _ddma(dst, src, k=0, **kw):
    """Run-time-offset DMA on a hardware DGE queue (the software DGE on GpSimd generates descriptors serially:
    the expert loops were descriptor-bound, hardware); k picks the queue."""
    nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=_ENGS[k % len(_ENGS)], **kw)


def _fan(dst, src):
    """SBUF -> SBUF scale fan-out on the GpSimd queue: on the sync queue these copies (waiting for their scale
    fetch) held the next weight fetches back, ~150 us per R=18 down loop (hardware)."""
    nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge)


NO_EXPERT = 1000.0   # list entry past the touched experts: an out-of-bounds expert index, its weight fetch is skipped


def _load_dyn(dst, src4, pattern, offset, e_i, k=0):
    _ddma(dst, src4.ap(pattern=pattern, offset=offset, scalar_offset=e_i, indirect_dim=0), k,
          oob_mode=nisa.oob_mode.skip)


def _expert_of(L, ctr):
    """int32 [1, 1] expert index = L[ctr] (L fp32 HBM [n, 1])."""
    ef = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    _ddma(dst=ef, src=L.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=ctr, indirect_dim=0))
    ei = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ei, src=ef)
    return ei


def _plus(ctr, k):
    if k == 0:
        return ctr
    t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=t, data=ctr, op0=nl.add, operand0=k)
    return t


def _pipelined(reg, mkbufs, fetch, mm, ep, L, mid=None):
    """Software pipeline over slots 0 .. U reg - 1 (reg = ceil(T / U) iterations of U slots) with U weight buffers
    defined outside the loop: each buffer is refilled with the slot two ahead as soon as its GEMMs are done, so the
    next iteration's weights stream under this iteration's GEMMs, epilogues and the loop boundary (a fetch issued at
    the iteration start left the DMA queues idle ~40% of the time, hardware). Fetches past the touched
    experts read the NO_EXPERT padding: skipped (oob_mode.skip), the slot's results unused."""
    bufs = [mkbufs() for _ in range(U)]
    s0 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(s0, 0)
    for u in range(U):
        c = _plus(s0, u)
        fetch(_expert_of(L, c), c, bufs[u])
    if mid is not None:     # independent work issued while the first weights stream in
        mid()
    ctr = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(ctr, 0)

    def body(_, ctr=ctr):
        # the next slots' expert indices first (small DMAs off the critical path: a refill issued behind its own
        # index read waited ~2-3 us), then each buffer is refilled with the slot U ahead as soon as its GEMMs are
        # done; slot u - 1's epilogue runs under slot u's GEMMs (only the last one is exposed)
        nxt = [_plus(ctr, U + u) for u in range(U)]
        eis = [_expert_of(L, c) for c in nxt]
        rs = []
        for u in range(U):
            rs.append(mm(bufs[u]))
            fetch(eis[u], nxt[u], bufs[u])
            if u:
                ep(rs[u - 1], _plus(ctr, u - 1))
        ep(rs[U - 1], _plus(ctr, U - 1))
        nisa.tensor_scalar(dst=ctr, data=ctr, op0=nl.add, operand0=U)

    nl.fori_loop(0, reg, body)


def _loop(reg, body, step=1):
    ctr = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(ctr, 0)

    def b(_, ctr=ctr):
        body(ctr)
        nisa.tensor_scalar(dst=ctr, data=ctr, op0=nl.add, operand0=step)

    nl.fori_loop(0, reg, b)


def _static_slots(experts, mkbufs, fetch, mm, ep, mid=None):
    """Every slot s = expert s (0 .. nsl - 1) in static code: no run-time loop, the compiler schedules the weight
    streams ahead of the GEMMs as SBUF allows; untouched experts are computed too (route weight 0). At a large batch
    nearly every expert is touched, and every device then does the same work (no wait for the most loaded one)."""
    pend = []
    for k, e in enumerate(experts):
        b = mkbufs()
        ce = e
        fetch(e, b)
        pend.append((b, ce))
        if k == 1 and mid is not None:
            mid()
        if len(pend) > 1:
            b0, c0 = pend.pop(0)
            ep(mm(b0), c0)
    for b0, c0 in pend:
        ep(mm(b0), c0)


STATIC_SPLIT = [int(x) for x in _os.environ.get("ERGO_DEC_MOE_SPLIT", "6,5,5").split(",")]
STATIC_MIN_B = int(_os.environ.get("ERGO_DEC_MOE_STATIC_B", "64"))   # rows from which every expert runs statically


def moe_decode_body(x_blk, mg, gid, up_w, up_s, dn_w, dn_s, esc, grp, B, eps, e_out, tag, mid=None):
    """x_blk [>= B, H] bf16, mg [>= B, 16] fp32 meta (w_0..7 | id_0..7), gid [1, 16] fp32 global ids of the device's
    experts; weights as moe_device_body; B (static, even) rows; e_out [Bp, Hs] fp32 HBM (rows >= B zeroed).
    mid(): independent work (the shared expert) issued after the first experts' weight fetches."""
    H = x_blk.shape[1]
    nt_h = H // TILE
    Isl = up_w.shape[3]
    nt_i = dn_w.shape[2]
    Hs = dn_w.shape[3]
    WDT = up_w.dtype           # expert weight words: uint32 = MXFP8 x4, uint16 = MXFP4 x4 (mx_common.w_x4)
    WX4 = w_x4(WDT)
    assert dn_w.dtype == WDT, (up_w.dtype, dn_w.dtype)
    Bp = e_out.shape[0]
    nr = 8
    n = lambda s: f"{tag}_{s}"
    assert B % 2 == 0 and B <= P, B

    # ---- 1. x quantized once ----
    xb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:B]
    _ddma(dst=xb, src=x_blk[0:B])
    xq, xs = quant_rows_kmajor([xb], H)

    # ---- 2. route weights of the device's experts, touched list ----
    ms = nl.ndarray((P, 16), dtype=f32, buffer=nl.sbuf)[:B]
    _ddma(dst=ms, src=mg[0:B, :])
    gb = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)[:B]
    _ddma(dst=gb, src=gid.ap(pattern=[[0, B], [1, E_L]], offset=0))
    W = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.memset(W, 0.0)
    for k in range(8):
        eq = nl.ndarray((P, E_L), dtype=f32, buffer=nl.sbuf)[:B]
        nisa.tensor_scalar(dst=eq, data=gb, op0=nl.equal, operand0=ms[:, 8 + k:9 + k], op1=nl.multiply,
                           operand1=ms[:, k:k + 1])
        nisa.tensor_tensor(dst=W, data1=W, data2=eq, op=nl.add)
    W_h = nl.ndarray((B, E_L), dtype=f32, buffer=nl.private_hbm, name=n("W"))
    _ddma(dst=W_h, src=W)
    mk = nl.ndarray((P, E_L), dtype=bf16, buffer=nl.sbuf)[:B]
    nisa.tensor_scalar(dst=mk, data=W, op0=nl.greater, operand0=0.0)
    ones = nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf)[:B]
    nisa.memset(ones, 1.0)
    cps = nl.ndarray((1, E_L), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(cps, ones, mk)                                   # routed rows per expert
    tch = nl.ndarray((1, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tch, data=cps, op0=nl.greater, operand0=0.0)
    one_r = nl.ndarray((1, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.memset(one_r, 1.0)
    incl = nl.ndarray((1, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor_scan(dst=incl, data0=one_r, data1=tch, initial=0.0, op0=nl.multiply, op1=nl.add)
    # list slot of expert e: incl - 1 when touched, else a dump slot 32 + e
    io = nl.ndarray((1, E_L), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(io, pattern=[[1, E_L]], offset=0, channel_multiplier=0)
    iof = nl.ndarray((1, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=iof, src=io)
    slot = nl.ndarray((1, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=slot, data=incl, op0=nl.add, operand0=-1.0 - 32.0)          # incl - 33
    nisa.tensor_tensor(dst=slot, data1=slot, data2=iof, op=nl.subtract)                # incl - 33 - e
    nisa.tensor_tensor(dst=slot, data1=slot, data2=tch, op=nl.multiply)                # touched: incl - 33 - e
    nisa.tensor_scalar(dst=slot, data=slot, op0=nl.add, operand0=32.0)
    nisa.tensor_tensor(dst=slot, data1=slot, data2=iof, op=nl.add)                     # t (incl - 1) + (1 - t)(32 + e)
    # [1, 16] rows -> [16, 1] columns (PE outer product with a 1 x 1 one), scatter e into L[slot]
    one1 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(one1, 1.0)
    cs = nl.ndarray((E_L, 1), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(cs, slot, one1)
    slot_c = nl.ndarray((E_L, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=slot_c, src=cs)
    ec = nl.ndarray((E_L, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(ec, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    ecf = nl.ndarray((E_L, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ecf, src=ec)
    L = nl.ndarray((64, 1), dtype=f32, buffer=nl.private_hbm, name=n("L"))
    lz = nl.ndarray((64, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(lz, NO_EXPERT)                            # slots past T: no expert (fetch skipped, results unused)
    _ddma(dst=L, src=lz)
    nisa.dma_copy(dst=L.ap(pattern=[[1, E_L], [1, 1]], offset=0, vector_offset=slot_c, indirect_dim=0), src=ecf)
    tot = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=tot, op=nl.add, data=tch, axis=1)
    tu = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)       # ceil(T / U) iterations (exact small integers)
    nisa.tensor_scalar(dst=tu, data=tot, op0=nl.add, operand0=float(U - 1))
    tui = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    trf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    if U > 1:   # floor((T + U - 1) / U) via the rounding int cast and a fix-up
        nisa.tensor_scalar(dst=tu, data=tu, op0=nl.multiply, operand0=1.0 / U)
        nisa.tensor_copy(dst=tui, src=tu)
        nisa.tensor_copy(dst=trf, src=tui)
        fix = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=fix, data1=trf, data2=tu, op=nl.greater)
        nisa.tensor_tensor(dst=trf, data1=trf, data2=fix, op=nl.subtract)
    else:
        nisa.tensor_copy(dst=trf, src=tot)
    regA, regB = _reg_of(trf), _reg_of(trf)

    # ---- 3. up over the touched experts -> K-major MX h slots ----
    # U experts per loop iteration, every fetch issued before any compute: the next expert's weight stream overlaps
    # this one's GEMMs (one expert per iteration left the DMA queues idle ~half the time, hardware). An odd
    # count runs one dummy slot (list padded with expert 0); the combine loop runs exactly T slots.
    # slots: 16 experts rounded up to U, the pipeline's read-ahead (U past the last), a never-written zero slot (the
    # untouched experts' o / ss); a slot index past the buffer is an NRT_EXEC_OOB (R = 18, 16 touched, hardware)
    NS_ = E_L + 2 * U + 1
    # h slot = [partition][hq x4 bytes (4 B) | hs scales (B)]: one 5 B-byte run per partition and rank, so the down
    # fetch of a slot is one DMA of 8 runs per partition (separate hq / hs buffers doubled the small DMA packets,
    # which took ~30% of the DMA engines' time in the down loop, hardware)
    B5 = (B * 5 + 3) // 4 * 4     # padded to whole x4 words (the fp8x4 views of later slices)
    hsend = nl.ndarray((NS_, P, B5), dtype=u8, buffer=nl.private_hbm, name=n("hsend"))
    HK = nt_h // 2

    def up_fetch(ei, ctr, bufs):
        # one run-time-offset DMA each for the weights and the scales (each costs its issuing engine a register load
        # + trigger, ~1 us), the scales then fanned out to load_mx_scale's partitions by static SBUF copies
        wt, st = bufs
        _load_dyn(wt, up_w, [[nt_h * Isl, P], [Isl, nt_h], [1, Isl]], 0, ei, 0)
        stg = nl.ndarray((16, nt_h, Isl), dtype=u8, buffer=nl.sbuf)
        _load_dyn(stg, up_s, [[nt_h * Isl, 16], [Isl, nt_h], [1, Isl]], 0, ei, 1)
        for q in range(4):
            _fan(st[32 * q:32 * q + 4], stg[4 * q:4 * q + 4])

    def up_mm(bufs):
        wt, st = bufs
        ps = nl.ndarray((P, Isl), dtype=f32, buffer=nl.psum)[:B]
        for k in range(nt_h):
            nisa.nc_matmul_mx(dst=ps, stationary=xq[:, k, :], moving=wt[:, k, :].view(WX4),
                              stationary_scale=xs[:, k, :], moving_scale=st[:, k, :])
        return ps

    def up_ep(ps, ctr):
        r = nl.ndarray((P, Isl), dtype=bf16, buffer=nl.sbuf)[:B]
        nisa.activation(dst=r, op=nl.relu, data=ps)                      # bf16 GEMM output, relu
        hb = nl.ndarray((P, Isl), dtype=bf16, buffer=nl.sbuf)[:B]
        nisa.tensor_tensor(dst=hb, data1=r, data2=r, op=nl.multiply)
        hq, hs = quant_rows_kmajor([hb], Isl)                           # [128, 1, B] x4 + scales
        # small slot writes on the default (GpSimd) queue: on a fetch queue they held the next weight fetch back
        hc = nl.ndarray((P, B5), dtype=u8, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hc[:, 0:B * 4], src=hq.view(u8).reshape((P, B * 4)))
        nisa.tensor_copy(dst=hc[:, B * 4:B * 5], src=hs.reshape((P, B)))
        if B5 > B * 5:      # the pad bytes too: a partially written tile in the loop is loop-carried (NCC_IGCA108)
            nisa.memset(hc[:, B * 5:B5], 0)
        nisa.dma_copy(dst=hsend.ap(pattern=[[B5, P], [1, B5]], offset=0, scalar_offset=ctr, indirect_dim=0), src=hc)

    def up_fetch_s(e, bufs):
        wt, st = bufs
        for h_ in range(2):
            nisa.dma_copy(dst=wt[:, h_ * HK:(h_ + 1) * HK, :], src=up_w[e, :, h_ * HK:(h_ + 1) * HK, :])
        for q in range(4):
            nisa.dma_copy(dst=st[32 * q:32 * q + 4], src=up_s[e, 4 * q:4 * q + 4])

    def up_ep_s(ps, e):
        r = nl.ndarray((P, Isl), dtype=bf16, buffer=nl.sbuf)[:B]
        nisa.activation(dst=r, op=nl.relu, data=ps)
        hb = nl.ndarray((P, Isl), dtype=bf16, buffer=nl.sbuf)[:B]
        nisa.tensor_tensor(dst=hb, data1=r, data2=r, op=nl.multiply)
        hq, hs = quant_rows_kmajor([hb], Isl)
        nisa.dma_copy(dst=hsend[e, :, 0:B * 4], src=hq.view(u8).reshape((P, B * 4)))
        nisa.dma_copy(dst=hsend[e, :, B * 4:B * 5], src=hs.reshape((P, B)))

    def up_bufs():
        st = nl.ndarray((P, nt_h, Isl), dtype=u8, buffer=nl.sbuf)
        nisa.memset(st, 0)      # MX scales use 16 of the 128 partitions (load_mx_scale's layout); the rest stay 0
        return nl.ndarray((P, nt_h, Isl), dtype=WDT, buffer=nl.sbuf), st

    static = B >= STATIC_MIN_B
    if static:
        # expert groups (STATIC_SPLIT: 6 + 5 + 5, the fastest of 8+8 / 10+6 / 11+5 / 6+5+5 / 4x4 at R = 18), each with its own h all-gather: a group's gather runs under the
        # next group's up GEMMs and the previous groups' down GEMMs (an even 8 + 8 left the down stage ~50 us
        # waiting for the second gather at R = 18, hardware); static writes need no staging
        hvs, gof, e0 = [], {}, 0
        for gi_, gn in enumerate(STATIC_SPLIT):
            ex = list(range(e0, e0 + gn))
            _static_slots(ex, up_bufs, up_fetch_s, up_mm, up_ep_s, mid if gi_ == 0 else None)
            ha = nl.ndarray((nr * gn * P, B5), dtype=u8, buffer=nl.private_hbm, name=n(f"hall{gi_}"))
            ncc.all_gather(dsts=[ha], srcs=[hsend[e0:e0 + gn].reshape((gn * P, B5))], replica_group=grp,
                           collective_dim=0)
            hvs.append((ha.reshape((nr * gn, P, B5)), gn))
            for e in ex:
                gof[e] = (gi_, e - e0)
            e0 += gn
        hv = None
    else:
        _pipelined(regA, up_bufs, up_fetch, up_mm, up_ep, L, mid)

    # ---- 4. full h of every slot on every rank of the device ----
    if not static:
        hst = _staged(hsend.reshape((NS_ * P, B5)), u8, n("hst"))
        h_all = nl.ndarray((nr * NS_ * P, B5), dtype=u8, buffer=nl.private_hbm, name=n("hall"))
        ncc.all_gather(dsts=[h_all], srcs=[hst], replica_group=grp, collective_dim=0)
        hv = h_all.reshape((nr * NS_, P, B5))

    # ---- 5. down over the H-slice -> o slots, partial sums of squares ----
    obuf = nl.ndarray((NS_, B, Hs), dtype=bf16, buffer=nl.private_hbm, name=n("o"))
    ssbuf = nl.ndarray((NS_, B), dtype=f32, buffer=nl.private_hbm, name=n("ss"))
    zo = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)[:B]       # untouched slots: exact zeros (never stale HBM)
    nisa.memset(zo, 0.0)
    for s_ in range(NS_):
        _ddma(dst=obuf[s_], src=zo, k=s_)
    zs = nl.ndarray((NS_, B), dtype=f32, buffer=nl.sbuf)
    nisa.memset(zs, 0.0)
    _ddma(dst=ssbuf, src=zs)
    NC = Hs // 512

    def dn_fetch(ei, ctr, bufs):
        hb, wd, sd = bufs
        _ddma(dst=hb, src=hv.ap(pattern=[[B5, P], [NS_ * P * B5, nt_i], [1, B5]], offset=0, scalar_offset=ctr,
                                indirect_dim=0), oob_mode=nisa.oob_mode.skip)
        _load_dyn(wd, dn_w, [[nt_i * Hs, P], [Hs, nt_i], [1, Hs]], 0, ei, 0)
        stg = nl.ndarray((16, nt_i, Hs), dtype=u8, buffer=nl.sbuf)
        _load_dyn(stg, dn_s, [[nt_i * Hs, 16], [Hs, nt_i], [1, Hs]], 0, ei, 1)
        for q in range(4):
            _fan(sd[32 * q:32 * q + 4], stg[4 * q:4 * q + 4])

    def dn_mm(bufs):
        hb, wd, sd = bufs
        hsb = hb[:, :, B * 4:B * 5]
        pss = []
        for c in range(NC):
            ps = nl.ndarray((P, 512), dtype=f32, buffer=nl.psum)[:B]
            for s_ in range(nt_i):
                nisa.nc_matmul_mx(dst=ps, stationary=hb[:, s_, 0:B * 4].view(FP8X4).reshape((P, B)),
                                  moving=wd[:, s_, c * 512:(c + 1) * 512].view(WX4), stationary_scale=hsb[:, s_, :],
                                  moving_scale=sd[:, s_, c * 512:(c + 1) * 512])
            pss.append(ps)
        return pss

    def dn_ep(pss, ctr):
        o = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)[:B]
        sq = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)[:B]
        for c, ps in enumerate(pss):
            nisa.tensor_copy(dst=o[:, c * 512:(c + 1) * 512], src=ps)
            junk = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf)[:B]
            nisa.activation(dst=junk, op=nl.square, data=o[:, c * 512:(c + 1) * 512], reduce_op=nl.add,
                            reduce_res=sq[:, c:c + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
        ssp = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:B]
        nisa.tensor_reduce(dst=ssp, op=nl.add, data=sq, axis=1)
        nisa.dma_copy(dst=obuf.ap(pattern=[[Hs, B], [1, Hs]], offset=0, scalar_offset=ctr, indirect_dim=0), src=o)
        nisa.dma_copy(dst=ssbuf.ap(pattern=[[1, B], [1, 1]], offset=0, scalar_offset=ctr, indirect_dim=0), src=ssp)

    def dn_fetch_s(e, bufs):
        hb, wd, sd = bufs
        gi_, k_ = gof[e]
        hvh, gn = hvs[gi_]
        nisa.dma_copy(dst=hb, src=hvh.ap(pattern=[[B5, P], [gn * P * B5, nt_i], [1, B5]], offset=k_ * P * B5))
        for c in range(NC):
            nisa.dma_copy(dst=wd[:, :, c * 512:(c + 1) * 512], src=dn_w[e, :, :, c * 512:(c + 1) * 512])
        for q in range(4):
            nisa.dma_copy(dst=sd[32 * q:32 * q + 4], src=dn_s[e, 4 * q:4 * q + 4])

    def dn_ep_s(pss, e):
        o = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)[:B]
        sq = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)[:B]
        for c, ps in enumerate(pss):
            nisa.tensor_copy(dst=o[:, c * 512:(c + 1) * 512], src=ps)
            junk = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf)[:B]
            nisa.activation(dst=junk, op=nl.square, data=o[:, c * 512:(c + 1) * 512], reduce_op=nl.add,
                            reduce_res=sq[:, c:c + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
        ssp = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:B]
        nisa.tensor_reduce(dst=ssp, op=nl.add, data=sq, axis=1)
        nisa.dma_copy(dst=obuf[e], src=o)
        nisa.dma_copy(dst=ssbuf.ap(pattern=[[1, B], [1, 1]], offset=e * B), src=ssp)

    def dn_bufs():
        sd = nl.ndarray((P, nt_i, Hs), dtype=u8, buffer=nl.sbuf)
        nisa.memset(sd, 0)
        return (nl.ndarray((P, nt_i, B5), dtype=u8, buffer=nl.sbuf), nl.ndarray((P, nt_i, Hs), dtype=WDT,
                buffer=nl.sbuf), sd)

    if static:
        _static_slots(list(range(E_L)), dn_bufs, dn_fetch_s, dn_mm, dn_ep_s)
    else:
        _pipelined(regB, dn_bufs, dn_fetch, dn_mm, dn_ep, L)

    # ---- 6. full sums of squares (staged: ssbuf was written at run-time offsets) ----
    sst = _staged(ssbuf, f32, n("sst"))
    ssall = nl.ndarray((NS_, B), dtype=f32, buffer=nl.private_hbm, name=n("ssall"))
    ar_fixed(ssall, sst, grp, 8, n("ssr"))      # rank order: a route's sum does not depend on its slot / row
    osb = _staged(obuf.reshape((NS_ * B, Hs)), bf16, n("ost")).reshape((NS_, B, Hs))

    # ---- 7. expert RMSNorm, route weight, sum -> e_out ----
    # static over the device's 16 experts in order (= slot order): route weights W[:, e] are already in SBUF, an
    # untouched expert reads the never-written zero slot NS_ - 1 (o = 0, ss = 0) with weight 0; only o / ss need the
    # expert's slot as a run-time offset. (A run-time loop of dependent small DMAs cost ~18 us per expert, hardware.)
    sle = nl.ndarray((1, E_L), dtype=f32, buffer=nl.sbuf)            # slot of expert e: t (incl - 1) + (1 - t)(NS_ - 1)
    nisa.tensor_scalar(dst=sle, data=incl, op0=nl.add, operand0=-1.0 - (NS_ - 1))
    nisa.tensor_tensor(dst=sle, data1=sle, data2=tch, op=nl.multiply)
    nisa.tensor_scalar(dst=sle, data=sle, op0=nl.add, operand0=float(NS_ - 1))
    sli = nl.ndarray((1, E_L), dtype=nl.int32, buffer=nl.sbuf)
    if static:      # slot = expert
        nisa.iota(sli, pattern=[[1, E_L]], offset=0, channel_multiplier=0)
    else:
        nisa.tensor_copy(dst=sli, src=sle)
    GK = P // B          # experts packed per tile (B rows each): 4 at B = 28
    if GK >= 2 and E_L % GK == 0:
        # GK experts per [GK B, Hs] tile (B = 28 used 28 of 128 lanes per op), the GK row blocks summed by a selector
        # matmul into PSUM (fp32), accumulated over the expert groups in order
        GB = GK * B
        io2 = nl.ndarray((P, B), dtype=nl.int32, buffer=nl.sbuf)[:GB]
        nisa.iota(io2, pattern=[[-1, B]], offset=0, channel_multiplier=1)          # p - c
        iv = nl.ndarray((P, B), dtype=f32, buffer=nl.sbuf)[:GB]
        nisa.tensor_copy(dst=iv, src=io2)
        sel = nl.ndarray((P, B), dtype=f32, buffer=nl.sbuf)[:GB]
        nisa.memset(sel, 0.0)
        for k in range(GK):
            eqk = nl.ndarray((P, B), dtype=f32, buffer=nl.sbuf)[:GB]
            nisa.tensor_scalar(dst=eqk, data=iv, op0=nl.equal, operand0=float(k * B))
            nisa.tensor_tensor(dst=sel, data1=sel, data2=eqk, op=nl.add)            # sel[k B + b, b] = 1
        pss = [nl.ndarray((P, 512), dtype=f32, buffer=nl.psum)[:B] for _ in range(Hs // 512)]
        for g0 in range(0, E_L, GK):
            o = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)[:GB]
            ss = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:GB]
            sc = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)[:GB]
            w = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:GB]
            for k in range(GK):
                e = g0 + k
                so = sli[0:1, e:e + 1]
                rb = slice(k * B, (k + 1) * B)
                _ddma(dst=o[rb], src=osb.ap(pattern=[[Hs, B], [1, Hs]], offset=0, scalar_offset=so, indirect_dim=0),
                      k=e)
                _ddma(dst=ss[rb], src=ssall.ap(pattern=[[1, B], [1, 1]], offset=0, scalar_offset=so, indirect_dim=0),
                      k=e + 1)
                nisa.dma_copy(dst=sc[rb], src=esc.ap(pattern=[[0, B], [1, Hs]], offset=e * Hs))
                nisa.dma_copy(dst=w[rb], src=W_h.ap(pattern=[[E_L, B], [1, 1]], offset=e))
            rstd = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:GB]
            nisa.activation(dst=rstd, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=eps)
            y = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)[:GB]
            nisa.scalar_tensor_tensor(dst=y, data=o, op0=nl.multiply, operand0=rstd, op1=nl.multiply, operand1=sc)
            yw = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)[:GB]
            nisa.tensor_scalar(dst=yw, data=y, op0=nl.multiply, operand0=w)
            for c, ps in enumerate(pss):
                nisa.nc_matmul(ps, sel, yw[:, c * 512:(c + 1) * 512])
        acc = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)[:B]
        for c, ps in enumerate(pss):
            nisa.tensor_copy(dst=acc[:, c * 512:(c + 1) * 512], src=ps)
    else:
        acc = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)[:B]
        nisa.memset(acc, 0.0)
        for e in range(E_L):
            so = sli[0:1, e:e + 1]
            o = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)[:B]
            _ddma(dst=o, src=osb.ap(pattern=[[Hs, B], [1, Hs]], offset=0, scalar_offset=so, indirect_dim=0), k=e)
            ss = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:B]
            _ddma(dst=ss, src=ssall.ap(pattern=[[1, B], [1, 1]], offset=0, scalar_offset=so, indirect_dim=0),
                  k=e + 1)
            sc = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)[:B]
            nisa.dma_copy(dst=sc, src=esc.ap(pattern=[[0, B], [1, Hs]], offset=e * Hs))
            rstd = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:B]
            nisa.activation(dst=rstd, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=eps)
            y = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)[:B]
            nisa.scalar_tensor_tensor(dst=y, data=o, op0=nl.multiply, operand0=rstd, op1=nl.multiply, operand1=sc)
            a2 = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)[:B]
            nisa.scalar_tensor_tensor(dst=a2, data=y, op0=nl.multiply, operand0=W[:, e:e + 1], op1=nl.add,
                                      operand1=acc)
            acc = a2
    t = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)[:Bp]
    nisa.memset(t, 0.0)
    nisa.tensor_copy(dst=t[0:B], src=acc)
    nisa.dma_copy(dst=e_out, src=t)
