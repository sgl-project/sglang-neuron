# SPDX-License-Identifier: Apache-2.0
"""Route-sparse MoE dispatch and combine of the Ergo prefill layer (NKI, LNC1, 16 devices x 8 ranks).

The dense path sends every row everywhere: a world all_gather of all T rows (x and meta) and a head-group all_to_all
of [T, Hs] partials. Here a device's rows go only to the devices that hold one of their experts.

Dispatch (rank (d, j); every rank of device d has the block's 1024 rows x2_blk and, after a device all_gather, their
routing meta):
  1. device of every expert: the devices' expert ids (gid) all-gathered over the head group (1 KB) -> devof(e).
  2. per destination device d', the list of the block's rows routed to any of d''s experts, in row order
     (moe_lists.route_lists over the meta with expert ids replaced by device ids; pad rows carry id -1: no list).
     Every rank of the device computes the same lists.
  3. rank j sends entries j Cap .. j Cap + Cap - 1 of list d' to rank (d', j): one head-group all_to_all of
     [16 x Cap] packed rows (x bf16 | meta fp32 [w_0..w_7 | id_0..id_7]); slots past the list's end carry id -1
     (route nowhere). A device pair's capacity is 8 Cap rows; a longer list raises the overflow flag.
  4. a device all_gather of the received rows: every rank of device d' has the device's 128 Cap routed rows,
     [rank j'][source device d][Cap], and runs the experts on them (moe_device_body, same C semantics).

Combine: expert rank (d', j) returns, to rank (d, j), the partials (rank j's H-slice, bf16) of the 8 Cap rows that
came from device d, with one head-group all_to_all of [16 x 8 Cap, Hs]; rank (d, j) scatter-adds them (fp32) into
its block's slice-j rows by the lists of step 2 (entry j' Cap + c of list d' is block row L_d'[j' Cap + c]), which
is the dense path's eb: the device all_to_all and column assembly follow unchanged.
"""
import os

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from .moe_lists import NMETA, P, TOPK, _dma_indirect, _gather, _zero_hbm, route_lists

# compile-time: the flag carries the largest device-pair route count of the layer instead of the overflow bit
# (Cap measurement only; never for serving)
STATS = os.environ.get("ERGO_MOE_STATS", "0") == "1"


def _u8(t):
    R, W = t.shape
    sz = {nl.bfloat16: 2, nl.float32: 4, nl.uint8: 1, nl.int32: 4, nl.uint32: 4}[t.dtype]
    return t.view(nl.uint8).reshape((R, W * sz))


def _bcast_f(f11, name):
    """[1, 1] fp32 SBUF (partition 0) -> [128, 1] on every partition (through HBM)."""
    h = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.private_hbm, name=name)
    nisa.dma_copy(dst=h, src=f11)
    b = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b, src=h.ap(pattern=[[0, P], [1, 1]], offset=0))
    return b


def _dev_table(gid, head, nd, name):
    """[128, E] fp32 on every partition: devof(e) + 1 (0 when no device holds e), from every device's gid."""
    f32 = nl.float32
    E_L = gid.shape[1]
    E = nd * E_L
    t = nl.ndarray((1, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=gid)
    gs = nl.ndarray((1, E_L), dtype=f32, buffer=nl.private_hbm, name=name + "_gs")   # a collective reads private
    nisa.dma_copy(dst=gs, src=t)
    gall = nl.ndarray((nd, E_L), dtype=f32, buffer=nl.private_hbm, name=name + "_gall")
    ncc.all_gather(dsts=[_u8(gall)], srcs=[_u8(gs)], replica_group=head, collective_dim=0)
    gb = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gb, src=gall.ap(pattern=[[0, P], [1, E]], offset=0))
    dvi = nl.ndarray((P, nd, E_L), dtype=nl.int32, buffer=nl.sbuf)     # (d, l) -> d + 1
    nisa.iota(dvi, pattern=[[1, nd], [0, E_L]], offset=1, channel_multiplier=0)
    dv = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dv, src=dvi.reshape((P, E)))
    col_h = nl.ndarray((E, 1), dtype=f32, buffer=nl.private_hbm, name=name + "_dcol")
    for et in range(E // P):
        ie = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(ie, pattern=[[0, 1]], offset=et * P, channel_multiplier=1)
        ief = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ief, src=ie)
        eq = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=eq, data=gb, op0=nl.equal, operand0=ief)
        nisa.tensor_tensor(dst=eq, data1=eq, data2=dv, op=nl.multiply)
        col = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=col, op=nl.add, data=eq, axis=1)
        nisa.dma_copy(dst=col_h[et * P: (et + 1) * P], src=col)
    dev_bc = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=dev_bc, src=col_h.ap(pattern=[[0, P], [1, E]], offset=0))
    return dev_bc


def _dev_meta(mblk, dev_bc, name):
    """mblk [Tb, 16] fp32 (weights | expert ids) -> [Tb, 16] (weights | device ids, -1 for no expert)."""
    f32 = nl.float32
    Tb = mblk.shape[0]
    E = dev_bc.shape[1]
    ii = nl.ndarray((P, E), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(ii, pattern=[[1, E]], offset=0, channel_multiplier=0)
    ie = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ie, src=ii)
    dm = nl.ndarray((Tb, NMETA), dtype=f32, buffer=nl.private_hbm, name=name)
    for r0 in range(0, Tb, P):
        mt = nl.ndarray((P, NMETA), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=mt, src=mblk[r0: r0 + P])
        eq = nl.ndarray((P, TOPK, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=eq, data1=ie.ap(pattern=[[E, P], [0, TOPK], [1, E]], offset=0),
                           data2=mt.ap(pattern=[[NMETA, P], [1, TOPK], [0, E]], offset=TOPK), op=nl.equal)
        nisa.tensor_tensor(dst=eq, data1=eq, data2=dev_bc.ap(pattern=[[E, P], [0, TOPK], [1, E]], offset=0),
                           op=nl.multiply)
        dk = nl.ndarray((P, TOPK), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dk, op=nl.add, data=eq, axis=2)
        o = nl.ndarray((P, NMETA), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o[:, 0:TOPK], src=mt[:, 0:TOPK])
        nisa.tensor_scalar(dst=o[:, TOPK:NMETA], data=dk, op0=nl.add, operand0=-1.0)
        nisa.dma_copy(dst=dm[r0: r0 + P], src=o)
    return dm


def moe_dispatch(x2_blk, meta, gid, G, Cap, name):
    """Rank (d, j): x2_blk [Tb, H] bf16 (the device's block rows), meta [Tr, 16] fp32 (own rows' routing).
    Returns (xd [128 Cap, H] bf16 view (row stride H + 32), mgc [128 Cap, 16] fp32, state for moe_combine, ovf
    [1, 1] fp32): the device's routed rows [rank j'][source device][Cap] and their meta."""
    f32, bf16 = nl.float32, nl.bfloat16
    Tb, H = x2_blk.shape
    nd = G["ndev"]
    npos = 8
    RW = H + 2 * NMETA          # packed row in bf16 elements: x | meta (16 fp32)
    RW4 = RW // 2
    CAPL = Tb + P

    # the block's meta on every rank of the device
    mblk = nl.ndarray((Tb, NMETA), dtype=f32, buffer=nl.private_hbm, name=name + "_mblk")
    ncc.all_gather(dsts=[_u8(mblk)], srcs=[_u8(meta)], replica_group=G["dev"], collective_dim=0)
    dev_bc = _dev_table(gid, G["head"], nd, name + "_dt")
    dmeta = _dev_meta(mblk, dev_bc, name + "_dm")
    # per destination device: the block rows routed to it (row order), exact counts
    L2s = nl.ndarray((nd * CAPL, 1), dtype=f32, buffer=nl.private_hbm, name=name + "_lists")
    _zero_hbm(L2s.reshape((P, nd * CAPL // P)), f32)
    gi = nl.ndarray((P, nd), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(gi, pattern=[[1, nd]], offset=0, channel_multiplier=0)
    gbc = nl.ndarray((P, nd), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gbc, src=gi)
    cnt = route_lists(dmeta, gbc, L2s, CAPL)            # [128, nd], counts on every partition
    ovf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ovf, op=nl.max, data=cnt[0:1, :], axis=1)
    if not STATS:
        nisa.tensor_scalar(dst=ovf, data=ovf, op0=nl.greater, operand0=float(npos * Cap))

    # this rank's window of every list: entries j Cap + c, c < Cap -> win[c, d']
    jf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=jf, src=G["pos_i"])
    nisa.tensor_scalar(dst=jf, data=jf, op0=nl.multiply, operand0=float(Cap))
    ji = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ji, src=jf)
    win = nl.ndarray((Cap, nd), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=win, src=L2s.ap(pattern=[[1, Cap], [CAPL, nd]], offset=0, scalar_offset=ji, indirect_dim=0),
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    jb = _bcast_f(jf, name + "_jc")
    ip = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(ip, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    pos = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pos, src=ip)
    nisa.tensor_tensor(dst=pos, data1=pos, data2=jb, op=nl.add)             # j Cap + c
    valid = nl.ndarray((Cap, nd), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=valid, data=cnt[0:Cap, :], op0=nl.greater, operand0=pos[0:Cap])
    idxf = nl.ndarray((Cap, nd), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=idxf, data1=win, data2=valid, op=nl.multiply)    # invalid -> row 0 (a real row)
    idx = nl.ndarray((Cap, nd), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx, src=idxf)

    # packed send rows [d'][c]: x (bf16) | meta (invalid slots: weight 0, id -1)
    sb = nl.ndarray((nd * Cap, RW), dtype=bf16, buffer=nl.private_hbm, name=name + "_send")
    sbf = sb.view(f32)                                                       # [nd Cap, RW / 2]
    for dd in range(nd):
        xs = nl.ndarray((Cap, H), dtype=bf16, buffer=nl.sbuf)
        _gather(xs, x2_blk, idx[:, dd: dd + 1], Cap)
        ms = nl.ndarray((Cap, NMETA), dtype=f32, buffer=nl.sbuf)
        _gather(ms, mblk, idx[:, dd: dd + 1], Cap)
        nisa.tensor_scalar(dst=ms[:, 0:TOPK], data=ms[:, 0:TOPK], op0=nl.multiply, operand0=valid[:, dd: dd + 1])
        nisa.tensor_scalar(dst=ms[:, TOPK:NMETA], data=ms[:, TOPK:NMETA], op0=nl.add, operand0=1.0,
                           op1=nl.multiply, operand1=valid[:, dd: dd + 1])
        nisa.tensor_scalar(dst=ms[:, TOPK:NMETA], data=ms[:, TOPK:NMETA], op0=nl.add, operand0=-1.0)
        nisa.dma_copy(dst=sb.ap(pattern=[[RW, Cap], [1, H]], offset=dd * Cap * RW), src=xs)
        nisa.dma_copy(dst=sbf.ap(pattern=[[RW4, Cap], [1, NMETA]], offset=dd * Cap * RW4 + H // 2), src=ms)
    rb = nl.ndarray((nd * Cap, RW), dtype=bf16, buffer=nl.private_hbm, name=name + "_recv")
    ncc.all_to_all(srcs=[_u8(sb)], dsts=[_u8(rb)], replica_group=G["head"], collective_dim=0)
    R = npos * nd * Cap
    xd = nl.ndarray((R, RW), dtype=bf16, buffer=nl.private_hbm, name=name + "_xd")
    ncc.all_gather(dsts=[_u8(xd)], srcs=[_u8(rb)], replica_group=G["dev"], collective_dim=0)
    # the routed rows' meta, contiguous (route_lists / the expert finish read [R, 16])
    xdf = xd.view(f32)
    mgc = nl.ndarray((R, NMETA), dtype=f32, buffer=nl.private_hbm, name=name + "_mgc")
    for r0 in range(0, R, P):
        t = nl.ndarray((P, NMETA), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=xdf.ap(pattern=[[RW4, P], [1, NMETA]], offset=r0 * RW4 + H // 2))
        nisa.dma_copy(dst=mgc[r0: r0 + P], src=t)
    return xd, mgc, dict(L2s=L2s, cnt=cnt, CAPL=CAPL, R=R), ovf


def moe_combine(e_full, st, G, Cap, Tb, Hs, name):
    """e_full [R + 128, Hs] fp32: this rank's H-slice partials of the device's routed rows ([rank j'][source device]
    [Cap], moe_dispatch order) -> eb [Tb, Hs] fp32: the slice of this rank's block rows summed over devices."""
    f32, bf16 = nl.float32, nl.bfloat16
    nd = G["ndev"]
    npos = 8
    CAPL, L2s, cnt = st["CAPL"], st["L2s"], st["cnt"]
    K = npos * Cap
    # send [source device d][rank j'][Cap] (bf16), the rows of device d's block
    es = nl.ndarray((nd * K, Hs), dtype=bf16, buffer=nl.private_hbm, name=name + "_es")
    for dd in range(nd):
        for jj in range(npos):
            r0 = (jj * nd + dd) * Cap
            t32 = nl.ndarray((Cap, Hs), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=t32, src=e_full[r0: r0 + Cap])
            t16 = nl.ndarray((Cap, Hs), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=t16, src=t32)
            nisa.dma_copy(dst=es[(dd * npos + jj) * Cap: (dd * npos + jj + 1) * Cap], src=t16)
    er = nl.ndarray((nd * K, Hs), dtype=bf16, buffer=nl.private_hbm, name=name + "_er")
    ncc.all_to_all(srcs=[_u8(es)], dsts=[_u8(er)], replica_group=G["head"], collective_dim=0)
    # scatter-add (fp32) into the block rows: entry k of list d' -> block row L_d'[k]; k >= count -> dump row Tb + p
    acc = nl.ndarray((Tb + P, Hs), dtype=f32, buffer=nl.private_hbm, name=name + "_acc")
    _zero_hbm(acc, f32)
    ip = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(ip, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    ipf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ipf, src=ip)
    dump = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=dump, data=ipf, op0=nl.add, operand0=float(Tb))
    for dd in range(nd):
        for k0 in range(0, K, P):
            kn = min(P, K - k0)
            li = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:kn]
            nisa.dma_copy(dst=li, src=L2s[dd * CAPL + k0: dd * CAPL + k0 + kn])
            kv = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:kn]
            nisa.tensor_scalar(dst=kv, data=ipf[:kn], op0=nl.add, operand0=float(k0))
            ok = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:kn]
            nisa.tensor_tensor(dst=ok, data1=kv, data2=cnt[0:kn, dd: dd + 1], op=nl.less)
            ts = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:kn]
            nisa.tensor_tensor(dst=ts, data1=li, data2=dump[:kn], op=nl.subtract)
            nisa.tensor_tensor(dst=ts, data1=ts, data2=ok, op=nl.multiply)
            nisa.tensor_tensor(dst=ts, data1=ts, data2=dump[:kn], op=nl.add)
            ts_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)[:kn]
            nisa.tensor_copy(dst=ts_i, src=ts)
            p16 = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)[:kn]
            nisa.dma_copy(dst=p16, src=er[dd * K + k0: dd * K + k0 + kn])
            p32 = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)[:kn]
            nisa.tensor_copy(dst=p32, src=p16)
            dst = acc.ap(pattern=[[Hs, kn], [1, Hs]], offset=0, vector_offset=ts_i, indirect_dim=0)
            nisa.dma_compute(dst=dst, srcs=[dst, p32], reduce_op=nl.add)
    # a collective may not read rows written at run-time offsets (stale words): a static copy feeds the A2A
    eb = nl.ndarray((Tb, Hs), dtype=f32, buffer=nl.private_hbm, name=name + "_eb")
    for r0 in range(0, Tb, P):
        t = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=acc[r0: r0 + P])
        nisa.dma_copy(dst=eb[r0: r0 + P], src=t)
    return eb
