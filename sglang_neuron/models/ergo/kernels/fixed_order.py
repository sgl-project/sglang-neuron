# SPDX-License-Identifier: Apache-2.0
"""Placement-independent reductions over a replica group (NKI, LNC1).

A ring reduce_scatter / all_reduce sums an element's partials in an order set by where the element sits in the
ring's chunks: by the rank that owns its row (reduce_scatter) or by its offset in the buffer (all_reduce). A token's
row moves with its placement (its batch row at decode, its offset in a prefill chunk or span), so the same token
rounded differently in different places. Here the partials move as bytes (all_to_all / all_gather of uint8 views:
exact) and every rank sums them in rank order 0 .. n - 1 on the Vector engine, so a sum depends only on its own
partials.

    reduce_scatter[group](src [n_r R, W]) -> dst [R, W]:  rs_fixed  (all_to_all + ordered sum: the same bytes on
                                                                   the wire as the ring reduce_scatter)
    all_reduce[group](src [R, W])        -> dst [R, W]:   ar_fixed  (all_gather + ordered sum: n_r x the bytes)

``ERGO_RING_REDUCE=1`` at compile time restores the ring collectives (A / B and cost measurements).
"""
import os as _os

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

P = 128
RING = _os.environ.get("ERGO_RING_REDUCE", "0") == "1"
# a buffer that holds one token row (decode Tr = 1: own row, its column blocks) puts an element at the same offset
# whatever the row, so the ring all_reduce's order cannot depend on the row: keep the ring there (cheaper);
# ERGO_AR_ONE_ROW_FIXED=1 uses the ordered sum anyway
ONE_ROW_RING = _os.environ.get("ERGO_AR_ONE_ROW_FIXED", "0") != "1"
# the partials read by plain tensor slices, one DMA a block: a single strided .ap() read of the collective's output
# was not reliably ordered after the collective (hardware: NaN rows on some executions of the 16384 chunk;
# ERGO_SUM_SLICES=0 restores it)
SLICES = _os.environ.get("ERGO_SUM_SLICES", "1") == "1"
SB_BYTES = 32768   # SBUF bytes a partition per column tile (all blocks)
# column sums (W = 1, the sums of squares): the gathered [n_r, R] partials loaded contiguously (one run a rank) and
# transposed on the PE (bit-accurate from NeuronCore-v3) to [R, n_r] in PSUM, then the same reduce; the strided
# 4-byte read of the gather's output took ~7 us after the collective (n_r = 128, R = 32; hardware).
# ERGO_SS_TRANSPOSE=0 restores the strided read
SS_T = _os.environ.get("ERGO_SS_TRANSPOSE", "1") == "1"
# ERGO_AG_2LEVEL=1: world all_gathers as two levels, the device (8 ranks, j order) then the head group (16 devices,
# d order): the same bytes in the same rank order q = 8 d + j. Not the default: slower (layer 3, R 4: the decode MoE
# h gather 13.6 -> 6.1 + 19.9 us, the sums of squares 6.2 -> 2.9 + 5.8 us; hardware)
AG2 = _os.environ.get("ERGO_AG_2LEVEL", "0") == "1"


def _u8(t):
    R, W = t.shape
    sz = {nl.bfloat16: 2, nl.float32: 4, nl.uint8: 1, nl.int32: 4, nl.uint32: 4}[t.dtype]
    return t.view(nl.uint8).reshape((R, W * sz))


# the rank-order sums of up to 16 blocks by one DMA-engine reduction (nisa.dma_compute add: fp32, accumulated in src
# order, bit-identical to the Vector chain t0 + t1 + .. on hardware, 8 and 16 blocks), HBM -> HBM: no SBUF
# loads, no Vector adds, no store. Decode only (callers pass dmac=DMAC). ERGO_DMAC=0 restores the loads + Vector adds
DMAC = _os.environ.get("ERGO_DMAC", "1") == "1"
DMAC_OP = DMAC and _os.environ.get("ERGO_DMAC_OP", "1") == "1"   # the o_proj's Tr 1 SBUF ordered sum
DMAC_RS = DMAC and _os.environ.get("ERGO_DMAC_RS", "1") == "1"   # rs_fixed's sums (decode o_proj Tr > 1, shared)


def _sum_blocks(dst, rcv, nb, dmac=False):
    """dst [R, W] f32 HBM = rcv block 0 + block 1 + .. + block nb - 1 (blocks [R, W] stacked on dim 0), in that order.
    Elementwise, so on the flat [128, R W / 128] view (full lanes whatever R is) when R W is a multiple of 128. A
    column tile of every block lands in one SBUF tile [p, nb, cw], then nb - 1 adds in block order."""
    R, W = dst.shape
    tot = R * W
    if tot % P == 0:
        p, F = P, tot // P
    else:
        p, F = R, W
    rv = rcv.reshape((nb * p, F))
    dv = dst.reshape((p, F))
    if dmac and 2 <= nb <= 16:
        nisa.dma_compute(dst=dv, srcs=[rv[k * p:(k + 1) * p, :] for k in range(nb)], reduce_op=nl.add)
        return
    cwm = max(1, min(F, SB_BYTES // (4 * nb)))
    for c0 in range(0, F, cwm):
        cw = min(cwm, F - c0)
        t = nl.ndarray((P, nb, cwm), dtype=nl.float32, buffer=nl.sbuf)[:p]
        if SLICES:      # one tensor-slice load per block (the collective's output read by plain slices)
            for k in range(nb):
                nisa.dma_copy(dst=t[:, k, 0:cw], src=rv[k * p:(k + 1) * p, c0:c0 + cw])
        else:
            nisa.dma_copy(dst=t[:, :, 0:cw], src=rv.ap(pattern=[[F, p], [p * F, nb], [1, cw]], offset=c0))
        for k in range(1, nb):
            nisa.tensor_tensor(dst=t[:, 0, 0:cw], data1=t[:, 0, 0:cw], data2=t[:, k, 0:cw], op=nl.add,
                               engine=nisa.engine.vector)
        nisa.dma_copy(dst=dv[:, c0:c0 + cw], src=t[:, 0, 0:cw])


def rs_fixed(dst, src, grp, nr, tag, dmac=False):
    """dst [R, W] f32 = this rank's block (rows k R .., k = its index in grp) of src [nr R, W] f32 summed over the nr
    ranks of grp in rank order (a reduce_scatter whose order does not depend on the row's owner)."""
    if RING:
        ncc.reduce_scatter(dsts=[dst], srcs=[src], op=nl.add, replica_group=grp, collective_dim=0)
        return
    R, W = dst.shape
    rcv = nl.ndarray((nr * R, W), dtype=nl.float32, buffer=nl.private_hbm, name=tag + "_a2a")
    ncc.all_to_all(srcs=[_u8(src)], dsts=[_u8(rcv)], replica_group=grp, collective_dim=0)
    from . import cc_keep
    cc_keep.after(tag + "_a2a")
    _sum_blocks(dst, rcv, nr, dmac)


def all_gather_world(dst, src, G, tag):
    """dst [128 R, W] = src [R, W] of ranks q = 8 d + j in rank order (uint8 bytes): one world all_gather, or (AG2)
    the device's 8 blocks then the 16 devices' [8 R, W] blocks, the same bytes in the same order."""
    if not AG2 or G.get("dev") is None or G.get("head") is None:
        ncc.all_gather(dsts=[_u8(dst)], srcs=[_u8(src)], replica_group=G["world"], collective_dim=0)
        return
    R, W = src.shape
    mid = nl.ndarray((8 * R, W), dtype=src.dtype, buffer=nl.private_hbm, name=tag + "_ag8")
    ncc.all_gather(dsts=[_u8(mid)], srcs=[_u8(src)], replica_group=G["dev"], collective_dim=0)
    ncc.all_gather(dsts=[_u8(dst)], srcs=[_u8(mid)], replica_group=G["head"], collective_dim=0)


def ar_fixed_chunks(src, grp, nr, tag, chunks, G=None):
    """ar_fixed of a column src [R, 1] f32 with R > 128 (the decode MoE's pairs past one partition tile): one gather
    (as ar_fixed), then per chunk (r0, m) of rows (m <= 128) the same transpose + rank-order reduce -> SBUF [m, 1]
    tiles (the same sums, element for element, as ar_fixed's: each row's nr partials reduced in rank order)."""
    R, W = src.shape
    assert W == 1 and not RING, (src.shape, RING)
    rcv = nl.ndarray((nr * R, W), dtype=nl.float32, buffer=nl.private_hbm, name=tag + "_ag")
    if G is not None and nr == 128:
        all_gather_world(rcv, src, G, tag)
    else:
        ncc.all_gather(dsts=[_u8(rcv)], srcs=[_u8(src)], replica_group=grp, collective_dim=0)
    outs = []
    for r0, m in chunks:
        assert m <= P and r0 + m <= R, (r0, m, R)
        if SS_T and nr <= P:
            tr = nl.ndarray((P, m), dtype=nl.float32, buffer=nl.sbuf)[:nr]
            nisa.dma_copy(dst=tr, src=rcv.reshape((nr, R))[:, r0:r0 + m])
            t = nl.ndarray((P, nr), dtype=nl.float32, buffer=nl.psum)[:m]
            nisa.nc_transpose(dst=t, data=tr, engine=nisa.engine.tensor)
        else:
            t = nl.ndarray((P, nr), dtype=nl.float32, buffer=nl.sbuf)[:m]
            nisa.dma_copy(dst=t, src=rcv.ap(pattern=[[1, m], [R, nr]], offset=r0))
        s = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:m]
        nisa.tensor_reduce(dst=s, op=nl.add, data=t, axis=1)
        outs.append(s)
    return outs


def ar_fixed(dst, src, grp, nr, tag, one_row=False, G=None):
    """dst [R, W] f32 = src [R, W] f32 summed over the nr ranks of grp in rank order (an all_reduce whose order does
    not depend on an element's offset). one_row: the buffer is one token row's (ONE_ROW_RING above).
    W = 1 (a column of R scalars): dst None returns the sums as an SBUF tile [R, 1] (no HBM store / reload).
    G (the step's groups, grp = G["world"]): the gather by all_gather_world."""
    R, W = src.shape
    if RING or (one_row and ONE_ROW_RING):
        hd = dst if dst is not None else nl.ndarray((R, W), dtype=nl.float32, buffer=nl.private_hbm, name=tag + "_r")
        ncc.all_reduce(srcs=[src], dsts=[hd], replica_group=grp, op=nl.add)
        if dst is None:
            s = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.sbuf)[:R]
            nisa.dma_copy(dst=s, src=hd)
            return s
        return
    rcv = nl.ndarray((nr * R, W), dtype=nl.float32, buffer=nl.private_hbm, name=tag + "_ag")
    if G is not None and nr == 128:
        all_gather_world(rcv, src, G, tag)
    else:
        ncc.all_gather(dsts=[_u8(rcv)], srcs=[_u8(src)], replica_group=grp, collective_dim=0)
    if W == 1 and R <= P:
        # a column of R scalars over many ranks (sums of squares): element r on partition r, the nr partials along
        # the free axis, one reduce (the same instruction order on every partition)
        if SS_T and nr <= P:
            tr = nl.ndarray((P, R), dtype=nl.float32, buffer=nl.sbuf)[:nr]
            nisa.dma_copy(dst=tr, src=rcv.reshape((nr, R)))
            t = nl.ndarray((P, nr), dtype=nl.float32, buffer=nl.psum)[:R]
            nisa.nc_transpose(dst=t, data=tr, engine=nisa.engine.tensor)
        else:
            t = nl.ndarray((P, nr), dtype=nl.float32, buffer=nl.sbuf)[:R]
            nisa.dma_copy(dst=t, src=rcv.ap(pattern=[[1, R], [R, nr]], offset=0))
        s = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:R]
        nisa.tensor_reduce(dst=s, op=nl.add, data=t, axis=1)
        if dst is None:
            return s
        nisa.dma_copy(dst=dst, src=s)
        return
    _sum_blocks(dst, rcv, nr)
