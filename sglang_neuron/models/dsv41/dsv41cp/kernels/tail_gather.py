# SPDX-License-Identifier: Apache-2.0
"""S3: the decoder tail's context gathers (Trn2, LNC2): Hy4's live-piece gathers with every shared_hbm buffer named
from a per-call tag (hy4pf/glm_kernels/tp_pieces_gather.py, cp_key_pieces_gather.py; the bytes and the row orders are
theirs).

* tail_ctx_gather(local [L, D]) -> [pieces, TP, CP, L / pieces, D] as [TP CP L, D]: the CMP1 rows of the request's pages
  (L = ctx_pages * WIN_SUB), CP all-gather then TP all-gather of each piece. Logical position p is at
  tail.context_row(p, ctx_pages, pieces).
* tail_key_gather(local [L, D]) -> [CP L, D] in logical position order: the IDX1 keys (every TP rank holds its CP
  index's 32 keys a block), CP all-gather + one reorder DMA a piece.

Only the live pieces run (piece 0 always; then doubling chunks in a register-count fori_loop); a skipped piece's rows
are stale, the consumer never picks positions >= vcs (and the tail masks the keys). Skipped collectives need
NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1."""
import os

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl


_STATIC_LIVE = os.environ.get("DSV41CP_STATIC_LIVE", "0") == "1"


def _group(cells):
    return ncc.ReplicaGroup([list(c) for c in cells])


def live_chunks(pieces: int) -> list:
    """[(first piece, count)]: [0, 1), then doubling [1, 2), [2, 4), ..."""
    out, start = [(0, 1)], 1
    while start < pieces:
        out.append((start, min(start, pieces - start)))
        start *= 2
    return out


def _live_loop(live_pieces, pieces, chunk, tag):
    live_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_live")
    nisa.dma_copy(dst=live_sb, src=live_pieces.reshape((1, 1)), name=f"{tag}_live_ld")
    chunks = live_chunks(pieces)
    flags = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_flag{i}") for i in range(len(chunks))]
    chunk(*chunks[0])
    if _STATIC_LIVE:  # A/B (hang study): every piece, no runtime-count loop around the collectives
        for start, count in chunks[1:]:
            chunk(start, count)
        return
    for i, (start, count) in enumerate(chunks[1:], start=1):
        nisa.tensor_scalar(dst=flags[i], data=live_sb, op0=nl.greater, operand0=start)
        reg = nisa.register_alloc()
        nisa.register_load(reg, flags[i])
        nl.fori_loop(0, reg, lambda _, s=start, n=count: chunk(s, n))


@nki.jit
def tail_ctx_gather_kernel(local, live_pieces, pieces, cp_cells, tp_cells, tag):
    rows, width = local.shape
    cp, tp = len(cp_cells[0]), len(tp_cells[0])
    piece_rows = rows // pieces
    block_rows = tp * cp * piece_rows
    cpg, tpg = _group(cp_cells), _group(tp_cells)
    out = nl.ndarray((tp * cp * rows, width), dtype=local.dtype, buffer=nl.shared_hbm, name=f"{tag}_out")
    mids = [nl.ndarray((cp * piece_rows, width), dtype=local.dtype, buffer=nl.shared_hbm, name=f"{tag}_mid{p}")
            for p in range(pieces)]

    def chunk(start, count):
        for p in range(start, start + count):
            ncc.all_gather(srcs=[local[p * piece_rows:(p + 1) * piece_rows, 0:width]], dsts=[mids[p]],
                           replica_group=cpg, collective_dim=0)
            ncc.all_gather(srcs=[mids[p]], dsts=[out[p * block_rows:(p + 1) * block_rows, 0:width]],
                           replica_group=tpg, collective_dim=0)

    _live_loop(live_pieces, pieces, chunk, tag)
    return out


@nki.jit
def tail_key_gather_kernel(local, live_pieces, pieces, block, cp_cells, tag):
    rows, width = local.shape
    cp = len(cp_cells[0])
    piece_rows = rows // pieces
    piece_blocks = piece_rows // block
    bw = block * width
    cpg = _group(cp_cells)
    out = nl.ndarray((cp * rows, width), dtype=local.dtype, buffer=nl.shared_hbm, name=f"{tag}_out")
    rank_major = [nl.ndarray((cp * piece_rows, width), dtype=local.dtype, buffer=nl.shared_hbm,
                             name=f"{tag}_rm{p}") for p in range(pieces)]
    out_blocks = out.reshape((pieces, piece_blocks, cp, bw))

    def chunk(start, count):
        for p in range(start, start + count):
            ncc.all_gather(srcs=[local[p * piece_rows:(p + 1) * piece_rows, 0:width]], dsts=[rank_major[p]],
                           replica_group=cpg, collective_dim=0)
            # block j of CP rank c (row (c J + j) block) -> output [p, j, c]
            nisa.dma_copy(dst=out_blocks[p],
                          src=rank_major[p].ap(pattern=[[bw, piece_blocks], [piece_blocks * bw, cp], [1, bw]], offset=0),
                          name=f"{tag}_order{p}")

    _live_loop(live_pieces, pieces, chunk, tag)
    return out


_WRAPPED = {}


def make_tail_gathers(lnc: int = 2):
    """{"tail_ctx_gather", "tail_key_gather"} for Kern.extras (wrap outside any trace). Each call takes a `tag`
    (unique per call site in a program: the buffer names)."""
    import torch
    from torch_neuronx.nki_hop import wrap_nki

    from dsv41cp import layout as L

    if not _WRAPPED:
        _WRAPPED["ctx"], _WRAPPED["key"] = wrap_nki(tail_ctx_gather_kernel), wrap_nki(tail_key_gather_kernel)
    cpc = tuple(tuple(g) for g in L.cp_groups())
    tpc = tuple(tuple(g) for g in L.tp_groups())

    def ctx_gather(local, live, pieces, tag="tail_ctx"):
        if local.shape[0] % pieces:
            raise ValueError(f"{local.shape[0]} context rows are not {pieces} pieces")
        return _WRAPPED["ctx"][lnc](local.contiguous(), live.reshape(1, 1).to(torch.int32), pieces=int(pieces),
                                    cp_cells=cpc, tp_cells=tpc, tag=tag)

    def key_gather(local, live, pieces, tag="tail_key"):
        if local.shape[0] % (pieces * L.BLOCK):
            raise ValueError(f"{local.shape[0]} key rows are not {pieces} pieces of whole {L.BLOCK}-row blocks")
        return _WRAPPED["key"][lnc](local.contiguous(), live.reshape(1, 1).to(torch.int32), pieces=int(pieces),
                                    block=L.BLOCK, cp_cells=cpc, tag=tag)

    return {"tail_ctx_gather": ctx_gather, "tail_key_gather": key_gather}
