# SPDX-License-Identifier: Apache-2.0
"""In-place forms of kernels/tail_gather's live-piece gathers: the destination is a PERSISTENT device tensor (one
1M-sized buffer set allocated once by the engine) passed in and returned aliased (wrap_nki(alias_outputs_in_place=
True)), so every program writes into / reads from the same buffers: one copy of the gathered context in HBM instead
of a fresh output per program shape, and fixed IO addresses across calls (no DMA-ring rebuild). The collectives and
the row orders are tail_gather's (Hy4's) unchanged; every internal buffer is named from the per-call tag."""
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from dsv41cp.kernels.tail_gather import _group, _live_loop

_WRAPPED = {}


@nki.jit
def ctx_gather_into_kernel(local, live_pieces, out, pieces, cp_cells, tp_cells, tag):
    """local [L, D] -> out [TP CP L, D] (in place; layout [pieces, TP, CP, L / pieces, D])."""
    rows, width = local.shape
    cp, tp = len(cp_cells[0]), len(tp_cells[0])
    piece_rows = rows // pieces
    block_rows = tp * cp * piece_rows
    cpg, tpg = _group(cp_cells), _group(tp_cells)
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
def key_gather_into_kernel(local, live_pieces, out, pieces, block, cp_cells, tag):
    """local [L, D] (block rows a page) -> out [CP L, D] in logical order (in place)."""
    rows, width = local.shape
    cp = len(cp_cells[0])
    piece_rows = rows // pieces
    piece_blocks = piece_rows // block
    bw = block * width
    cpg = _group(cp_cells)
    rank_major = [nl.ndarray((cp * piece_rows, width), dtype=local.dtype, buffer=nl.shared_hbm,
                             name=f"{tag}_rm{p}") for p in range(pieces)]
    out_blocks = out.reshape((pieces, piece_blocks, cp, bw))

    def chunk(start, count):
        for p in range(start, start + count):
            ncc.all_gather(srcs=[local[p * piece_rows:(p + 1) * piece_rows, 0:width]], dsts=[rank_major[p]],
                           replica_group=cpg, collective_dim=0)
            nisa.dma_copy(dst=out_blocks[p],
                          src=rank_major[p].ap(pattern=[[bw, piece_blocks], [piece_blocks * bw, cp], [1, bw]], offset=0),
                          name=f"{tag}_order{p}")

    _live_loop(live_pieces, pieces, chunk, tag)
    return out


def make_into(lnc: int = 2):
    """(ctx_into(local, live, pieces, out, tag), key_into(local, live, pieces, block, out, tag)) on the device."""
    import torch
    from torch_neuronx.nki_hop import wrap_nki

    from dsv41cp import layout as L

    if not _WRAPPED:
        _WRAPPED["ctx"] = wrap_nki(ctx_gather_into_kernel, alias_outputs_in_place=True)
        _WRAPPED["key"] = wrap_nki(key_gather_into_kernel, alias_outputs_in_place=True)
    cpc = tuple(tuple(g) for g in L.cp_groups())
    tpc = tuple(tuple(g) for g in L.tp_groups())

    def ctx_into(local, live, pieces, out, tag):
        return _WRAPPED["ctx"][lnc](local.contiguous(), live.reshape(1, 1).to(torch.int32), out, pieces=int(pieces),
                                    cp_cells=cpc, tp_cells=tpc, tag=tag)

    def key_into(local, live, pieces, block, out, tag):
        return _WRAPPED["key"][lnc](local.contiguous(), live.reshape(1, 1).to(torch.int32), out, pieces=int(pieces),
                                    block=int(block), cp_cells=cpc, tag=tag)

    return ctx_into, key_into
