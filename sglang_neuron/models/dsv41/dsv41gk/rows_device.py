"""Verify-row inputs built on the device (step toward the single-call GK): the rows' token ids from the host's known
ids and the drafter's on-device drafts, their embeddings (vocab-sharded table, world reduce-scatter) and the engram
n-gram windows.

    ids[8 s + j] = drafts[s, didx[8 s + j]] if didx >= 0 else host_ids[8 s + j]
    x_own        = embed(ids[2 r], ids[2 r + 1])  (rank r's rows): each rank gathers the rows of its vocab shard
                   (vocab_base .. + 2020), zero elsewhere; one world reduce-scatter (exact: one rank holds each id)
    win[8 s + j, k] = seq_s[3 + j - k],  seq_s = tail_s (the 3 tokens before the slot's row 0) + ids of slot s
"""

import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc

P = 128
NSLOT = 16
ROWS = 8
NBLK = 5
H = 5120
V_S = 2020
_DMA = {"dge_mode": nisa.dge_mode.none}
# shared-HBM names must be the same in both programs' traces: hy4 unique_name (reset at each kernel trace by
# reset_trace_names); a module counter of our own gave the two programs different buffers
from dsv41gk.nk import reset_trace_names, unique_name as _uname  # noqa: E402


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def verify_row_ids(host_ids, didx, drafts):
    """host_ids [128, 1] fp32, didx [128, 1] int32 (draft index of the row, -1: host id), drafts [16, 5] fp32 HBM ->
    ids [128, 1] fp32 SBUF (exact token ids)."""
    h = _sb((P, 1))
    nisa.dma_copy(dst=h, src=host_ids, **_DMA)
    di = _sb((P, 1), nl.int32)
    nisa.dma_copy(dst=di, src=didx, **_DMA)
    df = _sb((P, 1))
    nisa.tensor_copy(dst=df, src=di)
    use = _sb((P, 1))
    nisa.tensor_scalar(dst=use, data=df, op0=nl.greater_equal, operand0=0.0)
    # flat offset s * 5 + max(didx, 0): s = partition // 8 (an exact shift)
    pi = _sb((P, 1), nl.int32)
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    si = _sb((P, 1), nl.int32)
    nisa.tensor_scalar(dst=si, data=pi, op0=nl.right_shift, operand0=3)
    slf = _sb((P, 1))
    nisa.tensor_copy(dst=slf, src=si)
    off = _sb((P, 1))
    nisa.tensor_scalar(dst=off, data=df, op0=nl.maximum, operand0=0.0)
    nisa.scalar_tensor_tensor(dst=off, data=slf, op0=nl.multiply, operand0=float(NBLK), op1=nl.add, operand1=off)
    ou = _sb((P, 1), nl.uint32)
    nisa.tensor_copy(dst=ou, src=off)
    g = _sb((P, 1))
    nisa.dma_copy(dst=g, src=drafts.reshape((NSLOT * NBLK, 1)).ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=ou[0:P, 0:1],
                                                                 indirect_dim=0))
    ids = _sb((P, 1))
    nisa.tensor_tensor(dst=ids, data1=g, data2=h, op=nl.subtract)
    nisa.tensor_tensor(dst=ids, data1=ids, data2=use, op=nl.multiply)
    nisa.tensor_tensor(dst=ids, data1=ids, data2=h, op=nl.add)
    return ids


def windows(ids, tails):
    """ids [128, 1] fp32 SBUF, tails [16, 3] int32 HBM -> win [128, 4] int32 HBM (engram_kernel's eng_win).
    Both programs build the same windows in their own private HBM (no program-dependent addressing)."""
    seq = nl.ndarray((NSLOT, 3 + ROWS), dtype=nl.int32, buffer=nl.private_hbm, name=_uname("rw_seq"))
    flat = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.private_hbm, name=_uname("rw_flat"))
    tl = _sb((NSLOT, 3), nl.int32)
    nisa.dma_copy(dst=tl, src=tails, **_DMA)
    nisa.dma_copy(dst=seq[0:NSLOT, 0:3], src=tl, **_DMA)
    ii = _sb((P, 1), nl.int32)
    nisa.tensor_copy(dst=ii, src=ids)
    nisa.dma_copy(dst=flat, src=ii, **_DMA)
    fs = _sb((NSLOT, ROWS), nl.int32)
    nisa.dma_copy(dst=fs, src=flat.reshape((NSLOT, ROWS)), **_DMA)
    nisa.dma_copy(dst=seq[0:NSLOT, 3:3 + ROWS], src=fs, **_DMA)
    win = nl.ndarray((P, 4), dtype=nl.int32, buffer=nl.private_hbm, name=_uname("rw_win"))
    for k in range(4):
        st = _sb((NSLOT, ROWS), nl.int32)
        nisa.dma_copy(dst=st, src=seq[0:NSLOT, 3 - k:3 - k + ROWS], **_DMA)
        nisa.dma_copy(dst=win.ap(pattern=[[4 * ROWS, NSLOT], [4, ROWS]], offset=k), src=st, **_DMA)
    return win


def embed_own_rows(ids, embed_shard, vocab_base, world_group):
    """ids [128, 1] fp32 SBUF, embed_shard [V_S, H] bf16 (this rank's vocab rows vocab_base ..), vocab_base [1, 1]
    int32 -> [2, H] bf16 shared HBM: the embeddings of this rank's rows 2 r, 2 r + 1 (world reduce-scatter)."""
    vb = _sb((P, 1), nl.int32)
    nisa.dma_copy(dst=vb, src=vocab_base.ap(pattern=[[0, P], [1, 1]], offset=0), **_DMA)
    vbf = _sb((P, 1))
    nisa.tensor_copy(dst=vbf, src=vb)
    loc = _sb((P, 1))
    nisa.tensor_tensor(dst=loc, data1=ids, data2=vbf, op=nl.subtract)
    a = _sb((P, 1))
    nisa.tensor_scalar(dst=a, data=loc, op0=nl.greater_equal, operand0=0.0)
    b = _sb((P, 1))
    nisa.tensor_scalar(dst=b, data=loc, op0=nl.less, operand0=float(V_S))
    m = _sb((P, 1))
    nisa.tensor_tensor(dst=m, data1=a, data2=b, op=nl.multiply)
    nisa.tensor_tensor(dst=loc, data1=loc, data2=m, op=nl.multiply)
    lu = _sb((P, 1), nl.uint32)
    nisa.tensor_copy(dst=lu, src=loc)
    e = _sb((P, H), nl.bfloat16)
    nisa.dma_copy(dst=e, src=embed_shard.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=lu[0:P, 0:1],
                                            indirect_dim=0))
    # both programs gather and reduce ALL columns (identical data: a 64-rank collective may hand a program the other
    # program's lane, hy4 mtp._gather_head_rows), SBUF source / destination as engram_kernel
    nisa.tensor_scalar(dst=e, data=e, op0=nl.multiply, operand0=m)  # per-partition fp32 scalar (0 / 1)
    red = _sb((2, H), nl.bfloat16)
    ncc.reduce_scatter(srcs=[e], dsts=[red], op=nl.add, replica_group=world_group, collective_dim=0)
    x_own = nl.ndarray((2, H), dtype=nl.bfloat16, buffer=nl.private_hbm, name=_uname("x_own"))
    nisa.dma_copy(dst=x_own, src=red, **_DMA)
    return x_own
