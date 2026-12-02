# SPDX-License-Identifier: Apache-2.0
"""Ergo decode tail on device: final RMSNorm, vocab-sharded lm head, greedy argmax (NKI, LNC1, 128 ranks).

Rank r holds the head rows r V/128 .. (r + 1) V/128 (V = 262144: 2048 rows, [H, 2048] bf16, x @ w). The reference
head is rms(h) -> bf16 -> fp32 matmul with the bf16 weight (bf16 products exact, fp32 accumulation), as here.

    xn = bf16(rms(h own rows)) -> all_gather[device] -> every row on every rank
    logits_r = xn @ w_r                     [B, 2048] fp32 (tokens stationary, the shard streams once)
    (max, index) per row -> all_gather[world] -> the global argmax per row (lowest vocab id among equal maxima)
"""
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ..kernels.layer import _u8
from .proj import _hw, x_kmajor

P = 128
NR = 128
SENT = 1048576.0   # 2^20: index sentinel (every vocab id and id - SENT exact in fp32)
f32, bf16 = nl.float32, nl.bfloat16


def head_argmax(h_rows, norm128, w_head, rinfo_f, B, dev, world, eps, rms128, bones, tag):
    """h_rows [Tr, H] fp32 HBM own rows, norm128 SBUF tile of the final norm weight (decode/layer.py _tile128),
    w_head [H, Vs] bf16 HBM, rinfo_f [1, 1] fp32 SBUF global rank index r. Returns ids [B, 1] int32 HBM (shared)."""
    Tr, H = h_rows.shape
    Bp = 8 * Tr
    Vs = w_head.shape[1]
    H1 = H // P
    xn = nl.ndarray((Tr, H), dtype=bf16, buffer=nl.private_hbm, name=tag + "_xn")
    rms128(h_rows, norm128, eps, xn, H, bf16, bones)
    xall = nl.ndarray((Bp, H), dtype=bf16, buffer=nl.private_hbm, name=tag + "_xa")
    ncc.all_gather(dsts=[_u8(xall)], srcs=[_u8(xn)], replica_group=dev, collective_dim=0)
    # an even column count: an odd number of bf16 transpose columns is a 2-byte PSUM access (must be 4-byte aligned);
    # row B (< Bp) is a pad row whose logits are never read
    xT = x_kmajor(xall, H, B + (B % 2))
    # logits over the shard, 512 columns per PSUM bank; per row the shard's max and its first index
    io = nl.ndarray((P, 512), dtype=nl.int32, buffer=nl.sbuf)[:B]
    nisa.iota(io, pattern=[[1, 512]], offset=0, channel_multiplier=0)
    iof = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.tensor_copy(dst=iof, src=io)
    nch = Vs // 512
    mx = nl.ndarray((P, nch), dtype=f32, buffer=nl.sbuf)[:B]
    ix = nl.ndarray((P, nch), dtype=f32, buffer=nl.sbuf)[:B]
    for c in range(nch):
        wt = nl.ndarray((P, H1, 512), dtype=bf16, buffer=nl.sbuf)
        _hw(wt, w_head.ap(pattern=[[Vs, P], [P * Vs, H1], [1, 512]], offset=c * 512), c)
        ps = nl.ndarray((P, 512), dtype=f32, buffer=nl.psum)[:B]
        for k in range(H1):
            nisa.nc_matmul(ps, xT[:, k, 0:B], wt[:, k, :])
        lg = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf)[:B]
        nisa.tensor_copy(dst=lg, src=ps)
        nisa.tensor_reduce(dst=mx[:, c:c + 1], op=nl.maximum, data=lg, axis=1)
        # first index of the max: min over (column if equal else 1e9)
        eq = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf)[:B]
        nisa.tensor_scalar(dst=eq, data=lg, op0=nl.equal, operand0=mx[:, c:c + 1], op1=nl.multiply,
                           operand1=-SENT)
        nisa.tensor_tensor(dst=eq, data1=eq, data2=iof, op=nl.add)      # equal: col - 1e9, else col
        nisa.tensor_reduce(dst=ix[:, c:c + 1], op=nl.minimum, data=eq, axis=1)
        nisa.tensor_scalar(dst=ix[:, c:c + 1], data=ix[:, c:c + 1], op0=nl.add, operand0=SENT + c * 512)
    # combine the chunks (first chunk wins ties: chunks in order, strict greater)
    vm = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.tensor_reduce(dst=vm, op=nl.maximum, data=mx, axis=1)
    e2 = nl.ndarray((P, nch), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.tensor_scalar(dst=e2, data=mx, op0=nl.equal, operand0=vm, op1=nl.multiply, operand1=-SENT)
    nisa.tensor_tensor(dst=e2, data1=e2, data2=ix, op=nl.add)
    vi = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.tensor_reduce(dst=vi, op=nl.minimum, data=e2, axis=1)
    rv = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rv, data=rinfo_f, op0=nl.multiply, operand0=float(Vs), op1=nl.add, operand1=SENT)
    rvh = nl.ndarray((1, 1), dtype=f32, buffer=nl.private_hbm, name=tag + "_rv")
    nisa.dma_copy(dst=rvh, src=rv)
    rvc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.dma_copy(dst=rvc, src=rvh.ap(pattern=[[0, B], [1, 1]], offset=0))
    pair = nl.ndarray((P, 2), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.tensor_copy(dst=pair[:, 0:1], src=vm)
    nisa.tensor_tensor(dst=pair[:, 1:2], data1=vi, data2=rvc, op=nl.add)   # global vocab id (exact < 2^24)
    send = nl.ndarray((B, 2), dtype=f32, buffer=nl.private_hbm, name=tag + "_hs")
    nisa.dma_copy(dst=send, src=pair)
    recv = nl.ndarray((NR * B, 2), dtype=f32, buffer=nl.private_hbm, name=tag + "_hr")
    ncc.all_gather(dsts=[_u8(recv)], srcs=[_u8(send)], replica_group=world, collective_dim=0)
    allp = nl.ndarray((P, NR, 2), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.dma_copy(dst=allp, src=recv.ap(pattern=[[2, B], [2 * B, NR], [1, 2]], offset=0))
    gm = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.tensor_reduce(dst=gm, op=nl.maximum, data=allp[:, :, 0], axis=1)
    e3 = nl.ndarray((P, NR), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.tensor_scalar(dst=e3, data=allp[:, :, 0], op0=nl.equal, operand0=gm, op1=nl.multiply, operand1=-SENT)
    nisa.tensor_tensor(dst=e3, data1=e3, data2=allp[:, :, 1], op=nl.add)
    gid = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:B]
    nisa.tensor_reduce(dst=gid, op=nl.minimum, data=e3, axis=1)
    nisa.tensor_scalar(dst=gid, data=gid, op0=nl.add, operand0=SENT)
    gi = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)[:B]
    nisa.tensor_copy(dst=gi, src=gid)
    ids = nl.ndarray((B, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=ids, src=gi)
    return ids
