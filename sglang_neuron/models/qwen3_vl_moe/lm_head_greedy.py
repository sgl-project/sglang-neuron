# SPDX-License-Identifier: Apache-2.0
"""Decode LM head plus the per-rank greedy reductions in one NKI kernel (QWEN3_VL_LM_HEAD_GREEDY=1).

Why: in the 1-stream profile (plugin e77fda0) the graph's tail after the last layer is ~142 us: the XLA LM head GEMV
(~85 us, Tensor-issue bound: ~1200 128x128 weight loads a core with a one-column matmul each) and the greedy
sampler's reductions over the [B, 9496] shard (~34 us after the matmuls: max, first index, logsumexp), then the small
all-gather and the cross-rank pick.

What: the normed rows are the stationary operand and the weight shard streams as the moving one (the Kimi-K3 decode
tail's layout, tkg_lm_head_greedy), so the TensorE time is about one moving column per weight column and the weight
load sets the time; each core takes half of the rank's vocabulary columns. Each PSUM chunk is rounded to bf16, as the
bf16 LM head is. Each core takes its maximum and the first index holding it (max8 / find_index8) and the sum of
exp(logit - max); the two cores swap those three values and combine them (equal maxima: the lower id, core 0's half).
The kernel returns [B, 3] fp32: the rank's maximum bf16 logit, its index in the rank's shard, the shard's logsumexp,
the three values sampling.greedy_sharded_logits computes from the logits, so the gather and the cross-rank pick after
it are unchanged.

QWEN3_VL_LM_HEAD_TAIL=1 (with QWEN3_VL_LM_HEAD_GREEDY=1) cuts the decode tail after the weight stream (1-stream
profile at d48682a: the kernel's max8 / find_index8 / exp-sum over each core's ~4750 logits run one after another for
~9 us after the last matmul, then ~5 us of slices, the rank offset and a concat build the gather payload, the gather's
two transposes, and ~8 us of XLA ops pick the winner):
1. each chunk's max, its first index and its sum of exp(logit - chunk max) are taken as soon as the chunk is rounded,
   while the next chunk's weights stream, and combined over the chunks at the end (the first chunk holding the maximum
   wins, so the first index over the core's columns is unchanged; the sum is the same up to fp32 rounding);
2. the kernel adds the rank's vocabulary offset (``offset``), so its [B, 3] is the gather payload as it is;
3. sampling gathers it along dim 0 (no transposes) and ``greedy_pick`` takes the winner and its logprob in one kernel.
"""

import os

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

P = 128
BANK = 512  # fp32 columns of one PSUM bank
CHUNK = 4 * BANK  # vocabulary columns of one pass over the hidden
KG = 2  # hidden tiles of one weight DMA
NBUF = 4  # weight ring buffers


def enabled() -> bool:
    return os.environ.get("QWEN3_VL_LM_HEAD_GREEDY", "0") == "1"


def tail_enabled() -> bool:
    """QWEN3_VL_LM_HEAD_TAIL=1: chunk-wise reductions, the global token id from the kernel, greedy_pick after the gather."""
    return enabled() and os.environ.get("QWEN3_VL_LM_HEAD_TAIL", "0") == "1"


def supports(rows: int, hidden: int) -> bool:
    """Whether the traced bucket takes the kernel: the x transpose needs rows * hidden / 128 <= 128."""
    return enabled() and hidden % (P * KG) == 0 and rows * (hidden // P) <= P


@nki.jit
def lm_head_greedy(x, w, offset=None):
    """x [B, H] bf16 (the final norm's rows), w [H, V] bf16 (this rank's vocabulary shard, [in, out]) ->
    [B, 3] fp32: (max bf16 logit, its first index in [0, V), logsumexp of the shard's bf16 logits).
    ``offset`` [B, 1] fp32 (QWEN3_VL_LM_HEAD_TAIL): the rank's first vocabulary id, added to the index (the global
    token id); the reductions then run chunk by chunk under the weight stream."""
    B, H = x.shape
    V = w.shape[1]
    KT = H // P
    kernel_assert(H == w.shape[0] and KT % KG == 0 and B * KT <= P, "need H % 256 == 0 and B * H / 128 <= 128")
    _, nc, s = get_verified_program_sharding_info("lm_head_greedy", (0, 1))
    Vc = -(-V // nc)
    v0 = s * Vc
    Vm = min(Vc, V - v0)  # this core's columns
    kernel_assert(Vm <= 16384, "max8 reads at most 16384 logits a row")

    # x^T [128, B, KT] (h = k * 128 + p): rows of 128 loaded as [B * KT, 128], one PE transpose
    x16 = nl.ndarray((B * KT, P), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x16, src=x.reshape((B * KT, P)), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    off = None
    if offset is not None:
        off = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=off, src=offset, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    tpx = nl.ndarray((P, B * KT), dtype=x.dtype, buffer=nl.psum)
    nisa.nc_transpose(dst=tpx, data=x16)
    xT = nl.ndarray((P, B, KT), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xT.reshape((P, B * KT)), src=tpx, engine=nisa.engine.vector)

    # the weight stream: [128, KG, CHUNK] pieces of this core's columns, a ring of NBUF buffers on two queues
    w_t = w.reshape((KT, P, V))
    chunks = [(c0, min(CHUNK, Vm - c0)) for c0 in range(0, Vm, CHUNK)]
    groups = list(range(0, KT, KG))
    loads = [(c0, wd, k0) for c0, wd in chunks for k0 in groups]
    nb = min(NBUF, len(loads))
    bufs = [nl.ndarray((P, KG, CHUNK), dtype=w.dtype, buffer=nl.sbuf) for _ in range(nb)]
    engines = (nisa.engine.sync, nisa.engine.scalar)

    def load(i):
        c0, wd, k0 = loads[i]
        nisa.dma_copy(dst=bufs[i % nb][0:P, 0:KG, 0:wd],
                      src=w_t[k0:k0 + KG, 0:P, v0 + c0:v0 + c0 + wd].permute((1, 0, 2)),
                      dge_mode=nisa.dge_mode.hwdge, engine=engines[i % 2])

    for i in range(nb):
        load(i)
    logits = nl.ndarray((B, Vm), dtype=x.dtype, buffer=nl.sbuf)
    tail = offset is not None
    if tail:
        cmax = nl.ndarray((B, len(chunks)), dtype=nl.float32, buffer=nl.sbuf)
        cidx = nl.ndarray((B, len(chunks)), dtype=nl.float32, buffer=nl.sbuf)
        csum = nl.ndarray((B, len(chunks)), dtype=nl.float32, buffer=nl.sbuf)
    i = 0
    for c0, wd in chunks:
        nbk = -(-wd // BANK)
        bws = [min(BANK, wd - b * BANK) for b in range(nbk)]
        ps = nl.ndarray((B, nbk, BANK), dtype=nl.float32, buffer=nl.psum)
        for k0 in groups:
            buf = bufs[i % nb]
            for dk in range(KG):
                k = k0 + dk
                for b in range(nbk):
                    nisa.nc_matmul(dst=ps[0:B, b, 0:bws[b]], stationary=xT[0:P, 0:B, k],
                                   moving=buf[0:P, dk, b * BANK:b * BANK + bws[b]], accumulate=k > 0)
            if i + nb < len(loads):
                load(i + nb)
            i += 1
        # the bf16 round of the bf16 LM head
        for b in range(nbk):
            nisa.tensor_copy(dst=logits[0:B, c0 + b * BANK:c0 + b * BANK + bws[b]], src=ps[0:B, b, 0:bws[b]],
                             engine=nisa.engine.vector)
        if tail:
            _chunk_reduce(logits[0:B, c0:c0 + wd], wd, chunks.index((c0, wd)), v0 + c0, cmax, cidx, csum, B)

    if tail:
        mine = _combine_chunks(cmax, cidx, csum, len(chunks), B)
    else:
        mine = _whole_reduce(logits, B, Vm, v0)
    out = nl.ndarray((B, 3), dtype=nl.float32, buffer=nl.shared_hbm)
    if nc == 1:
        _finish(mine, None, out, B, s, off)
        return out
    other = nl.ndarray((B, 3), dtype=nl.float32, buffer=nl.sbuf)
    nisa.sendrecv(src=mine, dst=other, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
    _finish(mine, other, out, B, s, off)
    return out


def _chunk_reduce(lg, wd, j, first_id, cmax, cidx, csum, B):
    """Column j of cmax / cidx / csum [B, n]: this chunk's max, the id of its first column holding it (first_id + its
    index) and its sum of exp(logit - chunk max)."""
    top8 = nl.ndarray((B, 8), dtype=lg.dtype, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=lg)
    idx8 = nl.ndarray((B, 8), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.nc_find_index8(dst=idx8, data=lg, vals=top8)
    nisa.tensor_copy(dst=cmax[0:B, j:j + 1], src=top8[0:B, 0:1], engine=nisa.engine.vector)
    nisa.tensor_copy(dst=cidx[0:B, j:j + 1], src=idx8[0:B, 0:1], engine=nisa.engine.vector)
    if first_id:
        nisa.tensor_scalar(dst=cidx[0:B, j:j + 1], data=cidx[0:B, j:j + 1], op0=nl.add, operand0=float(first_id))
    nmx = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nmx, data=cmax[0:B, j:j + 1], op0=nl.multiply, operand0=-1.0)
    ex = nl.ndarray((B, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=ex[0:B, 0:wd], op=nl.exp, data=lg, bias=nmx, reduce_op=nl.add,
                           reduce_res=csum[0:B, j:j + 1])


def _combine_chunks(cmax, cidx, csum, n, B):
    """(max, id, sum of exp(logit - max)) [B, 3] of this core from its n chunks': the maximum, the smallest id among the
    chunks holding it (chunk ids increase, so the core's first index), sum_j csum_j * exp(cmax_j - max)."""
    mine = nl.ndarray((B, 3), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mine[0:B, 0:1], op=nl.maximum, data=cmax[0:B, 0:n], axis=1)
    eq = nl.ndarray((B, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq, data=cmax[0:B, 0:n], op0=nl.equal, operand0=mine[0:B, 0:1])
    # a chunk without the maximum takes a big id: id + (1 - eq) * 2**24
    big = nl.ndarray((B, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=big, data=eq, op0=nl.multiply, operand0=-16777216.0, op1=nl.add, operand1=16777216.0)
    nisa.tensor_tensor(dst=big, data1=big, data2=cidx[0:B, 0:n], op=nl.add)
    nisa.tensor_reduce(dst=mine[0:B, 1:2], op=nl.minimum, data=big, axis=1)
    nmx = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nmx, data=mine[0:B, 0:1], op0=nl.multiply, operand0=-1.0)
    sc = nl.ndarray((B, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=sc, op=nl.exp, data=cmax[0:B, 0:n], bias=nmx)
    nisa.tensor_tensor(dst=sc, data1=sc, data2=csum[0:B, 0:n], op=nl.multiply)
    nisa.tensor_reduce(dst=mine[0:B, 2:3], op=nl.add, data=sc, axis=1)
    return mine


def _whole_reduce(logits, B, Vm, v0):
    """This core's (max, first index of it + v0, sum of exp(logit - max)) [B, 3] over all its logits."""
    top8 = nl.ndarray((B, 8), dtype=logits.dtype, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=logits)
    idx8 = nl.ndarray((B, 8), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.nc_find_index8(dst=idx8, data=logits, vals=top8)
    mine = nl.ndarray((B, 3), dtype=nl.float32, buffer=nl.sbuf)  # max, index in the rank's shard, sum of exp
    nisa.tensor_copy(dst=mine[0:B, 0:1], src=top8[0:B, 0:1], engine=nisa.engine.vector)
    nisa.tensor_copy(dst=mine[0:B, 1:2], src=idx8[0:B, 0:1], engine=nisa.engine.vector)
    if v0:
        nisa.tensor_scalar(dst=mine[0:B, 1:2], data=mine[0:B, 1:2], op0=nl.add, operand0=float(v0))
    nmx = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nmx, data=mine[0:B, 0:1], op0=nl.multiply, operand0=-1.0)
    ex = nl.ndarray((B, Vm), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=ex, op=nl.exp, data=logits, bias=nmx, reduce_op=nl.add, reduce_res=mine[0:B, 2:3])
    return mine


def _finish(mine, other, out, B, s, off=None):
    """Combine this core's (max, index, sum of exp) with the other core's and store (max, index, logsumexp)."""
    res = nl.ndarray((B, 3), dtype=nl.float32, buffer=nl.sbuf)
    if other is None:
        nisa.tensor_copy(dst=res[0:B, 0:2], src=mine[0:B, 0:2], engine=nisa.engine.vector)
        nisa.activation(dst=res[0:B, 2:3], op=nl.log, data=mine[0:B, 2:3])
        nisa.tensor_tensor(dst=res[0:B, 2:3], data1=res[0:B, 2:3], data2=mine[0:B, 0:1], op=nl.add)
    else:
        lo, hi = (mine, other) if s == 0 else (other, mine)  # lo holds the lower ids
        m = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=m, data1=lo[0:B, 0:1], data2=hi[0:B, 0:1], op=nl.maximum)
        # hi wins only when strictly greater: index = lo + (hi > lo) * (hi_index - lo_index)
        gt = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gt, data1=hi[0:B, 0:1], data2=lo[0:B, 0:1], op=nl.greater)
        d = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=d, data1=hi[0:B, 1:2], data2=lo[0:B, 1:2], op=nl.subtract)
        nisa.tensor_tensor(dst=d, data1=d, data2=gt, op=nl.multiply)
        nisa.tensor_tensor(dst=res[0:B, 1:2], data1=lo[0:B, 1:2], data2=d, op=nl.add)
        nisa.tensor_copy(dst=res[0:B, 0:1], src=m, engine=nisa.engine.vector)
        # logsumexp = m + log(sum_lo * exp(max_lo - m) + sum_hi * exp(max_hi - m))
        nm = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nm, data=m, op0=nl.multiply, operand0=-1.0)
        e = nl.ndarray((B, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=e[0:B, 0:1], op=nl.exp, data=lo[0:B, 0:1], bias=nm)
        nisa.activation(dst=e[0:B, 1:2], op=nl.exp, data=hi[0:B, 0:1], bias=nm)
        nisa.tensor_tensor(dst=e[0:B, 0:1], data1=e[0:B, 0:1], data2=lo[0:B, 2:3], op=nl.multiply)
        nisa.tensor_tensor(dst=e[0:B, 1:2], data1=e[0:B, 1:2], data2=hi[0:B, 2:3], op=nl.multiply)
        tot = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tot, data1=e[0:B, 0:1], data2=e[0:B, 1:2], op=nl.add)
        nisa.activation(dst=res[0:B, 2:3], op=nl.log, data=tot)
        nisa.tensor_tensor(dst=res[0:B, 2:3], data1=res[0:B, 2:3], data2=m, op=nl.add)
    if off is not None:
        nisa.tensor_tensor(dst=res[0:B, 1:2], data1=res[0:B, 1:2], data2=off, op=nl.add)
    if s == 0:
        nisa.dma_copy(dst=out, src=res, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


@nki.jit
def greedy_pick(gathered, last_id):
    """gathered [world, B * 3] fp32: every rank's (max logit, its global token id, logsumexp) for each row ->
    token ids [B] int32 and their logprobs [B] fp32: sampling.greedy_sharded_logits' pick (the largest maximum, the
    smallest id holding it, a row without a maximum takes last_id; logprob = maximum - logsumexp over the ranks)."""
    W, B3 = gathered.shape
    B = B3 // 3
    _, nc, s = get_verified_program_sharding_info("greedy_pick", (0, 1))
    # each column of the payload as [B, W] (row b on partition b), loaded on the two hardware queues
    src = gathered.reshape((W, B, 3))
    cols = []
    for c, eng in ((0, nisa.engine.sync), (1, nisa.engine.scalar), (2, nisa.engine.sync)):
        t = nl.ndarray((B, W, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=src[0:W, 0:B, c:c + 1].permute((1, 0, 2)), dge_mode=nisa.dge_mode.hwdge, engine=eng)
        cols.append(t.reshape((B, W)))
    vals, ids, lses = cols
    best = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=best, op=nl.maximum, data=vals, axis=1)
    eq = nl.ndarray((B, W), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq, data=vals, op0=nl.equal, operand0=best)
    # ids where the maximum is, last_id elsewhere: last_id + eq * (id - last_id), exact for ids below 2**24
    m = nl.ndarray((B, W), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m, data=ids, op0=nl.subtract, operand0=float(last_id))
    nisa.tensor_tensor(dst=m, data1=m, data2=eq, op=nl.multiply)
    nisa.tensor_scalar(dst=m, data=m, op0=nl.add, operand0=float(last_id))
    tokf = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=tokf, op=nl.minimum, data=m, axis=1)
    # logsumexp over the ranks, shifted by their largest
    lmx = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=lmx, op=nl.maximum, data=lses, axis=1)
    nlmx = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nlmx, data=lmx, op0=nl.multiply, operand0=-1.0)
    ex = nl.ndarray((B, W), dtype=nl.float32, buffer=nl.sbuf)
    tot = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=ex, op=nl.exp, data=lses, bias=nlmx, reduce_op=nl.add, reduce_res=tot)
    lp = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=lp, op=nl.log, data=tot)
    nisa.tensor_tensor(dst=lp, data1=lp, data2=lmx, op=nl.add)
    nisa.tensor_tensor(dst=lp, data1=best, data2=lp, op=nl.subtract)
    tok = nl.ndarray((B, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tok, src=tokf, engine=nisa.engine.vector)
    tok_out = nl.ndarray((B,), dtype=nl.int32, buffer=nl.shared_hbm)
    lp_out = nl.ndarray((B,), dtype=nl.float32, buffer=nl.shared_hbm)
    if s == 0:
        nisa.dma_copy(dst=tok_out.reshape((B, 1)), src=tok, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        nisa.dma_copy(dst=lp_out.reshape((B, 1)), src=lp, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    return tok_out, lp_out
