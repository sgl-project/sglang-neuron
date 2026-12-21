# SPDX-License-Identifier: Apache-2.0
"""SGLANG_NEURON_SAMPLER_FUSED=1 (default off, topk_topp and temperature modes): the shard stage's tempered Gumbel
scores and their first maximum in one NKI kernel, instead of the XLA ops of ``sampling._tempered_scores`` and
``sampling._first_max``.

Why: in the 13-row decode profile (docs/TRAFFIC_LOOP.md, 2026-12-21) the Gumbel hash on the [rows, 9496] shard runs
as ~500 us of XLA instructions on Vector and GpSimd. It slows the LM head's copy-out (+105 us) and holds the shard
top-256 kernel back until ~150 us after the head ends. The data is ~0.5 MB a rank.

What: each core of the logical core takes half of the shard's columns (the two halves overlap by a few columns where
the shard does not split evenly; a maximum does not mind), each row's half spread over 128 // rows partitions. Per
element: the token id, the noise hash (``sampling._mix31`` twice; Vector's int32 multiply by an immediate wraps as
torch's does), u, the two ScalarE logarithms (the activation XLA's torch.log lowers to, bit for bit), and
``logit * inverse + noise`` (``logit`` for greedy rows: their inverse is 1 and their noise is scaled by 0). Each
partition takes its maximum and the first index holding it (max8 / find_index8); the row's partitions and the two
cores combine them with the smallest index among equal maxima, the rule of ``sampling._first_max``. Same values and
indices as the XLA ops, so the same draws.

The shard top-256 (rotational kernel) and everything after it are unchanged: their tie order fixes the filter's kept
set, so they stay as they are.
"""

import os

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

P = 128
LANE = 0x7FFFFFFF
MIX_C1 = 0x05EBCA6B
MIX_C2 = 0x42B2AE35
COLUMN_SALT = 0x1E3779B9


def enabled() -> frozenset:
    """The fused parts SGLANG_NEURON_SAMPLER_FUSED turns on: 1 both, else a comma list of shard (the shard's scores and
    their maximum, shard_score_max) and pool (topk_topp's filter and draw on the sorted pool, pool_filter_pick)."""
    raw = os.environ.get("SGLANG_NEURON_SAMPLER_FUSED", "0").strip().lower()
    if raw in ("", "0"):
        return frozenset()
    if raw == "1":
        return frozenset(("shard", "pool"))
    parts = frozenset(p.strip() for p in raw.split(",") if p.strip())
    if not parts <= {"shard", "pool"}:
        raise ValueError(f"SGLANG_NEURON_SAMPLER_FUSED={raw!r}: use 0, 1 or a comma list of shard, pool")
    return parts


def pool_supports(rows: int, k: int, cores: int) -> bool:
    return cores >= 1 and rows <= P and k % P == 0 and k <= 512


def layout(rows: int, width: int, cores: int):
    """(partitions a row, columns a partition, each core's first column) of the kernel: core s reads columns
    [start_s, start_s + partitions * columns), each row's window on its own partitions. The windows cover the shard
    and stay inside it (the last core's window ends at the shard's end, so it may overlap the one before it)."""
    wc = -(-width // cores)
    pr = max(1, P // rows)
    c = -(-wc // pr)
    if c < 8:  # max8 reads at least 8 elements
        pr = max(1, wc // 8)
        c = -(-wc // pr)
    starts = [min(s * wc, width - pr * c) for s in range(cores)]
    return pr, c, starts


def cores() -> int:
    """The SPMD grid of the kernels: the LNC degree the graph runs at."""
    from sglang_neuron.utils.hardware_config import get_logical_nc_config

    return get_logical_nc_config()


def supports(rows: int, width: int, cores: int) -> bool:
    if cores < 2 or rows > P:
        return False
    pr, c, starts = layout(rows, width, cores)
    return pr * c <= width and min(starts) >= 0 and c <= 16384 and rows * pr <= P


def _mix31(x, t):
    """sampling._mix31 in place on an int32 tile (t: a scratch tile of its shape)."""
    for shift, mult in ((16, MIX_C1), (13, MIX_C2)):
        nisa.tensor_scalar(dst=t, data=x, op0=nl.right_shift, operand0=shift)
        nisa.tensor_tensor(dst=x, data1=x, data2=t, op=nl.bitwise_xor)
        nisa.tensor_scalar(dst=x, data=x, op0=nl.multiply, operand0=mult, engine=nisa.engine.vector)
        nisa.tensor_scalar(dst=x, data=x, op0=nl.bitwise_and, operand0=LANE)
    nisa.tensor_scalar(dst=t, data=x, op0=nl.right_shift, operand0=16)
    nisa.tensor_tensor(dst=x, data1=x, data2=t, op=nl.bitwise_xor)


@nki.jit
def shard_score_max(logits, keys_rep, fp_rep, offs_rep):
    """logits [R, W] fp32 (this rank's masked shard), per-partition row inputs for the layout's R * pr partitions
    (partition r * pr + j: row r, window chunk j): keys_rep [R * pr, 1] int32 (the row's noise key), fp_rep
    [R * pr, 2] fp32 (inverse temperature, -1 for sampled rows else 0), offs_rep [R * pr, 2] fp32 (rank * W + j * C,
    j * C) -> [R, 2] fp32: each row's maximum of logit * inverse + Gumbel noise and the first shard index holding it."""
    R, W = logits.shape
    NP = keys_rep.shape[0]
    _, nc, s = get_verified_program_sharding_info("shard_score_max", (0, 1))
    pr, C, starts = layout(R, W, nc)
    kernel_assert(NP == R * pr and NP <= P, "keys_rep must hold rows * partitions-a-row rows")
    st = starts[s]

    lg = nl.ndarray((NP, C), dtype=nl.float32, buffer=nl.sbuf)
    engines = (nisa.engine.sync, nisa.engine.scalar)
    for r in range(R):
        nisa.dma_copy(dst=lg[r * pr:(r + 1) * pr, 0:C], src=logits.ap(pattern=[[C, pr], [1, C]], offset=r * W + st),
                      dge_mode=nisa.dge_mode.hwdge, engine=engines[r % 2])
    kr = nl.ndarray((NP, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=kr, src=keys_rep, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    fr = nl.ndarray((NP, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=fr, src=fp_rep, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    orr = nl.ndarray((NP, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=orr, src=offs_rep, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)

    # global token ids: st + c + rank * W + j * C (int32 arithmetic in fp32: exact below 2**24)
    x = nl.ndarray((NP, C), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=x, pattern=[[1, C]], offset=st)
    nisa.tensor_scalar(dst=x, data=x, op0=nl.add, operand0=orr[0:NP, 0:1])
    t = nl.ndarray((NP, C), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=x, data=x, op0=nl.bitwise_xor, operand0=COLUMN_SALT)
    _mix31(x, t)
    nisa.tensor_scalar(dst=x, data=x, op0=nl.bitwise_xor, operand0=kr[0:NP, 0:1])
    _mix31(x, t)
    nisa.tensor_scalar(dst=x, data=x, op0=nl.bitwise_and, operand0=0x7FFFFF)
    u = nl.ndarray((NP, C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=u, data=x, op0=nl.add, operand0=0.5, op1=nl.multiply, operand1=1.0 / 8388608.0)
    nisa.activation(dst=u, op=nl.log, data=u)
    nisa.activation(dst=u, op=nl.log, data=u, scale=-1.0)  # log(-log(u)) = -noise
    sc = nl.ndarray((NP, C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sc, data=lg, op0=nl.multiply, operand0=fr[0:NP, 0:1])
    nisa.scalar_tensor_tensor(dst=sc, data=u, op0=nl.multiply, operand0=fr[0:NP, 1:2], op1=nl.add, operand1=sc)

    # each partition's maximum and the first index holding it, as the shard index st + j * C + idx
    top8 = nl.ndarray((NP, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=sc)
    idx8 = nl.ndarray((NP, 8), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.nc_find_index8(dst=idx8, data=sc, vals=top8)
    pv = nl.ndarray((NP, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pv, src=top8[0:NP, 0:1], engine=nisa.engine.vector)
    pi = nl.ndarray((NP, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pi, src=idx8[0:NP, 0:1], engine=nisa.engine.vector)
    jc = nl.ndarray((NP, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=jc, src=orr[0:NP, 1:2], engine=nisa.engine.vector)
    nisa.scalar_tensor_tensor(dst=pi, data=pi, op0=nl.add, operand0=float(st), op1=nl.add, operand1=jc)

    # the row's partitions side by side: [NP, 1] -> HBM -> [R, pr]
    hv = nl.ndarray((NP,), dtype=nl.float32, buffer=nl.private_hbm)
    hi = nl.ndarray((NP,), dtype=nl.float32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=hv.ap(pattern=[[1, NP], [1, 1]], offset=0), src=pv, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    nisa.dma_copy(dst=hi.ap(pattern=[[1, NP], [1, 1]], offset=0), src=pi, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    rv = nl.ndarray((R, pr), dtype=nl.float32, buffer=nl.sbuf)
    ri = nl.ndarray((R, pr), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rv, src=hv.ap(pattern=[[pr, R], [1, pr]], offset=0), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    nisa.dma_copy(dst=ri, src=hi.ap(pattern=[[pr, R], [1, pr]], offset=0), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    mine = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.sbuf)
    _max_smallest(rv, ri, pr, mine, R)

    out = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.shared_hbm)
    if nc == 1:
        nisa.dma_copy(dst=out, src=mine)
        return out
    other = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.sendrecv(src=mine, dst=other, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
    both_v = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.sbuf)
    both_i = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=both_v[0:R, 0:1], src=mine[0:R, 0:1], engine=nisa.engine.vector)
    nisa.tensor_copy(dst=both_v[0:R, 1:2], src=other[0:R, 0:1], engine=nisa.engine.vector)
    nisa.tensor_copy(dst=both_i[0:R, 0:1], src=mine[0:R, 1:2], engine=nisa.engine.vector)
    nisa.tensor_copy(dst=both_i[0:R, 1:2], src=other[0:R, 1:2], engine=nisa.engine.vector)
    res = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.sbuf)
    _max_smallest(both_v, both_i, 2, res, R)
    if s == 0:
        nisa.dma_copy(dst=out, src=res)
    return out


def _max_smallest(vals, ids, n, dst, R):
    """dst [R, 2]: each row's maximum of vals [R, n] and the smallest of ids [R, n] (exact integers below 2**24)
    holding it."""
    nisa.tensor_reduce(dst=dst[0:R, 0:1], op=nl.maximum, data=vals[0:R, 0:n], axis=1)
    eq = nl.ndarray((R, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq, data=vals[0:R, 0:n], op0=nl.equal, operand0=dst[0:R, 0:1])
    # a column without the maximum takes a big id: id + (1 - eq) * 2**24
    big = nl.ndarray((R, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=big, data=eq, op0=nl.multiply, operand0=-16777216.0, op1=nl.add, operand1=16777216.0)
    nisa.tensor_tensor(dst=big, data1=big, data2=ids[0:R, 0:n], op=nl.add)
    nisa.tensor_reduce(dst=dst[0:R, 1:2], op=nl.minimum, data=big, axis=1)


def row_inputs(rows: int, width: int, cores: int, rank, keys, inverse, sampled):
    """The kernel's per-partition inputs from the sampler's per-row ones (torch, traced): keys [R] int32, inverse
    [R, 1] fp32, sampled [R, 1] bool, rank the rank's 0-d / [1] int tensor."""
    import torch

    pr, c, _ = layout(rows, width, cores)
    keys_rep = keys.reshape(rows, 1, 1).to(torch.int32).expand(rows, pr, 1).reshape(rows * pr, 1)
    neg = torch.where(sampled.reshape(rows, 1), -1.0, 0.0).to(torch.float32)
    fp = torch.cat([inverse.reshape(rows, 1).to(torch.float32), neg], dim=1)
    fp_rep = fp.reshape(rows, 1, 2).expand(rows, pr, 2).reshape(rows * pr, 2)
    jc = torch.arange(pr, dtype=torch.int32, device=keys.device) * c
    first = rank.reshape(-1)[:1].to(torch.int32) * width
    offs = torch.stack([jc + first, jc], dim=1).to(torch.float32)  # [pr, 2], exact integers
    offs_rep = offs.reshape(1, pr, 2).expand(rows, pr, 2).reshape(rows * pr, 2)
    return keys_rep.contiguous(), fp_rep.contiguous(), offs_rep.contiguous()


def fused_first_max(logits, rank, keys, inverse, sampled):
    """(value [R, 1] fp32, local index [R, 1] int64) of _first_max(_tempered_scores(...)[3]) by the kernel."""
    import torch

    from sglang_neuron.backend.stack import wrap_nki

    rows, width = logits.shape
    nc = cores()
    keys_rep, fp_rep, offs_rep = row_inputs(rows, width, nc, rank, keys, inverse, sampled)
    out = wrap_nki(shard_score_max)[nc](logits.contiguous(), keys_rep, fp_rep, offs_rep)
    return out[:, 0:1], out[:, 1:2].to(torch.int64)


def _noise_neg(tok_i, key, t, u):
    """u <- log(-log(uniform)) = -(Gumbel noise) of sampling.gumbel_noise for the int32 token ids in tok_i (a [R, K] tile,
    overwritten) under the rows' keys key [R, 1] int32; t: an int32 scratch tile of its shape."""
    nisa.tensor_scalar(dst=tok_i, data=tok_i, op0=nl.bitwise_xor, operand0=COLUMN_SALT)
    _mix31(tok_i, t)
    nisa.tensor_scalar(dst=tok_i, data=tok_i, op0=nl.bitwise_xor, operand0=key)
    _mix31(tok_i, t)
    nisa.tensor_scalar(dst=tok_i, data=tok_i, op0=nl.bitwise_and, operand0=0x7FFFFF)
    nisa.tensor_scalar(dst=u, data=tok_i, op0=nl.add, operand0=0.5, op1=nl.multiply, operand1=1.0 / 8388608.0)
    nisa.activation(dst=u, op=nl.log, data=u)
    nisa.activation(dst=u, op=nl.log, data=u, scale=-1.0)


@nki.jit
def pool_filter_pick(vals, tokens, params, keys, before):
    """The topk_topp filter and draw on the sorted pool, as sample_filtered_sharded_logits computes them:
    vals [R, K] fp32 (the pool's logits, descending), tokens [R, K] fp32 (their token ids), params [R, 5] fp32 (inverse
    temperature, the global tempered log-normalizer, top_k, top_p, min_p), keys [R, 1] int32 (noise keys), before
    [K, K] fp32 (1 above the diagonal) -> [R, 2] fp32: the kept token with the largest vals * inverse + noise (the
    smallest id among equal scores) and its logit.
    probs = exp(vals * inverse - lse); exclusive = probs @ before; keep = (rank < top_k) & (exclusive <= top_p) &
    (probs >= min_p * probs[:, 0])."""
    R, K = vals.shape
    _, nc, s = get_verified_program_sharding_info("pool_filter_pick", (0, 1))
    kernel_assert(K % P == 0 and K <= 512 and R <= P, "need K a multiple of 128, at most 512")
    v = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=v, src=vals, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    tk = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tk, src=tokens, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    pr = nl.ndarray((R, 5), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pr, src=params, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    ky = nl.ndarray((R, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ky, src=keys, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    nk = K // P
    bf = nl.ndarray((P, nk, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bf, src=before.reshape((nk, P, K)).permute((1, 0, 2)), dge_mode=nisa.dge_mode.hwdge,
                  engine=nisa.engine.sync)

    # probs = exp(vals * inverse - lse)
    sc = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sc, data=v, op0=nl.multiply, operand0=pr[0:R, 0:1])
    pb = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pb, data=sc, op0=nl.subtract, operand0=pr[0:R, 1:2])
    nisa.activation(dst=pb, op=nl.exp, data=pb)
    # exclusive = probs @ before: probs^T in K-tiles of 128 as the stationary operand
    pT = nl.ndarray((P, nk, R), dtype=nl.float32, buffer=nl.sbuf)
    for i in range(nk):
        tp = nl.ndarray((P, R), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=pb[0:R, i * P:(i + 1) * P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=pT[0:P, i, 0:R], src=tp, engine=nisa.engine.vector)
    ex_ps = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.psum)
    for i in range(nk):
        nisa.nc_matmul(dst=ex_ps, stationary=pT[0:P, i, 0:R], moving=bf[0:P, i, 0:K], accumulate=i > 0)
    ex = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ex, src=ex_ps, engine=nisa.engine.vector)

    # keep = (rank < top_k) & (exclusive <= top_p) & (probs >= min_p * probs[:, 0])
    keep = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    rk = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=rk, pattern=[[1, K]], offset=0)
    nisa.tensor_scalar(dst=keep, data=rk, op0=nl.less, operand0=pr[0:R, 2:3])
    nisa.tensor_scalar(dst=ex, data=ex, op0=nl.less_equal, operand0=pr[0:R, 3:4])
    nisa.tensor_tensor(dst=keep, data1=keep, data2=ex, op=nl.multiply)
    thr = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=thr, data=pr[0:R, 4:5], op0=nl.multiply, operand0=pb[0:R, 0:1])
    nisa.tensor_scalar(dst=pb, data=pb, op0=nl.greater_equal, operand0=thr)
    nisa.tensor_tensor(dst=keep, data1=keep, data2=pb, op=nl.multiply)
    kp = nl.ndarray((R, K), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kp, src=keep, engine=nisa.engine.vector)

    # score = vals * inverse + noise where kept, else -inf
    ti = nl.ndarray((R, K), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ti, src=tk, engine=nisa.engine.vector)
    t = nl.ndarray((R, K), dtype=nl.int32, buffer=nl.sbuf)
    u = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    _noise_neg(ti, ky[0:R, 0:1], t, u)
    nisa.tensor_tensor(dst=sc, data1=sc, data2=u, op=nl.subtract)
    ps = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ps, value=float("-inf"))
    nisa.tensor_copy_predicated(dst=ps, src=sc, predicate=kp)

    # the winner: the smallest token id among the best scores, and its logit
    res = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.sbuf)
    best = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=best, op=nl.maximum, data=ps, axis=1)
    eq = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq, data=ps, op0=nl.equal, operand0=best)
    big = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=big, data=eq, op0=nl.multiply, operand0=-16777216.0, op1=nl.add, operand1=16777216.0)
    nisa.tensor_tensor(dst=big, data1=big, data2=tk, op=nl.add)
    nisa.tensor_reduce(dst=res[0:R, 0:1], op=nl.minimum, data=big, axis=1)
    nisa.tensor_scalar(dst=eq, data=tk, op0=nl.equal, operand0=res[0:R, 0:1])
    eqp = nl.ndarray((R, K), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=eqp, src=eq, engine=nisa.engine.vector)
    rw = nl.ndarray((R, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=rw, value=float("-inf"))
    nisa.tensor_copy_predicated(dst=rw, src=v, predicate=eqp)
    nisa.tensor_reduce(dst=res[0:R, 1:2], op=nl.maximum, data=rw, axis=1)
    out = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.shared_hbm)
    if s == 0:
        nisa.dma_copy(dst=out, src=res)
    return out


def fused_pool_pick(vals, tokens, inverse, tempered_lse, filters, keys):
    """(pool token [R, 1] fp32, its logit [R, 1]) of the filter and draw by pool_filter_pick."""
    import torch

    from sglang_neuron.backend.stack import wrap_nki

    rows, k = vals.shape
    params = torch.cat([inverse.reshape(rows, 1), tempered_lse.reshape(rows, 1), filters.reshape(rows, 3)],
                       dim=1).to(torch.float32)
    before = torch.ones(k, k, dtype=torch.float32, device=vals.device).triu(1)
    out = wrap_nki(pool_filter_pick)[cores()](vals.contiguous().float(), tokens.contiguous().float(), params,
                                             keys.reshape(rows, 1).to(torch.int32), before)
    return out[:, 0:1], out[:, 1:2]
