#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fit MiMo-V2's prefill expert placement (models/mimo_v2/experts_placement) to measured route counts.

A prefill launched with ``SGLANG_NEURON_MIMO_ROUTE_STATS=<file>`` appends, after each prefill call, rank 0's count of
the chunk's real-token routes per expert: int32 [MoE layers, experts] a call. Under EP64 rank r holds slots
4r .. 4r+3, and the hybrid moe_cte runs a rank's experts in blocks of 256 tokens and skips the empty ones, so a layer's
MoE costs a rank about sum(ceil(count / 256)) over its experts; every rank then waits for the busiest one at the MoE
output's all-reduce. Per layer, this fits a permutation (the heaviest experts first, each to the lightest rank with a
free slot, then a swap search) on the first half of the calls, and reports the busiest rank's blocks on the second
half: the checkpoint's placement, the fitted one, and the bound max(ceil(total / ranks), the heaviest expert).

    python3 tools/mimo_v2/expert_placement.py route_stats.bin --out placement.npy

``--out`` writes int32 [layers + 1, experts] by model layer (row 0, MiMo-V2's dense layer, the identity), the file
``SGLANG_NEURON_MIMO_EXPERT_PLACEMENT`` takes. Measured on an AgentX 1M c=16 trace (1386 calls, 9.6M tokens): the
busiest rank's blocks -17.8% held out (the bound -24.4%), the prefill's back-to-back throughput +6.8%."""

import argparse

import numpy as np

BLOCK = 256


def blocks(counts: np.ndarray) -> np.ndarray:
    return np.ceil(counts / BLOCK)


def busiest(b: np.ndarray, perm: np.ndarray, ranks: int) -> np.ndarray:
    """[calls] the busiest rank's blocks with slot s holding expert perm[s]; b [calls, experts] blocks an expert."""
    return b[:, perm].reshape(b.shape[0], ranks, -1).sum(2).max(1)


def fit(b: np.ndarray, ranks: int, iters: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    experts = b.shape[1]
    per = experts // ranks
    load, held = np.zeros(ranks), [[] for _ in range(ranks)]
    for e in np.argsort(-b.mean(0)):
        r = min((r for r in range(ranks) if len(held[r]) < per), key=lambda r: load[r])
        held[r].append(e)
        load[r] += b[:, e].mean()
    perm = np.array([e for r in held for e in r])
    rank_sum = b[:, perm].reshape(b.shape[0], ranks, per).sum(2)
    best = rank_sum.max(1).sum()
    for _ in range(iters):
        i, j = rng.integers(experts, size=2)
        ri, rj = i // per, j // per
        if ri == rj:
            continue
        d = b[:, perm[j]] - b[:, perm[i]]
        rank_sum[:, ri] += d
        rank_sum[:, rj] -= d
        cost = rank_sum.max(1).sum()
        if cost <= best:
            best = cost
            perm[i], perm[j] = perm[j], perm[i]
        else:
            rank_sum[:, ri] -= d
            rank_sum[:, rj] += d
    return perm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stats", help="the SGLANG_NEURON_MIMO_ROUTE_STATS file")
    ap.add_argument("--layers", type=int, default=47, help="MoE layers (MiMo-V2.6-Flash: 47)")
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--ranks", type=int, default=64, help="the prefill's EP size")
    ap.add_argument("--iters", type=int, default=4000, help="swap-search steps a layer")
    ap.add_argument("--out", help="write the placement here (.npy)")
    args = ap.parse_args()

    raw = np.fromfile(args.stats, dtype=np.int32)
    calls = raw.size // (args.layers * args.experts)
    if calls < 2:
        raise SystemExit(f"{args.stats}: {calls} call(s) of [{args.layers}, {args.experts}]; need at least 2")
    counts = raw[:calls * args.layers * args.experts].reshape(calls, args.layers, args.experts).astype(np.float64)
    tokens = counts[:, 0].sum(1) / 8  # top-8 routing
    print(f"{calls} calls, tokens a call p50 {np.median(tokens):.0f}, total {tokens.sum():.0f}")
    half = calls // 2
    identity = np.arange(args.experts)
    perms = np.zeros((args.layers, args.experts), dtype=np.int32)
    total = {"identity": 0.0, "fitted": 0.0, "bound": 0.0}
    skew = []
    for layer in range(args.layers):
        b = blocks(counts[:, layer])
        train, test = b[:half], b[half:]
        perms[layer] = fit(train, args.ranks, args.iters)
        i_cost = busiest(test, identity, args.ranks).sum()
        bound = np.maximum(np.ceil(test.sum(1) / args.ranks), test.max(1)).sum()
        total["identity"] += i_cost
        total["fitted"] += busiest(test, perms[layer], args.ranks).sum()
        total["bound"] += bound
        skew.append((i_cost / bound, layer))
    i = total["identity"]
    print(f"held-out busiest-rank blocks: checkpoint {i:.0f}, fitted {total['fitted']:.0f} "
          f"({total['fitted'] / i - 1:+.1%}), bound {total['bound']:.0f} ({total['bound'] / i - 1:+.1%})")
    print("most skewed MoE layers (checkpoint / bound):", [(L, round(r, 2)) for r, L in sorted(skew)[-6:]])
    if args.out:
        np.save(args.out, np.vstack([np.arange(args.experts, dtype=np.int32)[None], perms]))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
