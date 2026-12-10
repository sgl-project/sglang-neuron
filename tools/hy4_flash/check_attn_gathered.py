#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check of Hy4-Flash's sparse-layer decode attention over gathered keys (models/hy_v4_flash/kernels/attn_swa.py,
attn_gathered) against the graph's ops.mla_attend, at TP32's per-rank shapes: each row's 513 chosen groups of 4 keys
(the index budget and its own group) padded to 17 tiles of 128, some keys masked, an FP8 or bf16 pool. A control with
the sinks moved must fail.

    NEURON_RT_VISIBLE_CORES=0 python3 tools/hy4_flash/check_attn_gathered.py [--rows 2 16 64] [--fp8]"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HEADS, LAT, ROPE, KD, HALF, RATIO, GROUPS, TILE = 2, 512, 64, 576, 288, 4, 513, 128
SCALE = (192 + ROPE) ** -0.5


def make_inputs(rows: int, fp8: bool, seed: int = 0):
    import torch

    g = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    slots = rows * GROUPS * RATIO + 4096
    dt = torch.float8_e4m3fn if fp8 else bf
    cache = (torch.randn(slots, KD, generator=g) * 0.7).clamp(-6, 6).to(dt)
    groups = torch.stack([torch.randperm(slots // RATIO, generator=g)[:GROUPS] for _ in range(rows)])
    allowed = torch.rand(rows, GROUPS * RATIO, generator=g) > 0.05
    q_latent = (torch.randn(rows, HEADS, LAT, generator=g) * 0.3).to(bf)
    q_rope = (torch.randn(rows, HEADS, ROPE, generator=g) * 0.3).to(bf)
    sinks = torch.randn(HEADS, generator=g)
    return cache, groups, allowed, q_latent, q_rope, sinks


def reference(cache, groups, allowed, q_latent, q_rope, sinks):
    import torch

    from sglang_neuron.models.hy_v4_flash import ops

    slots = (groups.unsqueeze(-1) * RATIO + torch.arange(RATIO)).flatten(1)
    keys = cache[slots].to(torch.bfloat16)
    return ops.mla_attend(q_latent, q_rope, keys, allowed, sinks, SCALE, LAT)


def kernel_args(cache, groups, allowed, q_latent, q_rope, sinks):
    """As attention.Attention._attend_gathered builds them."""
    import torch

    rows = groups.shape[0]
    per_tile = TILE // RATIO
    pad = -groups.shape[1] % per_tile
    groups = torch.nn.functional.pad(groups, (0, pad), value=0)
    allowed = torch.nn.functional.pad(allowed, (0, pad * RATIO), value=False)
    slots = (groups.unsqueeze(-1) * RATIO + torch.arange(RATIO)).flatten(1)
    rows_kv = cache[slots]
    qcat = torch.cat([q_latent, q_rope], dim=-1).reshape(rows, -1)
    bias = torch.where(allowed, 0.0, -1.0e30).float()
    return [qcat, rows_kv[..., :HALF].contiguous(), rows_kv[..., HALF:].contiguous(), bias.contiguous(),
            sinks.float().view(1, -1)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, nargs="+", default=[2, 16, 64])
    parser.add_argument("--fp8", action="store_true", help="an FP8 KV pool")
    args = parser.parse_args()
    import torch
    from check_attn_swa import run_device

    from sglang_neuron.models.hy_v4_flash.kernels.attn_swa import attn_gathered

    failures = []
    for rows in args.rows:
        inputs = make_inputs(rows, args.fp8)
        want = reference(*inputs).float().reshape(rows, -1)
        control = reference(*inputs[:5], inputs[5] + 8.0).float().reshape(rows, -1)
        # one output: run_device lists its rows
        got = torch.stack(run_device(kernel_args(*inputs), kernel=attn_gathered, kwargs=dict(scale=SCALE)))
        got = got.reshape(rows, -1)

        def rel(a, b):
            return ((a - b).norm() / b.norm().clamp(min=1e-30)).item()

        r, rc = rel(got, want), rel(got, control)
        ok = r < 2e-2 and rc > 3 * r
        print(f"{'PASS' if ok else 'FAIL'} rows {rows}: rel L2 {r:.2e} (sinks +8 control {rc:.2e})", flush=True)
        if not ok:
            failures.append(rows)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
