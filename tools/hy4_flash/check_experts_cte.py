#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check of Hy4-Flash's prefill routed experts (models/hy_v4_flash/experts_cte.py, kernels/moe_cte_fp8w.py) against
nkilib's hybrid I-sharded moe_cte, which copies the FP8 weight tiles to bf16 before its matmuls, on one rank's
shapes at EP32 (16 local experts in the 1536-wide latent, I 1536) with seeded random weights and a random top-16 of
512 routing; with the device time a call of each.

    NEURON_RT_VISIBLE_CORES=0 python3 tools/hy4_flash/check_experts_cte.py [--tokens 2048]"""

import argparse
import os
import sys
import time

L, I, E, EA, TOP_K, LIMIT = 1536, 1536, 16, 512, 16, 10.0  # noqa: E741


def make_inputs(tokens: int, seed: int = 0):
    import torch

    from sglang_neuron.models.hy_v4_flash.fp8 import FP8

    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(tokens, L, generator=g) * 0.5).to(torch.bfloat16)
    gate_up = (torch.randn(E, L, 2, I, generator=g) * 0.05).clamp(-1, 1).to(FP8)
    down = (torch.randn(E, I, L, generator=g) * 0.05).clamp(-1, 1).to(FP8)
    gate_up_scale = 0.5 + torch.rand(E, 2, I, generator=g)
    down_scale = 0.5 + torch.rand(E, L, generator=g)
    # a random top-16 of 512 a token; this rank holds experts 0 .. 15 (about half a local expert a token)
    scores = torch.rand(tokens, EA, generator=g)
    top = scores.topk(TOP_K, dim=1).indices
    aff = torch.zeros(tokens, EA).scatter_(1, top, torch.rand(tokens, TOP_K, generator=g))
    affinities = aff[:, :E].contiguous()
    real = torch.ones(tokens, dtype=torch.bool)
    return x, gate_up, down, gate_up_scale, down_scale, affinities, real


def _time(fn, args, n=10):
    o = fn(*args)
    o.cpu()
    t0 = time.time()
    for _ in range(n):
        o = fn(*args)
    o.cpu()
    return (time.time() - t0) / n * 1e3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, default=2048)
    args = parser.parse_args()
    os.environ["UNSAFE_FP8FNCAST"] = "1"
    from sglang_neuron.process_init import init_stack

    init_stack()
    import nki
    import nki.language as nl
    import torch
    import torch.nn.functional as F
    from nkilib.core.moe.moe_cte.moe_cte import (ActFnType, ExpertAffinityScaleMode, MoECTEImplementation,
                                                 MoECTESpec, ShardOnBlockConfig, ShardOnIConfig, SkipMode)
    from nkilib.core.moe.moe_cte.moe_cte import moe_cte as nki_moe_cte

    from sglang_neuron.backend import stack
    from sglang_neuron.backend.stack import wrap_nki
    from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS
    from sglang_neuron.models.hy_v4_flash.experts_cte import BLOCK_SIZE, prefill_experts
    from sglang_neuron.models.hy_v4_flash.launch import FP8_FN_AS_E4M3
    from sglang_neuron.ops.moe.moe_blockwise import build_blockwise_mapping
    from sglang_neuron.utils.hardware_config import get_logical_nc_config

    @nki.jit(mode="trace")
    def hybrid(hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight, token_position_to_id,
               block_to_expert, conditions, gate_up_proj_scale, down_proj_scale, num_static_block, limit):
        spec = MoECTESpec(implementation=MoECTEImplementation.shard_on_i_hybrid, shard_on_block=ShardOnBlockConfig(),
                          shard_on_I=ShardOnIConfig(num_static_block=num_static_block))
        return nki_moe_cte(
            hidden_states=hidden_states, expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=gate_up_proj_weight, down_proj_weight=down_proj_weight,
            token_position_to_id=token_position_to_id, block_to_expert=block_to_expert, block_size=BLOCK_SIZE,
            spec=spec, conditions=conditions, gate_up_proj_scale=gate_up_proj_scale, down_proj_scale=down_proj_scale,
            activation_function=ActFnType.SiLU, skip_dma=SkipMode(skip_token=True, skip_weight=False),
            compute_dtype=nl.bfloat16, is_tensor_update_accumulating=True,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE, gate_clamp_upper_limit=limit,
            gate_clamp_lower_limit=None, up_clamp_upper_limit=limit, up_clamp_lower_limit=-limit)

    def reference(x, gate_up, down, gate_up_scale, down_scale, affinities, real):
        tpi, b2e, cond = build_blockwise_mapping(affinities, num_local_experts=E, num_experts_per_token=TOP_K,
                                                 block_size=BLOCK_SIZE, moe_group=None, tp_degree=1,
                                                 padding_mask=real)
        b2e = torch.clamp(b2e, max=E - 1)
        cond = F.pad(cond, (0, 2))
        out = wrap_nki(hybrid)[get_logical_nc_config()](
            x, affinities.to(x.dtype).reshape(-1, 1), gate_up, down, tpi, b2e.reshape(-1, 1), cond,
            gate_up_scale.float().reshape(E, 1, 2 * I), down_scale.float().reshape(E, 1, L), num_static_block=E,
            limit=LIMIT)
        return (out[:, 0] if out.dim() == 3 else out)[:x.shape[0]]

    def new(x, gate_up, down, gate_up_scale, down_scale, affinities, real):
        return prefill_experts(x, gate_up, down, gate_up_scale, down_scale, affinities, TOP_K, real, LIMIT)

    prefix = "--internal-hlo2tensorizer-options="
    args_cc = [f"{a} {FP8_FN_AS_E4M3}" if a.startswith(prefix) else a for a in COMPILER_ARGS]
    dev = [t.to(torch.device("neuron", 0)) for t in make_inputs(args.tokens)]
    with stack.compile_scope(args_cc):
        cr = torch.compile(reference, backend=stack.compile_backend_name(), fullgraph=True, dynamic=False)
        cn = torch.compile(new, backend=stack.compile_backend_name(), fullgraph=True, dynamic=False)
        want = cr(*dev).cpu().float()
        got = cn(*dev).cpu().float()
        print(f"  nkilib hybrid (bf16 weight copies): {_time(cr, dev):.3f} ms a call", flush=True)
        print(f"  moe_cte_fp8w:                       {_time(cn, dev):.3f} ms a call", flush=True)
    rel = ((got - want).norm() / want.norm().clamp(min=1e-30)).item()
    ok = rel < 1e-2 and want.norm().item() > 0
    print(f"{'PASS' if ok else 'FAIL'} tokens {args.tokens}: rel L2 {rel:.2e} against nkilib's hybrid", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
