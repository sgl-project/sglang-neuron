# SPDX-License-Identifier: Apache-2.0
"""Hy4-Flash's prefill routed experts: nkilib's moe_cte in its hybrid I-sharded form (shard_on_i_hybrid).

At EP32 a rank holds 16 of the 512 experts and a token picks 16, so a static block layout must make room for every
token on every local expert: as many blocks as running all of them densely. The routing fills about 1/32 of that, and
the hybrid kernel runs ``num_static_block`` blocks and walks the rest at run time, skipping each one ``conditions``
marks empty. Its blocks are 256 tokens (the I-sharded kernels take a multiple of 256); each core takes half of the
intermediate dimension.

The FP8 experts (moe.py) go to the kernel as they are, with their per-row scales spread per channel; their SwiGLU
clamps the gate above and the up both ways at ``swiglu_limit``. They run on a copy of the hybrid kernel that feeds the
FP8 tiles to the matmul directly (kernels/moe_cte_fp8w.py, kernels/PROVENANCE.md): nkilib's copies each weight tile to
bf16 on the vector engine first."""

import torch
import torch.nn.functional as F

from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.models.hy_v4_flash.kernels.moe_cte_fp8w import moe_cte_fp8w
from sglang_neuron.ops.moe.moe_blockwise import build_blockwise_mapping
from sglang_neuron.utils.hardware_config import get_logical_nc_config

BLOCK_SIZE = 256


def prefill_experts(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, gate_up_scale: torch.Tensor,
                    down_scale: torch.Tensor, affinities: torch.Tensor, top_k: int, real: torch.Tensor,
                    limit: float) -> torch.Tensor:
    """[T, H] this rank's routed-expert output for x [T, H] over its experts (gate_up [E, H, 2, I] FP8 with scales
    [E, 2, I], down [E, I, H] FP8 with scales [E, H]); affinities [T, E] fp32, zero off a token's experts; real [T]
    the chunk's real tokens (padding rows stay out of the mapping)."""
    tokens = x.shape[0]
    experts, intermediate, hidden = down.shape
    pad = experts % 2
    token_position_to_id, block_to_expert, conditions = build_blockwise_mapping(
        F.pad(affinities, (0, pad)), num_local_experts=experts + pad, num_experts_per_token=top_k,
        block_size=BLOCK_SIZE, moe_group=None, tp_degree=1, padding_mask=real)
    block_to_expert = torch.clamp(block_to_expert, max=experts - 1)
    # the hybrid kernel reads two trailing conditions past the blocks
    conditions = F.pad(conditions, (0, 2))
    gu_scale = gate_up_scale.float().reshape(experts, 1, 2 * intermediate)
    dn_scale = down_scale.float().reshape(experts, 1, hidden)
    out = wrap_nki(moe_cte_fp8w)[get_logical_nc_config()](
        conditions, x, affinities.to(x.dtype).reshape(-1, 1), gate_up, down, token_position_to_id,
        block_to_expert.reshape(-1, 1), gu_scale, dn_scale, block_size=BLOCK_SIZE, num_static_block=experts,
        skip_token=True, limit=float(limit))
    return (out[:, 0] if out.dim() == 3 else out)[:tokens]
