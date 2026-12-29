# SPDX-License-Identifier: Apache-2.0
"""NKI kernels of MAGI-2 (device only; ``models/magi2/kernels.py`` holds the torch forms and the call sites).

Module-level kernels, not closures: a kernel a traced graph calls must not close over local cells (Dynamo stores the
wrapped kernel as a constant and cannot convert closure cells)."""

from __future__ import annotations

import nki
import nki.language as nl
from nkilib.core.attention.attention_cte import attention_cte
from nkilib.core.moe.moe_cte.moe_cte import (
    ActFnType,
    ExpertAffinityScaleMode,
    MoECTEImplementation,
    MoECTESpec,
    ShardOnIConfig,
    SkipMode,
    moe_cte,
)

from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.diffusion.kernels.fgcc import allgather_matmul, matmul_reduce_scatter
from sglang_neuron.diffusion.kernels.magi2_experts import magi2_routed_experts, magi2_router, magi2_router_threshold
from sglang_neuron.diffusion.kernels.magi2_mhc import magi2_mhc_post, magi2_mhc_pre
from sglang_neuron.diffusion.models.magi2.kernels import GATE_LIMIT, MOE_BLOCK, MOE_STATIC_BLOCKS, UP_LIMIT
from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel
from sglang_neuron.utils.hardware_config import get_logical_nc_config


@nki.jit
def _attention(q, k, v, sink):
    return attention_cte(q=q, k=k, v=v, scale=1.0, causal_mask=False, sink=sink, tp_q=True, tp_k=True, tp_out=False,
                         cache_softmax=False, softmax_dtype=nl.float32, mm_out_dtype=nl.float32)


@nki.jit(mode="trace")
def _experts(conditions, hidden, affinities, gate_up, down, gate_up_bias, down_bias, token_position_to_id,
             block_to_expert):
    return moe_cte(
        hidden_states=hidden,
        expert_affinities_masked=affinities,
        gate_up_proj_weight=gate_up,
        down_proj_weight=down,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        block_size=MOE_BLOCK,
        spec=MoECTESpec(implementation=MoECTEImplementation.shard_on_i_hybrid,
                        shard_on_I=ShardOnIConfig(num_static_block=MOE_STATIC_BLOCKS)),
        conditions=conditions,
        gate_and_up_proj_bias=gate_up_bias,
        down_proj_bias=down_bias,
        activation_function=ActFnType.Swish,
        skip_dma=SkipMode(skip_token=True),
        compute_dtype=nl.bfloat16,
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        gate_clamp_upper_limit=GATE_LIMIT,
        up_clamp_lower_limit=-UP_LIMIT + 1.0,
        up_clamp_upper_limit=UP_LIMIT + 1.0,
    )


attention_launch = wrap_nki_kernel(_attention, supported_lnc=(1, 2))
experts_launch = wrap_nki(_experts)[get_logical_nc_config()]
routed_experts_launch = wrap_nki_kernel(magi2_routed_experts, supported_lnc=(1, 2))
router_threshold_launch = wrap_nki_kernel(magi2_router_threshold, supported_lnc=(1, 2))
router_launch = wrap_nki_kernel(magi2_router, supported_lnc=(1, 2))
mhc_post_launch = wrap_nki_kernel(magi2_mhc_post, supported_lnc=(1, 2))
mhc_pre_launch = wrap_nki_kernel(magi2_mhc_pre, supported_lnc=(1, 2))
# FGCC: a TP gather fused with the matmul that follows it, and a matmul with the reduce-scatter after it
gather_matmul_launch = wrap_nki_kernel(allgather_matmul, supported_lnc=(2,))
matmul_scatter_launch = wrap_nki_kernel(matmul_reduce_scatter, supported_lnc=(2,))
