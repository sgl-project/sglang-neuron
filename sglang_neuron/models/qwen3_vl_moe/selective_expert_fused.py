# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Copy of nkilib 2.33 moe_tkg/selective_expert_impl.py (SGLang DLC sdk 2.33) with one change: each selected
expert's gate and up run as one fused lhs/rhs-swap projection (fused_gate_up_swap in fused_gate_up.py).
Only used when QWEN3_VL_MOE_FUSED_GATE_UP=1, while the selective fused block is traced."""

import nki.isa as nisa
import nki.language as nl

# common utils
from nkilib.core.utils.allocator import SbufManager
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.common_types import ExpertAffinityScaleMode, GateUpDim, QuantizationType
from nkilib.core.utils.kernel_helpers import div_ceil, get_verified_program_sharding_info
from nkilib.core.utils.logging import get_logger
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast
from nkilib.core.moe.moe_tkg.mlp_parameters import (
    MLPBiasParameters,
    MLPParameters,
    MLPQuantizationParameters,
)

# MLP utils
from nkilib.core.moe.moe_tkg.mlp_tkg_constants import MLPTKGConstants
from nkilib.core.moe.moe_tkg.mlp_tkg_down_projection import process_down_projection
from nkilib.core.moe.moe_tkg.mlp_tkg_gate_up_projection import process_gate_up_projection
from nkilib.core.moe.moe_tkg.moe_tkg_utils import (
    broadcast_token_affinity,
    gather_expert_affinities,
    reshape_scale_for_mlp,
)
from nkilib.core.moe.moe_tkg.projection_utils import input_norm_load, transpose_store

import os
import sys

from sglang_neuron.models.qwen3_vl_moe.fused_gate_up import (
    fused_gate_up_load,
    noswap_down_load,
    down_psum_banks,
    fused_gate_up_swap,
    noswap_down_accumulate,
    noswap_down_store,
    batched_experts_t1,
)

# QWEN3_VL_MOE_DOWN_NOSWAP=1: the down projection with the activation stationary, experts summed in PSUM
DOWN_NOSWAP_ENV = "QWEN3_VL_MOE_DOWN_NOSWAP"
# QWEN3_VL_MOE_FUSED_GATE_UP=1: gate and up as one swap-mode projection (2I <= 128 only)
FUSED_GATE_UP_ENV = "QWEN3_VL_MOE_FUSED_GATE_UP"
# QWEN3_VL_MOE_PREFETCH_EXPERTS=1 (with both above): all K experts' weight loads issued before the expert loop
PREFETCH_ENV = "QWEN3_VL_MOE_PREFETCH_EXPERTS"
# QWEN3_VL_MOE_BATCHED_EXPERTS=1 (with both above): all K experts of a token in one pass (batched_experts_t1)
BATCHED_ENV = "QWEN3_VL_MOE_BATCHED_EXPERTS"


def _selective_expert_moe_tkg(
    params: MLPParameters,
    output: nl.NkiTensor,
) -> nl.NkiTensor:
    """
    Selective-expert Mixture of Experts (MoE) kernel for token generation (TKG).

    Processes only the top-K selected experts for each token, computing MLP projections
    for the selected experts and accumulating results weighted by expert affinities.

    Args:
        params (MLPParameters): MLPParameters containing model configuration, weights, and input tensors.
        output (nl.NkiTensor): Output tensor to store the final result.

    Returns:
        output (nl.NkiTensor): Output tensor with accumulated expert results.

    Notes:
        - Processes tokens sequentially, experts selectively based on top-K indices
        - Column tiling is disabled for this implementation
        - SBUF I/O mode is supported

    Pseudocode:
        input_sb[H0, T, H1] = normalize(hidden_tensor[T, H])
        output_temp[H0, H1_shard, T] = zeros()

        # Gather expert affinities for efficient access
        gathered_affinities = gather_expert_affinities(expert_affinities, expert_index)

        for token_idx in range(T):
            token_affinities = broadcast_token_affinity(gathered_affinities, token_idx)

            for k in range(K):  # top-K experts
                expert_idx = expert_index[token_idx, k]
                gate_w[I, H], up_w[I, H], down_w[H, I] = weights[expert_idx]

                # Gate-Up projection: act_fn(gate(x)) * up(x)
                gate_up[I0, I1, 1] = gate_up_proj(input_sb[H0, token_idx:token_idx+1, H1], gate_w, up_w)

                # Down projection
                down[H0, H1_shard] = down_proj(gate_up[I0, I1, 1], down_w)

                # Scale by affinity if POST_SCALE
                if affinity_scaling_mode == POST_SCALE:
                    down[H0, H1_shard] *= token_affinities[k]

                # Accumulate results for this token
                if k == 0:
                    output_temp[H0, H1_shard, token_idx] = down[H0, H1_shard]
                else:
                    output_temp[H0, H1_shard, token_idx] += down[H0, H1_shard]

        output[T, H] = transpose(output_temp[H0, H1_shard, T])
    """

    # Check if input is already in SBUF
    hidden_in_sbuf = params.hidden_tensor.buffer == nl.sbuf

    # TODO: Calibrate weight tile calculations and remove auto allocation workaround
    H = params.hidden_tensor.shape[-1]
    need_auto_alloc = H >= 16 * 1024 or hidden_in_sbuf
    sbm = SbufManager(0, 200 * 1024, get_logger("selective_expert_moe_tkg"), use_auto_alloc=need_auto_alloc)
    sbm.open_scope()

    io_dtype = params.hidden_tensor.dtype
    expert_index_input = params.expert_params.expert_index
    expert_affinities = params.expert_params.expert_affinities
    gate_up_weights = params.gate_proj_weights_tensor

    program_sharding_info = get_verified_program_sharding_info("moe_tkg", (0, 1))
    num_shards = program_sharding_info[1]
    shard_id = program_sharding_info[2]

    T = expert_index_input.shape[0]
    I = gate_up_weights.shape[-1]
    shard_on_T = True

    # Disable shard_on_T when:
    # 1. T == 1: Only one token, no benefit from sharding on this dimension
    # 2. H * I >= 3072 * 1536: Big config has mlp tkg tile size calculation bug (NKL-1013)
    if T == 1 or H * I >= 3072 * 1536:
        shard_on_T = False

    # For odd T, use ceiling division: core 0 gets T//2, core 1 gets T - T//2
    if shard_on_T:
        T_first_shard = T // num_shards
        T_second_shard = T - T_first_shard
        T_per_shard = T_first_shard if shard_id == 0 else T_second_shard
        T_offset = 0 if shard_id == 0 else T_first_shard
    else:
        T_per_shard = T
        T_offset = 0

    params.shard_on_h_disabled = shard_on_T
    dims = MLPTKGConstants.calculate_constants(params)

    # Load input in shape of [128(H0), T, H//128(H1)]
    if hidden_in_sbuf:
        # Input is already in SBUF
        input_sb = params.hidden_tensor
    else:
        # TODO: only load for local tokens
        input_sb = sbm.alloc_stack(
            [dims.H0, T, dims.H1_shard],
            dtype=io_dtype,
            buffer=nl.sbuf,
            name="input_sb",
        )
        input_norm_load(params.hidden_tensor, input_sb, params, dims, sbm=sbm)

    # Allocate SBUF location to accumulate output
    output_temp = sbm.alloc_stack(
        (dims.H0, dims.H1_shard, T_per_shard),
        dtype=io_dtype,
        name=f"temp_output_sbuf",
        buffer=nl.sbuf,
    )

    # Allocate SBUF locations for gate/up projection result, for each token
    gate_up_output = sbm.alloc_stack(
        (dims.I0, div_ceil(dims.I, dims.I0), dims.K),
        dtype=io_dtype,
        name=f"intermediate_state_sbuf",
        buffer=nl.sbuf,
    )

    # Allocate SBUF locations for down result
    down_output_list = []
    for expert_k_idx in range(dims.K):
        down_sb = sbm.alloc_stack((dims.H0, dims.H1_shard), dtype=io_dtype, buffer=nl.sbuf)
        down_output_list.append(down_sb)

    # Reshape gate_up weights from [E, H, 2, I] to [E, H, 2 * I]
    E, H, i_2, I = gate_up_weights.shape
    gate_up_weights = gate_up_weights.reshape((E, H, I * i_2))

    # Load expert index
    if expert_index_input.buffer == nl.sbuf:
        expert_idx = expert_index_input
    else:
        expert_idx = sbm.alloc_stack(
            (dims.T, dims.K),
            dtype=expert_index_input.dtype,
            name=f"expert_idx_sbuf",
            buffer=nl.sbuf,
        )
        nisa.dma_copy(dst=expert_idx, src=expert_index_input[0 : dims.T, 0 : dims.K])  # indices have to be in SBUF

    eager_aff = getattr(params.expert_params, "expert_affinities_eager", None)
    # moe_block_tkg passes an (unfilled) eager buffer in every selective call: use it only when kmm.py's router
    # handoff filled it with the top-k values
    use_eager = (
        eager_aff is not None
        and os.environ.get("_QWEN3_VL_MOE_EAGER_LIVE", "0") == "1"
        and os.environ.get(BATCHED_ENV, "0") == "1"
        and os.environ.get(DOWN_NOSWAP_ENV, "0") == "1"
        and os.environ.get(FUSED_GATE_UP_ENV, "0") == "1"
        and T == 1
    )
    print(f"KMM selective trace: eager_affinities={int(use_eager)}", file=sys.stderr, flush=True)
    if os.environ.get("_QWEN3_VL_MOE_EAGER_LIVE", "0") == "1" and not use_eager:
        kernel_assert(False, "eager affinities need the batched experts at T = 1")

    expert_affinities_sb = None if use_eager else sbm.alloc_stack(
        (dims._pmax, dims.E),
        dtype=expert_affinities.dtype,
        name=f"expert_affinities_sb",
        buffer=nl.sbuf,
    )
    # Load expert affinity
    if use_eager:
        pass
    elif expert_affinities.buffer == nl.sbuf:
        nisa.memset(expert_affinities_sb, value=0.0)
        nisa.tensor_copy(dst=expert_affinities_sb[0 : dims.T, 0 : dims.E], src=expert_affinities)
    else:
        # Prefetch expertIndices (Up to 128 tokens input)
        nisa.memset(expert_affinities_sb, value=0.0)
        nisa.dma_copy(
            dst=expert_affinities_sb[0 : dims.T, 0 : dims.E],
            src=expert_affinities[0 : dims.T, 0 : dims.E],
        )

    # Gather expert affinities using utility function
    gathered_affinities_sb = None if use_eager else gather_expert_affinities(expert_affinities_sb, expert_idx, dims, sbm)
    params.use_tkg_gate_up_proj_column_tiling = False
    params.use_tkg_down_proj_column_tiling = False

    initial_gate_proj_weights = params.gate_proj_weights_tensor
    initial_up_proj_weights = params.up_proj_weights_tensor
    initial_down_proj_weights = params.down_proj_weights_tensor

    initial_mlp_bias_params = params.bias_params
    initial_gate_proj_bias = initial_mlp_bias_params.gate_proj_bias_tensor
    initial_up_proj_bias = initial_mlp_bias_params.up_proj_bias_tensor
    initial_down_proj_bias = initial_mlp_bias_params.down_proj_bias_tensor

    initial_mlp_quant_params = params.quant_params

    memory_safe_degree = 2
    if shard_on_T:
        memory_safe_degree = 2 if dims.H * dims.I < 3072 * 1024 else 1

    # convert dims.T to 1 to compute output by each token
    dims.T = 1

    for local_token_idx in range(T_per_shard):
        global_token_idx = local_token_idx + T_offset
        sbm.set_name_prefix(f"T{global_token_idx}_")
        # Load Expert Affinities per Token using utility function
        if use_eager:
            expert_affinity_sb = eager_aff  # [1, K]: batched_experts_t1 reads row 0 only
        else:
            expert_affinity_sb = sbm.alloc_stack(
                (dims._pmax, dims.K),
                dtype=expert_affinities.dtype,
                buffer=nl.sbuf,
                name=f"expert_affinity_sb",
            )
            broadcast_token_affinity(expert_affinity_sb, gathered_affinities_sb, global_token_idx, dims, sbm)

        noswap_down = os.environ.get(DOWN_NOSWAP_ENV, "0") == "1"
        fused_gate_up = os.environ.get(FUSED_GATE_UP_ENV, "0") == "1"
        if noswap_down:
            kernel_assert(
                params.expert_params.expert_affinities_scaling_mode == ExpertAffinityScaleMode.POST_SCALE,
                "noswap down folds the POST_SCALE affinity into the activation",
            )
            down_acc = down_psum_banks(dims, sbm, f"T{global_token_idx}_fdn_acc")

        batched = os.environ.get(BATCHED_ENV, "0") == "1" and noswap_down and fused_gate_up
        print(f"KMM selective trace: fused={int(fused_gate_up)} noswap={int(noswap_down)} "
              f"prefetch={int(os.environ.get(PREFETCH_ENV, '0') == '1')} batched={int(batched)}", file=sys.stderr, flush=True)
        if batched:
            batched_experts_t1(
                hidden=input_sb.slice(dim=1, start=global_token_idx, end=global_token_idx + 1),
                expert_idx=expert_idx,
                token_idx=global_token_idx,
                gate_up_all=initial_gate_proj_weights,
                down_all=initial_down_proj_weights,
                affinity=expert_affinity_sb,
                acc=down_acc,
                params=params,
                dims=dims,
                sbm=sbm,
            )
        prefetch = os.environ.get(PREFETCH_ENV, "0") == "1" and noswap_down and fused_gate_up and not batched
        pre_gu, pre_dn = [None] * dims.K, [None] * dims.K
        if prefetch:
            # every routed expert's gate/up and down slices in flight at once: the expert loop then waits on bytes,
            # not on one DMA's latency per expert
            for k in range(dims.K):
                off_k = expert_idx.ap(pattern=[[dims.K, 1], [1, 1]], offset=global_token_idx * dims.K + k)
                pre_gu[k] = fused_gate_up_load(
                    initial_gate_proj_weights.select(dim=0, index=off_k), dims, sbm, name=f"pre_gu_{k}"
                )
                pre_dn[k] = noswap_down_load(
                    initial_down_proj_weights.select(dim=0, index=off_k), dims.I, dims, sbm, name=f"pre_dn_{k}"
                )

        sbm.open_scope(interleave_degree=memory_safe_degree)
        for expert_k_idx in range(0 if batched else dims.K):
            sbm.set_name_prefix(f"T{global_token_idx}_K{expert_k_idx}_")
            # Gate Up projection

            # Change back to scalar_offset=expert_idx[global_token_idx, expert_k_idx], after NKI-333 is fixed
            expert_id_scalar_offset = expert_idx.ap(
                pattern=[[dims.K, 1], [1, 1]], offset=global_token_idx * dims.K + expert_k_idx
            )
            params.gate_proj_weights_tensor = initial_gate_proj_weights.select(
                dim=0, index=expert_id_scalar_offset
            ).select(dim=1, index=GateUpDim.GATE.value)

            params.up_proj_weights_tensor = initial_up_proj_weights.select(dim=0, index=expert_id_scalar_offset).select(
                dim=1, index=GateUpDim.UP.value
            )

            params.down_proj_weights_tensor = initial_down_proj_weights.select(dim=0, index=expert_id_scalar_offset)

            gate_proj_bias_tensor = None
            up_proj_bias_tensor = None
            down_proj_bias_tensor = None
            if initial_gate_proj_bias is not None:
                gate_proj_bias_tensor = initial_gate_proj_bias.select(dim=0, index=expert_id_scalar_offset).select(
                    dim=0, index=GateUpDim.GATE.value
                )

            if initial_up_proj_bias is not None:
                up_proj_bias_tensor = initial_up_proj_bias.select(dim=0, index=expert_id_scalar_offset).select(
                    dim=0, index=GateUpDim.UP.value
                )

            if initial_down_proj_bias is not None:
                down_proj_bias_tensor = initial_down_proj_bias.select(dim=0, index=expert_id_scalar_offset)

            params.bias_params = MLPBiasParameters(
                gate_proj_bias_tensor=gate_proj_bias_tensor,
                up_proj_bias_tensor=up_proj_bias_tensor,
                down_proj_bias_tensor=down_proj_bias_tensor,
            )

            params.quant_params = _select_quant_scales(
                initial_mlp_quant_params,
                expert_id_scalar_offset,
            )

            # For STATIC: pre-load scalar weight scales to SBUF with on-chip broadcast.
            if initial_mlp_quant_params.quantization_type == QuantizationType.STATIC:
                """
                The MLP projection expects (128, 1) scales, but MOE per-expert
                selection produces a broadcast NkiTensor over a scalar that DMA
                can't handle. Load to partition 0 and broadcast on-chip instead.
                """
                gate_w_dequant_sb = nl.ndarray((dims._pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
                up_w_dequant_sb = nl.ndarray((dims._pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
                down_w_dequant_sb = nl.ndarray((dims._pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=gate_w_dequant_sb[0:1, 0:1],
                    src=params.quant_params.gate_w_scale.slice(dim=0, start=0, end=1),
                )
                stream_shuffle_broadcast(gate_w_dequant_sb, gate_w_dequant_sb)
                nisa.dma_copy(
                    dst=up_w_dequant_sb[0:1, 0:1],
                    src=params.quant_params.up_w_scale.slice(dim=0, start=0, end=1),
                )
                stream_shuffle_broadcast(up_w_dequant_sb, up_w_dequant_sb)
                nisa.dma_copy(
                    dst=down_w_dequant_sb[0:1, 0:1],
                    src=params.quant_params.down_w_scale.slice(dim=0, start=0, end=1),
                )
                stream_shuffle_broadcast(down_w_dequant_sb, down_w_dequant_sb)
                params.quant_params = MLPQuantizationParameters(
                    quantization_type=QuantizationType.STATIC,
                    gate_w_scale=gate_w_dequant_sb,
                    up_w_scale=up_w_dequant_sb,
                    down_w_scale=down_w_dequant_sb,
                    gate_up_in_scale=None,
                    down_in_scale=None,
                    clipping_bound=params.quant_params.clipping_bound,
                )

            expert_affinity_view = expert_affinity_sb.slice(dim=1, start=expert_k_idx, end=expert_k_idx + 1)
            if fused_gate_up:
                gate_tile_info = fused_gate_up_swap(
                    hidden=input_sb.slice(dim=1, start=global_token_idx, end=global_token_idx + 1),
                    output=gate_up_output.slice(dim=2, start=expert_k_idx, end=expert_k_idx + 1),
                    gate_up_w=initial_gate_proj_weights.select(dim=0, index=expert_id_scalar_offset),
                    params=params,
                    dims=dims,
                    sbm=sbm,
                    affinity=expert_affinity_view if noswap_down else None,
                    w_sb=pre_gu[expert_k_idx],
                )
            else:
                gate_tile_info = process_gate_up_projection(
                    hidden=input_sb.slice(dim=1, start=global_token_idx, end=global_token_idx + 1),
                    output=gate_up_output.slice(dim=2, start=expert_k_idx, end=expert_k_idx + 1),
                    params=params,
                    dims=dims,
                    sbm=sbm,
                    share_memory_scope=True,
                )
                if noswap_down:
                    # the swap path writes silu(gate) * up as bf16: apply this expert's routing weight in place
                    act_v = gate_up_output.slice(dim=0, start=0, end=dims.I).select(dim=1, index=0).slice(
                        dim=1, start=expert_k_idx, end=expert_k_idx + 1
                    )
                    nisa.tensor_scalar(
                        dst=act_v,
                        data=act_v,
                        op0=nl.multiply,
                        operand0=expert_affinity_view.slice(dim=0, start=0, end=dims.I),
                    )

            if noswap_down:
                noswap_down_accumulate(
                    act=gate_up_output.slice(dim=0, start=0, end=dims.I)
                    .select(dim=1, index=0)
                    .slice(dim=1, start=expert_k_idx, end=expert_k_idx + 1),
                    down_w=params.down_proj_weights_tensor,
                    acc=down_acc,
                    dims=dims,
                    sbm=sbm,
                    w_sb=pre_dn[expert_k_idx],
                )
            else:

                # Down projection
                down_sb = down_output_list[expert_k_idx]
                process_down_projection(
                    hidden=gate_up_output.slice(dim=2, start=expert_k_idx, end=expert_k_idx + 1),
                    output=down_sb,
                    params=params,
                    dims=dims,
                    gate_tile_info=gate_tile_info,
                    sbm=sbm,
                )

                if params.expert_params.expert_affinities_scaling_mode == ExpertAffinityScaleMode.POST_SCALE:
                    # Apply affinity and accumulate to SB
                    nisa.tensor_scalar(
                        dst=down_sb,
                        data=down_sb,
                        op0=nl.multiply,
                        operand0=expert_affinity_sb[:, expert_k_idx],
                    )
                if expert_k_idx == 0:
                    nisa.tensor_copy(dst=output_temp[0 : dims.H0, 0 : dims.H1_shard, local_token_idx], src=down_sb)
                else:
                    nisa.tensor_tensor(
                        dst=output_temp[0 : dims.H0, 0 : dims.H1_shard, local_token_idx],
                        data1=output_temp[0 : dims.H0, 0 : dims.H1_shard, local_token_idx],
                        data2=down_sb,
                        op=nl.add,
                    )

            sbm.increment_section()
        sbm.close_scope()
        if noswap_down:
            noswap_down_store(down_acc, output_temp[0 : dims.H0, 0 : dims.H1_shard, local_token_idx], dims, sbm)

    # Save output result
    sbm.set_name_prefix("")

    dims.T = T_per_shard

    # Store output
    output_is_sbuf = output.buffer == nl.sbuf
    if output_is_sbuf:
        # Transpose output_temp [H0, H1_shard, T_per_shard] -> [H0, T, H1_shard] for SBUF output
        for h1_idx in range(dims.H1_shard):
            nisa.tensor_copy(dst=output[:, T_offset : T_offset + T_per_shard, h1_idx], src=output_temp[:, h1_idx, :])
    elif params.transposed_out:
        # Store [H0, H1_shard, T_per_shard] to [H0, n_prgs, H1_shard_out, T]
        H1_shard_out = output.shape[2]
        if dims.H1_shard > H1_shard_out:
            # shard_on_h disabled: output_temp has full H_free, each core writes its own shard
            h1_offset = dims.shard_id * H1_shard_out
            for h1_idx in range(H1_shard_out):
                nisa.dma_copy(
                    dst=output[:, dims.shard_id, h1_idx, T_offset : T_offset + T_per_shard],
                    src=output_temp[:, h1_offset + h1_idx, :T_per_shard],
                )
        else:
            # shard_on_h enabled or H1_shard matches: direct per-h1 store
            for h1_idx in range(H1_shard_out):
                nisa.dma_copy(
                    dst=output[:, dims.shard_id, h1_idx, T_offset : T_offset + T_per_shard],
                    src=output_temp[:, h1_idx, :T_per_shard],
                )
    else:
        transpose_store(output_temp, output, dims, params.output_dtype, sbm, T_offset)

    sbm.close_scope()
    return output


def _select_quant_scales(quant_params: MLPQuantizationParameters, expert_id_offset: nl.NkiTensor):
    """
    Select and reshape quantization scales for a specific expert.

    Args:
        quant_params (MLPQuantizationParameters): Quantization parameters.
        expert_id_offset (nl.NkiTensor): Expert ID offset for selecting scales.

    Returns:
        MLPQuantizationParameters: Quantization parameters with scales for the specified expert.
    """
    gate_w_scale = None
    up_w_scale = None
    down_w_scale = None
    gate_up_in_scale = None
    down_in_scale = None

    if quant_params.gate_w_scale is not None:
        gate_w_scale = quant_params.gate_w_scale.select(dim=0, index=expert_id_offset).select(
            dim=0, index=GateUpDim.GATE.value
        )
        gate_w_scale = reshape_scale_for_mlp(gate_w_scale)

    if quant_params.up_w_scale is not None:
        up_w_scale = quant_params.up_w_scale.select(dim=0, index=expert_id_offset).select(
            dim=0, index=GateUpDim.UP.value
        )
        up_w_scale = reshape_scale_for_mlp(up_w_scale)

    if quant_params.down_w_scale is not None:
        down_w_scale = quant_params.down_w_scale.select(dim=0, index=expert_id_offset)
        down_w_scale = reshape_scale_for_mlp(down_w_scale)

    if quant_params.gate_up_in_scale is not None:
        gate_up_in_scale = quant_params.gate_up_in_scale.select(dim=0, index=expert_id_offset)
        gate_up_in_scale = reshape_scale_for_mlp(gate_up_in_scale)

    if quant_params.down_in_scale is not None:
        down_in_scale = quant_params.down_in_scale.select(dim=0, index=expert_id_offset)
        down_in_scale = reshape_scale_for_mlp(down_in_scale)

    return MLPQuantizationParameters(
        quantization_type=quant_params.quantization_type,
        gate_w_scale=gate_w_scale,
        up_w_scale=up_w_scale,
        down_w_scale=down_w_scale,
        gate_up_in_scale=gate_up_in_scale,
        down_in_scale=down_in_scale,
        clipping_bound=quant_params.clipping_bound,
    )
