# SPDX-License-Identifier: Apache-2.0
"""nkilib's shard-on-I hybrid expert kernel (bwmm_shard_on_I.blockwise_mm_baseline_shard_intermediate_hybrid) on
128-token blocks (SGLANG_NEURON_MOE_HYBRID_B128=1, read by ops/moe/moe_cte_bf16.moe_experts_hybrid).

The library kernel takes blocks of a multiple of 256 tokens: after the down projection each of the two cores holds a
partial sum over its half of the intermediate for every token of the block, and the cores swap halves of the block's
tokens, so each core finishes and stores 128 of them. At prefill sizes an expert of a rank gets ~30-80 tokens, so a
256-token block is mostly padding, and the tensor engine streams every padding column: the gate/up and down matmuls'
moving side and the hidden-state transposes all scale with the block, not with the tokens in it (the 1024 and 2048
prefill profiles: the tensor engine busy ~85% of the expert loop, ~50 us a block).

This module runs the same kernel on 128-token blocks. The only part that needs 256 is the cores' exchange: here the
cores swap halves of the hidden dimension instead of halves of the tokens, so core c sums, scales, accumulates and
stores columns [c * H / 2, (c + 1) * H / 2) of all 128 tokens. Every other step is the library's own code (a private
copy of the library module, so the library's kernel is untouched). Each output element is the same sum in the same
order as on 256-token blocks (the two cores' partials are added in either order, which is exact; a token's experts
still accumulate in expert order), so the output is bit-identical; only the padding work goes away. Only the served
configuration is supported: bf16 weights and io, no biases, no quantization, post-scaled affinities, accumulating
output."""

import importlib.util
import sys

import nki.isa as nisa
import nki.language as nl

_NAME = "sglang_neuron.ops.moe._bwmm_shard_on_I_b128"
_SRC_MODULE = "nkilib.core.moe.moe_cte.bwmm_shard_on_I"


def _load():
    """A private copy of nkilib's bwmm_shard_on_I with the 128-token functions swapped in."""
    if _NAME in sys.modules:
        return sys.modules[_NAME]
    src = importlib.util.find_spec(_SRC_MODULE)
    spec = importlib.util.spec_from_file_location(_NAME, src.origin)
    mod = importlib.util.module_from_spec(spec)
    # its relative imports resolve against the library's package
    mod.__package__ = _SRC_MODULE.rsplit(".", 1)[0]
    spec.loader.exec_module(mod)
    sys.modules[_NAME] = mod
    _install(mod)
    return mod


def _install(mod):
    TILE_SIZE, PSUM_SIZE, div_ceil = mod.TILE_SIZE, mod.PSUM_SIZE, mod.div_ceil
    kernel_assert = mod.kernel_assert
    original_check = mod.check_blockwise_mm_shard_I_kernel_compatibility
    original_store = mod.store_block_output_shard_over_block_size
    original_down = mod.compute_down_proj_shard_on_intermediate

    def check(dims, configs):
        if dims.B != TILE_SIZE:
            return original_check(dims, configs)
        kernel_assert(dims.H % (2 * PSUM_SIZE) == 0, f"128-token blocks split H over the two cores: H={dims.H}")
        kernel_assert(dims.I_TP % (2 * TILE_SIZE) == 0, f"I_TP={dims.I_TP} must split into 128-row tiles per core")
        kernel_assert(dims.NUM_SHARDS == 2, "128-token blocks need the two cores of a logical NeuronCore")
        kernel_assert(not configs.is_quant and not configs.linear_bias, "128-token blocks: bf16, no biases")
        kernel_assert(configs.scaling_mode == mod.ExpertAffinityScaleMode.POST_SCALE
                      and not configs.expert_affinity_multiply_on_I, "128-token blocks: post-scaled affinities")
        kernel_assert(configs.is_tensor_update_accumulating, "128-token blocks: accumulating output")
        kernel_assert(configs.accumulation_dtype == configs.io_dtype, "128-token blocks: io-dtype accumulation")

    def down(intermediate_states, inps, dims, cfg, block_expert, expert_affinity, block_old, shard_id, allocate=False,
             down_scale=None, outs=None, block_idx=0, block_tile_index=0, down_hidden_scale=None):
        if dims.B != TILE_SIZE:
            return original_down(intermediate_states, inps, dims, cfg, block_expert, expert_affinity, block_old,
                                 shard_id, allocate=allocate, down_scale=down_scale, outs=outs, block_idx=block_idx,
                                 block_tile_index=block_tile_index, down_hidden_scale=down_hidden_scale)
        H = dims.H
        half = H // 2
        mine = shard_id * half
        theirs = (1 - shard_id) * half
        # this core's partial over its intermediate half, all H columns, as the library computes it
        block_new = nl.ndarray((TILE_SIZE, H), dtype=cfg.io_dtype, buffer=nl.sbuf)
        GUP_N_TILES = div_ceil(dims.I_TP_sharded, TILE_SIZE)
        H_tile_size = min(1024, H)
        h_i_upper = div_ceil(H, H_tile_size)
        dp_load_dst_lst = []
        for _ in range(GUP_N_TILES):
            dp_load_dst_lst.append(nl.ndarray((TILE_SIZE, H_tile_size), dtype=inps.down_proj_weight.dtype,
                                              buffer=nl.sbuf))
        for H_tile1024_idx in nl.sequential_range(h_i_upper):
            actual_H_tile_size = min(H_tile_size, H - H_tile_size * H_tile1024_idx)
            num_h_tiles = div_ceil(actual_H_tile_size, PSUM_SIZE)
            dp_weights = mod.load_down_proj_weight_shard_intermediate_H_tile(
                inps.down_proj_weight, block_expert, cfg, dims.NUM_SHARDS, shard_id, H_tile_size, H_tile1024_idx,
                dp_load_dst=dp_load_dst_lst)
            down_proj_lst = []
            for _ in range(num_h_tiles):
                down_proj_lst.append(nl.ndarray((TILE_SIZE, PSUM_SIZE), dtype=nl.float32, buffer=nl.psum))
            for h_j in range(num_h_tiles):
                num_h_elems = min(PSUM_SIZE, H - (H_tile_size * H_tile1024_idx + PSUM_SIZE * h_j))
                for i_i in range(GUP_N_TILES):
                    num_i_elems = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_i)
                    nisa.nc_matmul(
                        dst=down_proj_lst[h_j][0:TILE_SIZE, 0:num_h_elems],
                        stationary=intermediate_states[i_i][0:num_i_elems, 0:TILE_SIZE],
                        moving=dp_weights[i_i].ap(pattern=[[H_tile_size, num_i_elems], [1, num_h_elems]],
                                                  offset=PSUM_SIZE * h_j),
                    )
                col = H_tile_size * H_tile1024_idx + PSUM_SIZE * h_j
                nisa.tensor_copy(src=down_proj_lst[h_j][0:TILE_SIZE, 0:num_h_elems], engine=nisa.scalar_engine,
                                 dst=block_new[0:TILE_SIZE, col:col + num_h_elems])
        # the cores swap hidden halves: this core sends its partial of the other's half and receives the other's
        # partial of its own half
        result = nl.ndarray((TILE_SIZE, half), dtype=cfg.io_dtype, buffer=nl.sbuf)
        nisa.sendrecv(src=block_new[0:TILE_SIZE, theirs:theirs + half], dst=result[0:TILE_SIZE, 0:half],
                      send_to_rank=(1 - shard_id), recv_from_rank=(1 - shard_id), pipe_id=0)
        nisa.tensor_tensor(data1=block_new[0:TILE_SIZE, mine:mine + half], data2=result[0:TILE_SIZE, 0:half],
                           op=nl.add, dst=result[0:TILE_SIZE, 0:half])
        nisa.scalar_tensor_tensor(data=result[0:TILE_SIZE, 0:half], op0=nl.multiply,
                                  operand0=expert_affinity[0][0:TILE_SIZE, 0], op1=nl.add,
                                  operand1=block_old[0][0:TILE_SIZE, mine:mine + half],
                                  dst=result[0:TILE_SIZE, 0:half])
        return [result]

    def store(output, block_new, token_indices, dims, shard_id, skip_dma=mod.SkipMode(), token_indices_offset=0):
        if dims.B != TILE_SIZE:
            return original_store(output, block_new, token_indices, dims, shard_id, skip_dma=skip_dma,
                                  token_indices_offset=token_indices_offset)
        half = dims.H // 2
        token_mapping = nl.ndarray((TILE_SIZE, 1), dtype=token_indices.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=token_mapping, src=token_indices[0:TILE_SIZE, token_indices_offset:token_indices_offset + 1])
        nisa.dma_copy(
            dst=output.ap(pattern=[[dims.H, TILE_SIZE], [1, half]], offset=shard_id * half,
                          vector_offset=token_mapping, indirect_dim=0),
            src=block_new[0][0:TILE_SIZE, 0:half],
            oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
        )

    mod.check_blockwise_mm_shard_I_kernel_compatibility = check
    mod.compute_down_proj_shard_on_intermediate = down
    mod.store_block_output_shard_over_block_size = store


def module():
    """The private kernel module (blockwise_mm_baseline_shard_intermediate_hybrid on 128-token blocks)."""
    return _load()
