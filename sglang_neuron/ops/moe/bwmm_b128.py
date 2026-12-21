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


# SGLANG_NEURON_MOE_B128_ROWS (measurement only, default 128): each 128-token block computes only its first ROWS
# rows (gather, transposes, gate/up columns, down rows, exchange, store). Correct only while no block holds more than
# ROWS tokens (a block's tokens fill its first slots); it prices a block variant of ROWS rows.
ROWS_ENV = "SGLANG_NEURON_MOE_B128_ROWS"


def rows():
    import os

    return int(os.environ.get(ROWS_ENV, "128") or "128")


def _install(mod):
    TILE_SIZE, PSUM_SIZE, div_ceil = mod.TILE_SIZE, mod.PSUM_SIZE, mod.div_ceil
    W = rows()
    assert W in (32, 64, 128), f"{ROWS_ENV}={W}: 32, 64 or 128"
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
        block_new = nl.ndarray((W, H), dtype=cfg.io_dtype, buffer=nl.sbuf)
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
                down_proj_lst.append(nl.ndarray((W, PSUM_SIZE), dtype=nl.float32, buffer=nl.psum))
            for h_j in range(num_h_tiles):
                num_h_elems = min(PSUM_SIZE, H - (H_tile_size * H_tile1024_idx + PSUM_SIZE * h_j))
                for i_i in range(GUP_N_TILES):
                    num_i_elems = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_i)
                    nisa.nc_matmul(
                        dst=down_proj_lst[h_j][0:W, 0:num_h_elems],
                        stationary=intermediate_states[i_i][0:num_i_elems, 0:W],
                        moving=dp_weights[i_i].ap(pattern=[[H_tile_size, num_i_elems], [1, num_h_elems]],
                                                  offset=PSUM_SIZE * h_j),
                    )
                col = H_tile_size * H_tile1024_idx + PSUM_SIZE * h_j
                nisa.tensor_copy(src=down_proj_lst[h_j][0:W, 0:num_h_elems], engine=nisa.scalar_engine,
                                 dst=block_new[0:W, col:col + num_h_elems])
        # the cores swap hidden halves: this core sends its partial of the other's half and receives the other's
        # partial of its own half
        result = nl.ndarray((W, half), dtype=cfg.io_dtype, buffer=nl.sbuf)
        nisa.sendrecv(src=block_new[0:W, theirs:theirs + half], dst=result[0:W, 0:half],
                      send_to_rank=(1 - shard_id), recv_from_rank=(1 - shard_id), pipe_id=0)
        nisa.tensor_tensor(data1=block_new[0:W, mine:mine + half], data2=result[0:W, 0:half],
                           op=nl.add, dst=result[0:W, 0:half])
        nisa.scalar_tensor_tensor(data=result[0:W, 0:half], op0=nl.multiply,
                                  operand0=expert_affinity[0][0:W, 0], op1=nl.add,
                                  operand1=block_old[0][0:W, mine:mine + half],
                                  dst=result[0:W, 0:half])
        return [result]

    def store(output, block_new, token_indices, dims, shard_id, skip_dma=mod.SkipMode(), token_indices_offset=0):
        if dims.B != TILE_SIZE:
            return original_store(output, block_new, token_indices, dims, shard_id, skip_dma=skip_dma,
                                  token_indices_offset=token_indices_offset)
        half = dims.H // 2
        token_mapping = nl.ndarray((W, 1), dtype=token_indices.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=token_mapping, src=token_indices[0:W, token_indices_offset:token_indices_offset + 1])
        nisa.dma_copy(
            dst=output.ap(pattern=[[dims.H, W], [1, half]], offset=shard_id * half,
                          vector_offset=token_mapping, indirect_dim=0),
            src=block_new[0][0:W, 0:half],
            oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
        )

    mod.check_blockwise_mm_shard_I_kernel_compatibility = check
    if W < TILE_SIZE:
        _install_rows(mod, W)
    mod.compute_down_proj_shard_on_intermediate = down
    mod.store_block_output_shard_over_block_size = store

    # while a pipelined block's gate/up traces: the weight tiles already loaded for it (no load of its own)
    prefetched = {}
    original_gup_load = mod.load_gate_up_proj_weights_shard_intermediate

    def gup_load(gate_or_up, gate_up_proj_weight, block_expert, cfg, num_shards, shard_id, load_dst=None):
        if "gup" in prefetched:
            return prefetched["gup"]
        base = getattr(mod, "_gup_contig_loader", None) or original_gup_load
        return base(gate_or_up, gate_up_proj_weight, block_expert, cfg, num_shards, shard_id, load_dst)

    mod.load_gate_up_proj_weights_shard_intermediate = gup_load
    mod._b128_prefetched = prefetched

    import contextlib

    @contextlib.contextmanager
    def down_scope():
        # mod.nisa is the hardware-DGE proxy while hybrid_weight_hwdge is active: count this as one of its loads
        proxy = mod.nisa
        if hasattr(proxy, "active"):
            proxy.active += 1
        try:
            yield
        finally:
            if hasattr(proxy, "active"):
                proxy.active -= 1

    mod._b128_down_scope = down_scope
    mod._b128_original_gup_load = original_gup_load
    mod.hybrid_b128_pipelined = _pipelined(mod)


def _install_rows(mod, W):
    """The 128-token block's row-count-dependent steps on its first W rows only (SGLANG_NEURON_MOE_B128_ROWS)."""
    TILE_SIZE, PSUM_SIZE, div_ceil = mod.TILE_SIZE, mod.PSUM_SIZE, mod.div_ceil
    original_load_hidden = mod.load_hidden_states
    original_transpose = mod.transpose_hidden_states_allocated
    original_inter = mod.compute_intermediate_states
    original_old = mod.load_old_block

    def gather_rows(src, dst, token_indices, skip_dma):
        H = src.shape[-1]
        if skip_dma.skip_token:
            nisa.memset(dst=dst[0:W, 0:H], value=0)
        idx = nl.ndarray((W, 1), dtype=token_indices.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idx, src=token_indices[0:W, 0:1])
        nisa.dma_copy(src=src.ap([[H, W], [1, H]], offset=0, vector_offset=idx, indirect_dim=0), dst=dst[0:W, 0:H],
                      oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error)

    def load_hidden(hidden_states, block_hidden_states, token_indices, NUM_TILES, dtype, skip_dma=mod.SkipMode(),
                    token_indices_offset=0):
        if NUM_TILES != 1 or token_indices_offset:
            return original_load_hidden(hidden_states, block_hidden_states, token_indices, NUM_TILES, dtype,
                                        skip_dma, token_indices_offset)
        gather_rows(hidden_states, block_hidden_states[0], token_indices, skip_dma)

    def transpose(block_hidden_states, H, B, compute_dtype, is_quant=False):
        if B != TILE_SIZE or is_quant:
            return original_transpose(block_hidden_states, H, B, compute_dtype, is_quant)
        h_outer = div_ceil(H, PSUM_SIZE)
        h_inner = PSUM_SIZE // TILE_SIZE
        lin = div_ceil(H, TILE_SIZE)
        out = []
        for _ in range(h_outer):
            out.append([nl.ndarray((TILE_SIZE, 1, W), dtype=compute_dtype, buffer=nl.sbuf) for _ in range(h_inner)])
        identity = nl.shared_identity_matrix(TILE_SIZE, dtype=compute_dtype)
        for h_o in range(h_outer):
            for h_i in range(h_inner):
                if h_o * h_inner + h_i >= lin:
                    continue
                f = TILE_SIZE * h_i + PSUM_SIZE * h_o
                pdt = block_hidden_states[0].dtype if nisa.get_nc_version() >= nisa.nc_version.gen3 else nl.float32
                tmp = nl.ndarray((TILE_SIZE, PSUM_SIZE), dtype=pdt, buffer=nl.psum)
                nisa.nc_matmul(stationary=block_hidden_states[0][0:W, f:f + TILE_SIZE], moving=identity[0:W, 0:W],
                               dst=tmp[0:TILE_SIZE, 0:W], is_transpose=True)
                nisa.tensor_copy(src=tmp[0:TILE_SIZE, 0:W], dst=out[h_o][h_i][0:TILE_SIZE, 0, 0:W])
        return out

    def inter(*args, **kwargs):
        if kwargs.get("B") == TILE_SIZE:
            kwargs["B"] = W
        return original_inter(*args, **kwargs)

    def old_block(output, token_indices, NUM_TILES, dtype, skip_dma=mod.SkipMode(), shard_id=None,
                  token_indices_offset=0):
        if NUM_TILES != 1 or shard_id is not None or token_indices_offset:
            return original_old(output, token_indices, NUM_TILES, dtype, skip_dma, shard_id, token_indices_offset)
        t = nl.ndarray((W, output.shape[-1]), dtype=dtype, buffer=nl.sbuf)
        gather_rows(output, t, token_indices, skip_dma)
        return [t]

    mod.load_hidden_states = load_hidden
    mod.transpose_hidden_states_allocated = transpose
    mod.compute_intermediate_states = inter
    mod.load_old_block = old_block


def _pipelined(mod):
    """blockwise_mm_baseline_shard_intermediate_hybrid on 128-token blocks with the loop rotated by one block: while
    block i computes, block i + 1's token indices, expert, hidden rows (after block i's transposes free their buffer)
    and gate/up and down weights (after block i's matmuls free theirs) load, so a block starts with its inputs in place.
    The cores own disjoint hidden halves of the output (zeroed, read and written by their owner only); the barrier on
    the output after each block orders its store before the next block's read of the same rows. token_position_to_id and block_to_expert carry one extra block past the last the
    routing can fill (empty, any valid expert) for the last block's prefetch. Same sums in the same order as the
    library kernel: bit-identical."""
    TILE_SIZE, PSUM_SIZE, div_ceil = mod.TILE_SIZE, mod.PSUM_SIZE, mod.div_ceil
    prefetched = mod._b128_prefetched

    def gup_load(*args, **kwargs):
        # through the module's (possibly hardware-DGE-scoped) loader; with nothing prefetched it loads
        return mod.load_gate_up_proj_weights_shard_intermediate(*args, **kwargs)

    def own_half_rows(output, token_indices, shard_id, dtype, skip_dma, t=0):
        H = output.shape[-1]
        half = H // 2
        old = nl.ndarray((TILE_SIZE, half), dtype=dtype, buffer=nl.sbuf)
        if skip_dma.skip_token:
            nisa.memset(value=0, dst=old[0:TILE_SIZE, 0:half])
        mapping = nl.ndarray((TILE_SIZE, 1), dtype=token_indices.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=mapping, src=token_indices[0:TILE_SIZE, t:t + 1])
        nisa.dma_copy(dst=old[0:TILE_SIZE, 0:half],
                      src=output.ap(pattern=[[H, TILE_SIZE], [1, half]], offset=shard_id * half,
                                    vector_offset=mapping, indirect_dim=0),
                      oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error)
        return old

    def down_weights(down_proj_weight, block_expert, cfg, shard_id, H, bufs):
        """This core's intermediate rows of the down weights of expert ``block_expert`` into ``bufs`` [H tile][I
        tile] (the library's loader allocates new tiles whenever it is handed some, so it cannot fill persistent
        ones)."""
        with mod._b128_down_scope():
            _, I_TP, _ = down_proj_weight.shape
            I_sh = I_TP // 2
            H_tile = min(1024, H)
            for h_t in range(div_ceil(H, H_tile)):
                for i_t in range(div_ceil(I_sh, TILE_SIZE)):
                    num_p = min(TILE_SIZE, I_TP - (TILE_SIZE * i_t + I_sh * shard_id))
                    num_f = min(H_tile, H - H_tile * h_t)
                    offset = (TILE_SIZE * i_t + I_sh * shard_id) * H + H_tile * h_t
                    mod.nisa.dma_copy(
                        dst=bufs[h_t][i_t][0:num_p, 0:num_f],
                        src=down_proj_weight.ap(pattern=[[H, num_p], [1, num_f]], offset=offset,
                                                scalar_offset=block_expert),
                        oob_mode=nisa.oob_mode.error)

    def kernel(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
               token_position_to_id, block_to_expert, skip_dma, compute_dtype=nl.bfloat16, block=TILE_SIZE):
        import os
        nobar = os.environ.get("SGLANG_NEURON_MOE_B128_NOBAR", "0") == "1"
        T, H = hidden_states.shape
        B = block
        NB = B // TILE_SIZE
        mod.kernel_assert(NB in (1, 2), f"pipelined blocks of 128 or 256 tokens, got {B}")
        E, _I_TP, _ = down_proj_weight.shape
        N = token_position_to_id.shape[0] // B
        SHARD_ID = nl.program_id(axis=0)
        dims = mod.DimensionSizes(T=T, H=H, B=B, E=E, N=N, I_TP=_I_TP)
        dims.derive_all_dims()
        inps = mod.InputTensors(
            hidden_states=hidden_states, gate_up_proj_weight=gate_up_proj_weight, gate_and_up_proj_bias=None,
            down_proj_bias=None, down_proj_weight=down_proj_weight, gate_up_proj_scale=None, down_proj_scale=None,
            token_position_to_id=token_position_to_id, block_to_expert=block_to_expert,
            expert_affinities_masked=expert_affinities_masked)
        cfg = mod.Configs(
            skip_dma=skip_dma, compute_dtype=compute_dtype, scaling_mode=mod.ExpertAffinityScaleMode.POST_SCALE,
            weight_dtype=gate_up_proj_weight.dtype, io_dtype=hidden_states.dtype, is_tensor_update_accumulating=True,
            use_dynamic_while=True, linear_bias=False, activation_function=mod.ActFnType.SiLU, is_quant=False,
            fuse_gate_and_up_load=(dims.H * dims.I_TP_sharded <= mod.FUSE_GATE_WEIGHT_SIZE),
            gate_clamp_upper_limit=None, gate_clamp_lower_limit=None, up_clamp_lower_limit=None,
            up_clamp_upper_limit=None, quant_activation_mode=mod.ActivationQuantMode.NONE, quant_is_per_tensor=False,
            is_block_quant=False, accumulation_dtype=hidden_states.dtype)
        mod.check_blockwise_mm_shard_I_kernel_compatibility(dims, cfg)
        mod.kernel_assert(cfg.fuse_gate_and_up_load, "pipelined 128-token blocks: fused gate/up weight load")
        half = H // 2
        output = nl.ndarray(hidden_states.shape, dtype=hidden_states.dtype, buffer=nl.shared_hbm)
        # this core's hidden half of the output, zeroed by this core
        for tile_idx in range(div_ceil(T, TILE_SIZE)):
            rows = min(TILE_SIZE, T - tile_idx * TILE_SIZE)
            zeros = nl.ndarray((TILE_SIZE, half), dtype=output.dtype, buffer=nl.sbuf)
            nisa.memset(zeros, value=0.0)
            nisa.dma_copy(src=zeros[0:rows, 0:half],
                          dst=output.ap(pattern=[[H, rows], [1, half]], offset=tile_idx * TILE_SIZE * H + SHARD_ID * half))
        # the zeros land before any block reads its rows back
        nisa.core_barrier(output, (0, 1))

        cond_sbuf = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
        conditions_sbuf = nl.ndarray((1, conditions.shape[0]), buffer=nl.sbuf, dtype=nl.int32)
        nisa.dma_copy(dst=conditions_sbuf, src=conditions.reshape((1, conditions.shape[0])))
        nisa.tensor_reduce(dst=cond_sbuf, data=conditions_sbuf, op=nl.add, axis=1)
        unroll2 = os.environ.get("SGLANG_NEURON_MOE_B128_UNROLL2", "0") == "1"
        cond_reg = nisa.register_alloc()
        if unroll2:
            # the loop runs ceil(filled / 2) iterations of two blocks; the second runs while block_idx < filled
            # the filled blocks come first, so ceil(filled / 2) is the count of filled blocks at even positions
            L = conditions.shape[0]
            pairs = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
            nisa.tensor_reduce(dst=pairs, data=conditions_sbuf.ap(pattern=[[L, 1], [2, (L + 1) // 2]], offset=0),
                               op=nl.add, axis=1)
            nisa.register_load(cond_reg, pairs)
            second_flag = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
            second_reg = nisa.register_alloc()
        else:
            nisa.register_load(cond_reg, cond_sbuf)
        block_idx = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
        nisa.memset(block_idx, value=0)
        next_idx = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)

        # block 0's inputs, before the loop
        tok_cur = mod.load_token_indices_dynamic_block(token_position_to_id, block_idx, dims, skip_dma=skip_dma)
        exp_cur = mod.load_dynamic_block_expert(block_to_expert, block_idx)
        hid = mod.create_block_hidden_states(H, NB, compute_dtype)
        mod.load_hidden_states(hidden_states, hid, tok_cur, NB, compute_dtype, skip_dma)
        gup_bufs = gup_load(0, gate_up_proj_weight, exp_cur, cfg, 2, SHARD_ID, None)
        dn_bufs = []
        for _ in range(div_ceil(H, min(1024, H))):
            row = []
            for _ in range(dims.GUP_N_TILES):
                row.append(nl.ndarray((TILE_SIZE, min(1024, H)), dtype=down_proj_weight.dtype, buffer=nl.sbuf))
            dn_bufs.append(row)
        down_weights(down_proj_weight, exp_cur, cfg, SHARD_ID, H, dn_bufs)
        tok_next = nl.ndarray((TILE_SIZE, NB), dtype=nl.int32, buffer=nl.sbuf)
        exp_next = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

        def one_block():
            nisa.tensor_scalar(dst=next_idx, data=block_idx, op0=nl.add, operand0=1)
            t_n = mod.load_token_indices_dynamic_block(token_position_to_id, next_idx, dims, skip_dma=skip_dma)
            nisa.tensor_copy(dst=tok_next, src=t_n)
            e_n = mod.load_dynamic_block_expert(block_to_expert, next_idx)
            nisa.tensor_copy(dst=exp_next, src=e_n)
            affinity = mod.calculate_expert_affinities(expert_affinities_masked, tok_cur, exp_cur, dims.E, NB,
                                                       compute_dtype, skip_dma, cast_to_f32=False)
            old = [own_half_rows(output, tok_cur, SHARD_ID, compute_dtype, skip_dma, t) for t in range(NB)]
            hT = mod.transpose_hidden_states_allocated(hid, H, B, compute_dtype)
            # block i + 1's rows into the buffer the transposes just read
            mod.load_hidden_states(hidden_states, hid, tok_next, NB, compute_dtype, skip_dma)
            prefetched["gup"] = gup_bufs
            try:
                gu = mod.compute_gate_and_up_projections_shard_on_intermediate(
                    inps, exp_cur, hT, SHARD_ID, dims, cfg, gup_scale=None, gate_up_activations_T=None,
                    block_idx=block_idx, gate_up_hidden_scale=None, gup_block_scale=None)
            finally:
                prefetched.pop("gup", None)
            gup_load(0, gate_up_proj_weight, exp_next, cfg, 2, SHARD_ID, load_dst=gup_bufs)
            inter = mod.compute_intermediate_states(gate_and_up_proj_states=gu, B=B, I_TP=dims.I_TP_sharded,
                                                    dtype=compute_dtype, activation_function=cfg.activation_function,
                                                    expert_affinity_T_broadcasted=None, gup_scale=None,
                                                    expert_affinity_multiply_on_I=False, skip_gate_proj=False)
            # down: this core's partial over its intermediate half, every hidden column
            block_new = [nl.ndarray((TILE_SIZE, H), dtype=hidden_states.dtype, buffer=nl.sbuf) for _ in range(NB)]
            H_tile = min(1024, H)
            for h_t in range(div_ceil(H, H_tile)):
                for h_j in range(div_ceil(min(H_tile, H - H_tile * h_t), PSUM_SIZE)):
                    col = H_tile * h_t + PSUM_SIZE * h_j
                    n_h = min(PSUM_SIZE, H - col)
                    for t in range(NB):
                        acc = nl.ndarray((TILE_SIZE, PSUM_SIZE), dtype=nl.float32, buffer=nl.psum)
                        for i_i in range(dims.GUP_N_TILES):
                            n_i = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_i)
                            nisa.nc_matmul(dst=acc[0:TILE_SIZE, 0:n_h],
                                           stationary=inter[i_i][0:n_i, t * TILE_SIZE:(t + 1) * TILE_SIZE],
                                           moving=dn_bufs[h_t][i_i].ap(pattern=[[H_tile, n_i], [1, n_h]],
                                                                       offset=PSUM_SIZE * h_j))
                        nisa.tensor_copy(src=acc[0:TILE_SIZE, 0:n_h], engine=nisa.scalar_engine,
                                         dst=block_new[t][0:TILE_SIZE, col:col + n_h])
            down_weights(down_proj_weight, exp_next, cfg, SHARD_ID, H, dn_bufs)
            mine = SHARD_ID * half
            theirs = (1 - SHARD_ID) * half
            for t in range(NB):
                result = nl.ndarray((TILE_SIZE, half), dtype=hidden_states.dtype, buffer=nl.sbuf)
                nisa.sendrecv(src=block_new[t][0:TILE_SIZE, theirs:theirs + half], dst=result[0:TILE_SIZE, 0:half],
                              send_to_rank=(1 - SHARD_ID), recv_from_rank=(1 - SHARD_ID), pipe_id=0)
                nisa.tensor_tensor(data1=block_new[t][0:TILE_SIZE, mine:mine + half],
                                   data2=result[0:TILE_SIZE, 0:half], op=nl.add, dst=result[0:TILE_SIZE, 0:half])
                nisa.scalar_tensor_tensor(data=result[0:TILE_SIZE, 0:half], op0=nl.multiply,
                                          operand0=affinity[t][0:TILE_SIZE, 0], op1=nl.add,
                                          operand1=old[t][0:TILE_SIZE, 0:half], dst=result[0:TILE_SIZE, 0:half])
                mapping = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=mapping, src=tok_cur[0:TILE_SIZE, t:t + 1])
                nisa.dma_copy(dst=output.ap(pattern=[[H, TILE_SIZE], [1, half]], offset=mine, vector_offset=mapping,
                                            indirect_dim=0),
                              src=result[0:TILE_SIZE, 0:half],
                              oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error)
            nisa.tensor_copy(dst=tok_cur, src=tok_next)
            nisa.tensor_copy(dst=exp_cur, src=exp_next)
            # this block's rows land before the next block reads them back (a token's experts accumulate in order).
            # SGLANG_NEURON_MOE_B128_NOBAR=1: no barrier; each core reads and writes only its own hidden half, so the
            # order is left to the store -> read dependency on ``output`` within the core
            if not nobar:
                nisa.core_barrier(output, (0, 1))
            nisa.tensor_scalar(dst=block_idx, data=block_idx, op0=nl.add, operand0=1)

        # SGLANG_NEURON_MOE_B128_UNROLL2=1: two blocks a loop iteration, the second in a 0/1-trip loop (skipped on
        # an odd count's last iteration). The loop's back-edge drains every queue, so a block's exchange, store and
        # next-block loads overlap only work inside the same iteration
        def body(i):
            one_block()
            if unroll2:
                nisa.tensor_tensor(dst=second_flag, data1=block_idx, data2=cond_sbuf, op=nl.less)
                nisa.register_load(second_reg, second_flag)
                nl.fori_loop(0, second_reg, lambda _j: one_block())

        nl.fori_loop(0, cond_reg, body)
        return output

    return kernel


def module():
    """The private kernel module (blockwise_mm_baseline_shard_intermediate_hybrid on 128-token blocks)."""
    return _load()
