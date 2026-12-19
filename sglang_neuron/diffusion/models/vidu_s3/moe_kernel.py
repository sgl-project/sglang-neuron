# SPDX-License-Identifier: Apache-2.0
"""Vidu S3 Pro's routed experts on a NeuronCore: nkilib's moe_cte kernel in its shard_on_i_hybrid form.

A rank holds whole experts (8 of 256, top-8 routing). Their loads are far from even: one expert can take every token
of a chunk, so a fixed per-expert capacity would drop tokens, and the masked dense form runs all 8 experts over every
token. The kernel instead runs blocks of BLOCK tokens of one expert each, a static loop over the first blocks and the
hardware's dynamic loop over the rest while ``conditions`` holds 1, so a rank pays for the tokens routed to it, not
for the worst case the static shapes must allow. The token-to-block mapping is built on the device by nkilib's
find_nonzero_indices and indexed_flatten kernels (ops/moe/moe_blockwise.py).

The expert MLP is ``fc2(gelu(fc1(x)))``, not gated. nkilib computes the ungated form when ``skip_gate_proj`` is set
(the activation of the up projection, slot 1 of the [E, H, 2, I] gate/up weight), but its hybrid kernel does not pass
that flag on, its activation code has no GELU branch, and its weight load assumes the two slots; install() adds the
three, so the fc1 weight [E, H, I] goes in as a [E, H, 1, I] view, with no copy and no unused gate slot.
"""

import inspect
import os

import nki
import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_cte import bwmm_shard_on_I, moe_cte_utils
from nkilib.core.moe.moe_cte.moe_cte import (
    ActFnType,
    ExpertAffinityScaleMode,
    MoECTEImplementation,
    MoECTESpec,
    ShardOnIConfig,
    SkipMode,
    moe_cte,
)
from torch import Tensor

from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.ops.moe.moe_blockwise import _mapping_by_kernels
from sglang_neuron.utils.hardware_config import get_logical_nc_config

# tokens per block: the hybrid kernel takes multiples of 256
BLOCK = 256
# blocks of the static loop; the dynamic loop runs the rest. A static block is ~30 us cheaper on the device, but its
# weight loads are static DMAs on the call's inputs, and the blocks share one graph over 29 blocks' weights, so the
# runtime rebuilds those IO rings on every call: at 8 static blocks 0.94 -> 2.59 ms of host time a call
# (build_static_io_rings), and the backbone waits on the host (block-to-block gaps 0.007 -> 1.97 ms).
STATIC_BLOCKS = int(os.environ.get("VIDU_MOE_STATIC_BLOCKS", "1"))
# slots per row of indexed_flatten: divides BLOCK, and a token count padded to BLOCK splits into a multiple of 16 rows
_ROW = 16

_SKIP_GATE = """            if skip_gate_proj:
                if activation_function == ActFnType.SquaredReLU:"""
_SKIP_GATE_GELU = """            if skip_gate_proj:
                if activation_function == ActFnType.GELU:
                    nisa.activation(
                        op=nl.gelu,
                        data=gate_and_up_proj_states[1][b_psum_idx][i_tile_idx][0:num_tile, 0:free_size],
                        scale=1.0,
                        dst=intermediate_states_lst[i_tile_idx][0:num_tile, start_idx:end_idx],
                    )
                elif activation_function == ActFnType.SquaredReLU:"""


# the separate (unfused) gate/up weight load: the slot count from the weight's shape, and slot 1 of a one-slot weight
# is its only slot
_LOAD = (
    ("                offset = load_p_offset * (2 * _I_TP) + gate_or_up * _I_TP + I_TP_offset\n",
     "                _slots = gate_up_proj_weight.shape[2]\n"
     "                offset = load_p_offset * (_slots * _I_TP) + min(gate_or_up, _slots - 1) * _I_TP + I_TP_offset\n"),
    ("pattern=[[2 * _I_TP, num_p_elems], [_I_TP, N_WEIGHTS], [1, I_TP_per_shard]],",
     "pattern=[[_slots * _I_TP, num_p_elems], [_I_TP, N_WEIGHTS], [1, I_TP_per_shard]],"),
)


def _substitute(module, name, replacements):
    """Recompile ``module.name`` from its source with each (old, new) replacement, which must match once."""
    source = inspect.getsource(getattr(module, name))
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"nkilib {module.__name__}.{name} changed: the patched code is gone")
        source = source.replace(old, new)
    namespace = dict(vars(module))
    exec(compile(source, module.__file__, "exec"), namespace)
    return namespace[name]


def install() -> None:
    """Give nkilib's shard-on-I kernels an ungated GELU MLP: a GELU branch for the up projection when the gate
    projection is skipped, ``skip_gate_proj`` (with separate gate/up weight loads, so the gate slot is not read)
    whenever the activation is GELU, which no gated nkilib path computes, and a weight load that takes one slot."""
    if getattr(moe_cte_utils, "_vidu_gelu", False):
        return
    activation = _substitute(moe_cte_utils, "compute_intermediate_states", ((_SKIP_GATE, _SKIP_GATE_GELU),))
    moe_cte_utils.compute_intermediate_states = activation
    bwmm_shard_on_I.compute_intermediate_states = activation
    bwmm_shard_on_I.load_gate_up_proj_weights_shard_intermediate = _substitute(
        bwmm_shard_on_I, "load_gate_up_proj_weights_shard_intermediate", _LOAD)
    configs = bwmm_shard_on_I.Configs

    def gelu_configs(**kwargs):
        if kwargs.get("activation_function") == ActFnType.GELU:
            kwargs.update(skip_gate_proj=True, fuse_gate_and_up_load=False)
        return configs(**kwargs)

    bwmm_shard_on_I.Configs = gelu_configs
    moe_cte_utils._vidu_gelu = True


@nki.jit(mode="trace")
def _experts(conditions, hidden, affinities, gate_up, down, token_position_to_id, block_to_expert):
    return moe_cte(
        hidden_states=hidden,
        expert_affinities_masked=affinities,
        gate_up_proj_weight=gate_up,
        down_proj_weight=down,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        block_size=BLOCK,
        spec=MoECTESpec(implementation=MoECTEImplementation.shard_on_i_hybrid,
                        shard_on_I=ShardOnIConfig(num_static_block=STATIC_BLOCKS)),
        conditions=conditions,
        activation_function=ActFnType.GELU,
        # an empty slot (-1) skips its token's loads and stores, so the tokens and the output need no zero row
        skip_dma=SkipMode(skip_token=True),
        compute_dtype=nl.bfloat16,
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
    )


def _cumsum(t: Tensor, tile: int = 128) -> Tensor:
    """The cumulative sum over the rows of a 2-D tensor, as tile-local lower-triangular matmuls plus tile offsets."""
    t = t.float()
    rows = t.shape[0]
    tiles = (rows + tile - 1) // tile
    x = F.pad(t, (0, 0, 0, tiles * tile - rows)).reshape(tiles, tile, -1)
    within = torch.matmul(torch.tril(torch.ones(tile, tile, device=t.device)), x)
    offset = torch.tril(torch.ones(tiles, tiles, device=t.device), diagonal=-1) @ within[:, -1, :]
    return (within + offset[:, None, :]).reshape(tiles * tile, -1)[:rows]


def routed_experts(x: Tensor, affinities: Tensor, fc1: Tensor, fc2: Tensor) -> Tensor:
    """``sum_e affinities[:, e] * fc2[e](gelu(fc1[e](x)))`` over this rank's experts, [T, H] in x's dtype.

    x [T, H]; affinities [T, E_local] fp32, zero for the experts a token was not routed to; fc1 [E_local, H, I];
    fc2 [E_local, I, H]."""
    tokens, local = affinities.shape
    padded = (tokens + BLOCK - 1) // BLOCK * BLOCK
    # every route in full blocks, plus a partial block for every expert but one
    blocks = (tokens * local + BLOCK - 1) // BLOCK + local - 1
    selected = (F.pad(affinities, (0, 0, 0, padded - tokens)) != 0).to(torch.float32)
    token_position_to_id, block_to_expert = _mapping_by_kernels(
        selected, local, local, False, blocks, BLOCK, padded, padded, _ROW, None)
    used = _cumsum(torch.floor((selected.sum(0) + BLOCK - 1) / BLOCK).unsqueeze(1))[-1]
    conditions = (torch.arange(blocks + 1, device=x.device, dtype=torch.float32) < used).to(torch.int32)
    # unpadded tokens and output (empty slots stay -1 and are skipped): no [T, H] pad or slice copies, 0.25 ms a call
    weights = affinities.to(x.dtype).reshape(-1, 1)
    return wrap_nki(_experts)[get_logical_nc_config()](
        conditions, x, weights, fc1.unsqueeze(2), fc2, token_position_to_id.to(torch.int32),
        block_to_expert.to(torch.int32).reshape(-1, 1))
