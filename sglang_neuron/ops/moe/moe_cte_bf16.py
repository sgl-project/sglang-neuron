# SPDX-License-Identifier: Apache-2.0
"""The bf16 prefill experts of a sparse MoE on this rank: nkilib's moe_cte kernel (shard_on_block) runs each local
expert's MLP (SiLU, or GPT-OSS's clamped SwiGLU with biases) on blocks of the tokens routed to it, the token-to-block
mapping from build_blockwise_mapping, so an expert's weights are read once per block of its own tokens. The kernel has
no dynamic loop: it runs every block the routing could fill (every token's top-k on this rank), the ones no token
filled included, each at a full block's cost. On a CPU the torch path computes the same blocks.

moe_experts_hybrid runs the kernel library's shard-on-I hybrid kernel instead, with no static blocks: a hardware loop
over only the blocks the routing filled (the mapping puts them first and counts them in its conditions), on
HYBRID_BLOCK-token blocks, each expert's intermediate split over the two cores of the logical NeuronCore. It suits a
rank of few whole experts (expert parallelism), where most of the static kernel's blocks are empty."""

import contextlib
from typing import Optional

import nki
import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_cte.moe_cte import (
    ActFnType,
    ExpertAffinityScaleMode,
    MoECTEImplementation,
    MoECTESpec,
    ShardOnBlockConfig,
    SkipMode,
)
from nkilib.core.moe.moe_cte.moe_cte import moe_cte as _nki_moe_cte
from nkilib.core.moe.moe_cte.bwmm_shard_on_I import blockwise_mm_baseline_shard_intermediate_hybrid as _nki_hybrid
from torch import Tensor

from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.ops.moe.moe_blockwise import build_blockwise_mapping
from sglang_neuron.ops.moe.swiglu import swiglu_mlp
from sglang_neuron.utils.hardware_config import get_logical_nc_config
from sglang_neuron.utils.neuron_utils import can_run_kernel

# tokens per block: the kernel's tile of 128 rows
BLOCK_SIZE = 128
# (largest expert intermediate shard, most tokens per call) at which the kernel's SiLU form (no biases) matched the
# torch path on a NeuronCore (trn3, LNC2): I 768 up to 8192 tokens; I 1408 and 1536 up to 2048, past which (4096
# tokens) it returns NaN rows from about token 2600 on and garbage in others
VALIDATED_SHAPES = ((768, 8192), (1536, 2048))


@nki.jit(mode="trace")
def _moe_cte_bf16(hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
                  token_position_to_id, block_to_expert):
    return _nki_moe_cte(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        block_size=BLOCK_SIZE,
        spec=MoECTESpec(implementation=MoECTEImplementation.shard_on_block, shard_on_block=ShardOnBlockConfig()),
        activation_function=ActFnType.SiLU,
        # an empty slot (token -1) loads nothing; a padding block names the last local expert and holds only empty slots
        skip_dma=SkipMode(skip_token=True, skip_weight=True),
        compute_dtype=nl.bfloat16,
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
    )


def moe_experts_blockwise(hidden: Tensor, *, gate_up: Tensor, down: Tensor, affinities: Tensor, top_k: int,
                          padding_mask: Optional[Tensor] = None) -> Tensor:
    """This rank's experts on hidden [T, H]: sum over the local experts of affinity * down(silu(gate) * up), [T, H].

    gate_up is [E_local, H, 2, I] (gate at 0, up at 1), down [E_local, I, H]; affinities [T, E_local] fp32 hold each
    token's weight for the local experts it was routed to, zero elsewhere; top_k is the experts per token, which bounds
    the blocks the routing can fill. padding_mask [T] bool marks the real tokens, and the mapping leaves the other
    rows out. A prefill passes it: the hidden state of a chunk's padding row changes from run to run, so its routing
    would change the block fill, the split of the blocks over the two cores and the order of the kernel's
    accumulating writes, and so the bf16 sums of the real tokens. Without it, every row is routed."""
    tokens = hidden.shape[0]
    token_position_to_id, block_to_expert, _ = build_blockwise_mapping(
        affinities, num_local_experts=gate_up.shape[0], num_experts_per_token=top_k, block_size=BLOCK_SIZE,
        moe_group=None, tp_degree=1,
        padding_mask=(torch.ones(tokens, dtype=torch.bool, device=hidden.device) if padding_mask is None
                      else padding_mask))
    if not can_run_kernel(hidden):
        return _torch_moe_experts_blockwise(hidden, gate_up, down, affinities, token_position_to_id, block_to_expert)
    _check_validated(tokens, gate_up.shape[-1])
    out = wrap_nki(_moe_cte_bf16)[get_logical_nc_config()](
        hidden, affinities.to(hidden.dtype).reshape(-1, 1), gate_up, down, token_position_to_id,
        block_to_expert.reshape(-1, 1))
    # [T, 2, H]: the two cores' partial sums, which the kernel reduces into the first
    return out[:, 0]


# the hybrid kernel's block: it takes multiples of 256 tokens
HYBRID_BLOCK = 256


# SGLANG_NEURON_MOE_HYBRID_HWDGE=1: the hybrid kernel's expert weight loads (gate/up and down, one runtime expert
# index each) on the hardware DMA queues instead of software DGE. The one-device profile at 2048 tokens / 8 local experts
# shows 98% of its DMA packets on software DGE (GpSimd-driven) and the tensor engine 17% busy. The token gathers
# (per-row indices) stay on software DGE, which they need. Exact: the same bytes land in the same tiles.
HYBRID_HWDGE_ENV = "SGLANG_NEURON_MOE_HYBRID_HWDGE"
_WEIGHT_LOADS = ("load_gate_up_proj_weights_shard_intermediate", "load_down_proj_weight_shard_intermediate_H_tile")


class _HwdgeNisa:
    """``nisa`` with dma_copy defaulting to hardware DGE while ``active`` (an explicit dge_mode is kept)."""

    def __init__(self, nisa):
        self._nisa, self.active, self.calls = nisa, 0, 0

    def __getattr__(self, name):
        return getattr(self._nisa, name)

    def dma_copy(self, *args, **kwargs):
        if self.active and _no_weights():
            self.calls += 1
            return None
        if self.active and kwargs.get("dge_mode") is None:
            kwargs["dge_mode"] = self._nisa.dge_mode.hwdge
            self.calls += 1
        return self._nisa.dma_copy(*args, **kwargs)


# SGLANG_NEURON_MOE_HYBRID_NO_WEIGHTS=1: measurement only, wrong output. The expert weight loads are not issued, so a
# block's time without its weight stream bounds what any weight-load change can save.
HYBRID_NO_WEIGHTS_ENV = "SGLANG_NEURON_MOE_HYBRID_NO_WEIGHTS"


def _no_weights() -> bool:
    import os
    return os.environ.get(HYBRID_NO_WEIGHTS_ENV, "0") == "1"


@contextlib.contextmanager
def hybrid_weight_hwdge(mod=None):
    """While the hybrid kernel traces: its two weight-load functions issue their dma_copy on hardware DGE. ``mod``:
    the kernel module (default nkilib's; the 128-token copy passes its own)."""
    import importlib
    import os
    import sys

    if os.environ.get(HYBRID_HWDGE_ENV, "0") != "1":
        yield
        return
    import nki.isa as nisa

    mod = mod or importlib.import_module("nkilib.core.moe.moe_cte.bwmm_shard_on_I")
    proxy = _HwdgeNisa(nisa)
    originals = {name: getattr(mod, name) for name in _WEIGHT_LOADS}

    def scoped(fn):
        def call(*args, **kwargs):
            proxy.active += 1
            try:
                return fn(*args, **kwargs)
            finally:
                proxy.active -= 1
        return call

    mod.nisa = proxy
    for name, fn in originals.items():
        setattr(mod, name, scoped(fn))
    try:
        yield
    finally:
        mod.nisa = nisa
        for name, fn in originals.items():
            setattr(mod, name, fn)
        print(f"MoE hybrid hwdge traced: {proxy.calls} weight dma_copy -> hwdge", file=sys.stderr, flush=True)


@nki.jit(mode="trace")
def _moe_hybrid_bf16(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
                     token_position_to_id, block_to_expert):
    with hybrid_weight_hwdge():
        return _moe_hybrid_call(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight,
                                down_proj_weight, token_position_to_id, block_to_expert)


def _moe_hybrid_call(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
                     token_position_to_id, block_to_expert):
    return _nki_hybrid(
        conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
        block_size=HYBRID_BLOCK, token_position_to_id=token_position_to_id, block_to_expert=block_to_expert,
        # every block in the dynamic loop: a chunk's real tokens may fill fewer than the static count (N - E)
        num_static_block=0,
        # the kernel skips an empty slot's token load; it does not support skipping weight loads
        skip_dma=SkipMode(skip_token=True, skip_weight=False),
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
    )


# SGLANG_NEURON_MOE_HYBRID_B128 (opt-in, default off): 1 = the hybrid kernel on 128-token blocks (ops/moe/bwmm_b128): an
# expert's block of a 1024 / 2048 prefill holds ~30-80 tokens, and the tensor engine streams a 256-token block's padding
# columns in every matmul and transpose; 2 = the same blocks with the loop rotated, so each block's inputs load while
# the block before it computes (bwmm_b128.hybrid_b128_pipelined). Both bit-identical.
HYBRID_B128_ENV = "SGLANG_NEURON_MOE_HYBRID_B128"


def hybrid_b128_mode() -> int:
    import os

    mode = os.environ.get(HYBRID_B128_ENV, "0") or "0"
    if mode not in ("0", "1", "2"):
        raise ValueError(f"{HYBRID_B128_ENV}={mode!r}: set 0, 1 or 2")
    return int(mode)


def hybrid_block() -> int:
    """The hybrid kernel's block of this process: 128 under SGLANG_NEURON_MOE_HYBRID_B128, else HYBRID_BLOCK."""
    return 128 if hybrid_b128_mode() else HYBRID_BLOCK


@nki.jit(mode="trace")
def _moe_hybrid_b128_pipelined(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight,
                               down_proj_weight, token_position_to_id, block_to_expert):
    from sglang_neuron.ops.moe import bwmm_b128

    mod = bwmm_b128.module()
    with hybrid_weight_hwdge(mod):
        return mod.hybrid_b128_pipelined(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight,
                                         down_proj_weight, token_position_to_id, block_to_expert,
                                         skip_dma=SkipMode(skip_token=True, skip_weight=False))


@nki.jit(mode="trace")
def _moe_hybrid_b128(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
                     token_position_to_id, block_to_expert):
    from sglang_neuron.ops.moe import bwmm_b128

    mod = bwmm_b128.module()
    with hybrid_weight_hwdge(mod):
        return mod.blockwise_mm_baseline_shard_intermediate_hybrid(
            conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
            block_size=128, token_position_to_id=token_position_to_id, block_to_expert=block_to_expert,
            num_static_block=0, skip_dma=SkipMode(skip_token=True, skip_weight=False),
            is_tensor_update_accumulating=True, expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE)


def moe_experts_hybrid(hidden: Tensor, *, gate_up: Tensor, down: Tensor, affinities: Tensor, top_k: int,
                       padding_mask: Tensor) -> Tensor:
    """moe_experts_blockwise's result from the hybrid kernel, which runs only the blocks the routing filled. Same
    arguments; the experts' sums accumulate in another order, so the bf16 result differs by rounding (rel. RMS about
    0.4% against moe_experts_blockwise on random routing)."""
    if not can_run_kernel(hidden):
        # the torch path's blocks are BLOCK_SIZE rows
        return moe_experts_blockwise(hidden, gate_up=gate_up, down=down, affinities=affinities, top_k=top_k,
                                     padding_mask=padding_mask)
    tokens = hidden.shape[0]
    block = hybrid_block()
    token_position_to_id, block_to_expert, conditions = build_blockwise_mapping(
        affinities, num_local_experts=gate_up.shape[0], num_experts_per_token=top_k, block_size=block,
        moe_group=None, tp_degree=1, padding_mask=padding_mask)
    _check_validated(tokens, gate_up.shape[-1])
    # [N + 1]: the loop runs to the count of filled blocks; the last entry stays 0
    conditions = torch.cat([conditions, conditions.new_zeros(1)])
    kernel = _moe_hybrid_b128 if block == 128 else _moe_hybrid_bf16
    if hybrid_b128_mode() == 2:
        # one more block for the last block's prefetch: empty, and every block's expert a valid one
        kernel = _moe_hybrid_b128_pipelined
        token_position_to_id = torch.cat([token_position_to_id, token_position_to_id.new_full((block,), -1)])
        block_to_expert = torch.cat([block_to_expert, block_to_expert.new_zeros(1)]).clamp(max=gate_up.shape[0] - 1)
        conditions = torch.cat([conditions, conditions.new_zeros(1)])
    out = wrap_nki(kernel)[get_logical_nc_config()](
        conditions, hidden, affinities.to(hidden.dtype).reshape(-1, 1), gate_up, down, token_position_to_id,
        block_to_expert.reshape(-1, 1))
    return out[:, 0] if out.dim() == 3 else out


def _check_validated(tokens: int, intermediate: int) -> None:
    if not any(intermediate <= i and tokens <= t for i, t in VALIDATED_SHAPES):
        raise ValueError(f"the bf16 moe_cte kernel is not validated for {tokens} tokens of an expert intermediate "
                         f"shard of {intermediate} (validated: {VALIDATED_SHAPES}); launch with a smaller "
                         "--chunked-prefill-size")


@nki.jit(mode="trace")
def _moe_cte_bf16_swiglu(hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
                         token_position_to_id, block_to_expert, gate_and_up_proj_bias, down_proj_bias,
                         gate_clamp_upper_limit, up_clamp_upper_limit, up_clamp_lower_limit):
    return _nki_moe_cte(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        block_size=BLOCK_SIZE,
        spec=MoECTESpec(implementation=MoECTEImplementation.shard_on_block, shard_on_block=ShardOnBlockConfig()),
        gate_and_up_proj_bias=gate_and_up_proj_bias,
        down_proj_bias=down_proj_bias,
        activation_function=ActFnType.Swish,
        skip_dma=SkipMode(skip_token=True, skip_weight=True),
        compute_dtype=nl.bfloat16,
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        gate_clamp_upper_limit=gate_clamp_upper_limit,
        gate_clamp_lower_limit=None,
        up_clamp_upper_limit=up_clamp_upper_limit,
        up_clamp_lower_limit=up_clamp_lower_limit,
    )


def moe_experts_blockwise_swiglu(hidden: Tensor, *, gate_up: Tensor, gate_up_bias: Tensor, down: Tensor,
                                 down_bias: Tensor, affinities: Tensor, token_position_to_id: Tensor,
                                 block_to_expert: Tensor, gate_clamp_upper_limit: float, up_clamp_upper_limit: float,
                                 up_clamp_lower_limit: float) -> Tensor:
    """moe_experts_blockwise with GPT-OSS's expert MLP (ops/moe/swiglu.py): gate/up biases [E_local, 2, I], down biases
    [E_local, H], the clamps, and a caller-built mapping of BLOCK_SIZE-token blocks (build_blockwise_mapping), so
    masked tokens stay out."""
    limits = dict(gate_clamp_upper_limit=gate_clamp_upper_limit, up_clamp_upper_limit=up_clamp_upper_limit,
                  up_clamp_lower_limit=up_clamp_lower_limit)
    if not can_run_kernel(hidden):
        def mlp(x, expert):
            return swiglu_mlp(x, gate_up=gate_up[expert], gate_up_bias=gate_up_bias[expert], down=down[expert],
                              down_bias=down_bias[expert], **limits)

        return _torch_moe_experts_blockwise(hidden, gate_up, down, affinities, token_position_to_id, block_to_expert,
                                            mlp)
    out = wrap_nki(_moe_cte_bf16_swiglu)[get_logical_nc_config()](
        hidden, affinities.to(hidden.dtype).reshape(-1, 1), gate_up, down, token_position_to_id,
        block_to_expert.reshape(-1, 1), gate_up_bias, down_bias.unsqueeze(1), **limits)
    return out[:, 0]


def _silu_mlp(gate_up, down):
    def mlp(x, expert):
        w = gate_up.float()[expert]                                                 # [N, H, 2, I]
        gate = torch.einsum("nbh,nhi->nbi", x, w[:, :, 0])
        up = torch.einsum("nbh,nhi->nbi", x, w[:, :, 1])
        return torch.einsum("nbi,nih->nbh", F.silu(gate) * up, down.float()[expert])

    return mlp


def _torch_moe_experts_blockwise(hidden, gate_up, down, affinities, token_position_to_id, block_to_expert, mlp=None):
    """Each block's rows through ``mlp(x [N, B, H], expert [N])`` (SiLU when None), scaled by the affinities and summed
    per token."""
    tokens, size = hidden.shape
    local = gate_up.shape[0]
    slots = token_position_to_id.to(torch.int64).reshape(-1, BLOCK_SIZE)            # [N, B], -1 for an empty slot
    expert = block_to_expert.to(torch.int64).reshape(-1)                              # [N]
    # an empty slot reads and writes row T, a zero row dropped at the end
    rows = torch.where(slots < 0, torch.full_like(slots, tokens), slots)
    x = torch.cat([hidden.float(), hidden.new_zeros(1, size, dtype=torch.float32)])[rows]       # [N, B, H]
    y = (mlp or _silu_mlp(gate_up, down))(x, expert)
    weight = torch.cat([affinities.float(), affinities.new_zeros(1, local, dtype=torch.float32)])
    scale = weight[rows, expert.unsqueeze(1)]                                       # [N, B]
    out = torch.zeros(tokens + 1, size, dtype=torch.float32, device=hidden.device)
    out = out.index_add(0, rows.reshape(-1), (y * scale.unsqueeze(-1)).reshape(-1, size))
    return out[:tokens].to(hidden.dtype)
