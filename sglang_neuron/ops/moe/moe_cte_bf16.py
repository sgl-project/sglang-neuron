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
from sglang_neuron.ops.moe.moe_blockwise import block_map_applies, build_blockwise_mapping, build_blockwise_mapping_fused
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


# SGLANG_NEURON_MOE_HYBRID_GU_CONTIG=1 (opt-in, needs SGLANG_NEURON_MOE_HYBRID_HWDGE=1): the prefill experts' gate/up
# weights are stored so that each core's SBUF partition reads one contiguous run per H group. The library loads one
# expert's gate/up shard as 16 DMAs of [128 H rows, 2, I / 2]: a 768-byte run per partition and per gate/up at I 768,
# which the DMA engines move at ~290 GB/s a core (4.7 MB of weights a block from 7 to 23 us, 768-byte packets). Here
# [E, H, 2, I] is stored as [E, core, partition, H tile, 2, I / 2] (gate_up_to_contig; same shape [E, H, 2, I] to the
# kernel), and the loader issues one DMA per 512-row H group with a 6 KiB run per partition. Exact: the same bytes
# land in the same SBUF tiles.
HYBRID_GU_CONTIG_ENV = "SGLANG_NEURON_MOE_HYBRID_GU_CONTIG"
_P = 128


def gu_contig() -> bool:
    import os
    return os.environ.get(HYBRID_GU_CONTIG_ENV, "0") == "1"


def gate_up_to_contig(w: Tensor, shards: int = 2) -> Tensor:
    """[E, H, 2, I] -> the same shape holding [E, shard, p, H / 128, 2, I / shards] (row h = 128 * tile + p)."""
    e, h, two, i = w.shape
    v = w.reshape(e, h // _P, _P, two, shards, i // shards)                 # e, tile, p, g, s, i
    return v.permute(0, 4, 2, 1, 3, 5).contiguous().reshape(e, h, two, i)


def gate_up_from_contig(w: Tensor, shards: int = 2) -> Tensor:
    """gate_up_to_contig's inverse."""
    e, h, two, i = w.shape
    v = w.reshape(e, shards, _P, h // _P, two, i // shards)                 # e, s, p, tile, g, i
    return v.permute(0, 3, 2, 4, 1, 5).contiguous().reshape(e, h, two, i)


def _contig_gate_up_load(gate_or_up, gate_up_proj_weight, block_expert, cfg, num_shards, shard_id, load_dst=None):
    """load_gate_up_proj_weights_shard_intermediate for the gate_up_to_contig layout (fused gate/up load only): one
    hardware-DGE DMA per 512-row H group, [128, 4 * 2 * I_shard] with one contiguous run per partition."""
    import nki.isa as nisa
    from nkilib.core.moe.moe_cte import bwmm_shard_on_I as lib
    from nkilib.core.utils.kernel_assert import kernel_assert

    kernel_assert(cfg.fuse_gate_and_up_load and gate_or_up == 0, "contiguous gate/up needs the fused gate/up load")
    _, H, _, I = gate_up_proj_weight.shape
    Is = I // num_shards
    h_inner = lib.PSUM_SIZE // lib.TILE_SIZE
    h_outer = lib.div_ceil(H, lib.PSUM_SIZE)
    kernel_assert(lib.TILE_SIZE == _P and H % lib.PSUM_SIZE == 0, f"contiguous gate/up needs H % 512 == 0, got {H}")
    tiles = H // _P
    run = h_inner * 2 * Is                                                  # elements a partition per H group
    if load_dst is None:
        load_dst = [nl.ndarray((_P, h_inner, 2, Is), dtype=cfg.weight_dtype, buffer=nl.sbuf) for _ in range(h_outer)]
    for h_i in range(h_outer):
        nisa.dma_copy(
            dst=load_dst[h_i].reshape((_P, run)),
            src=gate_up_proj_weight.ap(
                pattern=[[tiles * 2 * Is, _P], [1, run]],
                offset=shard_id * (_P * tiles * 2 * Is) + h_i * run,
                scalar_offset=block_expert,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.error,
            dge_mode=nisa.dge_mode.hwdge,
        )
    return load_dst


# Opt-in changes to the head of each hybrid-kernel block (SGLANG_NEURON_MOE_HYBRID_HWDGE=1 needed). In the shipped
# block's profile the first ~11 us are serial software-DGE DMAs on GpSimd (two token-index tiles and the expert index,
# then the hidden-row, old-row and affinity gathers, ~1.3-1.7 us of GpSimd each) before the first transpose.
# SGLANG_NEURON_MOE_HYBRID_IDX_HWDGE=1: the block's token-index and expert-index loads (one runtime start address each,
#   no gather) on a hardware DGE queue (=2: the Scalar engine's), off GpSimd. Exact: the same values.
# SGLANG_NEURON_MOE_HYBRID_OWN_ROWS=1: each core gathers the old output rows and the affinities of only its own 128-row
#   half of the block (the half it combines and stores); the library gathers both halves and reads one. Exact.
HYBRID_IDX_HWDGE_ENV = "SGLANG_NEURON_MOE_HYBRID_IDX_HWDGE"
HYBRID_OWN_ROWS_ENV = "SGLANG_NEURON_MOE_HYBRID_OWN_ROWS"


def _env(name: str) -> str:
    import os
    return os.environ.get(name, "0") or "0"


def _head_patches(mod):
    """{name: replacement} for the library module's head functions under the flags above."""
    import nki.isa as nisa
    from nkilib.core.moe.moe_cte import moe_cte_utils as utils

    T = mod.TILE_SIZE
    out = {}
    idx = _env(HYBRID_IDX_HWDGE_ENV)
    if idx != "0":
        kw = {"dge_mode": nisa.dge_mode.hwdge}
        if idx == "2":
            kw["engine"] = nisa.engine.scalar

        def load_token_indices_dynamic_block(token_position_to_id, block_idx, dims, skip_dma=mod.SkipMode()):
            local = nl.ndarray((T, dims.NUM_B_TILES), dtype=token_position_to_id.dtype, buffer=nl.sbuf)
            total = int(token_position_to_id.shape[0])
            r = token_position_to_id.reshape((total // dims.B, dims.B))
            for b in range(dims.NUM_B_TILES):
                nisa.dma_copy(dst=local[0:T, b],
                              src=r.ap(pattern=[[1, T], [1, 1]], offset=T * b, scalar_offset=block_idx, indirect_dim=0),
                              oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error, **kw)
            return local

        def load_dynamic_block_expert(block_to_expert, block_idx):
            e = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(e.ap([[1, 1], [1, 1]]), block_to_expert.ap([[1, 1], [1, 1]], scalar_offset=block_idx), **kw)
            return e

        out["load_token_indices_dynamic_block"] = load_token_indices_dynamic_block
        out["load_dynamic_block_expert"] = load_dynamic_block_expert
    # the 128-token module's blocks need every row's affinity on both cores (they split H, not rows)
    if _env(HYBRID_OWN_ROWS_ENV) == "1" and not hasattr(mod, "_b128_prefetched"):
        def load_old_block(output, token_indices, NUM_TILES, dtype, skip_dma=mod.SkipMode(), shard_id=None,
                           token_indices_offset=0):
            mod.kernel_assert(shard_id is None and token_indices_offset == 0 and NUM_TILES == 2,
                              "own-row old block: two 128-row tiles, one a core")
            sid = nl.program_id(axis=0)
            H = output.shape[-1]
            lst = [nl.ndarray((T, H), dtype=dtype, buffer=nl.sbuf) for _ in range(NUM_TILES)]
            if skip_dma.skip_token:
                nisa.memset(value=0, dst=lst[sid][0:T, 0:H])
            m = nl.ndarray((T, 1), dtype=token_indices.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=m, src=token_indices[0:T, sid:sid + 1])
            nisa.dma_copy(dst=lst[sid][0:T, 0:H],
                          src=output.ap(pattern=[[H, T], [1, H]], offset=0, vector_offset=m, indirect_dim=0),
                          oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error)
            return lst

        def calculate_expert_affinities(expert_affinities_masked, token_indices, block_expert, E, NUM_TILES, dtype,
                                        skip_dma=mod.SkipMode(), token_indices_offset=0, sbm=None, cast_to_f32=False):
            mod.kernel_assert(sbm is None and token_indices_offset == 0 and NUM_TILES == 2,
                              "own-row affinities: two 128-row tiles, one a core")
            sid = nl.program_id(axis=0)
            v = nl.ndarray((T, 1), dtype=nl.int32, buffer=nl.sbuf)
            utils.stream_shuffle_broadcast(block_expert, v)
            addr = nl.ndarray((T, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=addr, op0=nl.multiply, data=token_indices[0:T, sid:sid + 1], operand0=E)
            nisa.tensor_tensor(dst=addr, data1=addr, op=nl.add, data2=v)
            if skip_dma.skip_token:
                nisa.tensor_scalar(dst=addr, data=addr, op0=nl.maximum, operand0=-1)
            buf = nl.ndarray((T, NUM_TILES), dtype=nl.float32 if cast_to_f32 else dtype, buffer=nl.sbuf)
            if skip_dma.skip_token:
                nisa.memset(value=0, dst=buf)
            cols = expert_affinities_masked.shape[1]
            nisa.dma_copy(dst=buf[0:T, sid:sid + 1],
                          src=expert_affinities_masked.ap(pattern=[[cols, T], [1, 1]], offset=0, vector_offset=addr),
                          oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error)
            return [buf[0:T, t:t + 1] for t in range(NUM_TILES)]

        out["load_old_block"] = load_old_block
        out["calculate_expert_affinities"] = calculate_expert_affinities
    return out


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
    head = _head_patches(mod)
    head_orig = {name: getattr(mod, name) for name in head}
    for name, fn in head.items():
        setattr(mod, name, fn)
    if gu_contig():
        if hasattr(mod, "_b128_prefetched"):
            # the 128-token copy's loader keeps its prefetched-tiles check and loads through this
            mod._gup_contig_loader = _contig_gate_up_load
        else:
            mod.load_gate_up_proj_weights_shard_intermediate = _contig_gate_up_load
    try:
        yield
    finally:
        mod.nisa = nisa
        for name, fn in originals.items():
            setattr(mod, name, fn)
        mod._gup_contig_loader = None
        for name, fn in head_orig.items():
            setattr(mod, name, fn)
        print(f"MoE hybrid head patches traced: {sorted(head)}", file=sys.stderr, flush=True)
        print(f"MoE hybrid hwdge traced: {proxy.calls} weight dma_copy -> hwdge, gate/up contiguous {int(gu_contig())}",
              file=sys.stderr, flush=True)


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
# the block before it computes (bwmm_b128.hybrid_b128_pipelined); 3 = that rotated loop on the shipped 256-token
# blocks (two 128-row tiles a block; the cores swap hidden halves as on 128-token blocks). All bit-identical.
HYBRID_B128_ENV = "SGLANG_NEURON_MOE_HYBRID_B128"


def hybrid_b128_mode() -> int:
    import os

    mode = os.environ.get(HYBRID_B128_ENV, "0") or "0"
    if mode not in ("0", "1", "2", "3"):
        raise ValueError(f"{HYBRID_B128_ENV}={mode!r}: set 0, 1, 2 or 3")
    return int(mode)


def unroll2() -> bool:
    """SGLANG_NEURON_MOE_B128_UNROLL2 (opt-in, with SGLANG_NEURON_MOE_HYBRID_B128=2 or 3): two blocks a loop iteration."""
    import os
    return os.environ.get("SGLANG_NEURON_MOE_B128_UNROLL2", "0") == "1"


def hybrid_block() -> int:
    """The hybrid kernel's block of this process: 128 under SGLANG_NEURON_MOE_HYBRID_B128, else HYBRID_BLOCK."""
    return 128 if hybrid_b128_mode() in (1, 2) else HYBRID_BLOCK


@nki.jit(mode="trace")
def _moe_hybrid_b128_pipelined(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight,
                               down_proj_weight, token_position_to_id, block_to_expert):
    from sglang_neuron.ops.moe import bwmm_b128

    mod = bwmm_b128.module()
    with hybrid_weight_hwdge(mod):
        return mod.hybrid_b128_pipelined(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight,
                                         down_proj_weight, token_position_to_id, block_to_expert,
                                         skip_dma=SkipMode(skip_token=True, skip_weight=False),
                                         block=hybrid_block())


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
        if gu_contig():
            gate_up = gate_up_from_contig(gate_up)
        return moe_experts_blockwise(hidden, gate_up=gate_up, down=down, affinities=affinities, top_k=top_k,
                                     padding_mask=padding_mask)
    tokens = hidden.shape[0]
    block = hybrid_block()
    from sglang_neuron.ops.moe import block_map

    if block_map.enabled() and block_map_applies(tokens, gate_up.shape[0], top_k, block):
        # SGLANG_NEURON_MOE_BLOCK_MAP=1: the same mapping from one kernel, conditions with its trailing 0
        token_position_to_id, block_to_expert, conditions = build_blockwise_mapping_fused(
            affinities, num_experts_per_token=top_k, block_size=block, padding_mask=padding_mask)
    else:
        token_position_to_id, block_to_expert, conditions = build_blockwise_mapping(
            affinities, num_local_experts=gate_up.shape[0], num_experts_per_token=top_k, block_size=block,
            moe_group=None, tp_degree=1, padding_mask=padding_mask)
        # [N + 1]: the loop runs to the count of filled blocks; the last entry stays 0
        conditions = torch.cat([conditions, conditions.new_zeros(1)])
    _check_validated(tokens, gate_up.shape[-1])
    kernel = _moe_hybrid_b128 if block == 128 else _moe_hybrid_bf16
    if hybrid_b128_mode() in (2, 3):
        # one more block for the last block's prefetch: empty, and every block's expert a valid one
        kernel = _moe_hybrid_b128_pipelined
        # UNROLL2: an odd count's last pair runs one empty block, which prefetches one more
        extra = 2 if unroll2() else 1
        token_position_to_id = torch.cat([token_position_to_id.reshape(-1),
                                          token_position_to_id.new_full((extra * block,), -1)])
        block_to_expert = torch.cat([block_to_expert.reshape(-1), block_to_expert.new_zeros(extra)]).clamp(
            max=gate_up.shape[0] - 1)
        conditions = torch.cat([conditions.reshape(-1), conditions.new_zeros(extra)])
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
