# SPDX-License-Identifier: Apache-2.0
"""Decode experts in nkilib moe_tkg's selective-expert mode: each token reads only the top-k experts it was routed to.

The all-expert mode (ops/moe/moe_tkg_bf16) reads every local expert's weights on every decode step and masks the
unselected ones, so at batch 1 a step streams all E experts (128 for Qwen3-VL-30B-A3B) where the token uses K (8).
Selective mode indexes the experts by expert_index, so every expert must be local: no EP, each expert's intermediate
dimension split over the attention TP ranks instead."""

import os

import nki
import torch
from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import Tensor

from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.ops.moe.moe_tkg_bf16 import MAX_TOKENS, moe_experts
from sglang_neuron.utils.hardware_config import get_logical_nc_config
from sglang_neuron.utils.neuron_utils import can_run_kernel


@nki.jit
def _moe_tkg_selective(hidden, gate_up, down, affinities, index):
    return moe_tkg(
        hidden, gate_up, down, affinities, index,
        is_all_expert=False,
        activation_fn=ActFnType.SiLU,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
    )


def selective_moe_experts(hidden: Tensor, *, gate_up: Tensor, down: Tensor, affinities: Tensor, index: Tensor,
                          rank_id: Tensor) -> Tensor:
    """moe_experts' contract (gate_up [E, H, 2, I], down [E, I, H], affinities [T, E] fp32, index [T, K] int32) with
    every expert local; on a CPU the all-expert torch path, which computes the same sum."""
    if not can_run_kernel(hidden):
        return moe_experts(hidden, gate_up=gate_up, down=down, affinities=affinities, index=index, rank_id=rank_id)
    kernel = wrap_nki(_moe_tkg_selective)[get_logical_nc_config()]
    tiles = [kernel(hidden[s:s + MAX_TOKENS], gate_up, down, affinities[s:s + MAX_TOKENS], index[s:s + MAX_TOKENS])
             for s in range(0, hidden.shape[0], MAX_TOKENS)]
    return tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=0)


@nki.jit
def _moe_block_tkg_selective(inp, gamma, router_weights, expert_gate_up_weights, expert_down_weights, eps, top_k,
                             norm_topk_prob):
    from nkilib.core.moe_block.moe_block_tkg import moe_block_tkg
    from nkilib.core.utils.common_types import RouterActFnType
    import contextlib

    import nki.language as nl

    from sglang_neuron.models.qwen3_vl_moe import kmm

    if kmm.fused_enabled():
        patch = kmm.fused_gate_up()
    elif kmm.enabled():
        patch = kmm.column_tiled_gate_up()
    else:
        patch = contextlib.nullcontext()
    import sys

    print(f"KMM moe block trace: gamma dtype={gamma.dtype}", file=sys.stderr, flush=True)
    from sglang_neuron.ops.attention import attn_hwdge

    norm_dma = attn_hwdge.norm_dma_load() if attn_hwdge.norm_dma_enabled() else contextlib.nullcontext()
    with patch, norm_dma:
        return moe_block_tkg(
            inp=inp, gamma=gamma, router_weights=router_weights,
            expert_gate_up_weights=expert_gate_up_weights, expert_down_weights=expert_down_weights,
            eps=eps, top_k=top_k,
            router_act_fn=RouterActFnType.SOFTMAX, router_pre_norm=True, norm_topk_prob=norm_topk_prob,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE, hidden_act_fn=ActFnType.SiLU,
            router_mm_dtype=nl.bfloat16, is_all_expert=False,
        )


# QWEN3_VL_MOE_GAMMA_BF16=1: hand moe_block_tkg the norm weight as stored (bf16), no per-layer fp32 cast. The cast is
# a DMA on the GpSimd queue that also triggers the attention all-reduce, between the attention kernel and the trigger.
GAMMA_BF16_ENV = "QWEN3_VL_MOE_GAMMA_BF16"


def _gamma(gamma: Tensor) -> Tensor:
    if os.environ.get(GAMMA_BF16_ENV, "0") == "1":
        return gamma.reshape(1, -1)
    return gamma.reshape(1, -1).to(torch.float32)


def fused_moe_block(x: Tensor, *, gamma: Tensor, eps: float, router_weight_t: Tensor, gate_up: Tensor, down: Tensor,
                    top_k: int, norm_topk_prob: bool) -> Tensor:
    """One decode layer's MoE in one kernel (nkilib moe_block_tkg, as vLLM Neuron's Qwen3-MoE calls it): the
    post-attention RMSNorm of x [T, H] with gamma [H], the softmax top-k router (renormalized), and only the routed
    experts; [T, H] before the TP all-reduce. On a CPU: the same math in torch."""
    if not can_run_kernel(x):
        normed = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * gamma.float()).to(x.dtype)
        probs = torch.softmax((normed @ router_weight_t).float(), dim=-1)
        w, idx = torch.topk(probs, top_k, dim=-1)
        if norm_topk_prob:
            w = w / w.sum(-1, keepdim=True)
        aff = torch.zeros_like(probs).scatter(1, idx, w)
        rank = torch.zeros((1, 1), dtype=torch.int32, device=x.device)
        return moe_experts(normed, gate_up=gate_up, down=down, affinities=aff, index=idx.to(torch.int32), rank_id=rank)
    out = wrap_nki(_moe_block_tkg_selective)[get_logical_nc_config()](
        inp=x.unsqueeze(0), gamma=_gamma(gamma), router_weights=router_weight_t,
        expert_gate_up_weights=gate_up, expert_down_weights=down, eps=eps, top_k=top_k, norm_topk_prob=norm_topk_prob)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out.reshape(x.shape)
