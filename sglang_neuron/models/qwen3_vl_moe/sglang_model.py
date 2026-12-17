# SPDX-License-Identifier: Apache-2.0
"""Qwen3VLMoeForConditionalGeneration (Qwen3-VL-30B-A3B), text only: the host builds Qwen3-MoE's graphs
(models/qwen3_moe) over the checkpoint's language model and reads none of the vision tower's weights, so a launch takes
--language-model-only, which makes SGLang refuse image and video input.

The language model is Qwen3-MoE's: the same layers, GQA with the QK norm, a softmax top-k router over SiLU experts.
Two things differ in the checkpoint:
- its keys sit under ``model.language_model.`` (``lm_head.weight`` stays at the top);
- each layer stores its experts fused: ``mlp.experts.gate_up_proj`` [E, H, 2I] (gate columns first) and
  ``mlp.experts.down_proj`` [E, I, H], against Qwen3-MoE's per-expert ``[I, H]`` / ``[H, I]`` linears.
The RoPE is an interleaved M-RoPE; for text the three position ids are equal, so it is plain RoPE at rope_theta."""

import copy
import os

import torch
from torch import nn

from sglang_neuron.models.qwen3_moe.moe import SparseMoE
from sglang_neuron.models.qwen3_moe.sglang_model import Qwen3MoeForCausalLM, Qwen3MoeGraph, qwen3_moe_config
from sglang_neuron.models.transformer.config import TransformerConfig
from sglang_neuron.parallel import groups
from sglang_neuron.parallel.state import STATE
from sglang_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

ARCHITECTURE = "Qwen3VLMoeForConditionalGeneration"
SRC = "model.language_model."


def decoder_config(config):
    """The language model's config the runtime reads (layers, heads, experts): a Hugging Face config's text_config,
    carrying the checkpoint path the host loads from and the dtype; a flat config as it is."""
    text = getattr(config, "text_config", None)
    if text is None:
        return config
    text = copy.copy(text)
    text._name_or_path = getattr(config, "_name_or_path", "") or getattr(text, "_name_or_path", "")
    for name in ("dtype", "torch_dtype"):
        if getattr(text, name, None) is None and getattr(config, name, None) is not None:
            setattr(text, name, getattr(config, name))
    # the top level carries the checkpoint's value; text_config's is the class default (True), not the checkpoint's
    text.tie_word_embeddings = bool(getattr(config, "tie_word_embeddings", False))
    return text


def _checkpoint_key(key: str) -> str:
    return SRC + key[len("model."):] if key.startswith("model.") else key


# opt-in: decode experts in moe_tkg's selective mode (models/qwen3_vl_moe/selective.py); needs --ep-size 1
SELECTIVE_ENV = "QWEN3_VL_MOE_SELECTIVE_DECODE"
# opt-in on top of it: the decode's post-attention RMSNorm, router and routed experts in one moe_block_tkg call
FUSED_ENV = "QWEN3_VL_MOE_FUSED_DECODE"


class FusedExpertsMoE(SparseMoE):
    """Qwen3-MoE's block, its expert weights read from the fused checkpoint tensors; with QWEN3_VL_MOE_SELECTIVE_DECODE=1
    the decode reads only each token's top-k experts."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.selective = os.environ.get(SELECTIVE_ENV, "0") == "1" and not self.prefill
        if self.selective and STATE.ep_degree != 1:
            raise ValueError(f"{SELECTIVE_ENV}=1 reads experts by their global index, so every expert must be local: "
                             f"launch with --ep-size 1 (got {STATE.ep_degree})")
        local, _, _, rows = self.gate_up_weight.shape
        expert_tp = self.attn_tp_group.world_size // STATE.ep_degree
        if self.ep_group is None:
            expert_tp_rank = self.attn_tp_group.rank_in_group
        else:
            expert_tp_rank = groups.get_neuron_ep_tp_group().rank_in_group if expert_tp > 1 else 0
        lo, intermediate = self.local_experts.start, rows * expert_tp
        cols = slice(expert_tp_rank * rows, (expert_tp_rank + 1) * rows)
        up = slice(intermediate + cols.start, intermediate + cols.stop)
        experts = slice(lo, lo + local)

        def gate_up(slices: list, rank: int):
            # [E, H, 2I] -> this rank's experts and rows: [E_local, H, 2, I / expert_tp]
            return torch.stack([slices[0][experts, :, cols], slices[0][experts, :, up]], dim=2)

        def down(slices: list, rank: int):
            # [E, I, H] -> [E_local, I / expert_tp, H]
            return slices[0][experts, cols, :]

        set_weight_loader(self.gate_up_weight, SafetensorsWeightLoader(transform=gate_up))
        set_weight_loader(self.down_weight, SafetensorsWeightLoader(transform=down))
        self.router_t = os.environ.get(FUSED_ENV, "0") == "1"
        if self.router_t:
            # the fused decode kernel takes the router as [H, E]: store it so in both graphs (they share one device
            # copy), instead of transposing it on every decode step
            e, h = self.router_weight.shape
            self.router_weight = nn.Parameter(torch.empty(h, e, dtype=self.router_weight.dtype))
            set_weight_loader(self.router_weight, SafetensorsWeightLoader(transform=lambda s, rank: s[0][:].t().contiguous()))

    def router_logits(self, x):
        return x @ self.router_weight if self.router_t else super().router_logits(x)

    def forward(self, x, real=None):
        if not self.selective:
            return super().forward(x, real=real)
        from sglang_neuron.models.qwen3_vl_moe import selective
        from sglang_neuron.models.qwen3_moe import moe as qmoe

        real_kernel = qmoe.moe_experts
        qmoe.moe_experts = selective.selective_moe_experts
        try:
            return super().forward(x, real=real)
        finally:
            qmoe.moe_experts = real_kernel

    def weight_mappings(self, src: str, dst: str) -> dict:
        return {
            f"{dst}.router_weight": f"{src}.mlp.gate.weight",
            f"{dst}.gate_up_weight": [f"{src}.mlp.experts.gate_up_proj"],
            f"{dst}.down_weight": f"{src}.mlp.experts.down_proj",
        }


class _NormedInput(nn.Module):
    """Stands in for a decode layer's post-attention RMSNorm when the fused MoE kernel applies it: passes x on and
    keeps the norm's weight, so the checkpoint mapping and the kernel's gamma both find it."""

    def __init__(self, norm: nn.Module):
        super().__init__()
        self.weight = norm.weight
        self.eps = getattr(norm, "eps", None) or getattr(norm, "variance_epsilon", 1e-6)

    def forward(self, x):
        return x


class FusedBlockMoE(FusedExpertsMoE):
    """Decode only: the layer's post-attention norm, router and routed experts in one kernel."""

    norm: _NormedInput = None

    def forward(self, x, real=None):
        from sglang_neuron.models.qwen3_vl_moe import selective
        from sglang_neuron.parallel import collectives as neuron_collectives

        out = selective.fused_moe_block(x, gamma=self.norm.weight, eps=self.norm.eps, router_weight_t=self.router_weight,
                                        gate_up=self.gate_up_weight, down=self.down_weight, top_k=self.top_k,
                                        norm_topk_prob=self.norm_topk_prob)
        return neuron_collectives.all_reduce(self.attn_tp_group, out)


class Qwen3VLMoeTextGraph(Qwen3MoeGraph):
    def __init__(self, config, moe, phase):
        super().__init__(config, moe, phase)
        if phase != "prefill" and os.environ.get(FUSED_ENV, "0") == "1":
            if os.environ.get(SELECTIVE_ENV, "0") != "1":
                raise ValueError(f"{FUSED_ENV}=1 runs the selective kernel: set {SELECTIVE_ENV}=1 and --ep-size 1")
            for layer in self.layers:
                layer.mlp.__class__ = FusedBlockMoE
                layer.post_attention_layernorm = _NormedInput(layer.post_attention_layernorm)
                object.__setattr__(layer.mlp, "norm", layer.post_attention_layernorm)

    def build_mlp(self, config: TransformerConfig, layer_idx: int) -> nn.Module:
        return FusedExpertsMoE(hidden_size=config.hidden_size, num_experts=self.moe.num_experts, top_k=self.moe.top_k,
                               intermediate_size=self.moe.intermediate_size, norm_topk_prob=self.moe.norm_topk_prob,
                               prefill=self.phase == "prefill")

    def hf_weight_mappings(self) -> dict:
        return {dst: [_checkpoint_key(k) for k in src] if isinstance(src, list) else _checkpoint_key(src)
                for dst, src in super().hf_weight_mappings().items()}


class Qwen3VLMoeForConditionalGeneration(Qwen3MoeForCausalLM):
    name = "Qwen3-VL-MoE"

    def __init__(self, config, quant_config=None, prefix: str = "", **kwargs):
        if not getattr(config, "language_model_only", False):
            raise ValueError(f"{ARCHITECTURE} on Neuron serves text only: launch with --language-model-only")
        super().__init__(decoder_config(config), quant_config, prefix, **kwargs)

    def build_graph(self, phase: str, config) -> nn.Module:
        return Qwen3VLMoeTextGraph(*qwen3_moe_config(config), phase)


EntryClass = [Qwen3VLMoeForConditionalGeneration]
