# SPDX-License-Identifier: Apache-2.0
"""Qwen3VLMoeForConditionalGeneration (Qwen3-VL-30B-A3B), text only: the host builds Qwen3-MoE's graphs
(models/qwen3_moe) over the checkpoint's language model and reads none of the vision tower's weights, so a launch takes
--language-model-only, which makes SGLang refuse image and video input.

The language model is Qwen3-MoE's: the same layers, GQA with the QK norm, a softmax top-k router over SiLU experts.
Two things differ in the checkpoint:
- its keys sit under ``model.language_model.`` (``lm_head.weight`` stays at the top);
- each layer stores its experts fused: ``mlp.experts.gate_up_proj`` [E, H, 2I] (gate columns first) and
  ``mlp.experts.down_proj`` [E, I, H], against Qwen3-MoE's per-expert ``[I, H]`` / ``[H, I]`` linears.
The RoPE is an interleaved M-RoPE; for text the three position ids are equal, so it is plain RoPE at rope_theta.

Image input (a launch without --language-model-only): SGLang's Qwen3-VL processor turns each image into patches and
its prompt's image tokens into hash pad values, and computes the 3-axis M-RoPE positions. Here a vision graph of its
own (vision.py) turns the image into its token rows and three deepstack features; the prefill graph embeds the chunk's
text tokens, takes the image rows at the image tokens, rotates by the M-RoPE positions, and adds deepstack feature i
after decoder layer i (i < 3), as SGLang's Qwen3-VL-MoE does. A decode rotates each row by its position plus the
request's M-RoPE delta (equal on the three axes, so plain RoPE at the shifted position) and keeps the KV positions."""

import copy
import logging
import os

import torch
import torch.nn.functional as F
from torch import nn

from sglang_neuron.model_executor.graph_runner import NeuronModelRuntime
from sglang_neuron.models.qwen3_moe.moe import SparseMoE
from sglang_neuron.models.qwen3_moe.sglang_model import Qwen3MoeForCausalLM, Qwen3MoeGraph, qwen3_moe_config
from sglang_neuron.models.transformer.config import DTYPE, TransformerConfig
from sglang_neuron.models.transformer.model import RotaryEmbedding, TransformerForCausalLM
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
# opt-in: the prefill runs whole experts, 128 / TP of them per rank, with the hybrid kernel's loop over only the blocks
# the routing filled (ops/moe/moe_cte_bf16.moe_experts_hybrid), from a second copy of the experts in that layout
# (+1/TP of the experts' bytes per rank); the decode keeps its TP-sharded experts
EP_PREFILL_ENV = "QWEN3_VL_MOE_EP_PREFILL"
# opt-in on top of the fused decode: decode buckets of QWEN3_VL_MOE_LOWC_MIN_TOKENS (default 8) to 16 tokens run
# moe_lowc_bf16 (each distinct expert loaded once for all tokens) instead of moe_block_tkg, from a packed copy of the
# decode experts (+1.08x their bytes per rank); smaller buckets keep moe_block_tkg
LOWC_ENV = "QWEN3_VL_MOE_LOWC_DECODE"
LOWC_MIN_ENV = "QWEN3_VL_MOE_LOWC_MIN_TOKENS"
# QWEN3_VL_MOE_LOWC_MAX_TOKENS (default 16): the largest decode bucket that runs moe_lowc_bf16; larger buckets keep
# moe_block_tkg (e.g. 8: a 13-row bucket on moe_block_tkg, the 1- to 8-row buckets on moe_lowc)
# QWEN3_VL_LOWC_WIDE=1 (opt-in, read by moe_lowc_bf16 too): buckets of 17 to 64 rows run moe_lowc_bf16's wide layout
# (MAX_TOKENS' default becomes 64)
LOWC_MAX_ENV = "QWEN3_VL_MOE_LOWC_MAX_TOKENS"
# opt-in on top of it: the 1-token bucket runs moe_lowc_t1 (same weights; laid out for one token)
LOWC_T1_ENV = "QWEN3_VL_MOE_LOWC_T1"
# QWEN3_VL_LOWC_RESID=1 (opt-in, default off): decode buckets of 2..16 rows on moe_lowc_bf16 do the layer's first
# residual add in the kernel (moe_lowc_bf16's h input), as QWEN3_VL_MOE_T1_RESID does for the one-row kernel
LOWC_RESID_ENV = "QWEN3_VL_LOWC_RESID"
# QWEN3_VL_LOWC_RESID_MAX=<n> (default 16; with QWEN3_VL_LOWC_RESID=1): the largest bucket that takes the residual add
# into moe_lowc_bf16; 64 takes the wide layout's buckets (QWEN3_VL_LOWC_WIDE, 17..64 rows: a speculative verify's
# 24 / 26 / 32 rows) too
LOWC_RESID_MAX_ENV = "QWEN3_VL_LOWC_RESID_MAX"
# opt-in on top of it: the decode's packed experts as float8_e4m3fn (half the bytes), one power-of-two scale per layer
# for gate/up and one for down, the max over the TP group (trace-time constants, the same on every rank); the gate/up
# scale goes into the silu, the rest rides on the routing weights. Changes the model's numbers. The packed fp8 copy
# replaces the bf16 one (the prefill reads neither) unless QWEN3_VL_MOE_LOWC_FP8_MIN_T (default 1) leaves a lowc bucket
# below it on bf16, which then keeps both copies. QWEN3_VL_MOE_LOWC_FP8_DOUBLE_ROW=1 (read by the kernels): gate/up
# in the Tensor Engine's fp8 double-row mode, x cast to fp8.
LOWC_FP8_ENV = "QWEN3_VL_MOE_LOWC_FP8"
LOWC_FP8_MIN_T_ENV = "QWEN3_VL_MOE_LOWC_FP8_MIN_T"
# QWEN3_VL_MOE_LOWC_FP8_SCALE (with LOWC_FP8): layer (default) = the per-layer constants above; col = power-of-two
# scales per expert, gate/up per output column and down per input row, the up and down ones multiplied into one
# [E, 2I] row the kernels take as an input (no TP-group max needed: the scales are data)
LOWC_FP8_SCALE_ENV = "QWEN3_VL_MOE_LOWC_FP8_SCALE"
# QWEN3_VL_MOE_LOWC_FP8_PART (with LOWC_FP8): all (default); gu = gate/up as e4m3fn (per-layer scale) and down as
# bf16 in one packed copy of mixed bytes (quantize_packed_gu_fp8; 0.70x the bf16 copy's bytes, which it replaces);
# gu_probe / down_probe = only that part rounded through e4m3fn, held in the bf16 packed copy the bf16 kernels read
# (an accuracy probe: no speed or memory change; MIN_T must stay 1)
LOWC_FP8_PART_ENV = "QWEN3_VL_MOE_LOWC_FP8_PART"


def lowc_fp8_mode():
    """(scale, part) of QWEN3_VL_MOE_LOWC_FP8, each value checked."""
    scale = os.environ.get(LOWC_FP8_SCALE_ENV, "layer")
    part = os.environ.get(LOWC_FP8_PART_ENV, "all")
    if scale not in ("layer", "col"):
        raise ValueError(f"{LOWC_FP8_SCALE_ENV}={scale!r}: set layer or col")
    if part not in ("all", "gu", "gu_probe", "down_probe"):
        raise ValueError(f"{LOWC_FP8_PART_ENV}={part!r}: set all, gu, gu_probe or down_probe")
    if part == "gu" and scale != "layer":
        raise ValueError(f"{LOWC_FP8_PART_ENV}=gu takes the per-layer scale: leave {LOWC_FP8_SCALE_ENV} unset")
    return scale, part


# QWEN3_VL_VISION_TP=<n>: the vision tower runs tensor-parallel over groups of n consecutive ranks (n = 4: the four
# logical cores of one trn3 device, so the tower's all-reduces stay on the device), each group computing the image
# whole; unset: over the whole attention TP group
VISION_TP_ENV = "QWEN3_VL_VISION_TP"
# QWEN3_VL_SPLICE_MATMUL=0: the prefill takes its image rows by index_select (the gather) instead of a one-hot matmul
SPLICE_MATMUL_ENV = "QWEN3_VL_SPLICE_MATMUL"
# QWEN3_VL_PREFILL_NORM_RES=1: the image prefill's norms and residual adds in nkilib's rmsnorm_residual_prefill (one
# rounding of the norm instead of two; not bit-identical)
NORM_RES_ENV = "QWEN3_VL_PREFILL_NORM_RES"
# QWEN3_VL_PREFILL_SP=1: the image prefill's residual stream row-sharded over the attention TP group: each attention
# and MoE all-reduce becomes a reduce-scatter, the norms and residual adds run on this rank's rows, and an all-gather
# hands the normed rows to the next attention or MoE (the same bytes as the all-reduce; the sums can round in another
# order, so not bit-identical)
PREFILL_SP_ENV = "QWEN3_VL_PREFILL_SP"


def vision_group(full):
    import torch.distributed as dist

    n = int(os.environ.get(VISION_TP_ENV, "0") or 0)
    if not n or not dist.is_initialized():
        return full
    ranks = dist.get_process_group_ranks(full)
    if n >= len(ranks) or len(ranks) % n:
        raise ValueError(f"{VISION_TP_ENV}={n} must divide the attention TP size {len(ranks)} and be smaller")
    mine = None
    for g in range(len(ranks) // n):
        # every rank creates every group, in the same order
        pg = dist.new_group(ranks=ranks[g * n:(g + 1) * n])
        if dist.get_rank() in ranks[g * n:(g + 1) * n]:
            mine = pg
    return mine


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
        # both graphs declare the packed copy (they share one device copy of the weights); only the decode reads it
        self.lowc = os.environ.get(FUSED_ENV, "0") == "1" and os.environ.get(LOWC_ENV, "0") == "1"
        fp8_on = self.lowc and os.environ.get(LOWC_FP8_ENV, "0") == "1"
        scale_mode, part = lowc_fp8_mode() if fp8_on else ("layer", "all")
        # lowc_fp8: an e4m3fn packed copy the fp8 kernels read; a part-only probe rounds the bf16 copy instead
        self.lowc_fp8 = fp8_on and part in ("all", "gu")
        self.lowc_fp8_col = self.lowc_fp8 and scale_mode == "col"
        self.lowc_fp8_mix = self.lowc_fp8 and part == "gu"  # fp8 gate/up, bf16 down bytes
        probe = fp8_on and part.endswith("_probe")
        part = part[: -len("_probe")] if probe else part
        if self.lowc:
            from sglang_neuron.models.qwen3_vl_moe import moe_lowc_bf16 as lowc_mod
            from sglang_neuron.models.qwen3_vl_moe.moe_lowc_bf16 import pack_expert_weights, quantize_packed_fp8

            _, hidden, _, _ = self.gate_up_weight.shape
            width = hidden // 128 * 2 * rows + hidden // 2
            # the bf16 copy only when some lowc bucket runs on it (below QWEN3_VL_MOE_LOWC_FP8_MIN_T rows)
            fp8_min = int(os.environ.get(LOWC_FP8_MIN_T_ENV, "1"))
            self.lowc_fp8_gu_cols = hidden // 128 * 2 * rows
            if probe and fp8_min != 1:
                raise ValueError(f"{LOWC_FP8_PART_ENV}={part} rounds the only packed copy: leave {LOWC_FP8_MIN_T_ENV} "
                                 "unset")
            if probe and scale_mode == "col":
                self.lowc_weight = nn.Parameter(torch.empty(local, 128, width, dtype=self.gate_up_weight.dtype))
                set_weight_loader(self.lowc_weight, SafetensorsWeightLoader(
                    transform=lambda sl, rank: lowc_mod.quantize_packed_fp8_col(
                        gate_up([sl[0]], rank), down([sl[1]], rank), part=part)))
            elif probe:
                self.lowc_weight = nn.Parameter(torch.empty(local, 128, width, dtype=self.gate_up_weight.dtype))
                set_weight_loader(self.lowc_weight, SafetensorsWeightLoader(
                    transform=lambda sl, rank: lowc_mod.fakequant_packed_fp8(
                        pack_expert_weights(gate_up([sl[0]], rank), down([sl[1]], rank)), self.lowc_fp8_gu_cols, part)))
            elif not self.lowc_fp8 or fp8_min > int(os.environ.get(LOWC_MIN_ENV, "8")):
                self.lowc_weight = nn.Parameter(torch.empty(local, 128, width, dtype=self.gate_up_weight.dtype))
                set_weight_loader(self.lowc_weight, SafetensorsWeightLoader(
                    transform=lambda sl, rank: pack_expert_weights(gate_up([sl[0]], rank), down([sl[1]], rank))))
            if self.lowc_fp8_col:
                def col_rows(sl, rank):
                    s_g, s_u, s_d = lowc_mod.col_scales(gate_up([sl[0]], rank), down([sl[1]], rank))
                    row = torch.cat([s_g, s_u * s_d], dim=1).to(torch.bfloat16)
                    return row.unsqueeze(1).expand(-1, 2, -1).contiguous()

                self.lowc_weight_fp8 = nn.Parameter(torch.empty(local, 128, width, dtype=torch.float8_e4m3fn),
                                                    requires_grad=False)
                set_weight_loader(self.lowc_weight_fp8, SafetensorsWeightLoader(
                    transform=lambda sl, rank: lowc_mod.quantize_packed_fp8_col(
                        gate_up([sl[0]], rank), down([sl[1]], rank))[0]))
                self.lowc_fp8_scale = nn.Parameter(torch.empty(local, 2, 2 * rows, dtype=torch.bfloat16),
                                                   requires_grad=False)
                set_weight_loader(self.lowc_fp8_scale, SafetensorsWeightLoader(transform=col_rows))
            elif self.lowc_fp8:

                def packed_fp8(sl, rank):
                    # this rank's scales; load_weights raises them to the TP group's max (finalize_lowc_fp8)
                    quant = lowc_mod.quantize_packed_gu_fp8 if self.lowc_fp8_mix else quantize_packed_fp8
                    q, self.lowc_fp8_local = quant(
                        pack_expert_weights(gate_up([sl[0]], rank), down([sl[1]], rank)), self.lowc_fp8_gu_cols)
                    return q

                # PART=gu: the down columns' bf16 bytes, 2 a column
                fp8_width = width + hidden // 2 if self.lowc_fp8_mix else width
                self.lowc_weight_fp8 = nn.Parameter(torch.empty(local, 128, fp8_width, dtype=torch.float8_e4m3fn),
                                                    requires_grad=False)
                set_weight_loader(self.lowc_weight_fp8, SafetensorsWeightLoader(transform=packed_fp8))
        self.ep_prefill = os.environ.get(EP_PREFILL_ENV, "0") == "1"
        if self.ep_prefill:
            self._init_ep_prefill(hidden=self.gate_up_weight.shape[1], intermediate=intermediate)
        self.router_t = os.environ.get(FUSED_ENV, "0") == "1"
        if self.router_t:
            # the fused decode kernel takes the router as [H, E]: store it so in both graphs (they share one device
            # copy), instead of transposing it on every decode step
            e, h = self.router_weight.shape
            self.router_weight = nn.Parameter(torch.empty(h, e, dtype=self.router_weight.dtype))
            set_weight_loader(self.router_weight, SafetensorsWeightLoader(transform=lambda s, rank: s[0][:].t().contiguous()))

    def _init_ep_prefill(self, *, hidden: int, intermediate: int) -> None:
        """The prefill's experts: rank r of the attention TP holds experts [r * E / TP, (r + 1) * E / TP) whole.
        Both graphs declare them, so the decode shares the prefill's device copy (models.host.share_weights)."""
        tp = self.attn_tp_group.world_size
        if STATE.ep_degree != 1 or self.num_experts % tp:
            raise ValueError(f"{EP_PREFILL_ENV}=1 splits the {self.num_experts} experts over the attention TP of {tp} "
                             f"and needs --ep-size 1 (got {STATE.ep_degree})")
        self.ep_local = self.num_experts // tp
        lo = self.attn_tp_group.rank_in_group * self.ep_local
        mine = slice(lo, lo + self.ep_local)
        self.gate_up_ep = nn.Parameter(torch.empty(self.ep_local, hidden, 2, intermediate, dtype=DTYPE))
        self.down_ep = nn.Parameter(torch.empty(self.ep_local, intermediate, hidden, dtype=DTYPE))
        # [E, H, 2I] -> [E / TP, H, 2, I]; [E, I, H] -> [E / TP, I, H]. SGLANG_NEURON_MOE_HYBRID_GU_CONTIG=1 stores the
        # gate/up in the kernel's contiguous per-core layout (ops/moe/moe_cte_bf16.gate_up_to_contig)
        from sglang_neuron.ops.moe.moe_cte_bf16 import gate_up_to_contig, gu_contig

        relayout = gate_up_to_contig if gu_contig() else (lambda w: w)
        set_weight_loader(self.gate_up_ep, SafetensorsWeightLoader(transform=lambda sl, rank: relayout(torch.stack(
            [sl[0][mine, :, :intermediate], sl[0][mine, :, intermediate:]], dim=2))))
        set_weight_loader(self.down_ep, SafetensorsWeightLoader(transform=lambda sl, rank: sl[0][mine]))

    def _ep_prefill_forward(self, x, real):
        from sglang_neuron.ops.moe.moe_cte_bf16 import moe_experts_hybrid
        from sglang_neuron.parallel import collectives as neuron_collectives

        probs = F.softmax(self.router_logits(x).float(), dim=-1)
        weights, experts = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        # this rank's experts, offset by the rank tensor so that every rank traces one graph
        local = (torch.arange(self.ep_local, device=x.device, dtype=torch.int32)
                 + self.attn_tp_group.rank_in_group_tensor.reshape(1).to(torch.int32) * self.ep_local)
        # [T, ep_local] affinities of this rank's experts by compare and multiply: a scatter into [T, E] lowers to
        # per-element indirect DMAs (~200 us a layer at 2048 tokens). Exact: one top-k slot at most matches an expert
        hit = experts.to(torch.int32).unsqueeze(-1) == local.view(1, 1, -1)  # [T, K, ep_local]
        affinities = (hit.to(torch.float32) * weights.to(x.dtype).float().unsqueeze(-1)).sum(dim=1)
        if real is None:
            real = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        out = moe_experts_hybrid(x, gate_up=self.gate_up_ep, down=self.down_ep,
                                 affinities=affinities, top_k=self.top_k, padding_mask=real)
        return neuron_collectives.all_reduce_split(self.attn_tp_group, out,
                                                   int(os.environ.get("SGLANG_NEURON_PREFILL_AR_PIECES", "1")))

    def router_logits(self, x):
        return x @ self.router_weight if self.router_t else super().router_logits(x)

    def lowc_inputs(self, rows: int):
        """(packed expert weights, fp8 scale kwargs) the lowc kernels take in a decode graph of ``rows`` rows: the fp8
        copy (QWEN3_VL_MOE_LOWC_FP8) from QWEN3_VL_MOE_LOWC_FP8_MIN_T rows, else the bf16 one."""
        if self.lowc_fp8_col and rows >= int(os.environ.get(LOWC_FP8_MIN_T_ENV, "1")):
            return self.lowc_weight_fp8, {"fp8_col_scale": self.lowc_fp8_scale}
        if self.lowc_fp8 and rows >= int(os.environ.get(LOWC_FP8_MIN_T_ENV, "1")):
            gu, dn = self.lowc_fp8_scales
            return self.lowc_weight_fp8, {"fp8_gu_scale": gu, "fp8_dn_scale": dn,
                                          **({"fp8_down_bf16": True} if self.lowc_fp8_mix else {})}
        return self.lowc_weight, {}

    def forward(self, x, real=None):
        if self.prefill and self.ep_prefill:
            return self._ep_prefill_forward(x, real)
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
            **({f"{dst}.lowc_weight": [f"{src}.mlp.experts.gate_up_proj", f"{src}.mlp.experts.down_proj"]}
               if hasattr(self, "lowc_weight") else {}),
            **({f"{dst}.lowc_weight_fp8": [f"{src}.mlp.experts.gate_up_proj", f"{src}.mlp.experts.down_proj"]}
               if self.lowc_fp8 else {}),
            **({f"{dst}.lowc_fp8_scale": [f"{src}.mlp.experts.gate_up_proj", f"{src}.mlp.experts.down_proj"]}
               if self.lowc_fp8_col else {}),
            **({f"{dst}.gate_up_ep": [f"{src}.mlp.experts.gate_up_proj"],
                f"{dst}.down_ep": f"{src}.mlp.experts.down_proj"} if self.ep_prefill else {}),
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

    def _lowc_bucket(self, x) -> bool:
        """Whether this (traced) bucket runs a lowc kernel (moe_lowc_bf16, or moe_lowc_t1 at one row)."""
        wide = os.environ.get("QWEN3_VL_LOWC_WIDE", "0") == "1"
        top = 64 if wide else 16
        return (self.lowc and int(os.environ.get(LOWC_MIN_ENV, "8")) <= x.shape[0]
                <= min(top, int(os.environ.get(LOWC_MAX_ENV, str(top)))) and self.top_k == 8 and self.norm_topk_prob)

    def _lowc_rows_resid(self, x) -> bool:
        """QWEN3_VL_LOWC_RESID=1 (opt-in): a moe_lowc_bf16 bucket of 2..16 rows takes the layer's first residual add
        (x + the all-reduced attention output) into the kernel, as QWEN3_VL_MOE_T1_RESID does at one row."""
        return (os.environ.get(LOWC_RESID_ENV, "0") == "1"
                and 2 <= x.shape[0] <= int(os.environ.get(LOWC_RESID_MAX_ENV, "16")) and self._lowc_bucket(x)
                and not (x.shape[0] == 1 and os.environ.get(LOWC_T1_ENV, "0") == "1"))

    def fuses_residual(self, x) -> bool:
        """Whether this (traced) bucket's kernel also does the layer's residual add (QWEN3_VL_MOE_T1_RESID=1 at one
        row, QWEN3_VL_LOWC_RESID=1 at 2..16 rows)."""
        from sglang_neuron.models.qwen3_vl_moe.moe_lowc_t1 import resid_enabled

        if self._lowc_rows_resid(x):
            return True
        return (resid_enabled() and self.lowc and x.shape[0] == 1 and os.environ.get(LOWC_T1_ENV, "0") == "1"
                and int(os.environ.get(LOWC_MIN_ENV, "8")) <= 1 and self.top_k == 8 and self.norm_topk_prob)

    def residual_forward(self, x, h):
        """(all-reduced block output, x + h): the kernel adds the residual h itself (fuses_residual). With
        QWEN3_VL_MOE_T1_AR=1 at LNC2: (None, the layer's output), the kernel doing the all-reduce and the add too."""
        from sglang_neuron.backend.stack import wrap_nki
        from sglang_neuron.models.qwen3_vl_moe.moe_lowc_t1 import moe_lowc_t1
        from sglang_neuron.parallel import collectives as neuron_collectives
        from sglang_neuron.utils.hardware_config import get_logical_nc_config

        from sglang_neuron.models.qwen3_vl_moe.moe_lowc_t1 import ar_enabled

        if self._lowc_rows_resid(x):
            from sglang_neuron.models.qwen3_vl_moe.moe_lowc_bf16 import moe_lowc_bf16

            if h.shape[0] == 2 * x.shape[0]:  # two per-core rows of the attention output (head split)
                h = h[: x.shape[0]] + h[x.shape[0]:]
            weight, fp8 = self.lowc_inputs(x.shape[0])
            out, xs = wrap_nki(moe_lowc_bf16)[get_logical_nc_config()](
                x, self.norm.weight.reshape(1, -1), self.router_weight, weight, eps=self.norm.eps, h=h, **fp8)
            return neuron_collectives.all_reduce(self.attn_tp_group, out.to(x.dtype)), xs
        kernel = wrap_nki(moe_lowc_t1)[get_logical_nc_config()]
        weight, fp8 = self.lowc_inputs(x.shape[0])
        args = (x, self.norm.weight.reshape(1, -1), self.router_weight, weight)
        if ar_enabled() and get_logical_nc_config() == 2 and self.attn_tp_group.world_size > 1:
            from sglang_neuron.backend import stack

            # the kernel also all-reduces over the TP group and adds the residual: (None, the layer's output)
            mesh = tuple(tuple(r for r in cell) for cell in stack.resolve_full_mesh(self.attn_tp_group))
            return None, kernel(*args, eps=self.norm.eps, h=h, ar_mesh=mesh, **fp8)
        out, xs = kernel(*args, eps=self.norm.eps, h=h, **fp8)
        red = neuron_collectives.all_reduce(self.attn_tp_group, out.to(x.dtype))
        if red.shape[0] == 2 * x.shape[0]:  # QWEN3_VL_MOE_T1_NOX: one row a core
            red = red[0:1] + red[1:2]
        return red, xs

    def forward(self, x, real=None):
        from sglang_neuron.models.qwen3_vl_moe import selective
        from sglang_neuron.parallel import collectives as neuron_collectives

        # QWEN3_VL_LOWC_WIDE=1 (moe_lowc_bf16's wide layout): buckets up to 64 rows (LOWC_MAX's default 64)
        wide = os.environ.get("QWEN3_VL_LOWC_WIDE", "0") == "1"
        top = 64 if wide else 16
        if self.lowc and int(os.environ.get(LOWC_MIN_ENV, "8")) <= x.shape[0] <= min(top, int(os.environ.get(LOWC_MAX_ENV, str(top)))) \
                and self.top_k == 8 \
                and self.norm_topk_prob:
            from sglang_neuron.backend.stack import wrap_nki
            from sglang_neuron.models.qwen3_vl_moe.moe_lowc_bf16 import moe_lowc_bf16
            from sglang_neuron.utils.hardware_config import get_logical_nc_config

            kernel = moe_lowc_bf16
            if x.shape[0] == 1 and os.environ.get(LOWC_T1_ENV, "0") == "1":
                from sglang_neuron.models.qwen3_vl_moe.moe_lowc_t1 import moe_lowc_t1 as kernel
            # the bucket is static per graph: this branch is chosen when the graph is traced
            weight, fp8 = self.lowc_inputs(x.shape[0])
            out = wrap_nki(kernel)[get_logical_nc_config()](
                x, self.norm.weight.reshape(1, -1), self.router_weight, weight, eps=self.norm.eps, **fp8)
            out = out.to(x.dtype)
            if out.shape[0] == 2 * x.shape[0]:  # QWEN3_VL_MOE_T1_NOX: one row a core, summed after the all-reduce
                red = neuron_collectives.all_reduce(self.attn_tp_group, out)
                return red[0:1] + red[1:2]
        else:
            out = selective.fused_moe_block(x, gamma=self.norm.weight, eps=self.norm.eps,
                                            router_weight_t=self.router_weight, gate_up=self.gate_up_weight,
                                            down=self.down_weight, top_k=self.top_k, norm_topk_prob=self.norm_topk_prob)
        return neuron_collectives.all_reduce(self.attn_tp_group, out)


class MRotaryEmbedding(RotaryEmbedding):
    """Interleaved M-RoPE: frequency j of the rotary half rotates by the height position when j % 3 == 1 and
    j < 3 * section[1], by the width position when j % 3 == 2 and j < 3 * section[2], else by the time position
    (SGLang's apply_interleaved_rope; Qwen3-VL's mrope_section is [24, 20, 20] over 64 frequencies)."""

    def __init__(self, config: TransformerConfig, section):
        super().__init__(config)
        half = self.inv_freq.shape[0]
        if self.pass_through or sum(section) != half:
            raise ValueError(f"mrope_section {list(section)} does not cover the {half} rotary frequencies")
        axis = torch.zeros(half, dtype=torch.long)
        axis[1:section[1] * 3:3] = 1
        axis[2:section[2] * 3:3] = 2
        self.register_buffer("axis", axis, persistent=False)

    def forward_mrope(self, positions3):
        """positions3 [3, T] -> [T, head_dim / 2] cos and sin in DTYPE."""
        angles = positions3.float().index_select(0, self.axis).t() * self.inv_freq[None, :]
        return angles.cos().to(DTYPE), angles.sin().to(DTYPE)


def mrope_section(hf_config):
    """The checkpoint's interleaved M-RoPE section (text_config.rope_scaling or rope_parameters)."""
    text = getattr(hf_config, "text_config", hf_config)
    scaling = getattr(text, "rope_scaling", None) or getattr(text, "rope_parameters", None) or {}
    section = scaling.get("mrope_section")
    if not section:
        raise ValueError("Qwen3-VL-MoE image input: the checkpoint's text config has no mrope_section")
    if not scaling.get("mrope_interleaved", False):
        raise ValueError("Qwen3-VL-MoE image input: the graphs rotate by the interleaved M-RoPE; this checkpoint's "
                         "mrope_interleaved is not set")
    return [int(x) for x in section]


# deepstack feature i is added after decoder layer i (SGLang's Qwen3-VL-MoE deepstack_embed_to_decoder_layer)
DEEPSTACK_LAYERS = 3


def _spec_aux_layers():
    from sglang_neuron.models.qwen3_vl_moe import eagle3

    return eagle3.AUX_LAYERS


class Qwen3VLMoeTextGraph(Qwen3MoeGraph):
    # set by the host for an image-serving launch: the prefill takes the M-RoPE positions and the image rows
    vision = False

    def __init__(self, config, moe, phase, section=None):
        super().__init__(config, moe, phase)
        if section is not None:
            self.vision = True
            self.rotary_emb = MRotaryEmbedding(config, section)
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

    # QWEN3_VL_SPEC_EAGLE3: the draft head (eagle3.Eagle3Draft), set by the host; its prefill K/V is this graph's
    spec_draft = None

    def in_place_targets(self) -> dict:
        return {} if self.spec_draft is None else self.spec_draft.in_place_targets(self.phase)

    @torch.no_grad()
    def forward(self, input_ids, positions, attn_metadata, sampling_positions, rank, rope_positions=None,
                mrope_positions=None, vision_rows=None, vision_index=None, spec_next_ids=None, spec_carry_row=None):
        if self.spec_draft is not None and self.phase == "prefill" and (not self.vision or spec_next_ids is None):
            raise ValueError("QWEN3_VL_SPEC_EAGLE3: the image-serving prefill with its spec inputs only")
        if not self.vision:
            return super().forward(input_ids, positions, attn_metadata, sampling_positions, rank)
        if self.phase != "prefill":
            return TransformerForCausalLM.forward(self, input_ids, positions, attn_metadata, sampling_positions, rank,
                                                  rope_positions=rope_positions)
        # Qwen3MoeGraph's prefill, with the image splice, the M-RoPE and the deepstack adds
        first = attn_metadata[self.layers[0].self_attn.name]
        if first["block_table_tensor"].shape[0] > 1:
            # a packed prefill (sglang_neuron.prefill_pack): every request's segment ends in padding, which writes
            # the reserved slot 0, and no real token has slot 0
            real = first["slot_mapping"] > 0
        else:
            real = torch.arange(positions.shape[0], device=positions.device) <= torch.argmax(positions)
        if isinstance(vision_rows, (list, tuple)):
            # a packed prefill's images, one [rows + 1, width * 4] block per request: their image rows end to end and
            # one zero row (the host offsets each request's index by its block)
            vision_rows = torch.cat([r[:-1] for r in vision_rows] + [torch.zeros_like(vision_rows[0][-1:])], dim=0)
        hidden = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        width = hidden.shape[-1]
        if os.environ.get(SPLICE_MATMUL_ENV, "1") == "1":
            # a one-hot [T, rows + 1] matmul instead of a row gather (one indirect DMA per row, ~2.5 ms at 2048
            # tokens); exact: one 1.0 per row, fp32 accumulation
            onehot = (vision_index.to(torch.int32).unsqueeze(-1) == torch.arange(
                vision_rows.shape[0], device=vision_index.device, dtype=torch.int32).unsqueeze(0)).to(vision_rows.dtype)
            image = (onehot @ vision_rows).to(hidden.dtype)  # [T, width * 4]
        else:
            image = vision_rows.index_select(0, vision_index.to(torch.int64)).to(hidden.dtype)  # [T, width * 4]
        is_image = (vision_index < vision_rows.shape[0] - 1).unsqueeze(-1)
        hidden = torch.where(is_image, image[:, :width], hidden)
        cos, sin = self.rotary_emb.forward_mrope(mrope_positions)
        if os.environ.get(NORM_RES_ENV, "0") == "1":
            hidden = self._prefill_layers_norm_res(hidden, image, width, cos, sin, attn_metadata, real)
            return self.lm_head(self.norm(hidden.index_select(0, sampling_positions)))
        tp = self.layers[0].self_attn.attn_tp_group
        spec = self.spec_draft is not None
        if spec and os.environ.get(NORM_RES_ENV, "0") == "1":
            raise ValueError("QWEN3_VL_SPEC_EAGLE3: not with the norm-residual prefill")
        if os.environ.get(PREFILL_SP_ENV, "0") == "1" and tp.world_size > 1 and hidden.shape[0] % tp.world_size == 0:
            aux = [] if spec else None
            hidden = self._prefill_layers_sp(hidden, image, width, cos, sin, attn_metadata, real, tp, aux=aux)
            if spec:
                from sglang_neuron.models.qwen3_vl_moe import eagle3
                from sglang_neuron.parallel import collectives as nc

                hid = nc.all_gather(tp, self.spec_draft.features(torch.cat(aux, -1)), dim=0)
                eagle3.prefill_draft(self, self.spec_draft, hid, input_ids, positions, cos, sin, attn_metadata,
                                     sampling_positions, rank, spec_next_ids, spec_carry_row)
            return self.lm_head(self.norm(hidden.index_select(0, sampling_positions)))
        aux = []
        for i, layer in enumerate(self.layers):
            md = attn_metadata[layer.self_attn.name]
            h = layer.self_attn.prefill(layer.input_layernorm(hidden), cos, sin, md)
            hidden = hidden + h
            h = layer.mlp(layer.post_attention_layernorm(hidden), real=real)
            hidden = hidden + h
            if i < DEEPSTACK_LAYERS:
                # zero at text rows (their index reads the zero row)
                hidden = hidden + image[:, width * (i + 1):width * (i + 2)]
            if spec and i in _spec_aux_layers():
                aux.append(hidden)
        if spec:
            from sglang_neuron.models.qwen3_vl_moe import eagle3

            eagle3.prefill_draft(self, self.spec_draft, self.spec_draft.features(torch.cat(aux, -1)), input_ids,
                                 positions, cos, sin, attn_metadata, sampling_positions, rank, spec_next_ids,
                                 spec_carry_row)
        hidden = self.norm(hidden.index_select(0, sampling_positions))
        return self.lm_head(hidden)


    def _prefill_layers_sp(self, hidden, image, width, cos, sin, attn_metadata, real, tp, aux=None):
        """The decoder layers with the residual stream as this rank's block of rows (PREFILL_SP_ENV): attention and the
        MoE take the all-gathered normed rows and return their partial sums reduce-scattered to this rank's rows."""
        from sglang_neuron.parallel import collectives as nc

        rows = hidden.shape[0] // tp.world_size
        res = groups.shard_select(hidden, 0, tp)
        image = groups.shard_select(image, 0, tp) if DEEPSTACK_LAYERS else image

        def scatter(group, tensor, pieces=1):
            if group is not tp:
                raise ValueError("QWEN3_VL_PREFILL_SP: a prefill all-reduce outside the attention TP group")
            return nc.reduce_scatter(tp, tensor, dim=0)

        all_reduce_split = nc.all_reduce_split
        nc.all_reduce_split = scatter
        try:
            for i, layer in enumerate(self.layers):
                xn = nc.all_gather(tp, layer.input_layernorm(res), dim=0)
                h = layer.self_attn.prefill(xn, cos, sin, attn_metadata[layer.self_attn.name])
                res = res + h
                xn = nc.all_gather(tp, layer.post_attention_layernorm(res), dim=0)
                h = layer.mlp(xn, real=real)
                if h.shape[0] != rows:
                    raise ValueError("QWEN3_VL_PREFILL_SP: the MoE did not reduce-scatter its output")
                res = res + h
                if i < DEEPSTACK_LAYERS:
                    res = res + image[:, width * (i + 1):width * (i + 2)]
                if aux is not None and i in _spec_aux_layers():
                    aux.append(res)  # this rank's rows (QWEN3_VL_SPEC_EAGLE3's features)
        finally:
            nc.all_reduce_split = all_reduce_split
        return nc.all_gather(tp, res, dim=0)

    def _prefill_layers_norm_res(self, hidden, image, width, cos, sin, attn_metadata, real):
        """The decoder layers with nkilib's rmsnorm_residual_prefill: each residual add happens as the next norm loads
        its input, which returns the norm and the sum. The deepstack layers keep their separate adds (the image
        feature is added after the layer's sum), and a plain norm follows them."""
        from sglang_neuron.ops.rmsnorm_residual_prefill import rmsnorm_residual_prefill as norm_res

        def nr(x, residual, ln):
            return norm_res(x, gamma=ln.weight, residual=residual, eps=ln.eps, unpadded_hidden_size=width)

        n = len(self.layers)
        residual = hidden
        xn, _ = nr(hidden, None, self.layers[0].input_layernorm)
        for i, layer in enumerate(self.layers):
            h = layer.self_attn.prefill(xn, cos, sin, attn_metadata[layer.self_attn.name])
            xn, residual = nr(h, residual, layer.post_attention_layernorm)
            h = layer.mlp(xn, real=real)
            if i < DEEPSTACK_LAYERS:
                residual = residual + h + image[:, width * (i + 1):width * (i + 2)]
                xn, _ = nr(residual, None, self.layers[i + 1].input_layernorm)
            elif i + 1 < n:
                xn, residual = nr(h, residual, self.layers[i + 1].input_layernorm)
            else:
                residual = residual + h
        return residual


class Qwen3VLRuntime(NeuronModelRuntime):
    """The platform runtime of an image-serving launch: a prefill first runs the request's image through the vision
    graph (once per image; a later chunk of the prompt reuses its rows) and adds the chunk's M-RoPE positions and image
    row index; a decode adds each row's RoPE position (SGLang's M-RoPE decode position)."""

    @property
    def host_input_ids(self):
        # QWEN3_VL_SPEC_EAGLE3: the decode step takes its tokens from its device state, not the token relay; its
        # pending results are the host-ids mode's (a step of any row count, no fixed token width)
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        return getattr(self, "graphs", None) == "decode" and eagle3.enabled()

    def run_prefill(self, fb, md, bucket=None, pp_proxy=None):
        from sglang_neuron.models.qwen3_vl_moe import vision

        n = int(md.num_tokens)
        if self.sgl_model.spec_draft is not None:
            # QWEN3_VL_SPEC_EAGLE3: the chunk's next tokens, from the worker (neuron_eagle3), by request row
            from sglang_neuron.models.qwen3_vl_moe import eagle3

            row = int(fb.req_pool_indices.reshape(-1)[0])
            md.spec_row, md.spec_next = row, eagle3.PREFILL_NEXT.pop(row, None)
            if md.spec_next is None or len(md.spec_next) != n:
                raise RuntimeError(f"{eagle3.DRAFT_ENV}: no next tokens for the {n}-token prefill of request row {row}")
        if not hasattr(self.sgl_model.vision, "serving_capture"):
            self.sgl_model.vision.serving_capture = self._decode_serving_capture("vision")
        if md.batch_size > 1:
            # a packed prefill (sglang_neuron.prefill_pack): each request's rows and its own chunk's index
            mms = list(getattr(fb, "mm_inputs", None) or [])
            positions = md.positions[:n].to("cpu", torch.long)
            md.vl_rows, md.vl_index, off = [], [], 0
            for j, nj in enumerate(md.extend_lens):
                rows, index = vision.chunk_vision_inputs(self.sgl_model.vision, mms[j] if j < len(mms) else None,
                                                         positions[off:off + nj])
                md.vl_rows.append(rows)
                md.vl_index.append(index)
                off += nj
        else:
            mm = (getattr(fb, "mm_inputs", None) or [None])[0]
            md.vl_rows, md.vl_index = vision.chunk_vision_inputs(self.sgl_model.vision, mm,
                                                                 md.positions[:n].to("cpu", torch.long))
        mrope = getattr(fb, "mrope_positions", None)
        md.vl_mrope = (mrope.to("cpu", torch.long)[:, :n] if mrope is not None
                       else md.positions[:n].to("cpu", torch.long).unsqueeze(0).expand(3, -1))
        return super().run_prefill(fb, md, bucket, pp_proxy=pp_proxy)

    def run_decode(self, fb, md, bucket, context=None, pp_proxy=None):
        mrope = getattr(fb, "mrope_positions", None)
        n = int(md.batch_size)
        md.vl_rope = mrope[0].to("cpu", torch.long)[:n] if mrope is not None else None
        return super().run_decode(fb, md, bucket, context, pp_proxy=pp_proxy)

    def build_model_inputs(self, md, token_ids, bucket, temperatures=None, token_plan=None, seeds=None, filters=None,
                           *, context=None) -> dict:
        from sglang_neuron.backend.device_io import upload_many
        from sglang_neuron.model_executor.runtime_init import neuron_device

        # an image token's id is SGLang's hash pad value, past the vocabulary: embed id 0 (the graph replaces its row)
        vocab = self.sgl_model.model_graph.config.vocab_size
        token_ids = torch.where((token_ids < 0) | (token_ids >= vocab), torch.zeros_like(token_ids), token_ids)
        out = super().build_model_inputs(md, token_ids, bucket, temperatures, token_plan, seeds, filters,
                                         context=context)
        n = int(md.num_tokens) if md.is_prefill else int(md.batch_size)
        positions = md.positions[:n].to("cpu", torch.long)
        encoder = self.sgl_model.vision
        if md.is_prefill and self.is_pack_bucket(bucket):
            mrope_d, index_d, rows = self._packed_vision_inputs(md, positions, bucket, encoder)
            out.update(mrope_positions=mrope_d, vision_rows=rows, vision_index=index_d)
        elif md.is_prefill:
            T = bucket
            mrope = getattr(md, "vl_mrope", None)
            if mrope is None:  # warm-up or an idle rank: text positions
                mrope = positions.unsqueeze(0).expand(3, -1)
            mrope_t = torch.empty((3, T), dtype=torch.long)
            mrope_t[:, :n] = mrope
            mrope_t[:, n:] = mrope[:, n - 1:n] if n else 0
            index = torch.full((T,), encoder.rows, dtype=torch.int32)
            chunk_index = getattr(md, "vl_index", None)
            if chunk_index is not None:
                index[:n] = chunk_index
            rows = getattr(md, "vl_rows", None)
            spec = self.sgl_model.spec_draft is not None
            if spec:
                from sglang_neuron.models.qwen3_vl_moe import eagle3

                nxt = torch.full((T,), -1, dtype=torch.int32)
                given = getattr(md, "spec_next", None)
                if given is not None:
                    nxt[:n] = torch.as_tensor(given, dtype=torch.int32)
                carry = torch.tensor([getattr(md, "spec_row", eagle3.scratch_row())], dtype=torch.int32)
            ups = upload_many([mrope_t, index] + ([nxt, carry] if spec else []), neuron_device())
            mrope_d, index_d = ups[:2]
            out.update(mrope_positions=mrope_d, vision_rows=encoder.zeros() if rows is None else rows,
                       vision_index=index_d)
            if spec:
                out.update(spec_next_ids=ups[2], spec_carry_row=ups[3])
        elif "rope_positions" not in out:
            (out["rope_positions"],) = upload_many([self._decode_rope(md, bucket, n)], neuron_device())
        return out

    def _packed_vision_inputs(self, md, positions, bucket, encoder):
        """A packed prefill's M-RoPE positions, image row index and image blocks (sglang_neuron.prefill_pack): request
        j at segment j, its image rows at block j of the graph's concatenated rows, text rows at the last (zero) row."""
        from sglang_neuron.backend.device_io import upload_many
        from sglang_neuron.model_executor.runtime_init import neuron_device

        seg = self.pack_segment()
        k, n = bucket // seg, int(md.num_tokens)
        lens = md.extend_lens or [n]
        mrope = getattr(md, "vl_mrope", None)
        if mrope is None:  # warm-up: text positions
            mrope = positions.unsqueeze(0).expand(3, -1)
        rows_r = encoder.rows
        mrope_t = torch.zeros((3, bucket), dtype=torch.long)
        index = torch.full((bucket,), k * rows_r, dtype=torch.int32)
        chunk_index = getattr(md, "vl_index", None)
        chunk_rows = getattr(md, "vl_rows", None)
        # one distinct tensor per segment: the compiled graph's guards cover which inputs alias, so the warm-up's
        # blocks and every served pack's must alias alike (none do)
        zeros = getattr(self, "_pack_zero_blocks", None)
        if zeros is None or len(zeros) < k:
            zeros = self._pack_zero_blocks = [encoder.zeros().clone() for _ in range(k)]
        blocks, off = [], 0
        for j in range(k):
            a = j * seg
            if j >= len(lens):
                blocks.append(zeros[j])
                continue
            nj = int(lens[j])
            mrope_t[:, a:a + nj] = mrope[:, off:off + nj]
            mrope_t[:, a + nj:a + seg] = mrope[:, off + nj - 1:off + nj]
            if chunk_index is not None:
                local = chunk_index[j]
                index[a:a + nj] = torch.where(local < rows_r, local + j * rows_r, torch.full_like(local, k * rows_r))
            rows = chunk_rows[j] if chunk_rows is not None else None
            if rows is None or rows is encoder.zeros():
                rows = zeros[j]
            elif any(rows is b for b in blocks):
                rows = rows.clone()  # one image in two requests of the pack
            blocks.append(rows)
            off += nj
        mrope_d, index_d = upload_many([mrope_t, index], neuron_device())
        return mrope_d, index_d, blocks

    def _decode_rope(self, md, bucket, n):
        """A decode's RoPE positions padded to the bucket: SGLang's M-RoPE-shifted position, else the text position."""
        rope = torch.zeros(bucket, dtype=torch.long)
        shifted = getattr(md, "vl_rope", None)
        rope[:n] = md.positions[:n].to("cpu", torch.long) if shifted is None else shifted
        return rope

    def decode_extra_hosts(self, md, bucket, n):
        # QWEN3_VL_ROPE_ONE_UPLOAD=1: the decode's RoPE positions go up with the step's other inputs (one upload_many
        # a step, not two)
        out = {}
        if os.environ.get("QWEN3_VL_ROPE_ONE_UPLOAD", "0") == "1":
            out["rope_positions"] = self._decode_rope(md, bucket, n)
        if self.sgl_model.spec_draft is not None:
            # QWEN3_VL_SPEC_EAGLE3: each row's drafts (-1: none) and carry row; padding: no drafts, the scratch row
            from sglang_neuron.models.qwen3_vl_moe import eagle3

            ctrl = eagle3.pad_control(bucket, eagle3.drafts_for(bucket))
            rows = torch.full((bucket,), eagle3.scratch_row(), dtype=torch.int32)
            given = getattr(md, "spec_inputs", None)
            if given is not None:
                ctrl[:n], rows[:n] = given
            out.update(spec_ctrl=ctrl, spec_rows=rows)
        return out

    def _spec_known_rows(self, req_rows) -> list:
        """QWEN3_VL_SPEC_GRAMMAR_DRAFTS: whether the host can read each request's device drafts: it was in the last
        decode step and has not been prefilled since."""
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        last = getattr(self, "_spec_last", None)
        prev = set() if last is None else set(last[1])
        prev -= eagle3.PREFILLED
        return [int(r) in prev for r in req_rows]

    def _grammar_input(self, md, rows: int, dev):
        # QWEN3_VL_SPEC_GRAMMAR_DRAFTS: the speculative decode's mask has a row per verify row (k + 1 a request)
        if self.sgl_model.spec_draft is not None and not md.is_prefill:
            from sglang_neuron.models.qwen3_vl_moe import eagle3

            if eagle3.grammar_drafts():
                rows *= eagle3.drafts_for(rows) + 1
            bitmask = getattr(md, "grammar_bitmask", None)
            if (eagle3.grammar_lean() and bitmask is not None and not getattr(md, "grammar_placeholder", False)
                    and dev is not None and getattr(dev, "type", str(dev)) != "cpu"):
                # QWEN3_VL_SPEC_GRAMMAR_LEAN=1: the shard into a fixed device buffer of its shape (3 a shape, each
                # rewritten only after the graph that read it finished; run_spec_step marks it used at the launch)
                from sglang_neuron import sampling
                from sglang_neuron.backend import device_io

                width = -(-self.vocab_size // self.model_tp_size)
                host = sampling.grammar_shard_mask(bitmask, rows, self.model_tp_rank * width, width)
                rings = self.__dict__.setdefault("_spec_mask_rings", {})
                ring = rings.get(rows)
                if ring is None:
                    ring = rings[rows] = device_io.UploadRing((rows, width), torch.uint8, dev, size=3)
                self._spec_mask_ring = ring
                return ring.put(host)
        return super()._grammar_input(md, rows, dev)

    def _note_spec_grammar(self, fb, md, req_rows, known, ctrl, k) -> None:
        """QWEN3_VL_SPEC_GRAMMAR_DRAFTS: the batch's grammar bitmask [n * (k + 1), words], a row per verify row: each
        grammar request's grammar advanced over its drafts (read from the last decode step's state output) before the
        row, by SGLang's own speculative mask fill over a chain (spec_utils.generate_token_bitmask, which rolls the
        grammar back). A draft the grammar refuses ends the chain: the rows after it stay unmasked, and the run cannot
        accept past it (the masked target never equals it). A request without known drafts masks its first row."""
        import types
        from sglang.srt.speculative.spec_utils import generate_token_bitmask
        from sglang_neuron.backend import device_io
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        md.grammar_bitmask = None
        if not self._device_grammar:
            return
        si = fb.sampling_info
        grammars = getattr(si, "grammars", None) or []
        n, Q = len(req_rows), k + 1
        pending, prev_rows, prev_k = self._spec_last if self._spec_last is not None else (None, [], 0)
        if eagle3.grammar_lean() and eagle3.grammar_row_split():
            if self._note_spec_grammar_lean(si, grammars, md, req_rows, known, ctrl, k, pending, prev_rows, prev_k):
                return
        drafts = torch.full((n, k), -1, dtype=torch.long)
        if any(known):
            dbg = device_io.readback(pending.outputs["spec_debug"], pending.launch_event)
            new = dbg[:len(prev_rows), 1].to(torch.long)  # each request's state after that step: L, token, drafts
            at = {int(r): i for i, r in enumerate(prev_rows)}
            for i, r in enumerate(req_rows):
                if known[i] and int(ctrl[i, 0]) == eagle3.CTRL_DEVICE:
                    d = new[at[int(r)], eagle3.STATE_COLUMNS:eagle3.STATE_COLUMNS + min(k, prev_k)]
                    drafts[i, :d.shape[0]] = d
        nxt = torch.full((n, Q), -1, dtype=torch.long)
        for j in range(k):
            ok = drafts[:, j] >= 0
            if j > 0:
                ok &= nxt[:, j - 1] >= 0
            nxt[:, j] = torch.where(ok, torch.full_like(ok, j + 1, dtype=torch.long), nxt[:, j])
        tokens = torch.cat([torch.zeros(n, 1, dtype=torch.long), drafts.clamp(min=0)], 1)
        reqs = [types.SimpleNamespace(grammar=g if g is not None and not g.finished else None) for g in grammars]
        sibling = torch.full((n, Q), -1, dtype=torch.long)
        if eagle3.grammar_row_split() and any(r.grammar is not None for r in reqs):
            # QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT=1: request j's Q rows filled by TP rank j % size into shared memory, as
            # generate_token_bitmask fills them (traverse_tree over its chain on rows that start all allowed)
            from sglang.srt.speculative.spec_utils import traverse_tree
            from sglang_neuron import grammar_rows

            shared = getattr(self, "_spec_grammar_rows", None)
            if shared is None:
                words = -(-int(si.vocab_size) // 32)
                most = int(self.buckets.num_seqs_buckets[-1]) * (eagle3.drafts_for(1) + 1)
                shared = self._spec_grammar_rows = grammar_rows.SharedGrammarRows(
                    self.tp_group.cpu_group, self.tp_rank, self.tp_size, max(64, most), words)

            def write(j, part):
                if j < n and reqs[j].grammar is not None:
                    traverse_tree(nxt[j], sibling[j], tokens[j], reqs[j].grammar, part, vocab_size=si.vocab_size)

            md.grammar_bitmask = shared.fill_groups(n * Q, Q, write)
        if eagle3.grammar_late_mask_check():
            self._spec_late_chains = [list(c) for c in chains]  # (test) the poison dump of the next step reads them
            if eagle3.grammar_row_split_check():
                # (test) SGLang's own fill of the same rows beside the split one: the bitmasks must be equal
                ref, _ = generate_token_bitmask(reqs, nxt, sibling, tokens, si.vocab_size)
                seen = self.__dict__.setdefault("_spec_split_check", [0, 0])
                seen[0] += 1
                if not torch.equal(ref, md.grammar_bitmask):
                    seen[1] += 1
                    if seen[1] <= 10:
                        rows = (ref != md.grammar_bitmask).any(1).nonzero().flatten().tolist()
                        logging.getLogger(__name__).warning("[eagle3] grammar row split check: step %d differs in "
                                                            "rows %s of %d", seen[0], rows, n * Q)
                if seen[0] % 500 == 0:
                    logging.getLogger(__name__).info("[eagle3] grammar row split check: %d of %d steps differ",
                                                     seen[1], seen[0])
            return
        mask, _ = generate_token_bitmask(reqs, nxt, sibling, tokens, si.vocab_size)
        md.grammar_bitmask = mask

    def _note_spec_grammar_lean(self, si, grammars, md, req_rows, known, ctrl, k, pending, prev_rows, prev_k) -> bool:
        """QWEN3_VL_SPEC_GRAMMAR_LEAN=1 under QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT: _note_spec_grammar's split fill with each
        request's draft chain as ints (the drafts up to the first missing one) and eagle3.fill_chain. False (nothing
        done) for a batch without a live grammar, which takes the general path."""
        from sglang_neuron import grammar_rows
        from sglang_neuron.backend import device_io
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        live = [g if g is not None and not g.finished else None for g in grammars]
        if all(g is None for g in live):
            return False
        n, Q = len(req_rows), k + 1
        chains = [()] * n
        glog = eagle3.grammar_log_dir()
        states = None
        if any(known):
            dbg = device_io.readback(pending.outputs["spec_debug"], pending.launch_event)
            cols = min(k, prev_k)
            if eagle3.grammar_late_mask():
                self._late_mask_note(dbg[:len(prev_rows), 1, 1].tolist(), dbg[:len(prev_rows)])
            if glog:
                # (test) QWEN3_VL_SPEC_GRAMMAR_LOG: each request's state (L, last token) after the last step
                states = dbg[:len(prev_rows), 1, :eagle3.STATE_COLUMNS].tolist()
            new = dbg[:len(prev_rows), 1, eagle3.STATE_COLUMNS:eagle3.STATE_COLUMNS + cols].tolist()
            at = {int(r): i for i, r in enumerate(prev_rows)}
            device = ctrl[:n, 0].tolist()
            for i, r in enumerate(req_rows):
                if known[i] and device[i] == eagle3.CTRL_DEVICE:
                    chain = []
                    for tok in new[at[int(r)]]:
                        if tok < 0:
                            break
                        chain.append(int(tok))
                    chains[i] = chain
        shared = getattr(self, "_spec_grammar_rows", None)
        if shared is None:
            words = -(-int(si.vocab_size) // 32)
            most = int(self.buckets.num_seqs_buckets[-1]) * (eagle3.drafts_for(1) + 1)
            shared = self._spec_grammar_rows = grammar_rows.SharedGrammarRows(
                self.tp_group.cpu_group, self.tp_rank, self.tp_size, max(64, most), words)
        vocab = si.vocab_size
        logged = [] if glog else None

        def write(j, part):
            if j < n and live[j] is not None:
                taken = eagle3.fill_chain(live[j], part, chains[j], vocab)
                if logged is not None:
                    logged.append((j, taken))

        md.grammar_bitmask = shared.fill_groups(n * Q, Q, write)
        if eagle3.grammar_late_mask_check():
            self._spec_late_chains = [list(c) for c in chains]  # (test) the poison dump of the next step reads them
        if logged is not None:
            self._spec_grammar_log(glog, req_rows, prev_rows, states, chains, logged)
        if eagle3.grammar_row_split_check():
            # (test) SGLang's own fill of the same rows beside the lean split one: the bitmasks must be equal
            import types
            from sglang.srt.speculative.spec_utils import generate_token_bitmask

            nxt = torch.full((n, Q), -1, dtype=torch.long)
            tokens = torch.zeros((n, Q), dtype=torch.long)
            for i, chain in enumerate(chains):
                for j, tok in enumerate(chain):
                    nxt[i, j] = j + 1
                    tokens[i, j + 1] = tok
            reqs = [types.SimpleNamespace(grammar=g) for g in live]
            ref, _ = generate_token_bitmask(reqs, nxt, torch.full((n, Q), -1, dtype=torch.long), tokens, vocab)
            seen = self.__dict__.setdefault("_spec_split_check", [0, 0])
            seen[0] += 1
            if not torch.equal(ref, md.grammar_bitmask):
                seen[1] += 1
                if seen[1] <= 10:
                    rows = (ref != md.grammar_bitmask).any(1).nonzero().flatten().tolist()
                    logging.getLogger(__name__).warning("[eagle3] grammar lean check: step %d differs in rows %s of "
                                                        "%d", seen[0], rows, n * Q)
            if seen[0] % 500 == 0:
                logging.getLogger(__name__).info("[eagle3] grammar lean check: %d of %d steps differ", seen[1],
                                                 seen[0])
        return True

    def _spec_grammar_log(self, glog, req_rows, prev_rows, states, chains, logged) -> None:
        """(test) QWEN3_VL_SPEC_GRAMMAR_LOG: this rank's requests' rows of the step, buffered, appended every 64 steps:
        step, request row, L and last token after the last step (-1 if unknown), first draft (-1: none), drafts the
        grammar took (-2: grammar terminated)."""
        buf = self.__dict__.setdefault("_spec_glog", [0, []])
        buf[0] += 1
        at = {int(r): i for i, r in enumerate(prev_rows)} if states is not None else {}
        for j, taken in logged:
            r = int(req_rows[j])
            st = states[at[r]] if r in at else (-1, -1)
            d = chains[j][0] if chains[j] else -1
            buf[1].append(f"{buf[0]}\t{r}\t{int(st[0])}\t{int(st[1])}\t{int(d)}\t{taken}\n")
        if buf[0] % 64 == 0 and buf[1]:
            with open(os.path.join(glog, f"glog_rank{self.tp_rank}.tsv"), "a") as f:
                f.writelines(buf[1])
            buf[1] = []

    def _late_mask_ring(self, bucket: int, dev):
        """QWEN3_VL_SPEC_GRAMMAR_LATE_MASK: the late-write ring of this bucket's mask shape and its poison (only
        eagle3.LATE_MASK_POISON allowed), or None where the mask is not a device buffer (CPU mode, LEAN or ROW_SPLIT
        off): that step takes the usual path."""
        from sglang_neuron.backend import device_io
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        if not (eagle3.grammar_lean() and eagle3.grammar_row_split() and device_io.on_device()
                and dev is not None and getattr(dev, "type", str(dev)) != "cpu"):
            return None
        rows = bucket * (eagle3.drafts_for(bucket) + 1) if eagle3.grammar_drafts() else bucket
        rings = self.__dict__.setdefault("_spec_late_rings", {})
        got = rings.get(rows)
        if got is None:
            width = -(-self.vocab_size // self.model_tp_size)
            poison = torch.zeros(rows, width, dtype=torch.uint8)
            at = eagle3.LATE_MASK_POISON - self.model_tp_rank * width
            if 0 <= at < width:
                poison[:, at] = 1
            got = rings[rows] = (device_io.LateWriteRing((rows, width), torch.uint8, dev), poison)
            counts = self.__dict__.setdefault("_spec_late_warm", {})
            counts[rows] = 0
            eagle3.gc_passes()  # the GC pass log a late step's warning reads, from now on
        # a shape's first LATE_MASK_WARM grammar steps take the usual path: its first steps' host path (first fills,
        # the direct submit's bind and shadow steps) outran the sampler's read in the first serving test
        counts = self._spec_late_warm
        if counts[rows] < eagle3.LATE_MASK_WARM:
            counts[rows] += 1
            return None
        if counts[rows] == eagle3.LATE_MASK_WARM:
            counts[rows] += 1
            eagle3.late_mask_gc()  # QWEN3_VL_SPEC_GRAMMAR_LATE_MASK_GC, once a shape leaves its warm-up
        return got

    def _late_mask_write(self, ring, md, bucket: int, n: int, k: int) -> None:
        """QWEN3_VL_SPEC_GRAMMAR_LATE_MASK: the step's mask shard, as _grammar_input would upload it, written into the
        launched step's buffer."""
        from sglang_neuron import sampling
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        rows, width = ring.shape
        bitmask = getattr(md, "grammar_bitmask", None)
        host = (torch.ones(rows, width, dtype=torch.uint8) if bitmask is None
                else sampling.grammar_shard_mask(bitmask, rows, self.model_tp_rank * width, width))
        delay = os.environ.get("QWEN3_VL_SPEC_GRAMMAR_LATE_MASK_DELAY_MS", "0") or "0"
        if delay.startswith("file:"):
            # (test) the delay read from the file at every step (0 while it is missing)
            try:
                with open(delay[len("file:"):]) as f:
                    delay = f.read().strip() or "0"
            except OSError:
                delay = "0"
        delay = float(delay)
        if delay > 0:
            import time

            time.sleep(delay / 1e3)
        ring.write(host)
        if eagle3.grammar_late_mask_check():
            # (test) what the poison dump of the next step compares: the host's mask, its buffer and the fill's chains
            self._spec_late_dump = (host.clone(), ring, ring.current, getattr(self, "_spec_late_chains", None))
            # (test) the buffer holds the host's mask; no live grammar request's first row allows the poison
            seen = self.__dict__.setdefault("_spec_late_check", [0, 0, 0])
            seen[0] += 1
            if not torch.equal(ring.read(), host):
                seen[1] += 1
                if seen[1] <= 10:
                    logging.getLogger(__name__).warning("[eagle3] late mask check: step %d's buffer differs from "
                                                        "the host's mask", seen[0])
            at = eagle3.LATE_MASK_POISON - self.model_tp_rank * width
            if bitmask is not None and 0 <= at < width:
                Q = rows // bucket
                seen[2] += int(sum(int(host[j * Q, at]) for j in range(n)
                                   if j < bitmask.shape[0] // Q and not bool(bitmask[j * Q].eq(-1).all())))
            if seen[0] % 500 == 0:
                logging.getLogger(__name__).info("[eagle3] late mask check: %d of %d buffers differ, %d grammar rows "
                                                 "allow the poison token", seen[1], seen[0], seen[2])

    def _late_mask_start(self, before, t_pre: float) -> float:
        """QWEN3_VL_SPEC_GRAMMAR_LATE_MASK: a host time before which the launched step did not start on the device:
        the last time the graph before it was polled unfinished (the step runs after it), or the launch's own start.
        Polled with short sleeps (the GIL stays free for the result copy); the barrier waits for that graph anyway."""
        import time

        start = t_pre
        if before is None:
            return start
        while True:
            t = time.perf_counter()
            if before.query():
                return start
            start = max(start, t)
            time.sleep(5e-5)

    def _late_mask_redo_needed(self, bucket: int, n: int, t_start: float, marks) -> bool:
        """QWEN3_VL_SPEC_GRAMMAR_LATE_MASK: whether any rank's mask write may have landed after its graph read the
        mask: its write ended more than the bucket's safe offset (eagle3.late_mask_safe_ms) after the step could have
        started. Every rank takes the answer of all (one all-reduce): a late rank's poisoned shard changes every
        rank's tokens. Late steps are logged with their host timeline and the GC passes inside it."""
        import torch.distributed as dist

        from sglang_neuron.models.qwen3_vl_moe import eagle3

        offset = (marks[-1] - t_start) * 1e3
        # (test) the poison check of the next step logs it, with the write's end and the previous graph's observed
        # end after this rank's launch start
        self._spec_late_offset = (bucket, n, offset, (marks[-1] - marks[0]) * 1e3, (t_start - marks[0]) * 1e3)
        if eagle3.grammar_late_mask_check():
            # (test) every rank's start bound and write end (perf_counter: CLOCK_MONOTONIC, one clock for the host's
            # ranks): the start skew and the latest write after the earliest start, which the poison check logs
            mine = torch.tensor([t_start, marks[-1], marks[0]], dtype=torch.float64)
            every = [torch.zeros_like(mine) for _ in range(self.tp_size)]
            dist.all_gather(every, mine, group=self.tp_group.cpu_group)
            every = torch.stack(every)
            self._spec_late_skew = (float(every[:, 0].max() - every[:, 0].min()) * 1e3,
                                    float(every[:, 1].max() - every[:, 0].min()) * 1e3,
                                    float(every[:, 2].max() - every[:, 2].min()) * 1e3)
        safe = eagle3.late_mask_safe_ms(bucket)
        flag = torch.tensor([1 if offset > safe else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.tp_group.cpu_group)
        redo = bool(flag.item())
        st = self.__dict__.setdefault("_spec_late_stats", {"steps": 0, "redo": 0, "own": 0, "offsets": []})
        st["steps"] += 1
        st["offsets"].append(offset)
        if redo:
            st["redo"] += 1
        if offset > safe:
            st["own"] += 1
            t_pre, t_launched, t_seen, t_barrier, t_fill, t_written = marks
            gcs = [f"gen{g} {(a - t_pre) * 1e3:.2f}+{(b - a) * 1e3:.2f}ms" for a, b, g in eagle3.gc_passes()
                   if b >= t_pre and a <= t_written]
            logging.getLogger(__name__).warning(
                "[eagle3] late mask: redo (rank late) bucket %d requests %d offset %.2f ms > safe %.2f: launch %.2f, "
                "previous graph done %.2f after launch start (seen %.2f), barrier %.2f, fill %.2f, write %.2f; gc %s",
                bucket, n, offset,
                safe, (t_launched - t_pre) * 1e3, (t_start - t_pre) * 1e3, (t_seen - t_pre) * 1e3,
                (t_barrier - t_seen) * 1e3, (t_fill - t_barrier) * 1e3, (t_written - t_fill) * 1e3,
                ", ".join(gcs) or "none")
        if st["steps"] % 2000 == 0:
            import numpy as np

            o = np.asarray(st["offsets"])
            st["offsets"] = []
            if self.tp_rank != 0:
                return redo
            logging.getLogger(__name__).info(
                "[eagle3] late mask: %d steps, %d redone (%d with this rank late); write offset p50 %.2f p99 %.2f "
                "p99.9 %.2f max %.2f ms", st["steps"], st["redo"], st["own"], np.percentile(o, 50),
                np.percentile(o, 99), np.percentile(o, 99.9), o.max())
        return redo

    def _late_mask_redo(self, res, kwargs, md, bucket: int, n: int, k: int, ctrl, req_rows, dev):
        """QWEN3_VL_SPEC_GRAMMAR_LATE_MASK: the step again, after the late one finished, with its mask uploaded before
        the launch; nothing of the late step reaches SGLang. Each request's state in comes from the control (the state
        the late step read, from its state output; a seeded request is seeded again) and its carry row is written back
        as the step before left it, so the redo reads what the late step read and recomputes the K/V it wrote. The
        late step's result is dropped."""
        from sglang_neuron.backend import device_io
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        pending = res.neuron_pending_sample
        pending.launch_event.synchronize()
        st_in = device_io.readback(pending.outputs["spec_debug"], pending.launch_event)[:n, 0].to(torch.int32)
        new = ctrl[:n].clone()
        fresh = new[:, 0] != eagle3.CTRL_SEED
        new[fresh, 0] = eagle3.CTRL_FRESH
        new[fresh, 1:] = st_in[fresh]
        # the carry rows the late step overwrote
        dr = self.sgl_model.spec_draft
        src = self.__dict__.get("_spec_carry_src", {})
        restored = 0
        hosts = {}
        for i in fresh.nonzero().flatten().tolist():
            got = src.get(int(req_rows[i]))
            if got is None or got[0] is None:
                continue
            tensor, j = got
            host = hosts.get(id(tensor))
            if host is None:
                host = hosts[id(tensor)] = device_io.read_tensor(tensor)
            device_io.write_row(dr.carry, int(req_rows[i]), host[j])
            restored += 1
        full = eagle3.pad_control(bucket, k)
        full[:n] = new
        kw = dict(kwargs)
        kw["spec_ctrl"] = device_io.upload(full.to(kwargs["spec_ctrl"].dtype), kwargs["spec_ctrl"].device)
        kw["sampling_vocab_mask"] = self._grammar_input(md, bucket, dev)
        seen = self.__dict__.setdefault("_spec_late_redone", [0])
        seen[0] += 1
        if self.tp_rank == 0 and (seen[0] <= 50 or seen[0] % 100 == 0):
            logging.getLogger(__name__).info("[eagle3] late mask: step redone (%d so far), %d of %d carry rows "
                                             "restored", seen[0], restored, int(fresh.sum()))
        return self._run(kw, n_real=n, phase="decode")

    def _late_mask_note(self, last_tokens, dbg=None) -> None:
        """QWEN3_VL_SPEC_GRAMMAR_LATE_MASK: the last step's state readback; a request whose last token is the poison
        token sampled a row the mask write reached too late."""
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        seen = self.__dict__.setdefault("_spec_late_seen", [0, 0])
        seen[0] += 1
        bad = sum(1 for t in last_tokens if int(t) == eagle3.LATE_MASK_POISON)
        if eagle3.grammar_late_mask_check():
            # (test) every step's write offset on this rank and whether it read the poison: the delay scans' read point
            last = getattr(self, "_spec_late_offset", None)
            if last is not None:
                skew = getattr(self, "_spec_late_skew", (-1.0, -1.0, -1.0))
                logging.getLogger(__name__).info("[eagle3] late mask offset: bucket %d requests %d offset %.3f poison %d "
                                                 "start skew %.3f latest write after earliest start %.3f launch skew "
                                                 "%.3f write after launch start %.3f previous done after launch "
                                                 "start %.3f", last[0], last[1], last[2], bad, skew[0], skew[1],
                                                 skew[2], last[3], last[4])
        if bad and dbg is not None and eagle3.grammar_late_mask_check():
            self._late_mask_dump(dbg)
        if bad:
            seen[1] += 1
            if seen[1] <= 20 or seen[1] % 100 == 0 or eagle3.grammar_late_mask_check():
                logging.getLogger(__name__).warning("[eagle3] late mask: step %d sampled the poison token in %d "
                                                    "rows (%d late steps): WRONG TOKENS reached the result",
                                                    seen[0], bad, seen[1])
        if seen[0] % 2000 == 0 and self.tp_rank == 0:
            logging.getLogger(__name__).info("[eagle3] late mask: %d late of %d steps", seen[1], seen[0])

    def _late_mask_dump(self, dbg) -> None:
        """(test) QWEN3_VL_SPEC_GRAMMAR_LATE_MASK=check, a step that sampled the poison: this rank's view of it (the
        step's state in and out, the drafts its mask fill assumed, its mask rows' allowed counts and poison bit, and
        whether its buffer still holds the host's mask once the step has finished)."""
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        got = getattr(self, "_spec_late_dump", None)
        log = logging.getLogger(__name__)
        if got is None:
            log.warning("[eagle3] late mask dump: no late write recorded")
            return
        host, ring, slot, chains = got
        now = torch.empty_like(host)
        ring._io(ring.slots[slot], now, write=False)
        width = host.shape[1]
        at = eagle3.LATE_MASK_POISON - self.model_tp_rank * width
        rows = [(int(host[r].sum()), int(host[r, at]) if 0 <= at < width else -1) for r in range(min(6, host.shape[0]))]
        log.warning("[eagle3] late mask dump: model rank %d (poison column %d), slot %d now equals host %s (rows "
                    "differing %s); state in %s out %s; chains %s; host rows (allowed, poison) %s", self.model_tp_rank,
                    at, slot, bool(torch.equal(now, host)), (now != host).any(1).nonzero().flatten().tolist()[:8],
                    dbg[:, 0].tolist(), dbg[:, 1].tolist(), chains, rows)

    def run_spec_step(self, req_rows, lengths, rope_deltas, req_to_token, alloc_lens, sampling_info=None,
                      no_drafts=None, grammar_barrier=None, seeds=None):
        """Launch one QWEN3_VL_SPEC_EAGLE3 verify step of n requests: their request rows, the lengths the host has
        committed (a step still in flight adds up to k + 1 more, which the device knows: eagle3's step state) and RoPE
        shifts (M-RoPE: the shifted position less the text position), from SGLang's req_to_token and allocated lengths.
        ``seeds``: on a split-serving decode, each request's (last token, its prompt's last slot) where this server did
        not prefill it and runs its first step (eagle3.CTRL_SEED), else None.
        Returns the step's result (pending under async execution: its tokens [n, width], -1 after the accepted)."""
        from sglang_neuron.attention.backend import NeuronForwardMetadata
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        n = len(req_rows)
        page = self.block_size
        lens = torch.as_tensor(lengths, dtype=torch.long)
        alloc = torch.as_tensor(alloc_lens, dtype=torch.long)
        bucket = self.buckets.seqs_bucket(n)
        k = eagle3.drafts_for(bucket)
        # with a step in flight the device's length is up to L + k + 1: its verify rows reach L + 2k, within SGLang's
        # reserve of 2k + 1; the draft chain's last rows can pass it, and the table's trailing -1 block sends those to
        # page 0 (the next step rewrites those draft rows before it reads them)
        if bool((alloc < lens + 2 * k + 1).any()):
            raise RuntimeError(f"{eagle3.DRAFT_ENV}: a request has {alloc.tolist()} slots for lengths {lens.tolist()}")
        blocks = int((alloc.max() + page - 1) // page) + 1
        table = torch.full((n, blocks), -1, dtype=torch.int32)
        for i, row in enumerate(req_rows):
            nb = int((alloc[i] + page - 1) // page)
            table[i, :nb] = (req_to_token[int(row)][0:nb * page:page] // page).to(torch.int32)
        md = NeuronForwardMetadata(is_prefill=False, batch_size=n, num_tokens=n, block_table=table,
                                   slot_mapping=torch.zeros(n, dtype=torch.long), seq_lens=lens + 3 * k + 1,
                                   positions=lens - 1, cached_seq_len=0)
        md.vl_rope = lens - 1 + torch.as_tensor(rope_deltas, dtype=torch.long)
        ctrl = eagle3.pad_control(n, k)
        ctrl[:, 0] = eagle3.CTRL_DEVICE  # every request's state is the device's
        # the drafts the last decode step left for each request (QWEN3_VL_SPEC_GRAMMAR_DRAFTS, a grammar batch)
        known = self._spec_known_rows(req_rows) if no_drafts is not None and eagle3.grammar_drafts() else None
        if no_drafts is not None:
            unknown = torch.as_tensor(no_drafts, dtype=torch.bool)
            if known is not None:
                unknown &= ~torch.as_tensor(known, dtype=torch.bool)
            ctrl[unknown, 0] = eagle3.CTRL_NO_DRAFTS
        for i, seed in enumerate(seeds or ()):
            if seed is not None:
                # its state from the control (no drafts) and its carry from the feature its prefill sent
                ctrl[i, 0], ctrl[i, 1], ctrl[i, 2] = eagle3.CTRL_SEED, int(lens[i]), int(seed[0])
                ctrl[i, 1 + eagle3.STATE_COLUMNS] = int(seed[1])
        md.spec_inputs = (ctrl, torch.as_tensor(req_rows, dtype=torch.int32))
        # a context whose table keeps the trailing -1 block
        context = (self.buckets.decode_context(max(int(md.seq_lens.max()), blocks * page))
                   if len(self.buckets.decode_contexts) > 1 else None)
        import types

        # the batch's sampling parameters in this sampler mode (SGLang's SamplingBatchInfo, as a plain decode's)
        fb = types.SimpleNamespace(sampling_info=sampling_info)
        drawn = self._sampling_kwargs(fb) if sampling_info is not None else {}
        res = None
        if grammar_barrier is None:
            self._note_grammar(fb, md)
            kwargs = self.build_model_inputs(md, token_ids=torch.zeros(n, dtype=torch.int32), bucket=bucket,
                                             context=context, **drawn)
        else:
            # SGLANG_NEURON_DEVICE_GRAMMAR, a batch with a grammar request: as a plain decode's early inputs, the step's
            # inputs are built while the device runs the previous step; then SGLang's grammar barrier (the grammars
            # take the previous step's tokens), and only the mask is filled and uploaded before the launch
            md.grammar_placeholder = True
            kwargs = self.build_model_inputs(md, token_ids=torch.zeros(n, dtype=torch.int32), bucket=bucket,
                                             context=context, **drawn)
            md.grammar_placeholder = False
            placeholder = kwargs["sampling_vocab_mask"]
            # a row the host has no carry of (prefilled since the last step: the prefill wrote its carry) takes the
            # usual path: a late-mask redo restores each row's carry from the last decode step that held it, which
            # for such a row is an earlier request's (or none), so the redo's draft would read a stale feature
            late = (self._late_mask_ring(bucket, placeholder.device)
                    if known is not None and all(known) and eagle3.grammar_late_mask() else None)
            if late is not None:
                # QWEN3_VL_SPEC_GRAMMAR_LATE_MASK=1: launch on the poisoned buffer, then the barrier and the fill, and
                # the mask written into the buffer while the step runs
                import time

                from sglang_neuron.backend import device_io

                ring, poison = late
                kwargs["sampling_vocab_mask"] = ring.reserve(poison)
                # the step is launched only once the graph before it is seen finished, so it cannot start on the device
                # before its launch: the launch's start is the bound the write offset counts from. Counting from the
                # last time that graph was seen unfinished was not a bound: under host CPU contention its completion
                # shows on the host late, and steps read the poison with the offset within the safe one
                before = device_io.last_launch_event()
                self._late_mask_start(before, 0.0)
                t_pre = time.perf_counter()
                res = self._run(kwargs, n_real=n, phase="decode")
                ring.used()
                t_launched = time.perf_counter()
                t_start = t_seen = t_pre
                grammar_barrier()
                t_barrier = time.perf_counter()
                self._note_spec_grammar(fb, md, req_rows, known, ctrl, k)
                t_fill = time.perf_counter()
                self._late_mask_write(ring, md, bucket, n, k)
                t_written = time.perf_counter()
                if self._late_mask_redo_needed(bucket, n, t_start, (t_pre, t_launched, t_seen, t_barrier, t_fill,
                                                                 t_written)):
                    res = self._late_mask_redo(res, kwargs, md, bucket, n, k, ctrl, req_rows, placeholder.device)
            else:
                grammar_barrier()
                if known is not None:
                    self._note_spec_grammar(fb, md, req_rows, known, ctrl, k)
                else:
                    self._note_grammar(fb, md)
                kwargs["sampling_vocab_mask"] = self._grammar_input(md, bucket, placeholder.device)
        if res is None:
            res = self._run(kwargs, n_real=n, phase="decode")
        ring = self.__dict__.pop("_spec_mask_ring", None)
        if ring is not None:
            ring.used()  # QWEN3_VL_SPEC_GRAMMAR_LEAN: the launch that reads its buffer
        # the step's result, whose state output tells the next grammar batch each request's drafts
        pending = getattr(res, "neuron_pending_sample", None)
        self._spec_last = (pending, list(req_rows), k) if pending is not None else None
        if pending is not None and eagle3.grammar_late_mask():
            # each request row's carry as the last step that held it left it (a redo's restore)
            src = self.__dict__.setdefault("_spec_carry_src", {})
            carried = pending.outputs.get("spec_carry_rows")
            for i, r in enumerate(req_rows):
                src[int(r)] = (carried, i)
        eagle3.PREFILLED.clear()
        lag = int(os.environ.get("QWEN3_VL_SPEC_DEBUG_LAG", "0"))
        if lag:
            # (debug) the first steps' state in and out, each read after the next step's launch (no wait added)
            seen = self.__dict__.setdefault("_spec_debug_lag", [0, None])
            pending = getattr(res, "neuron_pending_sample", None)
            prev, seen[1] = seen[1], (pending, lens.tolist(), list(req_rows)) if pending is not None else None
            if prev is not None and seen[0] < lag:
                from sglang_neuron.backend import device_io

                seen[0] += 1
                dbg = device_io.readback(prev[0].outputs["spec_debug"], prev[0].launch_event)
                logging.getLogger(__name__).info("[eagle3 debug lag] host lens %s rows %s: state in %s out %s",
                                                 prev[1], prev[2], dbg[:len(prev[2]), 0].tolist(),
                                                 dbg[:len(prev[2]), 1].tolist())
        debug = int(os.environ.get("QWEN3_VL_SPEC_DEBUG", "0"))
        if debug:
            # the first steps' state in and out, read back here (synchronous)
            seen = self.__dict__.setdefault("_spec_debug_steps", [0])
            pending = getattr(res, "neuron_pending_sample", None)
            if seen[0] < debug and pending is not None:
                from sglang_neuron.backend import device_io

                seen[0] += 1
                dbg = device_io.readback(pending.outputs["spec_debug"], pending.launch_event)[:n]
                logging.getLogger(__name__).info("[eagle3 debug] host lens %s alloc %s rows %s: state in %s out %s", lens.tolist(),
                            alloc.tolist(), list(req_rows), dbg[:, 0].tolist(), dbg[:, 1].tolist())
        return res

    def warmup_all(self):
        super().warmup_all()
        if self.graphs == "prefill":
            self.sgl_model.vision.compile(self.compiler_args)
            from sglang_neuron.models.qwen3_vl_moe import vision

            if os.environ.get(vision.EARLY_ENV, "0") == "1":
                self.sgl_model.vision.install_early()


def finalize_lowc_fp8(graphs: dict) -> None:
    """QWEN3_VL_MOE_LOWC_FP8: each layer's two fp8 scales become the max over the attention TP group (one all-reduce of
    every layer's), so every rank traces the same constants; a rank whose own scale was smaller rescales its fp8 copy
    (powers of two: exact except where values drop below e4m3fn's smallest normal). The graphs of one host share the
    copy; every one of their MoE modules gets the scales."""
    import logging

    import torch.distributed as dist

    from sglang_neuron.models.qwen3_vl_moe.moe_lowc_bf16 import requantize_packed_fp8

    by_name = {}
    for graph in graphs.values():
        for name, module in graph.named_modules():
            if isinstance(module, FusedExpertsMoE) and module.lowc_fp8:
                by_name.setdefault(name, []).append(module)
    if not by_name:
        raise ValueError(f"{LOWC_FP8_ENV}=1 needs the lowc decode ({FUSED_ENV}=1, {LOWC_ENV}=1)")
    names = sorted(by_name)  # the same order on every rank
    local = []
    for name in names:
        found = [m.lowc_fp8_local for m in by_name[name] if hasattr(m, "lowc_fp8_local")]
        if not found:
            raise RuntimeError(f"{LOWC_FP8_ENV}: no fp8 scales were made for {name} (its packed copy did not load)")
        local.append(found[0])
    scales = torch.tensor(local, dtype=torch.float64)
    group = by_name[names[0]][0].attn_tp_group
    if dist.is_initialized() and group.world_size > 1:
        dist.all_reduce(scales, op=dist.ReduceOp.MAX, group=group.cpu_group)
    rescaled = 0
    for name, mine, (gu, dn) in zip(names, local, scales.tolist()):
        modules = by_name[name]
        if (gu, dn) != tuple(mine):
            p = modules[0].lowc_weight_fp8
            q = requantize_packed_fp8(p.detach().to("cpu"), modules[0].lowc_fp8_gu_cols, mine, (gu, dn),
                                      down_bf16=modules[0].lowc_fp8_mix)
            new = nn.Parameter(q.to(p.device), requires_grad=False)
            for m in modules:
                m._parameters["lowc_weight_fp8"] = new
            rescaled += 1
        for m in modules:
            m.lowc_fp8_scales = (gu, dn)
    logging.getLogger(__name__).info("%s=1: fp8 packed experts in %d MoE layers (%d rescaled to the TP group's "
                                     "scales), first layer's scales %s", LOWC_FP8_ENV, len(names), rescaled,
                                     scales[0].tolist())


class Qwen3VLMoeForConditionalGeneration(Qwen3MoeForCausalLM):
    name = "Qwen3-VL-MoE"

    def __init__(self, config, quant_config=None, prefix: str = "", **kwargs):
        # --language-model-only: the text graphs alone; otherwise the vision graph and the image-taking prefill too
        self.serves_images = not getattr(config, "language_model_only", False)
        self._section = mrope_section(config) if self.serves_images else None
        self._full_config = config
        super().__init__(decoder_config(config), quant_config, prefix, **kwargs)
        self.vision = None
        if self.serves_images:
            from sglang_neuron.models.qwen3_vl_moe.vision import VisionEncoder

            self.vision = VisionEncoder(config, vision_group(groups.get_neuron_attn_tp_group().device_group))
        object.__setattr__(self, "spec_draft", None)
        from sglang_neuron.models.qwen3_vl_moe import eagle3

        if eagle3.enabled():
            # QWEN3_VL_SPEC_EAGLE3: the draft head in both graphs; the decode family's step verifies and drafts
            if not self.serves_images:
                raise ValueError(f"{eagle3.DRAFT_ENV}: the image-serving launch only (no --language-model-only)")
            # held outside the module trees (object.__setattr__): its weights load from its own checkpoint
            with torch.device("cpu"):
                object.__setattr__(self, "spec_draft",
                                   eagle3.Eagle3Draft(eagle3.draft_dir(), groups.get_neuron_attn_tp_group()))
            for graph in self.model_graphs.values():
                object.__setattr__(graph, "spec_draft", self.spec_draft)
            if "prefill" in self.execution_models:
                pre = eagle3.Eagle3PrefillExecution(self.execution_models["prefill"], self.spec_draft)
                if self.execution_model is self.execution_models["prefill"]:
                    self.execution_model = pre
                self.execution_models["prefill"] = pre
            if "decode" in self.execution_models:
                spec = eagle3.Eagle3Execution(self.model_graphs["decode"], self.spec_draft)
                if self.execution_model is self.execution_models["decode"]:
                    self.execution_model = spec
                self.execution_models["decode"] = spec

    @property
    def runtime_class(self):
        return Qwen3VLRuntime if self.serves_images else None

    def build_graph(self, phase: str, config) -> nn.Module:
        return Qwen3VLMoeTextGraph(*qwen3_moe_config(config), phase, section=self._section)

    def load_weights(self, weights):
        super().load_weights(weights)
        if os.environ.get(LOWC_FP8_ENV, "0") == "1" and lowc_fp8_mode() in (("layer", "all"), ("layer", "gu")):
            # the per-layer constants (col scales are data; a part-only probe keeps bf16 kernels)
            finalize_lowc_fp8(self.model_graphs)
        if self.vision is not None:
            from sglang_neuron.model_executor.runtime_init import neuron_device

            self.vision.load(self.hf_config._name_or_path, neuron_device())
        if self.spec_draft is not None:
            from sglang_neuron.model_executor.runtime_init import neuron_device

            self.spec_draft.load(groups.get_neuron_attn_tp_group().rank_in_group, neuron_device())

    def bind_kv_cache(self, pool):
        super().bind_kv_cache(pool)
        if self.spec_draft is not None:
            # the draft K/V beside the target's, addressed by the same slots
            self.spec_draft.bind(pool.get_kv_buffer(self.start_layer)[0])

    def pad_input_ids(self, input_ids, mm_inputs):
        """SGLang's Qwen3-VL padding: each image's tokens become its hash pad value (the radix tree keys images by
        content), which the runtime embeds as id 0 and the prefill graph replaces with the image's rows."""
        from sglang.srt.managers.mm_utils import pad_mm_tokens

        if mm_inputs and mm_inputs.mm_items and not self.serves_images:
            raise ValueError(f"{ARCHITECTURE} was launched with --language-model-only and takes no image input")
        return pad_mm_tokens(input_ids, mm_inputs)


EntryClass = [Qwen3VLMoeForConditionalGeneration]
