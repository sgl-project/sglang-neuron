# SPDX-License-Identifier: Apache-2.0
"""The Muse-Glimmer text decoder as the runtime's role graphs (one class, ``phase`` prefill or decode), on attention
TP, in plain PyTorch: the same math as the validated vLLM Neuron port (vllm-neuron contrib/models/muse_glimmer,
model_bf16.py), which follows HF MuseGlimmerTextModel. No NKI kernel runs in the model; the KV cache is the runtime's
paged pool, read through the block table and written at the slot mapping.

Muse-Glimmer, as HF:
  - a weight-less RMSNorm after the embedding; a standard RMSNorm (x * w) at the end
  - four centered RMSNorms per layer (x * (1 + w)); the post-attention and post-MLP ones use post_norm_eps
  - gated attention: o_proj(attn * sigmoid(gate_proj(x)))
  - weight-less Q/K RMSNorm, Q scaled by qk_scale_factor / sqrt(head_dim), the whole softmax scale
  - [sliding x3, full] layers: sliding = window 2048 + RoPE (rotate-half), full = NoPE
  - logits = cap * tanh(logits * output_multiplier / cap), on each rank's vocabulary shard
"""

import os

import torch
import torch.nn.functional as F
from sglang.srt.distributed.parallel_state import get_attn_tp_group
from torch import nn

from sglang_neuron.layers import ColumnParallelLinear
from sglang_neuron.layers.embedding import VocabDimShardedEmbedding
from sglang_neuron.mem_cache.kv_cache import KVSpec, LayerSpec
from sglang_neuron.models.muse_glimmer.config import MuseGlimmerTextConfig
from sglang_neuron.models.transformer import weights
from sglang_neuron.parallel import collectives as neuron_collectives
from sglang_neuron.parallel import groups
from sglang_neuron.utils.checkpoints import SafetensorsCheckpoint
from sglang_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

DTYPE = torch.bfloat16
# MUSE_GLIMMER_KV_ROW_WRITE=1: write K/V as rows of a [slots, d] view (exact, same values and slots) and declare the
# caches in_place_targets, so the warm-up refuses a cache the NEFF copies back. Off: the original 3-D index write.
KV_ROW_WRITE = os.environ.get("MUSE_GLIMMER_KV_ROW_WRITE", "0") == "1"
# MUSE_GLIMMER_KV_ROW_GATHER=1: read the cached K/V as whole-page rows of a [pages, page * d] view (exact: same values,
# same order). Off: the 5-D advanced-index gather and permute.
KV_ROW_GATHER = os.environ.get("MUSE_GLIMMER_KV_ROW_GATHER", "0") == "1"
# MUSE_GLIMMER_KV_ONEHOT_GATHER=1: gather the row's pages by a one-hot matmul over the pool (exact: one 1 * x term per
# element), prefill and decode. Off: the 5-D advanced-index gather.
KV_ONEHOT_GATHER = os.environ.get("MUSE_GLIMMER_KV_ONEHOT_GATHER", "0") == "1"
# MUSE_GLIMMER_DENSE_DECODE=1: the decode attends over the whole KV pool read in place, the row's slots found by the
# block table's inverse, instead of gathering its pages (profile: the gather is ~45 ms of a 91 ms step at a 16K pool).
# Same keys and values; the softmax sums over the pool in another order. Off: the gather. Prefill keeps the gather.
DENSE_DECODE = os.environ.get("MUSE_GLIMMER_DENSE_DECODE", "0") == "1"
# MUSE_GLIMMER_TKG_ATTN=1: the decode's attention through nkilib's attention_block_tkg (the platform's dense decode
# kernel, ops/attention/attention_decode_paged): QKV projection, the weight-less Q/K RMSNorm, RoPE (none on the NoPE
# layers), attention over the row's pages masked by position (a sliding layer's window by swa_start_pos_ids) and the
# K/V write in place, one call per layer. The output gate and o_proj stay here (W_out=None). Not bit-exact (the kernel's
# own precision). Off: the plain-PyTorch decode. Prefill keeps its path.
# SGLANG_NEURON_MUSE_GLIMMER_TKG_ATTN=1 is the same switch (the recipe's name).
TKG_ATTN = (os.environ.get("MUSE_GLIMMER_TKG_ATTN", "0") == "1"
            or os.environ.get("SGLANG_NEURON_MUSE_GLIMMER_TKG_ATTN", "0") == "1")
# MUSE_GLIMMER_LM_HEAD_IN_OUT=1: hold the LM head shard as [H, V / tp] and compute x @ W. Off: the [V / tp, H] shard
# through F.linear, which the compiler serves by transposing the whole shard on the PE every step (decode profile,
# TP16: 368 us of the 8.6 ms step, 86% of the step's PE FLOPs; the shard's read alone is 143 us).
LM_HEAD_IN_OUT = os.environ.get("MUSE_GLIMMER_LM_HEAD_IN_OUT", "0") == "1"
# MUSE_GLIMMER_TKG_FUSED_NORM=1 (with MUSE_GLIMMER_TKG_ATTN): the decode kernel applies the layer's input RMSNorm itself
# (gamma 1 + w in fp32), so it starts from the residual stream; the output gate's normed input is computed in torch
# beside it. Off: the norm in torch before the kernel.
TKG_FUSED_NORM = os.environ.get("MUSE_GLIMMER_TKG_FUSED_NORM", "0") == "1"
# MUSE_GLIMMER_TKG_SB_OUT=1 (with MUSE_GLIMMER_TKG_FUSED_NORM): the decode kernel keeps its attention output in SBUF
# ([d_head, B * q_heads]) and the wrapper stores it as [B * q_heads, d_head] rows after a PE transpose: one descriptor
# a row. Off: nkilib stores [d_head, B * q_heads] into [B, q_heads, d_head, 1] element by element (one 4-byte
# descriptor per element with two query heads a rank; profile: ~11.5 us a layer). Same values.
TKG_SB_OUT = os.environ.get("MUSE_GLIMMER_TKG_SB_OUT", "0") == "1"
# MUSE_GLIMMER_MLP_SPLIT=1 (decode with MUSE_GLIMMER_TKG_ATTN): the MLP's gate and up projections as two matmuls on the
# two column halves of the same [H, 2 * I / tp] weight (exact: the same products). The compiler splits each matmul's
# columns over a logical core's two physical cores, so each core holds the gate and up columns it multiplies;
# one matmul over both splits gate onto one core and up onto the other, and silu(gate) * up then waits for a core-to-core
# copy of 4-byte elements (about 10 us a layer, behind the weight loads on the same DMA engines).
MLP_SPLIT = os.environ.get("MUSE_GLIMMER_MLP_SPLIT", "0") == "1"
# MUSE_GLIMMER_NORM_ADD=1 (decode with MUSE_GLIMMER_TKG_ATTN): after each all-reduce, one NKI kernel on one physical
# core takes the norm of the all-reduced row, adds it to the residual and norms the sum for the next projection
# (h = h + norm_a(y); x = norm_b(h)). The graph's norms split the row over the two physical cores, and each norm's
# sum then crosses between them (two DMA handshakes a norm). One-row decode graphs only: measured at 1 stream
# 131.9 -> 134.8 tok/s, but the 6-row graph lost 4-7% (text 567 -> 548 tok/s in all) and the 13-row one gained only
# for text, so the graphs of more rows keep the graph's norms.
NORM_ADD = os.environ.get("MUSE_GLIMMER_NORM_ADD", "0") == "1"
# MUSE_GLIMMER_NORM_ATTN=1 (with MUSE_GLIMMER_NORM_ADD and MUSE_GLIMMER_TKG_SB_OUT, one-row decode): the norm kernel
# after each MLP all-reduce and the next layer's attention kernel as one kernel; the normed row stays in SBUF as the
# attention's input, and the attention's QKV weight load can start while the norms wait for the all-reduced row.
NORM_ATTN = os.environ.get("MUSE_GLIMMER_NORM_ATTN", "0") == "1"
# MUSE_GLIMMER_TKG_HEADSPLIT=1 (with MUSE_GLIMMER_TKG_SB_OUT; LNC2, 2 query heads and 1 KV head a rank): the two
# physical cores split the decode attention kernel by query head instead of by the prior. Core s runs
# attention_block_tkg as a one-core program on query head s and the shared KV head: its own QKV over the whole H (no
# exchange of QKV partial sums), attention over the whole prior (no exchange of softmax halves), and stores its head's
# rows; both cores write the same new K / V. Each core's QKV columns [H, 3 d] are their own parameters. Under
# MUSE_GLIMMER_NORM_ATTN each core also does the whole norm-add before it (no cross-core sums).
TKG_HEADSPLIT = os.environ.get("MUSE_GLIMMER_TKG_HEADSPLIT", "0") == "1"
# MUSE_GLIMMER_HS_OPROJ=1 (with MUSE_GLIMMER_TKG_HEADSPLIT and MUSE_GLIMMER_NORM_ADD, one-row decode): each core also
# applies the output gate and o_proj of its own query head inside the head-split kernel, sigmoid(x @ G_s) * attn_s @ O_s
# over every column (G_s, O_s its head's [H, d] / [d, H] slices as load-time parameters), and the two cores add their
# fp32 partials there (each sends the other the half of the columns the other stores, SBUF to SBUF on GpSimd), so the
# kernel returns the rank's [1, H] o_proj row for the all-reduce. Removes the wait between the kernel's end and the
# graph's gate and o_proj (the other core's attention rows, the activation-table reload, the store behind weight DMAs).
HS_OPROJ = os.environ.get("MUSE_GLIMMER_HS_OPROJ", "0") == "1"
# MUSE_GLIMMER_MLP_KERN=1 (with MUSE_GLIMMER_NORM_ADD and MUSE_GLIMMER_MLP_SPLIT, one-row decode): the norm-add after the
# attention all-reduce and the whole MLP in one NKI kernel. Each physical core does the whole norm-add (no cross-core
# sums), then gate, up, silu(gate) * up and down over its own half of the rank's intermediate columns (the weights in
# their graph layout), and the two cores add their fp32 down partials in the kernel (each sends the other the half of
# the columns the other stores, SBUF to SBUF on GpSimd). The kernel returns the rank's [1, H] MLP row for the
# all-reduce. Removes the normed row's HBM round trip before the MLP and the graph's cross-core sum of the down
# partials (a spill and reload behind the weight DMAs, ~8 us a layer). The gate and up weights load in 13 chunk groups
# (4 groups: 0.12 ms slower a step, 26: 0.16 ms slower). Under this flag the norm-add kernels also load the norm scales
# and the residual before the all-reduced row (in-order DMA queues).
MLP_KERN = os.environ.get("MUSE_GLIMMER_MLP_KERN", "0") == "1"
# with MUSE_GLIMMER_TKG_FUSED_NORM, each norm also holds its kernel gamma as an fp32 [1, H] parameter made at load
# (1 + w for a centered norm, w for the final one): the same values the decode otherwise computes on the device every
# step and stores to HBM for the kernels (five 26 KB stores a layer, on the queue of the store before each all-reduce)
GAMMA_F32 = TKG_ATTN and TKG_FUSED_NORM
# the decoder's prefix in the multimodal checkpoint (HF MuseGlimmerForConditionalGeneration)
SRC = "model.language_model"


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """HF MuseGlimmer's RMS core, in fp32."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class CenteredRMSNorm(nn.Module):
    """HF MuseGlimmerTextCenteredRMSNorm: x * (1 + w)."""

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size, dtype=DTYPE))
        self.eps = eps
        if GAMMA_F32:
            self.gamma = nn.Parameter(torch.zeros(1, size, dtype=torch.float32))
            set_weight_loader(self.gamma, SafetensorsWeightLoader(
                transform=lambda slices, rank: (1.0 + slices[0][:].float()).view(1, -1)))

    def forward(self, x):
        return (_rms(x, self.eps) * (1.0 + self.weight.float())).to(x.dtype)

    def decode(self, x):
        """forward with the load-time fp32 gamma (GAMMA_F32): the same values, without the per-step 1 + w."""
        return (_rms(x, self.eps) * self.gamma).to(x.dtype) if GAMMA_F32 else self(x)


class RMSNorm(nn.Module):
    """HF MuseGlimmerRMSNorm (the final norm): x * w."""

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=DTYPE))
        self.eps = eps
        if GAMMA_F32:
            self.gamma = nn.Parameter(torch.ones(1, size, dtype=torch.float32))
            set_weight_loader(self.gamma, SafetensorsWeightLoader(
                transform=lambda slices, rank: slices[0][:].float().view(1, -1)))

    def forward(self, x):
        return (_rms(x, self.eps) * self.weight.float()).to(x.dtype)

    def decode(self, x):
        """forward with the load-time fp32 gamma (GAMMA_F32): the same values, without the per-step 1 + w."""
        return (_rms(x, self.eps) * self.gamma).to(x.dtype) if GAMMA_F32 else self(x)


def column_rows_loader(rows: int) -> SafetensorsWeightLoader:
    """A column-parallel [out, H] projection (the attention output gate): this rank's output rows, as [H, out / tp]."""
    return SafetensorsWeightLoader(transform=lambda slices, rank: slices[0][rank * rows:(rank + 1) * rows].t())


class Attention(nn.Module):
    def __init__(self, config: MuseGlimmerTextConfig, layer_idx: int):
        super().__init__()
        self.name = f"layers.{layer_idx}.self_attn"
        self.attn_tp_group = groups.get_neuron_attn_tp_group()
        tp = get_attn_tp_group().world_size
        kv = config.num_key_value_heads
        if config.num_attention_heads % tp:
            raise ValueError(f"{config.num_attention_heads} attention heads do not shard over an attention TP of {tp}")
        if kv % tp and tp % kv:
            raise ValueError(f"{kv} KV heads neither shard over nor replicate across an attention TP of {tp}")
        self.head_dim = d = config.head_dim
        self.num_heads = config.num_attention_heads // tp
        self.num_kv_heads = max(1, kv // tp)
        self.eps = config.rms_norm_eps
        self.q_scale = config.q_scale
        self.use_rope = config.rope[layer_idx]
        self.sliding_window = config.sliding_window if config.sliding[layer_idx] else None
        q, kvw = self.num_heads * d, self.num_kv_heads * d
        self.qkv_weight = nn.Parameter(torch.empty(config.hidden_size, q + 2 * kvw, dtype=DTYPE))
        self.gate_weight = nn.Parameter(torch.empty(config.hidden_size, q, dtype=DTYPE))
        self.o_weight = nn.Parameter(torch.empty(q, config.hidden_size, dtype=DTYPE))
        set_weight_loader(self.qkv_weight, weights.fused_qkv_weight_loader(tp, q, kvw, kv))
        set_weight_loader(self.gate_weight, column_rows_loader(q))
        set_weight_loader(self.o_weight, weights.row_parallel_loader(q))
        # MUSE_GLIMMER_TKG_HEADSPLIT: core c's QKV columns (its query head, K, V), declared by both graphs
        self.headsplit = TKG_HEADSPLIT and TKG_ATTN and TKG_SB_OUT and self.num_heads == 2 and self.num_kv_heads == 1
        if self.headsplit:
            fused = weights.fused_qkv_weight_loader(tp, q, kvw, kv).transform

            def head_columns(slices, rank, c):
                f = fused(slices, rank)  # [H, q0 | q1 | k | v]
                return torch.cat([f[:, c * d:(c + 1) * d], f[:, 2 * d:4 * d]], dim=1).contiguous()

            for c in range(2):
                w = nn.Parameter(torch.empty(config.hidden_size, 3 * d, dtype=DTYPE))
                set_weight_loader(w, SafetensorsWeightLoader(transform=lambda sl, rank, c=c: head_columns(sl, rank, c)))
                setattr(self, f"qkv_h{c}", w)
        # MUSE_GLIMMER_HS_OPROJ: each core's gate columns [2, H, d] and o_proj rows [2, d, H / 128, 128] (row k of
        # core s, column p * H / 128 + j at [s, k, j, p]: one contiguous [d, 128] tile a j)
        self.hs_oproj = self.headsplit and HS_OPROJ
        if self.hs_oproj:
            H, P = config.hidden_size, 128
            gate_t = column_rows_loader(q).transform
            o_t = weights.row_parallel_loader(q).transform
            self.gate_hs = nn.Parameter(torch.empty(2, H, d, dtype=DTYPE))
            set_weight_loader(self.gate_hs, SafetensorsWeightLoader(
                transform=lambda sl, rank: gate_t(sl, rank).reshape(H, 2, d).permute(1, 0, 2).contiguous()))
            self.o_hs = nn.Parameter(torch.empty(2, d, H // P, P, dtype=DTYPE))
            set_weight_loader(self.o_hs, SafetensorsWeightLoader(
                transform=lambda sl, rank: o_t(sl, rank).reshape(2, d, P, H // P).permute(0, 1, 3, 2).contiguous()))
        # the decode graph's attention over the whole pool (MUSE_GLIMMER_DENSE_DECODE; set by the graph)
        self.dense_decode = False
        # the decode graph's nkilib attention (MUSE_GLIMMER_TKG_ATTN; set by the graph)
        self.tkg_decode = False
        # bound by bind_kv_cache: [pages, kv_heads, page, d] each
        self.k_cache = None
        self.v_cache = None

    def tkg(self, x, cos_half, sin_half, inputs, swa_start, residual=None, gamma=None):
        """MUSE_GLIMMER_TKG_ATTN: one decode step (one token a row) of this layer through nkilib attention_block_tkg;
        returns the layer's attention output, all-reduced over the attention TP. With ``residual`` and ``gamma``
        (MUSE_GLIMMER_TKG_FUSED_NORM) the kernel takes the un-normed ``residual`` and norms it with ``gamma`` [1, H]
        fp32; ``x`` (the normed input) feeds only the output gate."""
        from sglang_neuron.backend.stack import wrap_nki
        from sglang_neuron.utils.hardware_config import get_logical_nc_config

        args = self.tkg_args(x, cos_half, sin_half, inputs, swa_start)
        if self.headsplit:
            if self.hs_oproj and residual is None and NORM_ADD and x.shape[0] == 1:
                rows = wrap_nki(_hs_attention_op)[get_logical_nc_config()](
                    x.unsqueeze(1), *self.hs_args(args), self.gate_hs, self.o_hs)[0]
                return neuron_collectives.all_reduce(self.attn_tp_group, rows)
            k = wrap_nki(_hs_attention_sb)[get_logical_nc_config()]
            if residual is None:
                res = k(x.unsqueeze(1), None, 0.0, *self.hs_args(args))
            else:
                res = k(residual.unsqueeze(1), gamma, float(self.x_eps), *self.hs_args(args))
            return self.tkg_out(res[0], x)
        if residual is None and TKG_SB_OUT:
            # x already normed (MUSE_GLIMMER_NORM_ADD's kernel made it): the SBUF-output kernel without its input norm
            out, _, _ = wrap_nki(_tkg_attention_norm_sb)[get_logical_nc_config()](x.unsqueeze(1), None, 0.0, *args)
        elif residual is None:
            out, _, _ = wrap_nki(_tkg_attention)[get_logical_nc_config()](x.unsqueeze(1), *args)
        else:
            fn = _tkg_attention_norm_sb if TKG_SB_OUT else _tkg_attention_norm
            out, _, _ = wrap_nki(fn)[get_logical_nc_config()](residual.unsqueeze(1), gamma, float(self.x_eps), *args)
        return self.tkg_out(out, x)

    def tkg_args(self, x, cos_half, sin_half, inputs, swa_start):
        """The attention_block_tkg arguments after X (and the input norm's gamma and eps) of a decode step."""
        D = self.head_dim
        ones = torch.ones(1, D, dtype=DTYPE, device=x.device)
        rope = self.use_rope
        return (self.qkv_weight, ones, ones, self.eps, cos_half if rope else None, sin_half if rope else None,
                inputs.table.view(x.shape[0], -1), self.k_cache, self.v_cache, inputs.active_mask, inputs.update_idx,
                inputs.pos_ids, inputs.max_context, float(self.q_scale),
                swa_start if self.sliding_window is not None else None)

    def hs_args(self, args):
        """MUSE_GLIMMER_TKG_HEADSPLIT: tkg_args with W_qkv replaced by core 0's and core 1's QKV columns, and the active
        mask of one query head (each core's one-core kernel sees one)."""
        rest = list(args[1:])
        rest[8] = rest[8][:, :, :1].contiguous()
        return (self.qkv_h0, self.qkv_h1, *rest)

    def tkg_out(self, out, x):
        """The output gate, o_proj and all-reduce after the kernel; ``out`` the kernel's attention rows."""
        B = x.shape[0]
        nq, D = self.num_heads, self.head_dim
        attn = out.reshape(B, nq, D).reshape(B, nq * D).to(DTYPE)  # [B, q_heads, d_head, 1] -> [B, nq * D]
        out = (attn * torch.sigmoid(x @ self.gate_weight)) @ self.o_weight
        return neuron_collectives.all_reduce(self.attn_tp_group, out)

    def forward(self, x, positions, cos, sin, md):
        """``x`` [T, H] of B rows of S tokens each: a prefill is one request's chunk (B 1), a decode one token a row
        (S 1). Returns this layer's attention output, all-reduced over the attention TP."""
        block_table = md["block_table_tensor"]
        bs = md["block_size"]
        B, nblk = block_table.shape
        T = x.shape[0]
        S = T // B
        nq, nkh, D = self.num_heads, self.num_kv_heads, self.head_dim

        q, k, v = (x @ self.qkv_weight).split([nq * D, nkh * D, nkh * D], dim=-1)
        q = (_rms(q.view(T, nq, D), self.eps) * self.q_scale).to(DTYPE)
        k = _rms(k.view(T, nkh, D), self.eps).to(DTYPE)
        v = v.view(T, nkh, D)
        if self.use_rope:
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)

        pages = self.k_cache.shape[0]
        if md.get("pack_seg") is not None:
            return self._packed_first_chunks(x, q, k, v, positions, md, pages, bs, T)
        if self.dense_decode and S == 1 and nkh == 1:
            return self._dense_decode(x, q, k, v, positions, md, pages, bs, B, nblk, T)
        # the cached K/V of each row: [B, nkh, nblk * bs, D]
        table = torch.clamp(block_table, min=0).to(torch.long)
        if KV_ONEHOT_GATHER and nkh == 1:
            # the row's pages in table order by a one-hot matmul over the whole pool, read in place: each output element
            # is one 1 * x term (the rest exact zeros of a zero-initialised, finite pool), so the same bf16 values as
            # the gather below, without its dynamic DMA
            onehot = (table.unsqueeze(-1) == torch.arange(pages, device=x.device).view(1, 1, pages)).to(DTYPE)
            kc = torch.matmul(onehot, self.k_cache.view(pages, bs * D)).view(B, 1, nblk * bs, D)
            vc = torch.matmul(onehot, self.v_cache.view(pages, bs * D)).view(B, 1, nblk * bs, D)
        elif KV_ROW_GATHER and nkh == 1:
            # whole pages as rows of a [pages, page * d] view: one index_select of nblk rows of page * d each, the
            # same values in the same order as the 5-D gather + permute below (one KV head: the permute moves nothing)
            kc = self.k_cache.view(pages, bs * D).index_select(0, table.reshape(-1)).view(B, 1, nblk * bs, D)
            vc = self.v_cache.view(pages, bs * D).index_select(0, table.reshape(-1)).view(B, 1, nblk * bs, D)
        else:
            kc = self.k_cache[table].permute(0, 2, 1, 3, 4).reshape(B, nkh, nblk * bs, D)
            vc = self.v_cache[table].permute(0, 2, 1, 3, 4).reshape(B, nkh, nblk * bs, D)

        # the absolute position of each cached slot; a decode's sliding table is trimmed to the window and starts at
        # swa_kv_pos_offset
        slot_pos = torch.arange(nblk * bs, device=x.device).view(1, 1, -1)
        offset = md.get("swa_kv_pos_offset")
        if self.sliding_window is not None and offset is not None:
            slot_pos = slot_pos + offset.view(B, 1, 1).to(slot_pos.dtype)
        pos = positions.view(B, S, 1).to(slot_pos.dtype)
        # only tokens of earlier steps are in the cache, the positions before this chunk's first: the chunk's own K/V
        # are written after this read, and come from k / v below
        chunk_start = positions.view(B, S)[:, :1].to(slot_pos.dtype).view(B, 1, 1)
        valid = (block_table >= 0).repeat_interleave(bs, dim=1).view(B, 1, -1)
        prior_ok = valid & (slot_pos < chunk_start) & (slot_pos < pos)
        new_pos = positions.view(B, 1, S).to(slot_pos.dtype)
        # causal among the new tokens by index, not position: the runtime pads a chunk at its end
        idx = torch.arange(S, device=x.device)
        new_ok = (idx.view(1, 1, S) <= idx.view(1, S, 1)).expand(B, S, S)
        if self.sliding_window is not None:
            prior_ok = prior_ok & (slot_pos > pos - self.sliding_window)
            new_ok = new_ok & (new_pos > pos - self.sliding_window)
        allowed = torch.cat([prior_ok, new_ok], dim=-1)  # [B, S, C + S]
        # a masked slot's softmax weight is 0, but 0 * NaN is NaN: a slot no query of the row may read (a free or reused
        # page, the reserved page 0 that padding writes to, a stale page tail) can hold non-finite values from another
        # request, and its V would turn the row's whole output NaN. Read zeros there instead.
        vc = vc.masked_fill(~prior_ok.any(dim=1).view(B, 1, -1, 1), 0)

        qb = q.view(B, S, nq, D).permute(0, 2, 1, 3)
        kb = torch.cat([kc, k.view(B, S, nkh, D).permute(0, 2, 1, 3).to(kc.dtype)], dim=2)
        vb = torch.cat([vc, v.view(B, S, nkh, D).permute(0, 2, 1, 3).to(vc.dtype)], dim=2)
        kb = kb.repeat_interleave(nq // nkh, dim=1)
        vb = vb.repeat_interleave(nq // nkh, dim=1)
        scores = torch.matmul(qb.float(), kb.float().transpose(-1, -2))
        scores = scores.masked_fill(~allowed.view(B, 1, S, -1), float("-inf"))
        attn = torch.matmul(torch.softmax(scores, dim=-1), vb.float()).to(DTYPE)  # [B, nq, S, D]
        attn = attn.permute(0, 2, 1, 3).reshape(T, nq * D)
        out = (attn * torch.sigmoid(x @ self.gate_weight)) @ self.o_weight

        self._write_kv(k, v, md, pages, bs, T)
        return neuron_collectives.all_reduce(self.attn_tp_group, out)

    def _packed_first_chunks(self, x, q, k, v, positions, md, pages, bs, T):
        """MUSE_GLIMMER_PACK_BUCKETS: the first chunks of several requests back to back in one row of T tokens,
        md["pack_seg"] [T] the request of each token (padding its own). Nothing is cached before a first chunk, so a
        token attends to the earlier tokens of its own request only (block-diagonal causal), and no prior is read: the
        same keys and values as each request's own prefill, whose prior slots are all masked."""
        nq, nkh, D = self.num_heads, self.num_kv_heads, self.head_dim
        seg = md["pack_seg"].view(T)
        idx = torch.arange(T, device=x.device)
        allowed = (seg.view(T, 1) == seg.view(1, T)) & (idx.view(1, T) <= idx.view(T, 1))
        if self.sliding_window is not None:
            pos = positions.view(T).to(torch.long)
            allowed = allowed & (pos.view(1, T) > pos.view(T, 1) - self.sliding_window)
        qb = q.view(T, nq, D).permute(1, 0, 2)
        kb = k.view(T, nkh, D).permute(1, 0, 2).repeat_interleave(nq // nkh, dim=0)
        vb = v.view(T, nkh, D).permute(1, 0, 2).repeat_interleave(nq // nkh, dim=0)
        scores = torch.matmul(qb.float(), kb.float().transpose(-1, -2))  # [nq, T, T]
        scores = scores.masked_fill(~allowed.view(1, T, T), float("-inf"))
        attn = torch.matmul(torch.softmax(scores, dim=-1), vb.float()).to(DTYPE)  # [nq, T, D]
        attn = attn.permute(1, 0, 2).reshape(T, nq * D)
        out = (attn * torch.sigmoid(x @ self.gate_weight)) @ self.o_weight
        self._write_kv(k, v, md, pages, bs, T)
        return neuron_collectives.all_reduce(self.attn_tp_group, out)

    def _dense_decode(self, x, q, k, v, positions, md, pages, bs, B, nblk, T):
        """MUSE_GLIMMER_DENSE_DECODE: a decode step (one token a row, one KV head a rank) over the whole pool, read in
        place, with each slot's position from the inverse of the row's block table; slots outside the table are masked.
        The same keys and values as the gather path, so the same attention up to the softmax's summation order."""
        nq, D = self.num_heads, self.head_dim
        C = pages * bs
        dev = x.device
        kc = self.k_cache.view(1, C, D)
        vc = self.v_cache.view(1, C, D)
        # each page's column in the row's table (-1: not in it); unused table entries go to a spare column
        cols = torch.arange(nblk, device=dev).view(1, nblk).expand(B, nblk)
        dst = torch.where(md["block_table_tensor"] >= 0, md["block_table_tensor"].to(torch.long),
                          torch.full_like(cols, pages))
        inv = torch.full((B, pages + 1), -1, dtype=torch.long, device=dev).scatter(1, dst, cols)[:, :pages]
        slot_pos = (inv.unsqueeze(-1) * bs + torch.arange(bs, device=dev).view(1, 1, bs)).view(B, C)
        valid = (inv >= 0).unsqueeze(-1).expand(B, pages, bs).reshape(B, C)
        offset = md.get("swa_kv_pos_offset")
        if self.sliding_window is not None and offset is not None:
            slot_pos = slot_pos + offset.view(B, 1).to(slot_pos.dtype)
        pos = positions.view(B, 1).to(slot_pos.dtype)
        prior_ok = valid & (slot_pos < pos)
        if self.sliding_window is not None:
            prior_ok = prior_ok & (slot_pos > pos - self.sliding_window)
        qf = q.view(B, nq, D).float()
        s_prior = torch.matmul(qf, kc.float().transpose(-1, -2))  # [B, nq, C]
        s_new = (qf * k.view(B, 1, D).float()).sum(-1, keepdim=True)  # [B, nq, 1]
        s_prior = s_prior.masked_fill(~prior_ok.view(B, 1, C), float("-inf"))
        p = torch.softmax(torch.cat([s_prior, s_new], dim=-1), dim=-1)
        attn = torch.matmul(p[..., :C], vc.float()) + p[..., C:] * v.view(B, 1, D).float()  # [B, nq, D]
        attn = attn.to(DTYPE).reshape(T, nq * D)
        out = (attn * torch.sigmoid(x @ self.gate_weight)) @ self.o_weight
        self._write_kv(k, v, md, pages, bs, T)
        return neuron_collectives.all_reduce(self.attn_tp_group, out)

    def _write_kv(self, k, v, md, pages, bs, T):
        D = self.head_dim
        nkh = self.num_kv_heads
        # write this step's K/V; slots outside the pool (padding) go to slot 0, on SGLang's reserved page
        slots = md["slot_mapping"].reshape(-1).to(torch.long)
        slots = torch.where((slots < 0) | (slots >= pages * bs), torch.zeros_like(slots), slots)
        if KV_ROW_WRITE and nkh == 1:
            # one row per slot of the [pages * page, d] view, as GLM-5.2's caches. Measured on trn2: no faster than the
            # 3-D index write below (both written in place; in_place_targets checks it at warm-up)
            self.k_cache.view(pages * bs, D).index_put_((slots,), k.reshape(T, D).to(self.k_cache.dtype))
            self.v_cache.view(pages * bs, D).index_put_((slots,), v.reshape(T, D).to(self.v_cache.dtype))
        else:
            self.k_cache[slots // bs, :, slots % bs] = k.to(self.k_cache.dtype)
            self.v_cache[slots // bs, :, slots % bs] = v.to(self.v_cache.dtype)


try:
    import nki as _nki
except ImportError:  # CPU-only environments
    _nki = None


def _tkg_attention_impl(X, W_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache, V_cache,
                        attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale, swa_start_pos_ids):
    from nkilib.core.utils.common_types import QuantizationType
    from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg

    return attention_block_tkg(
        X=X, X_hidden_dim_actual=None, rmsnorm_X_enabled=False, rmsnorm_X_eps=None, rmsnorm_X_gamma=None,
        W_qkv=W_qkv, bias_qkv=None, quantization_type_qkv=QuantizationType.NONE, weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None, rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=norm_eps,
        rmsnorm_QK_pre_rope_W_Q=q_norm, rmsnorm_QK_pre_rope_W_K=k_norm, cos=cos, sin=sin, rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=0.0, rmsnorm_QK_post_rope_W_Q=None,
        rmsnorm_QK_post_rope_W_K=None, K_cache_transposed=False, active_blocks_table=active_blocks_table,
        K_cache=K_cache, V_cache=V_cache, attention_mask=attention_mask, sink=None, update_cache=True,
        kv_cache_update_idx=kv_cache_update_idx, W_out=None, bias_out=None, quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None, input_dequant_scale_out=None, transposed_out=False, out_in_sb=False,
        softmax_scale=softmax_scale, pos_ids=pos_ids, swa_start_pos_ids=swa_start_pos_ids,
        max_context_len=max_context_len)


def _tkg_attention_norm_impl(X, gamma_X, eps_X, W_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache,
                             V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
                             swa_start_pos_ids, out_in_sb=False):
    """_tkg_attention_impl with the input RMSNorm in the kernel (MUSE_GLIMMER_TKG_FUSED_NORM); none when gamma_X is
    None (X already normed)."""
    from nkilib.core.utils.common_types import QuantizationType
    from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg

    norm = gamma_X is not None
    return attention_block_tkg(
        X=X, X_hidden_dim_actual=None, rmsnorm_X_enabled=norm, rmsnorm_X_eps=eps_X if norm else None,
        rmsnorm_X_gamma=gamma_X, W_qkv=W_qkv, bias_qkv=None, quantization_type_qkv=QuantizationType.NONE,
        weight_dequant_scale_qkv=None, input_dequant_scale_qkv=None, rmsnorm_QK_pre_rope_enabled=True,
        rmsnorm_QK_pre_rope_eps=norm_eps, rmsnorm_QK_pre_rope_W_Q=q_norm, rmsnorm_QK_pre_rope_W_K=k_norm, cos=cos,
        sin=sin, rope_contiguous_layout=True, rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=0.0,
        rmsnorm_QK_post_rope_W_Q=None, rmsnorm_QK_post_rope_W_K=None, K_cache_transposed=False,
        active_blocks_table=active_blocks_table, K_cache=K_cache, V_cache=V_cache, attention_mask=attention_mask,
        sink=None, update_cache=True, kv_cache_update_idx=kv_cache_update_idx, W_out=None, bias_out=None,
        quantization_type_out=QuantizationType.NONE, weight_dequant_scale_out=None, input_dequant_scale_out=None,
        transposed_out=False, out_in_sb=out_in_sb, softmax_scale=softmax_scale, pos_ids=pos_ids,
        swa_start_pos_ids=swa_start_pos_ids, max_context_len=max_context_len)


def _tkg_attention_norm_sb_impl(X, gamma_X, eps_X, W_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
                                K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len,
                                softmax_scale, swa_start_pos_ids):
    """MUSE_GLIMMER_TKG_SB_OUT: _tkg_attention_norm_impl with the attention output kept in SBUF, [d_head, B * q_heads]
    (both cores hold it), stored by core 0 as [B * q_heads, d_head] rows after a PE transpose."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    res, k_cache, v_cache = _tkg_attention_norm_impl(
        X, gamma_X, eps_X, W_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache, V_cache,
        attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale, swa_start_pos_ids,
        out_in_sb=True)
    return _store_attn_rows(res), k_cache, v_cache


def _store_attn_rows(res):
    """The SBUF attention output [d_head, B * q_heads] as [B * q_heads, d_head] rows in HBM, by core 0 after a PE
    transpose (one descriptor a row)."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    D, BH = res.shape
    out = nl.ndarray((BH, D), dtype=res.dtype, buffer=nl.shared_hbm, name="attn_rows")
    _, _, prg_id = get_verified_program_sharding_info("muse_tkg_sb_out", (0, 1), 2)
    if prg_id == 0:
        ps = nl.ndarray((BH, D), dtype=res.dtype, buffer=nl.psum, name="attn_rows_psum")
        nisa.nc_transpose(ps, res)
        rows = nl.ndarray((BH, D), dtype=res.dtype, buffer=nl.sbuf, name="attn_rows_sb")
        nisa.tensor_copy(rows, ps)
        nisa.dma_copy(out, rows)
    return out


def _norm_add_sb(Y, R, gamma_a, gamma_b, eps_a, eps_b, n_prgs, prg_id, tag, part=None, store_x=True):
    """_post_norm_add's math on every core, in attention_block_tkg's SBUF input layout: [128, B, H / 128] where column
    c * Hs + j of partition p holds element c * 128 * Hs + p * Hs + j (Hs = H / 128 / n_prgs, c the core's shard).
    Returns x (the normed sum, bf16, in SBUF); h and x are also stored to HBM, each core its own shard. With ``part``
    (core, cores) and n_prgs 1 (MUSE_GLIMMER_TKG_HEADSPLIT's one-core layout), each core stores its share of the
    partitions instead."""
    import nki.isa as nisa
    import nki.language as nl

    B, H = Y.shape
    P = nl.tile_size.pmax
    F = H // P
    Fs = F // n_prgs

    def view(t):  # [B, H] in HBM as [P, B, n_prgs, Fs]
        return t.reshape_dim(dim=1, shape=[n_prgs, P, Fs]).permute(dims=[2, 0, 1, 3])

    def load(dst, src):
        nisa.dma_copy(dst=dst.reshape((P, B, n_prgs, Fs)), src=view(src))

    y = nl.ndarray((P, B, F), dtype=Y.dtype, buffer=nl.sbuf, name=f"{tag}_y")
    r = nl.ndarray((P, B, F), dtype=Y.dtype, buffer=nl.sbuf, name=f"{tag}_r")
    if not MLP_KERN:
        load(y, Y)
        load(r, R)
    gammas = []
    for i, g in enumerate((gamma_a, gamma_b)):
        gs = nl.ndarray((P, F), dtype=g.dtype, buffer=nl.sbuf, name=f"{tag}_g{i}")
        nisa.dma_copy(dst=gs.reshape((P, n_prgs, Fs)),
                      src=g.reshape_dim(dim=1, shape=[n_prgs, P, Fs]).permute(dims=[2, 0, 1, 3])
                      .flatten_dims(start_dim=1, end_dim=2))
        gammas.append(gs)
    if MLP_KERN:  # in-order DMA queues: what does not wait for the all-reduce goes first
        load(r, R)
        load(y, Y)
    ones = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_ones")
    nisa.memset(ones, value=1.0)

    def norm(src, gs, eps, dst, k):
        sq = nl.ndarray((P, B, F), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_sq{k}")
        nisa.tensor_tensor(sq, src, src, nl.multiply, engine=nisa.vector_engine)
        part = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_part{k}")
        nisa.tensor_reduce(part, nl.add, sq, axis=2)
        tot = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.psum, name=f"{tag}_tot{k}")
        nisa.nc_matmul(stationary=ones, moving=part, dst=tot)
        ms = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_ms{k}")
        nisa.tensor_scalar(ms, tot, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=eps,
                           engine=nisa.vector_engine)
        rs = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_rs{k}")
        nisa.tensor_scalar(rs, ms, op0=nl.rsqrt, operand0=None, engine=nisa.gpsimd_engine)
        xs = nl.ndarray((P, B, F), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_xs{k}")
        nisa.tensor_tensor(xs, src, rs.expand_dim(dim=2).broadcast(dim=2, size=F), nl.multiply)
        nisa.tensor_tensor(dst, xs, gs.expand_dim(dim=1).broadcast(dim=1, size=B), nl.multiply)

    def store(dst_hbm, src):
        if part is not None:
            c, n = part
            p0, p1 = c * P // n, (c + 1) * P // n
            nisa.dma_copy(dst=view(dst_hbm).slice(dim=0, start=p0, end=p1),
                          src=src.reshape((P, B, n_prgs, Fs))[p0:p1, :, :, :])
            return
        shard = src.reshape((P, B, n_prgs, Fs))[:, :, prg_id:prg_id + 1, :]
        nisa.dma_copy(dst=view(dst_hbm).slice(dim=2, start=prg_id, end=prg_id + 1), src=shard)

    h_out = nl.ndarray((B, H), dtype=Y.dtype, buffer=nl.shared_hbm, name=f"{tag}_h")
    x_out = nl.ndarray((B, H), dtype=Y.dtype, buffer=nl.shared_hbm, name=f"{tag}_x")
    ny = nl.ndarray((P, B, F), dtype=Y.dtype, buffer=nl.sbuf, name=f"{tag}_ny")
    norm(y, gammas[0], eps_a, ny, "a")
    h = nl.ndarray((P, B, F), dtype=Y.dtype, buffer=nl.sbuf, name=f"{tag}_hrow")
    nisa.tensor_tensor(h, r, ny, nl.add)
    store(h_out, h)
    x = nl.ndarray((P, B, F), dtype=Y.dtype, buffer=nl.sbuf, name=f"{tag}_xrow")
    norm(h, gammas[1], eps_b, x, "b")
    if store_x:
        store(x_out, x)
    return x, h_out, x_out


def _norm_add_attention_sb_impl(Y, R, gamma_a, gamma_b, eps_a, eps_b, W_qkv, q_norm, k_norm, norm_eps, cos, sin,
                                active_blocks_table, K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids,
                                max_context_len, softmax_scale, swa_start_pos_ids):
    """MUSE_GLIMMER_NORM_ATTN: _post_norm_add after the MLP all-reduce and the next layer's attention in one kernel.
    The normed row stays in SBUF as the attention's input (no input norm in the kernel, no HBM round trip), and the
    attention's own loads (its QKV weights first) can start while the norms wait for the all-reduced row. Returns h,
    x (the normed row, for the output gate) and the attention rows as _tkg_attention_norm_sb_impl."""
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    _, n_prgs, prg_id = get_verified_program_sharding_info("muse_norm_attn", (0, 1), 2)
    x_sb, h_out, x_out = _norm_add_sb(Y, R, gamma_a, gamma_b, eps_a, eps_b, n_prgs, prg_id, "nat")
    res, k_cache, v_cache = _tkg_attention_norm_impl(
        x_sb, None, 0.0, W_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache, V_cache,
        attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale, swa_start_pos_ids,
        out_in_sb=True)
    return h_out, x_out, _store_attn_rows(res), k_cache, v_cache


def _store_hs_rows(res, out, s):
    """MUSE_GLIMMER_TKG_HEADSPLIT: core s's SBUF attention output [d_head, B] (its one query head) as rows b * 2 + s of
    ``out`` [B * 2, d_head] in HBM, after a PE transpose (one descriptor a row)."""
    import nki.isa as nisa
    import nki.language as nl

    D, B = res.shape
    ps = nl.ndarray((B, D), dtype=res.dtype, buffer=nl.psum, name="hs_rows_psum")
    nisa.nc_transpose(ps, res)
    rows = nl.ndarray((B, D), dtype=res.dtype, buffer=nl.sbuf, name="hs_rows_sb")
    nisa.tensor_copy(rows, ps)
    nisa.dma_copy(dst=out.reshape((B, 2, D)).slice(dim=1, start=s, end=s + 1), src=rows.reshape((B, 1, D)))


def _hs_attend(X, gamma_X, eps_X, W_a, W_b, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache,
               V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
               swa_start_pos_ids, s, B, dtype):
    """MUSE_GLIMMER_TKG_HEADSPLIT: core s's one-core attention on its query head (W_a for core 0, W_b for core 1,
    [H, 3 d] each), which also writes the new K / V (both cores the same values). Returns the attention rows
    [B * 2, d] in shared HBM."""
    import nki.language as nl

    from sglang_neuron.ops.attention import attn_hwdge
    from sglang_neuron.ops.attention.attention_decode_paged import _one_core_view

    D = V_cache.shape[-1]
    out = nl.ndarray((B * 2, D), dtype=dtype, buffer=nl.shared_hbm, name="hs_attn_rows")
    # the platform's opt-in attention_block_tkg patches (QWEN3_VL_MOE_ATTN_*, ops/attention/attn_hwdge.py) apply here
    with _one_core_view(), attn_hwdge.maybe():
        res, _, _ = _tkg_attention_norm_impl(
            X, gamma_X, eps_X, W_a if s == 0 else W_b, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
            K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
            swa_start_pos_ids, out_in_sb=True)
    _store_hs_rows(res, out, s)
    return out


def _hs_attention_sb_impl(X, gamma_X, eps_X, W_a, W_b, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
                          K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len,
                          softmax_scale, swa_start_pos_ids):
    """MUSE_GLIMMER_TKG_HEADSPLIT: _tkg_attention_norm_sb_impl with the cores split by query head (_hs_attend).
    Returns the attention rows [B * 2, d_head] as _store_attn_rows does, and the caches."""
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    _, _, s = get_verified_program_sharding_info("muse_hs_attn", (0, 1), 2)
    out = _hs_attend(X, gamma_X, eps_X, W_a, W_b, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
                     K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
                     swa_start_pos_ids, s, X.shape[0], X.dtype)
    return out, K_cache, V_cache


def _hs_norm_add_attention_sb_impl(Y, R, gamma_a, gamma_b, eps_a, eps_b, W_a, W_b, q_norm, k_norm, norm_eps, cos,
                                   sin, active_blocks_table, K_cache, V_cache, attention_mask, kv_cache_update_idx,
                                   pos_ids, max_context_len, softmax_scale, swa_start_pos_ids):
    """MUSE_GLIMMER_NORM_ATTN with MUSE_GLIMMER_TKG_HEADSPLIT: each core does the whole norm-add (no cross-core sums;
    each stores half the partitions of h and x), then its one-core attention on its query head."""
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    _, n_prgs, s = get_verified_program_sharding_info("muse_hs_norm_attn", (0, 1), 2)
    x_sb, h_out, x_out = _norm_add_sb(Y, R, gamma_a, gamma_b, eps_a, eps_b, 1, 0, "hna", part=(s, n_prgs))
    out = _hs_attend(x_sb, None, 0.0, W_a, W_b, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
                     K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
                     swa_start_pos_ids, s, Y.shape[0], Y.dtype)
    return h_out, x_out, out, K_cache, V_cache


def _hs_gate_oproj(res, x_sb, G, O, s, out):
    """MUSE_GLIMMER_HS_OPROJ: core s's output gate and o_proj partial. res [d, B] its attention head in SBUF (d on the
    partitions); x_sb [128, B, F] the normed input in SBUF (partition p holds elements p * F .. p * F + F - 1, F = H /
    128); G [2, H, d] and O [2, d, F, 128] in HBM. The two cores' sigmoid(x @ G_s) * attn_s @ O_s summed into out [1, H]
    ([128, F], as the norm-add kernels lay the row; core s stores half the columns). One-row graphs (B 1)."""
    import nki.isa as nisa
    import nki.language as nl

    D, B = res.shape
    P = nl.tile_size.pmax
    F = x_sb.shape[2]
    H = P * F
    wg = nl.ndarray((P, F, D), dtype=G.dtype, buffer=nl.sbuf, name="hso_wg")
    nisa.dma_copy(dst=wg, src=G.reshape((2, P, F, D)).select(dim=0, index=s))
    wo = nl.ndarray((D, F, P), dtype=O.dtype, buffer=nl.sbuf, name="hso_wo")
    nisa.dma_copy(dst=wo, src=O.select(dim=0, index=s))
    # the gate, [d, B] like res: sum over the 128-row chunks j of G_s[p * F + j, :] x[p * F + j]
    g = nl.ndarray((D, B), dtype=nl.float32, buffer=nl.psum, name="hso_g")
    for j in range(F):
        nisa.nc_matmul(g, wg[:, j, :], x_sb[:, :, j], accumulate=j > 0)
    # rounded as HF's bf16 eager does: the gate projection to bf16, its sigmoid to bf16
    gb = nl.ndarray((D, B), dtype=res.dtype, buffer=nl.sbuf, name="hso_gb")
    nisa.tensor_copy(dst=gb, src=g, engine=nisa.vector_engine)
    sig = nl.ndarray((D, B), dtype=res.dtype, buffer=nl.sbuf, name="hso_sig")
    nisa.activation(dst=sig, op=nl.sigmoid, data=gb)
    gated = nl.ndarray((D, B), dtype=res.dtype, buffer=nl.sbuf, name="hso_gated")
    nisa.tensor_tensor(gated, res, sig, nl.multiply)
    # o_proj: output column p * F + j at partition p, column j
    ps = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.psum, name="hso_ps")
    for j in range(F):
        nisa.nc_matmul(ps[:, j:j + 1], wo[:, j, :], gated, accumulate=False)
    # core s stores columns [s * F / 2, (s + 1) * F / 2) of the sum: it sends the other core the other half of its
    # partial and adds the half it receives (fp32, then bf16 once)
    Fh = F // 2
    mine = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf, name="hso_mine")
    nisa.tensor_copy(dst=mine, src=ps, engine=nisa.vector_engine)
    got = nl.ndarray((P, Fh), dtype=nl.float32, buffer=nl.sbuf, name="hso_got")
    o = 1 - s
    nisa.sendrecv(src=mine[:, o * Fh:(o + 1) * Fh], dst=got, send_to_rank=o, recv_from_rank=o, pipe_id=0,
                  dma_engine=nisa.dma_engine.gpsimd_dma)
    y = nl.ndarray((P, Fh), dtype=res.dtype, buffer=nl.sbuf, name="hso_y")
    nisa.tensor_tensor(y, mine[:, s * Fh:(s + 1) * Fh], got, nl.add)
    nisa.dma_copy(dst=out.reshape((P, F)).slice(dim=1, start=s * Fh, end=(s + 1) * Fh), src=y)


def _hs_attend_op(X, x_sb, W_a, W_b, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache, V_cache,
                  attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale, swa_start_pos_ids,
                  G, O, s, dtype):
    """MUSE_GLIMMER_HS_OPROJ: core s's one-core attention on its query head (X the normed input, in SBUF as x_sb when
    given), then the gate and o_proj (_hs_gate_oproj). Returns the rank's [1, H] o_proj row in shared HBM."""
    import nki.isa as nisa
    import nki.language as nl

    from sglang_neuron.ops.attention import attn_hwdge
    from sglang_neuron.ops.attention.attention_decode_paged import _one_core_view

    P = nl.tile_size.pmax
    H = G.shape[1]
    F = H // P
    out = nl.ndarray((1, H), dtype=dtype, buffer=nl.shared_hbm, name="hso_row")
    if x_sb is None:
        x_sb = nl.ndarray((P, 1, F), dtype=dtype, buffer=nl.sbuf, name="hso_x")
        nisa.dma_copy(dst=x_sb.reshape((P, F)), src=X.reshape((P, F)))
    with _one_core_view(), attn_hwdge.maybe():
        res, _, _ = _tkg_attention_norm_impl(
            x_sb, None, 0.0, W_a if s == 0 else W_b, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
            K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
            swa_start_pos_ids, out_in_sb=True)
    _hs_gate_oproj(res, x_sb, G, O, s, out)
    return out


def _hs_attention_op_impl(X, W_a, W_b, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache, V_cache,
                          attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
                          swa_start_pos_ids, G, O):
    """MUSE_GLIMMER_HS_OPROJ: the first layer's head-split attention (X [1, 1, H] already normed) with each core's gate
    and o_proj. Returns the [1, H] o_proj row and the caches."""
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    _, _, s = get_verified_program_sharding_info("muse_hs_op", (0, 1), 2)
    out = _hs_attend_op(X, None, W_a, W_b, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache, V_cache,
                        attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
                        swa_start_pos_ids, G, O, s, X.dtype)
    return out, K_cache, V_cache


def _hs_norm_add_attention_op_impl(Y, R, gamma_a, gamma_b, eps_a, eps_b, W_a, W_b, q_norm, k_norm, norm_eps, cos,
                                   sin, active_blocks_table, K_cache, V_cache, attention_mask, kv_cache_update_idx,
                                   pos_ids, max_context_len, softmax_scale, swa_start_pos_ids, G, O):
    """MUSE_GLIMMER_HS_OPROJ under MUSE_GLIMMER_NORM_ATTN: _hs_norm_add_attention_sb_impl with the gate and o_proj
    after the attention (_hs_gate_oproj)."""
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    _, n_prgs, s = get_verified_program_sharding_info("muse_hs_norm_op", (0, 1), 2)
    x_sb, h_out, x_out = _norm_add_sb(Y, R, gamma_a, gamma_b, eps_a, eps_b, 1, 0, "hno", part=(s, n_prgs))
    out = _hs_attend_op(None, x_sb, W_a, W_b, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache,
                        V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
                        swa_start_pos_ids, G, O, s, Y.dtype)
    return h_out, x_out, out, K_cache, V_cache



def _norm_add_mlp_impl(Y, R, gamma_a, gamma_b, eps_a, eps_b, GU, Dn):
    """MUSE_GLIMMER_MLP_KERN: h = R + norm_a(Y), x = norm_b(h) on each core (_norm_add_sb), then the MLP of core s's
    half of the rank's intermediate columns: GU [H, 2 I] (gate columns, then up), Dn [I, H] in HBM. One row (B 1).
    x_sb holds element p * F + j at [p, 0, j], so chunk j of the contraction is rows p * F + j of GU (contiguous per
    partition in GU viewed as [128, F, 2 I]). The intermediate tile m holds element m * 128 + p at partition p, the down
    output tile t columns t * 128 .. t * 128 + 127. Returns h [1, H] and the rank's MLP row [1, H] (both cores' fp32
    partials summed, then bf16)."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    _, n_prgs, s = get_verified_program_sharding_info("muse_norm_mlp", (0, 1), 2)
    B, H = Y.shape
    P = nl.tile_size.pmax
    F = H // P
    I = Dn.shape[0]
    Ic = I // 2  # this core's intermediate columns
    M = (Ic + P - 1) // P
    msz = [min(P, Ic - m * P) for m in range(M)]
    NT = H // P
    x_sb, h_out, _ = _norm_add_sb(Y, R, gamma_a, gamma_b, eps_a, eps_b, 1, 0, "nmlp", part=(s, n_prgs),
                                  store_x=False)
    # weights: gate and up in 13 chunk groups of the contraction (so the first matmuls need only the first group),
    # down by its intermediate tiles
    GUv = GU.reshape((P, F, 2 * I))
    groups = 13
    jg = [(g * F // groups, (g + 1) * F // groups) for g in range(groups)]
    wg, wu = [], []
    for g, (j0, j1) in enumerate(jg):
        a = nl.ndarray((P, j1 - j0, Ic), dtype=GU.dtype, buffer=nl.sbuf, name=f"mk_wg{g}")
        nisa.dma_copy(dst=a, src=GUv.slice(dim=1, start=j0, end=j1).slice(dim=2, start=s * Ic, end=(s + 1) * Ic))
        b = nl.ndarray((P, j1 - j0, Ic), dtype=GU.dtype, buffer=nl.sbuf, name=f"mk_wu{g}")
        nisa.dma_copy(dst=b, src=GUv.slice(dim=1, start=j0, end=j1)
                      .slice(dim=2, start=I + s * Ic, end=I + (s + 1) * Ic))
        wg.append(a)
        wu.append(b)
    wd = []
    for m in range(M):
        r0 = s * Ic + m * P
        t = nl.ndarray((msz[m], H), dtype=Dn.dtype, buffer=nl.sbuf, name=f"mk_wd{m}")
        nisa.dma_copy(dst=t, src=Dn.slice(dim=0, start=r0, end=r0 + msz[m]))
        wd.append(t)
    # gate and up: column m of gp (gate) / M + m (up) accumulates tile m over the F chunks
    gp = nl.ndarray((P, 2 * M), dtype=nl.float32, buffer=nl.psum, name="mk_gp")
    for g, (j0, j1) in enumerate(jg):
        for j in range(j0, j1):
            for m in range(M):
                c0 = m * P
                nisa.nc_matmul(gp[0:msz[m], m:m + 1], wg[g][:, j - j0, c0:c0 + msz[m]], x_sb[:, :, j],
                               accumulate=j > 0)
                nisa.nc_matmul(gp[0:msz[m], M + m:M + m + 1], wu[g][:, j - j0, c0:c0 + msz[m]], x_sb[:, :, j],
                               accumulate=j > 0)
    # as the graph rounds: gate and up to bf16, silu(gate) to bf16, the product to bf16
    gu = nl.ndarray((P, 2 * M), dtype=Y.dtype, buffer=nl.sbuf, name="mk_gu")
    act = nl.ndarray((P, M), dtype=Y.dtype, buffer=nl.sbuf, name="mk_act")
    sg = nl.ndarray((P, M), dtype=Y.dtype, buffer=nl.sbuf, name="mk_silu")
    for m in range(M):
        n = msz[m]
        nisa.tensor_copy(dst=gu[0:n, m:m + 1], src=gp[0:n, m:m + 1], engine=nisa.vector_engine)
        nisa.tensor_copy(dst=gu[0:n, M + m:M + m + 1], src=gp[0:n, M + m:M + m + 1], engine=nisa.vector_engine)
        nisa.activation(dst=sg[0:n, m:m + 1], op=nl.silu, data=gu[0:n, m:m + 1])
        nisa.tensor_tensor(act[0:n, m:m + 1], sg[0:n, m:m + 1], gu[0:n, M + m:M + m + 1], nl.multiply)
    # down: output tile t (columns t * 128 ..) at column t of op, summed over the intermediate tiles
    op = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum, name="mk_op")
    for m in range(M):
        n = msz[m]
        for t in range(NT):
            nisa.nc_matmul(op[:, t:t + 1], wd[m][0:n, t * P:(t + 1) * P], act[0:n, m:m + 1], accumulate=m > 0)
    # core s stores output tiles [s * NT / 2, (s + 1) * NT / 2): it sends the other core the other half of its partial
    # and adds the half it receives (fp32, then bf16 once); a PE transpose makes each tile one contiguous row
    Th = NT // 2
    mine = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.sbuf, name="mk_mine")
    nisa.tensor_copy(dst=mine, src=op, engine=nisa.vector_engine)
    got = nl.ndarray((P, Th), dtype=nl.float32, buffer=nl.sbuf, name="mk_got")
    o = 1 - s
    nisa.sendrecv(src=mine[:, o * Th:(o + 1) * Th], dst=got, send_to_rank=o, recv_from_rank=o, pipe_id=1,
                  dma_engine=nisa.dma_engine.gpsimd_dma)
    y = nl.ndarray((P, Th), dtype=Y.dtype, buffer=nl.sbuf, name="mk_y")
    nisa.tensor_tensor(y, mine[:, s * Th:(s + 1) * Th], got, nl.add)
    yt = nl.ndarray((Th, P), dtype=Y.dtype, buffer=nl.psum, name="mk_yt")
    nisa.nc_transpose(yt, y)
    rows = nl.ndarray((Th, P), dtype=Y.dtype, buffer=nl.sbuf, name="mk_rows")
    nisa.tensor_copy(rows, yt)
    out = nl.ndarray((B, H), dtype=Y.dtype, buffer=nl.shared_hbm, name="mk_row")
    nisa.dma_copy(dst=out.reshape((NT, P)).slice(dim=0, start=s * Th, end=(s + 1) * Th), src=rows)
    return h_out, out


def _post_norm_add_impl(Y, R, gamma_a, gamma_b, eps_a, eps_b):
    """MUSE_GLIMMER_NORM_ADD: h = R + bf16(rms(Y) * gamma_a), x = bf16(rms(h) * gamma_b), on physical core 0.
    Y, R [B, H] bf16; gamma_a, gamma_b [1, H] fp32 (1 + w for a centered norm). The row lives as [128, B, H / 128]
    (partition p holds the H / 128 contiguous elements from p * H / 128); the sums over the partitions go through a
    ones matmul. Returns h and x, [B, H] each."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    B, H = Y.shape
    P = nl.tile_size.pmax
    F = H // P
    h_out = nl.ndarray((B, H), dtype=Y.dtype, buffer=nl.shared_hbm, name="pna_h")
    x_out = nl.ndarray((B, H), dtype=Y.dtype, buffer=nl.shared_hbm, name="pna_x")
    _, _, prg_id = get_verified_program_sharding_info("muse_post_norm_add", (0, 1), 2)
    if prg_id == 0:
        def rows(t):  # [B, H] in HBM as [P, B, F]
            return t.reshape_dim(dim=1, shape=[P, F]).permute(dims=[1, 0, 2])

        y = nl.ndarray((P, B, F), dtype=Y.dtype, buffer=nl.sbuf, name="pna_y")
        r = nl.ndarray((P, B, F), dtype=Y.dtype, buffer=nl.sbuf, name="pna_r")
        nisa.dma_copy(dst=y, src=rows(Y), dge_mode=3)
        nisa.dma_copy(dst=r, src=rows(R), dge_mode=3)
        gammas = []
        for i, g in enumerate((gamma_a, gamma_b)):
            gs = nl.ndarray((P, F), dtype=g.dtype, buffer=nl.sbuf, name=f"pna_g{i}")
            nisa.dma_copy(dst=gs, src=g.flatten_dims(start_dim=0, end_dim=1).reshape_dim(dim=0, shape=[P, F]),
                          dge_mode=3)
            gammas.append(gs)
        ones = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf, name="pna_ones")
        nisa.memset(ones, value=1.0)

        def norm(src, gs, eps, dst, tag):
            # no activation-engine function here: its rsqrt reloaded the engine's function table (1.3 us, once a
            # kernel, on the chain), so the square is a vector multiply and the rsqrt runs on GpSimd
            sq = nl.ndarray((P, B, F), dtype=nl.float32, buffer=nl.sbuf, name=f"pna_sq{tag}")
            nisa.tensor_tensor(sq, src, src, nl.multiply, engine=nisa.vector_engine)
            part = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.sbuf, name=f"pna_part{tag}")
            nisa.tensor_reduce(part, nl.add, sq, axis=2)
            tot = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.psum, name=f"pna_tot{tag}")
            nisa.nc_matmul(stationary=ones, moving=part, dst=tot)
            ms = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.sbuf, name=f"pna_ms{tag}")
            nisa.tensor_scalar(ms, tot, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=eps,
                              engine=nisa.vector_engine)
            rs = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.sbuf, name=f"pna_rs{tag}")
            nisa.tensor_scalar(rs, ms, op0=nl.rsqrt, operand0=None, engine=nisa.gpsimd_engine)
            xs = nl.ndarray((P, B, F), dtype=nl.float32, buffer=nl.sbuf, name=f"pna_xs{tag}")
            nisa.tensor_tensor(xs, src, rs.expand_dim(dim=2).broadcast(dim=2, size=F), nl.multiply)
            nisa.tensor_tensor(dst, xs, gs.expand_dim(dim=1).broadcast(dim=1, size=B), nl.multiply)

        ny = nl.ndarray((P, B, F), dtype=Y.dtype, buffer=nl.sbuf, name="pna_ny")
        norm(y, gammas[0], eps_a, ny, "a")
        h = nl.ndarray((P, B, F), dtype=Y.dtype, buffer=nl.sbuf, name="pna_hrow")
        nisa.tensor_tensor(h, r, ny, nl.add)
        nisa.dma_copy(dst=rows(h_out), src=h, dge_mode=3)
        x = nl.ndarray((P, B, F), dtype=Y.dtype, buffer=nl.sbuf, name="pna_xrow")
        norm(h, gammas[1], eps_b, x, "b")
        nisa.dma_copy(dst=rows(x_out), src=x, dge_mode=3)
    return h_out, x_out


_post_norm_add = _nki.jit(_post_norm_add_impl) if _nki is not None else None
_tkg_attention = _nki.jit(_tkg_attention_impl) if _nki is not None else None
_tkg_attention_norm = _nki.jit(_tkg_attention_norm_impl) if _nki is not None else None
_tkg_attention_norm_sb = _nki.jit(_tkg_attention_norm_sb_impl) if _nki is not None else None
_norm_add_attention_sb = _nki.jit(_norm_add_attention_sb_impl) if _nki is not None else None
_hs_attention_sb = _nki.jit(_hs_attention_sb_impl) if _nki is not None else None
_hs_norm_add_attention_sb = _nki.jit(_hs_norm_add_attention_sb_impl) if _nki is not None else None
_hs_attention_op = _nki.jit(_hs_attention_op_impl) if _nki is not None else None
_hs_norm_add_attention_op = _nki.jit(_hs_norm_add_attention_op_impl) if _nki is not None else None
_norm_add_mlp = _nki.jit(_norm_add_mlp_impl) if _nki is not None else None


def _rope(x, cos, sin):
    """x [T, N, D]; cos / sin [T, D]; rotate-half, as HF apply_rotary_pos_emb."""
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos[:, None, :] + rot * sin[:, None, :]).to(x.dtype)


class MLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x)), the intermediate dimension sharded over the attention TP."""

    def __init__(self, config: MuseGlimmerTextConfig):
        super().__init__()
        self.attn_tp_group = groups.get_neuron_attn_tp_group()
        tp = self.attn_tp_group.world_size
        if config.intermediate_size % tp:
            raise ValueError(f"an intermediate size of {config.intermediate_size} does not shard over {tp} ranks")
        rows = config.intermediate_size // tp
        self.gate_up_weight = nn.Parameter(torch.empty(config.hidden_size, 2 * rows, dtype=DTYPE))
        self.down_weight = nn.Parameter(torch.empty(rows, config.hidden_size, dtype=DTYPE))
        set_weight_loader(self.gate_up_weight, weights.gate_up_loader(rows, fused=False))
        set_weight_loader(self.down_weight, weights.row_parallel_loader(rows))

    def forward(self, x):
        gate, up = (x @ self.gate_up_weight).chunk(2, dim=-1)
        return neuron_collectives.all_reduce(self.attn_tp_group, (F.silu(gate) * up) @ self.down_weight)

    def forward_split(self, x):
        """MUSE_GLIMMER_MLP_SPLIT: gate and up as two matmuls on the weight's two column halves."""
        rows = self.down_weight.shape[0]
        gate = x @ self.gate_up_weight[:, :rows]
        up = x @ self.gate_up_weight[:, rows:]
        return neuron_collectives.all_reduce(self.attn_tp_group, (F.silu(gate) * up) @ self.down_weight)


class DecoderLayer(nn.Module):
    def __init__(self, config: MuseGlimmerTextConfig, layer_idx: int):
        super().__init__()
        h = config.hidden_size
        self.input_layernorm = CenteredRMSNorm(h, config.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(h, config.post_norm_eps)
        self.pre_feedforward_layernorm = CenteredRMSNorm(h, config.rms_norm_eps)
        self.post_feedforward_layernorm = CenteredRMSNorm(h, config.post_norm_eps)
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, positions, cos, sin, md):
        x = x + self.post_attention_layernorm(self.self_attn(self.input_layernorm(x), positions, cos, sin, md))
        return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


class MuseGlimmerGraph(nn.Module):
    """One role graph: ``phase`` "prefill" or "decode"."""

    def __init__(self, config: MuseGlimmerTextConfig, phase: str, vision: bool = False):
        super().__init__()
        # an image- and video-serving launch: the prefill takes the vision rows and each token's row index
        self.vision = vision and phase == "prefill"
        if phase not in ("prefill", "decode"):
            raise ValueError(f"a role graph is a prefill or a decode, not {phase!r}")
        self.config = config
        self.phase = phase
        self.tp_group = get_attn_tp_group()
        self.lm_head_tp_group = group = groups.get_neuron_attn_tp_group()
        self.embed_tokens = VocabDimShardedEmbedding(config.vocab_size, config.hidden_size, dtype=DTYPE,
                                                     tp_group=group.device_group)
        self.layers = nn.ModuleList([DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        for layer in self.layers:
            layer.self_attn.dense_decode = DENSE_DECODE and phase == "decode"
            layer.self_attn.tkg_decode = TKG_ATTN and phase == "decode"
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = ColumnParallelLinear(config.hidden_size, config.vocab_size, dtype=DTYPE, gather_output=True,
                                            tp_group=group.device_group,
                                            weight_layout="in_out" if LM_HEAD_IN_OUT else "out_in")
        set_weight_loader(self.embed_tokens.weight,
                          weights.vocab_rows_loader(self.embed_tokens.vocab_size_per_rank, config.hidden_size))
        rows = weights.vocab_rows_loader(self.lm_head.out_features_per_rank, config.hidden_size)
        if LM_HEAD_IN_OUT:
            rows = SafetensorsWeightLoader(transform=lambda slices, rank, f=rows.transform: f(slices, rank).t())
        set_weight_loader(self.lm_head.weight, rows)
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, config.head_dim, 2, dtype=torch.float)
                                                / config.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # the layers the runtime keys attention metadata by, and each one's window
        self.layer_names = [layer.self_attn.name for layer in self.layers]
        self.sliding_windows = config.windows()

    def _rope_tables(self, positions):
        freqs = positions.float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(DTYPE), emb.sin().to(DTYPE)

    @torch.no_grad()
    def forward(self, input_ids, positions, attn_metadata, sampling_positions, rank, vision_rows=None,
                vision_index=None):
        h = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        h = _rms(h, self.config.rms_norm_eps).to(h.dtype)
        if self.vision:
            # each media token's embedding from the vision graph's rows (already normed: perception_emb_norm), as HF
            # MuseGlimmerModel's masked_scatter; a text token's index points at the zero row past the last
            rows = vision_rows.index_select(0, vision_index.to(torch.int64)).to(h.dtype)
            h = torch.where((vision_index < vision_rows.shape[0] - 1).unsqueeze(-1), rows, h)
        cos, sin = self._rope_tables(positions)
        if self.phase == "decode" and TKG_ATTN:
            from sglang_neuron.ops.attention.attention_decode_paged import paged_decode_inputs

            if self.layers[0].self_attn.num_kv_heads != 1:
                raise ValueError("MUSE_GLIMMER_TKG_ATTN reads one KV head a rank (an attention TP of at least the KV heads)")
            full = next(l.self_attn.name for l in self.layers if l.self_attn.sliding_window is None)
            fmd = attn_metadata[full]
            a0 = self.layers[0].self_attn
            # every layer reads the full layers' table (positions from table index); a sliding layer masks its window
            inputs = paged_decode_inputs(fmd["block_table_tensor"], fmd["slot_mapping"].reshape(-1), positions,
                                         kv_heads=1, q_heads=a0.num_heads, page=fmd["block_size"])
            half = self.config.head_dim // 2
            cos_h = cos[:, :half].t().unsqueeze(-1).contiguous()
            sin_h = sin[:, :half].t().unsqueeze(-1).contiguous()
            window = self.config.sliding_window
            swa_start = torch.clamp(inputs.pos_ids - (window - 1), min=0.0)
            if NORM_ADD and TKG_FUSED_NORM and h.shape[0] == 1:
                return self._decode_norm_add(h, cos_h, sin_h, inputs, swa_start, sampling_positions)
            for layer in self.layers:
                a = layer.self_attn
                if TKG_FUSED_NORM:
                    norm = layer.input_layernorm
                    gamma = norm.gamma if GAMMA_F32 else (1.0 + norm.weight.float()).view(1, -1)
                    a.x_eps = norm.eps
                    attn = a.tkg(norm.decode(h), cos_h, sin_h, inputs, swa_start, residual=h, gamma=gamma)
                else:
                    attn = a.tkg(layer.input_layernorm(h), cos_h, sin_h, inputs, swa_start)
                h = h + layer.post_attention_layernorm.decode(attn)
                mlp = layer.mlp.forward_split if MLP_SPLIT else layer.mlp
                h = h + layer.post_feedforward_layernorm.decode(mlp(layer.pre_feedforward_layernorm.decode(h)))
            h = self.norm.decode(h.index_select(0, sampling_positions))
            logits = self.lm_head(h)
            cap = self.config.logit_cap
            return (torch.tanh(logits.float() * (self.config.output_multiplier / cap)) * cap).to(logits.dtype)
        for layer in self.layers:
            h = layer(h, positions, cos, sin, attn_metadata[layer.self_attn.name])
        h = self.norm(h.index_select(0, sampling_positions))
        logits = self.lm_head(h)
        cap = self.config.logit_cap
        return (torch.tanh(logits.float() * (self.config.output_multiplier / cap)) * cap).to(logits.dtype)

    def _decode_norm_add(self, h, cos_h, sin_h, inputs, swa_start, sampling_positions):
        """MUSE_GLIMMER_NORM_ADD: the TKG decode layers with each all-reduce followed by _post_norm_add (the norm of
        the all-reduced row, the residual add, and the norm of the sum that the next projection takes)."""
        from sglang_neuron.backend.stack import wrap_nki
        from sglang_neuron.utils.hardware_config import get_logical_nc_config

        pna = wrap_nki(_post_norm_add)[get_logical_nc_config()]
        centered = lambda n: n.gamma
        layers = self.layers
        x = layers[0].input_layernorm.decode(h)
        pending = None
        for i, layer in enumerate(layers):
            # x is this layer's normed input (the previous kernel's second norm), so the attention kernel skips its own
            if pending is None:
                attn = layer.self_attn.tkg(x, cos_h, sin_h, inputs, swa_start)
            elif pending[0].hs_oproj:  # the kernel also did the gate and o_proj: the rank's [1, H] row
                attn = neuron_collectives.all_reduce(pending[0].attn_tp_group, pending[1])
                pending = None
            else:  # NORM_ATTN: the attention already ran inside the previous layer's norm kernel
                attn = pending[0].tkg_out(pending[1], x)
                pending = None
            if MLP_KERN and MLP_SPLIT:
                # the norm-add and the MLP in one kernel; x (the MLP's normed input) stays in SBUF
                h, row = wrap_nki(_norm_add_mlp)[get_logical_nc_config()](
                    attn, h, centered(layer.post_attention_layernorm), centered(layer.pre_feedforward_layernorm),
                    float(layer.post_attention_layernorm.eps), float(layer.pre_feedforward_layernorm.eps),
                    layer.mlp.gate_up_weight, layer.mlp.down_weight)
                m = neuron_collectives.all_reduce(layer.mlp.attn_tp_group, row)
            else:
                h, x = pna(attn, h, centered(layer.post_attention_layernorm),
                           centered(layer.pre_feedforward_layernorm), float(layer.post_attention_layernorm.eps),
                           float(layer.pre_feedforward_layernorm.eps))
                m = layer.mlp.forward_split(x) if MLP_SPLIT else layer.mlp(x)
            if i + 1 < len(layers) and NORM_ATTN and TKG_SB_OUT:
                # this MLP's norm-add and the next layer's attention kernel in one; its output gate etc. after it
                nxt, a = layers[i + 1].input_layernorm, layers[i + 1].self_attn
                args = a.tkg_args(x, cos_h, sin_h, inputs, swa_start)
                if a.hs_oproj:
                    kern, args = _hs_norm_add_attention_op, (*a.hs_args(args), a.gate_hs, a.o_hs)
                elif a.headsplit:
                    kern, args = _hs_norm_add_attention_sb, a.hs_args(args)
                else:
                    kern = _norm_add_attention_sb
                res = wrap_nki(kern)[get_logical_nc_config()](
                    m, h, centered(layer.post_feedforward_layernorm), centered(nxt),
                    float(layer.post_feedforward_layernorm.eps), float(nxt.eps), *args)
                h, x, rows = res[:3]
                pending = (a, rows)
                continue
            if i + 1 < len(layers):
                nxt = layers[i + 1].input_layernorm
                gamma_b, eps_b = centered(nxt), float(nxt.eps)
            else:  # the final norm (x * w), row by row, so the sampled rows can be picked after it
                gamma_b, eps_b = self.norm.gamma, float(self.norm.eps)
            h, x = pna(m, h, centered(layer.post_feedforward_layernorm), gamma_b,
                       float(layer.post_feedforward_layernorm.eps), eps_b)
        logits = self.lm_head(x.index_select(0, sampling_positions))
        cap = self.config.logit_cap
        return (torch.tanh(logits.float() * (self.config.output_multiplier / cap)) * cap).to(logits.dtype)

    def get_kv_spec(self) -> KVSpec:
        return KVSpec(layers=[LayerSpec(name=name) for name in self.layer_names])

    def in_place_targets(self) -> dict:
        """With MUSE_GLIMMER_KV_ROW_WRITE, the caches the graph writes in place, which the warm-up proves."""
        if not KV_ROW_WRITE:
            return {}
        out = {}
        for layer in self.layers:
            a = layer.self_attn
            if a.num_kv_heads == 1:
                out[f"{a.name}.k_cache"], out[f"{a.name}.v_cache"] = a.k_cache, a.v_cache
        return out

    def bind_kv_cache(self, kv_caches: dict) -> None:
        for layer in self.layers:
            attn = layer.self_attn
            attn.k_cache, attn.v_cache = kv_caches[attn.name]

    def hf_weight_mappings(self) -> dict:
        m = {"embed_tokens.weight": f"{SRC}.embed_tokens.weight", "norm.weight": f"{SRC}.norm.weight",
             "lm_head.weight": "lm_head.weight"}
        if GAMMA_F32:
            m["norm.gamma"] = f"{SRC}.norm.weight"
        for i in range(len(self.layers)):
            s, d = f"{SRC}.layers.{i}", f"layers.{i}"
            m[f"{d}.self_attn.qkv_weight"] = [f"{s}.self_attn.{n}_proj.weight" for n in "qkv"]
            m[f"{d}.self_attn.gate_weight"] = f"{s}.self_attn.gate_proj.weight"
            m[f"{d}.self_attn.o_weight"] = f"{s}.self_attn.o_proj.weight"
            if self.layers[i].self_attn.headsplit:
                for c in range(2):
                    m[f"{d}.self_attn.qkv_h{c}"] = [f"{s}.self_attn.{n}_proj.weight" for n in "qkv"]
            if self.layers[i].self_attn.hs_oproj:
                m[f"{d}.self_attn.gate_hs"] = f"{s}.self_attn.gate_proj.weight"
                m[f"{d}.self_attn.o_hs"] = f"{s}.self_attn.o_proj.weight"
            for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                      "post_feedforward_layernorm"):
                m[f"{d}.{n}.weight"] = f"{s}.{n}.weight"
                if GAMMA_F32:
                    m[f"{d}.{n}.gamma"] = f"{s}.{n}.weight"
            m[f"{d}.mlp.gate_up_weight"] = [f"{s}.mlp.gate_proj.weight", f"{s}.mlp.up_proj.weight"]
            m[f"{d}.mlp.down_weight"] = f"{s}.mlp.down_proj.weight"
        return m

    def load_weights(self, checkpoint_path: str, device: torch.device) -> None:
        """This rank's shard of every decoder parameter; the vision tower's keys are not read."""
        checkpoint = SafetensorsCheckpoint(checkpoint_path)
        state = checkpoint.load_sharded_pipelined(self.tp_group.rank_in_group, self.tp_group.world_size, self,
                                                  self.hf_weight_mappings(), device).state_dict
        for k, t in state.items():
            if t.dtype != DTYPE and not k.endswith(".gamma"):
                state[k] = t.to(DTYPE)
        missing = sorted(set(dict(self.named_parameters())) - set(state))
        if missing:
            raise RuntimeError(f"Muse-Glimmer: the checkpoint did not provide {len(missing)} parameters, e.g. "
                               f"{missing[:4]}")
        self.load_state_dict(state, strict=False, assign=True)
