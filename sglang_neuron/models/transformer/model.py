# SPDX-License-Identifier: Apache-2.0
"""A dense decoder-only transformer as the runtime's role graphs: one class serves the prefill graph (one
request's chunk per forward) and the decode graph (one token per row), on attention TP.

A prefill runs the QKV kernel, which writes the chunk's K/V into its pages, then the segmented attention kernel over
the request's prior and the chunk. A decode runs one fused attention_block_tkg kernel per layer, which writes the
row's K/V itself. The attention and the MLP each all-reduce their output over the attention TP; the embedding and the
LM head are sharded by vocabulary, and the device sampler reads each rank's shard of the logits."""

import os

import torch
import torch.nn.functional as F
from sglang.srt.distributed.parallel_state import get_attn_tp_group
from torch import nn

import sglang_neuron.ops as NF
from sglang_neuron.layers import ColumnParallelLinear
from sglang_neuron.layers.embedding import VocabDimShardedEmbedding
from sglang_neuron.mem_cache.kv_cache import KVSpec, LayerSpec
from sglang_neuron.models.transformer import weights
from sglang_neuron.models.transformer.config import DTYPE, TransformerConfig
from sglang_neuron.ops.attention.attention_decode_paged import attention_decode_paged, paged_decode_inputs, paged_verify_inputs
from sglang_neuron.ops.attention.attention_decode_paged import residual_enabled as attention_residual_enabled
from sglang_neuron.ops.attention.qkv_paged import qkv_paged
from sglang_neuron.parallel import collectives as neuron_collectives
from sglang_neuron.parallel import groups
from sglang_neuron.utils.checkpoints import SafetensorsCheckpoint
from sglang_neuron.utils.weight_loader import set_weight_loader


# QWEN3_VL_MOE_ATTN_FUSED_NORM=1: decode attention applies the input RMSNorm inside its kernel (no torch norm first)
ATTN_FUSED_NORM_ENV = "QWEN3_VL_MOE_ATTN_FUSED_NORM"


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=DTYPE))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        return self.weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """cos and sin of each position over the rotary half-dimension, padded to half the head with cos 1 and sin 0 for
    the channels a partial RoPE passes through."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        rotary = config.rotary_dim
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, rotary, 2, dtype=torch.int64).float() / rotary))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.pass_through = (config.head_dim - rotary) // 2

    def forward(self, positions):
        """[T, head_dim / 2] cos and sin in DTYPE."""
        angles = positions.float()[:, None] * self.inv_freq[None, :]
        cos, sin = angles.cos(), angles.sin()
        if self.pass_through:
            cos = F.pad(cos, (0, self.pass_through), value=1.0)
            sin = F.pad(sin, (0, self.pass_through), value=0.0)
        return cos.to(DTYPE), sin.to(DTYPE)


class Attention(nn.Module):
    def __init__(self, config: TransformerConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.name = f"layers.{layer_idx}.self_attn"
        self.tp_group = get_attn_tp_group()
        self.attn_tp_group = groups.get_neuron_attn_tp_group()
        tp = self.tp_group.world_size
        if config.num_attention_heads % tp:
            raise ValueError(f"{config.num_attention_heads} attention heads do not shard over an attention TP of {tp}")
        if config.num_key_value_heads % tp and tp % config.num_key_value_heads:
            raise ValueError(f"{config.num_key_value_heads} KV heads neither shard over nor replicate across an "
                             f"attention TP of {tp}")
        self.head_dim = d = config.head_dim
        self.num_heads = config.num_attention_heads // tp
        self.num_kv_heads = max(1, config.num_key_value_heads // tp)
        self.scaling = d ** -0.5
        self.norm_eps = config.rms_norm_eps
        width = (self.num_heads + 2 * self.num_kv_heads) * d
        self.qkv_weight = nn.Parameter(torch.empty(config.hidden_size, width, dtype=DTYPE))
        self.qkv_bias = nn.Parameter(torch.empty(width, dtype=DTYPE)) if config.qkv_bias else None
        self.o_weight = nn.Parameter(torch.empty(self.num_heads * d, config.hidden_size, dtype=DTYPE))
        self.q_norm = RMSNorm(d, config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(d, config.rms_norm_eps) if config.qk_norm else None
        # bound by bind_kv_cache: [pages, kv_heads, page, d] each
        self.k_cache = None
        self.v_cache = None

        shard = (tp, self.num_heads * d, self.num_kv_heads * d, config.num_key_value_heads)
        set_weight_loader(self.qkv_weight, weights.fused_qkv_weight_loader(*shard))
        if self.qkv_bias is not None:
            set_weight_loader(self.qkv_bias, weights.fused_qkv_bias_loader(*shard))
        set_weight_loader(self.o_weight, weights.row_parallel_loader(self.num_heads * d))
        # QWEN3_VL_MOE_ATTN_HEADSPLIT (LNC2, 2 query heads and 1 KV head a rank): each physical core's own QKV columns
        # (its query head, K, V) and output-projection rows, one copy each (both graphs declare them)
        from sglang_neuron.ops.attention.attention_decode_paged import headsplit_enabled
        from sglang_neuron.utils.weight_loader import SafetensorsWeightLoader

        self.headsplit = (headsplit_enabled() and self.num_heads == 2 and self.num_kv_heads == 1
                          and self.qkv_bias is None)
        if self.headsplit:
            fused, rowp = weights.fused_qkv_weight_loader(*shard), weights.row_parallel_loader(self.num_heads * d)
            for c in range(2):
                qkv_c = nn.Parameter(torch.empty(config.hidden_size, 3 * d, dtype=DTYPE))
                o_c = nn.Parameter(torch.empty(d, config.hidden_size, dtype=DTYPE))
                set_weight_loader(qkv_c, SafetensorsWeightLoader(transform=lambda sl, rank, c=c: torch.cat(
                    [fused.transform(sl, rank)[:, c * d:(c + 1) * d], fused.transform(sl, rank)[:, 2 * d:4 * d]],
                    dim=1).contiguous()))
                set_weight_loader(o_c, SafetensorsWeightLoader(
                    transform=lambda sl, rank, c=c: rowp.transform(sl, rank)[c * d:(c + 1) * d].contiguous()))
                setattr(self, f"qkv_h{c}", qkv_c)
                setattr(self, f"o_h{c}", o_c)

    def prefill(self, x, cos, sin, md):
        page = md["block_size"]
        pages = self.k_cache.shape[0]
        tokens = x.shape[0]
        # The runtime pads with slot 0, on SGLang's reserved page. The QKV kernel writes K/V at its slots as DMA offsets
        # with no bounds check, so any slot outside the pool goes to slot 0 too instead of past the cache.
        slots = md["slot_mapping"]
        slots = torch.where((slots < 0) | (slots >= pages * page), torch.zeros_like(slots), slots)
        q, k_cache, v_cache = qkv_paged(
            x.unsqueeze(0),
            weights=self.qkv_weight,
            bias=None if self.qkv_bias is None else self.qkv_bias.unsqueeze(0),
            # the kernel's RoPE tables cover the whole head, the halves repeated
            cos=torch.cat([cos, cos], dim=-1).unsqueeze(0),
            sin=torch.cat([sin, sin], dim=-1).unsqueeze(0),
            q_norm=None if self.q_norm is None else self.q_norm.weight.unsqueeze(0),
            k_norm=None if self.k_norm is None else self.k_norm.weight.unsqueeze(0),
            norm_eps=self.norm_eps,
            d_head=self.head_dim,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            k_cache=self.k_cache,
            v_cache=self.v_cache,
            block_size=page,
            slot_mapping=slots.to(torch.int32).reshape(1, tokens),
        )
        heads = q.view(tokens, self.num_heads, self.head_dim).transpose(0, 1)
        tables, priors = md["block_table_tensor"], md["cached_seq_len"]
        # a packed prefill (sglang_neuron.prefill_pack): one table row per request, each request one equal segment
        # of the tokens, attended over its own row and prior only
        segments = tables.shape[0]
        seg = tokens // segments
        outs = [NF.segmented_attention(
            heads if segments == 1 else heads[:, j * seg:(j + 1) * seg],
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=tables if segments == 1 else tables[j:j + 1],
            prior_tokens=priors if segments == 1 else priors[j:j + 1],
            block_size=page,
            kv_segment_size=md["kv_segment_size"],
            scale=self.scaling,
            sliding_window=None,
            sink=None,
        ) for j in range(segments)]
        if segments == 1:
            out = outs[0].transpose(0, 1).reshape(tokens, -1) @ self.o_weight
        else:
            # each segment's output projection, then the rows joined: a cat of the attention kernel's own outputs
            # comes back with the first segment's rows wrong (device test, packattn_check), a cat of the projections
            # is exact
            out = torch.cat([o.transpose(0, 1).reshape(seg, -1) @ self.o_weight for o in outs], dim=0)
        # SGLANG_NEURON_PREFILL_AR_PIECES=n: the all-reduce as n row blocks (collectives.all_reduce_split)
        pieces = int(os.environ.get("SGLANG_NEURON_PREFILL_AR_PIECES", "1"))
        return neuron_collectives.all_reduce_split(self.attn_tp_group, out, pieces)

    def decode(self, x, cos, sin, inputs, norm=None, resid=None):
        """``norm``: the layer's input RMSNorm, applied by the kernel to the raw ``x`` (else ``x`` is already normed).
        ``resid`` (with ``norm``): the layer's input is x + resid, and this returns (output, x + resid)."""
        from sglang_neuron.utils.neuron_utils import can_run_kernel

        if self.headsplit and resid is None and x.shape[0] == 1 and inputs.table.shape[0] == 1 and can_run_kernel(x):
            import dataclasses

            one = dataclasses.replace(inputs, active_mask=inputs.active_mask[:, :, :1].contiguous(), blk_pre=None)
            part = attention_decode_paged(
                x.unsqueeze(1),
                rms_gamma=None if norm is None else norm.weight.reshape(1, -1),
                rms_eps=None if norm is None else norm.eps,
                w_qkv=self.qkv_h0, w_qkv_b=self.qkv_h1, w_out=self.o_h0, w_out_b=self.o_h1, bias_qkv=None,
                q_norm=None if self.q_norm is None else self.q_norm.weight.unsqueeze(0),
                k_norm=None if self.k_norm is None else self.k_norm.weight.unsqueeze(0),
                norm_eps=self.norm_eps, cos=cos.t().unsqueeze(-1).contiguous(),
                sin=sin.t().unsqueeze(-1).contiguous(), k_cache=self.k_cache, v_cache=self.v_cache, inputs=one,
                softmax_scale=self.scaling)
            # [2, H]: the caller adds the two rows (DecoderLayer, or the MoE kernel with its residual add)
            return neuron_collectives.all_reduce(self.attn_tp_group, part)
        rows = inputs.table.shape[0]
        S = x.shape[0] // rows
        out = attention_decode_paged(
            x.view(rows, S, x.shape[-1]),
            rms_gamma=None if norm is None else norm.weight.reshape(1, -1),
            rms_eps=None if norm is None else norm.eps,
            w_qkv=self.qkv_weight,
            bias_qkv=None if self.qkv_bias is None else self.qkv_bias.unsqueeze(0),
            q_norm=None if self.q_norm is None else self.q_norm.weight.unsqueeze(0),
            k_norm=None if self.k_norm is None else self.k_norm.weight.unsqueeze(0),
            norm_eps=self.norm_eps,
            # [B * S, d / 2] -> the kernel's [d / 2, B, S] (S new tokens a row: 1, or a speculative verify's k + 1)
            cos=cos.view(rows, S, -1).permute(2, 0, 1).contiguous(),
            sin=sin.view(rows, S, -1).permute(2, 0, 1).contiguous(),
            k_cache=self.k_cache,
            v_cache=self.v_cache,
            inputs=inputs,
            softmax_scale=self.scaling,
            w_out=self.o_weight,
            **({} if resid is None else {"resid": resid}),
        )
        if resid is not None:
            out, xs = out
            return neuron_collectives.all_reduce(self.attn_tp_group, out.reshape(x.shape[0], -1)), xs
        return neuron_collectives.all_reduce(self.attn_tp_group, out.reshape(x.shape[0], -1))


class MLP(nn.Module):
    """SiLU-gated: down(silu(gate(x)) * up(x)), the intermediate dimension sharded over the attention TP."""

    def __init__(self, config: TransformerConfig, fused_gate_up: bool):
        super().__init__()
        self.attn_tp_group = groups.get_neuron_attn_tp_group()
        tp = self.attn_tp_group.world_size
        if config.intermediate_size % tp:
            raise ValueError(f"an intermediate size of {config.intermediate_size} does not shard over {tp} ranks")
        rows = config.intermediate_size // tp
        self.gate_up_weight = nn.Parameter(torch.empty(config.hidden_size, 2 * rows, dtype=DTYPE))
        self.down_weight = nn.Parameter(torch.empty(rows, config.hidden_size, dtype=DTYPE))
        set_weight_loader(self.gate_up_weight, weights.gate_up_loader(rows, fused_gate_up))
        set_weight_loader(self.down_weight, weights.row_parallel_loader(rows))

    def forward(self, x):
        gate, up = (x @ self.gate_up_weight).chunk(2, dim=-1)
        return neuron_collectives.all_reduce(self.attn_tp_group, (F.silu(gate) * up) @ self.down_weight)


class DecoderLayer(nn.Module):
    def __init__(self, config: TransformerConfig, layer_idx: int, mlp: nn.Module):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config, layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = mlp
        self.post_self_attn_layernorm = (RMSNorm(config.hidden_size, config.rms_norm_eps)
                                         if config.post_attention_norm else None)
        self.post_mlp_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps) if config.post_mlp_norm else None

    def forward(self, x, attention, pending=None, defer=False):
        """``attention(normed)`` is this layer's attention on its phase's inputs. ``pending``: the previous layer's
        MLP output, still to be added to ``x`` (here by the attention kernel); ``defer``: return (x, h) and leave
        that add to the next layer."""
        if pending is not None:
            # the decode attention kernel adds the residual and applies the input RMSNorm (QWEN3_VL_MOE_ATTN_RESID)
            h, x = attention(x, self.input_layernorm, resid=pending)
        elif getattr(attention, "fused_norm", False):
            # the decode attention kernel applies the input RMSNorm itself (QWEN3_VL_MOE_ATTN_FUSED_NORM)
            h = attention(x, self.input_layernorm)
        else:
            h = attention(self.input_layernorm(x))
        if self.post_self_attn_layernorm is not None:
            h = self.post_self_attn_layernorm(h)
        fuses = getattr(self.mlp, "fuses_residual", None)
        fused = fuses is not None and self.post_mlp_layernorm is None and fuses(x)
        if h.shape[0] == 2 * x.shape[0] and not fused:
            h = h[: x.shape[0]] + h[x.shape[0]:]  # QWEN3_VL_MOE_ATTN_HEADSPLIT's two rows
        if fused:
            # the MLP kernel adds the residual and normalizes itself (QWEN3_VL_MOE_T1_RESID)
            h, x = self.mlp.residual_forward(x, h)
            if h is None:  # the kernel also did the all-reduce and the layer's last add (QWEN3_VL_MOE_T1_AR)
                return (x, None) if defer else x
            return (x, h) if defer else x + h
        x = x + h
        h = self.mlp(self.post_attention_layernorm(x))
        if self.post_mlp_layernorm is not None:
            h = self.post_mlp_layernorm(h)
        return (x, h) if defer else x + h



def verify_rows() -> int:
    """QWEN3_VL_SPEC_VERIFY_ROWS (opt-in, measurement; default 1 = off): decode graphs run S tokens a row (read at
    trace time)."""
    return max(1, int(os.environ.get("QWEN3_VL_SPEC_VERIFY_ROWS", "1")))


def verify_expand(input_ids, positions, rope_positions, block_table, slot_mapping, S, page):
    """A decode's B rows as B x S verify tokens: the row's token then S - 1 copies at positions p + 1 .. p + S - 1,
    written to the row's own slots of those positions (its page, or SGLang's reserved page 0 where the row has no page
    yet). Request-major [B * S]."""
    B = input_ids.shape[0]
    step = torch.arange(S, device=positions.device, dtype=positions.dtype)
    pos = (positions.view(B, 1) + step.view(1, S)).reshape(-1)
    ids = input_ids.view(B, 1).expand(B, S).reshape(-1)
    rope = None if rope_positions is None else (rope_positions.view(B, 1) + step.view(1, S).to(
        rope_positions.dtype)).reshape(-1)
    col = (pos // page).view(B, S).clamp(max=block_table.shape[1] - 1).to(torch.int64)
    blk = block_table.to(torch.int64).gather(1, col)
    blk = torch.where(blk < 0, torch.zeros_like(blk), blk)
    slots = blk * page + (pos.view(B, S).to(torch.int64) % page)
    slots = torch.cat([slot_mapping.view(B, 1).to(torch.int64), slots[:, 1:]], 1).reshape(-1)
    return ids, pos, rope, slots

def _lm_head_greedy_wanted(config) -> bool:
    """QWEN3_VL_LM_HEAD_GREEDY=1 with the greedy device sampler and no top logprobs, an untied LM head."""
    if os.environ.get("QWEN3_VL_LM_HEAD_GREEDY", "0") != "1" or config.tie_word_embeddings:
        return False
    from sglang_neuron import sampling

    if sampling.device_grammar():  # a grammar masks the full shard's logits, which the fused head does not return
        return False

    return sampling.sampler_mode() == "greedy" and sampling.MAX_TOP_LOGPROBS == 0


class TransformerForCausalLM(nn.Module):
    """One role graph (``phase`` "prefill" or "decode"). A model on this core passes its config, its MLP, the
    checkpoint's name for each parameter (``hf_weight_mappings``) and whether its gate and up projections are fused."""

    fused_gate_up = False

    def __init__(self, config: TransformerConfig, phase: str):
        super().__init__()
        if phase not in ("prefill", "decode"):
            raise ValueError(f"a role graph is a prefill or a decode, not {phase!r}")
        self.config = config
        self.phase = phase
        self.tp_group = get_attn_tp_group()
        self.lm_head_tp_group = groups.get_neuron_attn_tp_group()
        group = self.lm_head_tp_group
        # QWEN3_VL_EMBED_FULL=1 (untied embeddings): every rank holds the whole table (~0.6 GB bf16 more a rank for
        # Qwen3-VL-30B-A3B), so neither graph has the embedding's all-reduce
        full = os.environ.get("QWEN3_VL_EMBED_FULL", "0") == "1" and not config.tie_word_embeddings
        self.embed_tokens = VocabDimShardedEmbedding(config.vocab_size, config.hidden_size, dtype=DTYPE,
                                                     tp_group=group.device_group, replicated=full)
        self.layers = nn.ModuleList([DecoderLayer(config, i, self.build_mlp(config, i))
                                     for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)
        # QWEN3_VL_LM_HEAD_GREEDY: the decode LM head is an NKI kernel that streams the weight as [in, out]
        self.lm_head_greedy = _lm_head_greedy_wanted(config)
        self.lm_head = ColumnParallelLinear(config.hidden_size, config.vocab_size, dtype=DTYPE, gather_output=True,
                                            tp_group=group.device_group,
                                            weight_layout="in_out" if self.lm_head_greedy else "out_in")
        set_weight_loader(self.embed_tokens.weight,
                          weights.full_table_loader() if full else
                          weights.vocab_rows_loader(self.embed_tokens.vocab_size_per_rank, config.hidden_size))
        if config.tie_word_embeddings:
            # one device copy: the LM head's vocabulary shard is the embedding's (the TP size divides the vocabulary,
            # which the LM head refuses otherwise)
            self.lm_head.weight = self.embed_tokens.weight
        else:
            loader = weights.vocab_rows_loader(self.lm_head.out_features_per_rank, config.hidden_size)
            if self.lm_head_greedy:
                rows = loader
                loader = weights.SafetensorsWeightLoader(
                    transform=lambda slices, rank: rows.transform(slices, rank).t().contiguous())
            set_weight_loader(self.lm_head.weight, loader)

    def build_mlp(self, config: TransformerConfig, layer_idx: int) -> nn.Module:
        return MLP(config, self.fused_gate_up)

    def decode_stack(self, hidden, cos, sin, inputs, capture=()):
        """The decode's layers over ``hidden``; also returns the residual stream after each layer of ``capture``
        (0-based; QWEN3_VL_SPEC_EAGLE3's features)."""
        fused_norm = os.environ.get(ATTN_FUSED_NORM_ENV, "0") == "1"
        # QWEN3_VL_MOE_ATTN_RESID: each layer's last residual add is done by the next layer's attention kernel
        defer = fused_norm and attention_residual_enabled()
        pending = None
        taken = []
        for i, layer in enumerate(self.layers):
            if fused_norm:
                def attend(x, norm, resid=None, a=layer.self_attn):
                    return a.decode(x, cos, sin, inputs, norm=norm, resid=resid)

                attend.fused_norm = True
            else:
                def attend(x, a=layer.self_attn):
                    return a.decode(x, cos, sin, inputs)
            if defer and i < len(self.layers) - 1:
                hidden, pending = layer(hidden, attend, pending=pending, defer=True)
                if i in capture:
                    taken.append(hidden if pending is None else hidden + pending)
            else:
                hidden = layer(hidden, attend, pending=pending)
                pending = None
                if i in capture:
                    taken.append(hidden)
        return hidden, taken

    def verify_logits(self, normed, rows: int):
        """The LM head over every row of a speculative verify (the decode's format: the fused greedy head's [R, 3] in
        row blocks it takes, else this rank's vocabulary shard)."""
        if self.lm_head_greedy:
            from sglang_neuron.backend.stack import wrap_nki
            from sglang_neuron.models.qwen3_vl_moe import lm_head_greedy as lhg
            from sglang_neuron.utils.hardware_config import get_logical_nc_config

            if lhg.tail_enabled():
                raise ValueError("speculative verify: the fused greedy LM head in its plain form only "
                                 "(QWEN3_VL_LM_HEAD_TAIL=0)")
            if lhg.supports(rows, normed.shape[1]):
                k = wrap_nki(lhg.lm_head_greedy)[get_logical_nc_config()]
                blk = max(r for r in range(1, normed.shape[0] + 1)
                          if normed.shape[0] % r == 0 and lhg.supports(r, normed.shape[1]))
                return torch.cat([k(normed[i:i + blk], self.lm_head.weight) for i in range(0, normed.shape[0], blk)],
                                 0)
        return self.lm_head(normed)

    @torch.no_grad()
    def forward(self, input_ids, positions, attn_metadata, sampling_positions, rank, rope_positions=None):
        """``rope_positions``: the positions the RoPE rotates by when they differ from the KV positions (a multimodal
        decode's M-RoPE shift); None: ``positions``."""
        first = attn_metadata[self.layers[0].self_attn.name]
        S = verify_rows() if self.phase == "decode" else 1
        if S > 1:
            # QWEN3_VL_SPEC_VERIFY_ROWS (measurement): every row brings S tokens, the last token and S - 1 stand-in
            # drafts (copies of it) at the next positions; the graph returns each row's first-token logits
            input_ids, positions, rope_positions, slots = verify_expand(
                input_ids, positions, rope_positions, first["block_table_tensor"], first["slot_mapping"], S,
                first["block_size"])
        hidden = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        cos, sin = self.rotary_emb(positions if rope_positions is None else rope_positions)
        if self.phase == "decode":
            attn = self.layers[0].self_attn
            if S > 1:
                inputs = paged_verify_inputs(first["block_table_tensor"], slots, positions, S, q_heads=attn.num_heads,
                                             page=first["block_size"])
            else:
                inputs = paged_decode_inputs(first["block_table_tensor"], first["slot_mapping"], positions,
                                             kv_heads=attn.num_kv_heads, q_heads=attn.num_heads,
                                             page=first["block_size"])
            hidden, _ = self.decode_stack(hidden, cos, sin, inputs)
        else:
            for layer in self.layers:
                md = attn_metadata[layer.self_attn.name]
                hidden = layer(hidden, lambda x, a=layer.self_attn, md=md: a.prefill(x, cos, sin, md))
        if S > 1:
            # every row's logits, as a verify computes them; the first token's are returned (+ 0 x the others, so the
            # compiler keeps their LM head)
            normed = self.norm(hidden)
            if self.lm_head_greedy:
                from sglang_neuron.backend.stack import wrap_nki
                from sglang_neuron.models.qwen3_vl_moe import lm_head_greedy as lhg
                from sglang_neuron.utils.hardware_config import get_logical_nc_config

                if lhg.tail_enabled():
                    raise ValueError("QWEN3_VL_SPEC_VERIFY_ROWS: the fused greedy LM head in its plain form only "
                                     "(QWEN3_VL_LM_HEAD_TAIL=0)")
            if self.lm_head_greedy and lhg.supports(sampling_positions.shape[0], normed.shape[1]):
                # the decode's format for this bucket is the kernel's [B, 3]; it runs over the B x S rows (in blocks
                # the kernel takes) and returns each row's first token's
                k = wrap_nki(lhg.lm_head_greedy)[get_logical_nc_config()]
                blk = max(r for r in range(1, normed.shape[0] + 1)
                          if normed.shape[0] % r == 0 and lhg.supports(r, normed.shape[1]))
                logits = torch.cat([k(normed[i:i + blk], self.lm_head.weight)
                                    for i in range(0, normed.shape[0], blk)], 0)
            else:
                logits = self.lm_head(normed)
            logits = logits.view(-1, S, logits.shape[-1])
            # + 0 x the other rows' sum, so the compiler keeps their LM head (exact: adds +0.0)
            rest = logits[:, 1:].float().sum(1) * 0.0
            return (logits[:, 0].float() + rest).to(logits.dtype).index_select(0, sampling_positions)
        hidden = self.norm(hidden.index_select(0, sampling_positions))
        if self.phase == "decode" and self.lm_head_greedy:
            from sglang_neuron.models.qwen3_vl_moe import lm_head_greedy as lhg

            if lhg.supports(hidden.shape[0], hidden.shape[1]):
                # [B, 3]: the rank's max logit, its index and logsumexp (sampling.greedy_sharded_logits takes it)
                from sglang_neuron.backend.stack import wrap_nki
                from sglang_neuron.utils.hardware_config import get_logical_nc_config

                kernel = wrap_nki(lhg.lm_head_greedy)[get_logical_nc_config()]
                if lhg.tail_enabled():
                    # QWEN3_VL_LM_HEAD_TAIL: the kernel adds the rank's first vocabulary id (the global token id)
                    width = -(-self.config.vocab_size // self.lm_head_tp_group.world_size)
                    offset = (rank.to(torch.int64) * width).float().reshape(1, 1).expand(hidden.shape[0], 1)
                    return kernel(hidden, self.lm_head.weight, offset.contiguous())
                return kernel(hidden, self.lm_head.weight)
        return self.lm_head(hidden)

    def get_kv_spec(self) -> KVSpec:
        return KVSpec(layers=[LayerSpec(name=layer.self_attn.name) for layer in self.layers])

    def bind_kv_cache(self, kv_caches: dict) -> None:
        for layer in self.layers:
            attn = layer.self_attn
            attn.k_cache, attn.v_cache = kv_caches[attn.name]

    def hf_weight_mappings(self) -> dict:
        """Parameter name to its checkpoint key, or the keys a fused parameter is built from."""
        mappings = {"embed_tokens.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight"}
        if not self.config.tie_word_embeddings:
            mappings["lm_head.weight"] = "lm_head.weight"
        for i, layer in enumerate(self.layers):
            src, dst = f"model.layers.{i}", f"layers.{i}"
            attn = f"{src}.self_attn"
            mappings.update({
                f"{dst}.self_attn.qkv_weight": [f"{attn}.{n}_proj.weight" for n in "qkv"],
                f"{dst}.self_attn.o_weight": f"{attn}.o_proj.weight",
                **({f"{dst}.self_attn.qkv_h{c}": [f"{attn}.{n}_proj.weight" for n in "qkv"] for c in range(2)}
                   | {f"{dst}.self_attn.o_h{c}": f"{attn}.o_proj.weight" for c in range(2)}
                   if layer.self_attn.headsplit else {}),
                f"{dst}.input_layernorm.weight": f"{src}.input_layernorm.weight",
                f"{dst}.post_attention_layernorm.weight": f"{src}.post_attention_layernorm.weight",
            })
            if layer.self_attn.qkv_bias is not None:
                mappings[f"{dst}.self_attn.qkv_bias"] = [f"{attn}.{n}_proj.bias" for n in "qkv"]
            if layer.self_attn.q_norm is not None:
                mappings[f"{dst}.self_attn.q_norm.weight"] = f"{attn}.q_norm.weight"
                mappings[f"{dst}.self_attn.k_norm.weight"] = f"{attn}.k_norm.weight"
            if layer.post_self_attn_layernorm is not None:
                mappings[f"{dst}.post_self_attn_layernorm.weight"] = f"{src}.post_self_attn_layernorm.weight"
            if layer.post_mlp_layernorm is not None:
                mappings[f"{dst}.post_mlp_layernorm.weight"] = f"{src}.post_mlp_layernorm.weight"
            mappings.update(self.mlp_weight_mappings(src, dst))
        return mappings

    def mlp_weight_mappings(self, src: str, dst: str) -> dict:
        gate_up = ([f"{src}.mlp.gate_up_proj.weight"] if self.fused_gate_up
                   else [f"{src}.mlp.gate_proj.weight", f"{src}.mlp.up_proj.weight"])
        return {f"{dst}.mlp.gate_up_weight": gate_up, f"{dst}.mlp.down_weight": f"{src}.mlp.down_proj.weight"}

    def load_weights(self, checkpoint_path: str, device: torch.device) -> None:
        """Read this rank's shard of every mapped parameter onto ``device``."""
        checkpoint = SafetensorsCheckpoint(checkpoint_path)
        state = checkpoint.load_sharded_pipelined(self.tp_group.rank_in_group, self.tp_group.world_size, self,
                                                  self.hf_weight_mappings(), device).state_dict
        self.load_state_dict(state, strict=False, assign=True)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
