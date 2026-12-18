# SPDX-License-Identifier: Apache-2.0
"""Decode attention of the dense models over a bf16 paged cache: nkilib's attention_block_tkg runs the QKV projection
(with its bias), the per-head RMSNorm of Q and K before RoPE, RoPE, causal attention over the row's pages and its own
token, the K/V write and the output projection in one call per layer.

A rank may hold several KV heads. The cache is [pages, kv_heads, page, d], which the kernel reads as kv_heads blocks per
page: a row's block table and its write slot are folded per KV head (``page * kv_heads + head``). The kernel masks the
prior by position (``pos_ids``) over every block of the graph's table; ``max_context_len`` ends its loop early only on
nkilib's flash-attention path, a prior above its 8K tile. On a CPU the torch path computes the same attention."""

from dataclasses import dataclass

import nki
import torch
from nkilib.core.utils.common_types import QuantizationType
from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg
from torch import Tensor

from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.utils.hardware_config import get_logical_nc_config
from sglang_neuron.utils.neuron_utils import can_run_kernel


@dataclass
class PagedDecodeInputs:
    """A decode step's kernel inputs, shared by every layer: ``table`` [B, kv_heads, blocks] folded block ids (-1 for a
    block that starts at or after the row's new token), ``update_idx`` the new token's folded slot row per KV head
    ([B, kv_heads, 1], or [B, 1] with one KV head, as the kernel takes them), ``pos_ids`` [B, 1] fp32 its position,
    ``active_mask`` [1, B, q_heads, 1] and ``max_context`` [1] int32."""

    table: Tensor
    update_idx: Tensor
    pos_ids: Tensor
    active_mask: Tensor
    max_context: Tensor
    # QWEN3_VL_MOE_ATTN_BLKPRE=1: attention_tkg's per-core block index tables (attn_hwdge.block_table_prep)
    blk_pre: Tensor | None = None


def paged_decode_inputs(block_table: Tensor, slots: Tensor, positions: Tensor, *, kv_heads: int, q_heads: int,
                        page: int) -> PagedDecodeInputs:
    """The kernel inputs of a decode step from the runtime's metadata: ``block_table`` [B, blocks] int32 (-1 past a
    row's pages), ``slots`` [B] the new token's slot, ``positions`` [B] its position. A padding row (slot 0, position 0)
    writes SGLang's reserved page 0 and attends nothing before itself."""
    rows, blocks = block_table.shape
    heads = torch.arange(kv_heads, device=block_table.device, dtype=torch.int64)
    pages = block_table.to(torch.int64)
    folded = pages[:, None, :] * kv_heads + heads[None, :, None]
    starts = torch.arange(blocks, device=block_table.device, dtype=torch.int64) * page
    positions = positions.to(torch.int64)
    # a block holds prior keys while it starts before the row's new token; the kernel masks the rest by position
    prior = starts[None, None, :] < positions[:, None, None]
    table = torch.where(prior, folded, torch.full_like(folded, -1)).to(torch.int32)
    slots = torch.clamp(slots.to(torch.int64), min=0)
    update = ((slots // page)[:, None] * kv_heads + heads[None, :]) * page + (slots % page)[:, None]
    return PagedDecodeInputs(
        table=table,
        update_idx=(update.unsqueeze(-1) if kv_heads > 1 else update).to(torch.int32),
        pos_ids=positions.to(torch.float32).view(rows, 1),
        active_mask=torch.ones((1, rows, q_heads, 1), dtype=torch.uint8, device=block_table.device),
        max_context=(positions.max() + 1).to(torch.int32).reshape(1),
        blk_pre=_blk_pre(table, kv_heads),
    )


def _blk_pre(table: Tensor, kv_heads: int) -> Tensor | None:
    from sglang_neuron.ops.attention import attn_hwdge

    return attn_hwdge.block_table_prep(table) if attn_hwdge.blk_pre_enabled() and kv_heads == 1 else None


@nki.jit
def _attention_block_tkg(X, W_qkv, bias_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache,
                         V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
                         W_out, rms_gamma=None, rms_eps=None, blk_pre=None, resid=None):
    import sys

    qk_norm = q_norm is not None
    from sglang_neuron.ops.attention import attn_hwdge

    print(f"KMM attention trace: fused input norm={int(rms_gamma is not None)} hwdge={int(attn_hwdge.enabled())}",
          file=sys.stderr, flush=True)
    import contextlib

    qk_row = (attn_hwdge.qk_row(q_norm, k_norm, cos, sin, n_q_heads=W_out.shape[0] // q_norm.shape[-1],
                                 eps_val=float(norm_eps)) if qk_norm and attn_hwdge.qk_row_enabled()
              else contextlib.nullcontext())
    blk = attn_hwdge.blk_prep(blk_pre) if blk_pre is not None else contextlib.nullcontext()
    xs = None
    if resid is not None:
        X, xs = _residual_in_sbuf(X, resid)
    with attn_hwdge.maybe(), qk_row, blk:
        res = _attention_block_tkg_call(X, W_qkv, bias_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
                                         K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids,
                                         max_context_len, softmax_scale, W_out, rms_gamma, rms_eps, qk_norm)
    return res if xs is None else (*res, xs)


def residual_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_RESID=1: the decode attention kernel takes the residual stream and the previous layer's
    all-reduced MLP output and adds them itself (Vector, the bf16 round of the graph's add), feeding the sum to the
    QKV projection from SBUF and storing it for the layer's next residual add, so the graph has no add (a DMA and a
    core barrier) between the MLP all-reduce and this kernel."""
    import os

    return os.environ.get("QWEN3_VL_MOE_ATTN_RESID", "0") == "1"


def _residual_in_sbuf(X, H):
    """X, H [B, 1, Hd] @ HBM -> (X + H as the QKV kernel's SBUF input [128, B, Hd / 128], the sum [B, Hd] @ HBM).
    The SBUF layout is the QKV kernel's own LNC load: [p, b, s * h2 + j] = X[b, s * Hd / 2 + p * h2 + j]."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    B, _, Hd = X.shape
    P = nl.tile_size.pmax
    _, nc, s = get_verified_program_sharding_info("attn_resid", (0, 1))
    h2 = Hd // P // nc
    view = lambda t: t.reshape((B, nc, P, h2)).permute((2, 0, 1, 3))  # noqa: E731
    xa = nl.ndarray((P, B, nc, h2), dtype=X.dtype, buffer=nl.sbuf)
    ha = nl.ndarray((P, B, nc, h2), dtype=H.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xa, src=view(X), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    nisa.dma_copy(dst=ha, src=view(H), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    xsb = nl.ndarray((P, B, nc * h2), dtype=X.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xsb.reshape((P, B, nc, h2)), data1=xa, data2=ha, op=nl.add)
    xs = nl.ndarray((B, Hd), dtype=X.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=xs.reshape((B, nc, P, h2)).select(dim=1, index=s).permute((1, 0, 2)), src=xsb[:, :, s * h2:(s + 1) * h2],
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    return xsb, xs


def _attention_block_tkg_call(X, W_qkv, bias_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache,
                              V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
                              W_out, rms_gamma, rms_eps, qk_norm):
    return attention_block_tkg(
        X=X,
        X_hidden_dim_actual=None,
        rmsnorm_X_enabled=rms_gamma is not None,
        rmsnorm_X_eps=rms_eps,
        rmsnorm_X_gamma=rms_gamma,
        W_qkv=W_qkv,
        bias_qkv=bias_qkv,
        quantization_type_qkv=QuantizationType.NONE,
        weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=qk_norm,
        rmsnorm_QK_pre_rope_eps=norm_eps if qk_norm else 0.0,
        rmsnorm_QK_pre_rope_W_Q=q_norm,
        rmsnorm_QK_pre_rope_W_K=k_norm,
        cos=cos,
        sin=sin,
        rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False,
        rmsnorm_QK_post_rope_eps=0.0,
        rmsnorm_QK_post_rope_W_Q=None,
        rmsnorm_QK_post_rope_W_K=None,
        K_cache_transposed=False,
        active_blocks_table=active_blocks_table,
        K_cache=K_cache,
        V_cache=V_cache,
        attention_mask=attention_mask,
        sink=None,
        update_cache=True,
        kv_cache_update_idx=kv_cache_update_idx,
        W_out=W_out,
        bias_out=None,
        quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None,
        input_dequant_scale_out=None,
        transposed_out=False,
        out_in_sb=False,
        softmax_scale=softmax_scale,
        pos_ids=pos_ids,
        max_context_len=max_context_len,
    )


_KW = ("w_qkv", "bias_qkv", "q_norm", "k_norm", "norm_eps", "cos", "sin", "k_cache", "v_cache", "inputs",
       "softmax_scale", "w_out", "rms_gamma", "rms_eps")


def attention_decode_paged(x: Tensor, *, w_qkv: Tensor, bias_qkv: Tensor | None, q_norm: Tensor | None,
                           k_norm: Tensor | None, norm_eps: float, cos: Tensor, sin: Tensor, k_cache: Tensor,
                           v_cache: Tensor, inputs: PagedDecodeInputs, softmax_scale: float, w_out: Tensor,
                           rms_gamma: Tensor | None = None, rms_eps: float | None = None,
                           resid: Tensor | None = None):
    """One decode attention layer of x [B, 1, H] (already normed): returns [B, H], this rank's partial of the output
    projection. ``w_qkv`` [H, (q + 2 kv) * d] packs Q, K and V on its output dim, ``bias_qkv`` [1, (q + 2 kv) * d],
    ``q_norm``/``k_norm`` [1, d] the per-head RMSNorm gammas (None for a model without QK norm), cos/sin [d / 2, B, 1]
    the contiguous-halves RoPE tables (a partial RoPE pads its tail with cos 1 and sin 0), ``w_out`` [q * d, H]. The
    caches are written in place. With ``resid`` [B, H] (residual_enabled, with rms_gamma): the layer's input is
    x + resid, and this returns (partial, x + resid [B, H])."""
    args = dict(W_qkv=w_qkv, bias_qkv=bias_qkv, q_norm=q_norm, k_norm=k_norm, norm_eps=norm_eps, cos=cos, sin=sin,
                active_blocks_table=inputs.table, K_cache=k_cache, V_cache=v_cache,
                attention_mask=inputs.active_mask, kv_cache_update_idx=inputs.update_idx, pos_ids=inputs.pos_ids,
                max_context_len=inputs.max_context, softmax_scale=softmax_scale, W_out=w_out)
    if inputs.blk_pre is not None and can_run_kernel(x):
        args.update(blk_pre=inputs.blk_pre)
    if resid is not None and not can_run_kernel(x):
        xs = x + resid.unsqueeze(1)
        return attention_decode_paged(xs, **{k: v for k, v in locals().items() if k in _KW}), xs.squeeze(1)
    if rms_gamma is not None:
        # x is the raw residual stream: the kernel applies the layer's input RMSNorm ([1, H] gamma) first
        if not can_run_kernel(x):
            x = _rms(x, rms_gamma, rms_eps)
        else:
            args.update(rms_gamma=rms_gamma, rms_eps=rms_eps)
    if not can_run_kernel(x):
        return _torch_attention_decode_paged(x, **args)
    if resid is not None:
        out, _, _, xs = wrap_nki(_attention_block_tkg)[get_logical_nc_config()](x, resid=resid.unsqueeze(1), **args)
        return out, xs
    out, _, _ = wrap_nki(_attention_block_tkg)[get_logical_nc_config()](x, **args)
    return out


def _rms(x: Tensor, gamma: Tensor, eps: float) -> Tensor:
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * gamma.float().reshape(-1)).to(x.dtype)


def _torch_attention_decode_paged(x, *, W_qkv, bias_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
                                  K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len,
                                  softmax_scale, W_out) -> Tensor:
    """The kernel's result by plain attention over every block the table lists, keys masked by position. Static shapes
    and no ``.item()``, so it traces."""
    del attention_mask, max_context_len  # the reference masks by position over every listed block
    rows = x.shape[0]
    pages, kv_heads, page, d = K_cache.shape
    q_heads = W_out.shape[0] // d
    group = q_heads // kv_heads
    qkv = x.reshape(rows, -1) @ W_qkv
    if bias_qkv is not None:
        qkv = qkv + bias_qkv.reshape(-1)
    q = qkv[:, :q_heads * d].view(rows, q_heads, d)
    k = qkv[:, q_heads * d:(q_heads + kv_heads) * d].view(rows, kv_heads, d)
    v = qkv[:, (q_heads + kv_heads) * d:].view(rows, kv_heads, d)
    if q_norm is not None:
        q, k = _rms(q, q_norm, norm_eps), _rms(k, k_norm, norm_eps)
    c = cos.permute(1, 2, 0).reshape(rows, 1, d // 2).repeat(1, 1, 2).to(x.dtype)
    s = sin.permute(1, 2, 0).reshape(rows, 1, d // 2).repeat(1, 1, 2).to(x.dtype)

    def rope(t):
        return t * c + torch.cat((-t[..., d // 2:], t[..., :d // 2]), dim=-1) * s

    q, k = rope(q), rope(k)
    table = active_blocks_table.long()                                         # [B, kv, blocks]
    blocks = table.shape[-1]
    keys = K_cache.reshape(pages * kv_heads, page, d)[table.clamp(min=0)]      # [B, kv, blocks, page, d]
    values = V_cache.reshape(pages * kv_heads, page, d)[table.clamp(min=0)]
    keys = keys.reshape(rows, kv_heads, blocks * page, d).to(x.dtype)
    values = values.reshape(rows, kv_heads, blocks * page, d).to(x.dtype)
    key_pos = torch.arange(blocks * page, device=x.device)
    visible = (table.repeat_interleave(page, dim=-1) >= 0) & (key_pos[None, None, :] < pos_ids.reshape(rows, 1, 1))
    keys = torch.cat([keys, k.unsqueeze(2)], dim=2)                            # the row's own token last
    values = torch.cat([values, v.unsqueeze(2)], dim=2)
    visible = torch.cat([visible, torch.ones(rows, kv_heads, 1, dtype=torch.bool, device=x.device)], dim=-1)
    q = q.view(rows, kv_heads, group, d)
    scores = torch.einsum("bhgd,bhsd->bhgs", q.float(), keys.float()) * softmax_scale
    scores = scores.masked_fill(~visible[:, :, None, :], float("-inf"))
    out = torch.einsum("bhgs,bhsd->bhgd", torch.softmax(scores, dim=-1), values.float()).to(x.dtype)
    index = kv_cache_update_idx.reshape(-1).long()
    K_cache.view(-1, d).index_copy_(0, index, k.reshape(-1, d).to(K_cache.dtype))
    V_cache.view(-1, d).index_copy_(0, index, v.reshape(-1, d).to(V_cache.dtype))
    return out.reshape(rows, q_heads * d) @ W_out
