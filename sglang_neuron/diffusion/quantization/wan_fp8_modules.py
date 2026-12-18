# SPDX-License-Identifier: Apache-2.0
"""Wan2.2 DiT leaves for online FP8 (``--quantization fp8``) on Trn3.

The QKV, attention output and FFN weights load from the BF16 checkpoint and quantize as they load:
FP8 with one FP32 scale per output column, in the MX layout of the kernel that runs them (QKV CTE,
or the output projection CTE).
The activations reach the projections as FP8 rows with one scale per row, from the block's fused
AdaLN (``adaln_modulate(quant="row")``) or ``row_quantize_packed``. Norms, RoPE, attention and the
biases stay BF16.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang_neuron.diffusion.distributed.sequence_parallel import (
    sp_all_gather_seq,
    sp_entry,
    sp_exit,
    sp_reduce_scatter_seq,
)
from sglang_neuron.diffusion.distributed.tp_loaders import col_bias_loader
from sglang_neuron.diffusion.kernels.kernel_choice import device_reason, record_kernel_choice
from sglang_neuron.diffusion.kernels.wan.common_types import NormType, QKVOutputLayout
from sglang_neuron.diffusion.kernels.wan.qkv import SEQLEN_THRESHOLD_FOR_QKV_CTE
from sglang_neuron.diffusion.layers.feed_forward import TPFeedForward
from sglang_neuron.diffusion.layers.rope_rotate_half import (
    deinterleave_qk_columns,
    rope_rotate_half_caches,
)
from sglang_neuron.diffusion.models.wan2_2.ring_attention import ring_cp_self_attention
from sglang_neuron.diffusion.models.wan2_2.wan2_2_transformer import (
    DistributedRMSNorm,
    WanCrossAttention,
    WanSelfAttentionBF16Fused,
    _install_qk_norm_gamma_loader,
)
from sglang_neuron.diffusion.quantization.row_mx_kernels import (
    row_mx_o_proj,
    row_mx_qkv_proj,
    row_quantize_packed,
)
from sglang_neuron.diffusion.quantization.row_mx_weights import quantize_rows, register_quantized
from sglang_neuron.diffusion.vn.utils.neuron_utils import can_run_kernel
from sglang_neuron.diffusion.vn.utils.shard_loaders import fused_qkv_weight_loader
from sglang_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

# The MX layouts: 128 partitions of four consecutive FP8 values, so 512-value tiles.
_P = 128
_X4 = 4
_TILE = _P * _X4
# QKV CTE at LNC 2 splits the rows in whole four-row groups.
_ROW_ALIGNMENT = 4
# QKV CTE's head width; the FFN projections run as heads of it.
_HEAD_DIM = 128


def _tiles(size: int) -> int:
    """``size`` in whole 512-value tiles, rounded up."""
    return math.ceil(size / _TILE)


def _qkv_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """QKV CTE's ``[K / 4, N, 4]`` weight and ``[1, N]`` scales of an [N, K] checkpoint weight."""
    return quantize_rows(weight, weight.shape[0])


def _o_proj_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The o-proj CTE's [K, H] weight, K zero-padded to whole tiles and viewed by the kernel as
    ``[K / 4, H, 4]``, and its ``[128, H]`` scales, of an [H, K] checkpoint weight."""
    hidden, contraction = weight.shape
    packed, scale = quantize_rows(weight, hidden, _tiles(contraction) * _TILE)
    return packed.view(-1, hidden), scale.expand(_P, -1)


def _convert(module: nn.Module, name: str, quantize, shape, scale_shape, base) -> None:
    """Replace ``module``'s BF16 weight ``name`` with the FP8 weight of shape ``shape`` and the
    ``<name minus weight>scale`` of shape ``scale_shape`` that ``quantize`` makes of the [N, K]
    checkpoint-layout tensor ``base`` loads."""
    del module._parameters[name]
    register_quantized(
        module, name, lambda slices, rank: quantize(base.load(slices, rank)), shape, scale_shape
    )


def _convert_qkv(module: nn.Module, name: str, contraction: int, width: int, base) -> None:
    """``_convert`` to QKV CTE's ``[K / 4, N, 4]`` weight and ``[1, N]`` scales."""
    _convert(module, name, _qkv_weight, (contraction // _X4, width, _X4), (1, width), base)


def _convert_o_proj(module: nn.Module, contraction: int, dim: int, base) -> None:
    """``_convert`` ``o_proj_weight`` [K, dim] to the o-proj CTE's padded weight."""
    shape = (_tiles(contraction) * _TILE, dim)
    _convert(module, "o_proj_weight", _o_proj_weight, shape, (_P, dim), base)


def _deinterleaved_qkv_rows(width: int, num_shards: int, head_dim: int) -> SafetensorsWeightLoader:
    """This rank's fused Q, K and V checkpoint rows [3 * width, K], Q and K de-interleaved per head
    as the BF16 fused QKV weight's columns are."""
    fused = fused_qkv_weight_loader(width, width, shard_dim=0, num_shards=num_shards)

    def transform(slices, rank):
        rows = fused.transform(slices, rank)
        return deinterleave_qk_columns(rows, width, width, head_dim, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def _require_kernel(name: str, hidden: torch.Tensor) -> None:
    """The FP8 leaves have no torch path: record the NKI choice, or raise where NKI cannot run."""
    eligible = can_run_kernel(hidden)
    if not record_kernel_choice(name, eligible, "eligible" if eligible else device_reason(hidden)):
        raise RuntimeError(f"{name}: the FP8 projections run only as NKI kernels on Trn3")


def _project(
    packed: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    cos_cache: torch.Tensor | None = None,
    sin_cache: torch.Tensor | None = None,
    **epilogue,
) -> torch.Tensor:
    """``row_mx_qkv_proj`` of packed rows [B, S, H + 4], returning the first S rows. S is padded
    past QKV TKG's range, which has no ROW_MX scale tail, and to whole four-row groups."""
    rows = packed.shape[-2]
    padded = (
        math.ceil(max(rows, SEQLEN_THRESHOLD_FOR_QKV_CTE + 1) / _ROW_ALIGNMENT) * _ROW_ALIGNMENT
    )
    if padded != rows:
        packed = F.pad(packed, (0, 0, 0, padded - rows))
        if cos_cache is not None:
            cos_cache = F.pad(cos_cache, (0, 0, 0, padded - rows))
            sin_cache = F.pad(sin_cache, (0, 0, 0, padded - rows))
    out = row_mx_qkv_proj(
        packed,
        weight,
        scale,
        bias.unsqueeze(0),
        num_heads=num_heads,
        head_dim=head_dim,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        **epilogue,
    )
    return out[..., :rows, :]


def _out_proj(module: nn.Module, attention: torch.Tensor, rows: int | None = None) -> torch.Tensor:
    """``row_mx_o_proj`` of d-major attention [B, N, D, S], zero heads appended to the padded
    contraction and the sequence padded to ``rows``."""
    padded_heads = module.o_proj_weight.shape[0] // module.head_dim - attention.shape[1]
    seq_pad = 0 if rows is None else rows - attention.shape[-1]
    if padded_heads or seq_pad > 0:
        attention = F.pad(attention, (0, max(seq_pad, 0), 0, 0, 0, padded_heads))
    return row_mx_o_proj(
        attention, module.o_proj_weight, module.o_proj_scale, module.o_proj_bias.unsqueeze(0)
    )


class WanSelfAttentionFP8(WanSelfAttentionBF16Fused):
    """Self-attention with the fused QKV + Q/K RMSNorm + RoPE projection and the output projection
    on FP8 weights; takes the packed rows of ``adaln_modulate(quant="row")``."""

    def __init__(self, dim: int, num_heads: int, head_dim: int, **kwargs):
        super().__init__(dim=dim, num_heads=num_heads, head_dim=head_dim, **kwargs)
        local_width = self.num_heads * self.head_dim
        qkv_rows = _deinterleaved_qkv_rows(local_width, self.tp_size, self.head_dim)
        _convert_qkv(self, "qkv_proj_weight", dim, 3 * local_width, qkv_rows)
        o_columns = sharding_weight_loader(1, local_width, self.tp_size)
        _convert_o_proj(self, local_width, dim, o_columns)

    def forward(self, hidden_states: torch.Tensor, rotary_emb=None) -> torch.Tensor:
        _require_kernel("wan_row_mx_qkv", hidden_states)
        hidden_states = sp_entry(
            hidden_states, self.tp_group, self.tp_size, self.sp_enabled, self.sp_real_len
        )
        batch, sequence = hidden_states.shape[0], hidden_states.shape[1]
        cos_cache, sin_cache = rope_rotate_half_caches(rotary_emb, self.head_dim)
        qkv = _project(
            hidden_states,
            self.qkv_proj_weight,
            self.qkv_proj_scale,
            self.qkv_proj_bias,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            num_kv_heads=self.num_heads,
            cos_cache=cos_cache.reshape(batch, sequence, self.head_dim).contiguous(),
            sin_cache=sin_cache.reshape(batch, sequence, self.head_dim).contiguous(),
            q_norm=NormType.RMS_NORM_ACROSS_HEADS,
            k_norm=NormType.RMS_NORM_ACROSS_HEADS,
            q_gamma=self.norm_q.weight,
            k_gamma=self.norm_k.weight,
            norm_eps=self.norm_q.eps,
            replica_groups=self.qkv_tp_replica_groups,
        )
        query, key, value = (
            t.unflatten(2, (self.num_heads, self.head_dim))
            for t in torch.tensor_split(qkv, self.qkv_split, dim=-1)
        )
        attention = ring_cp_self_attention(
            query, key, value, self.scale, self.cp_size, self.cp_group, self.cp_replica_groups
        )
        output = _out_proj(self, attention, self.sp_padded_len if self.sp_enabled else None)
        return sp_exit(output, self.tp_group, self.tp_size, self.sp_enabled, self.sp_padded_len)


class WanCrossAttentionFP8(WanCrossAttention):
    """Text cross-attention with FP8 Q, K, V and output projections, every head on every rank: the
    query is the rank's own rows (no SP gather), so the output needs no reduce-scatter."""

    _replicates_heads = True

    def __init__(self, dim: int, num_heads: int, head_dim: int, eps: float = 1e-5, **kwargs):
        if kwargs.get("added_kv_proj_dim") is not None:
            raise ValueError("FP8 Wan2.2 cross-attention has no image K/V projections (T2V only)")
        super().__init__(dim=dim, num_heads=num_heads, head_dim=head_dim, eps=eps, **kwargs)
        self.num_heads = num_heads
        width = num_heads * head_dim
        self.norm_q = DistributedRMSNorm(width, eps=eps)
        self.norm_k = DistributedRMSNorm(width, eps=eps)
        _install_qk_norm_gamma_loader(self, deinterleave=False, num_shards=1)
        for projection in ("q", "k", "v"):
            setattr(self, f"{projection}_proj_bias", nn.Parameter(torch.empty(width)))
            set_weight_loader(getattr(self, f"{projection}_proj_bias"), col_bias_loader(width, 1))
            _convert_qkv(self, f"{projection}_proj_weight", dim, width, SafetensorsWeightLoader())
        _convert_o_proj(self, width, dim, SafetensorsWeightLoader())
        self.o_proj_bias = nn.Parameter(torch.empty(dim))
        set_weight_loader(self.o_proj_bias, col_bias_loader(dim, 1))

    def _project_query(self, hidden_states: torch.Tensor) -> torch.Tensor:
        _require_kernel("wan_row_mx_cross_attention", hidden_states)
        query = _project(
            hidden_states,
            self.q_proj_weight,
            self.q_proj_scale,
            self.q_proj_bias,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            num_kv_heads=0,
            output_layout=QKVOutputLayout.NBSd,
            q_norm=NormType.RMS_NORM_ACROSS_HEADS,
            q_gamma=self.norm_q.weight,
            norm_eps=self.norm_q.eps,
        )
        return query.transpose(0, 1)

    def project_kv(self, packed_encoder_hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """K (normed) and V ``[B, N, S, D]`` of packed encoder rows (``row_quantize_packed``)."""
        common = dict(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            num_kv_heads=0,
            output_layout=QKVOutputLayout.NBSd,
        )
        key = _project(
            packed_encoder_hidden_states,
            self.k_proj_weight,
            self.k_proj_scale,
            self.k_proj_bias,
            q_norm=NormType.RMS_NORM_ACROSS_HEADS,
            q_gamma=self.norm_k.weight,
            norm_eps=self.norm_k.eps,
            **common,
        )
        value = _project(
            packed_encoder_hidden_states,
            self.v_proj_weight,
            self.v_proj_scale,
            self.v_proj_bias,
            **common,
        )
        return key.transpose(0, 1), value.transpose(0, 1)

    def _project_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _out_proj(self, hidden_states)


class WanFeedForwardFP8(TPFeedForward):
    """``TPFeedForward`` with FP8 up and down weights, each projection on QKV CTE's ROW_MX path. The
    GELU-tanh and the per-row quantization of its result run between them. Takes the packed rows
    of ``adaln_modulate(quant="row")``."""

    def __init__(self, dim: int, inner_dim: int, dim_out: int | None = None, **kwargs):
        super().__init__(dim, inner_dim, dim_out, **kwargs)
        inner, dim_out = self.up_proj_weight.shape[1], self.down_proj_weight.shape[1]
        if inner % _HEAD_DIM or dim_out % _HEAD_DIM:
            raise ValueError(
                f"the FP8 Wan FFN needs widths divisible by {_HEAD_DIM}, got {inner} and {dim_out}"
            )
        up_rows = sharding_weight_loader(0, inner, self.tp_size)
        _convert_qkv(self, "up_proj_weight", dim, inner, up_rows)
        down_columns = sharding_weight_loader(1, inner, self.tp_size)
        _convert_qkv(self, "down_proj_weight", inner, dim_out, down_columns)

    def _linear(self, packed: torch.Tensor, name: str) -> torch.Tensor:
        """The ``<name>_proj`` projection of packed rows [B, S, K + 4] -> [B, S, N] BF16."""
        weight = getattr(self, f"{name}_proj_weight")
        heads = weight.shape[1] // _HEAD_DIM
        return _project(
            packed,
            weight,
            getattr(self, f"{name}_proj_scale"),
            getattr(self, f"{name}_proj_bias"),
            num_heads=heads,
            head_dim=_HEAD_DIM,
            num_kv_heads=0,
        )

    def _mlp(self, hidden: torch.Tensor) -> torch.Tensor:
        _require_kernel("wan_row_mx_mlp", hidden)
        up = F.gelu(self._linear(hidden, "up"), approximate="tanh")
        return self._linear(row_quantize_packed(up), "down")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._use_padded_sp_path():
            gathered = sp_all_gather_seq(hidden_states, self.tp_group, self.tp_size)
            return sp_reduce_scatter_seq(
                self._mlp(gathered), self.tp_group, self.tp_size, self.sp_reduce_dtype
            )
        hidden_states = sp_entry(
            hidden_states, self.tp_group, self.tp_size, self.sp_enabled, self.sp_real_len
        )
        return sp_exit(
            self._mlp(hidden_states),
            self.tp_group,
            self.tp_size,
            self.sp_enabled,
            self.sp_padded_len,
            self.sp_reduce_dtype,
        )
