# SPDX-License-Identifier: Apache-2.0
"""nkilib's ROW_MX projections: BF16 rows quantized per row to FP8 against FP8 weights in the MX
layout. MiniMax-H3's FP8 leaves run the projections they do not run on FGCC through QKV CTE.
Wan2.2's FP8 leaves run their output projections through the output projection CTE, and their
other projections through QKV CTE."""

from __future__ import annotations

import torch
from nkilib.core.output_projection.output_projection_cte.output_projection_cte import (
    output_projection_cte,
)
from nkilib.core.rmsnorm.rmsnorm_quant import RmsNormQuantKernelArgs, rmsnorm_quant_kernel
from nkilib.core.utils.common_types import DtypeMode, NormType, QuantizationType

from sglang_neuron.diffusion.kernels.wan.common_types import QKVOutputLayout
from sglang_neuron.diffusion.kernels.wan.qkv_shim import torch_compatible_row_mx_qkv
from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel

# The ROW_MX kernels run at LNC 2 on Trn3.
_SUPPORTED_LNC = (2,)


_row_quantize_launch = wrap_nki_kernel(rmsnorm_quant_kernel, supported_lnc=_SUPPORTED_LNC)
_row_mx_qkv_launch = wrap_nki_kernel(torch_compatible_row_mx_qkv, supported_lnc=_SUPPORTED_LNC)
_row_mx_o_proj_launch = wrap_nki_kernel(output_projection_cte, supported_lnc=_SUPPORTED_LNC)


def row_quantize_packed(hidden: torch.Tensor) -> torch.Tensor:
    """Each BF16 row of ``hidden`` ``[..., S, H]`` as its FP8 values followed by its 4-byte FP32
    dequant scale (``[..., S, H + 4]``), the input QKV CTE's ROW_MX path takes (it does not quantize
    BF16 itself)."""
    squeeze = hidden.dim() == 2
    rows = hidden.unsqueeze(0) if squeeze else hidden
    kernel_args = RmsNormQuantKernelArgs(
        lower_bound=0.0,
        norm_type=NormType.NO_NORM,
        quantization_type=QuantizationType.ROW,
        eps=1e-6,
    )
    out = _row_quantize_launch(
        hidden=rows,
        # The kernel takes ln_w even though NO_NORM never reads it.
        ln_w=torch.ones(rows.shape[-1], dtype=rows.dtype, device=rows.device),
        kargs=kernel_args,
        input_dequant_scale=None,
        dtype_mode=DtypeMode.OCP,
    )
    return out.squeeze(0) if squeeze else out


def row_mx_qkv_proj(
    packed_hidden: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    num_kv_heads: int,
    output_layout: QKVOutputLayout = QKVOutputLayout.BSD,
    q_norm=None,
    k_norm=None,
    q_gamma: torch.Tensor | None = None,
    k_gamma: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    cos_cache: torch.Tensor | None = None,
    sin_cache: torch.Tensor | None = None,
    replica_groups=None,
) -> torch.Tensor:
    """QKV CTE on ``row_quantize_packed`` rows and ``[H / 4, I, 4]`` FP8 weights with their ``[1, I]``
    column scales; each row's input scale is its 4-byte tail. Returns ``[B, S, I]`` BF16 (BSD) or
    ``[N, B, S, D]`` (NBSd).

    Optional epilogue, all in the kernel: ``q_norm`` / ``k_norm`` (``NormType``) normalize Q / K
    with ``q_gamma`` / ``k_gamma`` ``[1, width]``, across the TP ranks of ``replica_groups`` for an
    across-heads norm; ``cos_cache`` / ``sin_cache`` ``[B, S, D]`` then apply rotate-half RoPE."""
    return _row_mx_qkv_launch(
        hidden=packed_hidden,
        qkv_weights=weight,
        qkv_w_scale=weight_scales,
        bias=bias,
        d_head=head_dim,
        num_q_heads=num_heads,
        num_kv_heads=num_kv_heads,
        output_layout=output_layout,
        fused_rope=cos_cache is not None,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        qk_norm_pre_rope_q_norm=q_norm,
        qk_norm_pre_rope_k_norm=k_norm,
        qk_norm_pre_rope_eps=norm_eps,
        qk_norm_pre_rope_q_gamma=q_gamma,
        qk_norm_pre_rope_k_gamma=k_gamma,
        replica_groups=replica_groups,
    )


def row_mx_o_proj(
    attention: torch.Tensor, weight: torch.Tensor, weight_scales: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Output projection CTE of BF16 d-major attention ``[B, N, D, S]``, which the kernel quantizes
    per row itself, against a byte-shuffled FP8 ``[N * D, H]`` weight with ``[128, H]`` column
    scales. Returns ``[B, S, H]`` BF16."""
    return _row_mx_o_proj_launch(
        attention=attention,
        weight=weight,
        bias=bias,
        quantization_type=QuantizationType.ROW_MX,
        input_scales=None,
        weight_scales=weight_scales,
    )
