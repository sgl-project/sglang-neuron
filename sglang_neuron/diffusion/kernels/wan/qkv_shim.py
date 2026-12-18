# SPDX-License-Identifier: Apache-2.0
"""Torch-compatible ``@nki.jit`` shims around the vendored QKV CTE kernel.

The QK-norm config is passed as FLATTENED scalar args (norm-type enums + eps) plus separate
gamma/cos/sin tensors, and the ``QKNormConfig`` object is constructed INSIDE each ``@nki.jit``
function — so no config object ever crosses the ``wrap_nki`` / dynamo boundary (which cannot proxy
the mutable ``QKNormConfig`` dataclass). The quantization type, weight layout and DMA transpose are
constants of each shim: BF16 / CONTIGUOUS for ``torch_compatible_bf16_qkv`` and
``torch_compatible_bf16_qkv_dmajor``, and ROW_MX / MX_CONTIGUOUS for ``torch_compatible_row_mx_qkv``
(the MiniMax-H3 and Wan2.2 FP8 projections), all with the DMA-transposed input load.
``torch_compatible_bf16_qkv`` serves Wan2.2 and LingBot-World, and ``torch_compatible_bf16_qkv_dmajor``
serves FLUX.3's context-parallel blocks (``kernels/flux3.py``).

The kernel is vendored here (``kernels/wan/qkv*.py``) because the installed nkilib has no
``NormType.RMS_NORM_ACROSS_HEADS`` (the Wan2.2 across-heads Q/K RMSNorm with its in-kernel TP
all-reduce) and no d-major Q/K output (``qk_dmajor_out``). The vendored files add these options,
which default off; the nkilib helpers come from the installed nkilib, and ``NormType`` /
``QKNormConfig`` from ``kernels/wan/common_types.py``.
"""

from typing import Optional

import nki
from torch import Tensor

from sglang_neuron.diffusion.kernels.wan.common_types import (
    NormType,
    QKNormConfig,
    QKVOutputLayout,
    QKVWeightLayout,
    QuantizationType,
)
from sglang_neuron.diffusion.kernels.wan.qkv import qkv as _vendored_qkv


@nki.jit
def torch_compatible_bf16_qkv(
    hidden: Tensor,
    qkv_weights: Tensor,
    bias: Optional[Tensor] = None,
    d_head: Optional[int] = None,
    num_q_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    output_layout: QKVOutputLayout = QKVOutputLayout.BSD,
    fused_rope: bool = False,
    cos_cache: Optional[Tensor] = None,
    sin_cache: Optional[Tensor] = None,
    qk_norm_pre_rope_q_norm: Optional[NormType] = None,
    qk_norm_pre_rope_k_norm: Optional[NormType] = None,
    qk_norm_pre_rope_eps: float = 1e-6,
    qk_norm_pre_rope_q_gamma: Optional[Tensor] = None,
    qk_norm_pre_rope_k_gamma: Optional[Tensor] = None,
    replica_groups: Optional[tuple] = None,
):
    has_pre_rope = qk_norm_pre_rope_q_norm is not None or qk_norm_pre_rope_k_norm is not None
    qk_norm_pre_rope_config = (
        QKNormConfig(
            q_norm=qk_norm_pre_rope_q_norm,
            k_norm=qk_norm_pre_rope_k_norm,
            eps=qk_norm_pre_rope_eps,
        )
        if has_pre_rope
        else None
    )
    return _vendored_qkv(
        input=hidden,
        fused_qkv_weights=qkv_weights,
        bias=bias,
        d_head=d_head,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        output_layout=output_layout,
        quantization_type=QuantizationType.NONE,
        qkv_w_scale=None,
        qkv_in_scale=None,
        weight_layout=QKVWeightLayout.CONTIGUOUS,
        load_input_with_DMA_transpose=True,
        fused_rope=fused_rope,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        norm_eps=qk_norm_pre_rope_eps,
        qk_norm_pre_rope=qk_norm_pre_rope_config,
        qk_norm_pre_rope_q_gamma=qk_norm_pre_rope_q_gamma,
        qk_norm_pre_rope_k_gamma=qk_norm_pre_rope_k_gamma,
        replica_groups=replica_groups,
    )


@nki.jit
def torch_compatible_row_mx_qkv(
    hidden: Tensor,
    qkv_weights: Tensor,
    qkv_w_scale: Tensor,
    bias: Optional[Tensor] = None,
    d_head: Optional[int] = None,
    num_q_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    output_layout: QKVOutputLayout = QKVOutputLayout.BSD,
    fused_rope: bool = False,
    cos_cache: Optional[Tensor] = None,
    sin_cache: Optional[Tensor] = None,
    qk_norm_pre_rope_q_norm: Optional[NormType] = None,
    qk_norm_pre_rope_k_norm: Optional[NormType] = None,
    qk_norm_pre_rope_eps: float = 1e-6,
    qk_norm_pre_rope_q_gamma: Optional[Tensor] = None,
    qk_norm_pre_rope_k_gamma: Optional[Tensor] = None,
    replica_groups: Optional[tuple] = None,
):
    has_pre_rope = qk_norm_pre_rope_q_norm is not None or qk_norm_pre_rope_k_norm is not None
    qk_norm_pre_rope_config = (
        QKNormConfig(
            q_norm=qk_norm_pre_rope_q_norm,
            k_norm=qk_norm_pre_rope_k_norm,
            eps=qk_norm_pre_rope_eps,
        )
        if has_pre_rope
        else None
    )
    return _vendored_qkv(
        input=hidden,
        fused_qkv_weights=qkv_weights,
        bias=bias,
        d_head=d_head,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        output_layout=output_layout,
        quantization_type=QuantizationType.ROW_MX,
        qkv_w_scale=qkv_w_scale,
        qkv_in_scale=None,
        weight_layout=QKVWeightLayout.MX_CONTIGUOUS,
        load_input_with_DMA_transpose=True,
        fused_rope=fused_rope,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        norm_eps=qk_norm_pre_rope_eps,
        qk_norm_pre_rope=qk_norm_pre_rope_config,
        qk_norm_pre_rope_q_gamma=qk_norm_pre_rope_q_gamma,
        qk_norm_pre_rope_k_gamma=qk_norm_pre_rope_k_gamma,
        replica_groups=replica_groups,
    )


@nki.jit
def torch_compatible_bf16_qkv_dmajor(
    hidden: Tensor,
    qkv_weights: Tensor,
    d_head: int,
    num_heads: int,
    cos_cache: Tensor,
    sin_cache: Tensor,
    qk_norm_pre_rope_eps: float,
    qk_norm_pre_rope_q_gamma: Tensor,
    qk_norm_pre_rope_k_gamma: Tensor,
    kv_ring_out: bool = False,
    kv_ring_kmax: bool = False,
    kv_ring_dense: bool = False,
):
    """BF16 QKV with per-head Q/K RMSNorm and fused RoPE, returning ``qkv``'s ``qk_dmajor_out`` outputs
    ``(v, q_dmajor, k_dmajor, qk_sumsq)``: the ring attention kernel's ``qk_dmajor`` inputs. With ``kv_ring_out``
    it returns ``(kv_ring, q_dmajor, qk_sumsq)``, K and V in the ring kernel's first K|V buffer, laid out as
    ``kv_ring_kmax`` and ``kv_ring_dense`` select (see ``qkv``)."""
    return _vendored_qkv(
        input=hidden,
        fused_qkv_weights=qkv_weights,
        d_head=d_head,
        num_q_heads=num_heads,
        num_kv_heads=num_heads,
        output_layout=QKVOutputLayout.BSD,
        quantization_type=QuantizationType.NONE,
        weight_layout=QKVWeightLayout.CONTIGUOUS,
        load_input_with_DMA_transpose=True,
        fused_rope=True,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        norm_eps=qk_norm_pre_rope_eps,
        qk_norm_pre_rope=QKNormConfig(
            q_norm=NormType.RMS_NORM, k_norm=NormType.RMS_NORM, eps=qk_norm_pre_rope_eps
        ),
        qk_norm_pre_rope_q_gamma=qk_norm_pre_rope_q_gamma,
        qk_norm_pre_rope_k_gamma=qk_norm_pre_rope_k_gamma,
        qk_dmajor_out=True,
        kv_ring_out=kv_ring_out,
        kv_ring_kmax=kv_ring_kmax,
        kv_ring_dense=kv_ring_dense,
    )
