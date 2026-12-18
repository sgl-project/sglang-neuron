# SPDX-License-Identifier: Apache-2.0
"""NKI kernels of the FLUX.3 block: nkilib's qkv_cte (QK RMSNorm
before RoPE, rotate-half RoPE), attention_cte (d-major output), output_projection_cte and, for FP8r weights, the ROW
FP8 MLP from the container's nkilib, the FLUX kernels' AdaLN (with its ROW quantization) and const-max ring attention
(``kernels/flux``), and for the ring the vendored QKV kernel's d-major outputs (``kernels/wan``); device only."""

from __future__ import annotations

import nki
import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.attention.attention_cte import attention_cte
from nkilib.core.mlp.mlp import mlp
from nkilib.core.output_projection.output_projection_cte import output_projection_cte
from nkilib.core.qkv.qkv_cte import qkv_cte
from nkilib.core.utils.common_types import (
    ActFnType,
    ComputationMode,
    DtypeMode,
    NormType,
    QKNormConfig,
    QuantizationType,
)

from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.diffusion.kernels.flux.adaln_quant import AdaLNQuantKernelArgs, adaln_quant_kernel
from sglang_neuron.diffusion.kernels.flux.ring_attention_const_max_fwd import ring_attention_const_max_fwd
from sglang_neuron.diffusion.kernels.wan.qkv_cte import QK_DMAJOR_OUT_MAX_HEADS
from sglang_neuron.diffusion.kernels.wan.qkv_shim import torch_compatible_bf16_qkv_dmajor
from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel
from sglang_neuron.nki import logical_cores


@nki.jit
def _qkv(hidden, weight, cos, sin, q_gamma, k_gamma, d_head, heads, eps):
    qk_norm = QKNormConfig(q_norm=NormType.RMS_NORM, k_norm=NormType.RMS_NORM, eps=eps, q_gamma_norm_weights=q_gamma,
                           k_gamma_norm_weights=k_gamma)
    return qkv_cte(input=hidden, fused_qkv_weights=weight, fused_rope=True, cos_cache=cos, sin_cache=sin,
                   d_head=d_head, num_q_heads=heads, num_kv_heads=heads, qk_norm_pre_rope=qk_norm)


@nki.jit
def _attention(q, k, v):
    return attention_cte(q=q, k=k, v=v, scale=1.0, causal_mask=False, tp_q=True, tp_k=True, tp_out=True,
                         cache_softmax=False, softmax_dtype=nl.float32, mm_out_dtype=nl.float32)


@nki.jit
def _adaln(hidden, mul, add, residual, gate, eps):
    return adaln_quant_kernel(hidden, AdaLNQuantKernelArgs(norm_type=NormType.LAYER_NORM, eps=eps), mul=mul, add=add,
                              residual=residual, gate=gate)


def adaln_modulate(hidden: torch.Tensor, mul: torch.Tensor, add: torch.Tensor, *, eps: float,
                   residual: torch.Tensor | None = None, gate: torch.Tensor | None = None):
    """``LayerNorm(x) * mul + add`` of ``x = hidden``, or of ``x = residual + gate * hidden`` (returned too) given a
    residual, as one kernel launch per batch row; fewer token rows than the launch's programs cannot be split and run in
    torch (fp32)."""
    if hidden.shape[1] < logical_cores():
        x = hidden.float() if gate is None else hidden.float() * gate.float()
        summed = None if residual is None else (x + residual.float()).to(residual.dtype)
        x = hidden.float() if residual is None else summed.float()
        out = (F.layer_norm(x, (x.shape[-1],), eps=eps) * mul.float() + add.float()).to(hidden.dtype)
        return out if residual is None else (summed, out)
    launch = wrap_nki(_adaln)[logical_cores()]
    outs = [launch(hidden[b].contiguous(), mul[b].to(hidden.dtype).contiguous(), add[b].to(hidden.dtype).contiguous(),
                   None if residual is None else residual[b].contiguous(),
                   None if gate is None else gate[b].contiguous(), eps)
            for b in range(hidden.shape[0])]
    if residual is None:
        return torch.stack(outs)
    return torch.stack([r for r, _ in outs]), torch.stack([o for _, o in outs])


def qkv_proj(hidden: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
             q_gamma: torch.Tensor, k_gamma: torch.Tensor, *, eps: float) -> torch.Tensor:
    """``hidden @ weight`` with QK RMSNorm and rotate-half RoPE on each head, in nkilib's qkv_cte; ``weight`` is at
    most 4096 columns wide (the kernel's limit)."""
    d_head = q_gamma.shape[-1]
    return wrap_nki(_qkv)[logical_cores()](hidden, weight, cos, sin, q_gamma, k_gamma, d_head,
                                           weight.shape[1] // (3 * d_head), eps)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """Non-causal ``softmax(scale * q @ k^T) @ v`` in nkilib's attention_cte, d-major ``[B, N, d, S]`` out; it takes
    ``[B * N, S, d]`` operands, q pre-scaled. The keys may be longer than the queries."""
    b, n, s, d = q.shape
    q = (q.reshape(b * n, s, d) * scale).contiguous()
    k, v = k.reshape(b * n, -1, d).contiguous(), v.reshape(b * n, -1, d).contiguous()
    return wrap_nki(_attention)[logical_cores()](q, k, v).reshape(b, n, d, s)


def o_proj(attention: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``attention @ weight`` in nkilib's output_projection_cte (d-major input), validated for up to 17 heads."""
    return wrap_nki(output_projection_cte)[logical_cores()](attention=attention, weight=weight, bias=None,
                                                            quantization_type=QuantizationType.NONE,
                                                            input_scales=None, weight_scales=None)


def ring_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, kv_len: int,
                   replica_groups: tuple) -> torch.Tensor:
    """The FLUX kernels' const-max ring attention over token-major ``[B, S, N, d]`` local q, k, v of each
    sequence-parallel rank: K and V rotate over the ring as one joint buffer, the first permute issued before the
    Q transpose, and the keys past ``kv_len``, which the caller zeroed, drop out of every row exactly. Returns the
    kernel's d-major ``[B, N, d, S]``. It runs at LNC 2 only."""
    workers = len(replica_groups[0])
    return wrap_nki_kernel(ring_attention_const_max_fwd, supported_lnc=(2,))(
        q=q.contiguous(), k=k.contiguous(), v=v.contiguous(), replica_groups=replica_groups, num_workers=workers,
        softmax_scale=scale, training=False, num_pad_keys=q.shape[1] * workers - kv_len, fuse_kv_permute=True,
        tp_out=True, early_kv_permute=True)


KV_RING_MAX_CP = 3  # longest ring whose first K|V buffer no permute writes into (the kernel's prefetch depth + 1)
KV_RING_DENSE_MAX_ROWS = 4096  # most rows of the pad-free buffer, where the ring keeps K and V resident in SBUF


def dmajor_ring(hidden: torch.Tensor, heads: int, head_dim: int, workers: int) -> bool:
    """Whether ``qkv_ring_attention`` takes a block's QKV call on ``hidden`` ``[B, S, H]`` with ``heads`` heads: a
    ring of more than one rank, one batch row, at most ``QK_DMAJOR_OUT_MAX_HEADS`` heads of 128 channels, and at most
    128 groups of 128 rows on this rank."""
    return (workers > 1 and hidden.shape[0] == 1 and heads <= QK_DMAJOR_OUT_MAX_HEADS and head_dim == 128
            and hidden.shape[1] <= 128 * 128)


def can_carry_kmax(rows: int, dense: bool = False) -> bool:
    """Whether a CP shard of ``rows`` tokens has room for the QKV kernel's ``kv_ring_kmax`` carries, one per
    128-token tile of each of its two LNC programs: K pad columns, or with ``dense`` three rows each of K's extra
    column."""
    half = rows // 2
    carries = -(-half // 128) + -(-(rows - half) // 128)
    return 3 * carries <= 128 if dense else -rows % 128 >= carries


def local_first_layout(rows: int, heads: int, workers: int) -> tuple[bool, bool]:
    """``(local_first, dense)`` of a ring call on ``rows`` rows and ``heads`` heads per rank. The local-first bound
    needs a 2-rank ring, an even head count and room for the K max carries; the pad-free buffer also needs each LNC
    core's heads times its 128-row groups within 128 partitions, and at most ``KV_RING_DENSE_MAX_ROWS`` rows."""
    if workers != 2 or heads % 2:
        return False, False
    dense = (heads // 2) * -(-rows // 128) <= 128 and rows <= KV_RING_DENSE_MAX_ROWS and can_carry_kmax(rows, True)
    return dense or can_carry_kmax(rows), dense


def qkv_ring_attention(hidden: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                       q_gamma: torch.Tensor, k_gamma: torch.Tensor, *, eps: float, scale: float, kv_len: int,
                       replica_groups: tuple) -> torch.Tensor:
    """``ring_attention`` of ``qkv_proj``'s q, k and v, where the vendored QKV kernel writes Q d-major with each
    head's per-token sum of squares, so the ring kernel runs no Q/K transposes or norm reductions. On a ring of at
    most ``KV_RING_MAX_CP`` ranks it writes K and V as the ring's first K|V buffer, with the K max carries of the
    local-first bound and without pad keys where ``local_first_layout`` allows them; on a longer ring it writes K
    d-major and V token-major. Takes the calls that ``dmajor_ring`` admits; returns d-major ``[B, N, d, S]``. It runs
    at LNC 2 only."""
    qkv_launch = wrap_nki_kernel(torch_compatible_bf16_qkv_dmajor, supported_lnc=(2,))
    ring_launch = wrap_nki_kernel(ring_attention_const_max_fwd, supported_lnc=(2,))
    d_head = q_gamma.shape[-1]
    heads = weight.shape[1] // (3 * d_head)
    workers = len(replica_groups[0])
    qkv = dict(hidden=hidden, qkv_weights=weight, d_head=d_head, num_heads=heads, cos_cache=cos, sin_cache=sin,
               qk_norm_pre_rope_eps=eps, qk_norm_pre_rope_q_gamma=q_gamma, qk_norm_pre_rope_k_gamma=k_gamma)
    ring = dict(replica_groups=replica_groups, num_workers=workers, softmax_scale=scale, training=False,
                num_pad_keys=hidden.shape[1] * workers - kv_len, fuse_kv_permute=True, tp_out=True,
                early_kv_permute=True, qk_dmajor=True)
    if workers > KV_RING_MAX_CP:
        v, q, k, qk_sumsq = qkv_launch(**qkv)
        return ring_launch(q=q.unflatten(1, (heads, d_head)), k=k.unflatten(1, (heads, d_head)),
                           v=v.unflatten(-1, (heads, d_head)), qk_sumsq=qk_sumsq, **ring)
    local_first, dense = local_first_layout(hidden.shape[1], heads, workers)
    kv_ring, q, qk_sumsq = qkv_launch(**qkv, kv_ring_out=True, kv_ring_kmax=local_first, kv_ring_dense=dense)
    return ring_launch(q=q.unflatten(1, (heads, d_head)), kv_ring=kv_ring, qk_sumsq=qk_sumsq,
                       local_first_bound=local_first, kv_ring_dense=dense, **ring)


@nki.jit
def _fp8_mlp(hidden, ones, zeros, gate, up, down, gate_scale, up_scale, down_scale):
    packed = adaln_quant_kernel(hidden, AdaLNQuantKernelArgs(norm_type=NormType.NO_NORM,
                                                             quantization_type=QuantizationType.ROW, uint8_out=True),
                                mul=ones, add=zeros)
    return mlp(hidden_tensor=packed.view(nl.float8_e4m3), gate_proj_weights_tensor=gate.view(nl.float8_e4m3),
               up_proj_weights_tensor=up.view(nl.float8_e4m3), down_proj_weights_tensor=down.view(nl.float8_e4m3),
               activation_fn=ActFnType.SiLU, quantization_type=QuantizationType.ROW, gate_w_scale=gate_scale,
               up_w_scale=up_scale, down_w_scale=down_scale, output_dtype=hidden.dtype, mode=ComputationMode.PREFILL,
               force_cte_mode=True, dtype_mode=DtypeMode.NON_OCP)[0]


def fp8_mlp(hidden: torch.Tensor, ones: torch.Tensor, zeros: torch.Tensor, gate: torch.Tensor, up: torch.Tensor,
            down: torch.Tensor, gate_scale: torch.Tensor, up_scale: torch.Tensor,
            down_scale: torch.Tensor) -> torch.Tensor:
    """This rank's ``(silu(x @ gate) * (x @ up)) @ down`` of the bf16 rows ``hidden`` ``[1, S, H]`` in nkilib's ROW
    FP8 MLP: the rows quantized to e4m3 with one scale per row by the AdaLN kernel (no norm, ``ones`` and ``zeros``
    its ``[1, H]`` modulation), Trainium2 e4m3 weights as uint8 ``[K, N]`` with ``[128, N]`` fp32 column scales, the
    SwiGLU rows quantized per row in the kernel. Every FP8 tensor crosses the torch boundary as uint8: torch on Trn2
    has no Trainium2 e4m3 dtype. The rows are zero-padded to a multiple of the LNC cores, over which the kernel
    shards them, and the pad rows' outputs are dropped."""
    rows = hidden.shape[1]
    pad = -rows % logical_cores()
    out = wrap_nki(_fp8_mlp)[logical_cores()](F.pad(hidden, (0, 0, 0, pad)) if pad else hidden, ones, zeros, gate, up,
                                              down, gate_scale, up_scale, down_scale)
    return out[:, :rows] if pad else out
