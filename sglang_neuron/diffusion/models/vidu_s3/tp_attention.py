# SPDX-License-Identifier: Apache-2.0
"""Shard the Vidu S3 DiTs' attention over the TP group, as SGLang shards their MLPs.

SGLang's Mini backbone and refiner split only the gated MLPs over ``tp_group``; every rank keeps the full Q/K/V and
output projections (about 3.0 GiB of the backbone and 1.6 GiB of the refiner in BF16), which with both DiTs resident
does not fit a 24 GiB NeuronCore. Here each TP rank keeps ``heads / tp`` heads: the QKV projections keep the output rows
of those heads (each head's q, k, v rows are contiguous: ``unflatten(-1, (heads, 3, head_dim))``), the output projections
keep the matching input columns and all-reduce their partial sums. The Ulysses (CP) group then splits the local heads,
as it split all of them before.

``shard`` runs on the loaded model on the host, after the INT8 projections are dequantized, before the model moves to the
device.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

#: The QKV and output projections of a Mini ``DenseAttention`` or a ``RefinerAttention``.
_QKV = ("x_qkv", "c_qkv", "a_qkv")
_PROJ = ("x_proj", "c_proj", "a_proj")


class RowParallelProjection(nn.Module):
    """``x @ W[:, band].T`` over the local heads' features, all-reduced over the TP group."""

    def __init__(self, weight: torch.Tensor, tp_group):
        super().__init__()
        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.tp_group = tp_group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tp_group.all_reduce(F.linear(x, self.weight))


def _attention_modules(model: nn.Module):
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini import DenseAttention
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner import RefinerAttention

    return [m for m in model.modules() if isinstance(m, (DenseAttention, RefinerAttention))]


@torch.no_grad()
def shard(model: nn.Module, tp_group) -> int:
    """Keep this TP rank's heads in every attention module of ``model``; return the number of modules sharded."""
    from sglang.multimodal_gen.runtime.layers.attention import LocalAttention

    tp, rank = tp_group.world_size, tp_group.rank_in_group
    modules = _attention_modules(model)
    for module in modules:
        heads, head_dim = module.heads, module.head_dim
        if heads % tp:
            raise ValueError(f"Vidu S3: {heads} attention heads do not split over TP {tp}")
        local = heads // tp
        first = rank * local
        for name in _QKV:
            linear = getattr(module, name, None)
            if linear is None:
                continue
            if not isinstance(linear, nn.Linear) and type(linear).__name__ != "DequantizedLinear":
                raise TypeError(f"Vidu S3 attention TP needs dense {name} weights, got {type(linear).__name__}; "
                                "load the DiTs in BF16")
            if linear.bias is not None:
                raise ValueError(f"Vidu S3 attention TP: {name} has a bias")
            weight = linear.weight.unflatten(0, (heads, 3 * head_dim))[first:first + local].flatten(0, 1)
            shard_linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype,
                                     device=weight.device)
            shard_linear.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
            setattr(module, name, shard_linear)
        for name in _PROJ:
            linear = getattr(module, name, None)
            if linear is None:
                continue
            if linear.bias is not None:
                raise ValueError(f"Vidu S3 attention TP: {name} has a bias")
            band = slice(first * head_dim, (first + local) * head_dim)
            setattr(module, name, RowParallelProjection(linear.weight[:, band], tp_group))
        module.heads = local
        cp_group = module.cp_group
        if cp_group is not None:
            cp_size, cp_rank = torch.distributed.get_world_size(cp_group), torch.distributed.get_rank(cp_group)
            if local % cp_size:
                raise ValueError(f"Vidu S3: {local} heads per TP rank do not split over the CP group of {cp_size}")
        else:
            cp_size, cp_rank = 1, 0
        if hasattr(module, "local_heads"):
            module.local_heads = local // cp_size
            module.head_start = module.local_heads * cp_rank
        attn = module.attn
        module.attn = LocalAttention(
            local,
            head_dim,
            compute_dtype=torch.bfloat16,
            softmax_scale=attn.softmax_scale,
            default_attention_backend=attn._default_attn_backend,
            capture_dense_attention=attn.capture_dense_attention,
        )
    return len(modules)
