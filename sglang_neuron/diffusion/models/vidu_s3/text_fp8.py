# SPDX-License-Identifier: Apache-2.0
"""T5Gemma's TP projections with e4m3 weights (``VIDU_TEXT_FP8``): so one device holds the encoder.

On one device (TP 4) the BF16 T5Gemma takes 3.88 GB a core, and Avatar Mini's refine graphs then do not load
(NRT_RESOURCE): the encoder ran on the host, ~1.9 s a new prompt. Here each MLP (and with ``1`` each Q/K/V/O)
projection shard keeps its weight as Trainium2 e4m3 bits with one scale a column (quantized on the host from the BF16
checkpoint) and runs on ``kernels/fp8_weight_matmul``: the BF16 rows on the weight dequantized in SBUF (W8A16; e4m3
rows too were 19% off the BF16 encoder on a long prompt against 13%). The kernel holds at
most 3072 columns, so wider shards (gate/up: 3584) run as two column halves. A row-parallel shard all-reduces over its
TP group, as ``RowParallelLinear`` does."""

from __future__ import annotations

import os

import torch
from torch import nn

#: Columns one kernel call holds (its PSUM banks).
_MAX_COLS = 3072

_launch = None


def mode(server_args) -> str:
    """``VIDU_TEXT_FP8``: ``0`` BF16, ``mlp`` only gate/up/down on e4m3, ``1`` the attention projections too.

    Default ``mlp`` for Avatar Mini on one device (``--num-gpus`` 4 or fewer), where BF16 T5Gemma's 3.9 GB a core does
    not fit beside the refiner (NRT_RESOURCE), else ``0``. ``mlp`` is 1.5 GB a core less; against BF16 on a 675-token
    prompt its last hidden state is 9.3% off (``1``: 13.0%; FP32 vs BF16 itself 5.4%), 3.7% on the cookbook's
    9-token one. Avatar Mini 7.17 s a new prompt (``1`` 7.07 s)."""
    value = os.environ.get("VIDU_TEXT_FP8")
    if value is not None:
        return value
    return "mlp" if server_args.model_variant == "avatar-mini" and server_args.num_gpus <= 4 else "0"


def enabled(server_args) -> bool:
    return mode(server_args) in ("1", "mlp")


def _kernel():
    global _launch
    if _launch is None:
        from sglang_neuron.diffusion.kernels.fp8_weight_matmul import fp8_weight_matmul
        from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel

        _launch = wrap_nki_kernel(fp8_weight_matmul, supported_lnc=(1, 2))
    return _launch


class FP8Projection(nn.Module):
    """A ``ColumnParallelLinear`` / ``RowParallelLinear`` shard (no bias) on e4m3 weights."""

    def __init__(self, proj: nn.Module, row_parallel: bool):
        super().__init__()
        from sglang_neuron.diffusion.models.vidu_s3.fp8_mlp import quantize

        if proj.bias is not None:
            raise ValueError("FP8Projection takes bias-free projections")
        weight = proj.weight.detach().T  # [K, N] this shard's
        cols = weight.shape[1]
        parts = -(-cols // _MAX_COLS)
        bounds = [cols * i // parts for i in range(parts + 1)]
        self.parts = parts
        for i in range(parts):
            bits, scale = quantize(weight[:, bounds[i]:bounds[i + 1]].contiguous())
            self.register_buffer(f"w{i}", bits, persistent=False)
            self.register_buffer(f"s{i}", scale, persistent=False)
        self.tp_group = proj.tp_group if row_parallel and getattr(proj, "tp_size", 1) > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        launch = _kernel()
        outs = [launch(rows, getattr(self, f"w{i}"), getattr(self, f"s{i}")) for i in range(self.parts)]
        out = (outs[0] if self.parts == 1 else torch.cat(outs, dim=-1)).reshape(*x.shape[:-1], -1)
        if self.tp_group is not None:
            from sglang.multimodal_gen.runtime.layers.linear import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out, tp_group=self.tp_group)
        return out


def convert(model: nn.Module, server_args) -> int:
    """Each encoder layer's projections to :class:`FP8Projection` (their BF16 weights released); returns how many."""
    count = 0
    mlp_only = mode(server_args) == "mlp"
    for layer in model.encoder.layers:
        groups = [(layer.mlp, ("gate_proj", "up_proj", "down_proj"))]
        if not mlp_only:
            groups.append((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")))
        for parent, names in groups:
            for name in names:
                proj = getattr(parent, name)
                setattr(parent, name, FP8Projection(proj, row_parallel=name in ("o_proj", "down_proj")))
                count += 1
    return count
