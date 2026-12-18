# SPDX-License-Identifier: Apache-2.0
"""FP8 weights for the ROW_MX kernels, quantized from BF16 with one FP32 scale per output column."""

import threading
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = torch.finfo(FP8_DTYPE).max
# Contraction values per 32-bit MX word.
_X4 = 4
# FP32 values per quantization step, small enough for the allocator to reuse its temporaries.
_STEP_VALUES = 1 << 20


def quantize_rows(
    weight: torch.Tensor, columns: int, padded: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``weight`` [N, K], one output column per row as a checkpoint stores a linear weight, as
    ``([padded / 4, columns, 4]`` FP8, ``[1, columns]`` FP32 dequant scales), one scale per output
    column; columns past N and contraction rows past K (``padded``, default K) are zero."""
    width, contraction = weight.shape
    padded = padded or contraction
    tiny = torch.finfo(torch.float32).tiny
    codes = torch.empty(width, contraction, dtype=FP8_DTYPE)
    scale = torch.empty(width, dtype=torch.float32)
    rows = max(1, _STEP_VALUES // contraction)
    for start in range(0, width, rows):
        w = weight[start : start + rows].float()
        step = (w.abs().amax(dim=1) / _FP8_MAX).clamp(min=tiny)
        codes[start : start + rows] = (w / step[:, None]).clamp_(-_FP8_MAX, _FP8_MAX)
        scale[start : start + rows] = step
    pad = (0, columns - width, 0, (padded - contraction) // _X4)
    words = codes.view(torch.int32).t()
    words = (F.pad(words, pad) if any(pad) else words).contiguous()
    scale = F.pad(scale, (0, columns - width), value=tiny)
    return words.view(FP8_DTYPE).view(padded // _X4, columns, _X4), scale.reshape(1, columns)


def quantize_columns(weight: torch.Tensor, columns: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``weight`` [K, N] as ``([K / 4, columns, 4]`` FP8, ``[1, columns]`` FP32 dequant scales),
    one scale per output column; columns past N are zero."""
    return quantize_rows(weight.t(), columns)


def register_quantized(
    module: nn.Module,
    name: str,
    load: Callable[[list, int], tuple[torch.Tensor, torch.Tensor]],
    shape: tuple[int, ...],
    scale_shape: tuple[int, ...],
) -> None:
    """Register FP8 ``name`` of ``shape`` and FP32 ``<name minus weight>scale`` of ``scale_shape``,
    both from one ``load(slices, rank)`` that returns them: the first of the two to load runs it.
    The scales stay after the module's other parameters, so a load quantizes two weights at once
    instead of waiting on a weight for its scale."""
    lock = threading.Lock()
    pending: dict[int, torch.Tensor] = {}

    def part(index: int) -> SafetensorsWeightLoader:
        def transform(slices, rank):
            with lock:
                if index not in pending:
                    pending.clear()
                    pending.update(enumerate(load(slices, rank)))
                return pending.pop(index)

        return SafetensorsWeightLoader(transform=transform)

    weight = nn.Parameter(torch.empty(shape, dtype=FP8_DTYPE), requires_grad=False)
    set_weight_loader(weight, part(0))
    scale = nn.Parameter(torch.empty(scale_shape, dtype=torch.float32), requires_grad=False)
    set_weight_loader(scale, part(1))
    scales = {n: module._parameters.pop(n) for n in list(module._parameters) if n.endswith("scale")}
    scales[name.removesuffix("weight") + "scale"] = scale
    module.register_parameter(name, weight)
    for scale_name, param in scales.items():
        module.register_parameter(scale_name, param)
