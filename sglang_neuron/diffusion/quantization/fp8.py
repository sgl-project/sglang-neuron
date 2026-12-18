# SPDX-License-Identifier: Apache-2.0
"""Row-wise FP8 weights: e4m3 values with one fp32 scale per output row, as FP8r checkpoints store them.

A checkpoint's OCP ``float8_e4m3fn`` reaches 448. Trainium2's e4m3 reaches 240, and the two formats have the same bit
patterns below 240, so ``to_trn2_e4m3`` halves every row that holds a larger value and doubles that row's scale."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TRN2_E4M3_MAX = 240.0


def to_trn2_e4m3(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An ``[out, in]`` e4m3fn ``weight`` and its ``[out]`` fp32 row ``scale``, with every row within Trainium2's e4m3
    range: a row whose largest magnitude is above 240 is halved and its scale doubled. Halving is exact for values
    of at least 2^-5; a smaller one rounds to the nearest e4m3. Returns the e4m3fn weight and the fp32 scales."""
    values = weight.float()
    over = values.abs().amax(dim=1) > TRN2_E4M3_MAX
    values = torch.where(over[:, None], values * 0.5, values)
    return values.to(torch.float8_e4m3fn), torch.where(over, scale.float() * 2, scale.float())


class DequantizedLinear(nn.Module):
    """A bias-free bf16 linear on ``weight * scale`` of an ``[out, in]`` FP8 weight and its ``[out]`` row scales, with
    ``nn.Linear``'s ``in_features`` and ``out_features``. ``tuple_output`` returns ``(out, None)``, as SGLang's
    parallel linears do."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor, tuple_output: bool):
        super().__init__()
        dequantized = (weight.float() * scale.float()[:, None]).to(torch.bfloat16)
        self.weight = nn.Parameter(dequantized, requires_grad=False)
        self.out_features, self.in_features = weight.shape
        self.tuple_output = tuple_output

    def forward(self, x: torch.Tensor):
        out = F.linear(x.to(self.weight.dtype), self.weight)
        return (out, None) if self.tuple_output else out


def dequantize_linears(model: nn.Module, fp8_class: type, keep=()) -> None:
    """Replace every ``fp8_class`` module of ``model`` (an FP8 linear with ``weight``, ``weight_scale`` and
    ``tuple_output``) but those in ``keep`` by a ``DequantizedLinear``."""
    keep = {id(module) for module in keep}
    targets = [(name, module) for name, module in model.named_modules()
               if isinstance(module, fp8_class) and id(module) not in keep]
    for name, module in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, DequantizedLinear(module.weight, module.weight_scale, module.tuple_output))
