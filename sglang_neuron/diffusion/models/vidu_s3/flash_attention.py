# SPDX-License-Identifier: Apache-2.0
"""The Vidu S3 DiTs' attention as the plugin's NKI flash attention (``attention_cte``) in their Neuron graphs.

Inside a ``torch.compile`` graph, SGLang's TORCH_SDPA backend lowers to an explicit ``Q K^T``, softmax and ``P V``:
at the refiner's 12 k tokens a window that is 72% of the refiner's device time (TP8 x Ulysses4, 768 x 1376). Every
Vidu S3 attention call is unmasked ``[B, S, H, D]`` q / k / v, which is what ``cp_attention.nki_attention`` takes once
transposed to ``[B, H, S, D]``; it returns ``[B, H, D, S]`` (d-major, for the o-projection kernels), transposed back
here. A call it cannot take (a mask, GQA, not BF16) and a host tensor stay on SGLang's backend.
"""

from __future__ import annotations

import torch
from sglang.multimodal_gen.runtime.layers.attention.layer import LocalAttention


class FlashLocalAttention(LocalAttention):
    """``LocalAttention`` whose unmasked BF16 MHA runs ``nki_attention``."""

    def forward(self, q, k, v, attn_mask=None, *, native_masked_gqa=False):
        if (
            attn_mask is not None
            or native_masked_gqa
            or q.dtype != torch.bfloat16
            or q.shape[2] != k.shape[2]
            or q.device.type == "cpu"
        ):
            return super().forward(q, k, v, attn_mask, native_masked_gqa=native_masked_gqa)
        from sglang_neuron.diffusion.attention import cp_attention
        from sglang_neuron.diffusion.models.vidu_s3 import caption_pad

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        size = caption_pad.current_bucket() if getattr(self, "zero_key_mask", False) else 0
        if size:  # a Mini block with a padded caption, last in its keys: the padding is masked out
            out = cp_attention.nki_attention_trailing_zero_keys_masked(q, k, v, self.softmax_scale, size)
        else:
            out = cp_attention.nki_attention(q, k, v, self.softmax_scale)
        return out.permute(0, 3, 1, 2)  # [B, H, D, S] -> [B, S, H, D]


def use(model: torch.nn.Module) -> int:
    """Switch every ``LocalAttention`` of ``model`` to :class:`FlashLocalAttention`; returns how many."""
    count = 0
    for module in model.modules():
        if type(module) is LocalAttention:
            module.__class__ = FlashLocalAttention
            count += 1
    return count
