# SPDX-License-Identifier: Apache-2.0
"""The refiner's latent upscaler as one Neuron graph of NKI convolutions (VIDU_UPSCALER_NKI, see ``wanted``).

SGLang runs ``LatentUpscaler`` (17 3x3(x3) convolutions with GroupNorm + SiLU, a pixel shuffle and a bilinear skip)
in FP32, eagerly: on Neuron each op is its own launch, and a realtime Avatar window took ~25 ms on every rank. As a
neuronx-cc graph of aten convolutions it is slower still (25.7 vs 14.6 ms an Editing window): the compiler lowers each
``conv3d`` to per-tap matmuls one output row wide. Here every convolution is ``nki_conv.conv3d`` (the VAE's kernel:
channels on the partitions, every tap accumulated in PSUM), inside one graph with the norms, activations, the pixel
shuffle and the skip.

The convolutions take BF16 operands and accumulate in FP32 (upstream: FP32 throughout); GroupNorm, SiLU, the
residual adds and the skip stay in FP32, and the output is FP32 as upstream's.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_installed = False


def enabled() -> bool:
    return os.environ.get("VIDU_UPSCALER_NKI", "auto") != "0"


def wanted(x) -> bool:
    """``VIDU_UPSCALER_NKI``: ``auto`` (default) runs the graph for one-sample inputs only, ``1`` for every input,
    ``0`` never (see ``enabled``). Measured on 32 ranks: an Avatar window (one sample) 25.4 -> 12.7 ms, realtime
    512 -> 501 ms a chunk and offline Avatar Mini 9.22 -> 9.02 s; an Editing window is 6 samples, one kernel call
    each, and Editing Mini went 32.83 -> 33.51 s, so ``auto`` leaves it eager."""
    mode = os.environ.get("VIDU_UPSCALER_NKI", "auto")
    return mode == "1" or (mode == "auto" and x.shape[0] == 1)


def _conv(layer, x):
    """``layer`` (Conv3d, or Conv2d over [B, C, T, H, W] frame by frame) of FP32 ``x``, padding 1, as NKI.

    ``nki_conv.conv3d`` takes one sample; an Editing window is several (Avatar's realtime chunk one)."""
    from sglang_neuron.diffusion.models.vidu_s3 import nki_conv

    weight = layer.__dict__["_vidu_up_weight"]
    if weight.shape[1] == 1:  # a Conv2d: kt == 1, no time padding
        xp = F.pad(x, (1, 1, 1, 1, 0, 0))
    else:
        xp = F.pad(x, (1, 1, 1, 1, 1, 1))
    xp = xp.to(torch.bfloat16)
    outs = [nki_conv.conv3d(xp[b:b + 1], weight, layer.bias) for b in range(xp.shape[0])]
    return (outs[0] if len(outs) == 1 else torch.cat(outs, 0)).float()


def _block(block, x):
    hidden = F.silu(block.norm1(_conv(block.conv1, x)))
    return F.silu(x + block.norm2(_conv(block.conv2, hidden)))


def _forward(upscaler, x, resize):
    batch, _, frames, _, _ = x.shape
    hidden = F.silu(upscaler.initial_norm(_conv(upscaler.initial_conv, x)))
    for block in upscaler.res_blocks:
        hidden = _block(block, hidden)
    # SpatialUpsampler: Conv2d(C, 4C) per frame, then pixel_shuffle(2) per frame
    up = _conv(upscaler.upsampler.conv, hidden)  # [B, 4C, T, H, W]
    up = F.pixel_shuffle(up.transpose(1, 2).flatten(0, 1), 2)
    hidden = up.unflatten(0, (batch, frames)).transpose(1, 2)
    for block in upscaler.post_upsample_res_blocks:
        hidden = _block(block, hidden)
    skip = resize(x.transpose(1, 2).flatten(0, 1), hidden.shape[-2:], mode="bilinear", align_corners=False)
    return _conv(upscaler.final_conv, hidden) + skip.unflatten(0, (batch, frames)).transpose(1, 2)


def lay_out(upscaler) -> None:
    """Each convolution's weight in ``nki_conv``'s layout (BF16), once, outside any graph."""
    from sglang_neuron.diffusion.models.vidu_s3 import nki_conv

    with torch.no_grad():
        for layer in upscaler.modules():
            if isinstance(layer, (torch.nn.Conv2d, torch.nn.Conv3d)) and "_vidu_up_weight" not in layer.__dict__:
                w = layer.weight if layer.weight.dim() == 5 else layer.weight.unsqueeze(2)
                layer.__dict__["_vidu_up_weight"] = nki_conv.weight_layout(w.to(torch.bfloat16))


def build(upscaler, resize):
    """The NKI graph of ``upscaler`` (its weights laid out on the first call), kept on the module."""
    graph = upscaler.__dict__.get("_vidu_up_graph")
    if graph is None:
        from sglang_neuron.diffusion.compile_backend import compile_graph
        from sglang_neuron.diffusion.models.vidu_s3.vae_shard import _opt_args

        lay_out(upscaler)
        # VIDU_VAE_CC_OPT_UPSCALER (default VIDU_VAE_CC_OPT): the VAE graphs' flags at their own level.
        graph = upscaler.__dict__["_vidu_up_graph"] = compile_graph(lambda x: _forward(upscaler, x, resize),
                                                                    _opt_args("UPSCALER"))
    return graph


def install(upscaler, resize) -> None:
    """Swap this ``upscaler`` instance's forward for the NKI graph (a test hook; ``graphs.install`` patches the class)."""
    eager = upscaler.forward

    def forward(x):
        if x.device.type != "neuron" or not wanted(x):
            return eager(x)
        return build(upscaler, resize)(x.float().contiguous())

    upscaler.forward = forward
