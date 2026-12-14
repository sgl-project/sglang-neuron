# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape Neuron graphs for the Vidu S3 refiner, in place of eager ops.

Eager torch-neuronx runs one NEFF per op; a refiner call is thousands of them. ``install`` makes the refiner's 24 blocks
and final layer (``forward_with_positions``) one ``torch.compile`` graph, and each backbone
block's step (``forward_editing`` / ``forward_avatar``) and Avatar condition attention (``prepare_conditions``) one graph
shared by the 24 blocks. Each compiles at the first call of its shapes (a chunk's shapes repeat once the window is full)
and is cached as NEFFs.

The refiner's latent upscaler, a convolution network like the video VAE, stays eager: as a graph neuronx-cc runs it
slower (25.7 vs 14.6 ms an Editing window), as it does the VAE (107 vs 57 ms for a one-frame encode). ``bilinear_resize``
replaces its ``F.interpolate(mode="bilinear", align_corners=False)``, which neuronx-cc fails to compile at the refiner's
odd latent sizes, with the same interpolation as two matmuls.
"""

from __future__ import annotations

import functools
import os

import torch
from torch import Tensor

from sglang_neuron.diffusion.compile_backend import compile_graph
from sglang_neuron.sglang_patches import source_guard

#: LatentUpscaler.forward at fba287ba.
_UPSCALER_FORWARD_MD5 = "3cf95051d7db4aaab942b80fcd0e2969"
_installed = False

TRANSFORMER_COMPILER_ARGS = ("--model-type=transformer", "--auto-cast=none", os.environ.get("VIDU_CC_OPT", "-O1"),
                             "--hbm-scratchpad-page-size=2048")


@functools.lru_cache(maxsize=None)
def _interpolation_matrix(out_size: int, in_size: int) -> Tensor:
    """``[out, in]`` FP32 weights of 1-D linear interpolation, ``align_corners=False``, as PyTorch computes them."""
    scale = in_size / out_size
    src = ((torch.arange(out_size, dtype=torch.float64) + 0.5) * scale - 0.5).clamp(min=0)
    low = src.floor().long().clamp(max=in_size - 1)
    high = (low + 1).clamp(max=in_size - 1)
    frac = src - low
    weights = torch.zeros(out_size, in_size, dtype=torch.float64)
    rows = torch.arange(out_size)
    weights.index_put_((rows, low), 1 - frac, accumulate=True)
    weights.index_put_((rows, high), frac, accumulate=True)
    return weights.float()


def bilinear_resize(x: Tensor, size, mode: str = "bilinear", align_corners: bool = False) -> Tensor:
    """``F.interpolate(x, size, mode="bilinear", align_corners=False)`` on ``[N, C, H, W]`` as ``Ah @ x @ Aw^T``."""
    if mode != "bilinear" or align_corners:
        raise ValueError("bilinear_resize implements mode='bilinear', align_corners=False only")
    height, width = size
    ah = _interpolation_matrix(height, x.shape[-2]).to(x.device, x.dtype)
    aw = _interpolation_matrix(width, x.shape[-1]).to(x.device, x.dtype)
    return torch.matmul(torch.matmul(ah, x), aw.transpose(0, 1))


def _compiled(module, attr: str, method, compiler_args):
    """``method`` bound to ``module``, compiled once per module instance (``torch.compile`` keys its graphs on shapes)."""
    graph = module.__dict__.get(attr)
    if graph is None:
        graph = module.__dict__[attr] = compile_graph(functools.partial(method, module), compiler_args)
    return graph


def _shared_block_graph(method):
    """``method`` of a block, one graph per call signature shared by every block: the block comes in as an argument,
    so its weights are graph inputs (Dynamo's inlined nn.Module), not constants baked into one block's graph."""
    graph = None

    def call(self, *args, **kwargs):
        nonlocal graph
        if graph is None:
            graph = compile_graph(method, TRANSFORMER_COMPILER_ARGS)
        return graph(self, *args, **kwargs)

    call.__wrapped__ = method
    return call


def _cached_positions(prepare_positions):
    """The refiner's RoPE tables and selector, built once per window shape instead of every window.

    They depend on the window's shape, the audio length and the rank only, and as eager Neuron ops each window's
    rebuild is dozens of dispatches between the upscaler and the refiner graph."""

    @functools.wraps(prepare_positions)
    def cached(self, state, audio_ref):
        key = (tuple(state.shape), state.device, None if audio_ref is None else tuple(audio_ref.shape))
        cache = self.__dict__.setdefault("_vidu_positions", {})
        if key not in cache:
            cache[key] = prepare_positions(self, state, audio_ref)
        return cache[key]

    return cached


def installed() -> bool:
    """Whether the DiTs run as these graphs (and so take the NKI flash attention, ``flash_attention``)."""
    return _installed


def install() -> None:
    global _installed
    if _installed:
        return
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import refiner

    forward_with_positions = refiner.ViduS3DenseRefiner.forward_with_positions
    upscaler_forward = refiner.LatentUpscaler.forward
    source_guard.check(upscaler_forward, _UPSCALER_FORWARD_MD5, f"{refiner.__name__}.LatentUpscaler.forward", __name__)
    refiner._neuron_bilinear_resize = bilinear_resize
    upscaler_forward = source_guard.with_substitutions(
        upscaler_forward, [("skip = F.interpolate(", "skip = _neuron_bilinear_resize(")])

    def graph_forward_with_positions(self, state, audio_ref, positions):
        return _compiled(self, "_neuron_forward_graph", forward_with_positions, TRANSFORMER_COMPILER_ARGS)(
            state, audio_ref, positions)

    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import mini

    import torch._dynamo

    # One graph per (chunk shape, step, window fill) per block method, shared by the 24 blocks.
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
    mini.DenseBlock.forward_editing = _shared_block_graph(mini.DenseBlock.forward_editing)
    mini.DenseBlock.forward_avatar = _shared_block_graph(mini.DenseBlock.forward_avatar)
    # Avatar: each chunk's caption / audio / reference attention per block, once per chunk.
    mini.DenseBlock.prepare_conditions = _shared_block_graph(mini.DenseBlock.prepare_conditions)
    refiner.ViduS3DenseRefiner.forward_with_positions = graph_forward_with_positions
    refiner.ViduS3DenseRefiner.prepare_positions = _cached_positions(refiner.ViduS3DenseRefiner.prepare_positions)
    refiner.LatentUpscaler.forward = upscaler_forward
    from sglang_neuron.diffusion.models.vidu_s3 import whole_step

    whole_step.install()
    whole_step.install_backbone_without_ulysses()
    _installed = True
