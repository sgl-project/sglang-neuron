# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL-MoE image input on Neuron: every image is resized to the one size the vision graph is compiled for.

The vision tower runs as one static graph per image grid (models/qwen3_vl_moe/vision.py, QWEN3_VL_VISION_GRID), so a
server serves one image size. SGLang's Qwen-VL processor (multimodal/processors/qwen_vl.QwenVLImageProcessor) decodes
each image in its tokenizer-side IO pool, through the class method ``_load_single_item`` or, on its media-artifact
path, ``decode_media_snapshot``. For a Qwen3-VL-MoE checkpoint served with images, the processor here is a subclass
whose two decoders resize each image to the grid's pixel size (16-pixel patches; 832x480 by default), bicubic, before
the HF image processor patches it. An image already at that size passes through unchanged. Other models' processors
are untouched."""

import logging
import os

logger = logging.getLogger(__name__)

ARCHITECTURE = "Qwen3VLMoeForConditionalGeneration"
PATCH = 16
# QWEN3_VL_MM_PROFILE=1: log each image request's tokenizer-side processing time, with cProfile for calls 4 to 6
MM_PROFILE_ENV = "QWEN3_VL_MM_PROFILE"
# QWEN3_VL_PIXELS_BF16=1: the tokenizer process casts pixel_values to bf16 (the tower's dtype), so the scheduler's
# vision call uploads them without a host cast and the IPC carries half the bytes (the same cast, so exact)
PIXELS_BF16_ENV = "QWEN3_VL_PIXELS_BF16"
# QWEN3_VL_FAST_PNG=1: decode base64 PNG data URLs with pyspng (libspng) when it is installed, PIL otherwise; PNG is
# lossless, so the RGB pixels are identical (exact)
FAST_PNG_ENV = "QWEN3_VL_FAST_PNG"
_PNG_PREFIX = "data:image/png;base64,"
_SUBCLASSES = {}


def _fast_png(data: str):
    """An RGB PIL image of a base64 PNG data URL decoded by pyspng, or None (pyspng missing, or not 8-bit RGB/RGBA)."""
    try:
        import base64

        import numpy as np
        import pyspng
        from PIL import Image
    except ImportError:
        return None
    arr = pyspng.load(base64.b64decode(data[len(_PNG_PREFIX):]))
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] not in (3, 4):
        return None
    return Image.fromarray(np.ascontiguousarray(arr[:, :, :3]), "RGB")


def served_size() -> tuple:
    """(width, height) in pixels of the served grid."""
    from sglang_neuron.models.qwen3_vl_moe.vision import served_grid

    _, h, w = served_grid()
    return w * PATCH, h * PATCH


def _resizing_subclass(base):
    if base in _SUBCLASSES:
        return _SUBCLASSES[base]
    size = served_size()

    def resized(image, modality):
        from PIL import Image

        if getattr(modality, "name", "") == "IMAGE" and isinstance(image, Image.Image) and image.size != size:
            return image.resize(size, Image.Resampling.BICUBIC)
        return image

    class FixedSizeImageProcessor(base):
        # the two places SGLang decodes an image: the per-request loader, and the media-artifact path (the processor's
        # preprocessed-image cache, which SGLang's own startup warm-up image takes)
        @classmethod
        def _load_single_item(cls, data, modality, *args, **kwargs):
            if (os.environ.get(FAST_PNG_ENV, "0") == "1" and getattr(modality, "name", "") == "IMAGE"
                    and isinstance(data, str) and data.startswith(_PNG_PREFIX)):
                image = _fast_png(data)
                if image is not None:
                    return resized(image, modality)
            return resized(super()._load_single_item(data, modality, *args, **kwargs), modality)

        def decode_media_snapshot(self, snapshot, modality):
            return resized(super().decode_media_snapshot(snapshot, modality), modality)

    if os.environ.get(MM_PROFILE_ENV, "0") == "1":
        original_process = base.process_mm_data_async

        async def process_mm_data_async(self, *args, **kwargs):
            # QWEN3_VL_MM_PROFILE=1: time every image request's tokenizer-side processing; cProfile calls 4..6
            import cProfile
            import io
            import pstats
            import time

            self._mm_calls = getattr(self, "_mm_calls", 0) + 1
            prof = cProfile.Profile() if 4 <= self._mm_calls <= 6 else None
            t = time.perf_counter()
            if prof is not None:
                prof.enable()
            try:
                return await original_process(self, *args, **kwargs)
            finally:
                if prof is not None:
                    prof.disable()
                ms = (time.perf_counter() - t) * 1e3
                logger.info("[neuron] MMPROF call %d: %.2f ms", self._mm_calls, ms)
                if prof is not None:
                    out = io.StringIO()
                    pstats.Stats(prof, stream=out).sort_stats("cumulative").print_stats(30)
                    for line in out.getvalue().splitlines():
                        if line.strip():
                            logger.info("[neuron] MMPROF %s", line[:220])

        FixedSizeImageProcessor.process_mm_data_async = process_mm_data_async

    if os.environ.get(PIXELS_BF16_ENV, "0") == "1":
        import torch

        inner_process = FixedSizeImageProcessor.process_mm_data_async

        async def process_bf16(self, *args, **kwargs):
            out = await inner_process(self, *args, **kwargs)
            items = out.get("mm_items") if isinstance(out, dict) else getattr(out, "mm_items", None)
            for item in items or ():
                feature = getattr(item, "feature", None)
                if isinstance(feature, torch.Tensor) and feature.dtype == torch.float32:
                    item.feature = feature.to(torch.bfloat16)
            return out

        FixedSizeImageProcessor.process_mm_data_async = process_bf16

    FixedSizeImageProcessor.__name__ = base.__name__
    FixedSizeImageProcessor.__qualname__ = base.__qualname__
    _SUBCLASSES[base] = FixedSizeImageProcessor
    return FixedSizeImageProcessor


def register() -> None:
    from sglang.srt.multimodal.processors import qwen_vl

    cls = qwen_vl.QwenVLImageProcessor
    if getattr(cls.__init__, "_neuron_fixed_size", False):
        return
    original = cls.__init__

    def __init__(self, hf_config, server_args, *args, **kwargs):
        original(self, hf_config, server_args, *args, **kwargs)
        if ARCHITECTURE in (getattr(hf_config, "architectures", None) or []):
            self.__class__ = _resizing_subclass(type(self))
            hf = getattr(getattr(self, "_processor", None), "image_processor", None)
            logger.info("[neuron] Qwen3-VL-MoE: images are resized to %dx%d, the vision graph's size; HF image "
                        "processor %s (backend %s)", *served_size(), type(hf).__name__, getattr(hf, "backend", "-"))

    __init__._neuron_fixed_size = True
    cls.__init__ = __init__
