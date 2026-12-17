# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL-MoE image input on Neuron: every image is resized to the one size the vision graph is compiled for.

The vision tower runs as one static graph per image grid (models/qwen3_vl_moe/vision.py, QWEN3_VL_VISION_GRID), so a
server serves one image size. SGLang's Qwen-VL processor (multimodal/processors/qwen_vl.QwenVLImageProcessor) loads
each image in its tokenizer-side IO pool through the class method ``_load_single_item``; for a Qwen3-VL-MoE checkpoint
served with images, the processor here is a subclass whose loader resizes each decoded image to the grid's pixel size
(16-pixel patches; 832x480 by default), bicubic, before the HF image processor patches it. An image already at that
size passes through unchanged. Other models' processors are untouched."""

import logging

logger = logging.getLogger(__name__)

ARCHITECTURE = "Qwen3VLMoeForConditionalGeneration"
PATCH = 16
_SUBCLASSES = {}


def served_size() -> tuple:
    """(width, height) in pixels of the served grid."""
    from sglang_neuron.models.qwen3_vl_moe.vision import served_grid

    _, h, w = served_grid()
    return w * PATCH, h * PATCH


def _resizing_subclass(base):
    if base in _SUBCLASSES:
        return _SUBCLASSES[base]
    size = served_size()

    class FixedSizeImageProcessor(base):
        @classmethod
        def _load_single_item(cls, data, modality, *args, **kwargs):
            out = super()._load_single_item(data, modality, *args, **kwargs)
            from PIL import Image

            if getattr(modality, "name", "") == "IMAGE" and isinstance(out, Image.Image) and out.size != size:
                out = out.resize(size, Image.Resampling.BICUBIC)
            return out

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
            logger.info("[neuron] Qwen3-VL-MoE: images are resized to %dx%d, the vision graph's size", *served_size())

    __init__._neuron_fixed_size = True
    cls.__init__ = __init__
