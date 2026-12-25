# SPDX-License-Identifier: Apache-2.0
"""Muse-Glimmer image and video input through SGLang's chat API on Neuron.

SGLang's Muse-Glimmer processor (multimodal/processors/muse_glimmer.py) takes images only, through SGLang's generic
loader. On Neuron the vision tower runs one compiled graph per fixed shape (models/muse_glimmer/vision.py), so here the
processor's ``process_mm_data_async`` is replaced: each image (``image_url``) and each video (``video_url``, an mp4 data
URL as lbw-web sends) is decoded, resized to its fixed shape and patched by the transformers MuseGlimmerProcessor
(models/muse_glimmer/media.py, the vLLM Neuron port's shapes and frame pick), and its block of placeholder tokens (with
the video's "Time: x.xs" stamps) replaces the chat template's ``<|patch|>`` / ``<|video|>`` token. Each item carries
its pixel patches as the feature and its placeholder runs as offsets; SGLang hashes and pads them as for any model.

MUSE_GLIMMER_MM_DUMP=<dir>: write each request's prompt ids and pixel values there (``mm_<n>.pt``), for the eager
reference to run on the same inputs. Other models' processors are untouched."""

import asyncio
import logging
import os

logger = logging.getLogger(__name__)

ARCHITECTURE = "MuseGlimmerForConditionalGeneration"
DUMP_ENV = "MUSE_GLIMMER_MM_DUMP"
_dumped = [0]


def _items(data) -> list:
    if data is None:
        return []
    if not isinstance(data, (list, tuple)):
        data = [data]
    return [d for d in data if d is not None]


_HF = {}


def hf_processor(self):
    """The transformers MuseGlimmerProcessor of the checkpoint (SGLang's own processor class takes images only and
    writes no image start / end tokens), as the vLLM Neuron port uses."""
    path = self.server_args.model_path
    if path not in _HF:
        from transformers.models.muse_glimmer.processing_muse_glimmer import MuseGlimmerProcessor

        _HF[path] = MuseGlimmerProcessor.from_pretrained(path)
        logger.info("[neuron] Muse-Glimmer media: %s (image %s, video %s)", type(_HF[path]).__name__,
                    type(_HF[path].image_processor).__name__, type(_HF[path].video_processor).__name__)
    return _HF[path]


def _process(self, prompt, images, videos):
    import torch
    from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem

    from sglang_neuron.models.muse_glimmer import media

    hf = hf_processor(self)
    tok = hf.tokenizer
    if isinstance(prompt, str):
        prompt_ids = tok.encode(prompt, add_special_tokens=False)
    else:
        prompt_ids = [int(t) for t in prompt]
    image_blocks, image_feats = [], []
    for src in images:
        ids, pixels, grid = media.image_block(hf, media.decode_image(src))
        image_blocks.append(ids)
        image_feats.append((pixels, grid))
    video_blocks, video_feats = [], []
    for src in videos:
        frames, fps = media.decode_video(src)
        ids, pixels, grid = media.video_block(hf, frames, fps)
        video_blocks.append(ids)
        video_feats.append((pixels, grid))
    input_ids, spans = media.expand_prompt(prompt_ids, hf.image_token_id, hf.video_token_id, image_blocks,
                                           video_blocks)
    items = []
    for kind, idx, offsets in spans:
        pixels, grid = (image_feats if kind == "image" else video_feats)[idx]
        item = MultimodalDataItem(modality=Modality.IMAGE if kind == "image" else Modality.VIDEO, feature=pixels,
                                  offsets=offsets)
        item.set("image_grid_thw" if kind == "image" else "video_grid_thw", torch.tensor([grid]))
        items.append(item)
    directory = os.environ.get(DUMP_ENV, "")
    if directory:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"mm_{os.getpid()}_{_dumped[0]}.pt")
        _dumped[0] += 1
        torch.save({"input_ids": input_ids, "images": image_feats, "videos": video_feats,
                    "spans": spans}, path)
        logger.info("[neuron] Muse-Glimmer media inputs written to %s", path)
    return input_ids, items


def register() -> None:
    try:
        from sglang.srt.multimodal.processors import muse_glimmer
    except ImportError:
        return
    cls = muse_glimmer.MuseGlimmerMultimodalProcessor
    if getattr(cls.process_mm_data_async, "_neuron_media", False):
        return

    async def process_mm_data_async(self, image_data, input_text, request_obj, *args, **kwargs):
        from sglang.srt.managers.schedule_batch import MultimodalProcessorOutput

        images = _items(image_data)
        videos = _items(getattr(request_obj, "video_data", None))
        if getattr(request_obj, "audio_data", None):
            raise ValueError("Muse-Glimmer on Neuron takes image and video input, not audio")
        input_ids, items = await asyncio.get_running_loop().run_in_executor(
            None, _process, self, input_text, images, videos)
        hf = hf_processor(self)
        return MultimodalProcessorOutput(input_ids=input_ids, mm_items=items, im_token_id=hf.image_token_id,
                                         video_token_id=hf.video_token_id)

    process_mm_data_async._neuron_media = True
    cls.process_mm_data_async = process_mm_data_async
    logger.info("[neuron] Muse-Glimmer: image and video input at the vision graphs' fixed shapes")
