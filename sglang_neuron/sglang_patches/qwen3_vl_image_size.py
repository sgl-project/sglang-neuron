# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL-MoE image input on Neuron: every image is resized to the one size the vision graph is compiled for.

The vision tower runs as one static graph per image grid (models/qwen3_vl_moe/vision.py, QWEN3_VL_VISION_GRID), so a
server serves one image size. SGLang's Qwen-VL processor (multimodal/processors/qwen_vl.QwenVLImageProcessor) decodes
each image in its tokenizer-side IO pool, through the class method ``_load_single_item`` or, on its media-artifact
path, ``decode_media_snapshot``. For a Qwen3-VL-MoE checkpoint served with images, the processor here is a subclass
whose two decoders resize each image to the grid's pixel size (16-pixel patches; 832x480 by default), bicubic, before
the HF image processor patches it. An image already at that size passes through unchanged. Other models' processors
are untouched.

Video (QWEN3_VL_VIDEO=1): the same subclass loads a request's video as the one clip shape served, every frame
(qwen3_vl_video.py); the HF video processor resizes and patches it. Without the flag a video request is refused."""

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
# QWEN3_VL_FAST_PNG=1: decode PNG images with imagecodecs (libpng on zlib-ng) or pyspng (libspng), whichever is
# installed, PIL otherwise; PNG is lossless, so the RGB pixels are identical (exact). It covers both decoders: the
# per-request loader (base64 data URLs) and the media-artifact path (the snapshot's raw bytes), which is the one a
# request takes when SGLang's preprocessed-image cache is on (the default). The 832x480 gate image: PIL 11.5 ms,
# pyspng 7.6, imagecodecs 5.9. QWEN3_VL_FAST_PNG=2: first png_fast (libdeflate inflate and a compiled C unfilter, 3.9
# ms), and base64 through pybase64 when it is installed (0.2 ms against 1.0)
FAST_PNG_ENV = "QWEN3_VL_FAST_PNG"
# QWEN3_VL_PIXELS_U8=1: an image's feature leaves the tokenizer as its uint8 pixels in the HF processor's patch order,
# [patches, channels, 16, 16] (1.2 MB for 832x480, against 9.6 MB of fp32 patches); each scheduler rank rescales,
# normalizes and repeats the frame for its own rows only (vision.py, bit-identical to the processor's fp32 values)
PIXELS_U8_ENV = "QWEN3_VL_PIXELS_U8"
# QWEN3_VL_PIXELS_U8_DIRECT=1 (with PIXELS_U8): after the HF processor has run once on an image of a size, later images
# of that size skip it (their uint8 patches and the grid it gave are the whole artifact)
U8_DIRECT_ENV = "QWEN3_VL_PIXELS_U8_DIRECT"
# QWEN3_VL_PIXELS_U8_INLINE=1 (with PIXELS_U8): the uint8 feature rides the request's pickle to the scheduler instead
# of a shared-memory segment, so the scheduler ranks skip the segment's barrier, materialize and all-reduce
U8_INLINE_ENV = "QWEN3_VL_PIXELS_U8_INLINE"
# the largest uint8 feature sent inline (an 832x480 image is 1.2 MB)
U8_INLINE_MAX_BYTES = 8 << 20
# QWEN3_VL_IMAGE_PREFETCH=1: data-URL images start decoding when the chat request is parsed (image_prefetch)
PREFETCH_ENV = "QWEN3_VL_IMAGE_PREFETCH"
# QWEN3_VL_PROMPT_IDS=1: the processor expands the image placeholders in the chat template's own prompt token ids
# instead of re-encoding the prompt text decoded from them (SGLang's chat path encodes, decodes, and the processor
# encodes again: 2.7 ms for the gate prompt). Only when that tokenizer's text round trip is lossless (SGLang's
# _prompt_text_round_trip_is_lossy), so the ids are the ones the re-encode gives
PROMPT_IDS_ENV = "QWEN3_VL_PROMPT_IDS"
_PROMPT_IDS_MAX = 32
# QWEN3_VL_TOKENIZER_TORCH_THREADS=<n>: torch's intra-op thread count in the tokenizer process (the one that builds the
# image processor). Its default, one thread a core (96), turns each small CPU tensor op of an image request (the uint8
# patch permute, the shared-memory copy of SGLang's ShmPointerMMData) into a wake-up of every worker: 4-11 ms instead
# of 0.5-1 for the copy. Live on one server: image first token 94.6 -> 86 ms with 1
TOKENIZER_THREADS_ENV = "QWEN3_VL_TOKENIZER_TORCH_THREADS"
_PNG_PREFIX = "data:image/png;base64,"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_SUBCLASSES = {}


def _png_decoder():
    """The fastest installed PNG decoder, ``bytes -> ndarray``, or None."""
    try:
        import imagecodecs

        if imagecodecs.PNG.available:
            return imagecodecs.png_decode
    except (ImportError, AttributeError):
        pass
    try:
        import pyspng

        return pyspng.load
    except ImportError:
        return None


def _b64decode():
    if os.environ.get(FAST_PNG_ENV, "0") == "2":
        try:
            import pybase64

            return pybase64.b64decode
        except ImportError:
            pass
    import base64

    return base64.b64decode


def _fast_png(data):
    """An RGB PIL image of a PNG (a base64 data URL or the file's bytes), or None (no fast decoder installed, not a
    PNG, or not 8-bit RGB/RGBA: PIL decodes those)."""
    if isinstance(data, str):
        if not data.startswith(_PNG_PREFIX):
            return None
        data = _b64decode()(data[len(_PNG_PREFIX):])
    if not isinstance(data, (bytes, bytearray, memoryview)) or bytes(data[:8]) != _PNG_SIGNATURE:
        return None
    import numpy as np
    from PIL import Image

    arr = None
    if os.environ.get(FAST_PNG_ENV, "0") == "2":
        from sglang_neuron.sglang_patches import png_fast

        arr = png_fast.decode(data)
    if arr is None:
        decode = _png_decoder()
        if decode is None:
            return None
        arr = decode(bytes(data))
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] not in (3, 4):
        return None
    return Image.fromarray(np.ascontiguousarray(arr[:, :, :3]), "RGB")


def u8_patches(image, grid, patch: int = PATCH, merge: int = 2):
    """An RGB image's pixels as ``[t * h * w, 3, patch, patch]`` uint8 in the HF Qwen2-VL processor's patch order (the
    2x2 merge blocks row-major, each block's patches row-major), or None when the image does not match ``grid``
    (t, h, w in patches; t must be 1: an image's one frame, which the processor repeats over the temporal patch)."""
    import numpy as np
    import torch

    t, h, w = (int(x) for x in grid)
    arr = np.asarray(image)
    if t != 1 or arr.dtype != np.uint8 or arr.shape != (h * patch, w * patch, 3) or h % merge or w % merge:
        return None
    a = torch.from_numpy(np.array(arr, dtype=np.uint8, copy=True))
    a = a.reshape(h // merge, merge, patch, w // merge, merge, patch, 3).permute(0, 3, 1, 4, 6, 2, 5)
    return a.contiguous().reshape(h * w, 3, patch, patch)


def _u8_normalization_matches(hf) -> bool:
    """Whether the HF image processor rescales by 1/255 and normalizes by the mean and std the vision tower's uint8
    path applies (vision.U8_NORM)."""
    from sglang_neuron.models.qwen3_vl_moe.vision import U8_NORM

    if hf is None:
        return False
    mean, std = U8_NORM
    return (bool(getattr(hf, "do_rescale", True)) and bool(getattr(hf, "do_normalize", True))
            and abs(float(getattr(hf, "rescale_factor", 0.0)) - 1 / 255) < 1e-12
            and [float(x) for x in getattr(hf, "image_mean", ())] == [mean] * 3
            and [float(x) for x in getattr(hf, "image_std", ())] == [std] * 3)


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
            if getattr(modality, "name", "") == "VIDEO" and not cls._is_preprocessed_input(data):
                from sglang_neuron.sglang_patches import qwen3_vl_video

                return qwen3_vl_video.load(data)
            if (os.environ.get(FAST_PNG_ENV, "0") in ("1", "2") and getattr(modality, "name", "") == "IMAGE"
                    and isinstance(data, str) and data.startswith(_PNG_PREFIX)):
                image = _fast_png(data)
                if image is not None:
                    return resized(image, modality)
            return resized(super()._load_single_item(data, modality, *args, **kwargs), modality)

        def snapshot_media_source(self, source, modality):
            if getattr(modality, "name", "") == "IMAGE" and os.environ.get(PREFETCH_ENV, "0") == "1":
                from sglang_neuron.sglang_patches import image_prefetch

                snapshot = image_prefetch.take_snapshot(source)
                if snapshot is not None:
                    return snapshot
            return super().snapshot_media_source(source, modality)

        async def process_mm_data_async(self, *args, **kwargs):
            text = kwargs.get("input_text")
            request = kwargs.get("request_obj", args[2] if len(args) > 2 else None)
            video = bool(getattr(request, "video_data", None))
            if isinstance(text, str) and os.environ.get(PROMPT_IDS_ENV, "0") == "1":
                ids = _take_prompt_ids(text)
                # a video request keeps its text: the HF processor expands the video placeholder into timestamps
                if ids is not None and not video:
                    kwargs["input_text"] = list(ids)
            out = await super().process_mm_data_async(*args, **kwargs)
            if video:
                from sglang_neuron.sglang_patches import qwen3_vl_video

                qwen3_vl_video.check_output(out, getattr(self.hf_config, "_name_or_path", None))
            return out

        def decode_media_snapshot(self, snapshot, modality):
            if getattr(modality, "name", "") == "IMAGE" and os.environ.get(PREFETCH_ENV, "0") == "1":
                from sglang_neuron.sglang_patches import image_prefetch

                image = image_prefetch.take_image(snapshot)
                if image is not None:
                    return resized(image, modality)
            if os.environ.get(FAST_PNG_ENV, "0") in ("1", "2") and getattr(modality, "name", "") == "IMAGE":
                image = _fast_png(getattr(snapshot, "data", None))
                if image is not None:
                    return resized(image, modality)
            return resized(super().decode_media_snapshot(snapshot, modality), modality)

    if os.environ.get(PIXELS_U8_ENV, "0") == "1" and hasattr(base, "prepare_artifact_batch"):
        import dataclasses

        # (width, height) -> (a processor-made artifact to copy, its grid): the HF processor ran once on an image of
        # that size and its grid matched the uint8 patches, so later images of that size skip it (U8_DIRECT_ENV)
        templates = {}

        def prepare_artifact_batch(self, entries, *args, **kwargs):
            if not _u8_normalization_matches(getattr(getattr(self, "_processor", None), "image_processor", None)):
                return base.prepare_artifact_batch(self, entries, *args, **kwargs)
            if os.environ.get(U8_DIRECT_ENV, "0") == "1" and entries and all(
                    getattr(getattr(e, "media", None), "size", None) in templates for e in entries):
                from sglang.srt.multimodal.processors import qwen_vl

                out = []
                for entry in entries:
                    template, grid = templates[entry.media.size]
                    u8 = u8_patches(entry.media, grid.reshape(-1).tolist())
                    if u8 is None:
                        break
                    out.append(dataclasses.replace(
                        template, content_digest=entry.content_digest, artifact_key=entry.artifact_key,
                        feature_hash=qwen_vl.resolve_multimodal_item_hash(existing_hash=0,
                                                                          namespace=entry.artifact_key),
                        feature=u8, model_specific_data={"image_grid_thw": grid.clone()}))
                else:
                    return out
            artifacts = base.prepare_artifact_batch(self, entries, *args, **kwargs)
            out = []
            for artifact, entry in zip(artifacts, entries):
                grid = (artifact.model_specific_data or {}).get("image_grid_thw")
                u8 = None
                if grid is not None and getattr(artifact, "feature", None) is not None:
                    u8 = u8_patches(entry.media, grid.reshape(-1).tolist())
                if u8 is not None and set(artifact.model_specific_data) == {"image_grid_thw"}:
                    templates.setdefault(getattr(entry.media, "size", None), (artifact, grid))
                out.append(artifact if u8 is None else dataclasses.replace(artifact, feature=u8))
            return out

        FixedSizeImageProcessor.prepare_artifact_batch = prepare_artifact_batch

    if os.environ.get(MM_PROFILE_ENV, "0") == "1":
        original_process = FixedSizeImageProcessor.process_mm_data_async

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
            threads = os.environ.get(TOKENIZER_THREADS_ENV, "")
            if threads.isdigit() and int(threads) > 0:
                import torch

                logger.info("[neuron] tokenizer process: torch intra-op threads %d -> %s", torch.get_num_threads(),
                            threads)
                torch.set_num_threads(int(threads))
            hf = getattr(getattr(self, "_processor", None), "image_processor", None)
            logger.info("[neuron] Qwen3-VL-MoE: images are resized to %dx%d, the vision graph's size; HF image "
                        "processor %s (backend %s)", *served_size(), type(hf).__name__, getattr(hf, "backend", "-"))

    __init__._neuron_fixed_size = True
    cls.__init__ = __init__
    from sglang_neuron.sglang_patches import qwen3_vl_video

    qwen3_vl_video.register()
    if os.environ.get(PREFETCH_ENV, "0") == "1" or os.environ.get(PROMPT_IDS_ENV, "0") == "1":
        _chat_hooks()
    if os.environ.get(PIXELS_U8_ENV, "0") == "1" and os.environ.get(U8_INLINE_ENV, "0") == "1":
        _inline_u8_features()


_prompt_ids = None


def _take_prompt_ids(text):
    # one dict operation a call, under the GIL (the chat template renders in a worker thread)
    return None if _prompt_ids is None else _prompt_ids.pop(text, None)


def _prefetch_decode(data):
    """A prefetched image: the fast PNG decoder's (QWEN3_VL_FAST_PNG), resized to the served size; None when it does
    not take the image (the processor's decode then runs)."""
    if os.environ.get(FAST_PNG_ENV, "0") not in ("1", "2"):
        return None
    image = _fast_png(data)
    if image is None:
        return None
    size = served_size()
    if image.size != size:
        from PIL import Image

        image = image.resize(size, Image.Resampling.BICUBIC)
    return image


def _chat_hooks() -> None:
    """The chat entry's two hooks: the image prefetch at the request's start (QWEN3_VL_IMAGE_PREFETCH) and the record of
    each rendered prompt's token ids by its decoded text (QWEN3_VL_PROMPT_IDS)."""
    global _prompt_ids
    import collections

    from sglang.srt.entrypoints.openai import serving_chat

    chat = serving_chat.OpenAIServingChat
    if getattr(chat.handle_request, "_neuron_image_prefetch", False):
        return
    _prompt_ids = collections.OrderedDict()
    handle = chat.handle_request
    render = chat._render_and_encode_chat_template

    async def handle_request(self, request, *args, **kwargs):
        if os.environ.get(PREFETCH_ENV, "0") == "1":
            from sglang_neuron.sglang_patches import image_prefetch

            try:
                image_prefetch.prefetch(request, _prefetch_decode)
            except Exception:  # the processor's own path takes the images
                logger.exception("[neuron] image prefetch failed")
        return await handle(self, request, *args, **kwargs)

    def render_and_encode(self, *args, **kwargs):
        ids, decoded = render(self, *args, **kwargs)
        if (decoded is not None and os.environ.get(PROMPT_IDS_ENV, "0") == "1"
                and not getattr(self, "_prompt_text_round_trip_is_lossy", True)):
            _prompt_ids[decoded] = tuple(ids)
            while len(_prompt_ids) > _PROMPT_IDS_MAX:
                _prompt_ids.popitem(last=False)
        return ids, decoded

    handle_request._neuron_image_prefetch = True
    chat.handle_request = handle_request
    chat._render_and_encode_chat_template = render_and_encode


def _inline_u8_features() -> None:
    """The tokenizer's shared-memory wrap of multimodal tensors, leaving uint8 features (QWEN3_VL_PIXELS_U8) of up to
    U8_INLINE_MAX_BYTES in the request itself."""
    import torch
    from sglang.srt.managers import tokenizer_manager

    wrap = tokenizer_manager.wrap_shm_features
    if getattr(wrap, "_neuron_u8_inline", False):
        return

    def wrap_shm_features(obj):
        held = []
        for item in getattr(getattr(obj, "mm_inputs", None), "mm_items", None) or ():
            feature = getattr(item, "feature", None)
            if (isinstance(feature, torch.Tensor) and feature.dtype == torch.uint8 and feature.is_cpu
                    and feature.numel() <= U8_INLINE_MAX_BYTES):
                held.append((item, feature))
                item.feature = None
        try:
            return wrap(obj)
        finally:
            for item, feature in held:
                item.feature = feature

    wrap_shm_features._neuron_u8_inline = True
    tokenizer_manager.wrap_shm_features = wrap_shm_features
