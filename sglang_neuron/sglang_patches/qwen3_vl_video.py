# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL-MoE video input on Neuron (QWEN3_VL_VIDEO=1): one fixed clip shape, all its frames.

The vision tower's video graph is compiled for one grid (models/qwen3_vl_moe/vision.py, video_grid), so the server
takes one video shape: what lbw-web's /api/describe sends, an mp4 of VIDEO_FRAMES frames at VIDEO_FPS, VIDEO_SIZE
pixels (``video_url`` with a ``data:video/mp4;base64,`` URL in the OpenAI chat API). Anything else is refused.

SGLang's Qwen-VL processor loads a video through ``load_video`` (torchcodec or decord, neither in the Neuron image)
and samples it at 2 fps (``smart_nframes``: 4 of the 12 frames). Here the processor subclass of
qwen3_vl_image_size.py decodes the mp4 with PyAV (RGB24 frames) and keeps every frame; SGLang's ``preprocess_video``
passes the decoded clip through with its metadata (fps and frame indices, which the HF processor turns into the
prompt's timestamps), and the HF video processor resizes it to its multiples of 32 and patches it, as for any video.
The CPU reference (yahavb/qwen3-vl scripts/qwen3_vl_hf_reference.py --video) decodes with the same PyAV calls."""

import logging
import os

logger = logging.getLogger(__name__)

_GRID = {}


class DecodedVideo:
    """A decoded clip: ``frames`` [T, C, H, W] uint8 and the metadata SGLang's preprocess_video would make."""

    def __init__(self, frames, fps: float):
        import numpy as np

        self.frames = frames
        n = int(frames.shape[0])
        self.metadata = {"fps": fps, "duration": n / fps, "total_num_frames": n,
                         "frames_indices": np.arange(n, dtype=np.int64), "video_backend": "pyav"}


def decode_frames(data: bytes):
    """``(frames [T, H, W, 3] uint8 ndarray, average fps)`` of an encoded video, by PyAV."""
    import io

    import av
    import numpy as np

    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
    if not frames:
        raise ValueError("the video has no frames")
    return np.stack(frames), fps


def load(data) -> DecodedVideo:
    """The served clip of a request's video (a data URL, base64 or bytes), or a ValueError naming the one shape
    served."""
    import torch
    from sglang.srt.utils.common import get_video_bytes

    from sglang_neuron.models.qwen3_vl_moe.vision import VIDEO_ENV, VIDEO_FPS, VIDEO_FRAMES, VIDEO_SIZE, video_enabled

    if not video_enabled():
        raise ValueError(f"video input is off on this server (launch with {VIDEO_ENV}=1)")
    served = f"an mp4 of exactly {VIDEO_FRAMES} frames at {VIDEO_FPS:g} fps, {VIDEO_SIZE[0]}x{VIDEO_SIZE[1]} pixels"
    try:
        arr, fps = decode_frames(get_video_bytes(data))
    except ValueError:
        raise
    except Exception as e:  # PyAV's own errors: a payload it cannot decode
        raise ValueError(f"could not decode the video ({type(e).__name__}: {e}); this server takes {served}") from e
    n, h, w = arr.shape[:3]
    if n != VIDEO_FRAMES or (w, h) != VIDEO_SIZE or abs(fps - VIDEO_FPS) > 0.01:
        raise ValueError(f"a video of {n} frames at {fps:g} fps, {w}x{h} pixels: this server's video graph takes "
                         f"{served}")
    frames = torch.from_numpy(arr).permute(0, 3, 1, 2)  # NHWC -> TCHW, as SGLang's preprocess_video
    return DecodedVideo(frames, fps)


def served_grid(model_dir):
    from sglang_neuron.models.qwen3_vl_moe.vision import video_grid

    if model_dir not in _GRID:
        _GRID[model_dir] = video_grid(model_dir)
    return _GRID[model_dir]


def check_output(out, model_dir) -> None:
    """Refuse a processed request whose video grid is not the served one (the processor's resize disagreed)."""
    import torch

    from sglang_neuron.models.qwen3_vl_moe.vision import VIDEO_DIGEST_ENV

    items = out.get("mm_items") if isinstance(out, dict) else getattr(out, "mm_items", None)
    for item in items or ():
        modality = getattr(getattr(item, "modality", None), "name", "")
        if modality != "VIDEO":
            continue
        thw = (getattr(item, "model_specific_data", None) or {}).get("video_grid_thw")
        grid = None if thw is None else tuple(int(x) for x in torch.as_tensor(thw).reshape(-1).tolist())
        want = served_grid(model_dir)
        if grid != want:
            raise ValueError(f"the processor made a video grid {grid}; this server's video graph serves {want}")
        if os.environ.get(VIDEO_DIGEST_ENV, "0") == "1":
            import hashlib

            feature = item.feature.to(torch.float32).contiguous()
            logger.info("[neuron] Qwen3-VL video request: grid %s, offsets %s, sha256 of the fp32 patches %s", grid,
                        list(item.offsets or []), hashlib.sha256(feature.numpy().tobytes()).hexdigest())


def register() -> None:
    """SGLang's preprocess_video passes a DecodedVideo through (all its frames, its metadata)."""
    from sglang.srt.multimodal.processors import qwen_vl

    original = qwen_vl.preprocess_video
    if getattr(original, "_neuron_video", False):
        return

    async def preprocess_video(vr, *args, **kwargs):
        if isinstance(vr, DecodedVideo):
            return vr.frames, vr.metadata
        return await original(vr, *args, **kwargs)

    preprocess_video._neuron_video = True
    qwen_vl.preprocess_video = preprocess_video
