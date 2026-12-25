# SPDX-License-Identifier: Apache-2.0
"""Muse-Glimmer image and video input, tokenizer side: each input resized to a fixed shape (one compiled vision graph
per shape), then patched by the transformers MuseGlimmerProcessor, whose prompt blocks replace the chat template's
placeholders. The shapes and the frame pick are the vLLM Neuron port's (contrib/models/muse_glimmer/src/shapes.py and
processing.py), so both stacks see the same pixels and the same prompt:

  image 448x448 (square)    -> grid [1, 32, 32] -> 1024 patches -> 256 embeddings
  image 644x476 (landscape) -> grid [1, 34, 46] -> 1564 patches -> 391 embeddings
  image 476x672 (portrait)  -> grid [1, 48, 34] -> 1632 patches -> 408 embeddings
  video: 8 of the decoded frames (np.linspace(0, n - 1, 8).round()), each resized to 480x368; the processor resizes
         them to 364x280 -> grid [4, 20, 26] -> 2080 patches -> 520 embeddings, with the real fps and frame indices
         for its "Time: x.xs" stamps (one a pair of frames)

An image goes to the shape whose aspect ratio is closest to its own. MUSE_GLIMMER_IMAGE_SHAPES (e.g. "644x476") narrows
the served image shapes; the vision graphs compile one per served shape (vision.py)."""

import math
import os

import numpy as np

PATCH = 14
MERGE = 2
IMAGE_SHAPES = ((448, 448), (644, 476), (476, 672))  # (width, height)
VIDEO_FRAMES, VIDEO_W, VIDEO_H = 8, 480, 368
VIDEO_GRID = (4, 20, 26)
IMAGE_SHAPES_ENV = "MUSE_GLIMMER_IMAGE_SHAPES"


def image_grid(width: int, height: int) -> tuple:
    return (1, height // PATCH, width // PATCH)


def tokens(grid) -> int:
    return grid[0] * grid[1] * grid[2] // MERGE ** 2


def served_image_shapes() -> tuple:
    raw = os.environ.get(IMAGE_SHAPES_ENV, "").strip()
    if not raw:
        return IMAGE_SHAPES
    shapes = []
    for part in raw.split(","):
        w, h = (int(x) for x in part.lower().split("x"))
        if (w, h) not in IMAGE_SHAPES:
            raise ValueError(f"{IMAGE_SHAPES_ENV}={raw!r}: {w}x{h} is not one of {IMAGE_SHAPES}")
        shapes.append((w, h))
    return tuple(shapes)


def served_grids() -> dict:
    """Every grid the vision graphs serve, by patch count (each has its own)."""
    grids = [image_grid(w, h) for w, h in served_image_shapes()] + [VIDEO_GRID]
    out = {g[0] * g[1] * g[2]: g for g in grids}
    assert len(out) == len(grids), "every vision shape needs its own patch count"
    return out


def max_tokens() -> int:
    return max(tokens(g) for g in served_grids().values())


def pick_image_shape(width: int, height: int) -> tuple:
    r = math.log(width / height)
    return min(served_image_shapes(), key=lambda s: abs(math.log(s[0] / s[1]) - r))


def media_bytes(src) -> bytes:
    """The bytes of an image or video given as a data URL, an http(s) URL, a file path, or bytes."""
    url = getattr(src, "url", None)
    if url is not None:
        src = url
    if isinstance(src, dict):
        src = src.get("url") or src.get("data")
    if isinstance(src, (bytes, bytearray, memoryview)):
        return bytes(src)
    if not isinstance(src, str):
        raise ValueError(f"Muse-Glimmer media of type {type(src).__name__} is not served")
    if src.startswith("data:"):
        import base64

        return base64.b64decode(src.split(",", 1)[1])
    if src.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(src, timeout=60) as r:
            return r.read()
    with open(src, "rb") as f:
        return f.read()


def decode_image(src):
    import io

    from PIL import Image

    if hasattr(src, "convert") and hasattr(src, "size"):
        return src.convert("RGB")
    return Image.open(io.BytesIO(media_bytes(src))).convert("RGB")


def decode_video(src):
    """(frames [n, h, w, 3] uint8, fps) of every decoded frame."""
    import io

    import av

    with av.open(io.BytesIO(media_bytes(src))) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0) or None
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    if not frames:
        raise ValueError("a video without decodable frames")
    if not fps:
        raise ValueError("Muse-Glimmer video needs its fps for the frame timestamps")
    return np.stack(frames), fps


def image_block(processor, image):
    """(prompt block ids, pixel_values [patches, 1176] fp32, grid) of one image."""
    from PIL import Image

    img = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    img = img.convert("RGB")
    out = processor(text=processor.image_token, images=[img.resize(pick_image_shape(*img.size))],
                    add_special_tokens=False, return_tensors="pt")
    grid = tuple(int(x) for x in out["image_grid_thw"].reshape(-1).tolist())
    return out["input_ids"][0].tolist(), out["pixel_values"], grid


def video_block(processor, frames, fps: float):
    """(prompt block ids, pixel_values_videos [patches, 1176] fp32, grid) of one video's decoded frames."""
    from PIL import Image
    from transformers.video_utils import VideoMetadata

    frames = np.asarray(frames)
    n = len(frames)
    pick = np.linspace(0, n - 1, VIDEO_FRAMES).round().astype(int).tolist()
    sel = np.stack([np.asarray(Image.fromarray(frames[i]).convert("RGB").resize((VIDEO_W, VIDEO_H))) for i in pick])
    md = VideoMetadata(total_num_frames=n, fps=float(fps), frames_indices=pick, width=VIDEO_W, height=VIDEO_H)
    out = processor(text=processor.video_token, videos=[sel], video_metadata=[md], do_sample_frames=False,
                    add_special_tokens=False, return_tensors="pt")
    grid = tuple(int(x) for x in out["video_grid_thw"].reshape(-1).tolist())
    if grid != VIDEO_GRID:
        raise ValueError(f"a video of grid {grid}: the vision graph serves {VIDEO_GRID}")
    return out["input_ids"][0].tolist(), out["pixel_values_videos"], grid


def runs(ids, token_id: int) -> list:
    """Inclusive (start, end) runs of ``token_id`` in ``ids``."""
    out, start = [], None
    for i, t in enumerate(ids):
        if t == token_id and start is None:
            start = i
        elif t != token_id and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(ids) - 1))
    return out


def expand_prompt(prompt_ids, image_token_id, video_token_id, image_blocks, video_blocks):
    """The prompt with each image / video placeholder replaced by its block, and each block's (modality, item index,
    placeholder runs in the expanded prompt). The template writes one placeholder token per item."""
    out, spans = [], []
    i_img = i_vid = 0
    for t in prompt_ids:
        if t == image_token_id:
            if i_img >= len(image_blocks):
                raise ValueError(f"the prompt has more image placeholders than the {len(image_blocks)} images sent")
            block, tid, kind, idx = image_blocks[i_img], image_token_id, "image", i_img
            i_img += 1
        elif t == video_token_id:
            if i_vid >= len(video_blocks):
                raise ValueError(f"the prompt has more video placeholders than the {len(video_blocks)} videos sent")
            block, tid, kind, idx = video_blocks[i_vid], video_token_id, "video", i_vid
            i_vid += 1
        else:
            out.append(t)
            continue
        base = len(out)
        out.extend(block)
        spans.append((kind, idx, [(base + a, base + b) for a, b in runs(block, tid)]))
    if i_img != len(image_blocks) or i_vid != len(video_blocks):
        raise ValueError(f"{len(image_blocks)} images and {len(video_blocks)} videos sent for {i_img} image and "
                         f"{i_vid} video placeholders in the prompt")
    return out, spans
