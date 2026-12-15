# SPDX-License-Identifier: Apache-2.0
"""The Editing source video decoded once per host, and resized by every rank in parallel.

SGLang's ``ViduS3MediaStage`` is replicated: each rank decodes the source with FFmpeg and resizes every frame on the
host (``vidu_s3_media._video``). That is cheap at four GPU workers, but 32 NeuronCore workers each get 6 host threads
(SGLang's per-worker budget) and decode the same file at once: 15.6 s for the 720-frame Editing example, whose FFmpeg
decode alone takes 1.7 s.

Here the first rank decodes the RGB bytes into a ``/dev/shm`` file, every rank resizes its share of the frames
(whole groups of eight, as upstream does) into a second, and every rank maps the result. Each frame is resized by
the same call on the same bytes as upstream's, so the pixels are the same, bit for bit. A GPU resize (``device``)
and a world spread over several hosts keep upstream's path.
"""

from __future__ import annotations

import itertools
import os
import socket

import torch
import torch.distributed as dist

_MEDIA_MODULE = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media"
_STAGES_MODULE = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3"
#: vidu_s3_media._video at fba287ba.
UPSTREAM_MD5 = "f51e99ecc3b4cef73484f0a3efa3635c"
_GROUP_FRAMES = 8
_counter = itertools.count()
_single_host: bool | None = None


def _world():
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_world_group, world_group_is_initialized

    return get_world_group() if world_group_is_initialized() else None


def _on_one_host(world) -> bool:
    global _single_host
    if _single_host is None:
        hosts = [None] * world.world_size
        dist.all_gather_object(hosts, socket.gethostname(), group=world.cpu_group)
        _single_host = len(set(hosts)) == 1
    return _single_host


def _mapped(path: str, shape, dtype, shared: bool) -> torch.Tensor:
    """The file as a tensor: shared, writes reach the file; private, copy-on-write."""
    count = 1
    for n in shape:
        count *= n
    return torch.from_file(path, shared=shared, size=count, dtype=dtype).view(shape)


def _reserve(path: str, nbytes: int) -> None:
    """Create ``path`` as a sparse ``nbytes`` file, first checking its filesystem has the room: a write through the
    mapping past a full ``/dev/shm`` is a SIGBUS, not an exception any rank could report."""
    stat = os.statvfs(os.path.dirname(path))
    free = stat.f_bavail * stat.f_frsize
    if free < nbytes:
        raise OSError(f"{os.path.dirname(path)} has {free / 2**30:.1f} GiB free, the Editing source needs "
                      f"{nbytes / 2**30:.1f} GiB")
    with open(path, "wb") as out:
        out.truncate(nbytes)


def _broadcast(world, value):
    box = [value]
    dist.broadcast_object_list(box, src=world.ranks[0], group=world.cpu_group)
    return box[0]


def _split_video(media, world, path, size, limit, source_size):
    """Every rank decodes the source itself but converts and resizes only its own groups of eight frames.

    FFmpeg's ``select`` keeps a rank's groups after the 24 fps resampling, so each frame is the same decoder output
    through the same RGB conversion as a full decode (checked frame by frame on the Editing example); only the
    rank's frames are converted, piped and resized, as they arrive. The decode itself (0.8 s) runs on every rank at
    once instead of rank 0 decoding and writing all 2 GB of RGB to ``/dev/shm`` (2.4 s) before the resize (0.8 s)."""
    first = world.rank_in_group == 0
    width, height = size
    source_width, source_height = source_size
    frame_bytes = source_width * source_height * 3
    padded = max(9, limit)
    padded += (1 - padded) % 4
    out_shape = (1, 3, padded, height, width)
    base = None
    header = None
    try:
        if first:
            base = f"/dev/shm/sglang-neuron-vidu-{os.getpid()}-{next(_counter)}"
            try:
                _reserve(base + ".out", padded * 3 * height * width * 4)
                header = {"base": base}
            except BaseException as exc:
                header = {"error": f"{type(exc).__name__}: {exc}"}
                _broadcast(world, header)
                raise
        header = _broadcast(world, header)
        if "error" in header:
            raise RuntimeError(f"rank 0 failed to create the Editing source buffer: {header['error']}")
        rank, size_ = world.rank_in_group, world.world_size
        groups = list(range(rank, -(-limit // _GROUP_FRAMES), size_))
        expected = sum(min(_GROUP_FRAMES, limit - g * _GROUP_FRAMES) for g in groups)
        failed = 0
        pixels = None
        try:  # everything a rank can fail on from here is inside, so every rank reaches the all_reduce
            pixels = _mapped(header["base"] + ".out", out_shape, torch.float32, True)
            if groups:
                select = (f"fps=24:round=up,select=lt(n\\,{limit})*"
                          f"eq(mod(floor(n/{_GROUP_FRAMES})\\,{size_})\\,{rank})")
                output = ["-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24"]
                pending = b""
                got = 0
                for data in media._read_video(path, select, None, output, block_bytes=_GROUP_FRAMES * frame_bytes):
                    pending += data
                    while got < expected:
                        g = groups[got // _GROUP_FRAMES]
                        count = min(_GROUP_FRAMES, limit - g * _GROUP_FRAMES)
                        if len(pending) < count * frame_bytes:
                            break
                        rgb = torch.frombuffer(bytearray(pending[:count * frame_bytes]), dtype=torch.uint8).view(
                            count, source_height, source_width, 3)
                        pending = pending[count * frame_bytes:]
                        chunk = torch.nn.functional.interpolate(
                            rgb.permute(0, 3, 1, 2).float(),
                            size=(height, width), mode="bilinear", align_corners=False, antialias=True)
                        start = g * _GROUP_FRAMES
                        pixels[0, :, start:start + count] = chunk.div_(127.5).sub_(1).transpose(0, 1)
                        got += count
                if got != expected or pending:
                    failed = 1
        except BaseException:
            failed = 2
            raise
        finally:
            flag = torch.tensor([failed])
            dist.all_reduce(flag, group=world.cpu_group)
        if int(flag):
            raise ValueError(f"Editing source does not have {limit} frames at 24 fps (or a rank failed to decode it)")
        world.barrier()
        if first:
            pixels[:, :, limit:] = pixels[:, :, limit - 1:limit]
        del pixels
        world.barrier()
        return _mapped(header["base"] + ".out", out_shape, torch.float32, False), limit
    finally:
        if first and base is not None:
            if header is not None and "error" not in header:
                world.barrier()
            try:
                os.unlink(base + ".out")
            except FileNotFoundError:
                pass
        elif header is not None and "error" not in header:
            world.barrier()


def shared_video(path, size, limit, source_size=None, device=None):
    """``vidu_s3_media._video``, decoded once per host when every rank of the world is on it."""
    media = __import__(_MEDIA_MODULE, fromlist=["_video"])
    world = _world()
    if device is not None or world is None or world.world_size == 1 or not _on_one_host(world):
        return media._video(path, size, limit, source_size=source_size, device=device)
    if limit is not None and source_size is not None and os.environ.get("VIDU_MEDIA_SPLIT_DECODE", "1") == "1":
        return _split_video(media, world, path, size, limit, source_size)
    first = world.rank_in_group == 0
    base = f"/dev/shm/sglang-neuron-vidu-{os.getpid()}-{next(_counter)}" if first else None
    width, height = size
    header = None
    try:
        if first:
            try:
                if source_size is None:
                    source_width, source_height, _ = media._editing_source_metadata(path, limit)
                else:
                    source_width, source_height = source_size
                frame_bytes = source_width * source_height * 3
                block_frames = 8 * max(1, (4 << 20) // (8 * frame_bytes))
                with open(base + ".rgb", "wb") as raw:
                    count = 0
                    for data in media._read_video(path, "fps=24:round=up", limit, ["-f", "rawvideo", "-pix_fmt",
                                                                                   "rgb24"],
                                                  block_bytes=block_frames * frame_bytes):
                        if len(data) % frame_bytes:
                            raise ValueError("Incomplete RGB frame from Editing source")
                        raw.write(data)
                        count += len(data) // frame_bytes
                media._check_frames(count, limit)
                padded = max(9, count)
                padded += (1 - padded) % 4
                _reserve(base + ".out", padded * 3 * height * width * 4)  # sized before any rank maps it
                header = {"base": base, "frames": count, "source": [source_height, source_width]}
            except BaseException as exc:
                header = {"error": f"{type(exc).__name__}: {exc}"}
                _broadcast(world, header)
                raise
        header = _broadcast(world, header)
        if "error" in header:
            raise RuntimeError(f"rank 0 failed to decode the Editing source: {header['error']}")
        frames, (source_height, source_width), base = header["frames"], header["source"], header["base"]
        padded = max(9, frames)
        padded += (1 - padded) % 4
        out_shape = (1, 3, padded, height, width)
        groups = -(-frames // _GROUP_FRAMES)
        share = -(-groups // world.world_size)
        lo = min(frames, world.rank_in_group * share * _GROUP_FRAMES)
        hi = min(frames, lo + share * _GROUP_FRAMES)
        failed = 0
        try:  # (as in _split_video: every rank reaches the all_reduce)
            rgb = _mapped(base + ".rgb", (frames, source_height, source_width, 3), torch.uint8, False)
            pixels = _mapped(base + ".out", out_shape, torch.float32, True)
            for start in range(lo, hi, _GROUP_FRAMES):
                chunk = torch.nn.functional.interpolate(
                    rgb[start : start + _GROUP_FRAMES].permute(0, 3, 1, 2).float(),
                    size=(height, width), mode="bilinear", align_corners=False, antialias=True)
                pixels[0, :, start : start + len(chunk)] = chunk.div_(127.5).sub_(1).transpose(0, 1)
        except BaseException:
            failed = 1
            raise
        finally:
            flag = torch.tensor([failed])
            dist.all_reduce(flag, group=world.cpu_group)
        if int(flag):
            raise RuntimeError("a rank failed to resize its share of the Editing source")
        if first:
            pixels[:, :, frames:] = pixels[:, :, frames - 1 : frames]
        del rgb, pixels
        world.barrier()
        # Private: a later in-place op of one rank's stages must not reach the others'.
        return _mapped(base + ".out", out_shape, torch.float32, False), frames
    finally:
        if first and base is not None:
            # Every rank maps the output before the unlink; the mappings outlive it.
            if header is not None and "error" not in header:
                world.barrier()
            for suffix in (".rgb", ".out"):
                try:
                    os.unlink(base + suffix)
                except FileNotFoundError:
                    pass
        elif header is not None and "error" not in header:
            world.barrier()


def install() -> None:
    import importlib

    from sglang_neuron.sglang_patches import source_guard

    media = importlib.import_module(_MEDIA_MODULE)
    source_guard.check(media._video, UPSTREAM_MD5, f"{_MEDIA_MODULE}._video", __name__)
    importlib.import_module(_STAGES_MODULE)._video = shared_video
