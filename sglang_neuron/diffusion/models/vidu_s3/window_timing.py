# SPDX-License-Identifier: Apache-2.0
"""Debug (VIDU_WINDOW_SYNC=1): split a request's refine loop into refiner / VAE decode / VAE encode / the rest.

Each wrapped call waits for the device before and after itself (a one-element op read back waits for everything a
rank queued), so each part is its own host + device time and "rest" is what runs between them (the MP4 hand-off, the
loop). The waits serialize the window, which it already is: decode needs the refiner's latent, the next window's
refiner the re-encoded last frame. Rank 0 prints the sums per request (at each RefineDecode stage's end)."""

from __future__ import annotations

import functools
import os
import time

_SUMS: dict[str, list] = {}


def _sync():
    import torch

    torch.ones(1, device="neuron").add_(1).item()


def _timed(name, fn):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        if getattr(args[1] if len(args) > 1 else None, "device", None) is not None and args[1].device.type == "cpu":
            return fn(*args, **kwargs)
        _sync()
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        t1 = time.perf_counter()
        _sync()
        t2 = time.perf_counter()
        s = _SUMS.setdefault(name, [0, 0.0, 0.0])
        s[0] += 1
        s[1] += t1 - t0
        s[2] += t2 - t0
        return out

    return call


def install() -> None:
    if os.environ.get("VIDU_WINDOW_SYNC") != "1":
        return
    import importlib

    import torch.distributed as dist
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner import ViduS3DenseRefiner
    from sglang.multimodal_gen.runtime.models.vaes.vidu_s3 import ViduS3VideoCodec

    ViduS3DenseRefiner.infer = _timed("refiner", ViduS3DenseRefiner.infer)
    ViduS3VideoCodec.decode_chunk = _timed("decode", ViduS3VideoCodec.decode_chunk)
    ViduS3VideoCodec.encode = _timed("encode", ViduS3VideoCodec.encode)
    stages = importlib.import_module(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3")
    cls = stages.ViduS3RefineDecodeStage
    forward = cls.forward

    @functools.wraps(forward)
    def timed_forward(self, batch, server_args):
        _SUMS.clear()
        _sync()
        t0 = time.perf_counter()
        out = forward(self, batch, server_args)
        _sync()
        total = time.perf_counter() - t0
        if not dist.is_initialized() or dist.get_rank() == 0:
            parts = " ".join(f"{k}={v[2]:.2f}s(host {v[1]:.2f}s, n={v[0]}, {1e3 * v[2] / max(v[0], 1):.1f}ms)"
                             for k, v in _SUMS.items())
            rest = total - sum(v[2] for v in _SUMS.values())
            print(f"VIDU_WINDOW_SYNC total={total:.2f}s {parts} rest={rest:.2f}s", flush=True)
        return out

    cls.forward = timed_forward
