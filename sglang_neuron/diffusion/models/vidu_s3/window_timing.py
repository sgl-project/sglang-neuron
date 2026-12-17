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


def timed_call(name, fn):
    """``fn`` waited for before and after each call, its time summed under ``name`` (any arguments)."""

    @functools.wraps(fn)
    def call(*args, **kwargs):
        _sync()
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        t1 = time.perf_counter()
        _sync()
        s = _SUMS.setdefault(name, [0, 0.0, 0.0])
        s[0] += 1
        s[1] += t1 - t0
        s[2] += time.perf_counter() - t0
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
    # Each sharded VAE graph call (one latent frame of the decoder, or the encoder), by graph and first-chunk flag.
    from sglang.multimodal_gen.runtime.models.vaes import wanvae
    from sglang_neuron.diffusion.models.vidu_s3 import vae_shard

    use = vae_shard._Sharded.use

    def timed_use(self, ctx):
        out = use(self, ctx)
        graph = self.module.forward

        def call(*args, **kwargs):
            first = wanvae.first_chunk.get() if hasattr(wanvae.first_chunk, "get") else None
            name = f"{type(self.module).__name__}:first={first}"
            _sync()
            t0 = time.perf_counter()
            result = graph(*args, **kwargs)
            t1 = time.perf_counter()
            _sync()
            s = _SUMS.setdefault(name, [0, 0.0, 0.0])
            s[0] += 1
            s[1] += t1 - t0
            s[2] += time.perf_counter() - t0
            return result

        self.module.forward = call
        return out

    vae_shard._Sharded.use = timed_use
    stages = importlib.import_module(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3")
    cls = stages.ViduS3RefineDecodeStage
    forward = cls.forward

    late = []

    @functools.wraps(forward)
    def timed_forward(self, batch, server_args):
        if not late:
            # After graphs.install (which runs after the patches): the refiner's upscaler and transformer, timed apart.
            from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import refiner

            late.append(True)
            refiner.LatentUpscaler.forward = _timed("upscaler", refiner.LatentUpscaler.forward)
            refiner.ViduS3DenseRefiner.forward_with_positions = _timed(
                "refiner_dit", refiner.ViduS3DenseRefiner.forward_with_positions)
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
