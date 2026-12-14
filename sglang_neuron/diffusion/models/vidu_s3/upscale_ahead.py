# SPDX-License-Identifier: Apache-2.0
"""``VIDU_UPSCALE_AHEAD=1``: run the refiner's latent upscaler for every window up front, split across the ranks.

Each refiner call upscales its window, ``cat(previous LR frame, this window's LR frames)``, in FP32 on every rank:
~14 ms a window on one NeuronCore (FP32 matmuls run at a quarter of the BF16 rate), the same work on all 32 ranks.
Its input is the backbone's LR latents only, so it does not wait on the refine loop: before the loop each rank
upscales every ``world``-th window (one batched call per window shape), one all-gather gives every rank all of them,
and the refiner call takes its window's result instead of running the upscaler.
"""

from __future__ import annotations

import os

import torch

_STAGES = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3"
_installed = False
_STATS = {"hit": 0, "miss": 0}


def enabled() -> bool:
    return os.environ.get("VIDU_UPSCALE_AHEAD", "1") == "1"


def upscaled(model, window: torch.Tensor, start: int) -> torch.Tensor:
    ready = getattr(model, "_vidu_upscaled", None)
    if ready is not None:
        state = ready.pop(start, None)
        if state is not None and state.shape[2:] == (window.shape[2], 2 * window.shape[3], 2 * window.shape[4]):
            _STATS["hit"] += 1
            return state
    _STATS["miss"] += 1
    return model.upscaler(window)


def precompute(model, windows) -> None:
    """Fill ``model._vidu_upscaled`` (latent start -> upscaled window) for the refine loop over ``windows``."""
    import torch.distributed as dist

    import time

    model._vidu_upscaled = None
    if os.environ.get("VIDU_UPSCALE_AHEAD_DEBUG") == "1":
        print(f"[upscale_ahead] previous request hit/miss {_STATS}", flush=True)
    _STATS.update(hit=0, miss=0)
    t0 = time.perf_counter()
    if not isinstance(windows, (list, tuple)) or len(windows) < 2 or not dist.is_initialized():
        return
    rank, world = dist.get_rank(), dist.get_world_size()
    inputs, starts, start, previous = [], [], 0, None
    for lr in windows:
        lr = lr.to(model.device, torch.float32)
        inputs.append(lr if previous is None else torch.cat((previous, lr), dim=2))
        starts.append(start)
        previous = lr[:, :, -1:]
        start += lr.size(2)
    ready = {}
    # One gather per window shape (the first window is one frame shorter).
    groups: dict[tuple, list[int]] = {}
    for i, x in enumerate(inputs):
        groups.setdefault(tuple(x.shape), []).append(i)
    with torch.autocast(model.device.type, enabled=False):
        for shape, idx in groups.items():
            per_rank = -(-len(idx) // world)
            mine = idx[rank::world]
            batch = torch.cat([inputs[i] for i in mine]) if mine else inputs[idx[0]][:0]
            out = model.upscaler(batch) if mine else None
            if out is None or out.shape[0] < per_rank:
                pad_shape = (per_rank - (0 if out is None else out.shape[0]), shape[1], shape[2], 2 * shape[3],
                             2 * shape[4])
                pad = torch.zeros(pad_shape, device=model.device, dtype=torch.float32)
                out = pad if out is None else torch.cat((out, pad))
            gathered = torch.empty((world * per_rank, *out.shape[1:]), device=out.device, dtype=out.dtype)
            dist.all_gather_into_tensor(gathered, out.contiguous())
            for r in range(world):
                for k, i in enumerate(idx[r::world]):
                    ready[starts[i]] = gathered[r * per_rank + k : r * per_rank + k + 1]
    model._vidu_upscaled = ready
    if os.environ.get("VIDU_UPSCALE_AHEAD_DEBUG") == "1":
        print(f"[upscale_ahead] {len(ready)} windows queued in {1e3 * (time.perf_counter() - t0):.0f} ms", flush=True)


def install() -> None:
    """Wrap the refine stage's forward (the refiner call's substitution is in patches._install_refiner_host_noise)."""
    global _installed
    if _installed or not enabled():
        return
    import functools
    import importlib

    stages = importlib.import_module(_STAGES)
    stage = stages.ViduS3RefineDecodeStage
    forward = stage.forward

    @functools.wraps(forward)
    def ahead_forward(self, batch, server_args):
        # (as upstream: only an Avatar request with a session is a live one)
        if getattr(batch, "session", None) is None or not self.avatar:
            with torch.inference_mode():
                precompute(self.model, batch.extra.get("windows"))
        try:
            return forward(self, batch, server_args)
        finally:
            self.model._vidu_upscaled = None

    stage.forward = ahead_forward
    _installed = True
