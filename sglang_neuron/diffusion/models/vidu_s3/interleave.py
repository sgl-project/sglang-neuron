# SPDX-License-Identifier: Apache-2.0
"""``VIDU_INTERLEAVE=1``: run Mini Editing's backbone chunk by chunk inside the refine loop, one chunk ahead.

Upstream runs the backbone over every chunk, then refines and decodes every window. On Neuron each backbone step
graph pays ~8-11 ms of ``nrt_model_submit`` on the host before it runs, with the cores idle, and the refine loop's
host work between its graphs idles them too. With the backbone's next chunk submitted while a window's refiner,
decoder and encoder graphs are still queued, each side's host time hides behind the other's device time.

That only works while nothing drains the device queue between the two, and torch-neuronx drains it on every
host<->device copy. So the chunks' initial noise and source slices and the refiner's per-frame noise are made on
the host up front, exactly as the upstream code draws them, and uploaded once; the refine loop keeps its replay
latents on the device instead of copying each to the host.
"""

from __future__ import annotations

import functools
import hashlib
import os
import threading
from dataclasses import replace

import torch

_STAGES = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3"
_MINI = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini"
_REFINER = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner"
_installed = False
#: Refiner noise seed -> the frame's noise on the device, for the request being refined.
_REFINER_NOISE: dict[int, torch.Tensor] = {}


def enabled() -> bool:
    return os.environ.get("VIDU_INTERLEAVE", "0") == "1"


def preupload_enabled() -> bool:
    """``VIDU_PREUPLOAD`` (default 1; without ``VIDU_INTERLEAVE``): only the single uploads -- every chunk's source slice and
    initial noise and every refiner frame's noise up front -- with the backbone and the refine loop run as upstream
    does. Each per-chunk host->device copy drains the queue, so the next step graph's ~11 ms submit ran with the
    cores idle; with nothing to copy it is submitted while the previous step still runs."""
    return not enabled() and os.environ.get("VIDU_PREUPLOAD", "1") == "1"


def refiner_noise_enabled() -> bool:
    return enabled() or preupload_enabled()


#: Realtime Avatar: the next chunk's refiner noise, drawn on the host while this chunk refines (``refiner_noise``'s
#: ``frame``), for the next backbone stage to upload (``upload_next_refiner_noise``).
_NEXT_NOISE: dict[int, torch.Tensor] = {}


def refiner_noise(noise_seed: int, host_noise: torch.Tensor, device, frame=None) -> torch.Tensor:
    """The frame's noise: the device copy uploaded ahead, else ``host_noise`` uploaded now.

    ``frame`` (realtime Avatar): ``(seed, first, offset, count)``, the window refining frames ``first ..
    first + count - 1`` of the session and this one at ``offset``. At the window's last frame the next window's
    noises (the ``count`` frames after it, the steady chunk) are drawn on the host as the refiner draws them, for the
    next chunk's backbone stage to upload next to its own uploads (``upload_next_refiner_noise``): those wait for the
    previous chunk anyway, while one here, behind the backbone's graphs, waits for all of them and leaves the cores
    idle until the refiner's first graph is submitted. A frame not drawn ahead (the first chunks) is uploaded here."""
    noise = _REFINER_NOISE.get(noise_seed)
    if noise is None or noise.shape != host_noise.shape:
        noise = host_noise.to(device)
    if frame is not None and os.environ.get("VIDU_RT_REFINER_NOISE_AHEAD", "1") == "1":
        seed, first, offset, count = frame
        if offset == count - 1:
            _NEXT_NOISE.clear()
            for f in range(first + count, first + 2 * count):
                key = _refiner_seed(seed, f)
                generator = torch.Generator(device="cpu").manual_seed(key)
                _NEXT_NOISE[key] = torch.randn(host_noise.shape, generator=generator, dtype=host_noise.dtype)
    return noise


def upload_next_refiner_noise(device) -> None:
    """The noises ``refiner_noise`` drew ahead, onto ``device`` (the session's previous ones dropped)."""
    if not _NEXT_NOISE:
        return
    _REFINER_NOISE.clear()
    for key, noise in _NEXT_NOISE.items():
        _REFINER_NOISE[key] = noise.to(device)
    _NEXT_NOISE.clear()


#: Realtime Avatar: a chunk's reply (``Scheduler.return_result``: the frames' spill, pickle and send, 30-40 ms holding
#: the GIL) is ready when the cores finish the chunk, which is when the next chunk's backbone stage, waiting on the
#: same cores for its upload, goes on to submit its blocks; the two threads then share the GIL, the submission
#: stalls ~26 ms with the cores idle. VIDU_RT_REPLY_AFTER_SUBMIT (default on): the reply waits (at most
#: _REPLY_WAIT_S, for a session's last chunk) until the next chunk has _REPLY_AFTER_BLOCKS blocks queued.
_REPLY_AFTER_SUBMIT = os.environ.get("VIDU_RT_REPLY_AFTER_SUBMIT", "1") == "1"
_REPLY_AFTER_BLOCKS = 16
_REPLY_WAIT_S = 0.1
_submitted = threading.Event()
_submitted.set()
_blocks = [0]


def chunk_submitting() -> None:
    """The backbone stage of a realtime chunk starts: hold replies until its blocks are queued."""
    if _REPLY_AFTER_SUBMIT:
        _blocks[0] = 0
        _submitted.clear()


def block_submitted() -> None:
    if not _submitted.is_set():
        _blocks[0] += 1
        if _blocks[0] >= _REPLY_AFTER_BLOCKS:
            _submitted.set()


def wait_submitted() -> None:
    """In the reply's thread: until the chunk in submission has its first blocks queued (or _REPLY_WAIT_S)."""
    _submitted.wait(_REPLY_WAIT_S)


def _refiner_seed(seed: int, frame: int) -> int:
    key = f"astra-windowed-refiner-v1:{seed}:{frame}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63


def _publish_refiner_noise(seed: int, hr: torch.Tensor) -> None:
    """Each frame's refiner noise as its own device tensor (one device copy each, at the request's start).

    A view ``hr[f]`` of the one upload reaches each window's eager ``0.5 * frame + 0.5 * noise`` as the whole
    stacked buffer (100 MB at Editing's 128 chunks): 0.34 ms a frame, three a window."""
    copy = os.environ.get("VIDU_REFINER_NOISE_SPLIT", "1") == "1"
    for f in range(hr.shape[0]):
        _REFINER_NOISE[_refiner_seed(seed, f)] = hr[f].clone() if copy else hr[f]


class Uploads:
    """The request's single uploads (as ``LazyWindows`` makes them) for the upstream backbone loop."""

    def __init__(self, model, batch, chunks: int, seed: int):
        self.batch = batch
        source = batch.latents  # [1, C, T, h, w]
        channels, frames, height, width = source.shape[1:]
        device = model.device
        self.source = source[0].permute(1, 2, 3, 0).reshape(frames, height * width, channels).to(device, model.dtype)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.noise = torch.stack([torch.randn((height * width, channels), generator=generator, dtype=torch.float32)
                                  for _ in range(chunks)]).to(device)
        _REFINER_NOISE.clear()
        hr = torch.stack([torch.randn((channels, 2 * height, 2 * width),
                                      generator=torch.Generator(device="cpu").manual_seed(_refiner_seed(seed, f)),
                                      dtype=torch.float32) for f in range(chunks)]).to(device)
        _publish_refiner_noise(seed, hr)


def _patch_backbone_uploads(mini) -> None:
    from sglang_neuron.sglang_patches import source_guard

    mini._vidu_source_slice, mini._vidu_chunk_noise = _source_slice, _chunk_noise
    cls = mini.ViduS3DenseBackbone
    cls.infer_editing = source_guard.with_substitutions(cls.infer_editing, [
        ("source = source[0, :, index].flatten(1).T.to(self.device, self.dtype)",
         "source = _vidu_source_slice(self, source, index)"),
        ("video = torch.randn(", "video = _vidu_chunk_noise(self, chunk, torch.randn("),
        (").to(self.device)\n    video, current = self.editing_denoise(",
         ")).to(self.device)\n    video, current = self.editing_denoise("),
    ])


def install_preupload() -> None:
    global _installed
    if _installed or not preupload_enabled():
        return
    import importlib

    stages = importlib.import_module(_STAGES)
    mini = importlib.import_module(_MINI)
    _patch_backbone_uploads(mini)
    backbone = stages.ViduS3BackboneStage
    forward = backbone.forward

    @functools.wraps(forward)
    def uploading_forward(self, batch, server_args):
        if self.avatar or batch.latents.device.type == "cpu" or batch.extra.get("avatar_reference_changes"):
            return forward(self, batch, server_args)
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        model = self.model
        model._vidu_lazy = Uploads(model, batch, batch.latents.size(2), seed)
        try:
            return forward(self, batch, server_args)
        finally:
            model._vidu_lazy = None

    backbone.forward = uploading_forward
    _installed = True


#: Chunks of Avatar backbone noise drawn and uploaded at once (``_avatar_noise``).
_AVATAR_NOISE_AHEAD = 32


def _avatar_noise(model, generator, tokens: int, channels: int) -> torch.Tensor:
    """The Avatar chunk's initial noise as ``infer`` draws it (``torch.randn`` from the request's generator, then BF16 on
    the device), from batches of ``_AVATAR_NOISE_AHEAD`` chunks drawn in order and uploaded together. The generator
    draws nothing else, so the k-th chunk gets the same numbers; each per-chunk upload drained the device queue, so the
    chunk's 27 graph launches started with the cores idle."""
    state = model.__dict__.get("_vidu_avatar_noise")
    if state is not None and state["generator"] is generator:
        if state["shape"] != (tokens, channels):
            raise RuntimeError("Avatar noise shape changed within a session")
        if state["next"] < len(state["noise"]):
            state["next"] += 1
            return state["noise"][state["next"] - 1]
    host = torch.stack([torch.randn((tokens, channels), generator=generator, device="cpu", dtype=torch.float32)
                        for _ in range(_AVATAR_NOISE_AHEAD)])
    uploaded = host.to(model.device, model.dtype)
    # each chunk its own tensor: an eager op on a view passes the whole stacked buffer
    noise = [uploaded[i].clone() for i in range(_AVATAR_NOISE_AHEAD)]
    model.__dict__["_vidu_avatar_noise"] = {"generator": generator, "shape": (tokens, channels), "noise": noise,
                                            "next": 1}
    return noise[0]


def _avatar_reference_ids(model, ref_grids) -> torch.Tensor:
    """``infer``'s reference token ids for these reference grids, uploaded once."""
    import math

    cache = model.__dict__.setdefault("_vidu_reference_ids", {})
    key = tuple(ref_grids)
    if key not in cache:
        cache[key] = torch.tensor([index for index, shape in enumerate(ref_grids, 1) for _ in range(math.prod(shape))],
                                  device=model.device, dtype=torch.long)
    return cache[key]


def install_avatar_preupload() -> None:
    """The Avatar backbone ``infer``, rebuilt once with: ``VIDU_AVATAR_PREUPLOAD`` (default 1), the per-chunk uploads --
    the chunk's noise and the reference ids -- made ahead (see ``_avatar_noise``); and
    ``whole_step.avatar_prepare_all``, the chunk's condition prefill as one graph."""
    import importlib

    from sglang_neuron.diffusion.models.vidu_s3 import whole_step
    from sglang_neuron.sglang_patches import source_guard

    mini = importlib.import_module(_MINI)
    cls = mini.ViduS3DenseBackbone
    if getattr(cls.infer, "_vidu_avatar_preupload", False):
        return
    mini._vidu_avatar_noise, mini._vidu_avatar_reference_ids = _avatar_noise, _avatar_reference_ids
    mini._vidu_prepare_all = whole_step.avatar_prepare_all
    substitutions = [
        ("conditions, new_audio = [], []\n    for i, block in enumerate(self.vidu_blocks):",
         "_vidu_ready = _vidu_prepare_all(self, cache, caption_tokens, audio_tokens, reference_tokens, audio_rope, "
         "audio_history_rope, ref_rope, reference_ids, caption_counts)\n"
         "    conditions, new_audio = _vidu_ready or ([], [])\n"
         "    for i, block in (() if _vidu_ready else enumerate(self.vidu_blocks)):"),
    ]
    if os.environ.get("VIDU_AVATAR_PREUPLOAD", "1") == "1":
        substitutions += [
            ("reference_ids = torch.tensor(",
             "reference_ids = _vidu_avatar_reference_ids(self, ref_grids) if True else torch.tensor("),
            # (the dedented source: the call's arguments 12 spaces in)
            ("video = torch.randn(\n            (frames * height * width, channels),",
             "video = _vidu_avatar_noise(self, generator, frames * height * width, channels) if True else torch.randn(\n"
             "            (frames * height * width, channels),"),
        ]
    rebuilt = source_guard.with_substitutions(inspect_unwrap(cls.infer), substitutions,
                                              decorators=("@torch.inference_mode()\n", '@torch.autocast("cuda", enabled=False)\n'))
    infer = torch.inference_mode()(torch.autocast("cuda", enabled=False)(rebuilt))
    infer._vidu_avatar_preupload = True
    cls.infer = infer


def inspect_unwrap(fn):
    import inspect

    return inspect.unwrap(fn)


class LazyWindows:
    """The backbone's per-chunk LR latents, each made when the refine loop first needs it or prefetches it."""

    def __init__(self, stage, batch, request, chunks: int, prompt_index: int):
        self.stage, self.batch, self.request = stage, batch, request
        self.chunks, self.prompt_index = chunks, prompt_index
        self.done: list[torch.Tensor] = []
        model = stage.model
        source = batch.latents  # [1, C, T, h, w]
        channels, frames, height, width = source.shape[1:]
        device = model.device
        # One upload each: every chunk's source slice and initial noise, as infer_editing draws them.
        self.source = source[0].permute(1, 2, 3, 0).reshape(frames, height * width, channels).to(device, model.dtype)
        generator = torch.Generator(device="cpu").manual_seed(request.seed)
        noise = torch.stack([torch.randn((height * width, channels), generator=generator, dtype=torch.float32)
                             for _ in range(chunks)])
        self.noise = noise.to(device)
        _REFINER_NOISE.clear()
        hr = torch.stack([torch.randn((channels, 2 * height, 2 * width),
                                      generator=torch.Generator(device="cpu").manual_seed(_refiner_seed(request.seed, f)),
                                      dtype=torch.float32) for f in range(chunks)]).to(device)
        _publish_refiner_noise(request.seed, hr)
        model._vidu_lazy = self

    def __len__(self) -> int:
        return self.chunks

    def __getitem__(self, index: int) -> torch.Tensor:
        if index < 0:
            index += self.chunks
        while len(self.done) <= index:
            self._next()
        return self.done[index]

    def __iter__(self):
        for index in range(self.chunks):
            yield self[index]

    def prefetch(self) -> None:
        if len(self.done) < self.chunks:
            self._next()

    def _next(self) -> None:
        stage, batch, model = self.stage, self.batch, self.stage.model
        i = len(self.done)
        idx = self.prompt_index
        r = replace(self.request, mode="decode" if i else "prefill", prompt=batch.prompt_embeds[idx],
                    prompt_mask=batch.prompt_attention_mask[idx])
        if i == 0:
            model.reset()
        from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context

        with stage.use_declared_component(component_name="transformer", module=model):
            with set_forward_context(i, None, batch, quality=batch.quality):
                self.done.append(model.infer(r, on_step=lambda: stage.check_cancelled(batch)))
        if len(self.done) == self.chunks:
            model._vidu_lazy = None
            model.reset()


def _source_slice(model, source, index):
    lazy = getattr(model, "_vidu_lazy", None)
    if lazy is not None and source is lazy.batch.latents:
        return lazy.source[index]
    return source[0, :, index].flatten(1).T.to(model.device, model.dtype)


def _chunk_noise(model, chunk, host_noise):
    lazy = getattr(model, "_vidu_lazy", None)
    if lazy is not None and chunk < lazy.noise.shape[0] and lazy.noise[chunk].shape == host_noise.shape:
        return lazy.noise[chunk]
    return host_noise


def _prefetch(windows) -> None:
    if isinstance(windows, LazyWindows):
        windows.prefetch()


def install() -> None:
    global _installed
    if _installed or not enabled():
        return
    import importlib

    from sglang_neuron.sglang_patches import source_guard

    stages = importlib.import_module(_STAGES)
    mini = importlib.import_module(_MINI)

    # Backbone: the chunk's source slice and noise from the request's single uploads.
    _patch_backbone_uploads(mini)

    # Refine loop: prefetch the next chunk after a window's graphs are queued; keep replay latents on the device.
    stages._vidu_prefetch = _prefetch
    refine = stages.ViduS3RefineDecodeStage
    refine.forward = source_guard.with_substitutions(refine.forward, [
        ("reference = self.vae.encode(frames[:, :, -1:], image=True)",
         "reference = self.vae.encode(frames[:, :, -1:], image=True); _vidu_prefetch(windows)"),
        ("replay_latents.append(z.cpu())", "replay_latents.append(z)"),
    ])

    backbone = stages.ViduS3BackboneStage
    forward = backbone.forward

    @functools.wraps(forward)
    def lazy_forward(self, batch, server_args):
        if self.avatar or batch.latents.device.type == "cpu":
            return forward(self, batch, server_args)
        intervals = batch.extra["caption_intervals"]
        idx = 0
        while idx + 1 < len(intervals) and intervals[idx + 1][0] <= 0:
            idx += 1
        if not intervals[idx][0] <= 0 < intervals[idx][1] or batch.extra.get("avatar_reference_changes"):
            return forward(self, batch, server_args)
        self._set_quality(batch.quality)
        extra = batch.extra
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        extra.pop("avatar_reference_changes", None)
        extra.pop("avatar_reference_latents", None)
        req = stages.ViduS3EditingBackboneRequest(
            source_latent=batch.latents,
            reference_latents=tuple(extra.pop("reference_latents")) or (batch.latents[:, :, :1],),
            seed=seed,
        )
        extra["windows"] = LazyWindows(self, batch, req, batch.latents.size(2), idx)
        return batch

    backbone.forward = lazy_forward
    _installed = True
