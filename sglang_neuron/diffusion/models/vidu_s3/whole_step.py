# SPDX-License-Identifier: Apache-2.0
"""Each steady-state Mini Editing backbone step as one Neuron graph, in place of 24 per-block graphs.

``graphs.install`` makes each block's ``forward_editing`` one graph shared by the 24 blocks, so a step is 24 graph
launches with eager glue between them. At an Editing chunk's 288 tokens (72 a rank over Ulysses 4, TP 8) a block is
~50 MB of weight reads and ~4 GFLOP a rank, a fraction of a millisecond, while a step takes 53 ms: the launches and
the host between them dominate.

Once the rolling window is full (``len(cache) == sink_chunks + window_chunks``) every chunk's step has the same
shapes, so the whole ``editing_step`` -- patch embedding, 24 blocks, gather, final layer -- compiles to one graph per
step of the chunk (the first collects the step's per-layer KV, the second reuses it and writes the chunk's KV). The
chunks before it keep the per-block graphs.
"""

from __future__ import annotations

import functools
import os

_installed = False
_DEBUG = os.environ.get("VIDU_STEP_DEBUG") == "1"
#: VIDU_WHOLE_STEP_ALL=1: also run the chunks before the rolling window fills as whole-step graphs, one per cache
#: length (a short request never fills it: the cookbook's 49-frame Avatar has 4 chunks against a window of 7 cached
#: chunks). Off: at the cookbook's 832x1248 Editing (1014 tokens a chunk) these graphs ran slower than the per-block
#: ones, 7.52 vs 6.89 s a request on 8 ranks, and every cache length is a compile.
_ALL = os.environ.get("VIDU_WHOLE_STEP_ALL", "0") == "1"


def _debug(message):
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(message, flush=True)


def _fresh(fn):
    """``fn`` with a code object of its own: each cache length's graph keeps its own Dynamo cache (one code object's
    recompiles past ``cache_size_limit`` would fall back to eager)."""
    import types

    copy = types.FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
    copy.__kwdefaults__, copy.__qualname__ = fn.__kwdefaults__, fn.__qualname__
    return copy


def _graph_for(self, attr, cache, fn):
    """The whole-step graph of ``fn`` (bound to ``self``) for this cache length, compiled on first use."""
    from sglang_neuron.diffusion.compile_backend import compile_graph
    from sglang_neuron.diffusion.models.vidu_s3.graphs import TRANSFORMER_COMPILER_ARGS

    graphs = self.__dict__.setdefault(attr, {})
    key = len(cache)
    graph = graphs.get(key)
    if graph is None:
        graph = graphs[key] = compile_graph(functools.partial(_fresh(fn) if graphs else fn, self),
                                            TRANSFORMER_COMPILER_ARGS)
    return graph


def install_backbone_without_ulysses() -> None:
    """``VIDU_BACKBONE_SP=0``: build the Mini backbone without its Ulysses group, so each TP group runs the whole
    sequence. A step's 288 tokens are little work either way; what it saves is the Ulysses all-to-alls between the
    TP all-reduces, every block, and the switches between the two kinds of group."""
    if os.environ.get("VIDU_BACKBONE_SP", "1") != "0":
        return
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import mini

    cls = mini.ViduS3DenseBackbone
    if getattr(cls, "_vidu_no_sp", False):
        return
    init = cls.__init__

    @functools.wraps(init)
    def __init__(self, *args, cp_group=None, **kwargs):
        init(self, *args, cp_group=None, **kwargs)

    cls.__init__ = __init__
    cls._vidu_no_sp = True


def install() -> None:
    global _installed
    if _installed or os.environ.get("VIDU_WHOLE_STEP", "1") != "1":
        return
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import mini

    from sglang_neuron.diffusion.compile_backend import compile_graph
    from sglang_neuron.diffusion.models.vidu_s3.graphs import TRANSFORMER_COMPILER_ARGS

    cls = mini.ViduS3DenseBackbone
    editing_step = cls.editing_step
    block_graph = mini.DenseBlock.forward_editing  # graphs.install's shared per-block graph
    block_eager = getattr(block_graph, "__wrapped__", None)
    if block_eager is None:
        raise RuntimeError("whole_step.install must run after graphs.install")

    def steady(self, cache) -> bool:
        return _ALL or len(cache) == self.sink_chunks + self.window_chunks

    def whole_step(self, video, source, step, pos, cache, *, cache_sink, write, source_cache, step_kv=None):
        if video.device.type == "cpu" or not steady(self, cache):
            if not _DEBUG or video.device.type == "cpu":
                return editing_step(self, video, source, step, pos, cache, cache_sink=cache_sink, write=write,
                                    source_cache=source_cache, step_kv=step_kv)
            import time
            video.reshape(-1)[:1].cpu()
            t0 = time.perf_counter()
            out = editing_step(self, video, source, step, pos, cache, cache_sink=cache_sink, write=write,
                               source_cache=source_cache, step_kv=step_kv)
            t1 = time.perf_counter()
            out[0].reshape(-1)[:1].cpu()
            _debug(f"STEPDBG blocks len={len(cache)} step={step} launch {1e3 * (t1 - t0):.1f} "
                   f"wait {1e3 * (time.perf_counter() - t1):.1f} ms")
            return out
        graph = _graph_for(self, "_vidu_whole_step", cache, editing_step)
        # Inside the step graph the blocks run their own code, not their per-block graphs.
        mini.DenseBlock.forward_editing = block_eager
        try:
            if not _DEBUG:
                return graph(video, source, step, pos, cache, cache_sink=cache_sink, write=write,
                             source_cache=source_cache, step_kv=step_kv)
            import time
            video.reshape(-1)[:1].cpu()
            t0 = time.perf_counter()
            out = graph(video, source, step, pos, cache, cache_sink=cache_sink, write=write,
                        source_cache=source_cache, step_kv=step_kv)
            t1 = time.perf_counter()
            out[0].reshape(-1)[:1].cpu()
            t2 = time.perf_counter()
            _debug(f"STEPDBG whole len={len(cache)} step={step} launch {1e3 * (t1 - t0):.1f} "
                   f"wait {1e3 * (t2 - t1):.1f} ms")
            return out
        finally:
            mini.DenseBlock.forward_editing = block_graph

    cls.editing_step = whole_step
    if _DEBUG:
        infer_editing = cls.infer_editing

        @functools.wraps(infer_editing)
        def timed_infer_editing(self, request, **kwargs):
            import time

            import torch

            torch.ones(1, device="neuron").add_(1).item()
            t0 = time.perf_counter()
            out = infer_editing(self, request, **kwargs)
            t1 = time.perf_counter()
            out.reshape(-1)[:1].cpu()
            _debug(f"STEPDBG chunk mode={request.mode} index={self.chunk_index - 1} host {1e3 * (t1 - t0):.1f} "
                   f"total {1e3 * (time.perf_counter() - t0):.1f} ms")
            return out

        cls.infer_editing = timed_infer_editing
        infer = cls.infer

        @functools.wraps(infer)
        def timed_infer(self, request, **kwargs):
            if self.task == "editing":
                return infer(self, request, **kwargs)
            import time

            import torch

            torch.ones(1, device="neuron").add_(1).item()
            t0 = time.perf_counter()
            out = infer(self, request, **kwargs)
            t1 = time.perf_counter()
            out.reshape(-1)[:1].cpu()
            _debug(f"STEPDBG avatar chunk mode={request.mode} index={self.chunk_index - 1} host {1e3 * (t1 - t0):.1f} "
                   f"total {1e3 * (time.perf_counter() - t0):.1f} ms")
            return out

        cls.infer = timed_infer
    if os.environ.get("VIDU_WHOLE_STEP_AVATAR", "1") != "0":
        _install_avatar(cls, steady)
    _installed = True


def _install_avatar(cls, steady) -> None:
    """The Avatar step (``forward``: patch embedding, 24 ``forward_avatar`` blocks, final layer) as one graph once the
    window is full, as ``editing_step`` above. A realtime Avatar chunk ran its three steps as 72 per-block graph
    launches (57 ms a step); the chunks before the window fills, and the prefill, keep the per-block graphs."""
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import mini

    from sglang_neuron.diffusion.compile_backend import compile_graph
    from sglang_neuron.diffusion.models.vidu_s3.graphs import TRANSFORMER_COMPILER_ARGS

    forward = cls.forward
    block_graph = mini.DenseBlock.forward_avatar
    block_eager = getattr(block_graph, "__wrapped__", None)
    if block_eager is None:
        raise RuntimeError("whole_step.install must run after graphs.install")

    def whole_avatar_step(self, video, step, conditions, cache, video_rope, history_rope, *, write, step_kv=None):
        if self.task == "editing" or video.device.type == "cpu" or not steady(self, cache):
            if not _DEBUG or self.task == "editing" or video.device.type == "cpu":
                return forward(self, video, step, conditions, cache, video_rope, history_rope, write=write,
                               step_kv=step_kv)
            import time
            video.reshape(-1)[:1].cpu()
            t0 = time.perf_counter()
            out = forward(self, video, step, conditions, cache, video_rope, history_rope, write=write,
                          step_kv=step_kv)
            t1 = time.perf_counter()
            out[0].reshape(-1)[:1].cpu()
            _debug(f"STEPDBG avatar blocks len={len(cache)} step={step} write={write} launch {1e3 * (t1 - t0):.1f} "
                   f"wait {1e3 * (time.perf_counter() - t1):.1f} ms")
            return out
        graph = _graph_for(self, "_vidu_whole_avatar_step", cache, forward)
        mini.DenseBlock.forward_avatar = block_eager
        try:
            if not _DEBUG:
                return graph(video, step, conditions, cache, video_rope, history_rope, write=write, step_kv=step_kv)
            import time
            t0 = time.perf_counter()
            out = graph(video, step, conditions, cache, video_rope, history_rope, write=write, step_kv=step_kv)
            t1 = time.perf_counter()
            out[0].reshape(-1)[:1].cpu()
            t2 = time.perf_counter()
            print(f"STEPDBG avatar step {step} launch {1e3 * (t1 - t0):.1f} wait {1e3 * (t2 - t1):.1f} ms", flush=True)
            return out
        finally:
            mini.DenseBlock.forward_avatar = block_graph

    cls.forward = whole_avatar_step


def _prepare_all_eager(self, cache, caption_tokens, audio_tokens, reference_tokens, audio_rope, audio_history_rope,
                       ref_rope, reference_ids, caption_counts):
    # upstream infer's condition loop, verbatim
    conditions, new_audio = [], []
    for i, block in enumerate(self.vidu_blocks):
        caption_tokens, audio_tokens, reference_tokens, condition, raw_audio = block(
            block.prepare_conditions, caption_tokens, audio_tokens, reference_tokens,
            [part.audio[i] for part in cache], audio_rope, audio_history_rope, ref_rope, reference_ids,
            caption_counts)
        conditions.append(condition)
        new_audio.append(raw_audio)
    return conditions, new_audio


def avatar_prepare_all(self, cache, caption_tokens, audio_tokens, reference_tokens, audio_rope, audio_history_rope,
                       ref_rope, reference_ids, caption_counts):
    """``VIDU_AVATAR_PREPARE_GRAPH`` (default 1): an Avatar chunk's condition prefill -- the 24 blocks'
    ``prepare_conditions`` -- as one graph once the window is full (same shapes every chunk), returning
    ``(conditions, new_audio)``; ``None`` keeps upstream's loop of per-block graphs. Each per-block launch paid its
    guard checks and output allocation on the host, 24 times a chunk, while the cores waited."""
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import mini

    if (os.environ.get("VIDU_AVATAR_PREPARE_GRAPH", "1") != "1" or audio_tokens.device.type == "cpu"
            or not (_ALL or len(cache) == self.sink_chunks + self.window_chunks)):
        return None
    graph = _graph_for(self, "_vidu_prepare_graph", cache, _prepare_all_eager)
    block_graph = mini.DenseBlock.prepare_conditions
    block_eager = getattr(block_graph, "__wrapped__", None)
    if block_eager is None:
        return None
    mini.DenseBlock.prepare_conditions = block_eager  # inside the graph the blocks run their own code
    try:
        conditions, new_audio = graph(cache, caption_tokens, audio_tokens, reference_tokens, audio_rope,
                                      audio_history_rope, ref_rope, reference_ids, caption_counts)
    finally:
        mini.DenseBlock.prepare_conditions = block_graph
    return list(conditions), list(new_audio)
