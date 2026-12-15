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
        return len(cache) == self.sink_chunks + self.window_chunks

    def whole_step(self, video, source, step, pos, cache, *, cache_sink, write, source_cache, step_kv=None):
        if video.device.type == "cpu" or not steady(self, cache):
            return editing_step(self, video, source, step, pos, cache, cache_sink=cache_sink, write=write,
                                source_cache=source_cache, step_kv=step_kv)
        graph = self.__dict__.get("_vidu_whole_step")
        if graph is None:
            graph = self.__dict__["_vidu_whole_step"] = compile_graph(
                functools.partial(editing_step, self), TRANSFORMER_COMPILER_ARGS)
        # Inside the step graph the blocks run their own code, not their per-block graphs.
        mini.DenseBlock.forward_editing = block_eager
        try:
            if not _DEBUG:
                return graph(video, source, step, pos, cache, cache_sink=cache_sink, write=write,
                             source_cache=source_cache, step_kv=step_kv)
            import time
            t0 = time.perf_counter()
            out = graph(video, source, step, pos, cache, cache_sink=cache_sink, write=write,
                        source_cache=source_cache, step_kv=step_kv)
            t1 = time.perf_counter()
            out[0].reshape(-1)[:1].cpu()
            t2 = time.perf_counter()
            print(f"STEPDBG launch {1e3 * (t1 - t0):.1f} wait {1e3 * (t2 - t1):.1f} ms", flush=True)
            return out
        finally:
            mini.DenseBlock.forward_editing = block_graph

    cls.editing_step = whole_step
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
            return forward(self, video, step, conditions, cache, video_rope, history_rope, write=write,
                           step_kv=step_kv)
        graph = self.__dict__.get("_vidu_whole_avatar_step")
        if graph is None:
            graph = self.__dict__["_vidu_whole_avatar_step"] = compile_graph(
                functools.partial(forward, self), TRANSFORMER_COMPILER_ARGS)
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
            or len(cache) != self.sink_chunks + self.window_chunks):
        return None
    graph = self.__dict__.get("_vidu_prepare_graph")
    if graph is None:
        from sglang_neuron.diffusion.compile_backend import compile_graph
        from sglang_neuron.diffusion.models.vidu_s3.graphs import TRANSFORMER_COMPILER_ARGS

        graph = self.__dict__["_vidu_prepare_graph"] = compile_graph(
            functools.partial(_prepare_all_eager, self), TRANSFORMER_COMPILER_ARGS)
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
