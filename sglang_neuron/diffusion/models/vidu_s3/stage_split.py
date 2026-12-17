# SPDX-License-Identifier: Apache-2.0
"""Realtime Avatar Pro as a two-stage pipeline over 64 ranks (``VIDU_RT_STAGES=1``, ``--num-gpus 64``).

Pro's backbone splits its 32 heads over at most 32 ranks, and one realtime chunk is the backbone (~500 ms of device
time at TP 8 x Ulysses 4) then the refiner and the VAE decode (~300 ms), one after the other on the same 32 cores.
Here the world's two halves each build the 32-rank mesh (SGLang's groups as if ``--dp-size 2``), every rank still
receives every request, and:

- the front half (ranks 0-31) runs the backbone and hands its window latent to the back half: rank ``r`` to its
  partner on the torus-adjacent device (a two-rank ``all_reduce`` the partner adds zeros to: one core on each of two
  directly linked devices, a replica-group shape the runtime accepts; device ``d`` to ``d + 12`` or ``d + 4``);
- the back half (ranks 32-63) runs the refiner and the decode, and its first rank sends the RGB24 frames to rank 0
  over a host (gloo) link, from a thread, which rank 0's finalize thread receives and replies with.

The device queues are asynchronous, so chunk ``k + 1``'s backbone runs on the front cores while the back cores refine
and decode chunk ``k``; a chunk's reply still carries its own frames. Offline requests run whole on each half (the
back half's output is dropped).

The pipeline only overlaps if nothing in a chunk holds one half to the other:

- requests reach rank ``half`` from a rank-0 thread over gloo, only when there are any, pickled on the main thread (a
  broadcast every poll ran the two schedulers in lockstep); rank ``half`` only blocks for more once its waiting queue
  is empty;
- the shared audio condition is broadcast in each half's own group, not the world's;
- a host copy waits for everything queued on the device, so rank ``half`` copies a chunk's frames from a thread and
  waits for that copy before it queues the next handoff (before, frames lagged a whole backbone behind);
- a session keeps 3 chunks in flight (``VIDU_RT_INFLIGHT``): SGLang's 2 left the pipeline idle on round trips.

Measured warm on a trn2.48xlarge: 543.6 ms a chunk unpaced and 541.8 ms paced (32 cores: 1064.0 / 867.2 ms), with
the front half's backbone the bound. ``VIDU_STAGES_TRACE=1`` prints both halves' per-chunk host timeline.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import os
import pickle
import queue
import threading

logger = logging.getLogger(__name__)

ENV = "VIDU_RT_STAGES"
_STAGES_MODULE = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3"
_PARALLEL_STATE = "sglang.multimodal_gen.runtime.distributed.parallel_state"


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


class _Links:
    half = 0
    pair = None  # this rank's two-rank device group with its partner
    pair_cpu = None  # the same two ranks over gloo (the window's shape)
    partner = -1
    requests = None  # gloo [0, half]: the scheduler's requests
    frames = None  # gloo [0, half]: the output frames
    shapes: dict = {}


def partner(rank: int, world: int) -> int:
    """The rank on a directly linked device of the other half, same core: the 4 x 4 torus's rows 1 -> 2 and 0 -> 3."""
    half = world // 2
    device, core = divmod(rank, 4)
    if rank >= half:
        device = device - 4 if device < 12 else device - 12
    else:
        device = device + 4 if device >= 4 else device + 12
    return device * 4 + core


_TRACE = os.environ.get("VIDU_STAGES_TRACE") == "1"


def _trace(event: str, chunk=None) -> None:
    """``VIDU_STAGES_TRACE=1``: wall-clock events of ranks 0 and the back half's first (host time, comparable)."""
    if not _TRACE:
        return
    import time

    import torch.distributed as dist

    rank = dist.get_rank()
    if rank in (0, _Links.half):
        print(f"[stages] {time.time():.3f} rank{rank} {event} {'' if chunk is None else chunk}", flush=True)


def half_group():
    """This rank's half: SGLang's replica group, as the halves are its two replicas."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_replica_group

    return get_replica_group()


def front() -> bool:
    import torch.distributed as dist

    return dist.get_rank() < _Links.half


# -- groups -----------------------------------------------------------------------------------------------------------


def _install_groups() -> None:
    """SGLang's model-parallel groups over each half (its ``initialize_model_parallel`` at data-parallel degree 2,
    the SP degree halved), then the links between the halves, created by every rank in the same order."""
    module = importlib.import_module(_PARALLEL_STATE)
    original = module.initialize_model_parallel
    if getattr(original, "_vidu_stages", False):
        return
    signature = inspect.signature(original)

    @functools.wraps(original)
    def initialize_model_parallel(*args, **kwargs):
        import torch.distributed as dist

        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        world = dist.get_world_size()
        if world % 2 or (a["data_parallel_size"] or 1) != 1:
            raise ValueError(f"{ENV}=1 splits one replica over an even world; got {world} ranks, "
                             f"--dp-size {a['data_parallel_size']}")
        half = world // 2
        tp, cfg, pp = (a["tensor_parallel_degree"] or 1, a["classifier_free_guidance_degree"] or 1,
                       a["pipeline_parallel_degree"] or 1)
        sp = half // (tp * cfg * pp)
        a.update(data_parallel_size=2, sequence_parallel_degree=sp, ulysses_degree=sp, ring_degree=1)
        result = original(**a)
        _make_links(world)
        return result

    initialize_model_parallel._vidu_stages = True
    module.initialize_model_parallel = initialize_model_parallel


def _make_links(world: int) -> None:
    import torch.distributed as dist

    from sglang_neuron.diffusion.neuron_api import register_process_group_replica_groups

    rank, half = dist.get_rank(), world // 2
    _Links.half = half
    pairs = [[r, partner(r, world)] for r in range(half)]
    if sorted(p[1] for p in pairs) != list(range(half, world)):
        raise RuntimeError(f"{ENV}: the partner map does not pair the halves of {world} ranks")
    for ranks in pairs:
        group = dist.new_group(ranks)
        if rank in ranks:
            _Links.pair, _Links.partner = group, ranks[1 - ranks.index(rank)]
    register_process_group_replica_groups(_Links.pair.group_name, pairs)
    for ranks in pairs:
        group = dist.new_group(ranks, backend="gloo")
        if rank in ranks:
            _Links.pair_cpu = group
    _Links.requests = dist.new_group([0, half], backend="gloo")
    _Links.frames = dist.new_group([0, half], backend="gloo")


# -- requests ---------------------------------------------------------------------------------------------------------

_pending: list = []


def _install_request_relay() -> None:
    """Rank 0 takes the requests and relays them over its half; the back half's first rank gets them from rank 0 over
    a gloo link (only non-empty batches, so it waits there while idle) and relays them over its half the same way
    (it is the source of its half's SP and TP broadcasts)."""
    scheduler = importlib.import_module("sglang.multimodal_gen.runtime.managers.scheduler")
    cls = scheduler.Scheduler
    if getattr(cls.recv_reqs, "_vidu_stages", False):
        return
    recv_reqs, broadcast = cls.recv_reqs, scheduler.broadcast_pyobj

    def relay_broadcast(data, rank, dist_group=None, src=0, *args, **kwargs):
        if data is None and _pending and rank == src:
            data = _pending[0]
        return broadcast(data, rank, dist_group, src, *args, **kwargs)

    @functools.wraps(recv_reqs)
    def relayed(self):
        import torch.distributed as dist

        rank = dist.get_rank()
        if rank == 0:
            reqs = recv_reqs(self)
            if reqs:
                # From a thread, and only when there are requests: a broadcast each poll would hold rank 0's loop
                # (the front half's) to the back half's, which waits on its own cores.
                _trace(f"requests {len(reqs)}")
                # Pickled here: the scheduler goes on to consume the list (and the requests) on this thread.
                _forwarder().put(pickle.dumps(reqs))
            return reqs
        if rank != _Links.half:
            return recv_reqs(self)
        if self.waiting_queue:
            # Requests already here run first: waiting on rank 0 would hold them until it has the next batch, and
            # a session's last chunk until the next session.
            _pending[:] = [[]]
        else:
            _pending[:] = [_receive_requests()]
            _trace(f"requests {len(_pending[0])}")
        try:
            reqs = recv_reqs(self)
        finally:
            got = _pending.pop()
        return got if reqs is None else reqs

    relayed._vidu_stages = True
    cls.recv_reqs = relayed
    scheduler.broadcast_pyobj = relay_broadcast


_forward_queue: queue.Queue | None = None


def _forwarder() -> queue.Queue:
    """Rank 0's thread that sends each pickled request batch to the back half's first rank, in order."""
    global _forward_queue
    if _forward_queue is None:
        _forward_queue = queue.Queue()

        def forward():
            import torch
            import torch.distributed as dist

            while True:
                payload = _forward_queue.get()
                data = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
                dist.broadcast(torch.tensor([data.numel()], dtype=torch.long), src=0, group=_Links.requests)
                dist.broadcast(data, src=0, group=_Links.requests)

        threading.Thread(target=forward, name="vidu-stage-requests", daemon=True).start()
    return _forward_queue


def _receive_requests() -> list:
    import torch
    import torch.distributed as dist

    size = torch.zeros(1, dtype=torch.long)
    dist.broadcast(size, src=0, group=_Links.requests)
    data = torch.empty(int(size.item()), dtype=torch.uint8)
    dist.broadcast(data, src=0, group=_Links.requests)
    return pickle.loads(data.numpy().tobytes())


# -- window handoff ---------------------------------------------------------------------------------------------------


def _window_shape(key, window=None):
    """The window's (shape, dtype), sent once per (first chunk, size) from the front rank to its partner."""
    import torch.distributed as dist

    held = _Links.shapes.get(key)
    if held is None:
        src = dist.get_rank() if window is not None else _Links.partner
        box = [(tuple(window.shape), window.dtype) if window is not None else None]
        dist.broadcast_object_list(box, src=src, group=_Links.pair_cpu)
        held = _Links.shapes[key] = box[0]
    return held


def _install_stages() -> None:
    import torch

    stages = importlib.import_module(_STAGES_MODULE)
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch

    backbone_cls, refine_cls = stages.ViduS3BackboneStage, stages.ViduS3RefineDecodeStage
    if getattr(backbone_cls._forward_realtime, "_vidu_stages", False):
        return
    backbone, refine = backbone_cls._forward_realtime, refine_cls._forward_realtime
    # The front half runs the backbone without _install_realtime_overlap's DAC upload (that is for the refiner, on
    # the back half; on the front it is one more copy, which waits for the previous chunk's backbone).
    front_backbone = getattr(backbone, "__wrapped__", backbone)

    @functools.wraps(backbone)
    def backbone_stage(self, batch):
        import torch.distributed as dist

        key = (batch.block_idx == 0, batch.height, batch.width)
        _trace("backbone-enter", batch.block_idx)
        if front():
            batch = front_backbone(self, batch)
            _trace("backbone-queued", batch.block_idx)
            (window,) = batch.extra["windows"]
            window = window.contiguous()
            _window_shape(key, window)
            dist.all_reduce(window, group=_Links.pair)
            batch.extra["windows"] = [window]
            _trace("handoff-queued", batch.block_idx)
            return batch
        shape, dtype = _window_shape(key)
        _trace("shape-known", batch.block_idx)
        # The previous chunk's frames reach the host before this chunk's handoff is queued: the copy waits for all
        # that is queued, and the handoff waits for the front half's backbone.
        _copied.wait()
        _trace("copy-done", batch.block_idx)
        device = getattr(self.model, "device", None)
        window = torch.zeros(shape, dtype=dtype, device=device)
        dist.all_reduce(window, group=_Links.pair)
        extra = batch.extra
        extra["windows"] = [window]
        for name in ("head_audio_ref", "head_speech_cond", "speech_cond", "vidu_prompt_changed"):
            extra.pop(name, None)
        dac = extra.get("audio_ref")
        if isinstance(dac, torch.Tensor) and dac.device.type == "cpu" and getattr(device, "type", None) == "neuron":
            # as _install_realtime_overlap's backbone does: the refiner's DAC tokens, uploaded ahead of its graphs
            extra["_vidu_audio_ref"] = dac.to(torch.bfloat16).to(device)
        return batch

    @functools.wraps(refine)
    def refine_stage(self, batch, marked_video):
        import torch.distributed as dist

        rank = dist.get_rank()
        if not front():
            _trace("refine-enter", batch.block_idx)
            result = refine(self, batch, marked_video)
            _trace("refine-queued", batch.block_idx)
            if rank == _Links.half:
                # The sender thread copies the frames while this thread takes the next request's host stages (its
                # audio encoding); the next chunk's backbone stage waits for the copy (_copied).
                _copied.clear()
                _sender().put(result.output)
            return result
        extra = batch.extra
        extra.pop("windows", None)
        if batch.block_idx == 0:
            extra.pop("reference_latents", None)
        return OutputBatch(output=_RemoteFrames() if rank == 0 else None, fps=24, metrics=batch.metrics)

    backbone_stage._vidu_stages = True
    backbone_cls._forward_realtime = backbone_stage
    refine_cls._forward_realtime = refine_stage


# -- frames -----------------------------------------------------------------------------------------------------------


class _RemoteFrames:
    """Rank 0's output of a realtime chunk the back half decoded; its finalize receives the frames."""

    def receive(self):
        import torch
        import torch.distributed as dist

        box = [None]
        dist.broadcast_object_list(box, src=_Links.half, group=_Links.frames)
        shape = box[0]
        if shape is None:
            return None
        _trace("receive-shape")
        frames = torch.empty(shape, dtype=torch.uint8)
        dist.broadcast(frames, src=_Links.half, group=_Links.frames)
        _trace("received")
        return frames


_queue: queue.Queue | None = None
_copied = threading.Event()
_copied.set()


def _sender() -> queue.Queue:
    """The back half's first rank: a thread sends each chunk's host frames to rank 0, in order, while the request
    thread queues the next chunk's graphs."""
    global _queue
    if _queue is None:
        _queue = queue.Queue()
        threading.Thread(target=_send_loop, args=(_queue,), name="vidu-stage-frames", daemon=True).start()
    return _queue


def _frames_to_host(output):
    """A chunk's RGB24 frames on the host, or None (sent as no frames) if they cannot be."""
    import torch

    try:
        with torch.inference_mode():
            frames = None if output is None else output.cpu().contiguous()
        if frames is not None and frames.dtype != torch.uint8:
            raise TypeError(f"{ENV}: the back half's output is {frames.dtype}, not RGB24 uint8 "
                            "(VIDU_FAST_RGB=0 is not supported)")
        return frames
    except Exception:
        logger.exception("%s: copying a chunk's frames to the host failed", ENV)
        return None


def _send_loop(pending: queue.Queue) -> None:
    import torch
    import torch.distributed as dist

    while True:
        try:
            frames = _frames_to_host(pending.get())
        finally:
            _copied.set()
        _trace("frames-on-host")
        dist.broadcast_object_list([None if frames is None else tuple(frames.shape)], src=_Links.half,
                                   group=_Links.frames)
        if frames is not None:
            dist.broadcast(frames, src=_Links.half, group=_Links.frames)
        _trace("frames-sent")


def _install_frames_receive() -> None:
    worker = importlib.import_module("sglang.multimodal_gen.runtime.managers.gpu_worker")
    cls = worker.GPUWorker
    finalize = cls._finalize_output_batch
    if getattr(finalize, "_vidu_stages", False):
        return

    @functools.wraps(finalize)
    def receiving(self, *args, **kwargs):
        output_batch = kwargs.get("output_batch", args[0] if args else None)
        if isinstance(getattr(output_batch, "output", None), _RemoteFrames):
            output_batch.output = output_batch.output.receive()
        return finalize(self, *args, **kwargs)

    receiving._vidu_stages = True
    cls._finalize_output_batch = receiving


def _install_depth() -> None:
    """Keep ``VIDU_RT_INFLIGHT`` chunks (default 3) of a session queued, not SGLang's 2, and as many finalizes.

    A chunk's round trip is the backbone, the handoff, the refine and decode, the frames' copy and the reply (~1.2 s
    at 64 ranks), and the generate loop submits chunk ``k + depth`` on chunk ``k``'s reply: at depth 2 a chunk takes
    half the round trip (~650 ms, measured) however short the stages are. At 3 the backbone bounds it."""
    depth = int(os.environ.get("VIDU_RT_INFLIGHT", "3"))
    adapters = importlib.import_module(
        "sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.vidu_s3_realtime_adapter")
    for cls in vars(adapters).values():
        if isinstance(cls, type) and "max_inflight_chunks" in vars(cls):
            cls.max_inflight_chunks = max(cls.max_inflight_chunks, depth)
    scheduler = importlib.import_module("sglang.multimodal_gen.runtime.managers.scheduler")
    scheduler._MAX_INFLIGHT_FINALIZES = max(scheduler._MAX_INFLIGHT_FINALIZES, depth)
    logger.info("%s: %d chunks in flight (pid %d)", ENV, depth, os.getpid())


def install_early() -> None:
    """Before the worker builds its groups (the plugin's registration, in every worker)."""
    if not enabled():
        return
    _install_depth()
    _install_groups()
    _install_request_relay()
    _install_frames_receive()


def install() -> None:
    """After ``patches._install_realtime_overlap`` (it rebuilds the stages' realtime forwards from source)."""
    if not enabled():
        return
    _install_stages()
