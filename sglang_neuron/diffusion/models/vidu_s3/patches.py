# SPDX-License-Identifier: Apache-2.0
"""Let SGLang's Vidu S3 modules (#55987) run off CUDA, and fit the NeuronCores.

- torch RoPE in place of the Triton kernels;
- a refiner that accepts any device;
- the video VAE's tile CUDA graphs skipped off CUDA (``TileEncodeGraphs.usable`` asks CUDA first, which a CPU torch
  build cannot answer);
- the refiner's per-frame noise drawn on the host (torch-neuronx has no seeded device generator);
- the Avatar audio encoders (DAC, wav2vec2) kept on the host: SGLang encodes audio chunks in worker threads, which do
  not inherit inference mode, and slicing a Neuron inference tensor there raises;
- T5Gemma folded over the TP group rather than the whole replica (its 8 KV heads do not split over 16 or 32 ranks;
  each TP group encodes the prompt for itself);
- the Mini DiTs loaded in BF16 with their attention sharded over the TP group (``tp_attention``);
- the decoded video streamed to the MP4 encoder through the host (``host_video_encoder``): SGLang's is CUDA-only,
  and off CUDA it fails at its first frames and makes every rank decode the video a second time;
- the video VAE's encoder sharded over the Ulysses group, as on SGLang's four GPUs, not over every rank;
- a request's Avatar audio features uploaded to the device once, not per chunk;
- the Ulysses exchange as equal-split all_to_alls (``sequence_exchange``), which torch-neuronx lowers in a graph;
- the Editing source decoded once per host and resized by all ranks together (``shared_media``).

``install`` is idempotent and runs before the pipeline loads its components, in every worker: the Neuron
pipeline calls it, and so does the CPU reference run's ``sitecustomize``.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import os
import sys
import textwrap

import torch

from sglang_neuron.sglang_patches import source_guard

logger = logging.getLogger(__name__)

_ROPE_MODULE = "sglang.kernels.ops.attention.vidu_s3_rope"
_REFINER_MODULE = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner"
_STAGES_MODULE = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3"
#: ViduS3DenseRefiner.__init__ at fba287ba.
_REFINER_INIT_MD5 = "0bf2a94ce03c7b217cca340f8cada4e3"
_REFINER_CUDA_CHECK = (
    '    if self.device.type != "cuda":\n'
    '        raise ValueError("Refiner requires a CUDA device")\n'
)
#: Its sequence-parallel exchange is all-to-all over the CP group, which the Neuron process group runs too.
_REFINER_NCCL_CHECK = (
    "    elif dist.get_backend(cp_group) != dist.Backend.NCCL:\n"
    '        raise ValueError("Refiner requires an NCCL CP group")\n'
)
_VAE_MODULE = "sglang.multimodal_gen.runtime.models.vaes.vidu_s3"
#: TileEncodeGraphs.usable at fba287ba.
_VAE_USABLE_MD5 = "dcc20ba837f13914c0547cf132fab092"
_LOADER_MODULE = "sglang.multimodal_gen.runtime.loader.component_loaders.vidu_s3_loader"
#: ViduS3TransformerLoader.load_customized at fba287ba.
_LOADER_MD5 = "c3c3036911277edc4615d02b7dc8960e"
#: The attention layouts ``tp_attention`` slices, at fba287ba: DenseAttention.__init__, RefinerAttention.__init__.
_ATTENTION_INIT_MD5 = {
    "sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini": ("DenseAttention", "8571c88f5da3c9cdd9b77de7ae11448a"),
    _REFINER_MODULE: ("RefinerAttention", "aecf88ed4a94414a3de11e2e0b37e5ab"),
}
#: ViduS3DenseRefiner.infer at fba287ba.
_REFINER_INFER_MD5 = "24685ebda2c64536c2d6fdad5f6dcaae"
_REFINER_NOISE = (
    ("generator = torch.Generator(device=self.device).manual_seed(noise_seed)",
     'generator = torch.Generator(device="cpu").manual_seed(noise_seed)'),
    ("device=self.device,", 'device="cpu",'),
    ("frame.copy_(0.5 * frame + 0.5 * noise)", "frame.copy_(0.5 * frame + 0.5 * noise.to(frame.device))"),
)
#: ViduS3AudioLoader.load_customized at fba287ba.
_AUDIO_LOADER_MD5 = "d414b260be375de8afb8f1afa97764b5"
_AUDIO_ON_HOST = (
    ("server_args.explicit_residency_mode(component_name) is None", "True"),
    ('get_local_torch_device() if self._native_load_manages_placement else "cpu"', '"cpu"'),
)
#: ViduS3TextLoader.load_customized at fba287ba.
_TEXT_LOADER_MD5 = "fbd02d9abb1ce32d8898ff7dffb03522"
#: ViduS3VAELoader.load_customized at fba287ba.
_VAE_LOADER_MD5 = "6e579010fb2a155742ab338fe861de57"
_VAE_GROUP = "get_decode_parallel_group_coordinator().device_group,"
_VAE_GROUP_SP = ("(get_sp_group() if get_sp_group().world_size > 1 else get_decode_parallel_group_coordinator())"
                 ".device_group,")
_VAE_MODULE_FULL = "sglang.multimodal_gen.runtime.models.vaes.vidu_s3"
#: ViduS3VideoCodec.decode_chunk at fba287ba.
_VAE_DECODE_MD5 = "d65d352edab91d95da3731f3df57f1e8"
_VAE_DECODE_GROUP = (
    ("rank, size = dist.get_rank(self.group), dist.get_world_size(self.group)",
     "rank, size = dist.get_rank(self.decode_group), dist.get_world_size(self.decode_group)"),
    ("dist.all_gather(parts, padded, group=self.group)", "dist.all_gather(parts, padded, group=self.decode_group)"),
)
_TEXT_FOLD = "model.shard_projections(get_replica_group())"
_TEXT_FOLD_TP = "model.shard_projections(get_tp_group() if get_tp_group().world_size > 1 else get_replica_group())"
_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    _install_torch_rope()
    _install_refiner_any_device()
    _install_vae_tile_graphs_cuda_only()
    _install_bf16_tp_attention()
    _install_text_encoder_tp_fold()
    _install_refiner_host_noise()
    _install_audio_encoders_on_host()
    _install_vae_encode_over_ulysses_group()
    _install_audio_upload_once()
    _install_audio_encoding_threads()
    _install_shared_audio_condition()
    _install_raw_frames_in_inference_mode()
    _install_quality_once()
    _install_gc_freeze()
    _install_realtime_overlap()
    from sglang_neuron.diffusion.models.vidu_s3 import stage_split

    stage_split.install_early()
    stage_split.install()  # after the realtime overlap, which rebuilds the stages' realtime forwards
    _install_fast_rgb24()
    _install_compiled_mark()
    from sglang_neuron.diffusion.models.vidu_s3 import caption_pad

    caption_pad.install()

    from sglang_neuron.diffusion.models.vidu_s3 import host_video_encoder, sequence_exchange, shared_media, vae_shard

    if os.environ.get("VIDU_VAE_BLOCK_SHARD", "1") != "0":
        vae_shard.install()
    from sglang_neuron.diffusion.models.vidu_s3 import interleave

    if not interleave.enabled():
        _install_replay_latents_on_device()
    interleave.install()
    interleave.install_preupload()
    interleave.install_avatar_preupload()
    from sglang_neuron.diffusion.models.vidu_s3 import upscale_ahead

    upscale_ahead.install()

    host_video_encoder.install()
    sequence_exchange.install()
    shared_media.install()
    _install_stage_sync_debug()  # last: it wraps forwards the patches above rebuild from source
    from sglang_neuron.diffusion.models.vidu_s3 import window_timing

    window_timing.install()
    _installed = True


def _audio_threads() -> int:
    """Host threads one rank's audio encoders may use: the host's CPUs shared by the ranks on it
    (VIDU_AUDIO_THREADS overrides)."""
    import os

    override = os.environ.get("VIDU_AUDIO_THREADS")
    if override:
        return max(1, int(override))
    local = int(os.environ.get("LOCAL_WORLD_SIZE") or 0)
    if not local:
        import torch.distributed as dist

        local = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    return max(1, (os.cpu_count() or 1) // max(1, local))


def _install_audio_encoding_threads() -> None:
    """Every rank encodes each Avatar audio chunk on the host (the stage is replicated, the encoders live on the host,
    see ``_install_audio_encoders_on_host``), and each rank's torch thread pool is sized for the whole host: 32 ranks
    ran ~6000 threads on 192 CPUs and a realtime chunk's DAC + Wav2Vec took 1.39 s (backbone 0.25 s, refine 0.22 s).
    The stage runs with this rank's share of the CPUs; the arithmetic does not change."""
    import functools

    import torch

    cls = importlib.import_module(_STAGES_MODULE).ViduS3AudioEncodingStage
    forward = cls.forward
    if getattr(forward, "_vidu_threads", False):
        return

    @functools.wraps(forward)
    def threaded(self, batch, server_args):
        before = torch.get_num_threads()
        torch.set_num_threads(_audio_threads())
        try:
            return forward(self, batch, server_args)
        finally:
            torch.set_num_threads(before)

    threaded._vidu_threads = True
    cls.forward = threaded


def _folded_copy(encoder):
    """``encoder`` copied with every Conv1d a plain one holding its weight_norm-computed weight. The original is not
    touched: the legacy hook's cached ``weight`` (a non-leaf tensor, which deepcopy refuses) is set aside for the copy,
    and the parametrized conv is replaced rather than un-parametrized (``remove_parametrizations`` edits its class,
    which the copy shares with the original)."""
    import copy

    from torch.nn.utils.weight_norm import WeightNorm

    convs = {name: m for name, m in encoder.named_modules() if isinstance(m, torch.nn.Conv1d)}
    legacy = [m for m in convs.values() if "weight" in m.__dict__]
    saved = [m.__dict__.pop("weight") for m in legacy]
    try:
        out = copy.deepcopy(encoder)
    finally:
        for m, weight in zip(legacy, saved):
            m.__dict__["weight"] = weight
    for name, m in convs.items():
        hooks = [h for h in m._forward_pre_hooks.values() if isinstance(h, WeightNorm)]
        weight = hooks[0].compute_weight(m) if hooks else m.weight
        plain = torch.nn.Conv1d(m.in_channels, m.out_channels, m.kernel_size, stride=m.stride, padding=m.padding,
                                dilation=m.dilation, groups=m.groups, bias=m.bias is not None,
                                device=weight.device, dtype=weight.dtype)
        plain.weight.data.copy_(weight.detach())
        if m.bias is not None:
            plain.bias.data.copy_(m.bias.detach())
        parent, _, leaf = name.rpartition(".")
        setattr(out.get_submodule(parent) if parent else out, leaf, plain)
    return out


def _install_shared_audio_condition() -> None:
    """Realtime Avatar: encode each chunk's audio on one rank and broadcast the tokens (VIDU_AUDIO_SHARED=0 keeps
    upstream's every-rank encoding).

    Upstream encodes on every rank so the request needs no pickling, but on one host the 32 copies of DAC + Wav2Vec
    fight over the CPUs: a chunk took 0.66 s even with each rank capped at its 6 CPUs. Alone, DAC + Wav2Vec take
    79 + 14 ms at 24 threads (more threads get slower: 48 -> 134 ms, 192 -> 7 s), and the result is 25 tokens x 832
    floats. Same function on the same input, so the tokens are the ones every rank used to compute.

    ``VIDU_AUDIO_DAC`` (default ``folded``): DAC on the host, on a copy of its encoder with the weight_norm folded
    into plain convs (the same weights, recomputed from weight_g / weight_v on every call upstream): 71 vs 134 ms a
    chunk, the same tokens bit for bit; ``upstream`` keeps the module as loaded. (On the device it is 9.8 ms, but its
    copies wait for the core's queued work and the chunk gained nothing: 694.6 vs 682.1 ms.)"""
    _DAC_MODE = os.environ.get("VIDU_AUDIO_DAC", "folded")
    if os.environ.get("VIDU_AUDIO_SHARED", "1") == "0":
        return
    import torch
    import torch.distributed as dist

    from sglang_neuron.diffusion.models.vidu_s3.shared_media import _world

    stages = importlib.import_module(_STAGES_MODULE)
    condition = stages.audio_condition
    if getattr(condition, "_vidu_shared", False):
        return

    media = importlib.import_module("sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media")

    def dac_folded(dac, wave):
        # DacAudioVAE.encode (vidu_s3_audio) on the folded copy, kept on the module.
        encoder = dac.__dict__.get("_vidu_dac_folded")
        if encoder is None:
            encoder = dac.__dict__["_vidu_dac_folded"] = _folded_copy(dac.encoder)
        audio = wave.unsqueeze(0) if wave.ndim == 2 else wave
        with torch.inference_mode():
            latents = encoder(audio.to(encoder.proj_out.weight)).chunk(2, dim=1)[0]
            if dac.norm_latents:
                latents = (latents - dac.latents_mean.view(1, -1, 1)) / dac.latents_std.view(1, -1, 1)
        return latents

    def encode_one(which, dac, speech, wave, previous):
        # audio_condition's two encoders, one at a time (they are independent): same inputs, same slicing.
        if previous is None:
            tokens, dac_wave, speech_wave = media._HEAD_TOKENS, wave, wave
        else:
            tokens = media._BODY_TOKENS
            context = media._DAC_CONTEXT_TOKENS * dac.downsampling_ratio
            dac_wave = torch.cat((previous[..., -context:], wave), dim=-1)
            speech_wave = torch.cat((previous, wave), dim=-1)
        if which == "dac":
            out = (dac_folded(dac, dac_wave) if _DAC_MODE == "folded" else dac.encode(dac_wave))[..., -tokens:]
        else:
            out = speech(speech_wave).transpose(1, 2)[..., -tokens:]
        if out.shape[-1] != tokens:
            raise RuntimeError(f"Avatar audio encoders must both produce {tokens} tokens")
        return out.float().cpu().contiguous()

    from sglang_neuron.diffusion.models.vidu_s3 import stage_split

    def shared_condition(dac, speech, wave, previous):
        # Each half of a stage_split world encodes for itself: a broadcast over the world would hold the front half's
        # next chunk to the back half's progress.
        world = stage_split.half_group() if stage_split.enabled() else _world()
        if world is None or world.world_size == 1:
            return condition(dac, speech, wave, previous)
        rank = dist.get_rank()
        # DAC (fp32, ~79 ms at 24 threads) on the first rank, Wav2Vec (~14 ms) on the second, concurrently
        jobs = {world.ranks[0]: ("dac", "VIDU_AUDIO_ROOT_THREADS", "24"), world.ranks[1]: ("speech", None, "12")}
        mine = None
        if rank in jobs:
            which, env, default = jobs[rank]
            before = torch.get_num_threads()
            torch.set_num_threads(int(os.environ.get(env, default) if env else default))
            try:
                mine = encode_one(which, dac, speech, wave, previous)
            except Exception as error:  # broadcast it, or every other rank waits on the broadcast forever
                mine = RuntimeError(f"Avatar audio encoder ({which}) failed on rank {rank}: {error!r}")
            finally:
                torch.set_num_threads(before)
        out = []
        for src in world.ranks[:2]:  # both broadcasts always run, so a failure on either rank leaves no one waiting
            box = [mine if rank == src else None]
            dist.broadcast_object_list(box, src=src, group=world.cpu_group)
            out.append(box[0])
        for value in out:
            if isinstance(value, Exception):
                raise value
        return out[0], out[1]

    shared_condition._vidu_shared = True
    stages.audio_condition = shared_condition


def _install_compiled_mark() -> None:
    """``VIDU_MARK_GRAPH`` (default 1): the output mark (``marked_video``) on a Neuron window as one graph.

    Upstream applies it in place with ~8 eager ops a window; on Neuron each eager op takes ~3 ms on the host to
    launch, with the cores idle between them (~9.5 ms a window at Editing's 720 frames). The mark's alpha is still
    rendered on the host once per frame size into frame-wide shadow and lerp-weight maps (see ``mark``)."""
    if os.environ.get("VIDU_MARK_GRAPH", "1") != "1":
        return
    import torch

    from sglang_neuron.diffusion.compile_backend import compile_graph

    media = importlib.import_module(f"{_STAGES_MODULE}_media")
    original = media.marked_video
    graphs: dict = {}

    def mark(frames, shadow, weight):
        # Outside the mark the shadow factor is 1 and the lerp weight 0: x * 1 and p + 0 * (1 - p) are exact, so this
        # is upstream's in-place shadow multiply and lerp (weight < 0.5: start + weight * (end - start)) frame-wide.
        pixels = frames.mul(0.5).add(0.5).clamp(0, 1) * shadow
        return pixels + weight * (1 - pixels)

    def marked_video(frames):
        if frames.device.type != "neuron" or frames.dtype != torch.float32:
            return original(frames)
        width, height = frames.size(-1), frames.size(-2)
        key = (height, width)
        maps = graphs.get(key)
        if maps is None:
            alpha = media._mark_alpha(width, torch.device("cpu")).float()
            h, w = alpha.shape
            h, w = min(h, height - 1), min(w, width - 1)
            alpha = alpha[:h, :w]
            y, x = max(0, height - h - 10), max(0, width - w - 10)
            shadow = torch.ones(height, width)
            shadow[y + 1: y + h + 1, x + 1: x + w + 1] = 1 - alpha * 0.10
            weight = torch.zeros(height, width)
            weight[y: y + h, x: x + w] = alpha * 0.15
            graph = compile_graph(mark, ("--model-type=transformer", "-O1"))
            maps = graphs[key] = (graph, shadow.to(frames.device), weight.to(frames.device))
        graph, shadow, weight = maps
        return graph(frames.contiguous(), shadow, weight)

    media.marked_video = marked_video


#: ViduS3RefineDecodeStage._forward_realtime and GPUWorker.__init__ at fba287ba.
_REFINE_REALTIME_MD5 = "fdf54517e501bcb3cc8738e570ba4ff9"
_WORKER_INIT_MD5 = "094b993e3c2d1f38c7f99c46b8e3cbd0"
#: ViduS3BackboneStage._forward_realtime at fba287ba.
_BACKBONE_REALTIME_MD5 = "d5ddf44b4dc68ba2192cbbb2ac94d029"


def enable_async_output_save(server_args) -> None:
    """Turn on ``--async-output-save`` unless ``VIDU_ASYNC_OUTPUT_SAVE=0``.

    The worker's deferred finalize (below) follows the flag, which SGLang leaves off. Without it the 64-core
    two-stage realtime pipeline (``VIDU_RT_STAGES=1``) runs its halves one after the other: the back half takes the
    next chunk only once the last chunk's frames are on the host, 965.5 ms a chunk instead of 503.0. Set in the
    worker's constructor, which receives the scheduler's own ``server_args`` and runs before the scheduler reads it."""
    if server_args is not None and os.environ.get("VIDU_ASYNC_OUTPUT_SAVE", "1") != "0":
        server_args.async_output_save = True


def _install_realtime_overlap() -> None:
    """Realtime Avatar: let a chunk's host work run while the cores finish the previous chunk (VIDU_RT_OVERLAP=0
    keeps upstream's).

    A chunk is host audio encoding, then the backbone's and the refiner's graphs. Three things kept the host waiting
    on the cores instead, so the cores idled through every chunk's audio encoding:

    - ``GPUWorker`` defers a chunk's output finalize (the frames' copy to the host and the reply) to its finalize
      thread only on CUDA (``_async_output_save``), so on Neuron the next chunk starts once the frames are on the
      host. Here the output rank defers it too (``--async-output-save``, on by default: ``enable_async_output_save``); the frames' uint8 conversion
      (``nki_rgb``) is still queued by the request thread, right behind the decode, and the finalize thread only
      copies the result.
    - The refine stage uploads the session's HR reference latent every chunk (the session state holds CPU tensors,
      as it is broadcast with each request); an upload waits for every graph queued before it, ~180 ms of the
      backbone's. Each rank keeps the session's device copy instead, taken on its first chunk.
    - The refiner uploads the chunk's DAC tokens (``audio_ref``) in its ``infer``, behind the backbone's graphs: the
      upload waits for them, and the refine's eager upscaler then starts on idle cores, one host launch at a time. The
      backbone stage uploads them instead, next to its own audio upload (which waits for the previous chunk anyway),
      cast on the host to the refiner's BF16 as the refiner's ``.to(device, dtype)`` does, so that ``.to`` is a no-op.
      The chunk's refiner noise goes up with them (``interleave.refiner_noise``): uploaded in the refine loop, the
      first frame's waited there for all of the backbone's graphs (a third of rank 0's main-thread samples)."""
    if os.environ.get("VIDU_RT_OVERLAP", "1") == "0":
        return
    import functools

    import torch

    stages = importlib.import_module(_STAGES_MODULE)
    cls = stages.ViduS3RefineDecodeStage
    if getattr(cls._forward_realtime, "_vidu_overlap", False):
        return
    source_guard.check(cls._forward_realtime, _REFINE_REALTIME_MD5, f"{_STAGES_MODULE}.ViduS3RefineDecodeStage._forward_realtime",
                       __name__)
    worker_module = importlib.import_module("sglang.multimodal_gen.runtime.managers.gpu_worker")
    worker_init = worker_module.GPUWorker.__init__
    source_guard.check(worker_init, _WORKER_INIT_MD5, "sglang.multimodal_gen.runtime.managers.gpu_worker.GPUWorker.__init__",
                       __name__)

    references: dict = {}

    def reference_on_device(batch, state, device):
        key = getattr(batch, "realtime_session_id", None)
        held = references.get(key)
        if held is None or batch.block_idx == 0:
            references.clear()  # one live session at a time (RealtimeSessionCache(max_sessions=1))
            held = references[key] = state.reference_latent.to(device)
        return held

    def rgb24_queued(video):
        if (os.environ.get("VIDU_FAST_RGB", "1") == "0" or not isinstance(video, torch.Tensor)
                or video.device.type != "neuron" or video.dim() != 5):
            return video
        from sglang_neuron.diffusion.models.vidu_s3 import nki_rgb

        # [B, 3, F, H, W] float -> [B, F, H, W, 3] uint8, queued (``_install_fast_rgb24`` copies it as is)
        return torch.stack([nki_rgb.rgb24_device(sample) for sample in video])

    def audio_ref_on_device(extra, model):
        held = extra.pop("_vidu_audio_ref", None)
        if held is not None and held.device == model.device and held.dtype == model.dtype:
            return held
        return extra["audio_ref"]

    backbone = stages.ViduS3BackboneStage
    source_guard.check(backbone._forward_realtime, _BACKBONE_REALTIME_MD5,
                       f"{_STAGES_MODULE}.ViduS3BackboneStage._forward_realtime", __name__)
    backbone_realtime = backbone._forward_realtime

    @functools.wraps(backbone_realtime)
    def backbone_uploading(self, batch):
        dac = batch.extra.get("audio_ref")
        device = getattr(self.model, "device", None)
        if isinstance(dac, torch.Tensor) and dac.device.type == "cpu" and getattr(device, "type", None) == "neuron":
            from sglang_neuron.diffusion.models.vidu_s3 import interleave, pro_prelude

            interleave.chunk_submitting()
            # Pro: the chunk's copies as one (pro_prelude.stage_chunk)
            if not pro_prelude.stage_chunk(self.model, batch.extra, batch.block_idx > 0, device):
                batch.extra["_vidu_audio_ref"] = dac.to(torch.bfloat16).to(device)
                # this chunk's refiner noise, drawn while the previous chunk refined (interleave.refiner_noise)
                interleave.upload_next_refiner_noise(device)
        return backbone_realtime(self, batch)

    backbone._forward_realtime = backbone_uploading

    stages._vidu_reference_on_device = reference_on_device
    stages._vidu_rgb24_queued = rgb24_queued
    stages._vidu_audio_ref_on_device = audio_ref_on_device
    rebuilt = source_guard.with_substitutions(cls._forward_realtime, [
        ("state.reference_latent.to(window.device),", "_vidu_reference_on_device(batch, state, window.device),"),
        ('extra["audio_ref"],', "_vidu_audio_ref_on_device(extra, self.model),"),
        ("output=marked_video(frames) if output_rank else None,",
         "output=_vidu_rgb24_queued(marked_video(frames)) if output_rank else None,"),
    ])
    rebuilt._vidu_overlap = True
    cls._forward_realtime = rebuilt

    signature = inspect.signature(worker_init)

    @functools.wraps(worker_init)
    def init(self, *args, **kwargs):
        server_args = signature.bind(self, *args, **kwargs).arguments.get("server_args")
        enable_async_output_save(server_args)
        worker_init(self, *args, **kwargs)
        if not self._async_output_save and getattr(server_args, "async_output_save", False) and self.is_output_rank:
            self._async_output_save = True

    worker_module.GPUWorker.__init__ = init

    from sglang_neuron.diffusion.models.vidu_s3 import interleave

    scheduler = importlib.import_module("sglang.multimodal_gen.runtime.managers.scheduler").Scheduler
    return_result = scheduler.return_result

    @functools.wraps(return_result)
    def reply_after_submit(self, *args, **kwargs):
        interleave.wait_submitted()
        return return_result(self, *args, **kwargs)

    scheduler.return_result = reply_after_submit


_GC_REFREEZE_S = float(os.environ.get("VIDU_GC_REFREEZE_S", "5"))


def _install_gc_freeze() -> None:
    """Freeze the heap the first request leaves behind (VIDU_GC_FREEZE=0 keeps upstream's collector as is).

    SGLang disables the collector during a request (``request_gc``) and collects once after warmup; with warmup off it
    never collects explicitly, so the collector runs on its own thresholds at the next request's allocations. A
    compiled Vidu server holds millions of long-lived objects (Dynamo's graphs and guards, the per-shape graph
    modules), and a full collection walks them all: every third Avatar Pro request waited ~15 s between its POST and its
    first stage. After a worker's first request returns, it collects once and ``gc.freeze``s the survivors, so later
    collections walk only what later requests allocate. Collections over a second are logged either way."""
    import gc
    import time

    started = {}

    def log_slow(phase, info):
        if phase == "start":
            started["t"] = time.perf_counter()
        elif "t" in started:
            took = time.perf_counter() - started.pop("t")
            if took > 1.0:
                logger.warning("vidu_s3: a generation-%s GC took %.1f s (%s collected)", info.get("generation"), took,
                               info.get("collected"))

    gc.callbacks.append(log_slow)
    if os.environ.get("VIDU_GC_FREEZE", "1") == "0":
        return
    import functools

    worker_module = importlib.import_module("sglang.multimodal_gen.runtime.managers.gpu_worker")
    forward = worker_module.GPUWorker.execute_forward

    @functools.wraps(forward)
    def execute_forward(self, batch, *args, **kwargs):
        t0 = time.perf_counter()
        result = forward(self, batch, *args, **kwargs)
        # A request that compiled (here: one over VIDU_GC_REFREEZE_S) leaves Dynamo's tracing garbage and new graph
        # modules behind; left to the collector, a realtime Avatar Pro session after the compile one stalled every
        # rank in a 3.8 s generation-2 collection (1.1M objects) on its last chunk. Collect and freeze again then.
        slow = time.perf_counter() - t0 > _GC_REFREEZE_S
        if not self.__dict__.get("_vidu_gc_frozen") or slow:
            self._vidu_gc_frozen = True
            t0 = time.perf_counter()
            gc.collect()
            gc.freeze()
            logger.info("vidu_s3: collected and froze %d objects in %.1f s", gc.get_freeze_count(),
                        time.perf_counter() - t0)
        return result

    worker_module.GPUWorker.execute_forward = execute_forward


def _install_quality_once() -> None:
    """Set a denoising stage's request quality only when it changes (VIDU_QUALITY_ONCE=0 keeps upstream's per call).

    ``_ViduS3DenoisingStage._set_quality`` runs at the start of every backbone and refine call: it walks the model's
    modules to mount or unmount the quality-gated CUDA fusions (and the B300 FA4 layers), ~25 ms of host time a stage
    on a realtime chunk while the cores wait for the stage's first graph. With the same quality as the stage's last
    call the walk finds nothing to change, so it is skipped."""
    if os.environ.get("VIDU_QUALITY_ONCE", "1") == "0":
        return
    import functools

    cls = importlib.import_module(_STAGES_MODULE)._ViduS3DenoisingStage
    set_quality = cls._set_quality
    if getattr(set_quality, "_vidu_once", False):
        return

    @functools.wraps(set_quality)
    def once(self, quality):
        if self.__dict__.get("_vidu_quality", object()) == quality:
            return None
        out = set_quality(self, quality)
        self.__dict__["_vidu_quality"] = quality
        return out

    once._vidu_once = True
    cls._set_quality = once


def _install_raw_frames_in_inference_mode() -> None:
    """Realtime raw-RGB output: split a chunk's frames in inference mode.

    The stages run under the platform's ``torch.inference_mode()``, so a chunk's output is an inference tensor, and
    the worker hands it to ``build_raw_rgb_frame_batches`` outside that mode, where ``list(output)`` unbinds it. On
    torch-neuronx that unbind raises "Inference tensors do not track version counter" for any device tensor that is
    not itself a view (CPU tensors and views pass), so a session fails at its first chunk. Inside inference mode the
    same unbind is fine; the frames are only read and converted to bytes there."""
    import functools

    import torch

    worker = importlib.import_module("sglang.multimodal_gen.runtime.managers.gpu_worker")
    build = worker.build_raw_rgb_frame_batches
    if getattr(build, "_vidu_inference", False):
        return

    @functools.wraps(build)
    def build_in_inference_mode(*args, **kwargs):
        with torch.inference_mode():
            return build(*args, **kwargs)

    build_in_inference_mode._vidu_inference = True
    worker.build_raw_rgb_frame_batches = build_in_inference_mode


def _install_fast_rgb24() -> None:
    """Realtime raw-RGB output: a chunk's [C, F, H, W] float frames to [F, H, W, C] uint8 bytes (VIDU_FAST_RGB=0 keeps
    upstream's).

    Upstream's ``(x * 255).clamp(0, 255).to(uint8).permute(1, 2, 3, 0).contiguous().cpu()`` runs on the output rank's
    device frames as eager ops: at 12 x 1376 x 768 the cast took 72 ms and the permute 53 ms of a ~0.9 s chunk, and
    copying the FP32 frames to the host instead took 104 ms (they are a non-contiguous view). ``nki_rgb`` does it as
    one kernel and copies only the uint8 frames (4.2 ms); frames on the host take one threaded pass. Same truncating
    conversion, same bytes."""
    if os.environ.get("VIDU_FAST_RGB", "1") == "0":
        return
    import torch

    video = importlib.import_module("sglang.multimodal_gen.runtime.realtime.video")
    if getattr(video._tensor_sample_to_rgb24_array, "_vidu_fast", False):
        return
    from sglang_neuron.diffusion.models.vidu_s3 import nki_rgb  # wraps the kernel at import, not per chunk

    def fast(sample):
        if sample.dtype == torch.uint8 and sample.dim() == 4:  # [F, H, W, 3], converted on the device already
            return sample.cpu().numpy()
        if sample.dim() == 3:
            sample = sample.unsqueeze(1)
        if sample.device.type != "cpu":
            return nki_rgb.rgb24(sample).numpy()
        before = torch.get_num_threads()
        torch.set_num_threads(int(os.environ.get("VIDU_RGB_THREADS", "24")))
        try:
            frames = sample.permute(1, 2, 3, 0)
            out = torch.empty(frames.shape, dtype=torch.uint8)
            out.copy_(frames.mul(255).clamp_(0, 255))
        finally:
            torch.set_num_threads(before)
        return out.numpy()

    fast._vidu_fast = True
    video._tensor_sample_to_rgb24_array = fast


def _install_stage_sync_debug() -> None:
    """Debug (VIDU_RT_SYNC=1): wait for the device after each Vidu stage and print the stage's time including its
    device work (the stage logs time only the host's launches). The device runs a rank's graphs in order, so a new
    one-element op read back waits for everything queued before it."""
    if os.environ.get("VIDU_RT_SYNC") != "1":
        return
    import functools
    import time

    import torch
    import torch.distributed as dist

    stages = importlib.import_module(_STAGES_MODULE)
    for name in ("ViduS3AudioEncodingStage", "ViduS3BackboneStage", "ViduS3RefineDecodeStage"):
        cls = getattr(stages, name)
        forward = cls.forward

        def timed(self, batch, server_args, _forward=forward, _name=name):
            t0 = time.perf_counter()
            out = _forward(self, batch, server_args)
            t1 = time.perf_counter()
            torch.ones(1, device="neuron").add_(1).item()
            t2 = time.perf_counter()
            if not dist.is_initialized() or dist.get_rank() == 0:
                print(f"VIDU_RT_SYNC {_name} chunk={getattr(batch, 'block_idx', None)} host={1e3 * (t1 - t0):.1f}ms "
                      f"device_tail={1e3 * (t2 - t1):.1f}ms total={1e3 * (t2 - t0):.1f}ms", flush=True)
            return out

        cls.forward = functools.wraps(forward)(timed)


def _install_replay_latents_on_device() -> None:
    """Keep the refine loop's replay latents (kept for a replay if the MP4 encoder fails) on the device: upstream
    copies each window's to the host, and on Neuron every device->host copy drains the queued graphs, once a window."""
    stages = importlib.import_module(_STAGES_MODULE)
    cls = stages.ViduS3RefineDecodeStage
    cls.forward = source_guard.with_substitutions(cls.forward, [
        ("replay_latents.append(z.cpu())", "replay_latents.append(z)"),
    ])


def _install_torch_rope() -> None:
    from sglang_neuron.diffusion.models.vidu_s3 import torch_ops

    rope = importlib.import_module(_ROPE_MODULE)
    for op in (torch_ops.video_rotary, torch_ops.temporal_rotary, torch_ops.apply_rotary):
        setattr(rope, op.__name__, op)
    torch_ops.install()


def _install_refiner_any_device() -> None:
    """Drop the refiner's CUDA-only device and NCCL checks; the rest of its __init__ is device-agnostic."""
    module = importlib.import_module(_REFINER_MODULE)
    cls = module.ViduS3DenseRefiner
    init = cls.__init__
    source_guard.check(init, _REFINER_INIT_MD5, f"{_REFINER_MODULE}.ViduS3DenseRefiner.__init__", __name__)
    source = textwrap.dedent(inspect.getsource(init))
    # Compiled at module level, a zero-argument super() has no __class__ cell.
    for old, new in ((_REFINER_CUDA_CHECK, ""), (_REFINER_NCCL_CHECK, ""),
                     ("super().__init__()", "super(ViduS3DenseRefiner, self).__init__()")):
        if source.count(old) != 1:
            raise RuntimeError(f"ViduS3DenseRefiner.__init__: {old.strip()!r} occurs {source.count(old)} times")
        source = source.replace(old, new)
    namespace: dict = {}
    exec(compile(source, inspect.getsourcefile(init), "exec"), vars(sys.modules[_REFINER_MODULE]), namespace)
    cls.__init__ = namespace["__init__"]


def _install_vae_tile_graphs_cuda_only() -> None:
    """Ask whether every tensor is on CUDA before asking CUDA whether it is capturing a graph."""
    cls = importlib.import_module(_VAE_MODULE).TileEncodeGraphs
    usable = cls.usable
    source_guard.check(usable, _VAE_USABLE_MD5, f"{_VAE_MODULE}.TileEncodeGraphs.usable", __name__)

    def cuda_only_usable(self, tensors):
        return all(t.is_cuda for t in tensors) and usable(self, tensors)

    cls.usable = cuda_only_usable


_REFINER_GROUPS = {}


def _refiner_groups(server_args, env="VIDU_REFINER_TP"):
    """``VIDU_REFINER_TP=<n>`` (default 4 on 32+ ranks, 0 = the backbone's groups): the refiner's own
    (TP, Ulysses) groups, TP ``n`` over consecutive ranks (one
    device's cores at ``n`` = 4) and Ulysses over the world / ``n`` ranks a stride ``n`` apart (one core a device).

    At the backbone's TP 8 x Ulysses 4 an Editing refiner window's two TP all-reduces a block are [2028, 4096] BF16,
    16 MB a rank over two devices: 37 of its 78 ms on the cores (146 collectives, profiled). TP 4 x Ulysses 8 halves
    the bytes and keeps them inside a device, for twice the refiner weights a rank."""
    import os

    import torch.distributed as dist

    value = os.environ.get(env)
    if value is None:
        # Default: only on the mesh it was measured on, 32 ranks with the backbone at TP 8 x Ulysses 4. There the
        # Ulysses groups [r, r + 4, ..., r + 28] take one core on each of the 8 devices, a replica-group shape the
        # LNC=2 runtime accepts (all cores of 1-2 linked devices, or one core a device); other strided layouts are
        # what use_ulysses_blocks avoids. On 8 ranks (TP 4 x Ulysses 2) an Avatar request fails in the runtime
        # ("Invalid NEFF, instruction, or input").
        measured = dist.get_world_size() == 32 and (server_args.tp_size or 1) == 8
        value = "4" if env == "VIDU_REFINER_TP" and measured else "0"
    degree = int(value)
    # The Pro variants run the Mini refiner too: on the Pro backbone's groups (TP 8 = one core on each of 8 devices) an
    # Avatar refiner window's four SP gathers / reduce-scatters a block take 0.65 ms each (202 ms a window, 72 ms of it
    # collectives), on these 0.06-0.11 ms (the Mini refiner: 168 ms, 26 ms).
    if degree <= 0 or (env != "VIDU_REFINER_TP" and not server_args.model_variant.endswith("-mini")):
        return None
    if degree not in _REFINER_GROUPS:
        from sglang.multimodal_gen.runtime.distributed import get_world_group
        from sglang.multimodal_gen.runtime.distributed.parallel_state import init_parallel_group_coordinator

        world = get_world_group()
        size = dist.get_world_size()
        if size % degree:
            raise ValueError(f"VIDU_REFINER_TP={degree} does not divide the {size} ranks")
        backend = dist.get_backend(world.device_group)
        tp = init_parallel_group_coordinator(
            group_ranks=[list(range(start, start + degree)) for start in range(0, size, degree)],
            local_rank=world.local_rank, backend=backend, parallel_mode="tensor")
        sp = init_parallel_group_coordinator(
            group_ranks=[list(range(start, size, degree)) for start in range(degree)],
            local_rank=world.local_rank, backend=backend, parallel_mode="vae_decode")
        _REFINER_GROUPS[degree] = tp, sp
    return _REFINER_GROUPS[degree]


def _install_bf16_tp_attention() -> None:
    """Load the Mini backbone and the refiner in BF16 (the INT8 GEMMs are CUDA kernels), attention sharded over TP."""
    from sglang_neuron.diffusion.models.vidu_s3 import tp_attention

    for module_name, (qualname, md5) in _ATTENTION_INIT_MD5.items():
        cls = getattr(importlib.import_module(module_name), qualname)
        source_guard.check(cls.__init__, md5, f"{module_name}.{qualname}.__init__", __name__)
    cls = importlib.import_module(_LOADER_MODULE).ViduS3TransformerLoader
    load_customized = cls.load_customized
    source_guard.check(load_customized, _LOADER_MD5, f"{_LOADER_MODULE}.ViduS3TransformerLoader.load_customized",
                       __name__)

    def neuron_load_customized(self, component_model_path, server_args, component_name):
        import torch

        from sglang.multimodal_gen.runtime.distributed import get_tp_group
        from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import dequantize_int8_linears

        tp = get_tp_group()
        groups = _refiner_groups(server_args, "VIDU_REFINER_TP" if component_name == "transformer_2"
                                 else "VIDU_BACKBONE_TP")
        if groups is None:
            model = load_customized(self, component_model_path, server_args, component_name)
        else:
            tp, sp = groups
            loader = importlib.import_module(_LOADER_MODULE)
            saved = loader.get_tp_group, loader.get_sp_group
            loader.get_tp_group, loader.get_sp_group = (lambda: tp), (lambda: sp)
            try:
                model = load_customized(self, component_model_path, server_args, component_name)
            finally:
                loader.get_tp_group, loader.get_sp_group = saved
        if server_args.model_variant.endswith("-mini") or component_name == "transformer_2":
            # On the host: SGLang moves the returned model to the device. (Pro's backbone is BF16, pro_bf16.)
            dequantize_int8_linears(model, torch.bfloat16)
            if tp.world_size > 1:
                tp_attention.shard(model, tp)
                from sglang_neuron.diffusion.models.vidu_s3 import fp8_mlp

                if component_name != "transformer_2" and fp8_mlp.backbone_enabled(server_args):
                    fp8_mlp.convert_backbone(model)
                from sglang_neuron.diffusion.models.vidu_s3 import sp_refiner

                if component_name == "transformer_2" and sp_refiner.enabled(
                        model, server_args.model_variant.endswith("-mini")):
                    sp_refiner.enable(model, tp)
            from sglang_neuron.diffusion.models.vidu_s3 import flash_attention, graphs

            if component_name == "transformer_2" and getattr(model, "_vidu_sp", None) is not None:
                model._vidu_refiner_blocks = graphs.refiner_block_graphs(server_args)

            if graphs.installed():
                flash_attention.use(model)
                from sglang_neuron.diffusion.models.vidu_s3 import caption_pad

                if caption_pad.enabled():
                    caption_pad.wrap_model(model)
        return model

    cls.load_customized = neuron_load_customized


_MINI_MODULE = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini"
#: ViduS3DenseBackbone.prepare_audio at fba287ba.
_PREPARE_AUDIO_MD5 = "c53442a43ee76d7f4008ed226f652197"


def _install_audio_upload_once() -> None:
    """Upload a request's Avatar audio features once, not each chunk's slice of them.

    The audio encoders run on the host (``_install_audio_encoders_on_host``), and ``prepare_audio`` copies each chunk's
    DAC and Wav2Vec slices to the device: two uploads a chunk, each of which drains the device queue (183 ms a chunk
    at TP8 x Ulysses4, the bulk of the backbone's eager time). This uploads the whole ``[T, C]`` features once per
    request, cast to the backbone dtype on the host as the slices were, and slices them on the device.
    """
    import torch

    cls = importlib.import_module(_MINI_MODULE).ViduS3DenseBackbone
    original = cls.prepare_audio
    source_guard.check(original, _PREPARE_AUDIO_MD5, f"{_MINI_MODULE}.ViduS3DenseBackbone.prepare_audio", __name__)
    mini = sys.modules[_MINI_MODULE]

    def prepare_audio(self, request, chunk):
        dac_ref, speech_ref = request.audio_ref, request.speech_cond
        held = self.__dict__.get("_neuron_audio")
        if held is None or held[0] is not dac_ref or held[1] is not speech_ref:
            features = []
            for value, channels in ((dac_ref, self.dac_channels), (speech_ref, self.speech_channels)):
                if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                    raise ValueError(f"Mini requires aligned DAC and Wav2Vec features shaped [1,{channels},T]")
                features.append(value[0].T.to(dtype=self.dtype))
            dac, speech = features
            if len(dac) != len(speech):
                raise ValueError("DAC and Wav2Vec must be aligned to the same token grid")
            both = torch.cat((dac, speech), dim=-1).contiguous().to(self.device)
            held = self.__dict__["_neuron_audio"] = (dac_ref, speech_ref, both)
        both = held[2]
        count = mini.HEAD_AUDIO if chunk == 0 else mini.BODY_AUDIO
        if len(both) != count:
            start = 0 if chunk == 0 else mini.HEAD_AUDIO + (chunk - 1) * mini.BODY_AUDIO
            if (len(both) - mini.HEAD_AUDIO) % mini.BODY_AUDIO or len(both) < start + count:
                raise ValueError(f"Chunk {chunk} needs {count} audio tokens or an aligned 8+25N timeline")
            both = both[start : start + count]
        return both[:, : self.dac_channels], both

    cls.prepare_audio = prepare_audio


def _install_text_encoder_tp_fold() -> None:
    cls = importlib.import_module(_LOADER_MODULE).ViduS3TextLoader
    load_customized = cls.load_customized
    name = f"{_LOADER_MODULE}.ViduS3TextLoader.load_customized"
    source_guard.check(load_customized, _TEXT_LOADER_MD5, name, __name__)
    device = source_guard.with_substitutions(load_customized, [(_TEXT_FOLD, _TEXT_FOLD_TP)])
    # T5Gemma whole on the host of every rank, outside SGLang's residency manager.
    host = source_guard.with_substitutions(load_customized, [
        ("fold = fold_text_encoder(server_args)", "fold = False"),
        ("not fold and server_args.explicit_residency_mode(component_name) is None", "True")])

    def load(self, component_model_path, server_args, component_name):
        if not text_encoder_on_host(server_args):
            model = device(self, component_model_path, server_args, component_name)
            if text_embedding_on_host():
                model.encoder.embed_tokens = _HostEmbedding(model.encoder.embed_tokens)
            from sglang_neuron.diffusion.models.vidu_s3 import text_fp8

            if text_fp8.enabled(server_args):
                text_fp8.convert(model, server_args)
            return model
        global _text_on_host
        _text_on_host = True
        return host(self, component_model_path, server_args, component_name)

    cls.load_customized = load
    _run_text_encoder_outside_residency()


_text_on_host = False


def text_embedding_on_host() -> bool:
    """``VIDU_TEXT_EMBEDDING_HOST`` (default on): with T5Gemma on the device, its 256000 x 3584 token table (1.8 GB,
    whole on every core) stays on the host; a prompt's lookup is a few MB."""
    return os.environ.get("VIDU_TEXT_EMBEDDING_HOST", "1") == "1"


class _HostEmbedding(torch.nn.Module):
    """An ``nn.Embedding`` whose table ``.to()`` does not move: looked up on the host, the rows sent to the device of
    ``weight``, an empty anchor that does move (the text stage places the tokens by it)."""

    def __init__(self, embedding: torch.nn.Embedding):
        super().__init__()
        self.__dict__["table"] = embedding.weight.detach().cpu()
        self.padding_idx = embedding.padding_idx
        self.register_buffer("weight", torch.empty(0, dtype=embedding.weight.dtype), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(ids.cpu(), self.table, self.padding_idx).to(self.weight.device)


def text_encoder_on_host(server_args) -> bool:
    """``VIDU_TEXT_ENCODER_HOST`` (default off): T5Gemma whole on the host of every rank. A new prompt's encode there
    costs ~1.9 s against 0.23 s on the device; one-device Avatar Mini fits it on the device with its MLP in FP8
    (``text_fp8``) and the refiner's block graphs (``graphs.refiner_block_graphs``): 8.90 -> 7.17 s a new prompt."""
    return os.environ.get("VIDU_TEXT_ENCODER_HOST", "0") == "1"


def _run_text_encoder_outside_residency() -> None:
    """Encode on the host module as loaded: SGLang's residency manager has no host-execution mode, and on its use
    it moves the resident T5Gemma to the NeuronCore (17 GB, a one-device replica's whole HBM)."""
    import contextlib

    cls = importlib.import_module(_STAGES_MODULE).ViduS3TextEncodingStage
    use, finish = cls.use_declared_component, cls.finish_unused_declared_component

    def use_declared_component(self, *, component_name, module=None, **kwargs):
        if component_name == "text_encoder" and _text_on_host:
            return contextlib.nullcontext(module)
        return use(self, component_name=component_name, module=module, **kwargs)

    def finish_unused_declared_component(self, *, component_name, module=None):
        if component_name != "text_encoder" or not _text_on_host:
            finish(self, component_name=component_name, module=module)

    cls.use_declared_component = use_declared_component
    cls.finish_unused_declared_component = finish_unused_declared_component


def _install_refiner_host_noise() -> None:
    import torch

    cls = importlib.import_module(_REFINER_MODULE).ViduS3DenseRefiner
    infer = cls.infer
    source_guard.check(infer, _REFINER_INFER_MD5, f"{_REFINER_MODULE}.ViduS3DenseRefiner.infer", __name__)
    from sglang_neuron.diffusion.models.vidu_s3 import interleave

    substitutions = _REFINER_NOISE
    if interleave.refiner_noise_enabled():
        # The frame's noise from the request's single upload (interleave), not one upload a frame.
        module = importlib.import_module(_REFINER_MODULE)
        module._vidu_refiner_noise = interleave.refiner_noise
        substitutions = (*_REFINER_NOISE[:2], (
            "frame.copy_(0.5 * frame + 0.5 * noise)",
            "frame.copy_(0.5 * frame + 0.5 * _vidu_refiner_noise(noise_seed, noise, frame.device, "
            "(seed, first_new, offset, new.shape[2]) if avatar else None))"))
    from sglang_neuron.diffusion.models.vidu_s3 import upscale_ahead

    if upscale_ahead.enabled():
        # The window's upscaled latent from the loop's up-front split upscale (upscale_ahead).
        importlib.import_module(_REFINER_MODULE)._vidu_upscaled = upscale_ahead.upscaled
        substitutions = (*substitutions, ("state = self.upscaler(window)", "state = _vidu_upscaled(self, window, start)"))
    rebuilt = source_guard.with_substitutions(inspect.unwrap(infer), substitutions, decorators=("@torch.inference_mode()\n",))
    cls.infer = torch.inference_mode()(rebuilt)


def _install_audio_encoders_on_host() -> None:
    cls = importlib.import_module(_LOADER_MODULE).ViduS3AudioLoader
    load_customized = cls.load_customized
    source_guard.check(load_customized, _AUDIO_LOADER_MD5, f"{_LOADER_MODULE}.ViduS3AudioLoader.load_customized",
                       __name__)
    cls.load_customized = source_guard.with_substitutions(load_customized, _AUDIO_ON_HOST)


def _install_vae_encode_over_ulysses_group() -> None:
    """Shard the video VAE's encoder over the Ulysses group rather than the whole replica; the decoder stays on it.

    ``ViduS3VideoCodec`` splits each encode and decode into strips, one per rank of its group, each with a halo of
    neighboring latents: 1 to encode, 4 to decode. SGLang gives it every TP and Ulysses rank: 4 on its default four
    GPUs, 32 at TP8 x Ulysses4, where a 512-pixel-wide image is 32 latent columns, an encode strip is one column, and
    its halo no longer covers the encoder's reach (an Editing reference encodes 0.30 rel-L2 from the one-rank encode,
    0.14 over 8 ranks; the 512 x 288 Editing example is 22.15 dB from the CPU run, 28.33 dB with the encoder over 4).
    The decoder's 4-latent halo holds over 32 ranks (28.31 dB), where it decodes a window 1.8x faster than over 4.
    """
    cls = importlib.import_module(_LOADER_MODULE).ViduS3VAELoader
    load_customized = cls.load_customized
    source_guard.check(load_customized, _VAE_LOADER_MD5, f"{_LOADER_MODULE}.ViduS3VAELoader.load_customized", __name__)
    load_over_sp = source_guard.with_substitutions(load_customized, [(_VAE_GROUP, _VAE_GROUP_SP)])

    def neuron_load_customized(self, component_model_path, server_args, component_name):
        from sglang.multimodal_gen.runtime.distributed.parallel_state import get_decode_parallel_group_coordinator

        model = load_over_sp(self, component_model_path, server_args, component_name)
        model.decode_group = get_decode_parallel_group_coordinator().device_group
        return model

    cls.load_customized = neuron_load_customized
    codec = importlib.import_module(_VAE_MODULE_FULL).ViduS3VideoCodec
    decode_chunk = codec.decode_chunk
    source_guard.check(decode_chunk, _VAE_DECODE_MD5, f"{_VAE_MODULE_FULL}.ViduS3VideoCodec.decode_chunk", __name__)
    codec.decode_chunk = source_guard.with_substitutions(decode_chunk, _VAE_DECODE_GROUP)
