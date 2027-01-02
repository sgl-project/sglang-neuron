# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Base audio-video generation on Neuron: every rank runs :meth:`NeuronMagi2Model.generate` in lockstep.

- Conditioning: rank 0 encodes the optional first frame and the reference images / videos / audios on the host, as
  SGLang's Magi2BaseReferenceStage (the Wan2.2 VAE encoder, the EAR VAE encoder), and broadcasts the latents.
- Text: rank 0 encodes the prompt (with the references' images and videos) with SGLang's MAGI-2 Base Qwen3.5-27B
  encoder (block 61's features, on the host) and broadcasts the features.
- Denoising: SGLang's MAGI-2 Base sampling (its seeded noise, Euler schedule, packed sequence and coordinates, the
  clean first frame and references) with the Neuron DiT (:class:`Magi2NeuronDiT`, TP 8 x Ulysses 8 over the 64 cores).
- Decoding: the 64 ranks decode the video with SGLang's TurboVAED, spatially sharded (:class:`ShardedTurboDecoder`);
  rank 0 decodes the audio with its EAR VAE, the Oobleck upsampler on its core (:class:`NeuronEarDecoder`).
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang_neuron.diffusion.models.magi2.dit import Magi2NeuronDiT
from sglang_neuron.diffusion.models.magi2.ear import NeuronEarDecoder
from sglang_neuron.diffusion.models.magi2.vae import ShardedTurboDecoder

logger = logging.getLogger(__name__)

_AUDIO_RATE, _AUDIO_HOP = 44100, 1024
_VAE_STRIDE = (4, 16, 16)
#: prompts whose text features are kept (oldest dropped first)
_TEXT_CACHE_SIZE = 16
#: the rank that decodes the audio on its cores: one without an encoder (the Wan2.2 encoder is on ranks 0-7, the EAR
#: encoder on 8-15) and off device 0, whose ranks hold the most (rank 0 also keeps the host stages); its samples go to
#: rank 0
AUDIO_RANK = 16
#: BF16 experts with Cache-DiT past these rows (540p with a reference image): a rank's HBM holds the decoders' graphs
#: and the next request's activations but not the Cache-DiT state and the decoders' weights as well (720p: its second
#: request runs out), so the state waits on the host between steps, the video decoder's weights between requests,
#: and the audio decodes there (~3 s against ~0.2 s)
OFFLOAD_ROWS_BF16 = 62464
#: host threads for rank 0's host stages (text encoder, VAE decoders); the workers run 1 otherwise
_HOST_THREADS = int(os.environ.get("MAGI2_HOST_THREADS", str(max(1, (os.cpu_count() or 2) // 2))))


@contextlib.contextmanager
def _host_threads():
    """Rank 0's host stage at :data:`_HOST_THREADS` torch threads, then back to the worker's count."""
    before = torch.get_num_threads()
    torch.set_num_threads(_HOST_THREADS)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _broadcast_tensor(t: torch.Tensor | BaseException | None, src: int = 0) -> torch.Tensor:
    """Rank ``src``'s host tensor on every rank (shape and dtype sent first). ``src`` passes the exception it hit
    instead, and every rank raises it: no rank is left waiting in the broadcast."""
    rank = dist.get_rank()
    meta = [None]
    if rank == src:
        meta = [("error", f"{type(t).__name__}: {t}") if isinstance(t, BaseException)
                else ("ok", (tuple(t.shape), t.dtype))]
    dist.broadcast_object_list(meta, src=src)
    status, payload = meta[0]
    if status == "error":
        if rank == src:
            raise t
        raise RuntimeError(f"rank {src} failed: {payload}")
    shape, dtype = payload
    if rank != src:
        t = torch.empty(shape, dtype=dtype)
    dist.broadcast(t, src=src)
    return t


def _broadcast_object(obj, src: int = 0):
    """Rank ``src``'s picklable ``obj`` (host tensors included) on every rank; an exception ``src`` passes is raised
    on every rank."""
    rank = dist.get_rank()
    meta = [None]
    if rank == src:
        meta = [("error", f"{type(obj).__name__}: {obj}") if isinstance(obj, BaseException) else ("ok", obj)]
    dist.broadcast_object_list(meta, src=src)
    status, payload = meta[0]
    if status == "error":
        if rank == src:
            raise obj
        raise RuntimeError(f"rank {src} failed: {payload}")
    return payload


def _raise_together(error: BaseException | None, src: int = 0) -> None:
    """A barrier that also carries rank ``src``'s error: every rank raises when ``src`` failed (in place of a
    ``dist.barrier`` after work only ``src`` does, where its failure would leave the others waiting)."""
    meta = [None if error is None else f"{type(error).__name__}: {error}"] if dist.get_rank() == src else [None]
    dist.broadcast_object_list(meta, src=src)
    if meta[0] is not None:
        if error is not None:
            raise error
        raise RuntimeError(f"rank {src} failed: {meta[0]}")


#: MAGI2_WARMUP's shapes: (width, height, frames, fps) of SGLang's MAGI-2 Base requests (the cookbook's 540p: 16:9,
#: 10 s at 12.5 fps)
WARMUP_SHAPES = {"540p": (896, 512, 125, 12.5)}


class NeuronMagi2Model:
    """MAGI-2 Base (``sand-ai/MAGI-2``: ``base``, ``text_encoder``, ``turbo_vae``, ``ear_vae`` folders, and ``vae``
    for a first frame or visual references) on Neuron."""

    def __init__(self, model_path: str, device):
        self.model_path = model_path
        self.device = device
        self.rank = dist.get_rank()
        self.is_output_rank = self.rank == 0
        self.audio_sample_rate = _AUDIO_RATE
        t0 = time.perf_counter()
        self.dit = Magi2NeuronDiT(os.path.join(model_path, "base"), device)
        self.encoder = self.processor = self.turbo_vae = self.ear_vae = self._wan_encoder = None
        self.front = self.text_encoder = self.condition_encoder = None
        self._text_cache: dict[str, torch.Tensor] = {}
        on_device = torch.device(device).type != "cpu"
        # the text encoder on the devices with FP8 experts; with BF16 experts its ~0.84 GB a rank (and its graphs)
        # leave no room for the decoders' graphs at 540p, so it runs on rank 0's host. MAGI2_DEVICE_TEXT: A/B only
        if on_device and os.environ.get("MAGI2_DEVICE_TEXT", "1" if self.dit.fp8 else "0") == "1":
            from sglang_neuron.diffusion.models.magi2.text_encoder import NeuronTextEncoder

            # the language model on every rank (TP 8 x PP 8); rank 0's host keeps the embedding and vision tower
            self.text_encoder = NeuronTextEncoder(os.path.join(model_path, "text_encoder"), device, self.dit.mesh)
        if self.is_output_rank:
            self._load_host_components()
        if on_device and os.environ.get("MAGI2_DEVICE_ENCODERS", "1") == "1":
            from sglang_neuron.diffusion.models.magi2.encoders import NeuronConditionEncoder

            # every rank (it builds the band groups): the Wan2.2 encoder on ranks 0-7, the EAR encoder on 8-15
            self.condition_encoder = NeuronConditionEncoder(model_path, device)
        self.video_decoder = self.audio_decoder = None
        self._offload = False  # the request's HBM offloads (see OFFLOAD_ROWS_BF16)
        if on_device:
            self.video_decoder = ShardedTurboDecoder(self.turbo_vae or self._load_turbo_vae(), self.dit.mesh, device)
            if self.rank == AUDIO_RANK:
                self.audio_decoder = NeuronEarDecoder(self._load_ear_vae(), device)
        dist.barrier()
        logger.info("MAGI-2 rank %d loaded in %.1f s", self.rank, time.perf_counter() - t0)
        self._warmed: set = set()
        if on_device:
            self.warmup([s for s in os.environ.get("MAGI2_WARMUP", "540p").split(",") if s])

    # inference_mode, as the server's requests run: a tensor made under no_grad carries the autograd dispatch keys,
    # which Dynamo guards on, so a request would trace every graph again
    @torch.inference_mode()
    def warmup(self, names: list[str]) -> None:
        """Compile and run every graph of a text-to-audio-video request of each named shape (WARMUP_SHAPES): the text
        encoder, the DiT with Cache-DiT on (its graphs and the full layers both), the video and audio decoders; then
        :func:`graphs.freeze`, so a request of another shape is refused instead of compiling while serving. The NEFF
        cache keeps the graphs: a later start loads them and runs one request a shape. ``MAGI2_WARMUP`` lists the
        shapes (``540p`` by default; empty: no warmup and no freeze)."""
        if not names:
            return
        from sglang_neuron.diffusion.models.magi2 import graphs
        from sglang_neuron.diffusion.models.magi2.cache_dit import CacheDitSettings

        for name in names:
            if name not in WARMUP_SHAPES:
                raise ValueError(f"MAGI2_WARMUP: unknown shape {name!r} (known: {', '.join(WARMUP_SHAPES)})")
            width, height, num_frames, fps = WARMUP_SHAPES[name]
            t0 = time.perf_counter()
            cache = CacheDitSettings.resolve(True, None, 16, num_layers=len(self.dit.layers), fp8=self.dit.fp8)
            self.generate("A warmup.", height=height, width=width, num_frames=num_frames, fps=fps, num_steps=16,
                          seed=0, flow_shift=7.0, audio_shift=3.0, cache_dit=cache)
            self._text_cache.clear()
            self._warmed.add((height, width, num_frames, float(fps)))
            logger.info("MAGI-2 warmup %s (%dx%d, %d frames at %g fps) in %.1f s", name, width, height, num_frames, fps,
                        time.perf_counter() - t0)
        graphs.freeze()

    def _load_host_components(self) -> None:
        from pathlib import Path

        from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_text import (
            _Magi2BaseTextEncoder,
        )
        from transformers import AutoProcessor, Qwen3_5Model

        text_path = os.path.join(self.model_path, "text_encoder")
        if self.text_encoder is not None:
            from sglang_neuron.diffusion.models.magi2.text_encoder import load_host_front

            self.front = load_host_front(text_path)
        else:
            model = Qwen3_5Model.from_pretrained(text_path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True)
            self.encoder = _Magi2BaseTextEncoder(model).eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(text_path, local_files_only=True)
        self.turbo_vae = self._load_turbo_vae()
        self.ear_vae = self._load_ear_vae()

    def _wan(self):
        """The Wan2.2 VAE encoder (first frames and visual references), loaded on rank 0's first use."""
        if self._wan_encoder is None:
            from pathlib import Path

            from unittest import mock

            from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import Magi2BaseWanLoader
            from sglang.multimodal_gen.runtime.models.vaes import wanvae

            # one rank's encoder, not SP-parallel: its constructor reads SGLang's SP group, which the Neuron model
            # does not use (and which is absent outside the server)
            with mock.patch.object(wanvae, "get_sp_world_size", lambda: 1), \
                    mock.patch.object(wanvae, "get_sp_parallel_rank", lambda: 0):
                self._wan_encoder = Magi2BaseWanLoader.load_vae(Path(self.model_path) / "vae").eval()
        return self._wan_encoder

    def _load_ear_vae(self):
        from pathlib import Path

        from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import Magi2EarLoader

        return Magi2EarLoader.load_vae(Path(self.model_path) / "ear_vae").eval()

    def _load_turbo_vae(self):
        from pathlib import Path

        from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import Magi2BaseTurboLoader

        return Magi2BaseTurboLoader.load_vae(Path(self.model_path) / "turbo_vae").eval()

    # stages

    @torch.no_grad()
    def _encode_conditions(self, image, groups: list[dict], *, width: int, height: int) -> dict:
        """The first frame's and the references' latents on every rank, as SGLang's Magi2BaseReferenceStage:
        ``{"first_frame": [C, 1, h, w] | None, "ref_images": [...], "ref_videos": [...], "ref_audios": [...],
        "audio_parents": [...]}`` (host fp32). Rank 0 encodes on the host and broadcasts."""
        if image is None and not groups:
            return {}
        if self.condition_encoder is not None:
            return self.condition_encoder.encode(image, groups, width=width, height=height)
        conditions = None
        if self.is_output_rank:
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import base_media
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_references import (
                Magi2BaseReferenceStage,
                _decode_visual_item,
            )

            def visual(kind, item):
                decoded = _decode_visual_item(kind, item, width, height, None)
                return Magi2BaseReferenceStage._encode_visual_item(self._wan(), kind, decoded, torch.device("cpu"))

            try:
                images, videos, audios, parents = base_media.split_groups(groups)
                with _host_threads():
                    conditions = {
                        "first_frame": None if image is None else visual("first_frame", image),
                        "ref_images": [visual("ref_image", path) for path in images],
                        "ref_videos": [visual("ref_video", path) for path in videos],
                        "ref_audios": [
                            self.ear_vae.encode(torch.from_numpy(base_media.load_reference_audio(
                                path, own_track=parent >= 0 and videos[parent] == path))).float().contiguous()
                            for path, parent in zip(audios, parents)],
                        "audio_parents": parents,
                    }
            except Exception as error:  # every rank raises it (the others wait in the broadcast)
                conditions = error
        return _broadcast_object(conditions)

    @torch.no_grad()
    def _encode_text(self, prompt: str, groups: list[dict] = ()) -> torch.Tensor:
        """The prompt's Qwen features [n, 5120] bf16 on every rank (the references' images and videos in the
        prompt); a repeated text-only prompt reuses its features, as SGLang's MAGI-2 text cache does."""
        cached = None if groups else self._text_cache.get(prompt)
        if cached is not None:
            return cached
        if self.text_encoder is not None:
            features = self._encode_text_device(prompt, groups)
        else:
            features = self._encode_text_host(prompt, groups)
        if not groups:
            if len(self._text_cache) >= _TEXT_CACHE_SIZE:
                self._text_cache.pop(next(iter(self._text_cache)))
            self._text_cache[prompt] = features
        return features

    def _encode_text_device(self, prompt: str, groups) -> torch.Tensor:
        """Rank 0's host: the embeddings (with the references' vision features) and the M-RoPE positions; every rank:
        the language model, which leaves the features on every rank."""
        inputs = None
        if self.is_output_rank:
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_encoding import (
                _prompt_inputs,
            )
            from sglang_neuron.diffusion.models.magi2.text_encoder import prepare_inputs

            try:
                raw, start = _prompt_inputs(self.processor, prompt, list(groups))
                with _host_threads():
                    embeds, positions = prepare_inputs(self.front, raw)
                inputs = (embeds.to(torch.bfloat16).contiguous(), positions.contiguous(), start)
            except Exception as error:  # every rank raises it (the others wait in the broadcast)
                inputs = error
        inputs = _broadcast_object(inputs)
        embeds, positions, start = inputs
        hidden = self.text_encoder.encode(embeds, positions)
        features = hidden[start:].to(torch.bfloat16).contiguous()
        _raise_together(None if torch.isfinite(features).all() else
                        ValueError("MAGI-2 received nonfinite Qwen features"))
        return features

    def _encode_text_host(self, prompt: str, groups) -> torch.Tensor:
        features = None
        if self.is_output_rank:
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_encoding import (
                _prompt_inputs,
            )

            try:
                inputs, start = _prompt_inputs(self.processor, prompt, list(groups))
                with _host_threads():
                    hidden = self.encoder(**inputs)
                features = hidden[0, start:].to(torch.bfloat16).contiguous()
                if not torch.isfinite(features).all():
                    raise ValueError("MAGI-2 received nonfinite Qwen features")
            except Exception as error:  # every rank raises it (the others wait in the broadcast)
                features = error
        return _broadcast_tensor(features)

    @torch.no_grad()
    def _denoise(self, text: torch.Tensor, conditions: dict, *, height: int, width: int, num_frames: int, fps: float,
                 steps: int, seed: int, flow_shift: float, audio_shift: float, step_seconds: list[float],
                 cache_dit=None):
        """SGLang's MAGI-2 Base sampling (Magi2BasePreparationStage + Magi2BaseDenoisingStage, the references
        grouped with their modality as its default quality does) with the Neuron DiT: (video latent [C, T, H, W],
        audio latent [A, C]) fp32."""
        from sglang.multimodal_gen.configs.sample.magi2 import base_decoded_frames
        from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
            MAGI2_MODALITY_AUDIO,
            MAGI2_MODALITY_TEXT,
            MAGI2_MODALITY_VIDEO,
            sinusoidal_embedding_1d,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
            Magi2EulerScheduler,
            _clip_seconds,
            _coordinates,
            _generator,
            _reference_rows,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.preparation import (
            latent_grid,
        )

        arch = self.dit.arch
        grid = latent_grid(height=height, width=width, frames=base_decoded_frames(num_frames, fps),
                           vae_stride=_VAE_STRIDE)
        audio_len = math.ceil(num_frames / fps * _AUDIO_RATE / _AUDIO_HOP)
        rng_video, rng_audio = (_generator(seed, s) for s in ("base_video", "base_audio"))
        video = torch.randn((1, arch.video_in_channels, *grid), dtype=torch.float32, generator=rng_video)[0]
        audio = torch.randn((1, audio_len, arch.audio_in_channels), dtype=torch.float32, generator=rng_audio)[0]
        scheduler = Magi2EulerScheduler(steps, flow_shift, audio_shift)

        channels = video.shape[0]
        v = math.prod(grid)
        first_frame = conditions.get("first_frame")
        if first_frame is not None:
            if first_frame.shape != video[:, :1].shape:
                raise ValueError("MAGI-2 first frame must match the video latent grid")
            first_frame = first_frame.float()
            video = torch.cat((first_frame, video[:, 1:]), dim=1)
        seconds = _clip_seconds(tuple(grid), audio_len, fps)
        refs = list(_reference_rows(conditions, text.shape[0], seconds)) if conditions else []
        text_len = text.shape[0]
        valid = v + audio_len + text_len + sum(len(rows) for _, rows, _ in refs)
        pad = -valid % self.dit.size
        coords = _coordinates(tuple(grid), audio_len, text_len, pad, torch.device("cpu"), refs, fps=fps,
                              seconds=seconds, group_by_modality=bool(refs))
        total = valid + pad
        if total > self.dit.max_rows:
            raise ValueError(f"MAGI-2 on Neuron: this request is {total} rows (video, audio, text and references), "
                             f"more than the {self.dit.max_rows} that fit with "
                             f"{'FP8' if self.dit.fp8 else 'BF16'} experts")
        text = F.pad(text, (0, 0, 0, pad))
        x = torch.zeros(total, arch.audio_in_channels)
        modality = torch.full((total,), MAGI2_MODALITY_TEXT, dtype=torch.long)
        # the rows: video, its references, audio, its references, text, padding
        audio_start = v + sum(len(rows) for tag, rows, _ in refs if tag == MAGI2_MODALITY_VIDEO)
        audio_end = audio_start + audio_len
        modality[:v] = MAGI2_MODALITY_VIDEO
        modality[audio_start:audio_end] = MAGI2_MODALITY_AUDIO
        # only the generated rows take the noisy times: the first frame and the references the clean one
        time_ids = modality.clone()
        if first_frame is not None:
            time_ids[:v // grid[0]] = MAGI2_MODALITY_TEXT
        cursor = {MAGI2_MODALITY_VIDEO: v, MAGI2_MODALITY_AUDIO: audio_end}
        for tag, rows, _ in refs:
            x[cursor[tag]:cursor[tag] + len(rows), :rows.shape[1]] = rows
            modality[cursor[tag]:cursor[tag] + len(rows)] = tag
            cursor[tag] += len(rows)
        times = torch.stack((scheduler.video[:-1], scheduler.audio[:-1], torch.zeros(steps)), dim=1)
        features = sinusoidal_embedding_1d(arch.time_channel_dim, times * 1000.0)
        plan = self.dit.prepare_step_plan(text, coords, modality, valid)
        cache = None
        self._offload = cache_dit is not None and not self.dit.fp8 and total > OFFLOAD_ROWS_BF16
        if cache_dit is not None and plan.sol_from is not None and not self.dit.fp8:
            # measured at 720p: the dense and Sol layer graphs and the Cache-DiT graphs do not fit next to BF16
            # experts (the first request runs out of HBM), with the Cache-DiT state on the host
            raise ValueError("MAGI-2 on Neuron: Cache-DiT with Sol attention does not fit with BF16 experts (use the "
                             "FP8 checkpoint, or one of the two)")
        if cache_dit is not None:
            from sglang_neuron.diffusion.models.magi2.cache_dit import Magi2NeuronCacheDiT

            cache = Magi2NeuronCacheDiT(cache_dit, self.device, host_state=self._offload)
            cache.begin(steps)
        try:
            for i in range(steps):
                t0 = time.perf_counter()
                x[:v, :channels] = video.flatten(1).T
                x[audio_start:audio_end] = audio
                time_features = features[i].index_select(0, time_ids)
                time_features[valid:] = 0
                velocity = self.dit(x, time_features=time_features, step_plan=plan, cache_dit=cache, step=i)
                video, audio = scheduler.step(i, video, audio, velocity[:v, :channels].T.reshape_as(video),
                                              velocity[audio_start:audio_end])
                if first_frame is not None:
                    video[:, :1] = first_frame
                step_seconds.append(time.perf_counter() - t0)
        finally:
            if cache is not None:
                cache.end()
        return video, audio

    @torch.no_grad()
    def _decode(self, video: torch.Tensor, audio: torch.Tensor, fps: float):
        """Every rank (the video decode is sharded): rank 0's (frames [T, H, W, 3] uint8, audio [samples, 2] fp32), as
        SGLang's Magi2BaseDecodingStage; (None, None) on the other ranks."""
        from sglang.multimodal_gen.configs.models.vaes.base import get_channelwise_decode_scale_and_shift
        from sglang.multimodal_gen.configs.models.vaes.magi2 import Magi2VideoVAEConfig
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_decoding import (
            _video_frames,
        )

        # the base decoder rounds the latent to the VAE's dtype before the fp32 denormalization
        vae = self.video_decoder.vae if self.video_decoder is not None else self.turbo_vae
        z = video.unsqueeze(0).to(next(vae.parameters()).dtype)
        scale, shift = get_channelwise_decode_scale_and_shift(Magi2VideoVAEConfig().arch_config, z.device,
                                                              torch.float32)
        z = (z / scale + shift).to(z.dtype)
        if self.video_decoder is not None and not self.dit.fp8:
            # BF16 experts leave the device decoder little HBM: the denoising loop's freed activations stay in
            # torch-neuronx's caching allocator (720p: eleven idle 168 MiB segments, the decoder graph's own
            # allocation), out of the runtime's reach until released
            import torch_neuronx  # noqa: F401  (torch.neuron)

            torch.neuron.empty_cache()
        t0 = time.perf_counter()
        video_error = None
        if self.video_decoder is not None:
            try:
                pixels = self.video_decoder.decode(z, output=self.is_output_rank)
            except Exception as error:  # rank 0's own part: it still joins the audio broadcast below
                if not self.is_output_rank:
                    raise
                video_error = error
        elif self.is_output_rank:
            with _host_threads():
                pixels = self.turbo_vae.decode(z, group=None, return_uint8_thwc=True)
        if self.video_decoder is not None and self._offload:
            self.video_decoder.park()
            torch.neuron.empty_cache()  # their HBM back to the runtime
        self.video_decode_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        if self.video_decoder is not None:
            # AUDIO_RANK's cores decode; its samples (or its error) reach every rank
            samples = None
            if self.rank == AUDIO_RANK:
                try:
                    with _host_threads() if self._offload else contextlib.nullcontext():
                        samples = self.audio_decoder.decode(audio, host=self._offload).float().contiguous()
                except Exception as error:  # noqa: BLE001 - raised on every rank by the broadcast
                    samples = error
            samples = _broadcast_tensor(samples, src=AUDIO_RANK)
        if not self.is_output_rank:
            return None, None
        if video_error is not None:
            raise video_error
        if self.video_decoder is None:
            with _host_threads():
                samples = self.ear_vae.decode(audio).float().cpu()
        self.audio_decode_seconds = time.perf_counter() - t0
        return _video_frames(pixels, fps), samples.numpy()

    @torch.no_grad()
    def generate(self, prompt: str, *, height: int, width: int, num_frames: int, fps: float, num_steps: int,
                 seed: int, flow_shift: float, audio_shift: float, image=None, reference_groups=None, cache_dit=None):
        """``image``: the first frame (a path or an image), ``reference_groups``: SGLang's MAGI-2 reference
        groups (rank 0 parses and checks them, probing the files); ``cache_dit``: a ``cache_dit.CacheDitSettings`` or
        None."""
        from sglang_neuron.diffusion.models.magi2 import graphs

        if graphs.frozen() and (height, width, num_frames, float(fps)) not in self._warmed:
            warmed = ", ".join(f"{w}x{h} {n} frames at {f:g} fps" for h, w, n, f in sorted(self._warmed))
            raise ValueError(f"MAGI-2 on Neuron: {width}x{height}, {num_frames} frames at {fps:g} fps was not "
                             f"warmed up (this server serves {warmed}; MAGI2_WARMUP sets the shapes)")
        metrics = {"denoise_step_seconds": []}
        t0 = time.perf_counter()
        groups = []
        if reference_groups:
            if self.is_output_rank:
                from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
                    base_media,
                )

                try:
                    groups = base_media.parse_groups(reference_groups)
                except Exception as error:
                    groups = error
            groups = _broadcast_object(groups)
        conditions = self._encode_conditions(image, groups, width=width, height=height)
        tc = time.perf_counter()
        text = self._encode_text(prompt, groups)
        t1 = time.perf_counter()
        video, audio = self._denoise(text, conditions, height=height, width=width, num_frames=num_frames, fps=fps,
                                     steps=num_steps, seed=seed, flow_shift=flow_shift, audio_shift=audio_shift,
                                     step_seconds=metrics["denoise_step_seconds"], cache_dit=cache_dit)
        t2 = time.perf_counter()
        error = None
        try:
            frames, samples = self._decode(video, audio, fps)
        except Exception as e:  # rank 0's frames / audio decode: raised on every rank below
            if not self.is_output_rank:
                raise
            error, frames, samples = e, None, None
        _raise_together(error)
        t3 = time.perf_counter()
        metrics.update(condition_encode_seconds=tc - t0, text_encode_seconds=t1 - tc, denoise_seconds=t2 - t1,
                       decode_seconds=t3 - t2)
        if self.is_output_rank:
            metrics.update(video_decode_seconds=self.video_decode_seconds,
                           audio_decode_seconds=self.audio_decode_seconds)
        return frames, samples, metrics
