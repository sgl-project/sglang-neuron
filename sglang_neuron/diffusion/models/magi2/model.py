# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Base text-to-audio-video on Neuron: every rank runs :meth:`NeuronMagi2Model.generate` in lockstep.

- Text: rank 0 encodes the prompt with SGLang's MAGI-2 Base Qwen3.5-27B encoder (block 61's features, on the host) and
  broadcasts the features.
- Denoising: SGLang's MAGI-2 Base sampling (its seeded noise, Euler schedule, packed sequence and coordinates) with the
  Neuron DiT (:class:`Magi2NeuronDiT`, TP 8 x Ulysses 8 over the 64 cores).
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


def _broadcast_tensor(t: torch.Tensor | None, src: int = 0) -> torch.Tensor:
    """Rank ``src``'s host tensor on every rank (shape and dtype sent first)."""
    rank = dist.get_rank()
    meta = [None]
    if rank == src:
        meta = [(tuple(t.shape), t.dtype)]
    dist.broadcast_object_list(meta, src=src)
    shape, dtype = meta[0]
    if rank != src:
        t = torch.empty(shape, dtype=dtype)
    dist.broadcast(t, src=src)
    return t


class NeuronMagi2Model:
    """MAGI-2 Base (``sand-ai/MAGI-2``: ``base``, ``text_encoder``, ``turbo_vae``, ``ear_vae`` folders) on Neuron."""

    def __init__(self, model_path: str, device):
        self.model_path = model_path
        self.device = device
        self.rank = dist.get_rank()
        self.is_output_rank = self.rank == 0
        self.audio_sample_rate = _AUDIO_RATE
        t0 = time.perf_counter()
        self.dit = Magi2NeuronDiT(os.path.join(model_path, "base"), device)
        self.encoder = self.processor = self.turbo_vae = self.ear_vae = None
        self._text_cache: dict[str, torch.Tensor] = {}
        if self.is_output_rank:
            self._load_host_components()
        self.video_decoder = self.audio_decoder = None
        if torch.device(device).type != "cpu":
            self.video_decoder = ShardedTurboDecoder(self.turbo_vae or self._load_turbo_vae(), self.dit.mesh, device)
            if self.is_output_rank:
                self.audio_decoder = NeuronEarDecoder(self.ear_vae, device)
        dist.barrier()
        logger.info("MAGI-2 rank %d loaded in %.1f s", self.rank, time.perf_counter() - t0)

    def _load_host_components(self) -> None:
        from pathlib import Path

        from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_text import (
            _Magi2BaseTextEncoder,
        )
        from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import (
            Magi2EarLoader,
        )
        from transformers import AutoProcessor, Qwen3_5Model

        text_path = os.path.join(self.model_path, "text_encoder")
        model = Qwen3_5Model.from_pretrained(text_path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                             local_files_only=True)
        self.encoder = _Magi2BaseTextEncoder(model).eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(text_path, local_files_only=True)
        self.turbo_vae = self._load_turbo_vae()
        self.ear_vae = Magi2EarLoader.load_vae(Path(self.model_path) / "ear_vae").eval()

    def _load_turbo_vae(self):
        from pathlib import Path

        from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import Magi2BaseTurboLoader

        return Magi2BaseTurboLoader.load_vae(Path(self.model_path) / "turbo_vae").eval()

    # stages

    @torch.no_grad()
    def _encode_text(self, prompt: str) -> torch.Tensor:
        """The prompt's Qwen features [n, 5120] bf16 on every rank; a repeated prompt reuses its features, as
        SGLang's MAGI-2 text cache does."""
        cached = self._text_cache.get(prompt)
        if cached is not None:
            return cached
        features = None
        if self.is_output_rank:
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_encoding import (
                _prompt_inputs,
            )

            inputs, start = _prompt_inputs(self.processor, prompt)
            with _host_threads():
                hidden = self.encoder(**inputs)
            features = hidden[0, start:].to(torch.bfloat16).contiguous()
            if not torch.isfinite(features).all():
                raise ValueError("MAGI-2 received nonfinite Qwen features")
        features = _broadcast_tensor(features)
        if len(self._text_cache) >= _TEXT_CACHE_SIZE:
            self._text_cache.pop(next(iter(self._text_cache)))
        self._text_cache[prompt] = features
        return features

    @torch.no_grad()
    def _denoise(self, text: torch.Tensor, *, height: int, width: int, num_frames: int, fps: float, steps: int,
                 seed: int, flow_shift: float, audio_shift: float, step_seconds: list[float]):
        """SGLang's MAGI-2 Base T2VA sampling (Magi2BasePreparationStage + Magi2BaseDenoisingStage without
        references or a first frame) with the Neuron DiT: (video latent [C, T, H, W], audio latent [A, C]) fp32."""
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
        end = v + audio_len
        text_len = text.shape[0]
        valid = end + text_len
        pad = -valid % self.dit.size
        coords = _coordinates(tuple(grid), audio_len, text_len, pad, torch.device("cpu"), (), fps=fps,
                              seconds=_clip_seconds(tuple(grid), audio_len, fps))
        total = valid + pad
        text = F.pad(text, (0, 0, 0, pad))
        x = torch.zeros(total, arch.audio_in_channels)
        modality = torch.full((total,), MAGI2_MODALITY_TEXT, dtype=torch.long)
        modality[:v] = MAGI2_MODALITY_VIDEO
        modality[v:end] = MAGI2_MODALITY_AUDIO
        times = torch.stack((scheduler.video[:-1], scheduler.audio[:-1], torch.zeros(steps)), dim=1)
        features = sinusoidal_embedding_1d(arch.time_channel_dim, times * 1000.0)
        plan = self.dit.prepare_step_plan(text, coords, modality, valid)
        for i in range(steps):
            t0 = time.perf_counter()
            x[:v, :channels] = video.flatten(1).T
            x[v:end] = audio
            time_features = features[i].index_select(0, modality)
            time_features[valid:] = 0
            velocity = self.dit(x, time_features=time_features, step_plan=plan)
            video, audio = scheduler.step(i, video, audio, velocity[:v, :channels].T.reshape_as(video),
                                          velocity[v:end])
            step_seconds.append(time.perf_counter() - t0)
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
        t0 = time.perf_counter()
        if self.video_decoder is not None:
            pixels = self.video_decoder.decode(z, output=self.is_output_rank)
        elif self.is_output_rank:
            with _host_threads():
                pixels = self.turbo_vae.decode(z, group=None, return_uint8_thwc=True)
        self.video_decode_seconds = time.perf_counter() - t0
        if not self.is_output_rank:
            return None, None
        t0 = time.perf_counter()
        frames = _video_frames(pixels, fps)
        if self.audio_decoder is not None:
            samples = self.audio_decoder.decode(audio).float().numpy()
        else:
            with _host_threads():
                samples = self.ear_vae.decode(audio).float().cpu().numpy()
        self.audio_decode_seconds = time.perf_counter() - t0
        return frames, samples

    @torch.no_grad()
    def generate(self, prompt: str, *, height: int, width: int, num_frames: int, fps: float, num_steps: int,
                 seed: int, flow_shift: float, audio_shift: float):
        metrics = {"denoise_step_seconds": []}
        t0 = time.perf_counter()
        text = self._encode_text(prompt)
        t1 = time.perf_counter()
        video, audio = self._denoise(text, height=height, width=width, num_frames=num_frames, fps=fps,
                                     steps=num_steps, seed=seed, flow_shift=flow_shift, audio_shift=audio_shift,
                                     step_seconds=metrics["denoise_step_seconds"])
        t2 = time.perf_counter()
        frames, samples = self._decode(video, audio, fps)
        dist.barrier()
        t3 = time.perf_counter()
        metrics.update(text_encode_seconds=t1 - t0, denoise_seconds=t2 - t1, decode_seconds=t3 - t2)
        if self.is_output_rank:
            metrics.update(video_decode_seconds=self.video_decode_seconds,
                           audio_decode_seconds=self.audio_decode_seconds)
        return frames, samples, metrics
