# SPDX-License-Identifier: Apache-2.0
"""SGLang Diffusion pipeline that serves MAGI-2 Base (sand-ai/MAGI-2) audio-video generation with the Neuron model.

Requests are SGLang's MAGI-2 Base requests (``target`` resolution / aspect ratio / fps / duration, ``seed``,
``num_inference_steps``, an optional first frame ``image_path``, references ``reference_groups``). One stage runs
:meth:`NeuronMagi2Model.generate` on every rank in lockstep. Launch with ``--num-gpus 64 --tp-size 8
--ulysses-degree 8`` on trn2.48xlarge (LNC 2): the DiT builds its own TP 8 x Ulysses 8 groups.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import torch
from sglang.multimodal_gen.configs.pipeline_configs.magi2 import Magi2BasePipelineConfig
from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import ComposedPipelineBase
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage

logger = logging.getLogger(__name__)

#: SGLang's pipeline name for MAGI-2 Base checkpoints (its registry detects a local checkpoint by its MoE weights)
MAGI2_BASE_CLASS_NAME = "Magi2BasePipeline"
MAGI2_BASE_HF_PATHS = ("sand-ai/MAGI-2",)
# What the pipeline reads from the checkpoint repository (``vae``: the Wan2.2 encoder of first frames and references).
MAGI2_ALLOW_PATTERNS = ("base/*", "text_encoder/*", "turbo_vae/*", "ear_vae/*", "vae/*")


@dataclass
class NeuronMagi2PipelineConfig(Magi2BasePipelineConfig):
    """MAGI-2 Base; the Neuron model owns its components."""

    def validate_server_args(self, server_args) -> None:
        # SGLang's checks are the GPU model's (Ulysses = EP = num_gpus, FlashAttention); the Neuron DiT builds its
        # own TP 8 x Ulysses 8 groups over 64 ranks and its own attention
        from sglang_neuron.diffusion.models.magi2 import mesh

        if server_args.num_gpus != mesh.WORLD:
            raise ValueError(f"MAGI-2 on Neuron runs on {mesh.WORLD} ranks: --num-gpus {mesh.WORLD}")
        if server_args.enable_cfg_parallel or int(server_args.dp_size or 1) != 1 or int(server_args.ring_degree or 1) != 1:
            raise ValueError("MAGI-2 on Neuron runs with DP = ring = 1 and no CFG parallelism")
        sizes = (int(server_args.tp_size or 1), int(server_args.ulysses_degree or 1))
        if sizes != (mesh.TP, mesh.SP):
            raise ValueError(f"MAGI-2 on Neuron runs TP {mesh.TP} x Ulysses {mesh.SP}: --tp-size {mesh.TP} "
                             f"--ulysses-degree {mesh.SP}")


@dataclass
class NeuronMagi2SamplingParams(Magi2BaseSamplingParams):
    """SGLang's MAGI-2 Base sampling parameters, limited to what the Neuron model runs."""

    def _validate(self) -> None:
        super()._validate()
        unsupported = []
        if self.magi2_chunk_count != 1:
            unsupported.append("magi2_chunk_count")
        if int(self.num_outputs_per_prompt or 1) > 1:
            unsupported.append("num_outputs_per_prompt")
        # the tensor-parallel BF16 path is not bit-identical to the reference ("exact")
        if getattr(self, "quality", None) == "exact":
            unsupported.append("quality='exact'")
        if unsupported:
            raise ValueError(f"MAGI-2 on Neuron does not support: {', '.join(unsupported)}")
        # Cache-DiT: SGLang's MAGI-2 Base presets (static step mask, TaylorSeer); raises on what it does not run
        from sglang_neuron.diffusion.models.magi2.cache_dit import CacheDitSettings

        CacheDitSettings.resolve(getattr(self, "enable_cache_dit", None), getattr(self, "cache_dit_params", None),
                                 int(self.num_inference_steps or 16))


def _local_model_path(model_path: str) -> str:
    if os.path.isdir(model_path):
        return model_path
    from huggingface_hub import snapshot_download

    return snapshot_download(model_path, allow_patterns=list(MAGI2_ALLOW_PATTERNS))


def _prompt_of(batch: Req) -> str:
    prompt = batch.prompt
    if isinstance(prompt, (list, tuple)):
        if len(prompt) != 1:
            raise NotImplementedError("the Neuron MAGI-2 pipeline runs one prompt per request")
        prompt = prompt[0]
    if not prompt or not prompt.strip():
        raise ValueError("MAGI-2 needs a text prompt")
    return prompt


def _record_request_metrics(request_metrics, metrics: dict) -> None:
    """Report the model's sub-stages in SGLang's per-request metrics, under SGLang's stage names."""
    if request_metrics is None:
        return
    if metrics["condition_encode_seconds"]:
        request_metrics.record_stage("Magi2BaseReferenceStage", metrics["condition_encode_seconds"])
    request_metrics.record_stage("Magi2BaseTextEncodingStage", metrics["text_encode_seconds"])
    request_metrics.record_stage("Magi2BaseDenoisingStage", metrics["denoise_seconds"])
    request_metrics.denoising_stages.add("Magi2BaseDenoisingStage")
    for seconds in metrics["denoise_step_seconds"]:
        request_metrics.record_step(seconds)
    request_metrics.record_stage("Magi2BaseDecodingStage", metrics["decode_seconds"])


class NeuronMagi2Stage(PipelineStage):
    """Encode, denoise and decode one request with the Neuron MAGI-2 model."""

    def __init__(self, model, config: Magi2BasePipelineConfig):
        super().__init__()
        self.model = model
        self.config = config

    def forward(self, batch: Req, server_args) -> OutputBatch:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.preparation import (
            _request_seed,
        )

        image = batch.condition_image if batch.condition_image is not None else batch.image_path
        if isinstance(image, (list, tuple)):
            image = image[0] if image else None
        from sglang_neuron.diffusion.models.magi2.cache_dit import CacheDitSettings

        cache_dit = CacheDitSettings.resolve(getattr(batch, "enable_cache_dit", None),
                                             getattr(batch, "cache_dit_params", None), int(batch.num_inference_steps),
                                             num_layers=len(self.model.dit.layers), fp8=self.model.dit.fp8)
        frames, audio, metrics = self.model.generate(
            _prompt_of(batch),
            height=int(batch.height),
            width=int(batch.width),
            num_frames=int(batch.num_frames),
            fps=float(batch.fps),
            num_steps=int(batch.num_inference_steps),
            seed=_request_seed(batch),
            flow_shift=float(self.config.flow_shift),
            audio_shift=float(self.config.audio_shift),
            image=image,
            reference_groups=batch.reference_groups,
            cache_dit=cache_dit,
        )
        if not self.model.is_output_rank:
            return OutputBatch(output=None, metrics=batch.metrics)
        _record_request_metrics(batch.metrics, metrics)
        # SGLang's MAGI-2 output: one (THWC uint8 frames, stereo samples) pair, the audio also on its own
        return OutputBatch(output=[(frames, audio)], audio=audio, audio_sample_rate=self.model.audio_sample_rate,
                           fps=batch.fps, metrics=batch.metrics)


class NeuronMagi2Pipeline(ComposedPipelineBase):
    """MAGI-2 Base (``Magi2BasePipeline`` checkpoints) on Neuron."""

    pipeline_name = MAGI2_BASE_CLASS_NAME
    is_video_pipeline = True
    pipeline_config_cls = NeuronMagi2PipelineConfig
    sampling_params_cls = NeuronMagi2SamplingParams
    # The Neuron model loads its own components from the checkpoint directory.
    _required_config_modules: list[str] = []

    def _load_config(self):
        # the checkpoint has no model_index.json; the components are folders the model reads itself
        return {"_class_name": self.pipeline_name, "_diffusers_version": "0.38.0"}

    def load_modules(self, server_args, loaded_modules=None) -> dict:
        import torch.distributed as dist

        from sglang_neuron.diffusion import runtime
        from sglang_neuron.diffusion.models.magi2 import mesh
        from sglang_neuron.diffusion.models.magi2.model import NeuronMagi2Model

        world = dist.get_world_size()
        if world != mesh.WORLD:
            raise ValueError(f"MAGI-2 on Neuron runs on {mesh.WORLD} ranks (--num-gpus {mesh.WORLD}), got {world}")
        if int(server_args.cfg_parallel_degree or 1) != 1:
            raise NotImplementedError("MAGI-2 does not use classifier-free guidance; run with CFG parallel off")
        # The process group has set up the device runtime; make this rank's device current.
        runtime.set_worker_device()
        t0 = time.perf_counter()
        model = NeuronMagi2Model(_local_model_path(self.model_path), runtime.neuron_device())
        logger.info("Neuron MAGI-2 loaded in %.1fs (world=%d)", time.perf_counter() - t0, world)
        return {"neuron_magi2": model}

    def initialize_pipeline(self, server_args) -> None:
        return None

    def create_pipeline_stages(self, server_args) -> None:
        self.add_stage(NeuronMagi2Stage(self.modules["neuron_magi2"], server_args.pipeline_config),
                       "neuron_magi2_stage")


EntryClass = NeuronMagi2Pipeline
