# SPDX-License-Identifier: Apache-2.0
"""SGLang Diffusion pipeline that serves Vidu S3 (Avatar, Editing) on Neuron.

SGLang's ``ViduS3Pipeline`` (#55987) runs text, audio, media and visual encoding, the backbone's
chunked prefill / decode over its sink + rolling K/V, and the refiner with the LightVAE decode.
This pipeline keeps those stages and their modules, made to run on Neuron (``patches``); it needs an
SGLang with #55987 (fba287ba or later), so its environment registers it alone
(``SGLANG_NEURON_DIFFUSION_PIPELINES=vidu_s3``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import ViduS3PipelineConfig
from sglang.multimodal_gen.runtime.pipelines.vidu_s3 import ViduS3Pipeline

from sglang_neuron.diffusion import envs
from sglang_neuron.diffusion.models.vidu_s3 import VIDU_S3_HF_ID, graphs, patches
from sglang_neuron.sglang_patches import diffusion_mesh_rank_order

logger = logging.getLogger(__name__)

#: TP sizes for Mini: the attention's 32 heads and T5Gemma's 8 KV heads split evenly.
_MINI_TP_SIZES = (1, 2, 4, 8)
_MINI_HEADS = 32

patches.install()
# The refiner's and the backbone's Ulysses exchange is an all_to_all over each SP group.
diffusion_mesh_rank_order.use_ulysses_blocks()
if not envs.SGLANG_NEURON_VIDU_S3_EAGER:
    graphs.install()


@dataclass
class NeuronViduS3PipelineConfig(ViduS3PipelineConfig):
    """SGLang's Vidu S3 config with the Neuron layout: the plugin places every component itself."""

    def validate_server_args(self, server_args):
        variant, num_gpus = server_args.model_variant, server_args.num_gpus
        tp = server_args.tp_size or 1
        if variant.endswith("-pro"):
            raise ValueError("Vidu S3 on Neuron serves the Mini variants (avatar-mini, editing-mini); Pro is not ported")
        # TP shards the DiTs (and folds T5Gemma, whose 8 KV heads bound it); the rest of the world is SGLang's Ulysses
        # group, which splits each TP rank's heads.
        ulysses = num_gpus // tp
        if tp not in _MINI_TP_SIZES or num_gpus % tp or (_MINI_HEADS // tp) % ulysses:
            raise ValueError(f"Vidu S3 Mini on Neuron runs --tp-size T in {_MINI_TP_SIZES} and --num-gpus T x U, U "
                             f"splitting the {_MINI_HEADS // max(tp, 1)} heads per TP rank; "
                             f"got --num-gpus {num_gpus} --tp-size {tp}")
        # SGLang's check (fba287ba) allows Mini only on 1, 2 or 4 GPUs; the rest of it applies as is.
        server_args.num_gpus = min(num_gpus, 4)
        try:
            super().validate_server_args(server_args)
        finally:
            server_args.num_gpus = num_gpus

    def extra_dit_components(self, server_args):
        # Both DiTs stay on the device; SGLang's memory policy (sized for one GPU) does not apply.
        return ()


class NeuronViduS3Pipeline(ViduS3Pipeline):
    """``ViduS3Pipeline`` on Neuron."""

    pipeline_config_cls = NeuronViduS3PipelineConfig
    hf_model_paths = (VIDU_S3_HF_ID,)


EntryClass = NeuronViduS3Pipeline
