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
from sglang_neuron.diffusion.models.vidu_s3 import VIDU_S3_HF_ID, graphs, mesh, patches, pro_bf16, pro_prelude
from sglang_neuron.sglang_patches import diffusion_mesh_rank_order

logger = logging.getLogger(__name__)

patches.install()
pro_bf16.install()
pro_prelude.install()
# The refiner's and the backbone's Ulysses exchange is an all_to_all over each SP group.
diffusion_mesh_rank_order.use_ulysses_blocks()
if not envs.SGLANG_NEURON_VIDU_S3_EAGER:
    graphs.install()
    pro_bf16.install_graphs()


@dataclass
class NeuronViduS3PipelineConfig(ViduS3PipelineConfig):
    """SGLang's Vidu S3 config with the Neuron layout: the plugin places every component itself."""

    def validate_server_args(self, server_args):
        mesh.validate(server_args, super().validate_server_args)

    def extra_dit_components(self, server_args):
        # Both DiTs stay on the device; SGLang's memory policy (sized for one GPU) does not apply.
        return ()


class NeuronViduS3Pipeline(ViduS3Pipeline):
    """``ViduS3Pipeline`` on Neuron."""

    pipeline_config_cls = NeuronViduS3PipelineConfig
    hf_model_paths = (VIDU_S3_HF_ID,)


EntryClass = NeuronViduS3Pipeline
