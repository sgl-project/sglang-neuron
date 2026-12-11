# SPDX-License-Identifier: Apache-2.0
"""SGLang Diffusion pipeline that serves Vidu S3 (Avatar, Editing) on Neuron.

SGLang's ``ViduS3Pipeline`` (#55987) runs text, audio, media and visual encoding, the backbone's
chunked prefill / decode over its sink + rolling K/V, and the refiner with the LightVAE decode.
This pipeline starts as that pipeline under the Neuron platform, with the stages replaced one by one
by Neuron models; it needs an SGLang with #55987 (fba287ba or later), so its environment registers
it alone (``SGLANG_NEURON_DIFFUSION_PIPELINES=vidu_s3``).
"""

from __future__ import annotations

import logging

from sglang.multimodal_gen.runtime.pipelines.vidu_s3 import ViduS3Pipeline

from sglang_neuron.diffusion.models.vidu_s3 import VIDU_S3_HF_ID, patches

logger = logging.getLogger(__name__)

patches.install()


class NeuronViduS3Pipeline(ViduS3Pipeline):
    """``ViduS3Pipeline`` on Neuron."""

    hf_model_paths = (VIDU_S3_HF_ID,)


EntryClass = NeuronViduS3Pipeline
