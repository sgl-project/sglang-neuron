# SPDX-License-Identifier: Apache-2.0
"""pro_prelude.stage_chunk stages nothing for a Mini backbone: its infer does not take the staged noise, so drawing it
would leave the generator out of step (realtime Avatar Mini failed its second chunk)."""

import types

import torch

from sglang_neuron.diffusion.models.vidu_s3 import pro_prelude


class _Mini:
    task = "avatar"

    def forward(self):
        pass


def test_mini_backbone_is_not_staged():
    model = _Mini()
    model.generator = torch.Generator().manual_seed(0)
    before = model.generator.get_state()
    extra = {"audio_ref": torch.zeros(1, 4, 25), "speech_cond": torch.zeros(1, 4, 25)}
    assert not pro_prelude.stage_chunk(model, extra, True, types.SimpleNamespace(type="neuron"))
    assert torch.equal(model.generator.get_state(), before)
    assert "_vidu_staged_noise" not in model.__dict__ and "_vidu_audio_ref" not in extra
