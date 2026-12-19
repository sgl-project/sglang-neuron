# SPDX-License-Identifier: Apache-2.0
"""The padded caption (``caption_pad``): buckets, the masked c_qkv, and attention over a zero-key tail equal to the
unpadded caption's."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang_neuron.diffusion.attention import cp_attention
from sglang_neuron.diffusion.models.vidu_s3 import caption_pad


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("VIDU_CAPTION_BUCKETS", raising=False)
    monkeypatch.setattr(caption_pad, "_MASKS", {})
    monkeypatch.setattr(caption_pad, "_BUCKET", [0])


@pytest.mark.parametrize("length, expected", [(1, 32), (9, 32), (32, 32), (33, 128), (693, 768), (4096, 4096)])
def test_bucket_default(length, expected):
    assert caption_pad.bucket(length) == expected


def test_bucket_env_and_overflow(monkeypatch):
    monkeypatch.setenv("VIDU_CAPTION_BUCKETS", "64, 16")
    assert caption_pad.buckets() == (16, 64)
    assert caption_pad.bucket(17) == 64
    with pytest.raises(ValueError):
        caption_pad.bucket(65)


def test_masked_qkv_zeroes_the_padding():
    torch.manual_seed(0)
    inner = torch.nn.Linear(8, 24, dtype=torch.bfloat16)
    qkv = caption_pad.MaskedCaptionQKV(inner, cp_group=None)
    x = torch.randn(32, 8, dtype=torch.bfloat16)
    assert torch.equal(qkv(x), inner(x))  # no request prepared yet: unchanged
    caption_pad.set_length(9, 32, "cpu")
    out = qkv(x)
    assert torch.equal(out[:9], inner(x)[:9]) and not out[9:].any()
    caption_pad.set_length(20, 32, "cpu")  # the same mask tensor, updated in place
    assert not qkv(x)[20:].any() and torch.equal(qkv(x)[:20], inner(x)[:20])


def test_pad_prompt_pads_to_the_bucket_and_records_the_length():
    seen = {}

    def original(self, request, prefill):
        seen["prompt"] = request.prompt
        return request.prompt.clone() if request.prompt is not None else self.prompt

    owner = SimpleNamespace()
    prompt = torch.randn(1, 12, 4)
    mask = torch.tensor([[1] * 9 + [0] * 3])
    out = caption_pad._pad_prompt(owner, SimpleNamespace(prompt=prompt, prompt_mask=mask), True, original)
    assert out.shape == (32, 4) and torch.equal(out[:9], prompt[0, :9]) and not out[9:].any()
    assert caption_pad.current_bucket() == 32 and owner._vidu_caption_length == 9
    owner.prompt = out  # a later chunk without a prompt reuses the padded one and its mask
    caption_pad.set_length(1, 128, "cpu")
    caption_pad._pad_prompt(owner, SimpleNamespace(prompt=None, prompt_mask=None), False, original)
    assert caption_pad.current_bucket() == 32 and caption_pad._MASKS[32][:9].all() and not caption_pad._MASKS[32][9:].any()


@pytest.mark.parametrize("real, size, video", [(9, 32, 40), (27, 32, 17), (100, 128, 64)])
def test_trailing_zero_keys_match_the_unpadded_caption(real, size, video):
    torch.manual_seed(0)
    B, N, D = 1, 2, 16
    q = torch.randn(B, N, video, D)
    k_video, v_video = torch.randn(B, N, video, D), torch.randn(B, N, video, D)
    k_cap, v_cap = torch.randn(B, N, real, D), torch.randn(B, N, real, D)
    pad = torch.zeros(B, N, size - real, D)
    k = torch.cat([k_video, k_cap, pad], 2)
    v = torch.cat([v_video, v_cap, pad], 2)
    ref = torch.softmax(q @ torch.cat([k_video, k_cap], 2).transpose(-1, -2) * D**-0.5, -1) @ torch.cat([v_video, v_cap], 2)
    out = cp_attention.nki_attention_trailing_zero_keys_masked(q, k, v, D**-0.5, size)
    torch.testing.assert_close(out.transpose(2, 3), ref, rtol=1e-5, atol=1e-5)
