# SPDX-License-Identifier: Apache-2.0
"""One device's (4 ranks') defaults: Avatar Mini's T5Gemma on the host, the SP refiner's row floor, FGCC's rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang_neuron.diffusion.models.vidu_s3 import patches, sp_refiner


@pytest.mark.parametrize("variant, num_gpus, expected", [
    ("avatar-mini", 4, True), ("avatar-mini", 8, False), ("editing-mini", 4, False), ("avatar-pro", 4, False)])
def test_text_encoder_on_host_default(monkeypatch, variant, num_gpus, expected):
    monkeypatch.delenv("VIDU_TEXT_ENCODER_HOST", raising=False)
    assert patches.text_encoder_on_host(SimpleNamespace(model_variant=variant, num_gpus=num_gpus)) is expected


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False)])
def test_text_encoder_on_host_env(monkeypatch, value, expected):
    monkeypatch.setenv("VIDU_TEXT_ENCODER_HOST", value)
    for variant, num_gpus in (("avatar-mini", 4), ("editing-mini", 8)):
        assert patches.text_encoder_on_host(SimpleNamespace(model_variant=variant, num_gpus=num_gpus)) is expected


def _sp(size):
    sp = object.__new__(sp_refiner._SP)
    sp.size = size
    return sp


@pytest.mark.parametrize("world, size, count, expected", [
    (4, 4, 8, 16), (4, 4, 25, 16), (4, 4, 4000, 1000), (2, 2, 8, 16),
    (32, 4, 8, 2), (32, 4, 25, 8), (8, 8, 8, 2), (8, 8, 25, 4)])
def test_rows_floor_default(monkeypatch, world, size, count, expected):
    monkeypatch.setattr(sp_refiner, "_MIN_ROWS", None)
    monkeypatch.setattr(sp_refiner.dist, "get_world_size", lambda *a: world)
    assert _sp(size).rows(count) == expected


def test_rows_floor_env(monkeypatch):
    monkeypatch.setattr(sp_refiner.dist, "get_world_size", lambda *a: 32)
    monkeypatch.setattr(sp_refiner, "_MIN_ROWS", "0")
    assert _sp(4).rows(8) == 2
    monkeypatch.setattr(sp_refiner, "_MIN_ROWS", "47")
    assert _sp(8).rows(8) == 48


@pytest.mark.parametrize("world, rows, compiler", [
    (4, 2028, False), (4, 3072, False), (4, 4128, True), (8, 1014, False), (8, 2064, True), (32, 500, True)])
def test_compiler_default(monkeypatch, world, rows, compiler):
    monkeypatch.delenv("VIDU_REFINER_SP_KERNEL", raising=False)
    monkeypatch.setattr(sp_refiner, "_FGCC_MAX_ROWS", None)
    monkeypatch.setattr(sp_refiner.dist, "get_world_size", lambda: world)
    assert sp_refiner._compiler(rows) is compiler


@pytest.mark.parametrize("world, value, expected", [(4, None, True), (2, None, True), (8, None, True),
                                                    (32, None, True), (4, "bf16", False), (8, "fp8", True)])
def test_refiner_mlp_fp8(monkeypatch, world, value, expected):
    monkeypatch.setattr(sp_refiner, "_MLP_KERNEL", value)
    monkeypatch.setattr(sp_refiner.dist, "get_world_size", lambda: world)
    assert sp_refiner.mlp_fp8() is expected


@pytest.mark.parametrize("variant, num_gpus, value, expected", [
    ("editing-mini", 4, None, True), ("avatar-mini", 4, None, True), ("avatar-mini", 8, None, False),
    ("avatar-pro", 4, None, False), ("editing-mini", 4, "bf16", False), ("editing-mini", 32, "fp8", True)])
def test_backbone_mlp_fp8(monkeypatch, variant, num_gpus, value, expected):
    from sglang_neuron.diffusion.models.vidu_s3 import fp8_mlp

    if value is None:
        monkeypatch.delenv("VIDU_BACKBONE_MLP_KERNEL", raising=False)
    else:
        monkeypatch.setenv("VIDU_BACKBONE_MLP_KERNEL", value)
    assert fp8_mlp.backbone_enabled(SimpleNamespace(model_variant=variant, num_gpus=num_gpus)) is expected


def test_fp8_quantize_round_trip():
    import torch

    from sglang_neuron.diffusion.models.vidu_s3 import fp8_mlp

    torch.manual_seed(0)
    w = torch.randn(256, 96, dtype=torch.bfloat16) * torch.linspace(0.01, 3.0, 96)
    bits, scale = fp8_mlp.quantize(w)
    assert bits.dtype == torch.uint8 and tuple(bits.shape) == (256, 96) and tuple(scale.shape) == (128, 96)
    values = bits.view(torch.float8_e4m3fn).float()
    assert values.abs().max() <= fp8_mlp.E4M3_MAX  # Trainium2 e4m3's range: its bits are float8_e4m3fn's
    err = (values * scale[0] - w.float()).norm() / w.float().norm()
    assert err < 0.05


@pytest.mark.parametrize("world, value, expected", [(4, None, True), (8, None, True), (32, None, True),
                                                    (4, "bf16", False), (32, "fp8", True)])
def test_qkv_fp8_default(monkeypatch, world, value, expected):
    monkeypatch.setattr(sp_refiner, "_QKV_KERNEL", value)
    monkeypatch.setattr(sp_refiner.dist, "get_world_size", lambda *a: world)
    assert sp_refiner.qkv_fp8() is expected
