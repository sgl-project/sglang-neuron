# SPDX-License-Identifier: Apache-2.0
"""One device's (4 ranks') defaults: Avatar Mini's FP8 T5Gemma and refiner block graphs, the SP refiner's row floor,
FGCC's rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang_neuron.diffusion.models.vidu_s3 import graphs, patches, sp_refiner, text_fp8

_ONE_DEVICE_AVATAR = [("avatar-mini", 4, True), ("avatar-mini", 2, True), ("avatar-mini", 8, False),
                      ("editing-mini", 4, False), ("avatar-pro", 4, False)]


@pytest.mark.parametrize("variant, num_gpus", [(v, n) for v, n, _ in _ONE_DEVICE_AVATAR])
def test_text_encoder_on_device_default(monkeypatch, variant, num_gpus):
    monkeypatch.delenv("VIDU_TEXT_ENCODER_HOST", raising=False)
    assert patches.text_encoder_on_host(SimpleNamespace(model_variant=variant, num_gpus=num_gpus)) is False


@pytest.mark.parametrize("variant, num_gpus, expected", _ONE_DEVICE_AVATAR)
def test_text_fp8_default(monkeypatch, variant, num_gpus, expected):
    monkeypatch.delenv("VIDU_TEXT_FP8", raising=False)
    args = SimpleNamespace(model_variant=variant, num_gpus=num_gpus)
    assert text_fp8.enabled(args) is expected
    assert text_fp8.mode(args) == ("mlp" if expected else "0")


@pytest.mark.parametrize("value, expected", [("0", False), ("mlp", True), ("1", True)])
def test_text_fp8_env(monkeypatch, value, expected):
    monkeypatch.setenv("VIDU_TEXT_FP8", value)
    for variant, num_gpus in (("avatar-mini", 4), ("editing-mini", 8)):
        assert text_fp8.enabled(SimpleNamespace(model_variant=variant, num_gpus=num_gpus)) is expected


@pytest.mark.parametrize("variant, num_gpus, expected", _ONE_DEVICE_AVATAR)
def test_refiner_block_graphs_default(monkeypatch, variant, num_gpus, expected):
    monkeypatch.delenv("VIDU_REFINER_BLOCK_GRAPH", raising=False)
    assert graphs.refiner_block_graphs(SimpleNamespace(model_variant=variant, num_gpus=num_gpus)) is expected


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False)])
def test_refiner_block_graphs_env(monkeypatch, value, expected):
    monkeypatch.setenv("VIDU_REFINER_BLOCK_GRAPH", value)
    for variant, num_gpus in (("avatar-mini", 4), ("editing-mini", 8)):
        assert graphs.refiner_block_graphs(SimpleNamespace(model_variant=variant, num_gpus=num_gpus)) is expected


class _Linear(torch.nn.Module):
    def __init__(self, k, n):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(n, k, dtype=torch.bfloat16) * 0.02, requires_grad=False)
        self.bias = None
        self.tp_group, self.tp_size = None, 1


def _encoder(layers=2):
    def layer():
        return SimpleNamespace(
            self_attn=SimpleNamespace(**{n: _Linear(256, 512) for n in ("q_proj", "k_proj", "v_proj", "o_proj")}),
            mlp=SimpleNamespace(gate_proj=_Linear(256, 3584), up_proj=_Linear(256, 3584), down_proj=_Linear(3584, 256)))
    return SimpleNamespace(encoder=SimpleNamespace(layers=[layer() for _ in range(layers)]))


@pytest.mark.parametrize("value, converted", [("mlp", 6), ("1", 14)])
def test_text_fp8_convert(monkeypatch, value, converted):
    monkeypatch.setenv("VIDU_TEXT_FP8", value)
    model = _encoder()
    assert text_fp8.convert(model, SimpleNamespace(model_variant="avatar-mini", num_gpus=4)) == converted
    layer = model.encoder.layers[0]
    assert isinstance(layer.mlp.gate_proj, text_fp8.FP8Projection) and layer.mlp.gate_proj.parts == 2
    assert layer.mlp.down_proj.parts == 1
    assert isinstance(layer.self_attn.q_proj, text_fp8.FP8Projection) is (value == "1")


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


@pytest.mark.parametrize("world, expected", [(4, True), (2, True), (8, False), (32, False)])
def test_swiglu_fp8_mlp_default(monkeypatch, world, expected):
    from sglang_neuron.diffusion.models.vidu_s3 import fp8_mlp

    monkeypatch.setattr(fp8_mlp, "_SWIGLU", None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: world)
    assert fp8_mlp.swiglu_kernel() is expected


@pytest.mark.parametrize("value, expected", [("swiglu", True), ("nkilib", False)])
def test_swiglu_fp8_mlp_env(monkeypatch, value, expected):
    from sglang_neuron.diffusion.models.vidu_s3 import fp8_mlp

    monkeypatch.setattr(fp8_mlp, "_SWIGLU", value)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 4)
    assert fp8_mlp.swiglu_kernel() is expected


@pytest.mark.parametrize("rows, chunks", [(8112, 1), (12288, 1), (12289, 2), (16512, 2), (30000, 3)])
def test_swiglu_split_rows(rows, chunks):
    from sglang_neuron.diffusion.kernels.swiglu_fp8 import MAX_ROWS_PER_CALL, split_rows

    bounds = split_rows(rows)
    assert len(bounds) == chunks + 1 and bounds[0] == 0 and bounds[-1] == rows
    sizes = [b - a for a, b in zip(bounds, bounds[1:])]
    assert all(0 < n <= MAX_ROWS_PER_CALL for n in sizes)
    assert all(b % 128 == 0 for b in bounds[1:-1])


@pytest.mark.parametrize("value,expected", [(None, True), ("1", True), ("0", False)])
def test_async_output_save_default(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("VIDU_ASYNC_OUTPUT_SAVE", raising=False)
    else:
        monkeypatch.setenv("VIDU_ASYNC_OUTPUT_SAVE", value)
    server_args = SimpleNamespace(async_output_save=False)
    patches.enable_async_output_save(server_args)
    assert server_args.async_output_save is expected
    patches.enable_async_output_save(None)
