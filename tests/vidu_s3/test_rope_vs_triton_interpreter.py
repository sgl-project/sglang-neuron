# SPDX-License-Identifier: Apache-2.0
"""``torch_ops`` RoPE (tables and rotation) against the upstream Triton kernels, run by the Triton CPU interpreter."""

from __future__ import annotations

import math
import os

import pytest

os.environ["TRITON_INTERPRET"] = "1"
torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")

from sglang.kernels.ops.attention import vidu_s3_rope as tr  # noqa: E402

from sglang_neuron.diffusion.models.vidu_s3 import torch_ops as to  # noqa: E402


class _Lib:
    # resolved at call time: the interpreter patches triton.language while a kernel runs
    def exp(self, x): return tl.exp(x)
    def exp2(self, x): return tl.exp2(x)
    def cos(self, x): return tl.cos(x)
    def sin(self, x): return tl.sin(x)
    def pow(self, x, y): return tl.exp2(y * tl.log2(x))


tr.libdevice = _Lib()

#: FP32 tables: a few ulps of the angle. BF16 rotations: 4 BF16 ulps of the largest output (Triton truncates where
#: torch rounds, and the low-precision rotation rounds its products and its sum).
TABLE_TOL = 1e-5


def _bf16_tol(want):
    return 4 * 2.0 ** -7 * want.float().abs().max().item()


def _video(grids, start, head_dim, mode, pinned):
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    tokens = sum(f * h * w for f, h, w in grids)
    cos = torch.empty((tokens, head_dim // 2))
    sin = torch.empty_like(cos)
    tr.build_phases[(triton.cdiv(cos.numel(), 256),)](cos, sin, start, tokens, widths, tuple(grids), mode, pinned,
                                                      1.0, math.log(256), 256)
    return cos, sin


def _temporal(start, length, dim, mode, interp):
    cos = torch.empty((length, dim // 2))
    sin = torch.empty_like(cos)
    tr.build_phases[(triton.cdiv(cos.numel(), 256),)](cos, sin, start, length, (dim,), (), mode, False, 1.0 / interp,
                                                      math.log(256), 256)
    return cos, sin


def _rotate(x, cos, sin, widths, fused, low):
    out = torch.empty_like(x)
    tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
    tr.rotate[(triton.cdiv(x.numel(), 256),)](x, cos, sin, out, x.numel(), tokens, x.shape[1], x.shape[-1], x.stride(),
                                              cos.stride(), sin.stride(), widths, x.ndim == 3, cos.shape[0] == 1, fused,
                                              low, 256)
    return out


def _diff(a, b):
    return (a.float() - b.float()).abs().max().item()


@pytest.mark.parametrize("mode", ["exp", "exp2", "pow"])
@pytest.mark.parametrize("pinned", [False, True])
def test_video_table(mode, pinned):
    grids = [(2, 3, 5), (1, 4, 2)]
    cos, sin = _video(grids, 3, 128, mode, pinned)
    ours = to.video_rotary(grids, 3, 128, torch.device("cpu"), mode=mode, pinned=pinned)
    assert max(_diff(cos, ours.cos), _diff(sin, ours.sin)) <= TABLE_TOL


@pytest.mark.parametrize("mode", ["exp", "exp2", "pow"])
def test_temporal_table(mode):
    cos, sin = _temporal(5, 40, 32, mode, 8.333333333333334)
    ours = to.temporal_rotary(5, 40, 32, torch.device("cpu"), mode=mode, interpolation=8.333333333333334)
    assert max(_diff(cos, ours.cos), _diff(sin, ours.sin)) <= TABLE_TOL


@pytest.mark.parametrize("shape", [(38, 4, 128), (2, 4, 38, 128)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fused,low", [(False, False), (True, False), (False, True)])
def test_rotate(shape, dtype, fused, low):
    torch.manual_seed(0)
    table = to.video_rotary([(2, 3, 5), (1, 4, 2)], 0, 128, torch.device("cpu"), mode="exp")
    x = torch.randn(shape).to(dtype)
    want = _rotate(x, table.cos, table.sin, table.widths, fused, low)
    got = to.apply_rotary(x, table, fused=fused, low_precision=low)
    assert _diff(got, want) <= (TABLE_TOL if dtype == torch.float32 else _bf16_tol(want))


def test_segment_broadcast():
    """A one-row table (the segment rotation) broadcast over every token, full head, BF16."""
    torch.manual_seed(0)
    table = to.temporal_rotary(1, 1, 128, torch.device("cpu"), mode="exp")
    x = torch.randn(38, 4, 128).bfloat16()
    want = _rotate(x, table.cos, table.sin, table.widths, False, True)
    assert _diff(to.apply_rotary(x, table, low_precision=True), want) <= _bf16_tol(want)
