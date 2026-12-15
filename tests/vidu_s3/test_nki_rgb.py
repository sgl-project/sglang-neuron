# SPDX-License-Identifier: Apache-2.0
"""``nki_rgb``: the RGB24 kernel (in the NKI CPU simulator) against upstream's
``(x * 255).clamp(0, 255).to(uint8).permute(1, 2, 3, 0)``, at the values where a floor, a round or a clamp differ;
and ``_frame_slab``'s zero-copy views."""

from __future__ import annotations

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

from sglang_neuron.diffusion.models.vidu_s3 import nki_rgb  # noqa: E402


def _reference(x: torch.Tensor) -> np.ndarray:
    return (x * 255).clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).numpy()


def _edge_frames(frames: int, height: int, width: int) -> torch.Tensor:
    # out of range both sides, exact multiples of 1/255, a hair either side of them, .5 ties, the 1.0 / 0.0 ends
    k = torch.arange(256, dtype=torch.float32)
    values = torch.cat([
        torch.tensor([-1e9, -1.0, -1e-7, -0.0, 0.0, 1e-7, 1.0, 1.0 + 1e-7, 2.0, 1e9]),
        k / 255, torch.nextafter(k / 255, torch.tensor(-1.0)), torch.nextafter(k / 255, torch.tensor(2.0)),
        (k + 0.5) / 255, (k + 0.999) / 255,
    ])
    torch.manual_seed(0)
    x = torch.rand(3, frames, height, width) * 1.2 - 0.1
    flat = x.view(-1)
    n = min(values.numel(), flat.numel())
    flat[:n] = values[:n]
    flat[-n:] = values.flip(0)[:n]
    return x


@pytest.mark.parametrize("frames,height,width,f0,nf", [(2, 128, 64, 0, 2), (3, 200, 40, 1, 2), (1, 17, 9, 0, 1)])
def test_rgb24_kernel_edges(frames, height, width, f0, nf):
    """Full and partial 128-row tiles, a frame sub-range (``f0``, ``nf``)."""
    x = _edge_frames(frames, height, width)
    got = nki.simulate(nki_rgb.rgb24_kernel)(x.numpy(), f0, nf)
    want = _reference(x[:, f0:f0 + nf])
    assert got.shape == want.shape and got.dtype == np.uint8
    bad = np.argwhere(got != want)
    assert bad.size == 0, f"{len(bad)} bytes differ, first at {bad[0]}: x={x[:, f0:f0 + nf].permute(1, 2, 3, 0)[tuple(bad[0])]}"


def test_frame_slab_views():
    base = torch.arange(3 * 6 * 4 * 5, dtype=torch.float32).view(3, 6, 4, 5)
    slab, f0 = nki_rgb._frame_slab(base)
    assert slab is base and f0 == 0
    view = base[:, 2:5]
    slab, f0 = nki_rgb._frame_slab(view)
    assert slab.data_ptr() == base.data_ptr() and slab.is_contiguous() and f0 == 2
    assert torch.equal(slab[:, f0:f0 + 3], view)
    # not a frame range of a contiguous buffer: a copy, from frame 0
    odd = base[:, :, :, 1:]
    slab, f0 = nki_rgb._frame_slab(odd)
    assert f0 == 0 and slab.is_contiguous() and torch.equal(slab, odd)
