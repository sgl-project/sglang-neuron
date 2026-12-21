# SPDX-License-Identifier: Apache-2.0
"""interleave.refiner_noise's realtime draw-ahead: the next window's noises, the ones the refiner would draw."""

import hashlib

import torch

from sglang_neuron.diffusion.models.vidu_s3 import interleave

SHAPE = (48, 6, 4)


def _refiner_draw(seed: int, frame: int) -> torch.Tensor:
    # refiner.infer's per-frame noise, drawn on the host (patches._REFINER_NOISE)
    key = f"astra-windowed-refiner-v1:{seed}:{frame}".encode("ascii")
    noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
    generator = torch.Generator(device="cpu").manual_seed(noise_seed)
    return noise_seed, torch.randn(SHAPE, generator=generator, device="cpu", dtype=torch.float32)


def _window(seed, first, count):
    out = []
    for offset in range(count):
        noise_seed, host = _refiner_draw(seed, first + offset)
        hit = noise_seed in interleave._REFINER_NOISE
        noise = interleave.refiner_noise(noise_seed, host, "cpu", (seed, first, offset, count))
        assert torch.equal(noise, host)
        out.append(hit)
    return out


def test_next_window_drawn_ahead_and_identical():
    interleave._REFINER_NOISE.clear()
    interleave._NEXT_NOISE.clear()
    seed = 1234
    # Avatar: the first window refines frames 1..2, the next ones 3 frames each from 3 on
    assert _window(seed, 1, 2) == [False, False]
    interleave.upload_next_refiner_noise("cpu")
    assert _window(seed, 3, 3) == [True, True, False]  # drawn for a 2-frame window
    interleave.upload_next_refiner_noise("cpu")
    assert _window(seed, 6, 3) == [True, True, True]
    interleave.upload_next_refiner_noise("cpu")
    assert _window(seed, 9, 3) == [True, True, True]
    interleave._REFINER_NOISE.clear()
    interleave._NEXT_NOISE.clear()


def test_without_frame_hint_unchanged():
    interleave._REFINER_NOISE.clear()
    interleave._NEXT_NOISE.clear()
    noise_seed, host = _refiner_draw(7, 0)
    assert torch.equal(interleave.refiner_noise(noise_seed, host, "cpu"), host)
    assert not interleave._NEXT_NOISE
