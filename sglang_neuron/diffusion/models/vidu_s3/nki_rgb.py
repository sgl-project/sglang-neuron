# SPDX-License-Identifier: Apache-2.0
"""A realtime chunk's ``[3, F, H, W]`` float frames to ``[F, H, W, 3]`` RGB24 bytes as one NKI kernel.

The raw-frame transport converts ``(x * 255).clamp(0, 255).to(uint8).permute(1, 2, 3, 0)`` on the output rank. On
Neuron the eager cast took 72 ms and the permute 53 ms of a ~0.9 s 1376x768 chunk, and copying the FP32 frames to the
host instead took 104 ms (the sample is a non-contiguous view). Here each 128-row tile of a frame loads its three
channel planes once, scales, clamps and truncates them (an exact FP32 floor of a value in [0, 255], so the uint8 write is
exact: the same bytes as torch's truncating cast) and interleaves them into one ``[rows, W, 3]`` uint8 tile, so only the
38 MB of RGB24 leaves the device.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

_PMAX = 128
_MAGIC = 8388608.0  # 2^23


@nki.jit
def rgb24_kernel(x, f0, nf):
    """x: [3, Fb, H, W] FP32 (frames ``f0:f0 + nf`` are converted). Returns [nf, H, W, 3] uint8."""
    c_total, _, h_total, w_total = x.shape
    out = nl.ndarray((nf, h_total, w_total, c_total), dtype=nl.uint8, buffer=nl.shared_hbm)
    n_prg = nl.num_programs(0) if nl.program_ndim() else 1
    prg = nl.program_id(0) if nl.program_ndim() else 0
    row_tiles = (h_total + _PMAX - 1) // _PMAX
    n_tiles = nf * row_tiles
    lo = prg * n_tiles // n_prg
    hi = (prg + 1) * n_tiles // n_prg
    for k in range(lo, hi):
        f = k // row_tiles
        h0 = (k % row_tiles) * _PMAX
        hs = min(_PMAX, h_total - h0)
        o = nl.ndarray((hs, w_total, c_total), dtype=nl.uint8, buffer=nl.sbuf)
        for c in range(c_total):
            xs = nl.ndarray((hs, w_total), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=xs, src=x[c, f0 + f, h0:h0 + hs, 0:w_total])
            t = nl.ndarray((hs, w_total), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=t, data=xs, op0=nl.multiply, operand0=255.0, op1=nl.maximum, operand1=0.0)
            nisa.tensor_scalar(dst=t, data=t, op0=nl.minimum, operand0=255.0)
            # floor(t) for t in [0, 255]: r = (t + 2^23) - 2^23 rounds to the nearest integer exactly in FP32,
            # then subtract 1 where r > t (the engines have no mod/floor tensor_scalar).
            r = nl.ndarray((hs, w_total), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=r, data=t, op0=nl.add, operand0=_MAGIC, op1=nl.subtract, operand1=_MAGIC)
            up = nl.ndarray((hs, w_total), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=up, data1=r, data2=t, op=nl.greater)
            nisa.tensor_tensor(dst=o[0:hs, 0:w_total, c], data1=r, data2=up, op=nl.subtract)
        nisa.dma_copy(dst=out[f, h0:h0 + hs, 0:w_total, 0:c_total], src=o)
    return out


def _wrap(kernel):
    from sglang_neuron.backend.stack import wrap_nki

    return wrap_nki(kernel)


# Wrapped once at import, outside any traced graph (see nki_conv._CALLER).
_CALLER = _wrap(rgb24_kernel)


def _frame_slab(sample):
    """``sample`` [3, F, H, W] as (tensor, f0): a contiguous tensor holding it from frame f0 on, without a device
    copy when ``sample`` is a frame range of a contiguous [3, Fb, H, W] buffer."""
    import torch

    c, f, h, w = sample.shape
    if sample.is_contiguous():
        return sample, 0
    hw = h * w
    s = sample.stride()
    if s[1:] == (hw, w, 1) and s[0] % hw == 0:
        fb = s[0] // hw
        off = sample.storage_offset()
        f0 = (off // hw) % fb
        base_off = off - f0 * hw
        if base_off >= 0 and f0 + f <= fb:
            return sample.as_strided((c, fb, h, w), (fb * hw, hw, w, 1), base_off), f0
    return sample.contiguous(), 0


def rgb24_device(sample):
    """[3, F, H, W] FP32 device frames -> [F, H, W, 3] uint8 device tensor (queued, not waited for)."""
    from sglang_neuron.nki import logical_cores

    slab, f0 = _frame_slab(sample.float())
    return _CALLER[logical_cores()](slab, int(f0), int(sample.shape[1]))


def rgb24(sample):
    """[3, F, H, W] FP32 device frames -> [F, H, W, 3] uint8 host tensor."""
    return rgb24_device(sample).cpu()
