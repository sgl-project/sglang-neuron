# SPDX-License-Identifier: Apache-2.0
"""The Wan VAE's channel RMS norm (+ the deferred conv bias, the SiLU and the block's out-of-frame ring mask) as one
NKI kernel.

``_mm_norm_forward`` (vae_shard.py) leaves neuronx-cc a channels-last transpose, an FP32 ``[C, C]`` matmul, the rsqrt,
three multiplies and the SiLU, each its own pass over HBM with spills between. Here a 512-pixel chunk of every channel
tile is loaded once: the squares' channel sum is one FP32 all-ones matmul per channel tile (it lands in PSUM already
broadcast to every channel), and ``silu(x * rsqrt(sum) * scale * gamma) * mask`` is two vector/scalar instructions per
tile before the store. Arithmetic in FP32, one rounding to BF16 at the end.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

_PMAX = 128
_F = 2048  # pixels per chunk (4 PSUM banks)
_BANK = 512


def _div_ceil(n, d):
    return (n + d - 1) // d


@nki.jit
def norm_act_kernel(x, g, pb, mask, silu):
    """``y[c, n] = act(xb[c, n] * rsqrt(max(sum_c xb[c, n]^2, 1e-24)) * g[c]) * mask[n]``, ``xb = x + pb``.

    x: [C, N] BF16; g: [C, 1] FP32 (scale * gamma); pb: [C, 1] FP32 (deferred conv bias, zeros if none);
    mask: [1, N] BF16 (all ones for none); silu: bool. Returns [C, N] BF16.
    """
    c_total, n_total = x.shape
    out = nl.ndarray((c_total, n_total), dtype=x.dtype, buffer=nl.shared_hbm)
    n_ct = _div_ceil(c_total, _PMAX)
    n_prg = nl.num_programs(0) if nl.program_ndim() else 1
    prg = nl.program_id(0) if nl.program_ndim() else 0
    n_chunks = _div_ceil(n_total, _F)
    lo = prg * n_chunks // n_prg
    hi = (prg + 1) * n_chunks // n_prg

    ones = nl.ndarray((_PMAX, _PMAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    g_sb = []
    pb_sb = []
    for i in range(n_ct):
        c0 = i * _PMAX
        cs = min(_PMAX, c_total - c0)
        gt = nl.ndarray((cs, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gt, src=g[c0:c0 + cs, 0:1])
        pt = nl.ndarray((cs, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pt, src=pb[c0:c0 + cs, 0:1])
        g_sb.append(gt)
        pb_sb.append(pt)

    for k in range(lo, hi):
        n0 = k * _F
        fs = min(_F, n_total - n0)
        xb = []
        ss = nl.ndarray((_PMAX, fs), dtype=nl.float32, buffer=nl.psum)
        for i in range(n_ct):
            c0 = i * _PMAX
            cs = min(_PMAX, c_total - c0)
            xt = nl.ndarray((cs, fs), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xt, src=x[c0:c0 + cs, n0:n0 + fs])
            xf = nl.ndarray((cs, fs), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=xf, data=xt, op0=nl.add, operand0=pb_sb[i])
            sq = nl.ndarray((cs, fs), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sq, op=nl.square, data=xf)
            for j0 in range(0, fs, _BANK):
                js = min(_BANK, fs - j0)
                nisa.nc_matmul(dst=ss[0:_PMAX, j0:j0 + js], stationary=ones[0:cs, 0:_PMAX], moving=sq[0:cs, j0:j0 + js],
                               accumulate=i > 0)
            xb.append(xf)
        inv = nl.ndarray((_PMAX, fs), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=inv, data=ss, op0=nl.maximum, operand0=1e-24)
        nisa.activation(dst=inv, op=nl.rsqrt, data=inv)
        mt = nl.ndarray((_PMAX, fs), dtype=mask.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=mt, src=mask[0:1, n0:n0 + fs].broadcast(0, _PMAX))
        nisa.tensor_tensor(dst=inv, data1=inv, data2=mt, op=nl.multiply)
        for i in range(n_ct):
            c0 = i * _PMAX
            cs = min(_PMAX, c_total - c0)
            t = nl.ndarray((cs, fs), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t, data1=xb[i], data2=inv[0:cs, 0:fs], op=nl.multiply)
            y = nl.ndarray((cs, fs), dtype=x.dtype, buffer=nl.sbuf)
            if silu:
                # silu(t * g) * mask: the mask (0/1) went into inv, and silu(0) = 0
                nisa.activation(dst=y, op=nl.silu, data=t, scale=g_sb[i])
            else:
                nisa.tensor_scalar(dst=y, data=t, op0=nl.multiply, operand0=g_sb[i])
            nisa.dma_copy(dst=out[c0:c0 + cs, n0:n0 + fs], src=y)
    return out


def _wrap(kernel):
    from sglang_neuron.backend.stack import wrap_nki

    return wrap_nki(kernel)


# Wrapped once at import, outside any traced graph (see nki_conv._CALLER).
_CALLER = _wrap(norm_act_kernel)


def norm_act(x, norm, conv_bias=None, mask=None, silu=True):
    """``x`` [1, C, T, H, W] (or [1, C, H, W]) BF16 -> ``act(norm(x, conv_bias)) * mask`` in x's shape. ``norm`` is a
    channel-first ``WanRMS_norm`` without bias; ``mask`` an [H, W] 0/1 (``frame_mask``) or None."""
    import torch

    from sglang_neuron.nki import logical_cores

    c = x.shape[1]
    g = (norm.gamma.float().reshape(c) * norm.scale).reshape(c, 1)
    pb = (conv_bias.float() if conv_bias is not None else torch.zeros(c, device=x.device)).reshape(c, 1)
    flat = x.reshape(c, -1).contiguous()
    if mask is None:
        m = torch.ones(1, flat.shape[1], device=x.device, dtype=x.dtype)
    else:
        lead = x[0, 0].numel() // mask.numel()
        m = mask.to(x.dtype).reshape(1, -1).expand(lead, -1).reshape(1, -1).contiguous()
    y = _CALLER[logical_cores()](flat, g.contiguous(), pb.contiguous(), m, bool(silu))
    return y.reshape(x.shape)
