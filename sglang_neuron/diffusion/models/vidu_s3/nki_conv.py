# SPDX-License-Identifier: Apache-2.0
"""A valid (unpadded) 3-D convolution as one NKI kernel, for the Vidu S3 VAE blocks.

``matmul_conv3d`` (vae_shard.py) writes a convolution as one ``torch.matmul`` per tap plus FP32 adds; neuronx-cc
lowers that to tiny matmuls (each moving tile one output row wide), a weight load per matmul, and a vector-engine
FP32 add and a PSUM copy per tap. Here the channels stay on the partitions (the VAE's own channel-first layout, no
transposes) and every tap and input-channel tile of an output tile accumulates in PSUM:

* the haloed input block ``[Ci, T, H, W]`` is loaded to SBUF once;
* an output tile is ``rows`` whole output rows of one frame (``rows * W_out <= 512``, one PSUM bank);
* taps are the outer loop over a group of up to 8 output tiles (the PSUM banks), so one weight load serves the
  group's matmuls;
* the bias add and the cast to BF16 happen in the one PSUM -> SBUF copy.

Weights are laid out once on the host as ``[Ci, kt, kh, kw, Co]`` (``weight_layout``).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

_PMAX = 128
_PSUM_F = 512
_PSUM_BANKS = 8


def _div_ceil(n, d):
    return (n + d - 1) // d


@nki.jit
def conv3d_kernel(x, w, bias):
    """``out[co, t, h, w] = bias[co] + sum w[ci, (a, b, c), co] * x[ci, t + a, h + b, w + c]``.

    x: [Ci, T, H, W] BF16 (haloed, unpadded conv); w: [Ci, kt, kh, kw, Co] BF16; bias: [Co, 1] FP32.
    Returns [Co, T - kt + 1, H - kh + 1, W - kw + 1] BF16.
    """
    return _conv_body(x, w, bias, None)


@nki.jit
def norm_conv3d_kernel(x, w, bias, g):
    """``conv3d_kernel`` of ``silu(x * rsqrt(max(sum_ci x^2, 1e-24)) * g[ci])``: the Wan channel RMS norm (no bias)
    and SiLU applied to the loaded block in SBUF, in FP32 with one rounding to BF16. g: [Ci, 1] FP32 (scale * gamma).
    Zeros (time padding, the out-of-frame halo) stay zero."""
    return _conv_body(x, w, bias, g)


_NORM_CHUNK = 2048  # pixels per norm step (4 PSUM banks)


def _norm_in_place(x_sb, ci_total, n, g):
    """Normalize + SiLU the first ``cs`` partitions of every input-channel tile of ``x_sb`` (each [ps, n] flat)."""
    n_ci = len(x_sb)
    ones = nl.ndarray((_PMAX, _PMAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    g_sb = []
    for i in range(n_ci):
        c0 = i * _PMAX
        cs = min(_PMAX, ci_total - c0)
        gt = nl.ndarray((cs, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gt, src=g[c0:c0 + cs, 0:1])
        g_sb.append(gt)
    for k0 in range(0, n, _NORM_CHUNK):
        ks = min(_NORM_CHUNK, n - k0)
        ss = nl.ndarray((_PMAX, ks), dtype=nl.float32, buffer=nl.psum)
        for i in range(n_ci):
            cs = min(_PMAX, ci_total - i * _PMAX)
            sq = nl.ndarray((cs, ks), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sq, op=nl.square, data=x_sb[i][0:cs, k0:k0 + ks])
            for j0 in range(0, ks, _PSUM_F):
                js = min(_PSUM_F, ks - j0)
                nisa.nc_matmul(dst=ss[0:_PMAX, j0:j0 + js], stationary=ones[0:cs, 0:_PMAX],
                               moving=sq[0:cs, j0:j0 + js], accumulate=i > 0)
        inv = nl.ndarray((_PMAX, ks), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=inv, data=ss, op0=nl.maximum, operand0=1e-24)
        nisa.activation(dst=inv, op=nl.rsqrt, data=inv)
        for i in range(n_ci):
            cs = min(_PMAX, ci_total - i * _PMAX)
            t = nl.ndarray((cs, ks), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t, data1=x_sb[i][0:cs, k0:k0 + ks], data2=inv[0:cs, 0:ks], op=nl.multiply)
            nisa.activation(dst=x_sb[i][0:cs, k0:k0 + ks], op=nl.silu, data=t, scale=g_sb[i])


def _conv_body(x, w, bias, g):
    ci_total, t_in, h_in, w_in = x.shape
    _, kt, kh, kw, co_total = w.shape
    t_out, h_out, w_out = t_in - kt + 1, h_in - kh + 1, w_in - kw + 1
    out = nl.ndarray((co_total, t_out, h_out, w_out), dtype=x.dtype, buffer=nl.shared_hbm)

    n_ci = _div_ceil(ci_total, _PMAX)
    n_co = _div_ceil(co_total, _PMAX)
    # LNC=2 launches the kernel on both physical cores (grid = logical_cores()): each takes a contiguous run of the
    # output tiles and loads only the input frames / rows they read. Without the split both cores ran every tile.
    n_prg = nl.num_programs(0) if nl.program_ndim() else 1
    prg = nl.program_id(0) if nl.program_ndim() else 0
    rows = max(1, min(h_out, _PSUM_F // w_out))
    if t_out * _div_ceil(h_out, rows) < n_prg:  # too few tiles to give every core one: shorter tiles
        rows = max(1, _div_ceil(h_out, _div_ceil(n_prg, t_out)))
    row_tiles = _div_ceil(h_out, rows)
    all_tiles = [(t, r) for t in range(t_out) for r in range(row_tiles)]
    lo = prg * len(all_tiles) // n_prg
    hi = (prg + 1) * len(all_tiles) // n_prg
    tiles = all_tiles[lo:hi]
    if len(tiles) == 0:
        return out
    f0 = tiles[0][0]
    f1 = tiles[-1][0] + kt
    if f1 - f0 == kt:  # one output frame: load only its rows
        y0 = tiles[0][1] * rows
        y1 = min(h_out, (tiles[-1][1] + 1) * rows) + kh - 1
    else:
        y0 = 0
        y1 = h_in
    nf = f1 - f0
    ny = y1 - y0

    # Ci <= 64: pack two horizontal taps into one K=2*Ci matmul. Partitions [Ci, 2Ci) hold the input shifted one
    # column left and the weights of the next tap, so one matmul at column offset c sums taps c and c + 1. The shifted
    # half is one contiguous copy of the flattened block one element on: the element that wraps into the last column
    # of a row is never read (a moving tile reads columns up to kw - 2 + w_out = w_in - 2 of that half).
    pack = ci_total * 2 <= _PMAX and kw >= 2
    x_sb = []
    for i in range(n_ci):
        c0 = i * _PMAX
        cs = min(_PMAX, ci_total - c0)
        ps = 2 * cs if pack else cs
        xt = nl.ndarray((ps, nf, ny, w_in), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt[0:cs, 0:nf, 0:ny, 0:w_in], src=x[c0:c0 + cs, f0:f1, y0:y1, 0:w_in])
        if pack and g is None:
            if ny == h_in:
                n = nf * ny * w_in
                xf = x.reshape((ci_total, t_in * h_in * w_in))
                xtf = xt.reshape((ps, n))
                base = f0 * h_in * w_in
                nisa.dma_copy(dst=xtf[cs:ps, 0:n - 1], src=xf[c0:c0 + cs, base + 1:base + n])
            else:
                nisa.dma_copy(dst=xt[cs:ps, 0:nf, 0:ny, 0:w_in - 1], src=x[c0:c0 + cs, f0:f1, y0:y1, 1:w_in])
        x_sb.append(xt)
    if g is not None:
        n = nf * ny * w_in
        flat = [xt.reshape((2 * min(_PMAX, ci_total - i * _PMAX) if pack else min(_PMAX, ci_total - i * _PMAX), n))
                for i, xt in enumerate(x_sb)]
        _norm_in_place(flat, ci_total, n, g)
        if pack:  # the shifted half from the normalized block, one element on (see above)
            cs = ci_total
            nisa.dma_copy(dst=flat[0][cs:2 * cs, 0:n - 1], src=flat[0][0:cs, 1:n])
    # (column offset, partitions used) per matmul of a (a, b) tap row
    col_steps = []
    c = 0
    while c < kw:
        if pack and c + 1 < kw:
            col_steps.append((c, 2))
            c += 2
        else:
            col_steps.append((c, 1))
            c += 1

    for j in range(n_co):
        o0 = j * _PMAX
        os_ = min(_PMAX, co_total - o0)
        b_sb = nl.ndarray((os_, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_sb, src=bias[o0:o0 + os_, 0:1])
        # this output-channel tile's weights of every input-channel tile (all Co at once does not fit for Ci = 640)
        w_sb = []
        for i in range(n_ci):
            c0 = i * _PMAX
            cs = min(_PMAX, ci_total - c0)
            ps = 2 * cs if pack else cs
            wt = nl.ndarray((ps, kt, kh, kw, os_), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=wt[0:cs, 0:kt, 0:kh, 0:kw, 0:os_], src=w[c0:c0 + cs, 0:kt, 0:kh, 0:kw, o0:o0 + os_])
            if pack:
                nisa.dma_copy(dst=wt[cs:ps, 0:kt, 0:kh, 0:kw - 1, 0:os_],
                              src=w[c0:c0 + cs, 0:kt, 0:kh, 1:kw, o0:o0 + os_])
            w_sb.append(wt)
        for g0 in range(0, len(tiles), _PSUM_BANKS):
            group = tiles[g0:g0 + _PSUM_BANKS]
            accs = []
            for (t, r) in group:
                rs = min(rows, h_out - r * rows)
                accs.append(nl.ndarray((os_, rs, w_out), dtype=nl.float32, buffer=nl.psum))
            step = 0
            for i in range(n_ci):
                cs = min(_PMAX, ci_total - i * _PMAX)
                for a in range(kt):
                    for b in range(kh):
                        for (c, m) in col_steps:
                            kp = cs * m
                            stationary = w_sb[i][0:kp, a, b, c, 0:os_]
                            for k, (t, r) in enumerate(group):
                                h0 = r * rows
                                rs = min(rows, h_out - h0)
                                nisa.nc_matmul(
                                    dst=accs[k][0:os_, 0:rs, 0:w_out],
                                    stationary=stationary,
                                    moving=x_sb[i][0:kp, t + a - f0, h0 + b - y0:h0 + b - y0 + rs, c:c + w_out],
                                    accumulate=step > 0,
                                )
                            step += 1
            for k, (t, r) in enumerate(group):
                h0 = r * rows
                rs = min(rows, h_out - h0)
                res = nl.ndarray((os_, rs, w_out), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=res, data=accs[k][0:os_, 0:rs, 0:w_out], op0=nl.add, operand0=b_sb)
                nisa.dma_copy(dst=out[o0:o0 + os_, t, h0:h0 + rs, 0:w_out], src=res)
    return out


def weight_layout(weight):
    """``[Co, Ci, kt, kh, kw]`` -> the kernel's ``[Ci, kt, kh, kw, Co]`` (contiguous)."""
    return weight.permute(1, 2, 3, 4, 0).contiguous()


def _wrap(kernel):
    from sglang_neuron.backend.stack import wrap_nki

    return wrap_nki(kernel)


# Wrapped once at import (outside any traced graph): a lazily filled cache read inside a traced forward is a guard
# whose change re-traces the graph (the first decode of every request re-traced, 16 s).
_CALLER = _wrap(conv3d_kernel)
_NORM_CALLER = _wrap(norm_conv3d_kernel)


def conv3d(x, weight_ckc, bias, norm_g=None):
    """``x`` [1, Ci, T, H, W] (haloed), ``weight_ckc`` from ``weight_layout``, ``bias`` [Co] or None ->
    [1, Co, T', H', W'] in ``x``'s dtype. ``norm_g`` [Ci, 1] FP32: normalize + SiLU the input first
    (``norm_conv3d_kernel``)."""
    import torch

    from sglang_neuron.nki import logical_cores

    co = weight_ckc.shape[-1]
    if bias is None:
        bias = torch.zeros(co, device=x.device, dtype=torch.float32)
    args = (x[0].contiguous(), weight_ckc, bias.float().reshape(co, 1))
    if norm_g is None:
        out = _CALLER[logical_cores()](*args)
    else:
        out = _NORM_CALLER[logical_cores()](*args, norm_g)
    return out.unsqueeze(0)
