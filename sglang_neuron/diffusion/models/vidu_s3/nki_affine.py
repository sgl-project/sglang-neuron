# SPDX-License-Identifier: Apache-2.0
"""The refiner's ``refiner_affine`` (FP32 RMS norm over the hidden size, a per-row choice of one of two scale rows,
the BF16 rounding and the optional BF16 residual add) as one NKI kernel.

neuronx-cc runs each affine as several FP32 passes over the ``[rows, 4096]`` activations (cast, square, mean, rsqrt,
two multiplies, cast, add) on the vector / scalar engines while the tensor engine waits; the refiner's 72 a window
cost ~7.4 ms of its ~60 ms. Here each 128-row tile is loaded once: the squares' row sum comes out of the same scalar
engine pass that squares them, and the rest is three vector instructions per tile before the store.

The choice between the two scale rows is ``t0 * (1 - m) + t1 * m`` with ``m`` 0 or 1, which is exact (one term is the
product, the other +0). Not bit-identical to the compiler's graph: the row sum's order and the rsqrt differ.
"""

from __future__ import annotations

import os

import nki
import nki.isa as nisa
import nki.language as nl

_PMAX = 128


@nki.jit
def affine_kernel(x, s0, s1, m, residual, has_residual):
    """x: [R, D] BF16; s0, s1: [1, D] FP32; m: [R, 1] FP32 (1 picks s1); residual: [R, D] BF16 (read only when
    ``has_residual``). Returns [R, D] BF16: ``bf16(rmsnorm(x) * s) (+ residual)``."""
    r_total, d = x.shape
    out = nl.ndarray((r_total, d), dtype=x.dtype, buffer=nl.shared_hbm)
    n_prg = nl.num_programs(0) if nl.program_ndim() else 1
    prg = nl.program_id(0) if nl.program_ndim() else 0
    n_tiles = (r_total + _PMAX - 1) // _PMAX
    lo = prg * n_tiles // n_prg
    hi = (prg + 1) * n_tiles // n_prg

    s0_sb = nl.ndarray((_PMAX, d), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s0_sb, src=s0[0:1, 0:d].broadcast(0, _PMAX))
    s1_sb = nl.ndarray((_PMAX, d), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s1_sb, src=s1[0:1, 0:d].broadcast(0, _PMAX))

    for k in range(lo, hi):
        r0 = k * _PMAX
        rs = min(_PMAX, r_total - r0)
        xt = nl.ndarray((rs, d), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[r0:r0 + rs, 0:d])
        mt = nl.ndarray((rs, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=mt, src=m[r0:r0 + rs, 0:1])
        # sum of squares per row (scalar engine reduce), then rsqrt(sum / d + eps)
        sq = nl.ndarray((rs, d), dtype=nl.float32, buffer=nl.sbuf)
        ss = nl.ndarray((rs, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=xt, reduce_op=nl.add, reduce_res=ss)
        inv = nl.ndarray((rs, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=inv, data=ss, op0=nl.multiply, operand0=1.0 / d, op1=nl.add, operand1=1e-6)
        nisa.activation(dst=inv, op=nl.rsqrt, data=inv)
        # the two choices' weights: 1 - m and m
        keep = nl.ndarray((rs, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=keep, data=mt, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
        # normalized = x * inv (FP32); t0 = normalized * s0 * (1 - m); t1 = normalized * s1 * m
        nrm = nl.ndarray((rs, d), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nrm, data=xt, op0=nl.multiply, operand0=inv)
        t0 = nl.ndarray((rs, d), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t0, data1=nrm, data2=s0_sb[0:rs, 0:d], op=nl.multiply)
        nisa.tensor_scalar(dst=t0, data=t0, op0=nl.multiply, operand0=keep)
        nisa.tensor_tensor(dst=sq, data1=nrm, data2=s1_sb[0:rs, 0:d], op=nl.multiply)
        nisa.tensor_scalar(dst=sq, data=sq, op0=nl.multiply, operand0=mt)
        y = nl.ndarray((rs, d), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y, data1=t0, data2=sq, op=nl.add)
        if has_residual:
            rt = nl.ndarray((rs, d), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=rt, src=residual[r0:r0 + rs, 0:d])
            nisa.tensor_tensor(dst=y, data1=y, data2=rt, op=nl.add)
        nisa.dma_copy(dst=out[r0:r0 + rs, 0:d], src=y)
    return out


def _wrap(kernel):
    from sglang_neuron.backend.stack import wrap_nki

    return wrap_nki(kernel)


#: VIDU_REFINER_AFFINE_NKI=1: the refiner's affines as ``affine_kernel``.
ENABLED = os.environ.get("VIDU_REFINER_AFFINE_NKI", "0") == "1"
# Wrapped once at import, outside any traced graph (see nki_conv._CALLER).
_CALLER = _wrap(affine_kernel) if ENABLED else None


def usable(x, scale, residual) -> bool:
    import torch

    return (ENABLED and x.dtype == torch.bfloat16 and x.shape[-1] % _PMAX == 0
            and (residual is None or (residual.dtype == torch.bfloat16 and residual.shape == x.shape))
            and scale.dim() in (1, 2) and scale.shape[-1] == x.shape[-1])


def affine(x, scale, residual=None, *, selector=None):
    """``refiner_affine(x, scale, residual, selector=selector)`` through the kernel (see ``usable``); None for a
    scale / selector it does not take (the caller runs the graph's own affine)."""
    import torch

    from sglang_neuron.nki import logical_cores

    d = x.shape[-1]
    flat = x.reshape(-1, d).contiguous()
    rows = flat.shape[0]
    scale = scale.float()
    if isinstance(selector, torch.Tensor) and selector.dtype == torch.bool and scale.dim() == 2 and scale.shape[0] == 2:
        s0, s1 = scale[0:1], scale[1:2]
        m = selector.reshape(-1, 1).to(torch.float32)
        if m.shape[0] != rows:
            return None
    else:
        if selector is None:
            row = scale if scale.dim() == 1 else None
        elif isinstance(selector, int):
            row = scale[selector]
        else:
            row = None
        if row is None or row.dim() != 1:
            return None
        s0 = s1 = row.reshape(1, d)
        m = torch.zeros(rows, 1, device=x.device, dtype=torch.float32)
    res = residual.reshape(-1, d).contiguous() if residual is not None else flat
    y = _CALLER[logical_cores()](flat, s0.contiguous(), s1.contiguous(), m.contiguous(), res, residual is not None)
    return y.reshape(x.shape)
