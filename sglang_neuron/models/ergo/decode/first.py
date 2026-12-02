# SPDX-License-Identifier: Apache-2.0
"""Ergo first token after a prefill (NKI, LNC1, 128 ranks): the lm head argmax of the prompt's last position.

The prefill's last segment leaves rank r with rows r Tr .. (r + 1) Tr of the chunk (Tr = T / 128). Position L - 1
(chunk row q = L - 1 - c T) is on rank q // Tr: that rank contributes it as row 0 of a [16, H] tile, a world
all-reduce gives it to every rank, the ranks of position j = 0 keep it (decode layout: rank (d, j) owns rows 16 j ..
16 j + 15 of a 128-row step), and decode/head.py head_argmax returns the token id on every rank.
"""
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from .head import head_argmax
from .layer import _load_bones, _rms128, _tile128

f32 = nl.float32


@nki.jit
def ergo_first_token(h, rinfo, final_norm, w_head, bones, dev=None, world=None, T=16384, eps=1e-12):
    """h [Tr, H] fp32: the prefill's final rows of this rank (last segment output); rinfo [1, 8] int32 = (device d,
    position j, chunk c, slot g, L, ..) as the serving segments take it. -> ids [2, 1] int32 (every rank; row 0 the token)."""
    Tr, H = h.shape
    NR = rinfo.shape[1]
    di = nl.ndarray((1, NR), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=di, src=rinfo)
    rf = nl.ndarray((1, NR), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rf, src=di)
    rk = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)             # rank 8 d + j
    nisa.tensor_scalar(dst=rk, data=rf[0:1, 0:1], op0=nl.multiply, operand0=8.0, op1=nl.add, operand1=rf[0:1, 1:2])
    q = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)              # L - 1 - c T
    nisa.tensor_scalar(dst=q, data=rf[0:1, 2:3], op0=nl.multiply, operand0=-float(T), op1=nl.add, operand1=rf[0:1, 4:5])
    nisa.tensor_scalar(dst=q, data=q, op0=nl.add, operand0=-1.0)
    x = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=x, data=q, op0=nl.multiply, operand0=1.0 / Tr)
    oi = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=oi, src=x)                                # rounds; fixed to floor below
    ow = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ow, src=oi)
    fx = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=fx, data1=ow, data2=x, op=nl.greater)
    nisa.tensor_tensor(dst=ow, data1=ow, data2=fx, op=nl.subtract)  # owner rank q // Tr
    row = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=row, data=ow, op0=nl.multiply, operand0=-float(Tr), op1=nl.add, operand1=q)
    ri = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ri, src=row)
    mine = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mine, data1=ow, data2=rk, op=nl.equal)
    xr = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=xr, src=h.ap(pattern=[[H, 1], [1, H]], offset=0, scalar_offset=ri, indirect_dim=0),
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    nisa.tensor_scalar(dst=xr, data=xr, op0=nl.multiply, operand0=mine)
    contrib = nl.ndarray((16, H), dtype=f32, buffer=nl.private_hbm, name="ft_c")
    z = nl.ndarray((16, H), dtype=f32, buffer=nl.sbuf)
    nisa.memset(z, 0.0)
    nisa.dma_copy(dst=contrib, src=z)
    nisa.dma_copy(dst=contrib[0:1, :], src=xr)
    xa = nl.ndarray((16, H), dtype=f32, buffer=nl.private_hbm, name="ft_x")
    ncc.all_reduce(srcs=[contrib], dsts=[xa], replica_group=world, op=nl.add)
    j0 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)             # rank position j == 0 keeps row 0
    nisa.tensor_scalar(dst=j0, data=rf[0:1, 1:2], op0=nl.equal, operand0=0.0)
    x0 = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x0, src=xa[0:1, :])
    nisa.tensor_scalar(dst=x0, data=x0, op0=nl.multiply, operand0=j0)
    xo = nl.ndarray((16, H), dtype=f32, buffer=nl.private_hbm, name="ft_xo")
    nisa.dma_copy(dst=xo, src=z)
    nisa.dma_copy(dst=xo[0:1, :], src=x0)
    # B = 2 (row 1 zero): a 1-row bf16 transpose is a 2-byte PSUM access (must be 4-byte aligned)
    return head_argmax(xo, _tile128(final_norm, H), w_head, rk, 2, dev, world, eps, _rms128, _load_bones(bones), "ft")
