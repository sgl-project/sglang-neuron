# SPDX-License-Identifier: Apache-2.0
"""MXFP8 packing of the Ergo routed experts for the trn3 prefill kernels.

Quantizer (``mx_quantize_ref``): the serving recipe's MXFP8 (SGLang ``fp8_utils._mxfp8_group_quantize_torch``, the
reference of its JIT kernel): float8_e4m3fn values with one E8M0 scale per 32 CONSECUTIVE elements of the contraction
axis; scale ``2^ceil(log2(amax / 448))`` (ROUND_UP: the fp32 bits of amax/448 plus 0x7FFFFF, exponent field kept),
value ``clamp(x / scale, -448, 448)`` rounded to e4m3fn (RNE). The recipe quantizes only the routed experts.

Kernel layout ("consecutive x4"), for a weight ``W [K, N]`` (contraction first, ``x @ W``):

  w_q [128, K/512, N, 4] uint8   byte j of x4 element (p, t, n) = q[t * 512 + 4 p + j, n]
  w_s [16, K/512, N]     uint8   row s = scale of the K group t * 16 + s (contraction t*512 + 32 s .. + 31)

``nc_matmul_mx`` contracts 128 partitions x 4 x4-slots per instruction and applies one scale per 8 partitions x 4
slots: partitions 8 s .. 8 s + 7 of tile t hold contraction indices t * 512 + 32 s .. t * 512 + 32 s + 31, so every
hardware scale group is exactly one 32-element group of the recipe's quantizer. The pack is a byte permutation (no
arithmetic) and ``unpack_consecutive`` inverts it exactly; ``mx_dequantize_ref`` gives the values both describe.
The activation side (``quantize_mx`` on chip) takes the same slot order: slot j of partition p of tile t holds
activation column t * 512 + 4 p + j.

Checkpoint layouts: ``up_proj [E, 8192, 4096]`` and ``down_proj [E, 4096, 8192]`` are already ``[K, N]``.
"""
from __future__ import annotations

import torch

P = 128
Q = 4
GROUP = 32
TILE = P * Q  # 512 contraction indices per MX matmul


def mx_quantize_ref(w_kn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """W [K, N] (any float dtype) -> (q uint8 e4m3fn [K, N], s uint8 E8M0 [K/32, N]), groups along K."""
    K, N = w_kn.shape
    if K % GROUP:
        raise ValueError(f"contraction {K} is not a multiple of {GROUP}")
    rows = w_kn.t().to(torch.float32).contiguous().view(N, K // GROUP, GROUP)  # [N, G, 32]
    dq = rows.abs().amax(dim=-1, keepdim=True) / 448.0
    bits = (dq.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    sc = bits.view(torch.float32)
    inv = torch.where(sc == 0, torch.zeros_like(sc), 1.0 / sc)
    q = (rows * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    s = (bits >> 23).to(torch.uint8)  # [N, G, 1]
    return q.view(N, K).t().contiguous().view(torch.uint8), s.view(N, K // GROUP).t().contiguous()


def mx_dequantize_ref(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """(q [K, N], s [K/32, N]) -> fp32 [K, N]."""
    K, N = q.shape
    v = q.view(torch.float8_e4m3fn).to(torch.float32).view(K // GROUP, GROUP, N)
    return (v * torch.exp2(s.to(torch.float32) - 127.0)[:, None, :]).view(K, N)


def pack_consecutive(q: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(q [K, N], s [K/32, N]) -> (w_q [128, K/512, N, 4], w_s [16, K/512, N]) uint8 (module docstring)."""
    K, N = q.shape
    if K % TILE:
        raise ValueError(f"contraction {K} is not a multiple of {TILE}")
    nt = K // TILE
    w_q = q.view(nt, P, Q, N).permute(1, 0, 3, 2).contiguous()          # [p, t, n, j]
    w_s = s.view(nt, P // 8, N).permute(1, 0, 2).contiguous()           # [s, t, n]
    return w_q, w_s


def unpack_consecutive(w_q: torch.Tensor, w_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact inverse of ``pack_consecutive``."""
    _, nt, N, _ = w_q.shape
    q = w_q.permute(1, 0, 3, 2).contiguous().view(nt * TILE, N)
    s = w_s.permute(1, 0, 2).contiguous().view(nt * (P // 8), N)
    return q, s


def pack_expert_weight(w_kn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 checkpoint weight [K, N] -> kernel operands (w_q, w_s)."""
    return pack_consecutive(*mx_quantize_ref(w_kn))


def up_column_order(I: int) -> torch.Tensor:
    """Column permutation of the up projection for the weight-stationary up matmul: packed column
    n' = (t' * 4 + j') * 128 + c holds intermediate index i = t' * 512 + 4 c + j', so the PSUM partitions of output
    group g = t' * 4 + j' are the x4 slot j' of the down projection's contraction tile t' (no transposes of h)."""
    n = torch.arange(I)
    g, c = n // P, n % P
    t, j = g // Q, g % Q
    return t * TILE + Q * c + j


def pack_up_weight(w_kn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """up_proj [K=8192, I] bf16 -> (w_q, w_s) with the columns in ``up_column_order`` (a column permutation: each
    column keeps its own scales, so the values are those of ``pack_expert_weight``)."""
    order = up_column_order(w_kn.shape[1])
    return pack_consecutive(*mx_quantize_ref(w_kn[:, order]))


# ---- MXFP4 (the pre-quantized checkpoint, Amazon-FMR/Ergo) ----
#
# Checkpoint (the serving recipe's quantize_to_mxfp4): an expert weight is stored transposed, q4 [N, K/2] uint8 with
# contraction element 2 i in the LOW nibble of byte i and 2 i + 1 in the high nibble (E2M1 code: bit 3 sign, bits 0-2
# the magnitude index into {0, 0.5, 1, 1.5, 2, 3, 4, 6}), and s [N, K/32] uint8 UE8M0 scales (bias 127), groups of 32
# consecutive contraction elements. The values are used as they are (no requantization).
#
# Kernel layout ("consecutive x4", as MXFP8 with half the bytes):
#
#   w_q [128, K/512, N] uint16   nibble j (low first) of x4 element (p, t, n) = code of contraction t * 512 + 4 p + j
#   w_s [16, K/512, N]  uint8    as pack_consecutive
#
# i.e. the x4 element (p, t, n) is the little-endian uint16 of checkpoint bytes t * 256 + 2 p, t * 256 + 2 p + 1 of
# row n: a byte permutation.

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def mx4_quantize_ref(w_kn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """W [K, N] floats -> the checkpoint's (q4 [N, K/2] uint8, s [N, K/32] uint8): the recipe's quantize_to_mxfp4
    (smallest power-of-two scale keeping the block amax within 6; E2M1 rounding with ties to the even code). For tests;
    serving packs the checkpoint's own bytes."""
    K, N = w_kn.shape
    blocks = w_kn.t().float().reshape(N, K // GROUP, GROUP)
    man, ex = torch.frexp(blocks.abs().amax(dim=-1).clamp(min=1e-30) / 6.0)
    ex = torch.where(man == 0.5, ex - 1, ex)
    mag = torch.ldexp(blocks.abs(), -ex.unsqueeze(-1))
    code = ((mag > 0.25).to(torch.uint8) + (mag >= 0.75) + (mag > 1.25) + (mag >= 1.75) + (mag > 2.5)
            + (mag >= 3.5) + (mag > 5.0))
    code = code | (((blocks < 0) & (code != 0)).to(torch.uint8) << 3)
    nib = code.reshape(N, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous(), (ex + 127).to(torch.uint8).contiguous()


def mx4_dequantize_ref(q4: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """(q4 [N, K/2], s [N, K/32]) -> fp32 [K, N]."""
    N, K2 = q4.shape
    codes = torch.stack([q4 & 0xF, q4 >> 4], dim=-1).reshape(N, 2 * K2).long()
    v = E2M1[codes].view(N, 2 * K2 // GROUP, GROUP) * torch.exp2(s.float() - 127.0)[..., None]
    return v.view(N, 2 * K2).t().contiguous()


def pack_consecutive4(q4: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(q4 [N, K/2], s [N, K/32]) uint8 -> (w_q [128, K/512, N, 2] uint8 = the uint16 x4 words' bytes,
    w_s [16, K/512, N] uint8)."""
    N, K2 = q4.shape
    K = 2 * K2
    if K % TILE:
        raise ValueError(f"contraction {K} is not a multiple of {TILE}")
    nt = K // TILE
    w_q = q4.reshape(N, nt, P, 2).permute(2, 1, 0, 3).contiguous()     # [p, t, n, byte]
    w_s = s.reshape(N, nt, P // 8).permute(2, 1, 0).contiguous()      # [s, t, n]
    return w_q, w_s


def unpack_consecutive4(w_q: torch.Tensor, w_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact inverse of ``pack_consecutive4``."""
    _, nt, N, _ = w_q.shape
    q4 = w_q.permute(2, 1, 0, 3).contiguous().view(N, nt * TILE // 2)
    s = w_s.permute(2, 1, 0).contiguous().view(N, nt * (P // 8))
    return q4, s
