# SPDX-License-Identifier: Apache-2.0
"""The decode giga kernel's KV rows, as the TP x CP prefill writes them.

MLA ROW (640 bytes, seen as 320 bf16 words): bytes [0, 128) the 64 RoPE key channels as bf16 ``k_pe / KV_SCALE``,
bytes [128, 640) the 512 latent channels as trn2 e4m3 ``clamp(latent / KV_SCALE, +-240)``, latent channel
``256 a + 128 b + p`` at latent byte ``256 a + 2 p + b``. ``KV_SCALE`` is a power of two, so the rope part is exact and
a reader multiplies it back exactly. trn2's e4m3 (max 240) encodes every value up to 240 like float8_e4m3fn.

CHANNEL ORDERS. The rows hold the channel orders the decode kernel's own rotations write (they read interleaved
pairs and emit the rotated evens then the rotated odds):

* MLA RoPE: Hy4's halves order as its graphs rotate it (``MLA_ROPE_TO_ROW`` is the identity): the kernel reads the
  checkpoint's interleaved pairs and emits ``[rotated evens, rotated odds]``, which is Hy4's halves.
* Index key (128 bf16): the decode's weights take Hy4's trailing rope pairs ``(64 + j, 96 + j)`` to the leading
  interleaved pairs, and the kernel emits ``[rotated evens, rotated odds, pass]``, so the key's channel ``c`` is Hy4's
  ``INDEX_TO_ROW[c]`` = ``[64 .. 127, 0 .. 63]``.
  Scores are invariant under the common permutation of a query and its keys."""

from __future__ import annotations

import torch

import os as _os

# The cache scale shared by the prefill's row writer and the decode kernel (the decode launch must pass this value):
# rows hold value / KV_SCALE clamped to e4m3's 240, read back x KV_SCALE. 2^-3 (Hy4's serving KV_FP8_SCALE 8) bounds
# |latent| by 30; 2^-6 (3.75) saturates in Hy4's deeper layers (|latent| 5.0 at layer 44, 14.3 at layer 77 on a short
# prompt). Subnormals start below 2^-9. HY4CP_KV_SCALE_LOG2 overrides it (A/B only).
KV_SCALE_LOG2 = int(_os.environ.get("HY4CP_KV_SCALE_LOG2", "-3"))
KV_SCALE = 2.0 ** KV_SCALE_LOG2
LATENT = 512
ROPE = 64
ROW_WORDS = 320
E4M3_MAX = 240.0


def _rope_to_row(rope: int = ROPE) -> torch.Tensor:
    return torch.arange(rope)


#: row channel j of the MLA rope holds Hy4 (halves-order) channel MLA_ROPE_TO_ROW[j]
MLA_ROPE_TO_ROW = _rope_to_row()


def _index_to_row(dim: int = 128, rope: int = 64) -> torch.Tensor:
    nope = dim - rope
    return torch.cat([nope + torch.arange(rope), torch.arange(nope)])


#: decode index channel c holds Hy4 index channel INDEX_TO_ROW[c]
INDEX_TO_ROW = _index_to_row()


def pack(latent: torch.Tensor, k_pe_row: torch.Tensor, bitcast=None) -> torch.Tensor:
    """[n, 320] bf16 words of the rows of ``latent`` [n, 512] and ``k_pe_row`` [n, 64] (already in the row's channel
    order). ``bitcast(t, dtype)``: an fp8 -> bf16 reinterpret the graph can lower (Tensor.view on the host)."""
    view = bitcast or (lambda t, dtype: t.view(dtype))
    rope = (k_pe_row.float() * (1.0 / KV_SCALE)).to(torch.bfloat16)
    lat = (latent.float() * (1.0 / KV_SCALE)).clamp(-E4M3_MAX, E4M3_MAX)
    # channel 256 a + 128 b + p -> byte 256 a + 2 p + b: a transpose of [a, b, p]'s last two axes
    lat = lat.reshape(-1, 2, 2, 128).permute(0, 1, 3, 2).reshape(-1, LATENT).to(torch.float8_e4m3fn).contiguous()
    return torch.cat([rope, view(lat, torch.bfloat16)], dim=1)


def unpack(rows: torch.Tensor) -> tuple:
    """(latent [n, 512], k_pe_row [n, 64]) bf16 of packed rows [n, 320] bf16 (host)."""
    rope = (rows[:, :ROPE].float() * KV_SCALE).to(torch.bfloat16)
    lat = rows[:, ROPE:].contiguous().view(torch.uint8).reshape(-1, 2, 128, 2).permute(0, 1, 3, 2)
    lat = lat.reshape(-1, LATENT).contiguous().view(torch.float8_e4m3fn).float() * KV_SCALE
    return lat.to(torch.bfloat16), rope


def unpack_t(rows: torch.Tensor, bitcast=None) -> torch.Tensor:
    """[n, 576] bf16 ``[latent, k_pe_row]`` of packed rows [n, 320] bf16 words, in graph ops (the attention's read)."""
    view = bitcast or (lambda t, dtype: t.view(dtype))
    rope = rows[:, :ROPE].float() * KV_SCALE
    lat8 = view(rows[:, ROPE:].contiguous(), torch.float8_e4m3fn)  # [n, 512] in byte order
    lat = lat8.float().reshape(-1, 2, 128, 2).permute(0, 1, 3, 2).reshape(-1, LATENT) * KV_SCALE
    return torch.cat([lat, rope], dim=1).to(torch.bfloat16)
