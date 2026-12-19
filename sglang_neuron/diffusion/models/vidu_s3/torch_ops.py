# SPDX-License-Identifier: Apache-2.0
"""Torch versions of Vidu S3's Triton-only RoPE ops (``sglang.kernels.ops.attention.vidu_s3_rope``).

SGLang's Vidu S3 builds its RoPE tables and applies its split-half rotations with Triton kernels that
raise off CUDA. These are the same computations in torch, in the kernels' FP32 operation order, so the
upstream modules run on the CPU and on Neuron. ``install`` rebinds the names the Vidu S3 DiT modules
imported.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

import torch
from sglang.kernels.ops.attention.vidu_s3_rope import RotaryPhases
from torch import Tensor

_LOG_BASE = math.log(256)


def _frequencies(local_pair: Tensor, inverse_width: Tensor, mode: str) -> Tensor:
    index = local_pair.to(torch.float32)
    if mode == "exp2":
        return torch.exp2((-16.0 * index) * inverse_width)
    if mode == "pow":
        return 1.0 / torch.pow(torch.tensor(256.0), (2.0 * index) * inverse_width)
    if mode == "exp":
        return torch.exp(((-2.0 * index) * inverse_width) * _LOG_BASE)
    raise ValueError(f"RoPE mode {mode!r}: expected exp, exp2 or pow")


#: Tables kept per argument set. A chunk's tables repeat once the rolling window is full (the history offset stops
#: moving), so this rebuilds them only while it fills; on Neuron each rebuild is host work and an upload, which
#: drains the device queue. Each entry is two [tokens, head_dim / 2] FP32 tables on the device.
_TABLE_CACHE_SIZE = 16


def video_rotary(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    head_dim: int,
    device: torch.device,
    *,
    mode: str,
    pinned: bool = False,
) -> RotaryPhases:
    """T/H/W tables in frame/row/column raster order: [tokens, head_dim / 2] FP32. Shared with earlier calls of the
    same arguments: read-only."""
    return _video_rotary(tuple(tuple(grid) for grid in grids), start, head_dim, torch.device(device), mode, pinned)


def temporal_rotary(
    start: int,
    length: int,
    dim: int,
    device: torch.device,
    *,
    mode: str,
    interpolation: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> RotaryPhases:
    """An audio interval or a one-row full-head segment table: [length, dim / 2]. Shared with earlier calls of the
    same arguments: read-only."""
    return _temporal_rotary(start, length, dim, torch.device(device), mode, interpolation, dtype)


@functools.lru_cache(maxsize=_TABLE_CACHE_SIZE)
def _video_rotary(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    head_dim: int,
    device: torch.device,
    mode: str,
    pinned: bool,
) -> RotaryPhases:
    if head_dim <= 0 or head_dim % 16:
        raise ValueError("Video RoPE requires a positive head dimension divisible by 16")
    grids = tuple(tuple(grid) for grid in grids)
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    times, ys, xs = [], [], []
    frame_start = start
    for frames, height, width in grids:
        n = frames * height * width
        local = torch.arange(n, dtype=torch.int64)
        times.append(
            torch.zeros(n, dtype=torch.int64) if pinned else local // (height * width) + frame_start
        )
        ys.append((local // width) % height)
        xs.append(local % width)
        frame_start += frames
    if not times:
        empty = torch.empty((0, head_dim // 2), dtype=torch.float32, device=device)
        return RotaryPhases(empty, empty.clone(), widths)
    time, y, x = torch.cat(times), torch.cat(ys), torch.cat(xs)
    pair = torch.arange(head_dim // 2, dtype=torch.int64)
    first = pair < widths[0] // 2
    second = pair < (widths[0] + widths[1]) // 2
    local_pair = torch.where(
        first, pair, torch.where(second, pair - widths[0] // 2, pair - (widths[0] + widths[1]) // 2)
    )
    # The kernel multiplies by an FP32 reciprocal of each axis width.
    inverse_width = torch.where(
        first,
        torch.tensor(1.0 / widths[0], dtype=torch.float32),
        torch.where(
            second,
            torch.tensor(1.0 / widths[1], dtype=torch.float32),
            torch.tensor(1.0 / widths[2], dtype=torch.float32),
        ),
    )
    position = torch.where(first[None], time[:, None], torch.where(second[None], y[:, None], x[:, None]))
    angle = position.to(torch.float32) * _frequencies(local_pair, inverse_width, mode)[None]
    return RotaryPhases(torch.cos(angle).to(device), torch.sin(angle).to(device), widths)


@functools.lru_cache(maxsize=_TABLE_CACHE_SIZE)
def _temporal_rotary(
    start: int,
    length: int,
    dim: int,
    device: torch.device,
    mode: str,
    interpolation: float,
    dtype: torch.dtype,
) -> RotaryPhases:
    if dim <= 0 or dim % 2:
        raise ValueError("Temporal RoPE requires a positive even width")
    token = torch.arange(length, dtype=torch.int64)
    position = (token + start).to(torch.float32) * torch.tensor(1.0 / interpolation, dtype=torch.float32)
    local_pair = torch.arange(dim // 2, dtype=torch.int64)
    inverse_width = torch.tensor(1.0 / dim, dtype=torch.float32)
    angle = position[:, None] * _frequencies(local_pair, inverse_width, mode)[None]
    return RotaryPhases(
        torch.cos(angle).to(device=device, dtype=dtype),
        torch.sin(angle).to(device=device, dtype=dtype),
        (dim,),
    )


def _rotate_half(x: Tensor, widths: tuple[int, ...]) -> Tensor:
    """The partner of each rotating channel, negated in each axis's first half."""
    parts, start = [], 0
    for width in widths:
        half = width // 2
        a, b = x[..., start : start + half], x[..., start + half : start + width]
        parts += [-b, a]
        start += width
    return torch.cat(parts, dim=-1)


def _expand_table(table: Tensor, widths: tuple[int, ...]) -> Tensor:
    """[rows, rotary / 2] -> [rows, rotary]: each axis's half-table repeated over both halves."""
    parts, start = [], 0
    for width in widths:
        half = table[:, start : start + width // 2]
        parts += [half, half]
        start += width // 2
    return torch.cat(parts, dim=-1)


def apply_rotary(
    x: Tensor,
    phases: RotaryPhases,
    *,
    fused: bool = False,
    low_precision: bool = False,
    output_dtype: torch.dtype | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Rotate [T,H,D] or [B,H,T,D]; channels past the rotary widths pass through."""
    if x.ndim not in (3, 4):
        raise ValueError("RoPE requires a tensor shaped [T,H,D] or [B,H,T,D]")
    cosine, sine, widths = phases
    rotary = sum(widths)
    if cosine.ndim != 2 or cosine.shape != sine.shape or cosine.shape[1] != rotary // 2 or rotary > x.shape[-1]:
        raise ValueError("RoPE table shape does not match the token and head dimensions")
    dtype = output_dtype or x.dtype
    cos = _expand_table(cosine.to(torch.float32), widths)
    sin = _expand_table(sine.to(torch.float32), widths)
    # Tables are [tokens, rotary]; broadcast over heads (and batch).
    cos, sin = (cos[:, None], sin[:, None]) if x.ndim == 3 else (cos[None, None], sin[None, None])
    own = x[..., :rotary].to(torch.float32)
    other = _rotate_half(own, widths)
    if low_precision and x.dtype != torch.float32:
        value = ((own * cos).to(x.dtype).float() + (other * sin).to(x.dtype).float()).to(x.dtype).float()
    else:
        # fused (fma) and unfused differ only in the last bit on CUDA; torch has no FP32 fma here.
        value = own * cos + other * sin
    result = torch.cat([value, x[..., rotary:].to(torch.float32)], dim=-1).to(dtype)
    if out is not None:
        out.copy_(result)
        return out
    return result


#: The modules that imported the Triton ops by name.
_USERS = (
    "sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini",
    "sglang.multimodal_gen.runtime.models.dits.vidu_s3.pro",
    "sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner",
)


def install() -> None:
    """Rebind the Vidu S3 DiT modules' RoPE ops to these."""
    import importlib

    for name in _USERS:
        module = importlib.import_module(name)
        for op in (video_rotary, temporal_rotary, apply_rotary):
            if op.__name__ not in vars(module):
                raise RuntimeError(f"{name} no longer imports {op.__name__}; re-validate vidu_s3.torch_ops")
            setattr(module, op.__name__, op)
