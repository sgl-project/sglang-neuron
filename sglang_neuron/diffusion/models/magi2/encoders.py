# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's conditioning encoders on Neuron: the Wan2.2 VAE encoder (first frame, reference images and videos) and
the EAR VAE encoder (reference audios and the videos' audio tracks).

Both are written here as plain functions over the weights of SGLang's modules (``Magi2WanEncoder.encoder`` and
``Magi2EarVAE.encoder``), so one forward serves the host (CPU) check and the Neuron graphs.

Wan2.2 encoder (``WanEncoder3d``, causal in time)
    SGLang encodes a clip in causal chunks: frame 0, then 4 frames at a time, every causal 3 x 3 x 3 conv keeping
    the last two frames of its input (``feat_cache``), every temporal downsample its last frame. Here a chunk is one
    graph call with that state as explicit tensors: the *first* graph (T = 1, zero history, so only the last
    temporal tap of each 3-tap conv is live) and the *step* graph (T = 4). A missing history frame is a zero frame
    -- the causal zero padding SGLang applies -- so every step chunk has the same cache shapes (one step graph per
    canvas). An image is a first chunk alone.

    Canvases: a graph runs on a fixed canvas (H, W) and takes the item's valid size as a runtime input. Every layer
    is per-pixel except the spatial convolutions (zero padding), the 2 x 2 average shortcut and the mid-block
    attention, so with the pixels outside the valid size zeroed before each spatial conv and masked out of the
    attention keys, the valid region is the unpadded encode (exact; the 2 x 2 blocks never straddle the border since
    the valid size is a multiple of 16 pixels). So every reference video size shares a few canvases, not one graph
    per aspect ratio.

    Row sharding: a canvas may be cut into ``n`` horizontal bands over a group of ``n`` ranks (``n`` in 1, 4, 8: a
    replica group must be whole devices under LNC 2). A 3 x 3 conv then takes one halo row from each neighbour, a
    stride-2 downsample one row from the band below, and the attention gathers the keys / values of all bands.
    The causal caches are per pixel, so each rank keeps its band's.

EAR encoder (Oobleck: 1-D convs + Snake, total stride 1024, no attention)
    Its receptive field is finite (:func:`ear_receptive_field`, ~9.5k samples), so a clip is encoded in fixed tiles
    (``EAR_TILE_ROWS`` output rows plus a halo of ``EAR_HALO_ROWS`` rows each side, 1024 samples a row): every tile
    output row sees exactly the samples it sees in the whole-clip encode, once the positions outside the clip are
    zeroed before each conv (the clip's own zero padding; tile bounds are a runtime input). One graph for every
    audio length, and the tiles of all clips are spread over the EAR ranks.

Placement (:class:`NeuronConditionEncoder`): the Wan encoder on ``WAN_RANKS`` (SP group 0 = devices 0 and 1), the EAR
encoder on ``EAR_RANKS`` (SP group 1 = devices 2 and 3), so audio overlaps the visual encode. Images are data
parallel (longest-first onto the least loaded rank, the first frame on rank 0, which holds it), videos one at a
time over all ``WAN_RANKS`` row-sharded; every rank decodes its own media from the shared filesystem. The latents
then go from each owner to every rank (host broadcasts).
"""

from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)

#: neuronx-cc flags of the encoder graphs (the VAE decoders' set)
ENCODER_COMPILER_ARGS = (
    "--model-type=unet-inference",
    "--auto-cast=none",
    "--internal-max-instruction-limit=15000000",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
)
WAN_RANKS = tuple(range(0, 8))
EAR_RANKS = tuple(range(8, 16))
#: row shards of a reference video (and of an image when ``MAGI2_WAN_IMAGE_SHARDS`` > 1)
VIDEO_SHARDS = int(os.environ.get("MAGI2_WAN_VIDEO_SHARDS", "8"))
IMAGE_SHARDS = int(os.environ.get("MAGI2_WAN_IMAGE_SHARDS", "1"))
#: canvas width granule (pixels); the height granule is 16 x shards (every band the same latent rows)
CANVAS_W_GRANULE = 64
#: EAR tile: output rows (1024 samples each) per tile and halo rows each side (>= the receptive field)
EAR_TILE_ROWS = int(os.environ.get("MAGI2_EAR_TILE_ROWS", "176"))
EAR_HALO_ROWS = 10
_EAR_HOP = 1024
_PATCH = 2
_LEVELS = 4  # Wan encoder resolution levels (level l at 1 / 2**l of the patchified size)


# ======================================================================================================================
# Row exchange (halo / gather) of a row-sharded canvas
# ======================================================================================================================


class LocalRows:
    """One band = the whole canvas: halos are the zero padding."""

    shards, index = 1, 0

    def halo(self, x: Tensor, top: bool, bottom: bool) -> Tensor:
        return F.pad(x, (0, 0, int(top), int(bottom)))

    def gather(self, x: Tensor) -> Tensor:
        return x


def _pick(line: Tensor, mask: Tensor) -> Tensor:
    """``line`` [n, ...]'s slot selected by the one-hot (or all-zero) ``mask`` [n]: exact, one term plus zeros."""
    return (line * mask.view(-1, *([1] * (line.ndim - 1))).to(line.dtype)).sum(0)


class _GatherRows:
    """Bands over ``n`` ranks with an all-gather primitive ``all_gather(t) -> [n, *t.shape]`` (slot = band index);
    ``before`` / ``after`` one-hot select the band above / below (all zero at the canvas border)."""

    def __init__(self, n: int, index: int, all_gather, before: Tensor, after: Tensor):
        self.shards, self.index = n, index
        self._all_gather, self._before, self._after = all_gather, before, after

    def halo(self, x: Tensor, top: bool, bottom: bool) -> Tensor:
        h = x.shape[-2]
        edges = torch.stack([x.narrow(-2, 0, 1), x.narrow(-2, h - 1, 1)])  # [2, ..., 1, w]
        line = self._all_gather(edges)  # [n, 2, ..., 1, w]
        parts = [x]
        if top:
            parts.insert(0, _pick(line[:, 1], self._before))  # the band above's last row
        if bottom:
            parts.append(_pick(line[:, 0], self._after))  # the band below's first row
        return torch.cat(parts, dim=-2)

    def gather(self, x: Tensor) -> Tensor:
        """[..., rows, ...] tokens of this band -> all bands' (band order) along dim 2 ([bt, 1, tokens, c])."""
        g = self._all_gather(x)  # [n, bt, 1, tok, c]
        return torch.cat(list(g.unbind(0)), dim=2)


def band_masks(n: int, index: int) -> tuple[Tensor, Tensor]:
    before = torch.zeros(n)
    after = torch.zeros(n)
    if index > 0:
        before[index - 1] = 1
    if index < n - 1:
        after[index + 1] = 1
    return before, after


class ThreadRows(_GatherRows):
    """CPU emulation of ``n`` bands as ``n`` threads in lockstep (the check scripts' stand-in for a collective)."""

    class Board:
        def __init__(self, n: int):
            self.n = n
            self.slots = [None] * n
            self.barrier = threading.Barrier(n)

    def __init__(self, board: "ThreadRows.Board", index: int):
        def all_gather(t):
            board.slots[index] = t
            board.barrier.wait()
            out = torch.stack(list(board.slots))
            board.barrier.wait()
            return out

        super().__init__(board.n, index, all_gather, *band_masks(board.n, index))


def run_bands(n: int, fn):
    """``fn(rows, index)`` on ``n`` threads, one band each; their results in band order."""
    board = ThreadRows.Board(n)
    results, errors = [None] * n, []

    def work(i):
        try:
            results[i] = fn(ThreadRows(board, i), i)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            board.barrier.abort()

    threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


# ======================================================================================================================
# Wan2.2 encoder, one causal chunk
# ======================================================================================================================


@dataclass
class _Ctx:
    """Per-call context of the traced forward: the band exchange, and the valid region (or None: all valid).
    ``valid``: float tensor [3] = (valid rows, valid columns, this band's first row), level-0 (patchified) units."""

    rows: object
    valid: Tensor | None
    first: bool
    exact_first: bool = False
    _masks: dict = field(default_factory=dict)

    def mask(self, x: Tensor, level: int) -> Tensor:
        """``x`` [..., h, w] at ``level`` with the pixels outside the valid region zeroed."""
        if self.valid is None:
            return x
        h, w = x.shape[-2], x.shape[-1]
        key = (level, h, w)
        m = self._masks.get(key)
        if m is None:
            s = float(2 ** level)
            v = self.valid.to(torch.float32)
            rows = torch.arange(h, device=x.device, dtype=torch.float32) + v[2] / s
            cols = torch.arange(w, device=x.device, dtype=torch.float32)
            m = (rows < v[0] / s).float()[:, None] * (cols < v[1] / s).float()[None, :]
            m = self._masks[key] = m.to(x.dtype)
        return x * m

    def key_bias(self, h_local: int, w: int, level: int, device) -> Tensor | None:
        """Additive attention bias [1, tokens of all bands] masking the keys outside the valid region."""
        if self.valid is None:
            return None
        s = float(2 ** level)
        v = self.valid.to(torch.float32)
        rows = torch.arange(h_local * self.rows.shards, device=device, dtype=torch.float32)
        cols = torch.arange(w, device=device, dtype=torch.float32)
        ok = (rows < v[0] / s).float()[:, None] * (cols < v[1] / s).float()[None, :]
        return ((ok - 1.0) * 1e30).reshape(1, -1)


def _spatial_pad(x: Tensor, ctx: _Ctx, level: int) -> Tensor:
    """The 3 x 3 conv's one-pixel zero padding: columns locally, rows from the neighbouring bands."""
    x = F.pad(ctx.mask(x, level), (1, 1))
    return ctx.rows.halo(x, top=True, bottom=True)


def _causal_conv(conv, x: Tensor, cache: Tensor | None, ctx: _Ctx, level: int, bias: bool = True):
    """A ``WanCausalConv3d`` 3 x 3 x 3 (causal time padding 2): output, and the cache for the next chunk (the last two
    frames of the conv input, zero frames where the clip has none)."""
    b = conv.bias if bias else None
    if ctx.first:
        new_cache = F.pad(x, (0, 0, 0, 0, 1, 0)) if x.shape[2] == 1 else x[:, :, -2:]
        if ctx.exact_first:  # SGLang's own arithmetic: two zero frames and the full kernel
            inp, weight = F.pad(x, (0, 0, 0, 0, 2, 0)), conv.weight
        else:  # zero history: only the last temporal tap is live
            inp, weight = x, conv.weight[:, :, 2:]
    else:
        inp = torch.cat([cache, x], dim=2)
        new_cache, weight = inp[:, :, -2:], conv.weight
    return F.conv3d(_spatial_pad(inp, ctx, level), weight, b), new_cache


def _rms(norm, x: Tensor, conv_bias: Tensor | None = None) -> Tensor:
    """``WanRMS_norm.forward``."""
    if conv_bias is not None:
        x = x + conv_bias.to(x.dtype).view(1, -1, 1, 1, 1)
    y = F.normalize(x, dim=1) * norm.scale * norm.gamma
    return y + norm.bias if isinstance(norm.bias, Tensor) else y


def _resblock(m, x: Tensor, caches, out_caches, ctx: _Ctx, level: int) -> Tensor:
    """``residual_block_forward`` (conv1's bias deferred into norm2, as SGLang)."""
    sc = m.conv_shortcut
    h = x if not hasattr(sc, "weight") else F.conv3d(x, sc.weight, sc.bias)
    y = F.silu(_rms(m.norm1, x))
    y, c1 = _causal_conv(m.conv1, y, next(caches, None), ctx, level, bias=False)
    y = F.silu(_rms(m.norm2, y, conv_bias=m.conv1.bias))
    y, c2 = _causal_conv(m.conv2, y, next(caches, None), ctx, level)
    out_caches += [c1, c2]
    return y + h


def _downsample(m, x: Tensor, caches, out_caches, ctx: _Ctx, level: int) -> Tensor:
    """``resample_forward`` (downsample2d / downsample3d): zero pad right / bottom, 3 x 3 stride 2, then for 3d the
    causal temporal conv (kernel 3, stride 2) over the last frame of the previous chunk and this chunk."""
    b, c, t, h, w = x.shape
    conv = m.resample[1]
    y = F.pad(ctx.mask(x, level), (0, 1))
    y = ctx.rows.halo(y, top=False, bottom=True)
    y = y.permute(0, 2, 1, 3, 4).reshape(b * t, c, h + 1, w + 1)
    y = F.conv2d(y, conv.weight, conv.bias, stride=2)
    y = y.view(b, t, y.shape[1], y.shape[2], y.shape[3]).permute(0, 2, 1, 3, 4)
    if m.mode != "downsample3d":
        return y
    if ctx.first:
        out_caches.append(y[:, :, -1:])
        return y
    prev = next(caches)
    out_caches.append(y[:, :, -1:])
    tc = m.time_conv
    return F.conv3d(torch.cat([prev[:, :, -1:], y], dim=2), tc.weight, tc.bias, stride=tc.stride)


def _attention(m, x: Tensor, ctx: _Ctx, level: int) -> Tensor:
    """``attention_block_forward``: one head over the frame's pixels (the keys / values of every band)."""
    identity = x
    b, c, t, h, w = x.shape
    y = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    y = F.normalize(y, dim=1) * m.norm.scale * m.norm.gamma
    qkv = F.conv2d(y, m.to_qkv.weight, m.to_qkv.bias)
    qkv = qkv.reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous()
    q, k, v = qkv.chunk(3, dim=-1)
    if ctx.rows.shards > 1:
        k, v = ctx.rows.gather(k.contiguous()), ctx.rows.gather(v.contiguous())
    bias = ctx.key_bias(h, w, level, x.device)
    if bias is not None:
        bias = bias.to(q.dtype).view(1, 1, 1, -1)
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    o = o.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
    o = F.conv2d(o, m.proj.weight, m.proj.bias)
    o = o.view(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    return o + identity


def wan_encode_chunk(vae, x: Tensor, caches: list[Tensor] | None, ctx: _Ctx, scale: Tensor, shift: Tensor):
    """One causal chunk through ``vae`` (SGLang's ``Magi2WanEncoder``): patchified pixels ``x`` [1, 12, T, h, w]
    (``T`` 1 for the first chunk, 4 after; ``h`` this band's rows) -> (normalized latent means [1, 48, 1, h / 8,
    w / 8], the caches for the next chunk)."""
    enc = vae.encoder
    it = iter(caches) if caches is not None else iter(())
    out: list[Tensor] = []
    y, c0 = _causal_conv(enc.conv_in, x, next(it, None), ctx, 0)
    out.append(c0)
    for level, block in enumerate(enc.down_blocks):
        x_copy = y
        for r in block.resnets:
            y = _resblock(r, y, it, out, ctx, level)
        if block.downsampler is not None:
            y = _downsample(block.downsampler, y, it, out, ctx, level)
        y = y + block.avg_shortcut(x_copy)
    mid = enc.mid_block
    y = _resblock(mid.resnets[0], y, it, out, ctx, _LEVELS - 1)
    for attn, r in zip(mid.attentions, mid.resnets[1:]):
        y = _attention(attn, y, ctx, _LEVELS - 1)
        y = _resblock(r, y, it, out, ctx, _LEVELS - 1)
    y = F.silu(_rms(enc.norm_out, y))
    y, c_out = _causal_conv(enc.conv_out, y, next(it, None), ctx, _LEVELS - 1)
    out.append(c_out)
    q = vae.quant_conv
    mu = F.conv3d(y, q.weight, q.bias)[:, : vae.z_dim]
    return (mu - shift) * scale, out


def wan_scale_shift(vae, device=None, dtype=torch.float32) -> tuple[Tensor, Tensor]:
    from sglang.multimodal_gen.configs.models.vaes.base import get_channelwise_decode_scale_and_shift

    scale, shift = get_channelwise_decode_scale_and_shift(vae.config.arch_config, torch.device("cpu"), torch.float32)
    return scale.to(device, dtype), shift.to(device, dtype)


# ----------------------------------------------------------------------------------------------------------------------
# Pixels, canvases, bands (host side)
# ----------------------------------------------------------------------------------------------------------------------


def frames_to_pixels(frames) -> Tensor:
    """[T, H, W, 3] uint8 (numpy or tensor) -> [1, 3, T, H, W] fp32 in [-1, 1] (SGLang's ``_frames_chunk_to_pixels``)."""
    t = torch.from_numpy(frames) if not isinstance(frames, Tensor) else frames
    return t.permute(3, 0, 1, 2).unsqueeze(0).float().div_(127.5).sub_(1.0)


def patchify(x: Tensor) -> Tensor:
    """``b c f (h q) (w r) -> b (c r q) f h w`` (q = r = 2)."""
    b, c, f, hh, ww = x.shape
    x = x.view(b, c, f, hh // _PATCH, _PATCH, ww // _PATCH, _PATCH)  # b c f h q w r
    return x.permute(0, 1, 6, 4, 2, 3, 5).reshape(b, c * _PATCH * _PATCH, f, hh // _PATCH, ww // _PATCH)


def canvas_for(height: int, width: int, shards: int) -> tuple[int, int]:
    """The canvas (H, W) pixels of an item: height up to whole bands of whole latent rows, width up to the granule
    (an item of exactly that size runs unmasked)."""
    hg = 16 * shards
    h = -(-height // hg) * hg
    w = width if shards == 1 and height == h else -(-width // CANVAS_W_GRANULE) * CANVAS_W_GRANULE
    return h, w


def to_canvas(pixels: Tensor, canvas: tuple[int, int]) -> Tensor:
    """[1, 3, T, h, w] -> zero padded on the bottom / right to the canvas."""
    hh, ww = pixels.shape[-2:]
    return F.pad(pixels, (0, canvas[1] - ww, 0, canvas[0] - hh))


def band_rows(x: Tensor, shards: int, index: int) -> Tensor:
    """Band ``index`` of ``shards`` of the (patchified) rows of ``x`` [..., h, w]."""
    rows = x.shape[-2] // shards
    return x[..., index * rows:(index + 1) * rows, :]


def zero_caches_like(caches: list[Tensor]) -> list[Tensor]:
    return [torch.zeros_like(c) for c in caches]


# ----------------------------------------------------------------------------------------------------------------------
# Whole items on the host (the CPU path; also the per-band driver of the CPU band emulation)
# ----------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def wan_encode_frames(vae, frames, *, rows=None, band: tuple[int, int] | None = None,
                      canvas: tuple[int, int] | None = None, exact_first: bool = True, chunk_fn=None) -> Tensor:
    """[T, H, W, 3] uint8 frames (T = 1 or 4k + 1), or [1, 3, T, H, W] pixels in [-1, 1] -> normalized latent means
    [48, T', H / 16, W / 16] fp32 of this band's rows. ``rows``: the band exchange of the host forward (None: the
    whole canvas); ``chunk_fn(x, caches, valid, first, keep_cache) -> (mu, caches)`` replaces the host forward (the
    device graphs), ``band`` = (bands, this band) then."""
    pixels = frames if isinstance(frames, Tensor) and frames.dtype != torch.uint8 else None
    total = pixels.shape[2] if pixels is not None else frames.shape[0]
    height, width = tuple(pixels.shape[-2:]) if pixels is not None else tuple(frames.shape[1:3])
    canvas = tuple(canvas or (height, width))
    rows = rows or LocalRows()
    shards, index = band or (rows.shards, rows.index)
    masked = canvas != (height, width)
    lat_rows = canvas[0] // 2 // shards
    valid = torch.tensor([height / 2, width / 2, index * lat_rows], dtype=torch.float32) if masked else None
    scale, shift = wan_scale_shift(vae) if chunk_fn is None else (None, None)
    caches, outs = None, []
    chunks = 1 + (total - 1) // 4
    for i in range(chunks):
        start, end = (0, 1) if i == 0 else (1 + 4 * (i - 1), 1 + 4 * i)
        chunk = pixels[:, :, start:end] if pixels is not None else frames_to_pixels(frames[start:end])
        x = band_rows(patchify(to_canvas(chunk, canvas)), shards, index)
        if chunk_fn is not None:
            mu, caches = chunk_fn(x, caches, valid, i == 0, i + 1 < chunks)
        else:
            ctx = _Ctx(rows=rows, valid=valid, first=i == 0, exact_first=exact_first)
            mu, caches = wan_encode_chunk(vae, x, caches, ctx, scale, shift)
        outs.append(mu.float())
    lat = torch.cat(outs, dim=2)[0]
    if masked:  # crop the canvas padding (this band's valid rows)
        r0 = index * (canvas[0] // 16 // shards)
        keep = max(0, min(lat.shape[-2], height // 16 - r0))
        lat = lat[..., :keep, : width // 16]
    return lat.contiguous()


def wan_encode_banded(vae, frames, shards: int, canvas: tuple[int, int] | None = None, **kw) -> Tensor:
    """:func:`wan_encode_frames` over ``shards`` emulated bands (threads), the band rows concatenated."""
    if canvas is None:
        h, w = (frames.shape[-2:] if isinstance(frames, Tensor) and frames.dtype != torch.uint8 else frames.shape[1:3])
        canvas = canvas_for(h, w, shards)
    parts = run_bands(shards, lambda rows, i: wan_encode_frames(vae, frames, rows=rows, canvas=canvas, **kw))
    return torch.cat(parts, dim=-2)


# ======================================================================================================================
# EAR encoder, tiled
# ======================================================================================================================


def _conv_weight(conv) -> Tensor:
    """A (possibly weight-normed) conv's weight: ``WeightNorm.compute_weight``."""
    if hasattr(conv, "weight_g"):
        return torch._weight_norm(conv.weight_v, conv.weight_g, 0)
    return conv.weight


def _conv1d(conv, x: Tensor) -> Tensor:
    return F.conv1d(x, _conv_weight(conv), conv.bias, conv.stride, conv.padding, conv.dilation)


def _ear_layers(encoder):
    """The encoder's ops in order: ("conv", conv, level) / ("res", unit, level) / ("snake", m, level)."""
    seq = list(encoder)
    ops = [("conv", seq[0], 0)]
    level = 0
    for block in seq[1:-2]:
        for unit in list(block)[:3]:
            ops.append(("res", unit, level))
        ops.append(("snake", block[3], level))
        ops.append(("conv", block[4], level))
        level += 1
    ops.append(("snake", seq[-2], level))
    ops.append(("conv", seq[-1], level))
    return ops


def ear_receptive_field(encoder) -> tuple[int, int]:
    """(left, right) input samples one output row (at level 5, ``_EAR_HOP`` samples) reads beyond its own hop."""
    lo, hi = 0, 0  # needed range at the current level, relative to the output position (in that level's units)
    for kind, m, _ in reversed(_ear_layers(encoder)):
        convs = [m] if kind == "conv" else ([m.conv2, m.conv1] if kind == "res" else [])
        for c in convs:
            (k,), (s,), (p,), (d,) = c.kernel_size, c.stride, c.padding, c.dilation
            lo, hi = lo * s - p, hi * s - p + d * (k - 1)
    return -lo, hi - (_EAR_HOP - 1)


def ear_level_lengths(samples: int, levels: int = 6) -> list[int]:
    """Valid length at each level (stride products 1, 2, 8, 32, 128, 1024): nested floors."""
    out, n = [samples], samples
    for s in (2, 4, 4, 4, 8)[: levels - 1]:
        n //= s
        out.append(n)
    return out


_EAR_STRIDES = (1, 2, 8, 32, 128, 1024)


def ear_tile_plan(samples: int, tile_rows: int = EAR_TILE_ROWS, halo_rows: int = EAR_HALO_ROWS):
    """[(first output row, rows, input start sample, bounds [6, 2])] tiles covering ``samples // 1024`` rows;
    bounds = (lo, hi) of the valid positions at each level in tile-local units."""
    total = samples // _EAR_HOP
    lengths = ear_level_lengths(samples)
    tiles = []
    for r0 in range(0, total, tile_rows):
        start = (r0 - halo_rows) * _EAR_HOP
        bounds = torch.tensor([[-start / s, lengths[i] - start / s] for i, s in enumerate(_EAR_STRIDES)],
                              dtype=torch.float32)
        tiles.append((r0, min(tile_rows, total - r0), start, bounds))
    return tiles


def ear_tile_input(wave: Tensor, start: int, tile_rows: int = EAR_TILE_ROWS, halo_rows: int = EAR_HALO_ROWS) -> Tensor:
    """[2, S] -> the tile's samples [1, 2, (tile + 2 halo) * 1024], zeros outside the clip."""
    length = (tile_rows + 2 * halo_rows) * _EAR_HOP
    lo, hi = max(start, 0), min(start + length, wave.shape[1])
    out = wave.new_zeros(1, 2, length)
    if hi > lo:
        out[0, :, lo - start:hi - start] = wave[:, lo:hi]
    return out


def _bound(x: Tensor, bounds: Tensor, level: int) -> Tensor:
    pos = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32)
    m = (pos >= bounds[level, 0]).float() * (pos < bounds[level, 1]).float()
    return x * m.to(x.dtype)


def ear_encode_tile(ear, x: Tensor, bounds: Tensor, halo_rows: int = EAR_HALO_ROWS) -> Tensor:
    """One tile [1, 2, L] -> its core rows' normalized means [1, 64, L / 1024 - 2 halo] (``Magi2EarVAE.encode``
    restricted to the tile; exact while the halo covers the receptive field)."""
    for kind, m, level in _ear_layers(ear.encoder):
        if kind == "conv":
            x = _conv1d(m, _bound(x, bounds, level))
        elif kind == "snake":
            x = m(x)
        else:
            y = _conv1d(m.conv1, _bound(m.snake1(x), bounds, level))
            x = x + _conv1d(m.conv2, m.snake2(y))
    mu = x[:, :64, halo_rows:x.shape[-1] - halo_rows]
    return (mu - ear.mean[None, :, None]) / ear.std[None, :, None]


@torch.no_grad()
def ear_encode_tiled(ear, wave: Tensor, tile_fn=None, tiles=None) -> Tensor:
    """[2, S] fp32 -> [S // 1024, 64] normalized means (``Magi2EarVAE.encode``), tile by tile; ``tile_fn(x, bounds)``
    overrides the tile encode (the device graph)."""
    wave = wave.to(ear.mean)
    rows = []
    for r0, n, start, bounds in (tiles or ear_tile_plan(wave.shape[1])):
        x = ear_tile_input(wave, start)
        out = tile_fn(x, bounds) if tile_fn is not None else ear_encode_tile(ear, x, bounds)
        rows.append(out[0, :, :n].T)
    return torch.cat(rows).contiguous()


# ======================================================================================================================
# Cost model (FLOPs) for planning
# ======================================================================================================================


def wan_flops_per_frame(height: int, width: int, first: bool) -> float:
    """Approximate FLOPs of one pixel frame (2 x MACs) of the encoder: convs + attention, the first-chunk form with
    one live temporal tap, the steady form with three (time downsampling amortized)."""
    taps = 1 if first else 3
    h, w = height // 2, width // 2
    px = [h * w / 4 ** lv for lv in range(4)]
    trate = [1.0, 1.0, 1.0 if first else 0.5, 1.0 if first else 0.25]
    f = 2 * px[0] * 12 * 160 * 9 * taps  # conv_in
    dims = [(160, 160), (160, 320), (320, 640), (640, 640)]
    for lv, (ci, co) in enumerate(dims):
        f += trate[lv] * 2 * px[lv] * 9 * taps * (ci * co + co * co + 2 * co * co)  # 2 resblocks
        if lv < 3:
            f += trate[lv] * 2 * (px[lv] / 4) * co * co * 9  # spatial downsample
    f += trate[3] * (4 * 2 * px[3] * 9 * taps * 640 * 640 + 2 * px[3] * 640 * 640 * 4 + 4 * px[3] ** 2 * 640)
    f += trate[3] * 2 * px[3] * 9 * taps * 640 * 96
    return f


def ear_flops(samples: int) -> float:
    f, n, c = 2 * samples * 2 * 128 * 7, samples, 128
    for width, s in zip((128, 256, 512, 1024, 2048), (2, 4, 4, 4, 8)):
        f += 3 * 2 * n * c * c * 8  # 3 residual units: 7-tap + 1x1
        n //= s
        f += 2 * n * c * width * 2 * s
        c = width
    return f + 2 * n * c * 128 * 3


# ======================================================================================================================
# Planning and the device runner
# ======================================================================================================================


@dataclass
class _Item:
    kind: str  # first_frame / ref_image / ref_video
    index: int
    source: object  # path; the first frame: None (rank 0 holds it) or its pixels when banded
    height: int
    width: int
    frames: int
    shards: int
    owner: int = 0  # the Wan rank (unbanded) or the first rank of the band group
    cost: float = 0.0


def image_size(path) -> tuple[int, int]:
    """(width, height) of an image as :func:`base_media.load_image` returns it (EXIF orientation), header only."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):
            w, h = h, w
    return w, h


def band_groups(ranks, shards: int) -> list[tuple[int, ...]]:
    return [tuple(ranks[i:i + shards]) for i in range(0, len(ranks), shards)]


def plan_visual(first_frame: bool, images: list[str], videos: list[str], width: int, height: int,
                wan_ranks=WAN_RANKS, image_shards: int = IMAGE_SHARDS, video_shards: int = VIDEO_SHARDS) -> list[_Item]:
    """The Wan items and their owners (on rank 0, which has probed the files): heaviest first onto the least loaded
    rank (a banded item onto the least loaded band group); the unbanded first frame stays on rank 0."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import base_media

    items = []
    if first_frame:
        items.append(_Item("first_frame", -1, None, height, width, 1, image_shards))
    for i, path in enumerate(images):
        bw, bh = base_media._select_bucket(*image_size(path))
        items.append(_Item("ref_image", i, path, bh, bw, 1, image_shards))
    for i, path in enumerate(videos):
        vw, vh = base_media.area_resize(*base_media.video_size(path), base_media.REFERENCE_VIDEO_PIXELS)
        seconds = min(base_media.media_seconds(path) or base_media.MAX_REFERENCE_SECONDS,
                      base_media.MAX_REFERENCE_SECONDS)
        frames = 1 + 4 * max(0, math.ceil((seconds * base_media.REFERENCE_VIDEO_FPS - 1) / 4))
        items.append(_Item("ref_video", i, path, vh, vw, frames, video_shards))
    loads = {r: 0.0 for r in wan_ranks}
    for it in items:
        it.cost = wan_flops_per_frame(it.height, it.width, it.frames == 1) * it.frames
    for it in sorted(items, key=lambda it: (it.kind != "first_frame", -it.cost, it.kind, it.index)):
        if it.shards == 1:
            it.owner = wan_ranks[0] if it.kind == "first_frame" else min(wan_ranks, key=lambda r: (loads[r], r))
            loads[it.owner] += it.cost
        else:
            group = min(band_groups(wan_ranks, it.shards), key=lambda g: (max(loads[r] for r in g), g))
            it.owner = group[0]
            for r in group:
                loads[r] += it.cost / it.shards
    return items


def _broadcast_piece(obj, src: int):
    """``src``'s picklable ``obj`` on every rank; an exception ``src`` passes is raised on every rank."""
    import torch.distributed as dist

    rank = dist.get_rank()
    meta = [None]
    if rank == src:
        meta = [("error", f"{type(obj).__name__}: {obj}") if isinstance(obj, BaseException) else ("ok", obj)]
    dist.broadcast_object_list(meta, src=src)
    status, payload = meta[0]
    if status == "error":
        if rank == src:
            raise obj
        raise RuntimeError(f"rank {src} failed: {payload}")
    return payload


class _DeviceRows(_GatherRows):
    """Bands over a band group (an all-gather in the graph)."""

    def __init__(self, group, n: int, index: int, before: Tensor, after: Tensor):
        from sglang_neuron.diffusion.models.magi2.dit import _all_gather

        def all_gather(t):
            return _all_gather(t.unsqueeze(0).contiguous(), group, n).view(n, *t.shape)

        super().__init__(n, index, all_gather, before, after)


def merge_pieces(merged: dict, items: list[_Item], n_audios: int, parents: list[int]) -> dict:
    """The owners' pieces -> SGLang's ``magi2_conditions`` payload (bands concatenated by row, audio tiles by row)."""
    by_kind = {(it.kind, it.index): it for it in items}

    def visual(kind, index):
        it = by_kind[(kind, index)]
        return torch.cat([merged[(kind, index, s)] for s in range(it.shards)], dim=-2).contiguous()

    ref_audios = []
    for j in range(n_audios):
        tiles = sorted(k[2] for k in merged if k[0] == "ref_audio" and k[1] == j)
        ref_audios.append(torch.cat([merged[("ref_audio", j, t)] for t in tiles]).contiguous())
    n_images = sum(it.kind == "ref_image" for it in items)
    n_videos = sum(it.kind == "ref_video" for it in items)
    return {
        "first_frame": visual("first_frame", -1) if ("first_frame", -1) in by_kind else None,
        "ref_images": [visual("ref_image", i) for i in range(n_images)],
        "ref_videos": [visual("ref_video", i) for i in range(n_videos)],
        "ref_audios": ref_audios,
        "audio_parents": list(parents),
    }


class NeuronConditionEncoder:
    """MAGI-2's conditions on the Neuron ranks: every rank calls :meth:`encode` with the same arguments (``image``
    only matters on rank 0) and gets SGLang's ``Magi2BaseReferenceStage`` payload (host fp32), as
    ``NeuronMagi2Model._encode_conditions``."""

    def __init__(self, model_path: str, device, *, wan_ranks=WAN_RANKS, ear_ranks=EAR_RANKS, dtype=torch.float32):
        import torch.distributed as dist

        from sglang_neuron.diffusion.neuron_api import register_process_group_replica_groups

        self.model_path, self.device, self.dtype = model_path, device, dtype
        self.rank = dist.get_rank()
        self.wan_ranks, self.ear_ranks = tuple(wan_ranks), tuple(ear_ranks)
        self._wan = self._ear = None
        self._graphs: dict = {}
        self._groups: dict = {}  # shards -> (process group, its ranks)
        # every rank creates the band groups (a collective call), in the same order
        for n in sorted({VIDEO_SHARDS, IMAGE_SHARDS} - {1}):
            parts = band_groups(self.wan_ranks, n)
            for ranks in parts:
                g = dist.new_group(list(ranks))
                if self.rank in ranks:
                    self._groups[n] = (g, ranks)
            if n in self._groups:
                register_process_group_replica_groups(self._groups[n][0].group_name, [list(p) for p in parts])

    # -- weights (each owner rank loads its encoder at its first use) --------------------------------------------------

    def _wan_module(self):
        if self._wan is None:
            from pathlib import Path
            from unittest import mock

            from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import Magi2BaseWanLoader
            from sglang.multimodal_gen.runtime.models.vaes import wanvae

            with mock.patch.object(wanvae, "get_sp_world_size", lambda: 1), \
                    mock.patch.object(wanvae, "get_sp_parallel_rank", lambda: 0):
                vae = Magi2BaseWanLoader.load_vae(Path(self.model_path) / "vae").eval()
            scale, shift = wan_scale_shift(vae, dtype=self.dtype)
            self._wan = (vae.to(self.device, self.dtype), scale.to(self.device), shift.to(self.device))
        return self._wan

    def _ear_module(self):
        if self._ear is None:
            from pathlib import Path

            from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import Magi2EarLoader

            ear = Magi2EarLoader.load_vae(Path(self.model_path) / "ear_vae").eval()
            ear.fold_weight_norm()
            ear.decoder = None  # these ranks only encode
            self._ear = ear.to(self.device)
        return self._ear

    # -- graphs ---------------------------------------------------------------------------------------------------------

    def _wan_graph(self, first: bool, masked: bool, shards: int, keep_cache: bool):
        key = ("wan", first, masked, shards, keep_cache)
        graph = self._graphs.get(key)
        if graph is None:
            from sglang_neuron.diffusion.models.magi2.graphs import compile_graph

            vae, scale, shift = self._wan_module()
            group, ranks = self._groups.get(shards, (None, None))
            index = ranks.index(self.rank) if shards > 1 else 0

            def fn(x, valid, before, after, *caches):
                rows = LocalRows() if shards == 1 else _DeviceRows(group, shards, index, before, after)
                ctx = _Ctx(rows=rows, valid=valid if masked else None, first=first)
                mu, out = wan_encode_chunk(vae, x, None if first else list(caches), ctx, scale, shift)
                return (mu, *out) if keep_cache else (mu,)

            graph = self._graphs[key] = compile_graph(fn, ENCODER_COMPILER_ARGS, f"Wan2.2 encoder graph {key}")
        return graph

    def _ear_graph(self):
        graph = self._graphs.get("ear")
        if graph is None:
            from sglang_neuron.diffusion.models.magi2.graphs import compile_graph

            ear = self._ear_module()
            graph = self._graphs["ear"] = compile_graph(lambda x, bounds: ear_encode_tile(ear, x, bounds),
                                                        ENCODER_COMPILER_ARGS, "EAR encoder graph")
        return graph

    def _wan_item(self, frames, it: _Item) -> Tensor:
        """This rank's band of the item's latent (host fp32)."""
        shards = it.shards
        index = self._groups[shards][1].index(self.rank) if shards > 1 else 0
        canvas = canvas_for(it.height, it.width, shards)
        masked = canvas != (it.height, it.width)
        dev, dtype = self.device, self.dtype
        before, after = (t.to(dev) for t in band_masks(shards, index))
        no_valid = torch.zeros(3).to(dev)

        def chunk_fn(x, caches, valid, first, keep_cache):
            graph = self._wan_graph(first, masked, shards, keep_cache or not first)  # one step graph
            outs = graph(x.to(dev, dtype), no_valid if valid is None else valid.to(dev), before, after,
                         *(caches or ()))
            # read the small latent back every chunk: it retires the launch (the execution queue fills otherwise)
            return outs[0].cpu(), list(outs[1:])

        return wan_encode_frames(None, frames, band=(shards, index), canvas=canvas, chunk_fn=chunk_fn)

    def _mine(self, it: _Item) -> bool:
        if it.shards == 1:
            return it.owner == self.rank
        return self._groups[it.shards][1][0] == it.owner and self.rank in self._groups[it.shards][1]

    # -- the request ----------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def encode(self, image, groups: list[dict], *, width: int, height: int) -> dict:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import base_media
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_references import (
            _decode_visual_item,
        )

        if image is None and not groups:
            return {}
        images, videos, audios, parents = base_media.split_groups(groups)
        plan = None
        if self.rank == 0:
            try:
                plan = plan_visual(image is not None, images, videos, width, height, self.wan_ranks)
                for it in plan:
                    if it.kind == "first_frame" and it.shards > 1:  # the band ranks do not hold the image
                        it.source = _decode_visual_item("first_frame", image, width, height, None)
            except Exception as e:  # noqa: BLE001
                plan = e
        plan = _broadcast_piece(plan, 0)
        piece: dict | BaseException = {}
        try:
            if self.rank in self.wan_ranks:
                for it in plan:
                    if not self._mine(it):
                        continue
                    if it.kind == "first_frame":  # as SGLang: the first frame's pixels through bf16
                        pixels = it.source if it.source is not None else _decode_visual_item(
                            "first_frame", image, width, height, None)
                        frames = pixels.to(torch.bfloat16)[None, :, None].float()
                    else:
                        frames = _decode_visual_item(it.kind, it.source, width, height, None)
                    index = self._groups[it.shards][1].index(self.rank) if it.shards > 1 else 0
                    piece[(it.kind, it.index, index)] = self._wan_item(frames, it)
            if audios and self.rank in self.ear_ranks:
                k, n = self.ear_ranks.index(self.rank), len(self.ear_ranks)
                slot = 0
                for j, (path, parent) in enumerate(zip(audios, parents)):
                    # every EAR rank decodes every clip (cheap, deterministic) to cut it into the same tiles
                    wave = torch.from_numpy(base_media.load_reference_audio(
                        path, own_track=parent >= 0 and videos[parent] == path))
                    tiles = ear_tile_plan(wave.shape[1])
                    for t, (_, rows, start, bounds) in enumerate(tiles):
                        if (slot + t) % n == k:
                            out = self._ear_graph()(ear_tile_input(wave, start).to(self.device),
                                                    bounds.to(self.device))
                            piece[("ref_audio", j, t)] = out.cpu()[0, :, :rows].T.float().contiguous()
                    slot += len(tiles)
        except Exception as e:  # noqa: BLE001
            piece = e
        merged: dict = {}
        owners = sorted(set(self.wan_ranks) | (set(self.ear_ranks) if audios else set()))
        for owner in owners:
            merged.update(_broadcast_piece(piece if self.rank == owner else None, owner))
        return merge_pieces(merged, plan, len(audios), parents)
