# SPDX-License-Identifier: Apache-2.0
"""Exact block-sharded decode of the Vidu S3 video VAE (LightVAE decoder) over the decode group.

``ViduS3VideoCodec.decode_chunk`` cuts a latent window into strips along its long side, one per rank, each with a
4-latent halo, and keeps every rank's own columns. Over 32 ranks a 48 x 86 Editing window is 2-3 own columns per rank
and 8 halo columns, so each rank decodes ~4x the pixels it keeps, and the result differs from the one-rank decode at
every seam (the decoder's reach is wider than 4 latents).

Here each rank decodes one disjoint block of an ``n_h x n_w`` grid over the latent and every 3x3 convolution first
exchanges a 1-pixel halo with its neighbours inside the graph (``wan_spatial_shard.SpatialShardContext.halo``); the
rest of the LightVAE decoder (RMSNorm over channels, SiLU, nearest upsampling, DupUp3D, 1x1 and (3, 1, 1)
convolutions) is pixel-local. The decode is the one-rank decode, not an approximation of it.
"""

from __future__ import annotations

import itertools
import os
import types

import torch
import torch.nn.functional as F

from sglang_neuron.diffusion.distributed.autoencoders.wan_spatial_shard import (
    SpatialShardContext,
    register_shard_replica_groups,
)


class GridShardContext(SpatialShardContext):
    """``SpatialShardContext`` whose halos gather the edges over the whole grid, not its row / column (the base's
    exchange before SGLang-Neuron 0.2.0): for the grids whose rows or columns are not legal Trn2 replica groups
    (``LineShardContext`` holds at ``n_w`` = 4 only) and a grid that is one block of a larger world."""

    def _world_masks(self, width: bool, device):
        index = self._grid_coord(width)
        count = self.n_w if width else self.n_h
        base, step = self._rank64(), 1 if width else self.n_w
        slots = torch.arange(self.world, device=device)
        return (slots == base - step) & (index > 0), (slots == base + step) & (index < count - 1)

    def _exchange(self, x, radius, *, dim):
        size = x.shape[dim]
        edges = torch.stack([x.narrow(dim, 0, radius), x.narrow(dim, size - radius, radius)])
        line = self._gather_ranks(edges)  # [world, 2, ...]
        before, after = self._world_masks(dim == -1, line.device)
        before = self._masked_select(line[:, 1], before, 0)
        after = self._masked_select(line[:, 0], after, 0)
        return torch.cat([before, x, after], dim=dim)

    def _exchange_after(self, x, radius, *, dim):
        edge = x.narrow(dim, 0, radius)
        line = self._gather_ranks(edge)  # [world, ...]
        _, after = self._world_masks(dim == -1, line.device)
        return torch.cat([x, self._masked_select(line, after, 0)], dim=dim)


def _for_group(cls, group, n_h: int, n_w: int):
    """``cls``'s context for ``group``: ``SpatialShardContext.for_group`` without its grid-row / -column process
    groups (those are not legal Trn2 replica groups on every grid, and creating them takes every rank of the world,
    where a two-stage pipeline builds a grid on one half only). ``line`` contexts get their own (``_line_groups``)."""
    import torch.distributed as dist

    from sglang_neuron.diffusion.distributed.autoencoders.wan_spatial_shard import _default_all_gather

    if dist.get_world_size(group) != n_h * n_w:
        raise ValueError(f"group of {dist.get_world_size(group)} ranks cannot form a {n_h}x{n_w} grid")
    return cls(n_h=n_h, n_w=n_w, rank=dist.get_rank(group), all_gather=_default_all_gather(group))


class OneGatherShardContext(SpatialShardContext):
    """``SpatialShardContext`` whose halo is one all-gather, not two.

    Each rank sends its edges and corners together; the eight neighbours' pieces come out of the gathered tensor in
    one one-hot matmul in the edges' dtype (exact: one nonzero term per output), so the corners need no second
    exchange on the width-padded tensor.
    """

    def _pad(self, x: torch.Tensor, left: int, right: int, top: int, bottom: int) -> torch.Tensor:
        lead, (h, w) = x.shape[:-2], x.shape[-2:]
        # (row offset, col offset, the piece that neighbour sends: rows, cols); rows / cols slice its block.
        rows = {-1: slice(h - top, h), 0: slice(0, h), 1: slice(0, bottom)}
        cols = {-1: slice(w - left, w), 0: slice(0, w), 1: slice(0, right)}
        need = {-1: top, 0: h, 1: bottom}, {-1: left, 0: w, 1: right}
        dirs = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr, dc) != (0, 0) and need[0][dr] and need[1][dc]]
        # Every rank sends, for each direction, the piece its neighbour on the opposite side reads: a rank's
        # (dr, dc) halo is piece (dr, dc) of the rank at (row + dr, col + dc).
        pieces = [x[..., rows[dr], cols[dc]].reshape(*lead, -1) for dr, dc in dirs]
        sizes = [p.shape[-1] for p in pieces]
        line = self._gather_ranks(torch.cat(pieces, -1))  # [world, *lead, sum(sizes)]
        r = self._rank64()
        row, col = torch.div(r, self.n_w, rounding_mode="floor"), torch.remainder(r, self.n_w)
        slots = torch.arange(self.world, device=x.device)
        onehot = torch.stack([
            ((slots == r + dr * self.n_w + dc) & (row + dr >= 0) & (row + dr < self.n_h)
             & (col + dc >= 0) & (col + dc < self.n_w))
            for dr, dc in dirs]).to(x.dtype)  # [dirs, world]
        picked = torch.matmul(onehot, line.reshape(self.world, -1))
        picked = picked.reshape(len(dirs), *lead, sum(sizes))
        got = {}
        start = 0
        for i, (dr, dc) in enumerate(dirs):
            got[dr, dc] = picked[i, ..., start: start + sizes[i]].reshape(
                *lead, need[0][dr], need[1][dc])
            start += sizes[i]

        def band(dr):
            parts = []
            for dc in (-1, 0, 1):
                if not need[1][dc]:
                    continue
                parts.append(x if (dr, dc) == (0, 0) else got[dr, dc])
            return torch.cat(parts, -1)

        return torch.cat([band(dr) for dr in (-1, 0, 1) if need[0][dr]], -2)

    def halo(self, x: torch.Tensor, radius: int = 1) -> torch.Tensor:
        return self._pad(x, radius, radius, radius, radius)

    def halo_after(self, x: torch.Tensor, radius: int = 1) -> torch.Tensor:
        return self._pad(x, 0, radius, 0, radius)


_LINE_GROUPS: dict = {}


def _line_groups(n_h: int, n_w: int):
    """This rank's grid-row group (``n_w`` consecutive ranks) and grid-column group (ranks ``n_w`` apart), every
    rank creating every group in the same order, each registered for torch-neuronx's collective lowering."""
    key = (n_h, n_w)
    if key not in _LINE_GROUPS:
        import torch.distributed as dist

        from sglang_neuron.diffusion.neuron_api import register_process_group_replica_groups

        rank = dist.get_rank()
        rows = [list(range(r * n_w, (r + 1) * n_w)) for r in range(n_h)]
        cols = [list(range(c, n_h * n_w, n_w)) for c in range(n_w)]
        mine = []
        for parts in (rows, cols):
            own = None
            for ranks in parts:
                group = dist.new_group(ranks)
                if rank in ranks:
                    own = group
            register_process_group_replica_groups(own.group_name, parts)
            mine.append(own)
        _LINE_GROUPS[key] = tuple(mine)
    return _LINE_GROUPS[key]


class LineShardContext(SpatialShardContext):
    """``SpatialShardContext`` whose halos go over the rank's grid row (width) and grid column (height), not the
    whole grid: the base all-gather hands every rank all 32 ranks' edges to keep two, ~600 MB of DMA a decoder
    window at Editing's 8 x 4 grid for ~19 MB of halos. The selection is the base's one-hot over the line's slots,
    so the values are the same. Needs the two kinds of group to be legal Trn2 replica groups: at ``n_w`` = 4 a row
    is one device's four cores and a column one core of each of ``n_h`` devices."""

    row_gather = None
    col_gather = None

    def _line(self, width: bool):
        return (self.row_gather, self.n_w) if width else (self.col_gather, self.n_h)

    def _line_masks(self, width: bool, device):
        index, count = self._grid_coord(width), self.n_w if width else self.n_h
        slots = torch.arange(count, device=device)
        return (slots == index - 1) & (index > 0), (slots == index + 1) & (index < count - 1)

    def _exchange(self, x, radius, *, dim):
        size = x.shape[dim]
        edges = torch.stack([x.narrow(dim, 0, radius), x.narrow(dim, size - radius, radius)])
        gather, count = self._line(dim == -1)
        line = gather(edges.unsqueeze(0)).reshape(count, *edges.shape)
        before, after = self._line_masks(dim == -1, line.device)
        before = self._masked_select(line[:, 1], before, 0)
        after = self._masked_select(line[:, 0], after, 0)
        return torch.cat([before, x, after], dim=dim)

    def _exchange_after(self, x, radius, *, dim):
        edge = x.narrow(dim, 0, radius)
        gather, count = self._line(dim == -1)
        line = gather(edge.unsqueeze(0)).reshape(count, *edge.shape)
        _, after = self._line_masks(dim == -1, line.device)
        return torch.cat([x, self._masked_select(line, after, 0)], dim=dim)


class IndexShardContext(SpatialShardContext):
    """``SpatialShardContext`` that picks each neighbour's edge out of the gathered tensor with ``index_select`` on a
    rank-derived index (a DMA of the one slot), not a one-hot where/sum over every rank's slot: at the decoder's
    full-resolution levels that reduction is millions of elements per convolution. The border's zeros are a
    multiply by a 0/1 scalar."""

    def _neighbour(self, line, offset: int, valid, dtype):
        idx = torch.clamp(self._rank64() + offset, 0, self.world - 1)
        return torch.index_select(line, 0, idx)[0] * valid.to(dtype)

    def _exchange(self, x, radius, *, dim):
        size = x.shape[dim]
        edges = torch.stack([x.narrow(dim, 0, radius), x.narrow(dim, size - radius, radius)])
        line = self._gather_ranks(edges)  # [world, 2, ...]
        width = dim == -1
        index, count = self._grid_coord(width), self.n_w if width else self.n_h
        step = 1 if width else self.n_w
        before = self._neighbour(line[:, 1], -step, index > 0, x.dtype)
        after = self._neighbour(line[:, 0], step, index < count - 1, x.dtype)
        return torch.cat([before, x, after], dim=dim)

    def _exchange_after(self, x, radius, *, dim):
        line = self._gather_ranks(x.narrow(dim, 0, radius))
        width = dim == -1
        index, count = self._grid_coord(width), self.n_w if width else self.n_h
        after = self._neighbour(line, 1 if width else self.n_w, index < count - 1, x.dtype)
        return torch.cat([x, after], dim=dim)


class StaticShardContext(SpatialShardContext):
    """``SpatialShardContext`` with the rank a Python constant of each rank's graph: a neighbour's edge is a static
    slice of the gathered tensor, a border a static zero pad. Every rank compiles its own graph (in parallel, as the
    ranks compile anyway); in return the exchange is pure data movement. The shared graph's one-hot where/sum over
    every rank's slot runs 88 ms a decoder window to this block's 29 ms of convolutions, and ``index_select`` on a
    rank tensor 344 ms."""

    def _side(self, width: bool):
        return (self.col, self.n_w, 1) if width else (self.row, self.n_h, self.n_w)

    def _exchange(self, x, radius, *, dim):
        size = x.shape[dim]
        edges = torch.stack([x.narrow(dim, 0, radius), x.narrow(dim, size - radius, radius)])
        line = self._gather_ranks(edges)  # [world, 2, ...]
        index, count, step = self._side(dim == -1)
        zeros = torch.zeros_like(edges[0])
        before = line[self.rank - step, 1] if index > 0 else zeros
        after = line[self.rank + step, 0] if index < count - 1 else zeros
        return torch.cat([before, x, after], dim=dim)

    def _exchange_after(self, x, radius, *, dim):
        edge = x.narrow(dim, 0, radius)
        line = self._gather_ranks(edge)
        index, count, step = self._side(dim == -1)
        after = line[self.rank + step] if index < count - 1 else torch.zeros_like(edge)
        return torch.cat([x, after], dim=dim)

    def select_block(self, x):
        return self.local_slice(x)


class MatmulShardContext(SpatialShardContext):
    """``SpatialShardContext`` that picks the two neighbours' edges out of the gathered ``[world, ...]`` tensor in one
    ``[2, world] @ [world, L]`` one-hot matmul in the edges' dtype (exact: one nonzero term per output) rather than a
    where/sum per neighbour; the rank stays a graph input, so the ranks share one graph."""

    def halo(self, x: torch.Tensor, radius: int = 1) -> torch.Tensor:
        for dim, n in ((-1, self.n_w), (-2, self.n_h)):
            if n > 1:
                x = self._matmul_exchange(x, radius, dim)
            else:
                x = F.pad(x, (radius, radius) if dim == -1 else (0, 0, radius, radius))
        return x

    def halo_after(self, x: torch.Tensor, radius: int = 1) -> torch.Tensor:
        for dim, n in ((-1, self.n_w), (-2, self.n_h)):
            if n > 1:
                x = self._matmul_exchange(x, radius, dim, both=False)
            else:
                x = F.pad(x, (0, radius) if dim == -1 else (0, 0, 0, radius))
        return x

    def _matmul_exchange(self, x, radius, dim, *, both=True):
        size = x.shape[dim]
        width = dim == -1
        index, count = self._grid_coord(width), self.n_w if width else self.n_h
        step = 1 if width else self.n_w
        lead = x.narrow(dim, 0, radius)
        if both:
            # One slot per rank: [its leading edge | its trailing edge], so one matmul row reads my right neighbour's
            # leading edge and the other my left neighbour's trailing edge.
            edges = torch.cat([lead.reshape(-1), x.narrow(dim, size - radius, radius).reshape(-1)])
        else:
            edges = lead.reshape(-1)
        line = self._gather_ranks(edges)  # [world, L]
        r = self._rank64()
        slots = torch.arange(self.world, device=x.device)
        rows = [(slots == r + step) & (index < count - 1)]
        if both:
            rows.append((slots == r - step) & (index > 0))
        picked = torch.matmul(torch.stack(rows).to(x.dtype), line)  # [1 or 2, L]
        n = lead.numel()
        after = picked[0, :n].reshape(lead.shape)
        if not both:
            return torch.cat([x, after], dim=dim)
        prior = picked[1, n:].reshape(lead.shape)
        return torch.cat([prior, x, after], dim=dim)


#: VIDU_VAE_MAX_WASTE (default 0.05): the most of a frame the shard grid may pad (0 = only grids that tile it exactly).
_MAX_WASTE = float(os.environ.get("VIDU_VAE_MAX_WASTE", "0.05"))


def pick_grid(height: int, width: int, world: int, *, max_waste: float = 0.05):
    """``(n_h, n_w, block_h, block_w)``: the ``n_h x n_w = world`` grid over ``height x width`` latents padded up to
    whole blocks (at most ``max_waste`` of the frame padded) with the least halo per block, then the least padding:
    near-square blocks, as a block's cost beyond its convolutions grows with its perimeter (a 48 x 86 window decodes
    in 88 ms as 3 x 43 blocks; 78 x 52 in 50 ms as 10 x 13).
    Blocks are at least 2 latents a side, so a 3x3 convolution's halo comes from one neighbour."""
    best = None
    for n_h in range(1, world + 1):
        if world % n_h:
            continue
        n_w = world // n_h
        bh, bw = -(-height // n_h), -(-width // n_w)
        if (n_h > 1 and bh < 2) or (n_w > 1 and bw < 2):
            continue
        waste = (bh * n_h * bw * n_w) / (height * width) - 1
        if waste > max_waste:
            continue
        halo = (2 * bw if n_h > 1 else 0) + (2 * bh if n_w > 1 else 0)
        key = (halo, round(waste, 3))
        if best is None or key < best[0]:
            best = (key, n_h, n_w, bh, bw)
    return None if best is None else best[1:]


#: VIDU_CONV_FUSE: none | w | hw | thw -- which of a conv's taps share one matmul (see matmul_conv3d).
_CONV_FUSE = os.environ.get("VIDU_CONV_FUSE", "none")
#: VIDU_CONV_ACC: fp32in | fp32 | bf16 -- fp32in upcasts the operands, so every product and sum is FP32; fp32 sums
#: the taps in FP32 but each tap's matmul (FP32 over channels in PSUM) is rounded to BF16 first; bf16 sums in BF16.
_CONV_ACC = os.environ.get("VIDU_CONV_ACC", "fp32in")
#: VIDU_CONV_FLAT=1: a stride-1 conv's spatial taps as shifts of the flattened H * W axis (see matmul_conv3d).
_CONV_FLAT = os.environ.get("VIDU_CONV_FLAT", "0") == "1"


def matmul_conv3d(x: torch.Tensor, weight: torch.Tensor, bias, stride=(1, 1, 1)) -> torch.Tensor:
    """An unpadded ``F.conv3d`` (no dilation / groups) as ``kt * kh * kw`` shifted matmuls over channels, accumulated
    as ``VIDU_CONV_ACC`` says (default all FP32): in a graph neuronx-cc tiles these where its own convolution fails
    to fit the state buffer (``NCC_IBIR229``) or runs slower."""
    kt, kh, kw = weight.shape[2:]
    st, sh, sw = stride
    _, _, t, h, w = x.shape
    t_out, h_out, w_out = (t - kt) // st + 1, (h - kh) // sh + 1, (w - kw) // sw + 1
    xl = x.permute(0, 2, 3, 4, 1)  # [N, T, H, W, Ci]
    wl = weight.permute(2, 3, 4, 1, 0)  # [kt, kh, kw, Ci, Co]
    if _CONV_ACC == "fp32in":
        xl, wl = xl.float(), wl.float()
    if _CONV_FUSE != "none":
        # Taps concatenated along channels, so one matmul's PSUM accumulates them (in FP32) instead of the vector
        # engine adding one FP32 product a tap: "w" fuses the kw taps, "hw" kh * kw, "thw" all of them.
        inner = {"w": 1, "hw": 2, "thw": 3}[_CONV_FUSE]
        outer = [range(kt), range(kh), range(kw)][: 3 - inner]
        fused = [range(kt), range(kh), range(kw)][3 - inner:]
        out = None
        for idx in itertools.product(*outer):
            parts, weights = [], []
            for jdx in itertools.product(*fused):
                a, b, c = (*idx, *jdx)
                parts.append(xl[:, a : a + st * (t_out - 1) + 1 : st, b : b + sh * (h_out - 1) + 1 : sh,
                                c : c + sw * (w_out - 1) + 1 : sw])
                weights.append(wl[a, b, c])
            v = torch.matmul(torch.cat(parts, dim=-1), torch.cat(weights, dim=0)).float()
            out = v if out is None else out + v
        if bias is not None:
            out = out + bias.float()
        return out.to(x.dtype).permute(0, 4, 1, 2, 3)
    if _CONV_FLAT and (sh, sw) == (1, 1) and (kh > 1 or kw > 1):
        # Taps as shifts of the flattened [H * W] axis: each tap's matmul reads one contiguous run of h_out * W
        # positions (so neuronx-cc tiles it 512 wide, not one output row wide), at the cost of kw - 1 junk columns a
        # row, dropped at the end. Same products, same FP32 order.
        n = xl.shape[0]
        flat = xl.reshape(n, t, h * w, xl.shape[-1])
        if kw > 1:
            flat = F.pad(flat, (0, 0, 0, kw - 1))
        span = h_out * w
        out = None
        for a in range(kt):
            ta = flat[:, a : a + st * (t_out - 1) + 1 : st]
            for b in range(kh):
                for c in range(kw):
                    v = torch.matmul(ta[:, :, b * w + c : b * w + c + span], wl[a, b, c])
                    v = v if _CONV_ACC == "bf16" else v.float()
                    out = v if out is None else out + v
        if bias is not None:
            out = out + bias.float()
        out = out.reshape(n, t_out, h_out, w, -1)[:, :, :, :w_out]
        return out.to(x.dtype).permute(0, 4, 1, 2, 3)
    out = None
    for a in range(kt):
        for b in range(kh):
            for c in range(kw):
                xs = xl[:, a : a + st * (t_out - 1) + 1 : st, b : b + sh * (h_out - 1) + 1 : sh,
                        c : c + sw * (w_out - 1) + 1 : sw]
                v = torch.matmul(xs, wl[a, b, c])
                v = v if _CONV_ACC == "bf16" else v.float()
                out = v if out is None else out + v
    if bias is not None:
        out = out + bias.float()
    return out.to(x.dtype).permute(0, 4, 1, 2, 3)


def _conv3d_forward(self, x, cache_x=None, *, residual=None, skip_bias=False):
    """``WanCausalConv3d.forward`` on a block: the causal cache prepend, the neighbours' halo, then time padding."""
    if self._vidu_shard is None:
        return type(self).forward(self, x, cache_x, residual=residual, skip_bias=skip_bias)
    pad = list(self._padding)
    if cache_x is not None and pad[4] > 0:
        x = torch.cat([cache_x.to(x.dtype), x], dim=2)
        pad[4] -= cache_x.shape[2]
    if not self._vidu_valid:
        x = self._vidu_shard.halo(in_frame(self._vidu_shard, x), self._padding[0])
    if (_LAST_TAP and cache_x is None and x.shape[2] == 1 and pad[5] == 0 and self.weight.dim() == 5
            and pad[4] == self.weight.shape[2] - 1 > 0 and "_vidu_nki_weight_last" in self.__dict__):
        # One frame and no cache (the feedback encode of a window's last frame): the causal time padding is zeros,
        # so every tap but the last multiplies zeros. Run only the last tap (the same sums: the others add +0).
        out = _conv_core(self, x.to(self.weight.dtype), self.weight[:, :, -1:], self.__dict__["_vidu_nki_weight_last"],
                         None if skip_bias else self.bias)
        return out if residual is None else out + residual
    x = F.pad(x, (0, 0, 0, 0, pad[4], pad[5]))
    return self._conv_with_epilogue(x.to(self.weight.dtype), residual, skip_bias)


#: VIDU_VAE_LAST_TAP (default 1): a one-frame causal convolution with no cache runs its last time tap only.
_LAST_TAP = os.environ.get("VIDU_VAE_LAST_TAP", "1") == "1"


#: VIDU_CONV_NKI (default 1): stride-1 block convolutions run as one NKI kernel each (nki_conv); 0 = matmul_conv3d.
_CONV_NKI = os.environ.get("VIDU_CONV_NKI", "1") == "1"
#: Per-partition SBUF bytes the kernel may take for its input block and weights (of 192 KiB).
_NKI_SBUF_BUDGET = 150 * 1024


_NKI_SEEN = set()


def _nki_fits(x, weight) -> bool:
    """Whether ``nki_conv.conv3d`` takes this unpadded stride-1 conv of ``x`` [1, Ci, T, H, W]."""
    co, ci, kt, kh, kw = weight.shape
    _, _, t, h, w = x.shape
    tiles = -(-ci // 128)
    # per partition: every input-channel tile's block, plus one output-channel tile's weights of each
    ok = (x.shape[0] == 1 and x.dtype == torch.bfloat16 and w - kw + 1 <= 512
          and tiles * (t * h * w + kt * kh * kw * min(co, 128)) * 2 <= _NKI_SBUF_BUDGET)
    if os.environ.get("VIDU_CONV_NKI_DEBUG") == "1":
        key = (ok, tuple(x.shape), tuple(weight.shape), x.dtype)
        if key not in _NKI_SEEN:
            _NKI_SEEN.add(key)
            print("VIDU_NKI_CONV", *key, flush=True)
    return ok


#: VIDU_CONV_NKI_CHUNK (default 1): a stride-1 block convolution whose input block does not fit the kernel's SBUF
#: budget runs as several kernel calls over (output frame, output row band) pieces instead of ``matmul_conv3d``.
#: The cookbook's 8-rank Mini frames: the decoder's last up block and conv_out (96 channels at full resolution) fell
#: back to the per-tap FP32 matmuls (1376x768 Avatar: 33 + 31 ms a latent frame); as NKI pieces the decode of a
#: request 1.24 -> 0.70 s (Avatar, 49 frames) and 1.10 -> 0.72 s (Editing, 48 frames), at 39-40 dB PSNR to before
#: (BF16 operands as the other block convolutions, where the fallback upcast them to FP32).
_CONV_NKI_CHUNK = os.environ.get("VIDU_CONV_NKI_CHUNK", "1") == "1"


def _nki_conv_chunked(x, weight, nki_weight, bias, norm_g):
    """``nki_conv.conv3d`` of ``x`` [1, Ci, T, H, W] as pieces that each fit (``_nki_fits``), or None."""
    from sglang_neuron.diffusion.models.vidu_s3 import nki_conv

    co, ci, kt, kh, kw = weight.shape
    _, _, t, h, w = x.shape
    if not _CONV_NKI_CHUNK or x.shape[0] != 1 or x.dtype != torch.bfloat16 or w - kw + 1 > 512:
        return None
    tiles = -(-ci // 128)
    budget = _NKI_SBUF_BUDGET // 2 // tiles - kt * kh * kw * min(co, 128)  # elements a partition for the block
    t_out, h_out = t - kt + 1, h - kh + 1
    rows = budget // (kt * w) - kh + 1  # output rows of one output frame that fit
    if rows < 1:
        return None
    bands = -(-h_out // rows)
    bounds = [h_out * i // bands for i in range(bands + 1)]
    frames = []
    for f in range(t_out):
        pieces = [nki_conv.conv3d(x[:, :, f:f + kt, y0:y1 + kh - 1].contiguous(), nki_weight, bias, norm_g)
                  for y0, y1 in zip(bounds[:-1], bounds[1:])]
        frames.append(pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=3))
    return frames[0] if len(frames) == 1 else torch.cat(frames, dim=2)


def _nki_conv(layer, x, weight, bias, norm_g=None):
    from sglang_neuron.diffusion.models.vidu_s3 import nki_conv

    wk = layer.__dict__.get("_vidu_nki_weight")
    if wk is None:  # (laid out at install, outside any graph; see _lay_out_nki_weights)
        return None
    return nki_conv.conv3d(x, wk, bias, norm_g)


def _lay_out_nki_weights(module: torch.nn.Module) -> None:
    """Each block convolution's weight in the NKI kernel's layout, once, beside the module's own."""
    if not _CONV_NKI:
        return
    from sglang_neuron.diffusion.models.vidu_s3 import nki_conv

    with torch.no_grad():
        for layer in module.modules():
            # (the sharded attention blocks and norms carry a _vidu_shard too)
            if (isinstance(layer, (torch.nn.Conv2d, torch.nn.Conv3d)) and "_vidu_shard" in layer.__dict__
                    and "_vidu_nki_weight" not in layer.__dict__):
                w = layer.weight if layer.weight.dim() == 5 else layer.weight.unsqueeze(2)
                if w.dtype == torch.bfloat16:
                    layer.__dict__["_vidu_nki_weight"] = nki_conv.weight_layout(w)
                    if w.shape[2] > 1:
                        layer.__dict__["_vidu_nki_weight_last"] = nki_conv.weight_layout(w[:, :, -1:].contiguous())


def _matmul_conv_forward(self, x, weight, bias):
    if self._vidu_shard is None:
        return type(self)._conv_forward(self, x, weight, bias)
    return _conv_core(self, x, weight, self.__dict__.get("_vidu_nki_weight"), bias)


def _conv_core(self, x, weight, nki_weight, bias):
    """A block convolution of ``x`` by ``weight`` (``nki_weight`` its NKI layout, or None)."""
    norm_g = self.__dict__.get("_vidu_norm_g")
    if _CONV_NKI and nki_weight is not None and tuple(self.stride) == (1, 1, 1):
        from sglang_neuron.diffusion.models.vidu_s3 import nki_conv

        if _nki_fits(x, weight):
            return nki_conv.conv3d(x, nki_weight, bias, norm_g)
        out = _nki_conv_chunked(x, weight, nki_weight, bias, norm_g)
        if out is not None:
            return out
    if norm_g is not None:  # the input's norm + SiLU (VIDU_CONV_NORM), outside the kernel
        xf = x.float()
        c = x.shape[1]
        ss = torch.matmul(torch.ones(c, c, device=x.device, dtype=torch.float32),
                          (xf * xf).reshape(x.shape[0], c, -1)).reshape(x.shape)
        x = F.silu(xf * torch.rsqrt(torch.clamp(ss, min=1e-24)) * norm_g.view(1, c, 1, 1, 1)).to(x.dtype)
    return matmul_conv3d(x, weight, bias, self.stride)


#: VIDU_CONV_NORM=1 (with VIDU_CONV_NKI=1): a residual block's norm + SiLU run inside the NKI convolution that reads
#: them (nki_conv.norm_conv3d_kernel), on the block it loaded into SBUF; the causal caches hold the raw frames.
_CONV_NORM = os.environ.get("VIDU_CONV_NORM", "0") == "1"


def _norm_conv_block_forward(self, x):
    """``residual_block_forward`` with norm1 + SiLU inside conv1 and norm2 + SiLU inside conv2. conv1 adds its own
    bias (no deferral into norm2), so the zeros the convolutions read -- time padding, the out-of-frame halo, the
    causal cache's zero frames -- stay zero through the norm + SiLU, as the original zero padding of the activation."""
    if self.conv1._vidu_shard is None:
        return type(self).forward(self, x)
    h = self.conv_shortcut(x)
    x = _cached_conv(self.conv1, x)
    return _cached_conv(self.conv2, x, residual=h)


def _install_norm_convs(module: torch.nn.Module) -> int:
    if not (_CONV_NORM and _CONV_NKI):
        return 0
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanCausalConv3d, WanResidualBlock

    n = 0
    for block in module.modules():
        if type(block) is not WanResidualBlock:
            continue
        pairs = ((block.norm1, block.conv1), (block.norm2, block.conv2))
        if not all(type(nm).__name__ == "WanRMS_norm" and nm.channel_first and isinstance(nm.bias, float)
                   and nm.bias == 0.0 and isinstance(cv, WanCausalConv3d) and "_vidu_shard" in cv.__dict__
                   and tuple(cv.stride) == (1, 1, 1) for nm, cv in pairs):
            continue
        if type(block.nonlinearity).__name__ != "SiLU" or getattr(block.dropout, "p", 0.0) != 0.0:
            continue
        with torch.no_grad():
            for nm, cv in pairs:
                c = cv.weight.shape[1]
                cv.__dict__["_vidu_norm_g"] = (nm.gamma.detach().float().reshape(c) * nm.scale).reshape(c, 1).contiguous()
        block.forward = types.MethodType(_norm_conv_block_forward, block)
        n += 1
    return n


def _conv2d_forward(self, x):
    if self._vidu_shard is None:
        return torch.nn.Conv2d.forward(self, x)
    x = self._vidu_shard.halo(in_frame(self._vidu_shard, x), self.padding[0])
    if _CONV_NKI:
        # [frames, C, H, W] -> one [1, C, frames, H, W] block, a kt = 1 conv
        x5 = x.permute(1, 0, 2, 3).unsqueeze(0)
        w5 = self.weight.unsqueeze(2)
        out = _nki_conv(self, x5.contiguous(), w5, self.bias) if _nki_fits(x5, w5) else None
        if out is not None:
            return out[0].permute(1, 0, 2, 3)
    return matmul_conv3d(x.unsqueeze(2), self.weight.unsqueeze(2), self.bias).squeeze(2)


def _strided_conv2d_forward(self, x):
    if self._vidu_shard is None:
        return torch.nn.Conv2d.forward(self, x)
    return matmul_conv3d(x.unsqueeze(2), self.weight.unsqueeze(2), self.bias, (1, *self.stride)).squeeze(2)


def frame_mask(ctx: SpatialShardContext, x: torch.Tensor, ring: int) -> torch.Tensor:
    """``[H, W]`` 0/1 of a block grown by ``ring`` on every side: 0 where it lies outside the true frame -- the ring
    beyond the grid's edge and, when the grid pads the frame to whole blocks (``ctx.padded``), the padding too."""
    r = ctx._rank64()
    row, col = torch.div(r, ctx.n_w, rounding_mode="floor"), torch.remainder(r, ctx.n_w)
    h, w = x.shape[-2:]
    bh, bw = h - 2 * ring, w - 2 * ring
    true_h, true_w = ctx.true_hw if ctx.padded else (ctx.n_h * ctx.block_hw[0], ctx.n_w * ctx.block_hw[1])
    scale = bh // ctx.block_hw[0]
    gh = row * bh - ring + torch.arange(h, device=x.device)
    gw = col * bw - ring + torch.arange(w, device=x.device)
    mh = (gh >= 0) & (gh < true_h * scale)
    mw = (gw >= 0) & (gw < true_w * scale)
    return (mh[:, None] & mw[None, :]).to(x.dtype)


def _cached_conv(conv, x, **kwargs):
    from sglang.multimodal_gen.runtime.models.vaes import wanvae

    cache = wanvae.feat_cache.get()
    if cache is None:
        return conv(x, **kwargs)
    idx = wanvae.feat_idx.get()
    x = wanvae._run_cached_causal_conv(conv, x, cache, idx, **kwargs)
    wanvae.feat_idx.set(idx + 1)
    wanvae.feat_cache.set(cache)
    return x


def _residual_block_forward(self, x):
    """``residual_block_forward`` with one radius-2 exchange for both 3x3 convolutions: conv1 runs unpadded on the
    haloed block and keeps a 1-pixel ring, whose out-of-frame part is zeroed (the zero padding conv2 would have
    read), and conv2 runs unpadded on that. Halves a block's exchanges; each one is a sync point in the graph."""
    ctx = self._vidu_shard
    if ctx is None:
        return type(self).forward(self, x)
    h = self.conv_shortcut(x)
    defer_bias = self.conv1.bias is not None
    if _NORM_NKI and x.dtype == torch.bfloat16 and isinstance(self.norm1.bias, float) and self.norm1.bias == 0.0:
        from sglang_neuron.diffusion.models.vidu_s3 import nki_norm

        x = nki_norm.norm_act(ctx.halo(in_frame(ctx, x), 2), self.norm1)
        x = _cached_conv(self.conv1, x, skip_bias=defer_bias)
        x = nki_norm.norm_act(x, self.norm2, self.conv1.bias if defer_bias else None, frame_mask(ctx, x, 1))
        return _cached_conv(self.conv2, x, residual=h)
    x = self.nonlinearity(self.norm1(ctx.halo(in_frame(ctx, x), 2)))
    x = _cached_conv(self.conv1, x, skip_bias=defer_bias)
    x = self.nonlinearity(self.norm2(x, conv_bias=self.conv1.bias if defer_bias else None))
    x = self.dropout(x) * frame_mask(ctx, x, 1)
    return _cached_conv(self.conv2, x, residual=h)


#: VIDU_NORM_NKI=1: a residual block's norm + SiLU (+ deferred bias, + ring mask) as one NKI kernel (nki_norm).
_NORM_NKI = os.environ.get("VIDU_NORM_NKI", "0") == "1"


#: VIDU_NORM_MM: none | fp32 | bf16 -- the channel RMS norm's sum of squares as a matmul (see _mm_norm_forward).
_NORM_MM = os.environ.get("VIDU_NORM_MM", "fp32")


def _mm_norm_forward(self, x, conv_bias=None):
    """``WanRMS_norm.forward`` (channel-first) with the channels' sum of squares as one ``[C, C]`` all-ones matmul,
    which lands the sum on every channel already broadcast: neuronx-cc lowers the channel reduction of
    ``F.normalize`` (channels on the partitions) to GpSimd cross-lane reduces, ~40% of the decoder's time."""
    if conv_bias is not None:
        x = x + conv_bias.to(x.dtype).view(1, -1, 1, 1, 1)
    c = x.shape[1]
    if _NORM_MM == "cf":
        # channel-first: ones[C, C] @ x[C, N] contracts the channels where they already are (the partitions), so
        # neither this norm nor the NKI convolutions around it need a layout transpose
        xf = x.float()
        flat = xf.reshape(x.shape[0], c, -1)
        ss = torch.matmul(torch.ones(c, c, device=x.device, dtype=torch.float32), flat * flat).reshape(x.shape)
        y = (xf * torch.rsqrt(torch.clamp(ss, min=1e-24))).to(x.dtype)
        return y * self.scale * self.gamma + self.bias
    ones = torch.ones(c, c, device=x.device, dtype=torch.float32 if _NORM_MM == "fp32" else x.dtype)
    xc = x.movedim(1, -1)
    sq = xc.float() * xc.float() if _NORM_MM == "fp32" else xc * xc
    ss = torch.matmul(sq, ones).float() if _NORM_MM == "fp32" else torch.matmul(sq, ones).float()
    inv = torch.rsqrt(torch.clamp(ss, min=1e-24))  # F.normalize: x / max(||x||, 1e-12)
    y = (xc.float() * inv).to(x.dtype).movedim(-1, 1)
    return y * self.scale * self.gamma + self.bias


def _sharded_mm_norm_forward(self, x, conv_bias=None):
    if self._vidu_shard is None:
        return type(self).forward(self, x, conv_bias=conv_bias)
    return _mm_norm_forward(self, x, conv_bias)


def install_on_decoder(decoder: torch.nn.Module, ctx: SpatialShardContext) -> int:
    """Point every 3x3 convolution of a Wan decoder at ``ctx``; returns how many."""
    if _CONV_NKI or _NORM_NKI:  # import (and wrap) the kernels here, outside any traced graph
        from sglang_neuron.diffusion.models.vidu_s3 import nki_conv, nki_norm  # noqa: F401
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanAttentionBlock, WanCausalConv3d

    count = 0
    for layer in decoder.modules():
        if isinstance(layer, WanAttentionBlock):
            # The mid block's whole-frame attention: on its own block alone each rank would attend over a 32nd of
            # the frame (upstream's own gather only runs under its height-split decode, world_size > 1).
            layer._vidu_shard = ctx
            if "_vidu_unsharded_forward" not in layer.__dict__:
                layer._vidu_unsharded_forward = layer.forward
                layer.forward = types.MethodType(_attention_forward, layer)
            count += 1
        if _NORM_MM != "none" and type(layer).__name__ == "WanRMS_norm" and layer.channel_first:
            # (only inside a sharded call: the same encoder also runs unsharded, on the Editing source video)
            layer._vidu_shard = ctx
            layer.forward = types.MethodType(_sharded_mm_norm_forward, layer)
        if isinstance(layer, WanCausalConv3d):
            if layer.dilation != (1, 1, 1) or layer.groups != 1:
                raise ValueError(f"unsupported conv {layer}")
            layer._vidu_shard = ctx
            layer._conv_forward = types.MethodType(_matmul_conv_forward, layer)
        if isinstance(layer, WanCausalConv3d) and (layer.kernel_size[1] > 1 or layer.kernel_size[2] > 1):
            if layer._padding[0] != layer._padding[2] or layer.stride[1:] != (1, 1):
                raise ValueError(f"unsupported sharded conv {layer}")
            layer._vidu_shard = ctx
            layer._vidu_valid = False
            layer.forward = types.MethodType(_conv3d_forward, layer)
            count += 1
        elif type(layer) is torch.nn.Conv2d and tuple(layer.padding) != (0, 0):
            # (Wan's stride-2 downsample convolutions are unpadded; their ZeroPad2d takes the halo.)
            if layer.stride != (1, 1) or layer.padding[0] != layer.padding[1] or layer.groups != 1:
                raise ValueError(f"unsupported sharded conv {layer}")
            layer._vidu_shard = ctx
            layer.forward = types.MethodType(_conv2d_forward, layer)
            count += 1
    _lay_out_nki_weights(decoder)
    _install_nki_norms(decoder)
    _install_norm_convs(decoder)
    if os.environ.get("VIDU_VAE_BLOCK_HALO", "1") == "1":
        from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanCausalConv3d, WanResidualBlock

        for block in decoder.modules():
            if type(block) is WanResidualBlock and all(
                isinstance(c, WanCausalConv3d) and c.kernel_size[1:] == (3, 3) for c in (block.conv1, block.conv2)
            ):
                block._vidu_shard = ctx
                block.conv1._vidu_valid = block.conv2._vidu_valid = True
                block.forward = types.MethodType(_residual_block_forward, block)
    return count


def _nki_norm_silu_forward(self, x, conv_bias=None):
    from sglang_neuron.diffusion.models.vidu_s3 import nki_norm

    if self.__dict__.get("_vidu_shard") is None:  # unsharded: the block's SiLU moved in here
        return self.nonlinearity_fallback(type(self).forward(self, x, conv_bias=conv_bias))
    if x.dtype != torch.bfloat16:
        return self.nonlinearity_fallback(_mm_norm_forward(self, x, conv_bias))
    if os.environ.get("VIDU_CONV_NKI_DEBUG") == "1":
        key = ("norm", tuple(x.shape), x.stride(), conv_bias is not None)
        if key not in _NKI_SEEN:
            _NKI_SEEN.add(key)
            print("VIDU_NKI_NORM", *key, flush=True)
    return nki_norm.norm_act(x, self, conv_bias)


def _install_nki_norms(module: torch.nn.Module) -> None:
    """VIDU_NORM_NKI=1: each residual block's ``norm`` + SiLU pair as one NKI kernel; the block's own nonlinearity
    becomes the identity (it only follows norm1 and norm2)."""
    if not _NORM_NKI:
        return
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanResidualBlock

    for block in module.modules():
        if type(block) is not WanResidualBlock:
            continue
        norms = (block.norm1, block.norm2)
        if not all(type(n).__name__ == "WanRMS_norm" and n.channel_first and isinstance(n.bias, float)
                   and n.bias == 0.0 for n in norms):
            continue
        if type(block.nonlinearity).__name__ != "SiLU" and getattr(block.nonlinearity, "__name__", "") != "silu":
            continue
        for n in norms:
            n.nonlinearity_fallback = block.nonlinearity
            n.__dict__.setdefault("_vidu_shard", None)  # pointed by _Sharded.use
            n.forward = types.MethodType(_nki_norm_silu_forward, n)
        block.nonlinearity = torch.nn.Identity()


def _pad_after_forward(self, x):
    if self._vidu_shard is None:
        return torch.nn.ZeroPad2d.forward(self, x)
    """Wan's downsample ``ZeroPad2d((0, 1, 0, 1))``: the next block's first column / row instead of zeros inside the
    frame (exact when every block side is even at that level)."""
    return self._vidu_shard.halo_after(in_frame(self._vidu_shard, x), 1)


def _attention_forward(self, x):
    """A whole-frame attention block on a block: gather the frame, attend, keep this rank's block."""
    ctx = self._vidu_shard
    if ctx is None:
        return self._vidu_unsharded_forward(x)
    full = ctx.gather_full(x)
    if ctx.padded:
        # Attend over the true frame only, then pad back to whole blocks.
        scale = x.shape[-2] // ctx.block_hw[0]
        th, tw = ctx.true_hw[0] * scale, ctx.true_hw[1] * scale
        out = self._vidu_unsharded_forward(full[..., :th, :tw].contiguous())
        full = F.pad(out, (0, full.shape[-1] - tw, 0, full.shape[-2] - th))
    else:
        full = self._vidu_unsharded_forward(full)
    return ctx.select_block(full)


def install_on_encoder(encoder: torch.nn.Module, ctx: SpatialShardContext) -> int:
    """Point every boundary-crossing layer of a Wan encoder at ``ctx``; returns how many."""
    if _CONV_NKI:  # (see install_on_decoder)
        from sglang_neuron.diffusion.models.vidu_s3 import nki_conv  # noqa: F401

    count = install_on_decoder(encoder, ctx)
    for layer in encoder.modules():
        if type(layer) is torch.nn.Conv2d and tuple(layer.padding) == (0, 0) and tuple(layer.kernel_size) != (1, 1):
            layer._vidu_shard = ctx
            layer.forward = types.MethodType(_strided_conv2d_forward, layer)
        elif type(layer) is torch.nn.ZeroPad2d:
            if tuple(layer.padding) != (0, 1, 0, 1):
                raise ValueError(f"unsupported sharded pad {layer}")
            layer._vidu_shard = ctx
            layer.forward = types.MethodType(_pad_after_forward, layer)
            count += 1
    return count


def sharded_decode(codec, decoder, ctx: SpatialShardContext, z: torch.Tensor) -> torch.Tensor:
    """Decode the full latent ``z`` ``[B, C, T, H, W]``: this rank's block, then every rank's pixels gathered."""
    local = ctx.local_slice(pad_to_grid(ctx, z, 1)).contiguous()
    local = local.to(codec.decoder_mean) / codec.decoder_inv_std + codec.decoder_mean
    pixels = decoder.causal_decode(local).contiguous()
    full = ctx.gather_full(pixels)
    full = full[..., : z.shape[-2] * 16, : z.shape[-1] * 16] if ctx.padded else full
    if _ENCODE_LOCAL:
        # This rank's block of the last frame, for the feedback encode of that frame (``local_encode``).
        codec._vidu_last_decode = (full[:, :, -1:], pixels[:, :, -1:], ctx)
    return full


#: VIDU_VAE_ENCODE_LOCAL=1: the refine loop's feedback encode of a window's last decoded frame starts from this rank's
#: own decoded block instead of slicing it back out of the gathered frame.
_ENCODE_LOCAL = os.environ.get("VIDU_VAE_ENCODE_LOCAL", "1") == "1"


def local_encode(codec, ctx: SpatialShardContext, pixels: torch.Tensor):
    """``sharded_encode`` of ``pixels`` when they are the last decoded frame and this rank still holds its block of it
    (same grid): the block as decoded, whose part outside the frame the encoder's first convolution masks (``in_frame``)
    exactly as it masks the zero padding ``pad_to_grid`` adds. ``None`` when that does not apply."""
    last = codec.__dict__.pop("_vidu_last_decode", None)
    if last is None:
        return None
    frame, local, dctx = last
    if (pixels.shape != frame.shape or pixels.data_ptr() != frame.data_ptr() or pixels.stride() != frame.stride()
            or (dctx.n_h, dctx.n_w, dctx.block_hw, dctx.true_hw) != (ctx.n_h, ctx.n_w, ctx.block_hw, ctx.true_hw)):
        return None
    z = codec._encode_tile_uncached(local.to(codec.encoder_mean))
    z = ctx.gather_full(z.contiguous()).float()
    return z[..., : ctx.true_hw[0], : ctx.true_hw[1]] if ctx.padded else z


_HALO_KINDS = {"line": LineShardContext, "matmul": MatmulShardContext, "static": StaticShardContext, "index": IndexShardContext, "onegather": OneGatherShardContext, "mask": GridShardContext}


def context_for(group, height: int, width: int, *, kind: str | None = None) -> SpatialShardContext | None:
    import torch.distributed as dist

    grid = pick_grid(height, width, dist.get_world_size(group), max_waste=_MAX_WASTE)
    # VIDU_VAE_GRID="HxW=n_h,n_w,block_h,block_w[;...]": the grid of H x W latents, e.g. "86x48=2,4,43,12"
    forced = os.environ.get("VIDU_VAE_GRID")
    for item in (forced or "").split(";"):
        size, _, value = item.partition("=")
        if value and size == f"{height}x{width}":
            grid = tuple(int(v) for v in value.split(","))
    if os.environ.get("VIDU_VAE_DEBUG"):
        print("VIDU_VAE grid", (height, width), grid, flush=True)
    if grid is None:
        return None
    n_h, n_w, bh, bw = grid
    kind = kind or os.environ.get("VIDU_VAE_HALO", "mask")
    if kind == "line" and (n_w != 4 or n_h < 2 or dist.get_rank(group) != dist.get_rank()):
        kind = "mask"  # the line groups are legal Trn2 replica groups at 4 columns only
    ctx = _for_group(_HALO_KINDS[kind], group, n_h, n_w)
    if kind == "line":
        from sglang_neuron.diffusion.distributed.autoencoders.wan_spatial_shard import _default_all_gather

        row, col = _line_groups(n_h, n_w)
        ctx.row_gather, ctx.col_gather = _default_all_gather(row), _default_all_gather(col)
    # The frame in latents, and its blocks' size: blocks past the frame's bottom / right are zero padding.
    ctx.true_hw, ctx.block_hw = (height, width), (bh, bw)
    ctx.padded = (bh * n_h, bw * n_w) != (height, width)
    register_shard_replica_groups(ctx, group)
    return ctx


def pad_to_grid(ctx, x: torch.Tensor, scale: int) -> torch.Tensor:
    """Zero-pad a full ``[..., H, W]`` frame at ``scale`` x the latent grid up to whole blocks."""
    if not ctx.padded:
        return x
    ph = ctx.block_hw[0] * ctx.n_h * scale - x.shape[-2]
    pw = ctx.block_hw[1] * ctx.n_w * scale - x.shape[-1]
    return F.pad(x, (0, pw, 0, ph))


def in_frame(ctx, x: torch.Tensor) -> torch.Tensor:
    """Zero the part of this rank's (unhaloed) block ``[..., h, w]`` outside the true frame, at the level whose block
    is ``h / block_h`` x the latent block: the zero padding a 3x3 convolution reads at the frame's edge. Every rank
    masks its own block before its edges go out, so the halo it receives is right too."""
    if not ctx.padded:
        return x
    h, w = x.shape[-2:]
    scale, rem = divmod(h, ctx.block_hw[0])
    if rem or w != ctx.block_hw[1] * scale:
        raise ValueError(f"block {h}x{w} is not a multiple of the latent block {ctx.block_hw}")
    r = ctx._rank64()
    row, col = torch.div(r, ctx.n_w, rounding_mode="floor"), torch.remainder(r, ctx.n_w)
    rows = row * h + torch.arange(h, device=x.device) < ctx.true_hw[0] * scale
    cols = col * w + torch.arange(w, device=x.device) < ctx.true_hw[1] * scale
    return x * (rows[:, None] & cols[None, :]).to(x.dtype)


def sharded_encode(codec, ctx: SpatialShardContext, pixels: torch.Tensor) -> torch.Tensor:
    """Encode full ``pixels`` ``[B, 3, T, H, W]`` (uint8 or [-1, 1]): this rank's block, then every rank's latents
    gathered. The pixel grid is the latent grid times 16."""
    if pixels.dtype == torch.uint8:
        pixels = pixels.float().div_(127.5).sub_(1)
    local = ctx.local_slice(pad_to_grid(ctx, pixels, 16)).contiguous()
    z = codec._encode_tile_uncached(local.to(codec.encoder_mean))
    z = ctx.gather_full(z.contiguous()).float()
    return z[..., : ctx.true_hw[0], : ctx.true_hw[1]] if ctx.padded else z


# -- pipeline integration ---------------------------------------------------------------------------------------------

#: neuronx-cc flags of the sharded VAE graphs (``--model-type=unet-inference`` crashes the compiler on them).
COMPILER_ARGS = ("--model-type=transformer", "--auto-cast=none", os.environ.get("VIDU_VAE_CC_OPT", "-O1"))


def _opt_args(role: str) -> tuple:
    """``COMPILER_ARGS`` at ``VIDU_VAE_CC_OPT_<ROLE>`` (``DECODE`` / ``ENCODE`` / ``UPSCALER``, the refiner's latent
    upscaler), default ``VIDU_VAE_CC_OPT``."""
    level = os.environ.get(f"VIDU_VAE_CC_OPT_{role}")
    return COMPILER_ARGS if level is None else (*COMPILER_ARGS[:-1], level)


def _decoder_in(self, x):
    """``WanDecoder3d.forward``'s ``conv_in`` (upstream at fba287ba, without its own parallel decode)."""
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import _run_cached_causal_conv, feat_cache, feat_idx

    _feat_cache, _feat_idx = feat_cache.get(), feat_idx.get()
    if _feat_cache is None:
        return self.conv_in(x)
    x = _run_cached_causal_conv(self.conv_in, x, _feat_cache, _feat_idx)
    feat_cache.set(_feat_cache)
    feat_idx.set(_feat_idx + 1)
    return x


def _decoder_out(self, x):
    """``WanDecoder3d.forward``'s head: ``norm_out``, the nonlinearity and ``conv_out``."""
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import _run_cached_causal_conv, feat_cache, feat_idx

    x = self.nonlinearity(self.norm_out(x))
    _feat_cache, _feat_idx = feat_cache.get(), feat_idx.get()
    if _feat_cache is None:
        return self.conv_out(x)
    x = _run_cached_causal_conv(self.conv_out, x, _feat_cache, _feat_idx)
    feat_cache.set(_feat_cache)
    feat_idx.set(_feat_idx + 1)
    return x


def _decoder_groups(ctx) -> str | None:
    """``VIDU_VAE_GROUPS`` (unset or ``0``: the decoder as one graph): the decoder's stage groups, see
    ``_Sharded._split_forward``. Measured on the cookbook's 8-rank Mini frames, one graph is the faster: 1376x768
    Avatar 50 ms a latent frame vs 57 ms as 7 -O2 graphs, 832x1248 Editing 50 vs 63 ms. (Before the oversize
    convolutions ran as NKI pieces, ``_nki_conv_chunked``, the one -O1 Avatar graph failed with NCC_ITRF902 and the
    7 -O2 graphs were the way round it.)"""
    spec = os.environ.get("VIDU_VAE_GROUPS")
    return None if spec in (None, "", "0") else spec


class _Sharded:
    """One codec module's sharded state: its context per latent size, and its compiled graph(s)."""

    def __init__(self, module: torch.nn.Module, install_fn, kind: str):
        from sglang_neuron.diffusion.compile_backend import compile_graph

        self.module, self.install_fn, self.kind = module, install_fn, kind
        self.unsharded_forward = module.forward
        role = "ENCODE" if install_fn is install_on_encoder else "DECODE"
        self.graph = compile_graph(module.forward, _opt_args(role))
        self.contexts: dict = {}
        self.installed = None

    def context(self, group, height: int, width: int, device):
        key = (height, width)
        if key not in self.contexts:
            ctx = context_for(group, height, width, kind=self.kind)
            if ctx is not None:
                ctx.rank_tensor = ctx.rank_tensor.to(device)
            self.contexts[key] = ctx
        return self.contexts[key]

    def __enter__(self):
        return self

    def _point(self, ctx):
        for layer in self.module.modules():
            if "_vidu_shard" in layer.__dict__:
                layer._vidu_shard = ctx

    def _split_forward(self, spec: str):
        """``VIDU_VAE_GROUPS`` (decoder; e.g. ``IN+MID+UP0+UP1+UP2:-O2,UP3:-O2,OUT:-O1``): the decoder's forward as
        consecutive graphs over its stages ``IN`` (conv_in), ``MID``, ``UP0``..``UP3``, ``OUT`` (norm, SiLU, conv_out),
        each group at its own neuronx-cc level (default: the decoder's). For when the one graph fails to compile at a
        level, or runs slower there: one -O2 graph of the 1376x768 Avatar decoder took 318 ms a frame, its stages as
        7 -O2 graphs ~93 ms (with the then per-tap FP32 convolutions)."""
        forwards = self.__dict__.setdefault("_vidu_split_forwards", {})
        if spec in forwards:
            return forwards[spec]
        import types

        from sglang_neuron.diffusion.compile_backend import compile_graph

        module = self.module
        stages = {"IN": lambda x: _decoder_in(module, x), "MID": lambda x: module.mid_block(x),
                  "OUT": lambda x: _decoder_out(module, x)}
        for i, block in enumerate(module.up_blocks):
            stages[f"UP{i}"] = (lambda b: lambda x: b(x))(block)
        graphs = []
        for group in spec.split(","):
            names, _, level = group.partition(":")
            names = names.split("+")
            unknown = [n for n in names if n not in stages]
            if unknown:
                raise ValueError(f"VIDU_VAE_GROUPS: unknown decoder stage(s) {unknown}; stages are {list(stages)}")

            def run(x, _fns=tuple(stages[n] for n in names)):
                for fn in _fns:
                    x = fn(x)
                return x

            # A code object of its own per group: one shared code object's Dynamo cache would hold every group's
            # graphs (and their first-chunk variants) and fall back to eager past cache_size_limit.
            run = types.FunctionType(run.__code__.replace(), run.__globals__, run.__name__, run.__defaults__)

            args = _opt_args("DECODE") if not level else (*COMPILER_ARGS[:-1], level)
            graph = compile_graph(run, args)
            if os.environ.get("VIDU_WINDOW_SYNC") == "1":
                from sglang_neuron.diffusion.models.vidu_s3 import window_timing

                graph = window_timing.timed_call(f"group:{'+'.join(names)}", graph)
            graphs.append(graph)

        def split_forward(x):
            for graph in graphs:
                x = graph(x)
            return x

        forwards[spec] = split_forward
        return split_forward

    def use(self, ctx):
        if self.installed is None:
            self.install_fn(self.module, ctx)
            self.installed = True
        spec = _decoder_groups(ctx) if self.install_fn is install_on_decoder else None
        if spec:
            self._point(ctx)
            self.module.forward = self._split_forward(spec)
            return self
        self._point(ctx)  # every override falls back to upstream outside this call (see __exit__)
        self.module.forward = self.graph
        return self

    def __exit__(self, *exc):
        self._point(None)
        self.module.forward = self.unsharded_forward


class _State:
    """A ``ContextVar``'s ``get`` / ``set`` / ``reset`` on a plain attribute: Dynamo cannot trace ``ContextVar.set``,
    which the Wan VAE's causal decode calls inside the decoder forward that is a graph here. The VAE runs on one
    thread per rank."""

    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        old, self.value = self.value, value
        return old

    def reset(self, token):
        self.value = token


def _install_plain_state() -> None:
    from sglang.multimodal_gen.runtime.models.vaes import wanvae

    for name in ("feat_cache", "feat_idx", "first_chunk", "is_first_frame"):
        var = getattr(wanvae, name)
        if not isinstance(var, _State):
            setattr(wanvae, name, _State(var.get()))


def install() -> None:
    """Decode every latent window, and encode every one-frame reference, as exact blocks over the codec's decode group
    (``ViduS3VideoCodec.decode_group``, all its ranks), each block's 3x3 convolutions exchanging a 1-pixel halo in the
    graph. Sizes without a grid of the group keep the codec's strips."""
    import os

    from sglang.multimodal_gen.runtime.models.vaes.vidu_s3 import ViduS3VideoCodec

    if getattr(ViduS3VideoCodec, "_vidu_block_shard", False):
        return
    _install_plain_state()
    decode_chunk, encode = ViduS3VideoCodec.decode_chunk, ViduS3VideoCodec.encode

    def state(self, attr, module, install_fn, kind):
        found = self.__dict__.get(attr)
        if found is None:
            found = self.__dict__[attr] = _Sharded(module, install_fn, kind)
        return found

    seen = set()

    def debug(*what):
        if os.environ.get("VIDU_VAE_DEBUG") and what[:2] not in seen:
            seen.add(what[:2])
            print("VIDU_VAE", *what, flush=True)

    def block_decode_chunk(self, z, *, fast=False):
        if z.device.type == "cpu":
            return decode_chunk(self, z, fast=fast)
        decoder = self.fast_decoder if fast else self.decoder
        shard = state(self, "_vidu_fast_shard" if fast else "_vidu_shard", decoder.decoder, install_on_decoder,
                      os.environ.get("VIDU_VAE_DECODE_HALO", "line"))
        ctx = shard.context(self.decode_group, z.shape[-2], z.shape[-1], z.device)
        debug("decode", ctx is not None, tuple(z.shape), z.device)
        if ctx is None:
            return decode_chunk(self, z, fast=fast)
        with shard.use(ctx):
            return sharded_decode(self, decoder, ctx, z)

    def block_encode(self, pixels, *, image=False):
        h, w = pixels.shape[-2:]
        debug("encode", image, tuple(pixels.shape), pixels.device, pixels.dtype)
        if pixels.device.type == "cpu" or not image or pixels.size(2) != 1 or h % 16 or w % 16:
            return encode(self, pixels, image=image)
        shard = state(self, "_vidu_encode_shard", self.encoder.encoder, install_on_encoder,
                      os.environ.get("VIDU_VAE_ENCODE_HALO", "line"))
        ctx = shard.context(self.decode_group, h // 16, w // 16, pixels.device)
        debug("encode-grid", ctx is not None)
        if ctx is None:
            return encode(self, pixels, image=image)
        with shard.use(ctx):
            z = local_encode(self, ctx, pixels) if _ENCODE_LOCAL else None
            debug("encode-local", z is not None)
            return sharded_encode(self, ctx, pixels) if z is None else z

    ViduS3VideoCodec.decode_chunk = block_decode_chunk
    ViduS3VideoCodec.encode = block_encode
    ViduS3VideoCodec._vidu_block_shard = True
