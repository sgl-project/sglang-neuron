# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's TurboVAED video decoder, spatially sharded over the 64-rank mesh (exact, one graph per window shape).

SGLang's :class:`Magi2TurboVAE` decodes the latent in independent temporal windows (a first window of
``first_chunk_size + 1`` latent frames, then ``step_size + 2``-frame windows overlapping by one latent frame on each
side). Here every window is decoded by all 64 ranks at once: the latent frame is cut into an 8 x 8 grid of disjoint
blocks, rank ``8j + s`` holding grid row ``j`` (its TP shard) and grid column ``chunk_of(8j + s)`` (its sequence
chunk), so a grid row is an SP group and a grid column a TP group, the two groups the DiT already runs collectives on.

Every layer of the decoder is local to a block except its 3 x 3 spatial convolutions, which first take a one-pixel
halo of their neighbours' edges (width over the SP group, then height over the TP group on the width-padded tensor,
so the corners come with it; zeros on the frame border, the convolutions' own zero padding). The result is the
unsharded decode. Each rank copies its own output block to the host and hands it to rank 0 through shared memory
(the 64 ranks are one host's), where the frames are assembled.
"""

from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from sglang_neuron.diffusion.models.magi2 import mesh as mesh_mod
from sglang_neuron.diffusion.models.magi2.dit import _all_gather

#: neuronx-cc flags of the decoder graphs (the Wan VAE decoder's set)
VAE_COMPILER_ARGS = (
    "--model-type=unet-inference",
    "--auto-cast=none",
    "--internal-max-instruction-limit=15000000",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
)
_EPS = 1e-8  # magi2_turbo_vae.RESNET_INNER_NORM_EPS
#: the decoder's weights and activations on the device: bf16 as SGLang runs it (its turbo decoder is loaded in the
#: DiT's dtype, not vae_precision); the norms' statistics stay fp32. MAGI2_VAE_DTYPE=float32 for A/B (fp32 runs the
#: PE at a quarter of the rate)
VAE_DTYPE = getattr(torch, os.environ.get("MAGI2_VAE_DTYPE", "bfloat16"))
GRID = (mesh_mod.TP, mesh_mod.SP)  # (rows, columns)


def grid_place(rank: int) -> tuple[int, int]:
    """``rank``'s (grid row, grid column)."""
    return mesh_mod.tp_shard_of(rank), mesh_mod.chunk_of(rank)


def neighbour_masks(rank: int) -> dict[str, Tensor]:
    """One-hot masks over the slots of this rank's SP-group gather (width) and TP-group gather (height) picking the
    previous / next neighbour's edge; all zeros on the frame border. A gather's slots are its ranks in rank order."""
    row, col = grid_place(rank)
    sp_ranks = mesh_mod.sp_groups()[row]
    tp_ranks = sorted(mesh_mod.tp_groups()[col])
    cols = [grid_place(r)[1] for r in sp_ranks]
    rows = [grid_place(r)[0] for r in tp_ranks]

    def one_hot(slots, target):
        return torch.tensor([float(v == target) for v in slots])

    return {"w_before": one_hot(cols, col - 1), "w_after": one_hot(cols, col + 1),
            "h_before": one_hot(rows, row - 1), "h_after": one_hot(rows, row + 1)}


# -- the sharded layers (traced into the window graph) ----------------------------------------------------------------


def _pick(line: Tensor, mask: Tensor) -> Tensor:
    """``line`` [n, ...]'s slot selected by the one-hot ``mask`` [n], in line's dtype (exact: one term, the rest +0)."""
    return (line * mask.to(line.dtype).view(-1, *([1] * (line.ndim - 1)))).sum(0)


def _exchange(x: Tensor, dim: int, group, before: Tensor, after: Tensor) -> Tensor:
    size = x.shape[dim]
    edges = torch.stack([x.narrow(dim, 0, 1), x.narrow(dim, size - 1, 1)])
    n = before.shape[0]
    line = _all_gather(edges.unsqueeze(0), group, n).view(n, *edges.shape)
    return torch.cat([_pick(line[:, 1], before), x, _pick(line[:, 0], after)], dim=dim)


def _valid(x: Tensor, c) -> Tensor:
    """``x`` [..., h, w] with the grid padding's pixels zeroed (a latent whose size the grid does not divide is padded
    on its bottom / right): at the frame border the convolutions then see zeros, their own zero padding."""
    if "valid" not in c:
        return x
    hh, ww = x.shape[-2], x.shape[-1]
    scale = hh // c["block_h"]
    rows = (torch.arange(hh, device=x.device, dtype=torch.float32) < c["valid"][0] * scale).float()
    cols = (torch.arange(ww, device=x.device, dtype=torch.float32) < c["valid"][1] * scale).float()
    return (x.float() * (rows[:, None] * cols[None, :])).to(x.dtype)


def _halo(x: Tensor, c) -> Tensor:
    """``x`` [..., h, w] padded by one pixel of the neighbours' edges on every side (zeros on the frame border)."""
    x = _valid(x, c)
    x = _exchange(x, -1, c["sp"], c["w_before"], c["w_after"])
    return _exchange(x, -2, c["tp"], c["h_before"], c["h_after"])


def _rms(x: Tensor, eps: float) -> Tensor:
    return (x.float() * torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + eps)).to(x.dtype)


def _conv(m, x: Tensor, c) -> Tensor:
    """A ``Magi2TurboConv3d``: replicate time padding, then the halo instead of the spatial zero padding."""
    if m.kernel_t > 1:
        pad = (m.kernel_t - 1) // 2
        x = torch.cat([x[:, :, :1]] * pad + [x] + [x[:, :, -1:]] * pad, dim=2)
    conv = m.conv
    if conv.kernel_size[1] > 1:
        x = _halo(x, c)
    return F.conv3d(x, conv.weight, conv.bias)


def _resnet(m, x: Tensor, c) -> Tensor:
    h = _rms(x, _EPS)
    h = F.relu(h) if m.after_upsample else F.silu(h)
    h = _conv(m.conv1, h, c)
    h = F.silu(_rms(h, _EPS))
    h = _conv(m.conv2, h, c)
    if m.conv_shortcut is not None:
        x = _conv(m.conv_shortcut, _rms(x, m.norm_eps), c)
    return h + x


def _upsample(m, x: Tensor, c, first: bool) -> Tensor:
    if m.temporal:
        y = _conv(m.time_conv, x, c)
        b, c2, t, hh, ww = y.shape
        # "b (n c) t h w -> b c (t n) h w", n = 2
        x = y.view(b, 2, c2 // 2, t, hh, ww).permute(0, 2, 3, 1, 4, 5).reshape(b, c2 // 2, 2 * t, hh, ww)
        if first:
            x = x[:, :, 1:]
    b, ch, t, hh, ww = x.shape
    # nearest 2x, then the 3 x 3 conv as a 1 x 3 x 3 conv3d on the halo-padded block
    x = x[:, :, :, :, None, :, None].expand(b, ch, t, hh, 2, ww, 2).reshape(b, ch, t, 2 * hh, 2 * ww)
    conv = m.resample[1]
    return F.conv3d(_halo(x, c), conv.weight.unsqueeze(2), conv.bias)


def decode_block(decoder, z: Tensor, c, first: bool) -> Tensor:
    """``Magi2TurboDecoder3d.forward`` on this rank's latent block [1, C, T, h, w]: its pixels [1, 3, T', 16h, 16w]
    as 0..255 integers (``pixels_to_uint8_thwc``'s values, in bf16)."""
    x = _conv(decoder.conv_in, z, c)
    for r in decoder.mid_block.resnets:
        x = _resnet(r, x, c)
    for block in decoder.up_blocks:
        if block.conv_in is not None:
            x = _resnet(block.conv_in, x, c)
        for up in block.upsamplers or ():
            x = _upsample(up, x, c, first)
        for r in block.resnets:
            x = _resnet(r, x, c)
    x = _conv(decoder.conv_out, F.silu(_rms(x, _EPS)), c)
    # unpatchify: "b (c r q) f h w -> b c f (h q) (w r)"
    b, ch, f, hh, ww = x.shape
    p = decoder.patch_size
    x = x.view(b, ch // p // p, p, p, f, hh, ww).permute(0, 1, 4, 5, 3, 6, 2).reshape(b, ch // p // p, f, hh * p, ww * p)
    return torch.floor(x.float().mul(0.5).add(0.5).clamp(0, 1).mul(255)).to(torch.bfloat16)


class ShardedTurboDecoder:
    """Decode a whole latent video on the 64 ranks (every rank calls :meth:`decode` with the same latent)."""

    def __init__(self, vae, mesh, device):
        self.vae = vae
        self.decoder = None  # on the device at the first decode
        self._parked = False
        self.device = device
        self.rank = mesh.rank
        self.row, self.col = grid_place(self.rank)
        masks = {k: v.to(device) for k, v in neighbour_masks(self.rank).items()}
        self._consts = {"sp": mesh.sp_group, "tp": mesh.tp_group, **masks}
        self._graphs = {}
        # the shared-memory files' names: one token for this decoder on every rank (the 64 ranks are one host's)
        token = [f"{os.getpid()}_{time.time_ns()}"]
        dist.broadcast_object_list(token, src=0)
        self._token, self._calls = token[0], 0

    def _graph(self, first: bool, padded: bool, block_h: int):
        key = (first, padded, block_h)
        graph = self._graphs.get(key)
        if graph is None:
            from sglang_neuron.diffusion.models.magi2.graphs import compile_graph

            if self.decoder is None:
                self.decoder = self.vae.decoder.to(self.device, dtype=VAE_DTYPE)
            decoder, consts = self.decoder, self._consts

            def fn(z, w_before, w_after, h_before, h_after, valid):
                c = {**consts, "w_before": w_before, "w_after": w_after, "h_before": h_before, "h_after": h_after}
                if padded:
                    c.update(valid=valid, block_h=block_h)
                return decode_block(decoder, z, c, first)[0]  # [3, T, bh, bw]: this rank's block

            graph = self._graphs[key] = compile_graph(fn, VAE_COMPILER_ARGS, f"video decoder graph {key}")
        return graph

    def park(self) -> None:
        """The decoder's weights to the host until the next :meth:`decode` (BF16 experts at 720p: the next request's
        activations need their HBM). The graphs keep reading the same parameters, back on the device."""
        if self.decoder is not None and not self._parked:
            for t in (*self.decoder.parameters(), *self.decoder.buffers()):
                t.data = t.data.cpu()
            self._parked = True

    def _unpark(self) -> None:
        if self._parked:
            for t in (*self.decoder.parameters(), *self.decoder.buffers()):
                t.data = t.data.to(self.device)
            self._parked = False

    def _block(self, z: Tensor) -> Tensor:
        rows, cols = GRID
        h, w = z.shape[-2] // rows, z.shape[-1] // cols
        return z[..., self.row * h:(self.row + 1) * h, self.col * w:(self.col + 1) * w]

    def _path(self, rank: int) -> str:
        return f"/dev/shm/magi2_vae_{self._token}_{self._calls}_{rank}.npy"

    def _hand_over(self, block: Tensor, output: bool) -> Tensor | None:
        """Every rank's decoded block [T, bh, bw, 3] uint8 (host) to the output rank, through shared memory: each
        rank writes its own (in parallel, ~1/64 of the frames), one host barrier, then the output rank maps all 64
        and places them -> frames [T, rows * bh, cols * bw, 3] there, None elsewhere. A device all-gather instead
        sends every rank the whole output and leaves one rank to copy it all to the host (~2 GB/s)."""
        import numpy as np

        np.save(self._path(self.rank), block.numpy())
        dist.barrier()  # every block is written
        if not output:
            return None
        rows, cols = GRID
        t, bh, bw, ch = block.shape
        out = torch.empty(t, rows * bh, cols * bw, ch, dtype=torch.uint8)
        for r in range(mesh_mod.WORLD):
            row, col = grid_place(r)
            out[:, row * bh:(row + 1) * bh, col * bw:(col + 1) * bw] = torch.from_numpy(
                np.load(self._path(r), mmap_mode="r"))
            os.unlink(self._path(r))
        return out

    @torch.no_grad()
    def decode(self, z: Tensor, *, output: bool) -> Tensor | None:
        """``Magi2TurboVAE.decode(z, return_uint8_thwc=True)`` for a normalized latent ``z`` [1, C, T, H, W] (host,
        the VAE's dtype): frames [T', H', W', 3] uint8 on rank ``output`` ranks, else None."""
        from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import _decode_windows_plan

        vae = self.vae
        rows, cols = GRID
        height, width = z.shape[-2], z.shape[-1]
        # a size the grid does not divide: padded on the bottom / right, the padding zeroed in the decoder, cropped
        bh, bw = -(-height // rows), -(-width // cols)
        padded = (bh * rows, bw * cols) != (height, width)
        if padded:
            z = F.pad(z, (0, bw * cols - width, 0, bh * rows - height))
        valid = torch.tensor([min(max(height - self.row * bh, 0), bh), min(max(width - self.col * bw, 0), bw)],
                             dtype=torch.float32).to(self.device)
        z, num_padding = vae._pad_to_window_grid(z)
        windows, total = _decode_windows_plan(z.shape[2], vae.first_chunk_size, vae.step_size,
                                              vae.temporal_compression_ratio,
                                              num_padding * vae.temporal_compression_ratio, 1)
        block = self._block(z)
        self._unpark()
        c = self._consts
        pieces = []
        for window in windows:
            first = window.output.start == 0
            out = self._graph(first, padded, bh)(block[:, :, window.latent].contiguous().to(self.device, VAE_DTYPE),
                                                 c["w_before"], c["w_after"], c["h_before"], c["h_after"], valid)
            host = out.cpu()  # whole: an eager slice of a device tensor would run on the device
            # [3, T, bh, bw] 0..255 integers in bf16 -> [T, bh, bw, 3] uint8 (exact)
            pieces.append(host[:, window.trim_left:host.shape[1] - window.trim_right].permute(1, 2, 3, 0)
                          .to(torch.uint8))
        self._calls += 1
        frames = self._hand_over(torch.cat(pieces).contiguous(), output)
        if frames is None:
            return None
        scale = frames.shape[1] // (bh * rows)
        frames = frames[:, :height * scale, :width * scale]
        if frames.shape[0] != total:
            raise RuntimeError(f"decoded {frames.shape[0]} frames, expected {total}")
        return frames
