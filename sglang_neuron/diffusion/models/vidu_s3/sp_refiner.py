# SPDX-License-Identifier: Apache-2.0
"""``VIDU_REFINER_SP=1``: the Mini refiner's residual stream sequence-parallel over its TP group, each projection's
collective inside an FGCC kernel (``sglang_neuron.diffusion.kernels.vidu.fgcc``), as MiniMax-H3 runs its DiT.

Under TP (``tp_attention``) every rank of a TP group holds all of its Ulysses rank's ``c`` rows, multiplies them by
its weight shard, and all-reduces each out-projection's and fc2's ``[c, 4096]`` partial sums: two all-reduces a
block that neuronx-cc runs between the matmuls, not under them (a third of the refiner's device time). Here a TP rank
holds ``m = ceil(c / TP)`` rows (rounded up to the LNC count) between the projections:

- Q/K/V: ``allgather_matmul`` gathers the group's rows and multiplies them by the rank's heads' columns, each row
  chunk's gather hidden behind the previous chunk's matmuls; the first ``c`` of the ``TP * m`` rows go on to the
  Ulysses exchange as before.
- out-projection, fc2: ``matmul_reduce_scatter`` multiplies all the rows by the rank's input columns and
  reduce-scatters them back to their owners chunk by chunk (rows past ``c`` are zeros).
- fc1: ``allgather_swiglu``, ``silu(x @ gate) * (x @ up)`` on the gathered rows, in column slices that each keep
  their weights resident in SBUF.

The AdaLN affines between them run on the ``m`` rows. The final layer runs on them too and its output is gathered
over the TP group before the existing Ulysses gather.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
from torch import Tensor, nn

#: LNC programs per logical core: every FGCC kernel splits rows and columns over them.
_LNC = 2
#: SBUF bytes a partition an allgather program may use (fgcc._sbuf_bytes's budget in the H3 gates).
_SBUF_BYTES = 224 * 1024 - 16384 - 8
_PSUM_BANKS, _BANK_COLS, _TILE, _ROW_BUFFERS = 8, 512, 128, 3


def enabled(model: nn.Module | None = None, mini: bool = False) -> bool:
    """``VIDU_REFINER_SP`` (default on for Editing and Avatar, Mini and Pro: the Pro variants run the Mini refiner too;
    Avatar Pro's refiner 227.1 -> 201.9 ms a window)."""
    value = os.environ.get("VIDU_REFINER_SP")
    if value is None:
        return model is not None and getattr(model, "task", None) in ("editing", "avatar")
    return value == "1"


def _gather_fits(contraction: int, cols: int, weights: int) -> bool:
    """``fgcc._weight_fits`` for one LNC program's share of ``cols`` columns of each of ``weights`` weights."""
    k_tiles = -(-contraction // _TILE)
    share = cols // _LNC
    banks = weights * -(-share // _BANK_COLS)
    nbytes = (weights * k_tiles * share + (_ROW_BUFFERS + 2) * k_tiles * _TILE + share + _TILE) * 2
    return banks <= _PSUM_BANKS and nbytes <= _SBUF_BYTES


def _slices(contraction: int, cols: int) -> int:
    """The fewest column slices of a SwiGLU's gate/up that each fit one ``allgather_swiglu`` call."""
    for n in range(1, cols // (_LNC * _TILE) + 1):
        if cols % (n * _LNC) == 0 and _gather_fits(contraction, cols // n, 2):
            return n
    raise ValueError(f"no allgather_swiglu slicing of {cols} columns at K={contraction} fits SBUF")


class _SP:
    """A refiner's SP state: the TP group's replica groups and size, and this rank's place in it."""

    def __init__(self, tp):
        self.size, self.rank = tp.world_size, tp.rank_in_group
        self.compiler = True  # the projections' kernels (set each forward, ``_compiler``)
        ranks, world = list(tp.ranks), dist.get_world_size()
        if ranks == list(range(ranks[0], ranks[0] + self.size)) and ranks[0] % self.size == 0:
            # the refiner's TP groups (patches._refiner_groups) and the backbone's: consecutive ranks
            self.groups = tuple(tuple(range(s, s + self.size)) for s in range(0, world, self.size))
        else:
            from sglang_neuron.backend.stack import resolve_full_mesh

            self.groups = tuple(tuple(cell) for cell in resolve_full_mesh(tp))
        self.tp = tp

    def rows(self, count: int) -> int:
        """``m``: a rank's rows for a Ulysses rank's ``count``."""
        step = self.size * _LNC
        return -(-count // step) * step // self.size


def _kernel(name):
    from sglang_neuron.backend.stack import wrap_nki
    from sglang_neuron.diffusion.kernels.vidu import fgcc

    return wrap_nki(getattr(fgcc, name))[_LNC]


_FGCC_MAX_ROWS = int(os.environ.get("VIDU_REFINER_FGCC_MAX_ROWS", "1536"))


def _compiler(rows: int) -> bool:
    """``VIDU_REFINER_SP_KERNEL``: ``compiler`` for the projections as the compiler's matmuls and plain all-gather /
    reduce-scatter collectives, ``fgcc`` for the FGCC kernels. Unset, ``fgcc`` on up to 8 ranks with at most
    ``VIDU_REFINER_FGCC_MAX_ROWS`` video rows a rank, else ``compiler``; one choice for all of a forward's
    projections (Avatar with fgcc for its few audio rows and compiler for the video: 788 ms a window). A window:
    - 8 ranks, Editing Mini 832x1248 (~1k rows a rank): compiler 203 -> fgcc 171 ms, the request 6.02 -> 5.58 s;
    - 8 ranks, Avatar Mini 768x1376 (~2k rows a rank): compiler 580, fgcc 640 ms;
    - 32 ranks, Editing Mini: the FGCC matmuls slower than the compiler's; the SP blocks themselves (compiler)
      took the window 65 -> 58 ms and the request 37.74 -> 35.30 s."""
    kernel = os.environ.get("VIDU_REFINER_SP_KERNEL")
    if kernel is None:
        return not (dist.get_world_size() <= 8 and rows <= _FGCC_MAX_ROWS)
    return kernel == "compiler"


def _gather_rows(sp: _SP, x: Tensor) -> Tensor:
    """[1, m, K] or [m, K] rows -> [TP * m, K]: the TP group's rows."""
    rows = x.reshape(x.shape[-2], x.shape[-1]).contiguous()
    gathered = rows.new_empty((sp.size * rows.shape[0], rows.shape[1]))
    dist.all_gather_into_tensor(gathered, rows, group=sp.tp.device_group)
    return gathered


def _gather_matmul(sp: _SP, x: Tensor, weight: Tensor) -> Tensor:
    """[1, m, K] rows -> [TP * m, N]: the TP group's rows times this rank's ``weight`` [K, N]."""
    if sp.compiler:
        return _gather_rows(sp, x) @ weight
    return _kernel("allgather_matmul")(x.reshape(x.shape[-2], x.shape[-1]), weight, groups=sp.groups)


def _matmul_scatter(sp: _SP, a: Tensor, weight: Tensor, m: int) -> Tensor:
    """[S, K] rank-partial rows (S <= TP * m) -> [1, m, N]: this rank's rows of the group's sum of ``a @ weight``."""
    if sp.compiler:
        partial = a @ weight
        if partial.shape[0] < sp.size * m:
            partial = torch.cat((partial, partial.new_zeros((sp.size * m - partial.shape[0], partial.shape[1]))))
        out = partial.new_empty((m, partial.shape[1]))
        dist.reduce_scatter_tensor(out, partial.contiguous(), op=dist.ReduceOp.SUM, group=sp.tp.device_group)
        return out.unsqueeze(0)
    out = _kernel("matmul_reduce_scatter")(a.contiguous(), weight, groups=sp.groups, padded_rows=sp.size * m)
    return out.unsqueeze(0)


class SPProjection(nn.Module):
    """A Q/K/V (``scatter=False``) or out-projection (``scatter=True``) weight, stored [K, N] for the kernels."""

    def __init__(self, weight: Tensor, scatter: bool):
        super().__init__()
        self.weight = nn.Parameter(weight.T.contiguous(), requires_grad=False)
        self.scatter = scatter


class SPGatedMLP(nn.Module):
    """``GatedMLP``'s rank shard as [K, N] gate / up slices and the [N, K] down projection."""

    def __init__(self, mlp, sp: _SP):
        super().__init__()
        fc1, fc2 = mlp.linear_fc1.weight, mlp.linear_fc2.weight  # [2 * inner, H] (gate then up), [H, inner]
        inner = fc1.shape[0] // 2
        n = _slices(fc1.shape[1], inner)
        bounds = [inner * i // n for i in range(n + 1)]
        gate, up = fc1[:inner], fc1[inner:]
        self.gates = nn.ParameterList(
            nn.Parameter(gate[bounds[i]:bounds[i + 1]].T.contiguous(), requires_grad=False) for i in range(n))
        self.ups = nn.ParameterList(
            nn.Parameter(up[bounds[i]:bounds[i + 1]].T.contiguous(), requires_grad=False) for i in range(n))
        self.down = nn.Parameter(fc2.T.contiguous(), requires_grad=False)
        self._sp = sp

    def forward(self, x: Tensor) -> Tensor:
        sp = self._sp
        m = x.shape[-2]
        rows = x.reshape(m, x.shape[-1])
        if sp.compiler:
            gathered = _gather_rows(sp, rows)
            hidden = [torch.nn.functional.silu(gathered @ g) * (gathered @ u) for g, u in zip(self.gates, self.ups)]
            hidden = hidden[0] if len(hidden) == 1 else torch.cat(hidden, dim=-1)
            return _matmul_scatter(sp, hidden, self.down, m)
        swiglu = _kernel("allgather_swiglu")
        hidden = [swiglu(rows, g, u, groups=sp.groups) for g, u in zip(self.gates, self.ups)]
        hidden = hidden[0] if len(hidden) == 1 else torch.cat(hidden, dim=-1)
        return _matmul_scatter(sp, hidden, self.down, m)


def _project_qkv(self, value: Tensor, projection, counts):
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import sequence_to_heads

    sp = self._vidu_sp
    count = counts[dist.get_rank(self.cp_group)] if self.cp_group is not None else counts[0]
    qkv = _gather_matmul(sp, value, projection.weight)[:count]
    qkv = qkv.unsqueeze(0).unflatten(-1, (self.heads, 3, self.head_dim)).permute(1, 2, 0, 3, 4)
    return sequence_to_heads(qkv, counts, self.cp_group)


def _project_output(self, value: Tensor, projection, counts):
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import heads_to_sequence

    sp = self._vidu_sp
    local = heads_to_sequence(value, counts, self.cp_group)  # [count, heads, 1, head_dim]
    rows = local.permute(2, 0, 1, 3).flatten(2)[0]  # [count, local features]
    count = rows.shape[0]
    return _matmul_scatter(sp, rows, projection.weight, sp.rows(count))


@torch.no_grad()
def enable(model: nn.Module, tp) -> int:
    """Switch ``model`` (a Mini refiner, attention already sharded by ``tp_attention.shard``) to SP over ``tp``;
    returns the number of blocks switched."""
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner import RefinerAttention, RefinerBlock

    sp = _SP(tp)
    model._vidu_sp = sp
    blocks = 0
    for module in list(model.modules()):
        if isinstance(module, RefinerAttention):
            for name in ("x_qkv", "a_qkv"):
                if getattr(module, name, None) is not None:
                    setattr(module, name, SPProjection(getattr(module, name).weight, scatter=False))
            for name in ("x_proj", "a_proj"):
                if getattr(module, name, None) is not None:
                    setattr(module, name, SPProjection(getattr(module, name).weight, scatter=True))
            module._vidu_sp = sp
            module.project_qkv = _project_qkv.__get__(module)
            module.project_output = _project_output.__get__(module)
        elif isinstance(module, RefinerBlock):
            module.x_mlp = SPGatedMLP(module.x_mlp, sp)
            if getattr(module, "a_mlp", None) is not None:
                module.a_mlp = SPGatedMLP(module.a_mlp, sp)
            blocks += 1
    return blocks


def _enter(sp: _SP, value: Tensor) -> Tensor:
    """[1, c, ...] Ulysses-rank rows -> [1, m, ...] this TP rank's slice of them, zero-padded to TP * m."""
    count = value.shape[1]
    m = sp.rows(count)
    if count < sp.size * m:
        value = torch.cat((value, value.new_zeros((value.shape[0], sp.size * m - count, *value.shape[2:]))), dim=1)
    return value[:, sp.rank * m:(sp.rank + 1) * m].contiguous()


def _leave(sp: _SP, value: Tensor, count: int) -> Tensor:
    """[1, m, ...] -> [1, c, ...]: the TP group's rows gathered (first ``count``)."""
    rows = value[0].contiguous()
    gathered = rows.new_empty((sp.size * rows.shape[0], *rows.shape[1:]))
    dist.all_gather_into_tensor(gathered, rows, group=sp.tp.device_group)
    return gathered[:count].unsqueeze(0)


def forward_with_positions(self, state: Tensor, audio_ref: Tensor | None, positions) -> Tensor:
    """``ViduS3DenseRefiner.forward_with_positions`` (fba287ba) with the blocks on this TP rank's rows."""
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import gather_sequence, sequence_counts, split_sequence

    sp = self._vidu_sp
    batch, _, frames, height, width = state.shape
    selector, video_rope, audio_rope = positions
    video = state.permute(2, 3, 4, 0, 1).flatten(0, 2).to(self.dtype)
    video = self.patch_embed(split_sequence(video, self.cp_group).transpose(0, 1))
    count = video.shape[1]
    video = _enter(sp, video)
    sp.compiler = _compiler(video.shape[1])  # one choice a forward, by the video rows (Avatar's audio rows are few)
    if isinstance(selector, Tensor):
        selector = _enter(sp, selector[None])[0]
    audio = None
    if self.task == "avatar":
        audio = audio_ref.permute(2, 0, 1).to(self.dtype)
        audio = _enter(sp, self.a_embed(split_sequence(audio, self.cp_group).transpose(0, 1)))
    for block in self.vidu_blocks:
        video, audio = block(video, audio, selector, video_rope, audio_rope)
    velocity = _leave(sp, self.final_layer(video, selector), count).transpose(0, 1)
    velocity = gather_sequence(velocity, sequence_counts(frames * height * width, self.cp_group), self.cp_group)
    return velocity.reshape(frames, height, width, batch, -1).permute(3, 4, 0, 1, 2).float()
