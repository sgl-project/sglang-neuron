# SPDX-License-Identifier: Apache-2.0
"""``VIDU_REFINER_SP=1``: the Mini refiner's residual stream sequence-parallel over its TP group, each projection's
collective inside an FGCC kernel (``sglang_neuron.diffusion.kernels.fgcc``), as MiniMax-H3 runs its DiT.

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

#: ``VIDU_REFINER_MIN_ROWS`` (default 16 on one device, --num-gpus 4 or fewer, else 0): ``_SP.rows``.
_MIN_ROWS = os.environ.get("VIDU_REFINER_MIN_ROWS")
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
        self._rank_tensor = None

    def stamp_rank(self, device) -> None:
        """Make the device tensor of the rank ``ring_ranks`` reads, once and in eager (before the refiner's graph, in
        graphs.graph_forward_with_positions). Made inside the trace, the attribute's change from None failed the next
        request's guards and the refiner traced again (2-chip Editing Mini 5.3 -> 36 s)."""
        if self._rank_tensor is None:
            self._rank_tensor = torch.tensor([[self.rank]], dtype=torch.int32, device=device)

    def ring_ranks(self) -> Tensor:
        """The FGCC gathers' ring order, ``[1, TP]`` int32 on the device: this rank's index in its TP group, then the
        ranks after it, wrapping. From a device tensor of the rank (``stamp_rank``), so every rank traces the same
        graph."""
        offsets = torch.arange(self.size, dtype=torch.int32, device=self._rank_tensor.device)
        return ((self._rank_tensor + offsets[None]) % self.size).to(torch.int32)

    def rows(self, count: int) -> int:
        """``m``: a rank's rows for a Ulysses rank's ``count``, at least ``VIDU_REFINER_MIN_ROWS`` (rounded to the LNC):
        Avatar's few audio rows a rank at 4 ranks fail neuronx-cc's LNC shuffle lowering (NCC_ILSR902) unless 16-48
        (64-256 fail too); the SP refiner then takes one-device Avatar Mini 8.29 -> 7.78 s (from TP-only). Only on one
        device: 32-core Avatar Mini (its SP groups also 4 ranks) fails the same lowering with the floor, passes without."""
        least = int(_MIN_ROWS) if _MIN_ROWS is not None else 16 if dist.get_world_size() <= 4 else 0
        step = self.size * _LNC
        return max(-(-count // step) * step // self.size, -(-least // _LNC) * _LNC)


def _kernel(name):
    from sglang_neuron.backend.stack import wrap_nki

    if name.endswith("_f8"):
        from sglang_neuron.diffusion.kernels import fgcc_f8 as module
    else:
        from sglang_neuron.diffusion.kernels import fgcc as module
    return wrap_nki(getattr(module, name))[_LNC]


_FGCC_MAX_ROWS = os.environ.get("VIDU_REFINER_FGCC_MAX_ROWS")


def _compiler(rows: int) -> bool:
    """``VIDU_REFINER_SP_KERNEL``: ``compiler`` for the projections as the compiler's matmuls and plain all-gather /
    reduce-scatter collectives, ``fgcc`` for the FGCC kernels. Unset, ``fgcc`` on up to 8 ranks with at most
    ``VIDU_REFINER_FGCC_MAX_ROWS`` video rows a rank (default 1536, 3072 on one device's 4 ranks), else ``compiler``; one choice for all of a forward's
    projections (Avatar with fgcc for its few audio rows and compiler for the video: 788 ms a window). A window:
    - 8 ranks, Editing Mini 832x1248 (~1k rows a rank): compiler 203 -> fgcc 171 ms, the request 6.02 -> 5.58 s;
    - 8 ranks, Avatar Mini 768x1376 (~2k rows a rank): compiler 580, fgcc 640 ms;
    - 32 ranks, Editing Mini: the FGCC matmuls slower than the compiler's; the SP blocks themselves (compiler)
      took the window 65 -> 58 ms and the request 37.74 -> 35.30 s;
    - 4 ranks (one device), Editing Mini (~2k rows a rank): the request compiler 8.41 -> fgcc 8.22 s; its gathers
      stay on the device, where Avatar's 8-rank ~2k rows a rank lose with fgcc."""
    kernel = os.environ.get("VIDU_REFINER_SP_KERNEL")
    if kernel is None:
        world = dist.get_world_size()
        most = int(_FGCC_MAX_ROWS) if _FGCC_MAX_ROWS is not None else 3072 if world <= 4 else 1536
        return not (world <= 8 and rows <= most)
    return kernel == "compiler"


def _gather_rows(sp: _SP, x: Tensor) -> Tensor:
    """[1, m, K] or [m, K] rows -> [TP * m, K]: the TP group's rows."""
    rows = x.reshape(x.shape[-2], x.shape[-1]).contiguous()
    gathered = rows.new_empty((sp.size * rows.shape[0], rows.shape[1]))
    dist.all_gather_into_tensor(gathered, rows, group=sp.tp.device_group)
    return gathered


def _gather_matmul(sp: _SP, x: Tensor, weight: Tensor, f8=None) -> Tensor:
    """[1, m, K] rows -> [TP * m, N]: the TP group's rows times this rank's ``weight`` [K, N]; with ``f8`` (its e4m3
    bits and [1, N] column scales), on the FGCC e4m3 kernel (kernels/fgcc_f8)."""
    if f8 is not None:
        return _kernel("allgather_matmul_f8")(x.reshape(x.shape[-2], x.shape[-1]), *f8, groups=sp.groups,
                                                         ring_ranks=sp.ring_ranks())
    if sp.compiler:
        return _gather_rows(sp, x) @ weight
    return _kernel("allgather_matmul")(x.reshape(x.shape[-2], x.shape[-1]), weight, groups=sp.groups,
                                       ring_ranks=sp.ring_ranks())


def _scatter(sp: _SP, partial: Tensor, m: int) -> Tensor:
    """[S, N] rank-partial rows (S <= TP * m) -> [1, m, N]: this rank's rows of the group's sum."""
    if partial.shape[0] < sp.size * m:
        partial = torch.cat((partial, partial.new_zeros((sp.size * m - partial.shape[0], partial.shape[1]))))
    out = partial.new_empty((m, partial.shape[1]))
    dist.reduce_scatter_tensor(out, partial.contiguous(), op=dist.ReduceOp.SUM, group=sp.tp.device_group)
    return out.unsqueeze(0)


#: VIDU_REFINER_MLP_KERNEL: ``fp8`` runs the video MLP as FLUX.3's ROW FP8 MLP (kernels/flux3.fp8_mlp: e4m3 rows and
#: weights on the double-row matmul) on the gathered rows, then their reduce-scatter; else the BF16 projections.
_MLP_KERNEL = os.environ.get("VIDU_REFINER_MLP_KERNEL")


def mlp_fp8() -> bool:
    """``VIDU_REFINER_MLP_KERNEL`` ``fp8`` (default; ``bf16`` the BF16 projections): the video MLP on the ROW FP8 MLP,
    one-device Editing Mini 8.20 -> 7.69 s, Avatar Mini 7.68 -> 7.38 s (its HBM drains gone), each 39.1-39.5 dB from
    BF16 as the compiler and FGCC BF16 projections are from each other; with the FP8 QKV, 32-core Avatar Mini's
    refiner window 164.5 -> 153.2 ms."""
    if _MLP_KERNEL is not None:
        return _MLP_KERNEL == "fp8"
    return True


def _matmul_scatter(sp: _SP, a: Tensor, weight: Tensor, m: int) -> Tensor:
    """[S, K] rank-partial rows (S <= TP * m) -> [1, m, N]: this rank's rows of the group's sum of ``a @ weight``."""
    if sp.compiler:
        return _scatter(sp, a @ weight, m)
    out = _kernel("matmul_reduce_scatter")(a.contiguous(), weight, groups=sp.groups, padded_rows=sp.size * m)
    return out.unsqueeze(0)


class SPProjection(nn.Module):
    """A Q/K/V (``scatter=False``) or out-projection (``scatter=True``) weight, stored [K, N] for the kernels."""

    def __init__(self, weight: Tensor, scatter: bool, fp8: bool = False):
        super().__init__()
        self.weight = nn.Parameter(weight.T.contiguous(), requires_grad=False)
        self.scatter = scatter
        self.fp8 = fp8
        if fp8:
            from sglang_neuron.diffusion.models.vidu_s3.fp8_mlp import quantize

            bits, scale = quantize(self.weight)
            self.register_buffer("weight8", bits, persistent=False)
            self.register_buffer("weight8_scale", scale[:1].contiguous(), persistent=False)
            self.weight = None  # its HBM back

    @property
    def f8(self):
        """The e4m3 bits and column scales, or None: read from the buffers each call (``.to()`` replaces them; a
        tuple kept from __init__ held the host copies, and every window sent them to the device again, +87 ms)."""
        return (self.weight8, self.weight8_scale) if self.fp8 else None


#: VIDU_REFINER_QKV_KERNEL: ``fp8`` runs the video Q/K/V projection on the FGCC e4m3 kernel (kernels/fgcc_f8).
_QKV_KERNEL = os.environ.get("VIDU_REFINER_QKV_KERNEL")


def qkv_fp8() -> bool:
    """``VIDU_REFINER_QKV_KERNEL`` ``fp8`` (default; ``bf16`` the BF16 projection): one-device Editing Mini's refiner
    window 273 -> 259 ms (7.30 -> 7.15 s synced), 38.8 dB from the FP8-MLP default."""
    if _QKV_KERNEL is not None:
        return _QKV_KERNEL == "fp8"
    return True


class SPGatedMLP(nn.Module):
    """``GatedMLP``'s rank shard as [K, N] gate / up slices and the [N, K] down projection."""

    def __init__(self, mlp, sp: _SP, fp8: bool = False):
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
        self.fp8 = None
        if fp8:
            from sglang_neuron.diffusion.models.vidu_s3.fp8_mlp import FP8Weights

            self.fp8 = FP8Weights(gate.T, up.T, fc2.T)
            # The BF16 copies are not used: their HBM back.
            self.gates, self.ups, self.down = nn.ParameterList(), nn.ParameterList(), None

    def forward(self, x: Tensor) -> Tensor:
        sp = self._sp
        m = x.shape[-2]
        rows = x.reshape(m, x.shape[-1])
        if self.fp8 is not None:
            return _scatter(sp, self.fp8(_gather_rows(sp, rows)), m)
        if sp.compiler:
            gathered = _gather_rows(sp, rows)
            hidden = [torch.nn.functional.silu(gathered @ g) * (gathered @ u) for g, u in zip(self.gates, self.ups)]
            hidden = hidden[0] if len(hidden) == 1 else torch.cat(hidden, dim=-1)
            return _matmul_scatter(sp, hidden, self.down, m)
        swiglu = _kernel("allgather_swiglu")
        ring = sp.ring_ranks()
        hidden = [swiglu(rows, g, u, groups=sp.groups, ring_ranks=ring) for g, u in zip(self.gates, self.ups)]
        hidden = hidden[0] if len(hidden) == 1 else torch.cat(hidden, dim=-1)
        return _matmul_scatter(sp, hidden, self.down, m)


def _project_qkv(self, value: Tensor, projection, counts):
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import sequence_to_heads

    sp = self._vidu_sp
    count = counts[dist.get_rank(self.cp_group)] if self.cp_group is not None else counts[0]
    qkv = _gather_matmul(sp, value, projection.weight, projection.f8)[:count]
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
                    setattr(module, name, SPProjection(getattr(module, name).weight, scatter=False,
                                                       fp8=name == "x_qkv" and qkv_fp8()))
            for name in ("x_proj", "a_proj"):
                if getattr(module, name, None) is not None:
                    setattr(module, name, SPProjection(getattr(module, name).weight, scatter=True))
            module._vidu_sp = sp
            module.project_qkv = _project_qkv.__get__(module)
            module.project_output = _project_output.__get__(module)
        elif isinstance(module, RefinerBlock):
            module.x_mlp = SPGatedMLP(module.x_mlp, sp, fp8=mlp_fp8())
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
    return _finish(self, video, selector, count, state.shape)


def _finish(self, video: Tensor, selector, count: int, shape) -> Tensor:
    """The final layer on this rank's rows, gathered back to the window's velocity."""
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import gather_sequence, sequence_counts

    batch, _, frames, height, width = shape
    velocity = _leave(self._vidu_sp, self.final_layer(video, selector), count).transpose(0, 1)
    velocity = gather_sequence(velocity, sequence_counts(frames * height * width, self.cp_group), self.cp_group)
    return velocity.reshape(frames, height, width, batch, -1).permute(3, 4, 0, 1, 2).float()


def _start(self, state: Tensor, audio_ref: Tensor | None, positions):
    """``forward_with_positions`` up to the blocks: this TP rank's video (and audio) rows, its selector."""
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import split_sequence

    sp = self._vidu_sp
    selector = positions[0]
    video = state.permute(2, 3, 4, 0, 1).flatten(0, 2).to(self.dtype)
    video = self.patch_embed(split_sequence(video, self.cp_group).transpose(0, 1))
    count = video.shape[1]
    video = _enter(sp, video)
    if isinstance(selector, Tensor):
        selector = _enter(sp, selector[None])[0]
    audio = None
    if self.task == "avatar":
        audio = audio_ref.permute(2, 0, 1).to(self.dtype)
        audio = _enter(sp, self.a_embed(split_sequence(audio, self.cp_group).transpose(0, 1)))
    return video, audio, selector, count
