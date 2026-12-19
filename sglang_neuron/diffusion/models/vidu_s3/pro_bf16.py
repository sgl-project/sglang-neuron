# SPDX-License-Identifier: Apache-2.0
"""Vidu S3 Pro (MoE) from its BF16 export, on any number of ranks.

SGLang's ``ViduS3MoEBackbone`` (fba287ba) runs the W4A8 export only (CUDA kernels) and its four TP slices on 1, 2 or 4
GPUs. Its sequence-parallel tensor parallelism is device-agnostic, so the plugin keeps it over every rank and swaps the
parameters:

- each ``W4A8Linear`` becomes a BF16 linear holding this rank's band of the four concatenated export slices (column:
  output rows; row: input columns), zero-padded to SGLang's 128-aligned widths;
- the experts are split by expert, not by width: each rank holds ``256 / world`` whole experts (the gathered tokens are
  replicated over the group, so their partial outputs sum in SGLang's reduce-scatter as the width-split partials do).
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import os
import sys
import textwrap
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from sglang_neuron.diffusion.models.vidu_s3 import moe_kernel

_PRO = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.pro"
_MINI = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini"
_EXPORT_SLICES = 4

#: Set around ViduS3MoEBackbone.__init__: (rank, world size, full expert width).
_build: dict = {}


class ProLinear(nn.Module):
    """``W4A8Linear``'s constructor, BF16 ``x @ W.T``; the loader fills ``weight``."""

    def __init__(self, in_features: int, out_features: int, *, bias: bool = False, dtype=None, slices: int = 1):
        super().__init__()
        if bias:
            raise ValueError("Vidu S3 Pro linears have no bias")
        self.in_features, self.out_features, self.slices = in_features, out_features, 1
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight)


class _ExpertWeight(nn.Module):
    def __init__(self, experts: int, rows: int, cols: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(experts, rows, cols, dtype=torch.bfloat16), requires_grad=False)


class LocalExperts(nn.Module):
    """This rank's whole experts, ``[E_local, in, out]`` as in the export."""

    def __init__(self, experts: int, hidden: int, ffn: int, slices: int = 1):
        super().__init__()
        rank, size, width = _build["rank"], _build["size"], _build["expert_hidden"]
        if experts % size:
            raise ValueError(f"{experts} experts do not split over {size} ranks")
        self.local = experts // size
        self.start = rank * self.local
        self.linear_fc1 = _ExpertWeight(self.local, hidden, width)
        self.linear_fc2 = _ExpertWeight(self.local, width, hidden)


def run_experts(self, x: Tensor, weights: Tensor, indices: Tensor) -> Tensor:
    """This rank's experts' share of ``sum_k w_k expert_k(x)``.

    Pro's routing is far from uniform: one expert can take every token of a chunk, and a rank's eight experts more
    than twice the tokens, so a fixed per-expert capacity either drops tokens or saves nothing. On a NeuronCore the
    blockwise kernel (moe_kernel.py) runs each expert on the blocks of its own tokens, in a loop as long as the routing
    needs; on a CPU the same sum runs over the routed rows."""
    experts = self.experts
    if x.device.type == "cpu":
        return _run_experts_sparse(experts, x, weights, indices)
    affinities = torch.stack([(weights * (indices == experts.start + e)).sum(-1) for e in range(experts.local)], 1)
    if os.environ.get("VIDU_PRO_MOE") == "dense":  # debug: every local expert over every token, masked
        out = None
        for e in range(experts.local):
            hidden = F.gelu(torch.matmul(x, experts.linear_fc1.weight[e]))
            value = torch.matmul(hidden, experts.linear_fc2.weight[e]).float() * affinities[:, e:e + 1]
            out = value if out is None else out + value
        return out.to(x.dtype)
    if _tracing:
        # In the collective chain: the kernel exchanges its partial sums between the two cores of the logical core,
        # and run beside a collective in flight it corrupts that collective's rows.
        x = _after_previous(x)
    out = moe_kernel.routed_experts(x, affinities.float(), experts.linear_fc1.weight, experts.linear_fc2.weight)
    if _tracing:
        _chain[:] = [out]
    return out


def _run_experts_sparse(experts, x: Tensor, weights: Tensor, indices: Tensor) -> Tensor:
    """The same sum over only the routed tokens (data-dependent shapes; the host reference)."""
    out = torch.zeros(x.shape, dtype=torch.float32)
    for e in range(experts.local):
        weight = (weights * (indices == experts.start + e)).sum(-1)
        rows = weight.nonzero().flatten()
        if not len(rows):
            continue
        hidden = F.gelu(torch.matmul(x[rows], experts.linear_fc1.weight[e]))
        out.index_add_(0, rows, torch.matmul(hidden, experts.linear_fc2.weight[e]).float() * weight[rows, None])
    return out.to(x.dtype)


def _band(view, shape, axis: int, rank: int, size: int) -> Tensor:
    """Rank's 1/size of the export slices [S, ...] concatenated along ``axis`` (of one slice)."""
    slices, per_slice = shape[0], shape[1 + axis]
    full = slices * per_slice
    if full % size:
        raise ValueError(f"width {full} does not split over {size} ranks")
    width = full // size
    start = rank * width
    pieces = []
    while width:
        s, offset = divmod(start, per_slice)
        take = min(width, per_slice - offset)
        index = [s] + [slice(None)] * (len(shape) - 1)
        index[1 + axis] = slice(offset, offset + take)
        pieces.append(view[tuple(index)])
        start, width = start + take, width - take
    return torch.cat(pieces, dim=axis) if len(pieces) > 1 else pieces[0].contiguous()


def _pad_to(value: Tensor, shape) -> Tensor:
    if tuple(value.shape) == tuple(shape):
        return value
    out = value.new_zeros(shape)
    out[tuple(slice(0, n) for n in value.shape)] = value
    return out


def load_weights(model: nn.Module, path: Path, *, tp_rank: int = 0, tp_size: int = 1, slices: int = 1, **_) -> None:
    from safetensors import safe_open

    layout = {}
    for prefix, module in model.named_modules():
        if isinstance(module, LocalExperts):
            layout[f"{prefix}.linear_fc1.weight"] = ("experts", -1, module)
            layout[f"{prefix}.linear_fc2.weight"] = ("experts", 1, module)
        elif isinstance(module, (ProLinear, nn.Linear)) and getattr(module, "tp_partition", None) is not None:
            layout[f"{prefix}.weight"] = (module.tp_partition, None, module)
    expected = model.state_dict()
    weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
    shards: dict = {}
    for name, filename in weight_map.items():
        shards.setdefault(path.parent / filename, []).append(name)
    state = {}
    for filename, names in shards.items():
        with safe_open(str(filename), framework="pt", device="cpu") as source:
            for name in names:
                if name not in expected:
                    raise ValueError(f"Unexpected weight: {name}")
                target = expected[name]
                view = source.get_slice(name)
                shape = tuple(view.get_shape())
                kind, axis, module = layout.get(name, (None, None, None))
                if kind == "experts":
                    # [S, E, in, out]: whole local experts, the slices concatenated along out (fc1) or in (fc2).
                    picked = view[:, module.start : module.start + module.local]
                    value = torch.cat(picked.unbind(0), dim=axis).contiguous()
                elif kind in ("column", "row"):
                    if len(shape) == target.dim():
                        # Stored whole rather than as export slices.
                        view, shape = source.get_tensor(name)[None], (1, *shape)
                    value = _pad_to(_band(view, shape, 0 if kind == "column" else 1, tp_rank, tp_size), target.shape)
                else:
                    value = source.get_tensor(name)
                if tuple(value.shape) != tuple(target.shape) or value.dtype != target.dtype:
                    raise ValueError(f"{name}: expected {tuple(target.shape)} {target.dtype}, "
                                     f"got {tuple(value.shape)} {value.dtype} (stored {shape})")
                state[name] = value
    missing = set(expected) - set(state)
    if missing:
        raise ValueError(f"Missing weights: {sorted(missing)[:8]}")
    model.load_state_dict(state, strict=True, assign=True)


_TP_CHECK = '''    if tp_size not in (1, 2, 4) or heads % tp_size:
        raise ValueError(
            "Pro runs on one, two or four devices with evenly divided attention heads"
        )
    slices = PRO_EXPORT_TP // tp_size
'''
_TP_CHECK_ANY = '''    if heads % tp_size:
        raise ValueError("Pro needs the attention heads to divide over the ranks")
    slices = 1
'''


def _install_backbone() -> None:
    pro = importlib.import_module(_PRO)
    cls = pro.ViduS3MoEBackbone
    init = cls.__init__
    source = textwrap.dedent(inspect.getsource(init))
    for old, new in ((_TP_CHECK, _TP_CHECK_ANY), ("super().__init__()", "super(ViduS3MoEBackbone, self).__init__()")):
        if source.count(old) != 1:
            raise RuntimeError(f"ViduS3MoEBackbone.__init__: {old.strip()[:60]!r} occurs {source.count(old)} times")
        source = source.replace(old, new)
    namespace: dict = {}
    exec(compile(source, inspect.getsourcefile(init), "exec"), vars(pro), namespace)
    patched = namespace["__init__"]

    def __init__(self, *args, path=None, subfolder=None, tp_group=None, **kwargs):
        config, _ = pro.resolve_checkpoint(path, subfolder)
        _build.update(rank=dist.get_rank(tp_group) if tp_group is not None else 0,
                      size=dist.get_world_size(tp_group) if tp_group is not None else 1,
                      expert_hidden=config["expert_hidden_size"])
        try:
            patched(self, *args, path=path, subfolder=subfolder, tp_group=tp_group, **kwargs)
        finally:
            _build.clear()
        from sglang_neuron.diffusion.models.vidu_s3 import graphs

        # VIDU_PRO_FLASH=0 (debug): the blocks' attention stays on SDPA
        if graphs.installed() and os.environ.get("VIDU_PRO_FLASH", "1") == "1":
            _use_flash(self)

    cls.__init__ = __init__
    pro.W4A8Linear = ProLinear
    pro.GroupedMLP = LocalExperts
    pro.MoE._run_experts = run_experts
    pro.load_weights = load_weights


def _use_flash(model: nn.Module) -> None:
    """Each block's attention as NKI flash, except the replicated-head caption self-attention of the prefill.

    That one call (all heads, caption x caption) is 5% off inside the prefill block graph although the same kernel on the
    same tensors is exact eager and in a standalone graph; it runs once per request, so it stays on SDPA.
    """
    from sglang_neuron.diffusion.models.vidu_s3.flash_attention import FlashLocalAttention

    base = FlashLocalAttention.__mro__[1]

    class _ProFlashAttention(FlashLocalAttention):
        def forward(self, q, k, v, attn_mask=None, *, native_masked_gqa=False):
            if q.shape[2] != self.local_heads and q.shape[1] == k.shape[1]:
                return base.forward(self, q, k, v, attn_mask, native_masked_gqa=native_masked_gqa)
            return super().forward(q, k, v, attn_mask, native_masked_gqa=native_masked_gqa)

    pro = sys.modules[_PRO]
    for module in model.modules():
        if isinstance(module, pro.MoEAttention):
            module.attn.__class__ = _ProFlashAttention
            module.attn.local_heads = module.heads


_LOADER = "sglang.multimodal_gen.runtime.loader.component_loaders.vidu_s3_loader"
_WEIGHTS = "sglang.multimodal_gen.runtime.loader.vidu_s3_weights"
#: The refiner of either variant runs over the TP x Ulysses mesh, as SGLang places Mini's.
_REFINER_GROUPS = """    if variant == "mini":
        group = get_sp_group().device_group"""
_REFINER_GROUPS_ANY = """    if variant == "mini" or component_name == "transformer_2":
        group = get_sp_group().device_group"""


def _mini_bf16_export(root, model_variant) -> Path | None:
    """Mini's own BF16 export (``backbone/bf16``) with ``VIDU_MINI_BACKBONE=bf16``, else None (SGLang's INT8 one)."""
    choice = os.environ.get("VIDU_MINI_BACKBONE", "quantized")
    if choice not in ("quantized", "bf16"):
        raise ValueError(f"VIDU_MINI_BACKBONE must be 'quantized' or 'bf16', got {choice!r}")
    if choice == "quantized" or not model_variant.endswith("-mini"):
        return None
    weights = importlib.import_module(_WEIGHTS)
    directory = Path(root) / weights._partition_folder(Path(root), model_variant) / "backbone" / "bf16"
    if not (directory / "export_manifest.json").is_file():
        raise FileNotFoundError(f"VIDU_MINI_BACKBONE=bf16: no BF16 export at {directory}")
    return directory


def _install_bf16_export() -> None:
    """Resolve and accept the BF16 exports: Pro's when its W4A8 one is absent, Mini's with ``VIDU_MINI_BACKBONE``.

    SGLang only loads the INT8 (Mini) and W4A8 (Pro) exports, and builds Mini with the INT8 GEMM backend; Mini's
    BF16 export (the unquantized backbone, ``gemm_backend: bf16``) needs the backbone built with that backend, which
    ``ViduS3DenseBackbone`` takes but SGLang's loader never passes. The refiner has no BF16 export.
    """
    weights = importlib.import_module(_WEIGHTS)
    validate = weights._validate_export

    def _validate_export(directory, task, kind):
        if kind in ("pro", "mini") and json.loads((Path(directory) / "config.json").read_text()).get(
                "gemm_backend") == "bf16":
            manifest = json.loads((Path(directory) / "export_manifest.json").read_text())
            if manifest.get("kind") != kind or manifest.get("gemm_backend") != "bf16" or manifest.get("task") != task:
                raise ValueError(f"{directory}: expected a BF16 {task} {kind} export")
            for name in weights._export_shards(Path(directory), manifest):
                if not (Path(directory) / name).is_file():
                    raise FileNotFoundError(Path(directory) / name)
            return
        validate(directory, task, kind)

    weights._validate_export = _validate_export
    checkpoint = weights.ViduS3Checkpoint
    from_snapshot = checkpoint.from_snapshot.__func__

    def _from_snapshot(cls, root, model_variant, *, backbone=None, refiner=None):
        if backbone is None and model_variant.endswith("-pro"):
            folder = weights._partition_folder(Path(root), model_variant) / "backbone"
            if not (Path(root) / folder / "quantized").is_dir():
                backbone = Path(root) / folder / "bf16"
        if backbone is None:
            backbone = _mini_bf16_export(root, model_variant)
        return from_snapshot(cls, root, model_variant, backbone=backbone, refiner=refiner)

    checkpoint.from_snapshot = classmethod(_from_snapshot)

    mini = importlib.import_module(_MINI)
    init = mini.ViduS3DenseBackbone.__init__

    @functools.wraps(init)
    def __init__(self, *args, gemm_backend=None, path=None, **kwargs):
        if gemm_backend is None and path is not None:
            # The export's own backend; an INT8 export says "int8", SGLang's default.
            gemm_backend = json.loads((Path(path) / "config.json").read_text()).get("gemm_backend")
        init(self, *args, gemm_backend=gemm_backend, path=path, **kwargs)
        if (os.environ.get("VIDU_MINI_REUSE_SOURCE_KV") == "1" and kwargs.get("reuse_editing_source_kv")
                and self.task == "editing" and len(self.timesteps) > 2):
            # SGLang keeps the Editing source frames' per-layer K/V across a window's steps only with the INT8
            # backend; those frames attend to themselves at t=0 whatever the weights, so BF16 can keep them too.
            self.reuse_editing_source_kv = True

    mini.ViduS3DenseBackbone.__init__ = __init__


def _install_refiner_groups() -> None:
    loader = importlib.import_module(_LOADER)
    cls = loader.ViduS3TransformerLoader
    source = textwrap.dedent(inspect.getsource(cls._build))
    if source.count(_REFINER_GROUPS) != 1:
        raise RuntimeError("ViduS3TransformerLoader._build: the Mini group selection moved")
    namespace: dict = {}
    exec(compile(source.replace(_REFINER_GROUPS, _REFINER_GROUPS_ANY), inspect.getsourcefile(cls._build), "exec"),
         vars(loader), namespace)
    cls._build = namespace["_build"]


def install() -> None:
    _install_backbone()
    _install_bf16_export()
    moe_kernel.install()
    _install_refiner_groups()
    pro = sys.modules[_PRO]
    from sglang_neuron.diffusion.models.vidu_s3 import sequence_exchange

    pro.heads_to_sequence = sequence_exchange.heads_to_sequence


#: Set while a Pro block graph is traced.
_tracing: list[bool] = []


# Inside the Pro block graphs every rank holds ``width = ceil(tokens / ranks)`` rows of each sequence-parallel stream,
# its own tokens first and zeros after, so all ranks trace one graph. Rank-dependent shapes made the ranks' graphs
# differ, and neuronx-cc then lowered their world collectives with different parameters (a replica-group signature or
# ``sema_shift_offset`` mismatch at load). The padding never meets a real token: the gathers drop it.


def _width(total: int, group) -> int:
    return -(-total // dist.get_world_size(group))


def _pad(value: Tensor | None, total: int, group) -> Tensor | None:
    if value is None or group is None:
        return value
    missing = _width(total, group) - value.shape[0]
    return value if missing == 0 else torch.cat([value, value.new_zeros((missing, *value.shape[1:]))])


def _unpad(value: Tensor | None, total: int, group) -> Tensor | None:
    if value is None or group is None:
        return value
    return value[: sequence_counts(total, group)[dist.get_rank(group)]]


def sequence_counts(total: int, group) -> tuple[int, ...]:
    size = dist.get_world_size(group) if group is not None else 1
    return tuple((total + size - 1 - rank) // size for rank in range(size))


def gather_sequence(value: Tensor, counts, group) -> Tensor:
    """``layers.gather_sequence`` from ``width`` padded rows per rank (or a rank's own tokens, padded here)."""
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    if value.shape[0] < width:  # outside the block graphs a rank holds just its own tokens
        value = torch.cat([value, value.new_zeros((width - value.shape[0], *value.shape[1:]))])
    gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
    _all_gather(gathered, value.contiguous(), group=group)
    if min(counts) == width:
        return gathered
    return torch.cat([gathered[rank * width : rank * width + count] for rank, count in enumerate(counts)])


def reduce_scatter_sequence(value: Tensor, counts, group) -> Tensor:
    """``layers.reduce_scatter_sequence`` to ``width`` padded rows per rank."""
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    output = value.new_empty((width, *value.shape[1:]))
    if min(counts) == width:
        _reduce_scatter(output, value.contiguous(), group=group)
        return output
    # Out of place: zero rows concatenated after each rank's rows. The in-place form (rows assigned into a zero
    # buffer, padded[rank, :count] = ...) is compiled wrong by neuronx-cc in the Pro block graph next to the MoE
    # kernel: every call's output looks right, yet Avatar Pro drifts to 14-16 dB of its eager run from the second
    # chunk on (visible artifacts); this form gives 24.5 dB, as the dense expert loop does.
    parts = torch.split(value, list(counts))
    padded = torch.cat([torch.cat([part, part.new_zeros((width - len(part), *part.shape[1:]))]) for part in parts])
    _reduce_scatter(output, padded.contiguous(), group=group)
    return output


def heads_to_sequence(value: Tensor, counts, group) -> Tensor:
    """[all tokens, local heads, ...] -> [width padded tokens, all heads, ...]."""
    if group is None:
        return value
    size, width = len(counts), max(counts)
    if sum(counts) == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    if min(counts) == width:
        send = value.reshape(size, width, *value.shape[1:])
    else:
        parts = torch.split(value, list(counts))
        send = torch.stack([torch.cat([part, part.new_zeros((width - len(part), *part.shape[1:]))]) for part in parts])
    flat = send.reshape(size, -1).contiguous()
    received = torch.empty_like(flat)
    _all_to_all(received, flat, group=group)
    return received.reshape(send.shape).movedim(0, 1).flatten(1, 2).contiguous()


def _paired_mlp(mlp, x: Tensor, source: Tensor, counts):
    """The Editing step's MLP over target and source tokens; each stream ``width`` padded rows."""
    if mlp.tp_group is None:
        out = mlp(torch.cat((x, source)), None)
        return out.split((len(x), len(source)))
    tokens = torch.cat((gather_sequence(x, counts, mlp.tp_group), gather_sequence(source, counts, mlp.tp_group)))
    if isinstance(mlp, sys.modules[_PRO].MoE):
        weights, indices = mlp.router(tokens)
        partial = mlp._run_experts(tokens, weights, indices)
    else:
        partial = mlp.linear_fc2(F.gelu(mlp.linear_fc1(tokens)))
    x_part, s_part = partial.split(sum(counts))
    return (reduce_scatter_sequence(x_part, counts, mlp.tp_group),
            reduce_scatter_sequence(s_part, counts, mlp.tp_group))


_PAIRED_MLP = """        paired_counts = tuple(2 * count for count in counts)
        x_out, s_out = self.x_mlp(torch.cat((x_in, s_in)), paired_counts).split(
            (len(video), len(source))
        )
"""
_PAIRED_MLP_PADDED = """        x_out, s_out = _paired_mlp(self.x_mlp, x_in, s_in, counts)
"""


_chain: list[Tensor] = []


def _after_previous(value: Tensor) -> Tensor:
    """``value`` made to depend on the previous collective's result in the Pro block graph being traced."""
    if not _chain:
        return value
    return value + 0 * _chain[0].reshape(-1)[0].to(value.dtype)


def _chained(collective):
    """``collective(output, value, ...)`` with ``value`` after the previous collective, its output the next one's anchor."""

    def call(output, value, *args, **kwargs):
        if not _tracing:
            return collective(output, value, *args, **kwargs)
        work = collective(output, _after_previous(value), *args, **kwargs)
        _chain[:] = [output]
        return work

    return call


def _chained_all_reduce(value, *args, **kwargs):
    if _tracing and _chain:
        value.add_(0 * _chain[0].reshape(-1)[0].to(value.dtype))
    work = dist.all_reduce(value, *args, **kwargs)
    if _tracing:
        _chain[:] = [value]
    return work


def _chained_exchange(exchange):
    """A ``(value, counts, group) -> Tensor`` exchange in the same chain."""

    def call(value, *args, **kwargs):
        if not _tracing:
            return exchange(value, *args, **kwargs)
        out = exchange(_after_previous(value), *args, **kwargs)
        _chain[:] = [out]
        return out

    return call


def _install_collective_chain(pro) -> None:
    """Order a Pro block graph's collectives as traced, the same on every rank.

    neuronx-cc may schedule independent collectives in different orders on different ranks; each collective's input is
    tied to the previous collective's result, so the data dependencies fix one order. Only the Pro module's collectives
    are rebound.
    """
    pro_dist = types.ModuleType("torch.distributed")
    pro_dist.__dict__.update(vars(dist))
    pro_dist.all_reduce = _chained_all_reduce
    pro.dist = pro_dist
    pro.gather_heads = _chained_exchange(pro.gather_heads)


_all_gather = _chained(lambda output, value, **kwargs: dist.all_gather_into_tensor(output, value, **kwargs))
_reduce_scatter = _chained(lambda output, value, **kwargs: dist.reduce_scatter_tensor(output, value, **kwargs))
_all_to_all = _chained(lambda output, value, **kwargs: dist.all_to_all_single(output, value, **kwargs))


def _padded_avatar(graph, block, video, audio, refs, caption, step, pos, history, **kwargs):
    group = block.tp_group
    totals = (pos.video.cos.shape[0], pos.audio.cos.shape[0], sum(pos.reference_sizes), pos.caption_tokens)
    padded = [_pad(value, total, group) for value, total in zip((video, audio, refs, caption), totals)]
    *streams, current = graph(block, *padded, step, pos, history, **kwargs)
    if _KEEP_PADDED:
        return (*streams, current)
    return (*(_unpad(value, total, group) for value, total in zip(streams, totals)), current)


#: VIDU_PRO_KEEP_PADDED (default on): the Avatar blocks hand on their streams at the padded width, so the next block's
#: pad is a no-op instead of eager cat / zeros / slice dispatches per stream per block on every rank with a short share.
#: Past the last block only the video stream is read, by the row-wise final layer and ``gather_sequence``, which takes
#: padded rows and drops the padding.
_KEEP_PADDED = os.environ.get("VIDU_PRO_KEEP_PADDED", "1") == "1"


def _padded_editing(graph, block, video, source, step, conditions, pos, history, cache_sink, **kwargs):
    group, total = block.tp_group, pos.video.cos.shape[0]
    video, source, current = graph(block, _pad(video, total, group), _pad(source, total, group), step, conditions,
                                   pos, history, cache_sink, **kwargs)
    return _unpad(video, total, group), _unpad(source, total, group), current


def _block_graph(method, padded=None):
    """``method`` as one graph per shape shared by the blocks, with ``padded`` adapting its local streams."""
    from sglang_neuron.diffusion.models.vidu_s3 import graphs

    def traced(self, *args, **kwargs):
        _tracing[:] = [True]
        _chain.clear()
        try:
            return method(self, *args, **kwargs)
        finally:
            _tracing.clear()
            _chain.clear()

    # VIDU_PRO_ISOLATE=file[:line],... (debug): the ops traced from these sources as graphs of their own between the
    # block's other parts, which the compile_backend debug switches can then run op by op or check, to bisect a
    # block graph that compiles wrong
    isolate = os.environ.get("VIDU_PRO_ISOLATE")
    isolate = tuple(isolate.split(",")) if isolate else None
    graph = graphs._shared_block_graph(traced, isolate=isolate)
    if padded is None:
        return graph
    return lambda self, *args, **kwargs: padded(graph, self, *args, **kwargs)


def install_graphs() -> None:
    """Each Pro block's editing / avatar step and editing prefill as one graph per shape, shared by the blocks."""
    pro = sys.modules[_PRO]
    pro.gather_sequence = gather_sequence
    pro.reduce_scatter_sequence = reduce_scatter_sequence
    pro.heads_to_sequence = heads_to_sequence
    pro._paired_mlp = _paired_mlp
    _install_collective_chain(pro)
    editing = pro.MoEBlock.editing
    source = textwrap.dedent(inspect.getsource(editing))
    if source.count(_PAIRED_MLP) != 1:
        raise RuntimeError("MoEBlock.editing: the paired target/source MLP call moved")
    namespace: dict = {}
    exec(compile(source.replace(_PAIRED_MLP, _PAIRED_MLP_PADDED), inspect.getsourcefile(editing), "exec"), vars(pro),
         namespace)
    pro.MoEBlock.prefill_editing = _block_graph(pro.MoEBlock.prefill_editing)
    pro.MoEBlock.editing = _block_graph(namespace["editing"], _padded_editing)
    pro.MoEBlock.avatar = _block_graph(pro.MoEBlock.avatar, _padded_avatar)
