# SPDX-License-Identifier: Apache-2.0
"""The FLUX.3 video VAE encoder on Neuron: SGLang's module, compiled as one graph, with its neighborhood attention in an
NKI kernel (``kernels/flux3_action``) where the kernel takes the grid, else as tiled dense blocks."""

from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang_neuron.diffusion.kernels.flux3_action import na_tiling
from sglang_neuron.diffusion.kernels.kernel_choice import record_kernel_choice

KERNEL = 5
TILES = {(136, 184): (2, 46), (68, 92): (4, 23), (34, 46): (2, 46), (17, 23): (17, 23), (88, 184): (2, 46),
         (44, 92): (4, 23)}
PATCH = 4
SPLIT_STAGES = 2  # VAE stages whose canvas rows split over the two chips of a CP pair
DROID_CAMERA_HW = (360, 640)
KERNEL_TILE = (4, 23)  # query rows and columns of one tile of the neighborhood-attention kernel
CHAIN_MIN_DIM = 512  # narrowest Swin block that runs as the kernel chain
NA_GATE = "flux3_vae_neighborhood_attention"
CHAIN_GATE = "flux3_vae_block_chain"
COMPILER_ARGS = (
    "--model-type=unet-inference",
    "--auto-cast=none",
    "--internal-max-instruction-limit=15000000",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
    "--internal-hlo2tensorizer-options=--hierarchy-splitter=false --layers-per-module=0",
)

_BIAS: dict[tuple[int, int, int], torch.Tensor] = {}
_NA_MASKS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, tuple]] = {}


def _block_starts(n: int, tile: int, kernel: int) -> tuple[list[int], int]:
    """First index of the key block of every query tile on one axis, and the block length."""
    span = min(tile + kernel - 1, n)
    return [min(max(t * tile - kernel // 2, 0), n - span) for t in range(n // tile)], span


def neighborhood_bias(height: int, width: int, tile: tuple[int, int], kernel: int = KERNEL) -> torch.Tensor:
    """Additive fp32 mask ``[H/th, W/tw, th*tw, bh*bw]``: 0 where a key is in the query's window."""

    def axis(n: int, t: int) -> torch.Tensor:
        starts, span = _block_starts(n, t, kernel)
        query = torch.arange(n).reshape(n // t, t, 1)
        key = (torch.tensor(starts)[:, None] + torch.arange(span))[:, None, :]
        lo = (query - kernel // 2).clamp(0, n - kernel)
        return (key >= lo) & (key < lo + kernel)

    rows, cols = axis(height, tile[0]), axis(width, tile[1])
    allowed = rows[:, None, :, None, :, None] & cols[None, :, None, :, None, :]
    allowed = allowed.reshape(rows.shape[0], cols.shape[0], tile[0] * tile[1], -1)
    return torch.zeros(allowed.shape, dtype=torch.float32).masked_fill(~allowed, torch.finfo(torch.float32).min)


def prepare(device: torch.device, kernel: int = KERNEL, *, vae: nn.Module | None = None,
            canvas_hw: tuple[int, int] | None = None) -> None:
    """Put the masks of the DROID canvas grids on ``device``, so a compiled graph reads them as constants: the tiled
    attention's additive masks, and the NKI kernel's bf16 window masks of each grid that the kernel tiles. Given the
    loaded ``vae`` (after ``tensor_parallel``, ``row_split`` and its move to ``device``) and its ``canvas_hw``, also put
    every attention's RoPE tables of its grids on ``device`` (:func:`_prepare_rope`)."""
    for (height, width), tile in TILES.items():
        _BIAS[(height, width, kernel)] = neighborhood_bias(height, width, tile, kernel).to(device)
        if kernel == na_tiling.KERNEL and na_tiling.na_supported(height, width, KERNEL_TILE[1]):
            mask_a, mask_b, tile_class = na_tiling.na_masks(height, width, *KERNEL_TILE)
            _NA_MASKS[(height, width)] = (mask_a.to(device), mask_b.to(device), tile_class)
    if vae is not None and canvas_hw is not None:
        _prepare_rope(vae, canvas_hw, device)


def _key_blocks(x: torch.Tensor, tile: tuple[int, int], kernel: int) -> torch.Tensor:
    """``[B, H, W, N, D]`` -> ``[B, H/th, W/tw, N, bh*bw, D]``: the keys around every query tile."""
    b, h, w, n, d = x.shape
    rows, bh = _block_starts(h, tile[0], kernel)
    cols, bw = _block_starts(w, tile[1], kernel)
    x = torch.stack([x[:, r : r + bh] for r in rows], dim=1)
    x = torch.stack([x[:, :, :, c : c + bw] for c in cols], dim=2)
    return x.permute(0, 1, 2, 5, 3, 4, 6).reshape(b, len(rows), len(cols), n, bh * bw, d)


def neighborhood_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, kernel_size: list[int],
                           is_causal: list[bool] | None = None) -> torch.Tensor:
    """NATTEN ``na2d`` (stride 1, no dilation; NATTEN has no Neuron build) over
    ``(B, H, W, heads, head_dim)``. The VAE's q and k are RMS-normalized without affine and then rotated, so every
    scaled logit is at most sqrt(head_dim) and ``exp`` needs no row max.

    Args:
        q: Queries; ``k`` and ``v`` have the same shape.
        kernel_size: The window, equal on both axes.
        is_causal: Must be unset or all False.
    """
    if q.ndim != 5 or len(set(kernel_size)) != 1 or any(is_causal or ()):
        raise NotImplementedError(f"Neuron neighborhood attention is 2-D, square and non-causal; got {tuple(q.shape)}, "
                                  f"kernel {kernel_size}, causal {is_causal}")
    kernel = kernel_size[0]
    b, h, w, n, d = q.shape
    th, tw = tile = TILES.get((h, w), (h, w))
    bias = _BIAS.get((h, w, kernel))
    if bias is None:
        bias = neighborhood_bias(h, w, tile, kernel).to(q.device)
    qt = (q * d**-0.5).reshape(b, h // th, th, w // tw, tw, n, d).permute(0, 1, 3, 5, 2, 4, 6)
    qt = qt.reshape(b, h // th, w // tw, n, th * tw, d)
    keys = _key_blocks(k, tile, kernel).float().transpose(-1, -2)
    weights = torch.exp(torch.matmul(qt.float(), keys) + bias[:, :, None])
    out = torch.matmul(weights, _key_blocks(v, tile, kernel).float())
    out = out / weights.sum(dim=-1, keepdim=True)
    out = out.to(q.dtype).reshape(b, h // th, w // tw, n, th, tw, d)
    return out.permute(0, 1, 4, 2, 5, 3, 6).reshape(b, h, w, n, d)


def _na_fallback(x: torch.Tensor, window: list[int]) -> tuple[str, bool] | None:
    """``(reason, by_design)`` when the NKI kernel cannot run the neighborhood attention of ``x`` ``[B, 1, H, W, C]``
    with a ``window``, else None. The kernel takes one bf16 image on a grid that :func:`prepare` gave kernel masks, with
    a ``na_tiling.KERNEL``-square window; the other cases are shape limits of the kernel, so they are by design."""
    from sglang_neuron.diffusion.kernels.kernel_choice import device_reason
    from sglang_neuron.diffusion.vn.utils import neuron_utils

    if not neuron_utils.can_run_kernel(x):
        return device_reason(x), False
    b, _, h, w, _ = x.shape
    if b != 1:
        return "batch > 1", True
    if x.dtype != torch.bfloat16:
        return f"{x.dtype} activations; the kernel takes bf16", True
    if list(window) != [na_tiling.KERNEL] * 2:
        return f"window {list(window)}; the kernel takes {na_tiling.KERNEL}x{na_tiling.KERNEL}", True
    if (h, w) not in _NA_MASKS:
        return f"no kernel masks for the {h}x{w} grid (not tiled by {KERNEL_TILE[1]} columns)", True
    return None


def _na_kernel(qkv: torch.Tensor, height: int, width: int, heads: int) -> torch.Tensor:
    """:func:`neighborhood_attention` of ``[H*W, 3*heads*64]`` q | k | v rows (q and k RMS-normalized and rotated) ->
    ``[H*W, heads*64]``, in the NKI kernel with fp32 scores, exp, PV and sums."""
    from sglang_neuron.backend.stack import wrap_nki
    from sglang_neuron.diffusion.kernels.flux3_action.neighborhood_attention import na2d_kernel
    from sglang_neuron.nki import logical_cores

    mask_a, mask_b, tile_class = _NA_MASKS[(height, width)]
    return wrap_nki(na2d_kernel)[logical_cores()](qkv.contiguous(), mask_a, mask_b, height=height, width=width,
                                                  heads=heads, tile_rows=KERNEL_TILE[0], tile_cols=KERNEL_TILE[1],
                                                  tile_class=tile_class)


class RowParallelLinear(nn.Module):
    """``linear`` over this rank's input ``columns``, summed over the TP group (one all-reduce), then its bias."""

    def __init__(self, linear: nn.Linear, columns: slice):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.data[:, columns].contiguous(), requires_grad=False)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.data.clone(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from sglang.multimodal_gen.runtime.distributed import get_tp_group

        from sglang_neuron.parallel import collectives

        out = collectives.all_reduce(get_tp_group(), F.linear(x, self.weight))
        return out if self.bias is None else out + self.bias


def _rope_compute(inv_freq: torch.Tensor, t: int, h: int, w: int, row_offset: int, dtype: torch.dtype,
                  device: torch.device):
    """``RotaryPositionEmbedding3D.cos_sin`` of ``inv_freq`` on a grid whose rows start at ``row_offset``, without its
    memo."""
    grids = torch.meshgrid(torch.arange(t, device=device, dtype=torch.float32),
                           torch.arange(h, device=device, dtype=torch.float32) + row_offset,
                           torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    pos = torch.stack(grids + (torch.zeros_like(grids[0]),), dim=-1)
    freqs = torch.einsum("...a,af->...af", pos, inv_freq.float()).reshape(1, t, h, w, 1, -1)
    freqs = torch.cat([freqs, freqs], dim=-1)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def _rope_tables(rope, t: int, h: int, w: int, row_offset: int, dtype: torch.dtype, device: torch.device):
    """The ``(cos, sin)`` tables of ``rope`` on the grid: the ones :func:`_prepare_rope` put on the device, else
    :func:`_rope_compute` in the graph, which computes the cos and sin on every call (``inv_freq`` is a graph
    input)."""
    tables = getattr(rope, "neuron_tables", {}).get((t, h, w, row_offset, dtype))
    if tables is not None:
        return tables
    return _rope_compute(rope.inv_freq, t, h, w, row_offset, dtype, device)


def _local_attention_forward(self, x: torch.Tensor) -> torch.Tensor:
    """``Natten3D.forward`` of one frame on this rank's heads and on rows starting at the module's ``row_offset``:
    SGLang's qkv, QK norm and RoPE, then the NKI kernel where :func:`_na_fallback` passes, else
    ``neighborhood_attention``; the output keeps the local channel count."""
    b, t, h, w, _ = x.shape
    if t != 1:
        raise NotImplementedError(f"the Neuron VAE encodes one frame at a time, got {t}")
    q, k, v = self.qkv(x).reshape(b, t, h, w, 3, self.num_heads, self.head_dim).unbind(4)
    q, k = self.q_norm(q), self.k_norm(k)
    cos, sin = _rope_tables(self.rope, t, h, w, getattr(self, "row_offset", 0), q.dtype, q.device)
    q, k = (z * cos + self.rope._rotate_half(z) * sin for z in (q, k))
    fallback = _na_fallback(x, self.window_size[1:])
    if fallback is None:
        record_kernel_choice(NA_GATE, True, "eligible")
        out = _na_kernel(torch.stack([q, k, v], dim=4).reshape(h * w, -1), h, w, self.num_heads)
    else:
        record_kernel_choice(NA_GATE, False, fallback[0], by_design=fallback[1])
        out = neighborhood_attention(q[:, 0], k[:, 0], v[:, 0], kernel_size=self.window_size[1:])
    return self.proj(out.reshape(b, t, h, w, -1))


def _pad_rows(rows: torch.Tensor) -> torch.Tensor:
    """``rows`` ``[T, C]`` zero-padded to a multiple of the LNC cores, over which the fused MLP kernel shards them."""
    from sglang_neuron.nki import logical_cores

    pad = -rows.shape[0] % logical_cores()
    return F.pad(rows, (0, 0, 0, pad)) if pad else rows


def _chain_refusal(block, x: torch.Tensor) -> tuple[str, bool] | None:
    """``(reason, by_design)`` when the Swin ``block`` on ``x`` ``[B, 1, H, W, C]`` cannot run as the kernel chain, else
    None. The chain needs the attention kernel (:func:`_na_fallback`), at least ``CHAIN_MIN_DIM`` channels, and shapes
    that nkilib's ``qkv_proj``, ``o_proj`` and fused MLP take; each other case is a shape limit, so it is by design."""
    fallback = _na_fallback(x, block.attn.window_size[1:])
    if fallback is not None:
        return fallback
    c = x.shape[-1]
    if c < CHAIN_MIN_DIM:
        return f"{c} channels, below the chain's {CHAIN_MIN_DIM}", True
    from nkilib.core.utils.common_types import NormType, QKVOutputLayout

    from sglang_neuron.diffusion.vn.functional import mlp as vn_mlp
    from sglang_neuron.diffusion.vn.functional.attention import o_proj, qkv

    attn = block.attn
    refusal = qkv._qkv_kernel_refusal(hidden=x.reshape(1, -1, c), qkv_weights=attn.qkv_t, mlp_prev=None,
                                      attn_prev=None, d_head=attn.head_dim, output_layout=QKVOutputLayout.BSD,
                                      norm_type=NormType.LAYER_NORM, norm_b=block.norm1.bias, fused_rope=True)
    if refusal is not None:
        return f"qkv_proj: {refusal}", True
    if attn.num_heads > o_proj.MAX_VALIDATED_N_SIZE:
        return f"o_proj: {attn.num_heads} heads per rank, above its {o_proj.MAX_VALIDATED_N_SIZE}", True
    rows = _pad_rows(x.reshape(-1, c))
    if not vn_mlp._can_use_kernel(rows, block.mlp.gate_t, fused=True):
        return f"MLP: {rows.shape[0]} rows of a {block.mlp.gate_t.shape[1]}-wide GLU", True
    return None


def _chain(block, x: torch.Tensor) -> torch.Tensor:
    """The Swin ``block`` on ``x`` ``[1, 1, H, W, C]`` as one kernel chain: ``norm1``, the qkv projection, the QK
    RMSNorm and the rotate-half RoPE in nkilib's ``qkv_proj``, the NKI attention kernel on its rows, nkilib's ``o_proj``
    on the kernel's token-major output and the TP all-reduce, then the residual add, ``norm2`` and the GLU in one MLP
    kernel and its all-reduce. Only the last residual add runs in XLA."""
    from nkilib.core.utils.common_types import NormType, OProjAttentionLayout
    from sglang.multimodal_gen.runtime.distributed import get_tp_group

    import sglang_neuron.diffusion.vn.functional as NF
    from sglang_neuron.diffusion.vn.functional import mlp as vn_mlp
    from sglang_neuron.diffusion.vn.functional.attention.o_proj import o_proj
    from sglang_neuron.parallel import collectives

    attn, mlp = block.attn, block.mlp
    _, t, h, w, c = x.shape
    rows = h * w
    cos, sin = _rope_tables(attn.rope, t, h, w, getattr(attn, "row_offset", 0), x.dtype, x.device)
    qkv = NF.qkv_proj(x.reshape(1, rows, c), attn.qkv_t, norm_weights=block.norm1.weight[None],
                      norm_b=block.norm1.bias[None], eps=block.norm1.eps, norm_type=NormType.LAYER_NORM,
                      bias=attn.qkv_b, d_head=attn.head_dim, cos_cache=cos.reshape(1, rows, -1),
                      sin_cache=sin.reshape(1, rows, -1), num_q_heads=attn.num_heads, num_kv_heads=attn.num_heads,
                      qk_norm_pre_rope_q_norm=NormType.RMS_NORM, qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
                      qk_norm_pre_rope_eps=attn.q_norm.eps, qk_norm_pre_rope_q_gamma=attn.unit_gamma,
                      qk_norm_pre_rope_k_gamma=attn.unit_gamma)
    record_kernel_choice(NA_GATE, True, "eligible")
    out = _na_kernel(qkv[0], h, w, attn.num_heads)
    out = o_proj(out.reshape(1, rows, attn.num_heads, attn.head_dim), attn.proj_t, attn.proj_b,
                 attention_layout=OProjAttentionLayout.BSNd)
    out = collectives.all_reduce(get_tp_group(), out)
    out, summed = vn_mlp.mlp(_pad_rows(out[0]), mlp.gate_t, mlp.up_t, mlp.down_t, norm_type=NormType.LAYER_NORM,
                             norm_w=block.norm2.weight[None], norm_b=block.norm2.bias[None], eps=block.norm2.eps,
                             fused_add=_pad_rows(x.reshape(rows, c)), store_fused_add=True)
    out = collectives.all_reduce(get_tp_group(), out[:rows])
    return (summed[:rows] + out).reshape(x.shape)


def _block_forward(self, x: torch.Tensor) -> torch.Tensor:
    """``SwinTransformerBlock.forward`` of one frame: :func:`_chain` where :func:`_chain_refusal` passes, else SGLang's
    block."""
    if x.shape[1] != 1:
        raise NotImplementedError(f"the Neuron VAE encodes one frame at a time, got {x.shape[1]}")
    refusal = _chain_refusal(self, x)
    if refusal is not None:
        record_kernel_choice(CHAIN_GATE, False, refusal[0], by_design=refusal[1])
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))
    record_kernel_choice(CHAIN_GATE, True, "eligible")
    return _chain(self, x)


def _prepare_chain(block, rank: int) -> None:
    """The kernel chain's weights of this rank's heads and MLP channels, as non-persistent buffers: for ``qkv_proj``
    the ``[C, 3*heads*64]`` qkv weight, ``[1, 3*heads*64]`` bias and a unit ``[1, 64]`` QK-norm gamma; for ``o_proj``
    the ``[heads*64, C]`` proj weight and its ``[1, C]`` bias, on TP rank 0 only so the all-reduce adds it once; and
    the MLP kernel's ``[C, I]`` gate and up and ``[I, C]`` down weights."""
    attn, mlp = block.attn, block.mlp
    attn.register_buffer("qkv_t", attn.qkv.weight.data.t().contiguous(), persistent=False)
    attn.register_buffer("qkv_b", attn.qkv.bias.data[None].clone(), persistent=False)
    attn.register_buffer("unit_gamma", torch.ones(1, attn.head_dim, dtype=attn.qkv.weight.dtype), persistent=False)
    attn.register_buffer("proj_t", attn.proj.weight.data.t().contiguous(), persistent=False)
    bias = attn.proj.bias.data[None].clone()
    attn.register_buffer("proj_b", bias if rank == 0 else torch.zeros_like(bias), persistent=False)
    gate, up = mlp.gate_up_proj.weight.data.chunk(2)
    mlp.register_buffer("gate_t", gate.t().contiguous(), persistent=False)
    mlp.register_buffer("up_t", up.t().contiguous(), persistent=False)
    mlp.register_buffer("down_t", mlp.down_proj.weight.data.t().contiguous(), persistent=False)


def _split_attention(module, rank: int, size: int) -> None:
    heads = module.num_heads // size
    local = slice(rank * heads * module.head_dim, (rank + 1) * heads * module.head_dim)
    dim = module.num_heads * module.head_dim
    qkv = nn.Linear(dim, 3 * heads * module.head_dim, dtype=module.qkv.weight.dtype)
    qkv.weight = nn.Parameter(module.qkv.weight.data.view(3, dim, -1)[:, local].reshape(-1, dim).contiguous(),
                              requires_grad=False)
    qkv.bias = nn.Parameter(module.qkv.bias.data.view(3, dim)[:, local].reshape(-1).contiguous(), requires_grad=False)
    module.qkv = qkv
    module.proj = RowParallelLinear(module.proj, local)
    module.num_heads = heads


def _split_mlp(module, rank: int, size: int) -> None:
    hidden = module.down_proj.in_features
    local = slice(rank * hidden // size, (rank + 1) * hidden // size)
    weight = module.gate_up_proj.weight.data.view(2, hidden, -1)[:, local].reshape(-1, module.gate_up_proj.in_features)
    gate_up = nn.Linear(module.gate_up_proj.in_features, weight.shape[0], bias=False, dtype=weight.dtype)
    gate_up.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
    module.gate_up_proj = gate_up
    module.down_proj = RowParallelLinear(module.down_proj, local)


def tensor_parallel(vae: nn.Module, rank: int, size: int) -> None:
    """Split every Swin block of SGLang's VAE over the TP group: this rank's attention heads and MLP channels, the
    output projections summed with one all-reduce each. The TP group is one chip's cores, so the collectives stay on
    the chip. Each block's forward becomes :func:`_block_forward`, and a block of at least ``CHAIN_MIN_DIM`` channels
    gets the kernel chain's weights (:func:`_prepare_chain`).

    Raises:
        ValueError: ``size`` does not divide every block's head count and MLP width.
        NotImplementedError: a block has no QK RMSNorm; both attention paths skip the softmax row max, which the
            norm's bound on the logits makes exact.
    """
    from sglang.multimodal_gen.runtime.models.vaes.flux3_video_vae import GLUMLP, Natten3D, SwinTransformerBlock

    attentions = [m for m in vae.modules() if isinstance(m, Natten3D)]
    if not all(m.qk_norm for m in attentions):
        raise NotImplementedError("the Neuron VAE's neighborhood attention needs the QK RMSNorm (qk_norm=True)")
    heads = {m.num_heads for m in attentions}
    widths = {m.down_proj.in_features for m in vae.modules() if isinstance(m, GLUMLP)}
    if any(n % size for n in heads | widths):
        raise ValueError(f"the VAE's tensor-parallel size {size} must divide its attention head counts {sorted(heads)} "
                         f"and MLP widths {sorted(widths)}")
    for module in list(vae.modules()):
        if isinstance(module, Natten3D):
            if size > 1:
                _split_attention(module, rank, size)
            module.forward = types.MethodType(_local_attention_forward, module)
        elif isinstance(module, GLUMLP) and size > 1:
            _split_mlp(module, rank, size)
    for module in vae.modules():
        if isinstance(module, SwinTransformerBlock):
            module.forward = types.MethodType(_block_forward, module)
            if module.attn.qkv.in_features >= CHAIN_MIN_DIM:
                _prepare_chain(module, rank)


def split_rows(height: int, depths: tuple[int, ...]) -> int:
    """Canvas rows each chip of a CP pair encodes through the first ``SPLIT_STAGES`` stages: half the canvas plus the
    window halo, rounded up to 32; ``height`` when that saves nothing."""
    halo = sum(depths[s] * (KERNEL // 2) * (PATCH << s) for s in range(SPLIT_STAGES))
    return min(-(-(height // 2 + halo) // 32) * 32, height)


def _prepare_rope(vae: nn.Module, canvas_hw: tuple[int, int], device: torch.device) -> None:
    """Each attention's ``(cos, sin)`` tables, computed once on the host from its own ``inv_freq`` and put on
    ``device`` as the module's ``rope.neuron_tables``, keyed as :func:`_rope_tables` reads them: its stage's whole
    grid at row offset 0, and in the first ``SPLIT_STAGES`` stages after :func:`row_split` also its CP row band at
    the module's ``row_offset``."""
    from sglang.multimodal_gen.runtime.models.vaes.flux3_video_vae import Natten3D

    features = vae.model.encoder.features
    merges = _merges(vae)
    band = split_rows(canvas_hw[0], tuple(len(features[i - 1]) for i in merges)) // PATCH
    height, width = canvas_hw[0] // PATCH, canvas_hw[1] // PATCH
    stage = 0
    for i, module in enumerate(features):
        for natten in (m for m in module.modules() if isinstance(m, Natten3D)):
            grids = {(height >> stage, 0)}
            if hasattr(natten, "row_offset"):
                grids.add((band >> stage, natten.row_offset))
            dtype, inv_freq = natten.qkv.weight.dtype, natten.rope.inv_freq.detach().cpu()
            natten.rope.neuron_tables = {
                (1, h, width >> stage, offset, dtype): tuple(
                    table.to(device) for table in _rope_compute(inv_freq, 1, h, width >> stage, offset, dtype,
                                                                torch.device("cpu")))
                for h, offset in grids}
        if i in merges:
            stage += 1


def _merges(vae: nn.Module) -> list[int]:
    """Indices in the encoder's ``features`` of its spatial patch merges, one after every stage but the last."""
    from sglang.multimodal_gen.runtime.models.vaes.flux3_video_vae import PatchMerging

    return [i for i, m in enumerate(vae.model.encoder.features) if isinstance(m, PatchMerging)]


def row_split(vae: nn.Module, part: int, height: int) -> tuple[int, int, int, int] | None:
    """Set the RoPE row offset of the first ``SPLIT_STAGES`` stages for chip ``part`` (0 or 1) of a CP pair; returns
    ``(start, rows, first, keep)``: its canvas rows ``[start, start + rows)``, and the rows ``[first, first + keep)``
    of its stage-``SPLIT_STAGES`` grid that are exact, or None when the split saves nothing."""
    from sglang.multimodal_gen.runtime.models.vaes.flux3_video_vae import Natten3D

    depths = tuple(len(vae.model.encoder.features[i - 1]) for i in _merges(vae))
    rows = split_rows(height, depths)
    if rows == height:
        return None
    start = part * (height - rows)
    features = vae.model.encoder.features
    end = _merges(vae)[SPLIT_STAGES - 1]
    stage = 0
    for i, module in enumerate(features):
        if i > end:
            break
        for natten in [m for m in module.modules() if isinstance(m, Natten3D)]:
            natten.row_offset = start // (PATCH << stage)
        if i in _merges(vae):
            stage += 1
    keep = height // (PATCH << SPLIT_STAGES) // 2
    return start, rows, part * (rows // (PATCH << SPLIT_STAGES) - keep), keep


def droid_canvas(views: torch.Tensor, canvas_hw: tuple[int, int]) -> torch.Tensor:
    """SGLang's DROID canvas from the ``[1, 3, 360, 640, 3]`` wrist, left and right pixel values (0 to 255): the wrist
    view over the two exterior views halved (bilinear, no antialias: the 2x2 mean), reflect-padded to ``canvas_hw``,
    in [-1, 1] as ``[1, 3, Hc, Wc]``."""
    cams = views[0].float().permute(0, 3, 1, 2) / 255.0
    half = cams[1:].unflatten(2, (-1, 2)).unflatten(4, (-1, 2)).mean(dim=(3, 5))
    composite = torch.cat([cams[0], torch.cat([half[0], half[1]], dim=-1)], dim=-2)
    height, width = composite.shape[-2:]
    pad_w, pad_h = canvas_hw[1] - width, canvas_hw[0] - height
    composite = torch.cat([composite, composite[..., width - 1 - pad_w:width - 1].flip(-1)], dim=-1)
    composite = torch.cat([composite, composite[..., height - 1 - pad_h:height - 1, :].flip(-2)], dim=-2)
    return composite[None] * 2.0 - 1.0


def encode(vae: nn.Module, canvas: torch.Tensor, split: tuple[int, int, int, int] | None) -> torch.Tensor:
    """``ViTNorm.encode`` of the ``[1, 3, H, W]`` canvas; with ``split``, the first ``SPLIT_STAGES`` stages run on
    this chip's canvas rows and their exact rows are gathered over the CP pair."""
    from sglang.multimodal_gen.runtime.distributed import get_sp_group

    from sglang_neuron.parallel import collectives

    model = vae.model
    x = canvas[:, :, None]
    if split is not None:
        start, rows, first, keep = split
        x = x[:, :, :, start:start + rows]
    x = model.encoder.patch_embed(x)
    end = _merges(vae)[SPLIT_STAGES - 1]
    for i, module in enumerate(model.encoder.features):
        x = module(x)
        if split is not None and i == end:
            x = collectives.all_gather(get_sp_group(), x[:, :, first:first + keep], dim=2)
    mu, _ = model.encoder.proj(x).permute(0, 4, 1, 2, 3).chunk(2, dim=-4)
    return model.z_normalizer.normalize(mu)


def tokens(vae: nn.Module, frame: torch.Tensor, canvas_hw: tuple[int, int], latent_hw: tuple[int, int],
           split) -> torch.Tensor:
    """SGLang's observation tokens ``[1, h*w, C]`` of a frame as it came to the device: the uint8 DROID views
    ``[1, 3, 360, 640, 3]`` (the canvas built in the graph) or a canvas ``[1, 3, Hc, Wc]``, cast to the VAE's dtype in
    the graph."""
    canvas = droid_canvas(frame, canvas_hw) if frame.ndim == 5 else frame.float()
    latent = encode(vae, canvas.to(next(vae.parameters()).dtype), split)
    h, w = latent_hw
    return latent[..., :h, :w].flatten(2).transpose(1, 2)
