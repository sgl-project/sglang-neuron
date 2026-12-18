# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 DiT (diffusers 0.40.0 ``MiniMaxH3Transformer3DModel``) for Neuron.

TP on raw ``nn.Parameter`` with the shared loaders and NKI kernels. The block stack runs on each
rank's CP slice of the packed sequence, 1/TP of it per rank under ``tp_sequence_parallel``.

Under SP the FGCC kernels (``kernels/fgcc.py``) hide the all-gather behind the Q/K/V and
FFN gate/up matmuls and the reduce-scatter behind the o- and down projections, and both gated
residual adds, norm2's modulation with the first, ride the epilogue of the reduce-scatter that ends
their sub-layer (``AdaLNEpilogue``). With ``--quantization fp8`` (Trn3) the projections quantize
online as they load (``quantization/minimax_h3_fp8_modules.py``) and the FGCC kernels run on MXFP8.
"""

import logging
import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.transformers.transformer_minimax_h3 import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3AdaLayerNormOut,
    MiniMaxH3RotaryPosEmbed,
    _apply_rotary_emb,
)
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel as DiffusersMiniMaxH3Transformer3DModel,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped

from sglang_neuron.diffusion.attention.cp_attention import nki_attention, o_proj
from sglang_neuron.diffusion.distributed.groups import (
    get_cp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from sglang_neuron.diffusion.distributed.parallel_state import (
    get_cp_replica_groups,
    get_replica_groups,
    register_replica_groups,
)
from sglang_neuron.diffusion.distributed.tp_loaders import (
    cast_weight_loader,
    col_bias_loader,
    col_weight_loader,
    row_weight_loader,
)
from sglang_neuron.diffusion.kernels.kernel_choice import device_reason, record_kernel_choice
from sglang_neuron.diffusion.models.minimax_h3.ring_attention import cp_ring_self_attention
from sglang_neuron.diffusion.models.minimax_h3.sequence_parallel import (
    sp_entry,
    sp_exit,
    sp_padded_len,
)
from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel
from sglang_neuron.diffusion.quantization.adaln_kernels import adaln_modulate
from sglang_neuron.diffusion.vn.functional.mlp import mlp
from sglang_neuron.diffusion.vn.utils.hardware_config import get_logical_nc_config
from sglang_neuron.diffusion.vn.utils.neuron_utils import can_run_kernel
from sglang_neuron.diffusion.vn.utils.shard_loaders import fused_qkv_weight_loader
from sglang_neuron.utils.checkpoints import SafetensorsCheckpoint
from sglang_neuron.utils.weight_loader import (
    get_weight_loader,
    set_weight_loader,
    with_rank_override,
)

logger = logging.getLogger(__name__)

# Largest score bound ``sqrt(head_dim) * max|g_q| * max|g_k|`` the ring kernel's const max
# tolerates. Blocks whose QK-norm gains exceed it (H3's 45, 48 and 49) attend over gathered K/V.
_RING_MAX_SCORE_NATS = 255.0

_FP32_MODULES = frozenset(DiffusersMiniMaxH3Transformer3DModel._keep_in_fp32_modules)


class AdaLNEpilogue(NamedTuple):
    """The AdaLN that follows a row-sharded projection, for its reduce-scatter to run on each chunk
    of rows it receives: ``Norm(residual + gate * scattered) * mul + add``.

    ``mul`` / ``add`` / ``gate`` are one row per token, or with ``row_indices`` (one table row per
    token) tables the kernel gathers from; without ``mul`` / ``add`` (and with
    ``norm_type="none"``) the epilogue is the plain gated residual add, whose outputs both hold the
    sum.
    """

    residual: torch.Tensor
    gate: torch.Tensor
    norm_type: str = "none"
    eps: float = 0.0
    mul: torch.Tensor | None = None
    add: torch.Tensor | None = None
    row_indices: torch.Tensor | None = None


@dataclass
class MiniMaxH3Config:
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    hidden_size: int = 5376
    num_layers: int = 50
    num_refiner_layers: int = 2
    ffn_dim: int = 14336
    in_channels: int = 24
    audio_in_channels: int = 32
    patch_size: tuple = (1, 2, 2)
    text_dim: int = 5120
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 2688
    rope_freq_dim: int = 16
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    # Not diffusers config fields.
    tp_sequence_parallel: bool = True
    # Reuse a schedule's block_modulations across requests (NeuronMiniMaxH3Model.denoise).
    adaln_cache: bool = True
    # Run the blocks' SP projections on the FGCC kernels where their gates allow; False keeps
    # sp_entry / sp_exit around every projection (``--pipeline-config
    # '{"transformer_overrides": {"fgcc": false}}'``).
    fgcc: bool = True

    def __post_init__(self):
        assert 2 * MINIMAX_H3_MODALITY_NUM * self.rope_freq_dim <= self.attention_head_dim


# The one ``--quantization`` method the Neuron DiT runs.
FP8_QUANTIZATION = "fp8"


def _platform_family() -> str:
    from sglang_neuron.backend.stack import get_platform_target, normalize_target_family

    return normalize_target_family(get_platform_target())


def _select_fp8_modules(cfg: MiniMaxH3Config, ignored_layers: list[str]) -> frozenset[str]:
    """The modules ``--quantization fp8`` quantizes: those holding the linears SGLang's H3 DiT
    quantizes (``condition_proj``, the token refiner's and the blocks' attention and MLP, the blocks'
    and ``final_layer``'s AdaLN projections), each module unless SGLang's ``is_layer_skipped``
    keeps one of its linears unquantized under ``ignored_layers`` (on SGLang's names)."""
    linears = {
        "context_embedder": ["condition_proj"],
        "norm_out.linear": ["final_layer.adaln_proj.linear"],
    }
    blocks = [(f"transformer_blocks.{i}", f"blocks.{i}") for i in range(cfg.num_layers)]
    refiners = [
        (f"token_refiner.refiner_blocks.{i}", f"token_refiner.blocks.{i}")
        for i in range(cfg.num_refiner_layers)
    ]
    for ours, theirs in blocks + refiners:
        linears[f"{ours}.attn"] = [f"{theirs}.attn.qkv_proj", f"{theirs}.attn.out_proj"]
        linears[f"{ours}.ff"] = [f"{theirs}.mlp.fc1", f"{theirs}.mlp.fc2"]
    for ours, theirs in blocks:
        linears[f"{ours}.adaln_proj"] = [f"{theirs}.adaln_proj.linear"]
    return frozenset(
        module
        for module, names in linears.items()
        if not any(is_layer_skipped(n, ignored_layers) for n in names)
    )


def _validate_quantization(quantization: str) -> None:
    """Reject what the Neuron DiT cannot run: methods other than ``fp8``, and hosts other than
    Trn3."""
    if quantization != FP8_QUANTIZATION:
        raise NotImplementedError(
            f"MiniMax-H3 on Neuron supports quantization {FP8_QUANTIZATION!r} only, got "
            f"{quantization!r}"
        )
    family = _platform_family()
    if family != "trn3":
        raise ValueError(f"MiniMax-H3 FP8 runs on Trn3 only, got platform target {family!r}")


class MiniMaxH3SwiGLU(nn.Module):
    """Upstream ``FeedForward(activation_fn="swiglu", bias=False)``, TP-sharded on
    ``vn.functional.mlp``, which computes ``silu(x @ gate) * (x @ up)``; under SP on the FGCC
    all-gather + SwiGLU and down + reduce-scatter kernels, which FP8 weights run as one kernel."""

    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if ffn_dim % tp_size != 0:
            raise ValueError(f"ffn_dim {ffn_dim} is not divisible by TP {tp_size}.")
        self.tp_size = tp_size
        self.tp_group = get_tp_group().device_group
        inner_per_rank = ffn_dim // tp_size

        # ff.net.0.proj is [value(ffn); gate(ffn)], i.e. 2*TP column shards: rank r's value
        # (up_proj) is shard r, its gate shard TP + r.
        proj_loader = col_weight_loader(inner_per_rank, 2 * tp_size)
        tp_rank = get_tensor_model_parallel_rank()
        self.gate_proj_weight = nn.Parameter(torch.empty(dim, inner_per_rank))
        set_weight_loader(self.gate_proj_weight, with_rank_override(proj_loader, tp_size + tp_rank))
        self.up_proj_weight = nn.Parameter(torch.empty(dim, inner_per_rank))
        set_weight_loader(self.up_proj_weight, with_rank_override(proj_loader, tp_rank))
        self.down_proj_weight = nn.Parameter(torch.empty(inner_per_rank, dim))
        set_weight_loader(self.down_proj_weight, row_weight_loader(inner_per_rank, tp_size))
        # FP8 weights' column scales (minimax_h3_fp8_modules); BF16 has none.
        self.gate_proj_scale = self.up_proj_scale = self.down_proj_scale = None
        self.tp_replica_groups = None
        if tp_size > 1:
            self.tp_replica_groups = get_replica_groups(tp_size, get_cp_group().world_size)[0]

    def forward(
        self,
        x: torch.Tensor,
        sp_lengths: tuple[int, int] | None = None,
        adaln: AdaLNEpilogue | None = None,
    ) -> torch.Tensor:
        """The SwiGLU FFN with its TP collectives. With ``adaln`` (the gated residual add that
        follows it, no norm or modulation at this site) the return is the block's new hidden
        states."""
        # SP: rows are independent, so the FFN runs on all the (padded) gathered rows and
        # reduce-scatters them back without trimming.
        if (
            sp_lengths is not None
            and self.tp_replica_groups is not None
            and self.down_proj_scale is not None
            and _can_use_sp_mlp_kernel(
                "minimax_h3_sp_mlp",
                x,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
            )
        ):
            out = _sp_mlp_reduce_scatter_mx(x, self, adaln)
            return out if adaln is None else out[0]
        if (
            sp_lengths is not None
            and self.tp_replica_groups is not None
            and _can_use_sp_gather_kernel(
                "minimax_h3_sp_ffn", x, self.gate_proj_weight, self.up_proj_weight
            )
            and _can_use_sp_scatter_kernel(
                "minimax_h3_sp_ffn", x, self.down_proj_weight, sp_lengths[1], self.tp_size
            )
        ):
            hidden = _sp_gather_matmul(
                x,
                self.gate_proj_weight,
                self.tp_replica_groups,
                self.up_proj_weight,
                self.gate_proj_scale,
                self.up_proj_scale,
            )
            out = _sp_matmul_reduce_scatter(
                hidden,
                self.down_proj_weight,
                self.tp_replica_groups,
                sp_lengths[1],
                adaln=adaln,
                scale=self.down_proj_scale,
            )
            return out if adaln is None else out[0]
        if sp_lengths is not None:
            x = sp_entry(x, self.tp_group, self.tp_size, True)
        out = sp_exit(self._mlp(x), self.tp_group, self.tp_size, sp_lengths is not None)
        if adaln is None:
            return out
        gate = adaln.gate
        if adaln.row_indices is not None:
            gate = gate.index_select(0, adaln.row_indices)
        return (adaln.residual.float() + gate.float() * out.float()).type_as(adaln.residual)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's partial SwiGLU of ``x``'s rows, before the TP reduction."""
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        num_rows = x.shape[0]
        # The mlp CTE kernel splits the rows over the LNC cores and fails validation when they do
        # not divide, which its eligibility check misses (the refiner's and an unsplit
        # sequence's rows can be odd). Pad, then drop the pad rows.
        pad = -num_rows % get_logical_nc_config()
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        out = mlp(
            x,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )
        return out[:num_rows].reshape(*shape[:-1], out.shape[-1])


@torch._dynamo.assume_constant_result
def _is_trn2_or_trn3() -> bool:
    return _platform_family() in ("trn2", "trn3")


# The FGCC kernels' per-partition SBUF on the LNC 2 launch, nl.tile_size.sbuf_fmax_bytes there: the
# gates run before tracing, where it is unavailable, and size the kernels with fgcc.py's functions.
_FGCC_SBUF_BYTES = 224 * 1024 - 16384 - 8


def _can_use_sp_gather_kernel(
    name: str, x: torch.Tensor, *weights: torch.Tensor, eviction_bytes: int = 0
) -> bool:
    """Whether ``allgather_matmul`` (or ``allgather_swiglu`` for two ``weights``) runs on a rank's
    rows of ``x``: each LNC core takes half the rows and half of every weight's columns, and keeps
    its share of the weights resident in SBUF and its accumulators in PSUM. ``eviction_bytes``: the
    SBUF a fused eviction adds per partition."""
    if not can_run_kernel(x):
        return record_kernel_choice(name, False, device_reason(x))
    if not _is_trn2_or_trn3():
        return record_kernel_choice(name, False, "platform is not trn2 or trn3", by_design=True)
    if x.shape[0] != 1:
        return record_kernel_choice(name, False, "batch != 1")

    lnc = get_logical_nc_config()
    if lnc != 2:
        return record_kernel_choice(name, False, "the FGCC kernels launch at LNC 2 only")
    from sglang_neuron.diffusion.kernels import fgcc

    # FP8 weights ([K / 4, N, 4], minimax_h3_fp8_modules) run the MXFP8 kernels.
    mx = weights[0].dim() == 3
    contraction, columns = (
        (4 * weights[0].shape[0], weights[0].shape[1]) if mx else weights[0].shape
    )
    if x.shape[1] % lnc:
        return record_kernel_choice(name, False, "rows do not split over the LNC cores")
    if columns % lnc:
        return record_kernel_choice(name, False, "weight columns do not split over the LNC cores")
    cols = columns // lnc
    if len(weights) * math.ceil(cols / fgcc._OUT_GROUP_COLS) > fgcc._PSUM_BANKS:
        return record_kernel_choice(name, False, "a core's weight columns exceed the PSUM banks")
    if mx:
        nbytes = fgcc._mx_sbuf_bytes(contraction, cols, len(weights))
    else:
        nbytes = fgcc._sbuf_bytes(contraction, cols, weights[0].element_size(), len(weights))
    if nbytes + eviction_bytes > _FGCC_SBUF_BYTES:
        return record_kernel_choice(name, False, "a core's weight share does not fit SBUF")
    return record_kernel_choice(name, True, "eligible")


def _can_use_sp_scatter_kernel(
    name: str,
    x: torch.Tensor,
    weight: torch.Tensor,
    padded_len: int,
    tp_size: int,
    transpose_a: bool = False,
) -> bool:
    """Whether ``matmul_reduce_scatter`` runs ``a @ weight`` (``a`` K-major with ``transpose_a``)
    scattered over ``padded_len`` rows: the rows split over the ranks, the weight's columns over the
    LNC cores, and one core's share stays resident in SBUF beside at least one row block of ``a``."""
    if not can_run_kernel(x):
        return record_kernel_choice(name, False, device_reason(x))
    if not _is_trn2_or_trn3():
        return record_kernel_choice(name, False, "platform is not trn2 or trn3", by_design=True)
    if x.shape[0] != 1:
        return record_kernel_choice(name, False, "batch != 1")

    lnc = get_logical_nc_config()
    if lnc != 2:
        return record_kernel_choice(name, False, "the FGCC kernels launch at LNC 2 only")
    from sglang_neuron.diffusion.kernels import fgcc

    # FP8 weights ([K / 4, N, 4], minimax_h3_fp8_modules) run the MXFP8 kernel.
    mx = weight.dim() == 3
    contraction, columns = (4 * weight.shape[0], weight.shape[1]) if mx else weight.shape
    if padded_len % tp_size:
        return record_kernel_choice(name, False, "padded rows do not split over the TP ranks")
    if columns % lnc:
        return record_kernel_choice(name, False, "weight columns do not split over the LNC cores")
    cols = columns // lnc
    # One row block of ``a`` beside the weight share: the kernel's plan when ``a`` is not resident.
    if mx:
        nbytes = fgcc._mx_scatter_bytes(contraction, cols, transpose_a)
    else:
        nbytes = fgcc._scatter_bytes(
            contraction, padded_len, cols, weight.element_size(), transpose_a, a_resident=False
        )
    if nbytes > _FGCC_SBUF_BYTES:
        return record_kernel_choice(name, False, "a core's weight share does not fit SBUF")
    return record_kernel_choice(name, True, "eligible")


def _can_use_sp_mlp_kernel(
    name: str,
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> bool:
    """Whether ``allgather_mlp_reduce_scatter_mx`` runs a rank's rows of ``x`` through the FP8
    SwiGLU FFN: ``_can_use_sp_gather_kernel``'s gate/up pass with the down projection's share, its
    column scales and one SwiGLU tile's buffers resident beside it, and its PSUM banks beside the
    gate/up ones."""
    if get_logical_nc_config() != 2:
        return record_kernel_choice(name, False, "the FGCC kernels launch at LNC 2 only")
    from sglang_neuron.diffusion.kernels import fgcc

    lnc = 2
    # Each core's half of the intermediate columns, MX-tiled on its own; the down projection's
    # columns split over the cores.
    half = gate_weight.shape[1] // lnc
    down_cols = down_weight.shape[1] // lnc
    half_tiles = math.ceil(half / fgcc._MX_TILE)
    # The MX matmul pads a half's last tile to 128 partitions only from 65 lanes up.
    if (half - (half_tiles - 1) * fgcc._MX_TILE) // 4 <= fgcc._P // 2:
        return record_kernel_choice(name, False, "a core's intermediate half ends in a short tile")
    # The gate/up FP32 banks, and the down projection's BF16 banks.
    banks = 2 * math.ceil(half / fgcc._OUT_GROUP_COLS) + math.ceil(down_cols / fgcc._MX_BANK_COLS)
    if banks > fgcc._PSUM_BANKS:
        return record_kernel_choice(name, False, "the gate/up and down banks exceed PSUM")
    down_bytes = fgcc._mx_down_bytes(half, down_cols)
    return _can_use_sp_gather_kernel(name, x, gate_weight, up_weight, eviction_bytes=down_bytes)


def _tp_ring_ranks() -> torch.Tensor:
    """The FGCC gathers' ring order, ``[1, TP]`` int32 on the device: this rank's index in its TP
    replica group, then the ranks after it, wrapping."""
    group = get_tp_group()
    rank = group.rank_in_group_tensor.reshape(1, 1)
    offsets = torch.arange(group.world_size, dtype=torch.int32, device=rank.device)
    return ((rank + offsets[None]) % group.world_size).to(torch.int32)


def _sp_gather_matmul(
    hidden_states, weight, tp_replica_groups, up_weight=None, scale=None, up_scale=None
):
    """``sp_all_gather_seq(hidden_states) @ weight``, or with ``up_weight`` its SwiGLU
    ``silu(... @ weight) * (... @ up_weight)``, on the FGCC kernel; with ``scale`` (FP8 weights
    and their column scales, see ``minimax_h3_fp8_modules``) on its MXFP8 variant."""
    from sglang_neuron.diffusion.kernels.fgcc import (
        allgather_matmul,
        allgather_matmul_mx,
        allgather_swiglu,
        allgather_swiglu_mx,
    )

    _, rows, dim = hidden_states.shape
    x = hidden_states.reshape(rows, dim)
    if up_weight is None:
        kernel, weights = (
            (allgather_matmul, (weight,))
            if scale is None
            else (allgather_matmul_mx, (weight, scale))
        )
    elif scale is None:
        kernel, weights = allgather_swiglu, (weight, up_weight)
    else:
        kernel, weights = allgather_swiglu_mx, (weight, scale, up_weight, up_scale)
    out = wrap_nki_kernel(kernel, supported_lnc=(2,))(
        x, *weights, groups=tp_replica_groups, ring_ranks=_tp_ring_ranks()
    )
    return out.unsqueeze(0)


def _sp_gather_qkv_norm_rope(hidden_states, attn, rotary_emb):
    """``attn``'s ``_sp_gather_matmul`` of its fused Q/K/V with its per-head Q/K RMSNorm and partial
    RoPE in the kernel's eviction. The kernel reads ``rotary_emb`` (the CP slice's real rows) by
    gathered row, so the tables are padded to the gathered rows."""
    from sglang_neuron.diffusion.kernels.fgcc import (
        allgather_qkv_norm_rope,
        allgather_qkv_norm_rope_mx,
    )

    _, rows, dim = hidden_states.shape
    gathered = rows * attn.tp_size
    cos, sin = (
        F.pad(t.to(hidden_states.dtype), (0, 0, 0, gathered - t.shape[0])) for t in rotary_emb
    )
    kernel, weights = (
        (allgather_qkv_norm_rope, (attn.qkv_proj_weight,))
        if attn.qkv_proj_scale is None
        else (allgather_qkv_norm_rope_mx, (attn.qkv_proj_weight, attn.qkv_proj_scale))
    )
    out = wrap_nki_kernel(kernel, supported_lnc=(2,))(
        hidden_states.reshape(rows, dim),
        *weights,
        groups=attn.tp_replica_groups,
        ring_ranks=_tp_ring_ranks(),
        q_gamma=attn.norm_q.weight.float()[None],
        k_gamma=attn.norm_k.weight.float()[None],
        num_heads=attn.num_heads,
        head_dim=attn.head_dim,
        eps=attn.norm_q.eps,
        cos=cos,
        sin=sin,
    )
    return out.unsqueeze(0)


def _epilogue_args(adaln: AdaLNEpilogue | None) -> dict:
    """The FGCC reduce-scatters' AdaLN epilogue arguments for ``adaln`` (none without it)."""
    from nkilib.core.utils.common_types import NormType

    from sglang_neuron.diffusion.kernels.flux.adaln_quant import AdaLNQuantKernelArgs

    if adaln is None:
        return {}
    epilogue = {
        "adaln": AdaLNQuantKernelArgs(
            norm_type={"rms_norm": NormType.RMS_NORM, "none": NormType.NO_NORM}[adaln.norm_type],
            eps=adaln.eps,
        ),
        "residual": adaln.residual.squeeze(0),
        "mul": adaln.mul,
        "add": adaln.add,
        "gate": adaln.gate,
    }
    if adaln.row_indices is not None:
        epilogue["row_indices"] = adaln.row_indices.reshape(-1, 1).to(torch.int32)
    return epilogue


def _scatter_result(out, adaln: AdaLNEpilogue | None):
    """A reduce-scatter kernel's output with the batch dim back: one tensor, or with ``adaln`` the
    ``(residual_out, modulated)`` pair."""
    if adaln is None:
        return out.unsqueeze(0)
    residual_out, modulated = out
    return residual_out.unsqueeze(0), modulated.unsqueeze(0)


def _sp_matmul_reduce_scatter(
    a,
    weight,
    tp_replica_groups,
    padded_len,
    transpose_a=False,
    adaln: AdaLNEpilogue | None = None,
    scale=None,
):
    """``sp_exit(a @ weight, padded_len)`` (``a.mT`` with ``transpose_a``) on the FGCC kernel, or
    with ``scale`` (an FP8 weight's column scales) on its MXFP8 variant; with ``adaln`` the return
    is the epilogue's ``(residual_out, modulated)`` pair."""
    from sglang_neuron.diffusion.kernels.fgcc import (
        matmul_reduce_scatter,
        matmul_reduce_scatter_mx,
    )

    kernel, weights = (
        (matmul_reduce_scatter, (weight,))
        if scale is None
        else (matmul_reduce_scatter_mx, (weight, scale))
    )
    out = wrap_nki_kernel(kernel, supported_lnc=(2,))(
        a.squeeze(0),
        *weights,
        groups=tp_replica_groups,
        padded_rows=padded_len,
        transpose_a=transpose_a,
        **_epilogue_args(adaln),
    )
    return _scatter_result(out, adaln)


def _sp_mlp_reduce_scatter_mx(x, ff, adaln: AdaLNEpilogue | None = None):
    """``ff``'s FP8 SwiGLU FFN of the TP group's gathered rows of ``x``, reduce-scattered back to
    this rank's rows, as one kernel (``allgather_mlp_reduce_scatter_mx``), so the SwiGLU rows stay
    in SBUF; with ``adaln`` the return is the epilogue's ``(residual_out, modulated)`` pair."""
    from sglang_neuron.diffusion.kernels.fgcc import allgather_mlp_reduce_scatter_mx

    out = wrap_nki_kernel(allgather_mlp_reduce_scatter_mx, supported_lnc=(2,))(
        x.squeeze(0),
        ff.gate_proj_weight,
        ff.gate_proj_scale,
        ff.up_proj_weight,
        ff.up_proj_scale,
        ff.down_proj_weight,
        ff.down_proj_scale,
        groups=ff.tp_replica_groups,
        ring_ranks=_tp_ring_ranks(),
        **_epilogue_args(adaln),
    )
    return _scatter_result(out, adaln)


class MiniMaxH3Attention(nn.Module):
    """Upstream ``MiniMaxH3Attention``, TP-sharded (column fused Q/K/V, row o-proj).

    ``use_cp=False`` is for the text refiner, which runs before the CP split.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        eps: float = 1e-5,
        use_cp: bool = True,
    ):
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if num_heads % tp_size != 0:
            raise ValueError(f"num_attention_heads {num_heads} is not divisible by TP {tp_size}.")
        self.tp_size = tp_size
        self.tp_group = get_tp_group().device_group
        self.num_heads = num_heads // tp_size
        self.head_dim = head_dim
        tp_inner = self.num_heads * head_dim

        cp_group = get_cp_group()
        self.cp_size = cp_group.world_size if use_cp else 1
        self.cp_group = cp_group if self.cp_size > 1 else None
        self.cp_replica_groups = None
        if self.cp_size > 1:
            self.cp_replica_groups = get_cp_replica_groups(tp_size, self.cp_size)
        self.tp_replica_groups = None
        if tp_size > 1:
            self.tp_replica_groups = get_replica_groups(tp_size, cp_group.world_size)[0]

        self.qkv_split = [tp_inner, 2 * tp_inner]
        self.qkv_proj_weight = nn.Parameter(torch.empty(dim, 3 * tp_inner))
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=tp_inner,
                kv_size=tp_inner,
                shard_dim=1,
                num_shards=tp_size,
                is_storage_transposed=True,
            ),
        )

        self.norm_q = nn.RMSNorm(head_dim, eps=eps)
        self.norm_k = nn.RMSNorm(head_dim, eps=eps)

        self.o_proj_weight = nn.Parameter(torch.empty(tp_inner, dim))
        set_weight_loader(self.o_proj_weight, row_weight_loader(tp_inner, tp_size))
        # FP8 weights' column scales (minimax_h3_fp8_modules); BF16 has none.
        self.qkv_proj_scale = self.o_proj_scale = None
        # The checkpoint's to_out has no bias; o_proj takes one.
        self.register_buffer("o_proj_bias", torch.zeros(1, dim), persistent=False)

        self.scale = 1.0 / (head_dim**0.5)
        self.ring_bound_holds = True

    def update_ring_bound(self) -> None:
        g_q = self.norm_q.weight.detach().to("cpu", torch.float32).abs().max()
        g_k = self.norm_k.weight.detach().to("cpu", torch.float32).abs().max()
        self.ring_bound_holds = float(self.head_dim**0.5 * g_q * g_k) <= _RING_MAX_SCORE_NATS

    def project_qkv(
        self, hidden_states: torch.Tensor, sp_lengths: tuple[int, int] | None = None
    ) -> torch.Tensor:
        """Fused Q/K/V of the rows this rank attends: under SP, the TP group's gathered rows
        without the SP padding, so pad rows are never keys."""
        if (
            sp_lengths is not None
            and self.tp_replica_groups is not None
            and _can_use_sp_gather_kernel("minimax_h3_sp_qkv", hidden_states, self.qkv_proj_weight)
        ):
            qkv = _sp_gather_matmul(
                hidden_states,
                self.qkv_proj_weight,
                self.tp_replica_groups,
                scale=self.qkv_proj_scale,
            )
            return qkv[:, : sp_lengths[0]]
        if sp_lengths is not None:
            hidden_states = sp_entry(
                hidden_states, self.tp_group, self.tp_size, True, sp_lengths[0]
            )
        return self._qkv(hidden_states)

    def _qkv(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's fused Q/K/V of ``hidden_states``: a matmul, as the fused width
        (3 x 7168 / TP) does not fit vn.functional.qkv_proj's NKI kernel in SBUF at any TP size the
        56 heads allow on 64 cores."""
        return torch.matmul(hidden_states, self.qkv_proj_weight)

    def _fuses_qk_prologue(self, hidden_states, rotary_emb, sp_lengths) -> bool:
        """Whether the SP QKV gather also runs the Q/K norm and RoPE (``_sp_gather_qkv_norm_rope``)."""
        name = "minimax_h3_sp_qkv_norm_rope"
        if sp_lengths is None or self.tp_replica_groups is None or rotary_emb is None:
            return record_kernel_choice(name, False, "not the SP gather with RoPE", True)
        rotary = rotary_emb[0].shape[-1]
        # FP32 gammas, epsilon and the three head-wide norm and RoPE tiles; BF16 scratch, cos and
        # sin rows.
        eviction_bytes = (
            4 * (self.num_heads * self.head_dim + 1 + 3 * self.head_dim)
            + 2 * self.head_dim
            + 4 * rotary
        )
        return _can_use_sp_gather_kernel(
            name, hidden_states, self.qkv_proj_weight, eviction_bytes=eviction_bytes
        )

    def project_out(
        self,
        attn: torch.Tensor,
        sp_lengths: tuple[int, int] | None = None,
        adaln: AdaLNEpilogue | None = None,
    ) -> torch.Tensor:
        """o_proj of the d-major attention output, then its TP reduction (under SP, the
        reduce-scatter of the padded rows). The SP kernel skips the zero ``o_proj_bias``. With
        ``adaln`` the return is its ``(residual_out, modulated)`` pair, which the unfused path
        computes with the standalone AdaLN kernel."""
        if (
            sp_lengths is not None
            and self.tp_replica_groups is not None
            and _can_use_sp_scatter_kernel(
                "minimax_h3_sp_out",
                attn,
                self.o_proj_weight,
                sp_lengths[1],
                self.tp_size,
                transpose_a=True,
            )
        ):
            return _sp_matmul_reduce_scatter(
                attn.flatten(1, 2),
                self.o_proj_weight,
                self.tp_replica_groups,
                sp_lengths[1],
                transpose_a=True,
                adaln=adaln,
                scale=self.o_proj_scale,
            )
        out = self._o_proj(attn)
        if sp_lengths is not None:
            out = sp_exit(out, self.tp_group, self.tp_size, True, sp_lengths[1])
        else:
            out = sp_exit(out, self.tp_group, self.tp_size, False)
        if adaln is None:
            return out
        return adaln_modulate(
            out,
            adaln.mul,
            adaln.add,
            eps=adaln.eps,
            norm_type=adaln.norm_type,
            residual=adaln.residual,
            gate=adaln.gate,
            row_indices=adaln.row_indices,
        )

    def _o_proj(self, attn: torch.Tensor) -> torch.Tensor:
        """This rank's partial o_proj of the d-major attention output, before the TP reduction."""
        return o_proj(attn, self.o_proj_weight, self.o_proj_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb=None,
        kv_valid=None,
        num_pad: int = 0,
        sp_lengths: tuple[int, int] | None = None,
        adaln: AdaLNEpilogue | None = None,
    ) -> torch.Tensor:
        """``adaln`` is passed through to :meth:`project_out`, whose return it then takes."""
        fused = self._fuses_qk_prologue(hidden_states, rotary_emb, sp_lengths)
        if fused:
            qkv = _sp_gather_qkv_norm_rope(hidden_states, self, rotary_emb)[:, : sp_lengths[0]]
        else:
            qkv = self.project_qkv(hidden_states, sp_lengths)
        q, k, v = (
            t.unflatten(2, (self.num_heads, self.head_dim))
            for t in torch.tensor_split(qkv, self.qkv_split, dim=-1)
        )

        if not fused:
            q = self.norm_q(q)
            k = self.norm_k(k)

        if rotary_emb is not None and not fused:
            cos, sin = rotary_emb
            q = _apply_rotary_emb(q, cos, sin)
            k = _apply_rotary_emb(k, cos, sin)

        # Both paths return d-major [B, N, D, S], the layout o_proj takes.
        if self.ring_bound_holds:
            attn = cp_ring_self_attention(
                q,
                k,
                v,
                self.scale,
                self.cp_size,
                self.cp_group,
                self.cp_replica_groups,
                kv_valid,
                num_pad,
            )
        else:
            # Keys are rotated before the gather. Token-major, the pad rows end the gathered
            # sequence.
            if self.cp_size > 1:
                k = self.cp_group.all_gather(k.contiguous(), dim=1)
                v = self.cp_group.all_gather(v.contiguous(), dim=1)
            if num_pad:
                k, v = k[:, :-num_pad], v[:, :-num_pad]
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            attn = nki_attention(q, k, v, self.scale)

        return self.project_out(attn, sp_lengths, adaln)


class MiniMaxH3AdaLayerNormModulation(nn.Module):
    """Upstream ``MiniMaxH3AdaLayerNormModulation``, column-sharded over the TP x CP ranks of one
    replica: it depends on ``temb`` alone, and at 96768 outputs is the block's largest tensor.

    Rank ``(cp_rank, tp_rank)`` holds shard ``cp_rank * tp + tp_rank``, so gathering over TP,
    then CP, restores the column order. The two groups are exactly the ranks that share a
    request's timesteps; the world group would also take in other CFG or DP replicas.
    """

    def __init__(self, time_embed_dim: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.tp_coord = get_tp_group()
        self.cp_coord = get_cp_group()
        tp_size, cp_size = self.tp_coord.world_size, self.cp_coord.world_size
        num_shards = tp_size * cp_size
        out_features = 6 * hidden_size * MINIMAX_H3_MODALITY_NUM
        assert out_features % num_shards == 0, (
            f"adaln_proj out_features={out_features} not divisible by TP x CP {num_shards}"
        )
        out_per_rank = out_features // num_shards
        shard = self.cp_coord.rank_in_group * tp_size + self.tp_coord.rank_in_group
        self.num_shards = num_shards
        self.weight = nn.Parameter(torch.empty(time_embed_dim, out_per_rank))
        set_weight_loader(
            self.weight, with_rank_override(col_weight_loader(out_per_rank, num_shards), shard)
        )
        self.bias = nn.Parameter(torch.empty(out_per_rank))
        set_weight_loader(
            self.bias, with_rank_override(col_bias_loader(out_per_rank, num_shards), shard)
        )

    def gather(self, local: torch.Tensor, dim: int) -> torch.Tensor:
        """Every shard's ``local`` along ``dim``, in shard order."""
        if self.tp_coord.world_size > 1:
            local = self.tp_coord.all_gather(local, dim=dim)
        if self.cp_coord.world_size > 1:
            local = self.cp_coord.all_gather(local, dim=dim)
        return local

    def local(self, temb: torch.Tensor) -> torch.Tensor:
        """This rank's column shard of the projection."""
        return torch.matmul(F.silu(temb).to(self.weight.dtype), self.weight) + self.bias

    def split(self, temb: torch.Tensor):
        """The gathered projection as the six modulation tensors."""
        temb = temb.reshape(-1, 6 * self.hidden_size)
        return temb.chunk(6, dim=-1)


def _regroup_block_columns(
    gathered: torch.Tensor, num_shards: int, num_blocks: int
) -> tuple[torch.Tensor, ...]:
    """``(shards * T, num_blocks * C)`` -> one ``(T, shards * C)`` tensor per block, columns in
    shard order.

    Built from slices only: gathering along the last dim or permuting is a DRAM-to-DRAM
    transpose, which neuronx-cc fails at a keyframe request's three timestep rows
    ([NCC_IDDT901]).
    """
    rows = gathered.shape[0] // num_shards
    by_rank = gathered.reshape(num_shards, rows, num_blocks, -1)
    return tuple(
        torch.cat([by_rank[:, row, block] for row in range(rows)]).reshape(rows, -1)
        for block in range(num_blocks)
    )


def _local_rows(
    seq_len: int,
    device: torch.device,
    cp_size: int,
    cp_rank: torch.Tensor | int,
    tp_size: int = 1,
    tp_rank: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]:
    """This rank's CP slice of the packed sequence, the rows it keeps and, under SP (``tp_rank``
    given), the CP slice's ``(real, padded)`` length.

    Under SP a rank keeps 1/TP of the CP slice padded to a multiple of TP x LNC (each rank's rows
    split over its LNC cores in the SP FGCC kernels); the pad rows repeat the slice's last row and
    never reach Q/K/V.
    """
    if seq_len % cp_size:
        raise ValueError(f"The packed sequence ({seq_len} rows) does not divide CP {cp_size}.")
    cp_len = seq_len // cp_size
    cp_start = cp_rank * cp_len
    cp_rows = cp_start + torch.arange(cp_len, device=device)
    if tp_rank is None:
        return cp_rows, cp_rows, None
    padded_len = sp_padded_len(cp_len, tp_size * get_logical_nc_config())
    sp_len = padded_len // tp_size
    sp_rows = (tp_rank * sp_len + torch.arange(sp_len, device=device)).clamp(max=cp_len - 1)
    return cp_rows, cp_start + sp_rows, (cp_len, padded_len)


def _packed_sources(
    text_indices: torch.Tensor, video_indices: torch.Tensor, audio_indices: torch.Tensor
) -> torch.Tensor:
    """Each packed row's index into ``cat([text, video, audio])``: the inverse of upstream's
    ``index_copy`` packing, for any layout, including interleaved ones."""
    order = torch.cat([text_indices, video_indices, audio_indices])
    positions = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
    return torch.zeros_like(order).index_copy_(0, order, positions)


def _leaf_classes(fp8: frozenset[str]):
    """The attention and FFN classes of a block whose FP8 leaves are ``fp8``."""
    if not fp8:
        return MiniMaxH3Attention, MiniMaxH3SwiGLU
    # The FP8 leaves subclass the ones above, so their import waits for this module.
    from sglang_neuron.diffusion.quantization.minimax_h3_fp8_modules import (
        MiniMaxH3AttentionFP8,
        MiniMaxH3SwiGLUFP8,
    )

    return (
        MiniMaxH3AttentionFP8 if "attn" in fp8 else MiniMaxH3Attention,
        MiniMaxH3SwiGLUFP8 if "ff" in fp8 else MiniMaxH3SwiGLU,
    )


class MiniMaxH3Block(nn.Module):
    """Upstream ``MiniMaxH3TransformerBlock`` built from the TP modules above; ``fp8``: which of
    ``attn``, ``ff`` and ``adaln_proj`` are FP8."""

    def __init__(self, cfg: MiniMaxH3Config, fp8: frozenset[str] = frozenset()):
        super().__init__()
        dim = cfg.hidden_size
        attn_cls, ff_cls = _leaf_classes(fp8)
        if "adaln_proj" in fp8:
            from sglang_neuron.diffusion.quantization.minimax_h3_fp8_modules import (
                MiniMaxH3AdaLayerNormModulationFP8,
            )

            self.adaln_proj = MiniMaxH3AdaLayerNormModulationFP8(cfg.time_embed_dim, dim)
        else:
            self.adaln_proj = MiniMaxH3AdaLayerNormModulation(cfg.time_embed_dim, dim)
        self.norm1 = nn.RMSNorm(dim, eps=cfg.norm_eps)
        self.norm2 = nn.RMSNorm(dim, eps=cfg.norm_eps)
        self.attn = attn_cls(
            dim, cfg.num_attention_heads, cfg.attention_head_dim, eps=cfg.qk_norm_eps
        )
        self.ff = ff_cls(dim, cfg.ffn_dim)
        if not cfg.fgcc:
            # The FGCC sites run only with the TP replica groups.
            self.attn.tp_replica_groups = self.ff.tp_replica_groups = None

    def forward(
        self,
        hidden_states,
        modulation,
        adaln_indices,
        rotary_emb,
        kv_valid=None,
        num_pad=0,
        sp_lengths=None,
    ):
        """``modulation``: this block's six AdaLN tensors. ``kv_valid`` / ``num_pad``: see
        ``cp_ring_self_attention``. ``sp_lengths``: ``(real, padded)`` CP-slice length under SP,
        else None.

        The norms and modulation run the AdaLN NKI kernel, the attention's gated residual add
        fused into norm2: under SP into its o-projection's reduce-scatter (``AdaLNEpilogue``), as
        the FFN's gated residual add is into the down projection's. Both residual adds accumulate
        in FP32 and round once to BF16 (upstream adds in BF16).

        ``modulation`` holds one row per (timestep, modality) -- a handful of rows, not one per
        token -- and ``adaln_indices`` picks each token's row. The kernels gather those rows per
        token tile (``row_indices``), so the tensors they consume are never expanded to the full
        ``(rows, hidden)`` in DRAM. Off the SP kernels the FFN's gated residual add is a framework
        op, so its gate is expanded there.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation

        h = adaln_modulate(
            hidden_states,
            self._mul(self.norm1, scale_msa),
            shift_msa,
            eps=self.norm1.eps,
            norm_type="rms_norm",
            fold_mul=False,
            row_indices=adaln_indices,
        )
        hidden_states, h = self.attn(
            h,
            rotary_emb,
            kv_valid,
            num_pad,
            sp_lengths,
            AdaLNEpilogue(
                residual=hidden_states,
                gate=gate_msa,
                norm_type="rms_norm",
                eps=self.norm2.eps,
                mul=self._mul(self.norm2, scale_mlp),
                add=shift_mlp,
                row_indices=adaln_indices,
            ),
        )
        return self.ff(
            h,
            sp_lengths,
            AdaLNEpilogue(residual=hidden_states, gate=gate_mlp, row_indices=adaln_indices),
        )

    @staticmethod
    def _mul(norm, scale):
        """``norm``'s gain folded into ``1 + scale``: the kernel's RMSNorm has no weight."""
        return (norm.weight.float() * (1.0 + scale.float())).type_as(scale)


class _RefinerBlock(nn.Module):
    """Upstream ``MiniMaxH3TokenRefinerBlock`` built from the TP modules above; ``fp8``: which of
    ``attn`` and ``ff`` are FP8."""

    def __init__(self, cfg: MiniMaxH3Config, fp8: frozenset[str] = frozenset()):
        super().__init__()
        dim = cfg.hidden_size
        attn_cls, ff_cls = _leaf_classes(fp8)
        self.norm1 = nn.RMSNorm(dim, eps=cfg.norm_eps)
        self.attn = attn_cls(
            dim, cfg.num_attention_heads, cfg.attention_head_dim, eps=cfg.qk_norm_eps, use_cp=False
        )
        self.norm2 = nn.RMSNorm(dim, eps=cfg.norm_eps)
        self.ff = ff_cls(dim, cfg.ffn_dim)

    def forward(self, hidden_states):
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        return hidden_states + self.ff(self.norm2(hidden_states))


class _TokenRefiner(nn.Module):
    """Upstream ``MiniMaxH3TokenRefiner`` built from ``_RefinerBlock``; ``fp8``: each block's FP8
    leaves."""

    def __init__(self, cfg: MiniMaxH3Config, fp8: list[frozenset[str]]):
        super().__init__()
        self.refiner_blocks = nn.ModuleList([_RefinerBlock(cfg, f) for f in fp8])
        self.final_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.final_norm_eps)

    def forward(self, hidden_states):
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


class MiniMaxH3Transformer3DModel(nn.Module):
    """Neuron MiniMax-H3 DiT (the checkpoint's ``transformer``)."""

    def __init__(
        self,
        quantization: str | None = None,
        quantization_ignored_layers: list[str] | None = None,
        **kwargs,
    ):
        """``quantization``: the DiT's online quantization (``"fp8"``, or None for BF16), with its
        ignored layers on SGLang's H3 DiT names, as the pipeline resolves them from SGLang's flags
        (``minimax_h3_pipeline.transformer_quantization``)."""
        super().__init__()
        # Drop diffusers-only config keys.
        known = {f for f in MiniMaxH3Config.__dataclass_fields__ if not f.startswith("_")}
        cfg_kwargs = {
            k: (tuple(v) if k == "patch_size" else v) for k, v in kwargs.items() if k in known
        }
        self.config = MiniMaxH3Config(**cfg_kwargs)
        cfg = self.config
        dim = cfg.hidden_size

        cp_group = get_cp_group()
        self.cp_size = cp_group.world_size
        self.cp_group = cp_group if self.cp_size > 1 else None
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_coord = get_tp_group()
        self.sequence_parallel = cfg.tp_sequence_parallel and self.tp_size > 1
        if self.sequence_parallel and not cfg.fgcc:
            record_kernel_choice("minimax_h3_sp_fgcc", False, "fgcc is off in the config", True)
        fp8 = frozenset()
        if quantization is not None:
            _validate_quantization(quantization)
            fp8 = _select_fp8_modules(cfg, quantization_ignored_layers or [])

        register_replica_groups(
            tp_size=get_tensor_model_parallel_world_size(),
            cp_size=self.cp_size,
        )

        video_in = cfg.in_channels * math.prod(cfg.patch_size)
        self.proj_in = nn.Linear(video_in, dim, bias=True)
        self.audio_proj_in = nn.Linear(cfg.audio_in_channels, dim, bias=True)
        linear_fp8 = None
        if fp8:
            from sglang_neuron.diffusion.quantization.minimax_h3_fp8_modules import (
                MiniMaxH3LinearFP8 as linear_fp8,
            )
        context_cls = linear_fp8 if "context_embedder" in fp8 else nn.Linear
        self.context_embedder = context_cls(cfg.text_dim, dim)
        self.time_proj = Timesteps(
            num_channels=cfg.freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.time_embedder = TimestepEmbedding(
            in_channels=cfg.freq_dim,
            time_embed_dim=cfg.time_embed_hidden_dim,
            out_dim=cfg.time_embed_dim,
        )
        self.rope = MiniMaxH3RotaryPosEmbed(cfg.rope_freq_dim, cfg.rope_theta)

        def leaves(block: str, names: tuple[str, ...]) -> frozenset[str]:
            return frozenset(n for n in names if f"{block}.{n}" in fp8)

        self.token_refiner = _TokenRefiner(
            cfg,
            [
                leaves(f"token_refiner.refiner_blocks.{i}", ("attn", "ff"))
                for i in range(cfg.num_refiner_layers)
            ],
        )

        self.transformer_blocks = nn.ModuleList(
            [
                MiniMaxH3Block(cfg, leaves(f"transformer_blocks.{i}", ("attn", "ff", "adaln_proj")))
                for i in range(cfg.num_layers)
            ]
        )

        self.norm_out = MiniMaxH3AdaLayerNormOut(
            hidden_size=dim, time_embed_dim=cfg.time_embed_dim, eps=cfg.final_norm_eps
        )
        if "norm_out.linear" in fp8:
            self.norm_out.linear = linear_fp8(cfg.time_embed_dim, 2 * dim)
        self.proj_out = nn.Linear(dim, video_in, bias=True)
        self.audio_proj_out = nn.Linear(dim, cfg.audio_in_channels, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        block_modulations: tuple[torch.Tensor, ...],
        return_dict: bool = True,
    ):
        """Upstream ``MiniMaxH3Transformer3DModel.forward``, with the block stack under CP.

        ``block_modulations`` is ``self.block_modulations(timestep)``, run as its own graph.
        Each rank gathers and projects only the input rows it keeps, rather than scattering
        every modality into a full packed sequence.
        """
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(
                f"`position_ids` must be (seq_len, 3), got {list(position_ids.shape)}."
            )
        seq_len = position_ids.shape[0]
        # Pad the packed sequence to a multiple of CP x LNC, so each rank's slice splits evenly
        # over its LNC cores. Rows past seq_len are zero, at position 0, and never keys.
        num_pad = -seq_len % (self.cp_size * (get_logical_nc_config() if self.cp_size > 1 else 1))
        if num_pad:
            position_ids = F.pad(position_ids, (0, 0, 0, num_pad))
        # Rank tensors, not ints, so every rank traces the same graph.
        cp_rank = 0
        if self.cp_size > 1:
            cp_rank = self.cp_group.rank_in_group_tensor.to(torch.int64)
        tp_rank = None
        if self.sequence_parallel:
            tp_rank = self.tp_coord.rank_in_group_tensor.to(torch.int64)
        # RoPE covers the CP slice attention runs on; the blocks carry `rows`, 1/TP of it under SP.
        cp_rows, rows, sp_lengths = _local_rows(
            position_ids.shape[0], position_ids.device, self.cp_size, cp_rank, self.tp_size, tp_rank
        )
        kv_valid = None
        if num_pad:
            kv_valid = (cp_rows < seq_len).to(encoder_hidden_states.dtype)[None]
        real_rows = rows.clamp(max=seq_len - 1)

        rotary_emb = self.rope(position_ids.index_select(0, cp_rows))

        text_embeds = self.context_embedder(
            encoder_hidden_states.to(self.context_embedder.bias.dtype)
        )
        text_embeds = self.token_refiner(text_embeds)
        sources = _packed_sources(text_indices, video_indices, audio_indices).index_select(
            0, real_rows
        )
        hidden_states = self._embed_rows(sources, text_embeds, hidden_states, audio_hidden_states)
        if num_pad:
            hidden_states = hidden_states * (rows < seq_len).to(hidden_states.dtype)[None, :, None]

        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))

        timestep_indices = timestep_indices.index_select(0, real_rows)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags.index_select(
            0, real_rows
        )

        for block, modulation in zip(self.transformer_blocks, block_modulations, strict=True):
            hidden_states = block(
                hidden_states,
                block.adaln_proj.split(modulation),
                adaln_indices,
                rotary_emb,
                kv_valid,
                num_pad,
                sp_lengths,
            )

        # The ranks TP-gather norm_out's rows, and each projects its CP slice's rows: no
        # collective reads the heads' output.
        hidden_states = self.norm_out(hidden_states, temb, timestep_indices).to(
            self.proj_out.weight.dtype
        )
        if self.sequence_parallel:
            hidden_states = sp_entry(
                hidden_states, self.tp_coord.device_group, self.tp_size, True, sp_lengths[0]
            )
        output = torch.cat(
            [self.proj_out(hidden_states), self.audio_proj_out(hidden_states)], dim=-1
        )
        if self.cp_size > 1:
            output = self.cp_group.all_gather(output.contiguous(), dim=1)
        video_output, audio_output = output.split(
            [self.proj_out.out_features, self.audio_proj_out.out_features], dim=-1
        )
        video_output = video_output.index_select(1, video_indices)
        audio_output = audio_output.index_select(1, audio_indices)

        if not return_dict:
            return (video_output, audio_output)
        return {"sample": video_output, "audio_sample": audio_output}

    def _embed_rows(self, sources, text_embeds, video, audio) -> torch.Tensor:
        """``cat([text_embeds, proj_in(video), audio_proj_in(audio)], dim=1)[:, sources]``,
        each projection run on the gathered rows only."""
        num_text, num_video = text_embeds.shape[1], video.shape[1]
        dtype = text_embeds.dtype
        text = text_embeds.index_select(1, sources.clamp(max=num_text - 1))
        video_rows = (sources - num_text).clamp(0, num_video - 1)
        video = self.proj_in(video.index_select(1, video_rows).to(self.proj_in.weight.dtype))
        audio_rows = (sources - num_text - num_video).clamp(0, audio.shape[1] - 1)
        audio = self.audio_proj_in(
            audio.index_select(1, audio_rows).to(self.audio_proj_in.weight.dtype)
        )
        return torch.where(
            (sources < num_text)[:, None],
            text,
            torch.where(
                (sources < num_text + num_video)[:, None], video.to(dtype), audio.to(dtype)
            ),
        )

    def block_modulations(self, timestep: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Every block's gathered AdaLN projection for ``timestep``: one ``(T, 6 * MOD * dim)``
        tensor per block, from one all-gather.

        Its own graph: inside the DiT graph the gather interleaves with the SP collectives and
        corrupts the result (NaN, no error). One tensor per block: slicing one tensor inside
        the DiT graph gives each block its own offsets, so the blocks do not share one compiled
        body and the NEFF grows ~10x, past what fits in HBM next to the VAE.
        """
        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        adalns = [block.adaln_proj for block in self.transformer_blocks]
        local = torch.cat([adaln.local(temb) for adaln in adalns], dim=-1)
        if adalns[0].num_shards > 1:
            gathered = adalns[0].gather(local, dim=0)
            return _regroup_block_columns(gathered, adalns[0].num_shards, len(adalns))
        per_block = local.reshape(local.shape[0], len(adalns), -1)
        # Own buffers, not views of one.
        return tuple(per_block[:, index].contiguous() for index in range(len(adalns)))

    def compile(self, *args, **kwargs):
        """``nn.Module.compile``, plus ``block_modulations`` as its own ``<model_name>_adaln``
        graph, whose outputs callers pass to ``forward``."""
        super().compile(*args, **kwargs)
        kwargs = dict(kwargs)
        options = kwargs.pop("options", None) or {}
        model_name = options.get("model_name", "minimax_h3_transformer")
        # From the class's method, so compiling twice does not wrap the compiled graph again.
        self.block_modulations = torch.compile(
            type(self).block_modulations.__get__(self),
            *args,
            options={**options, "model_name": f"{model_name}_adaln"},
            **kwargs,
        )

    def load_weights(
        self,
        model_name_or_path: str,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        """Rank-sharded load; parameters named as in the checkpoint need no mapping."""
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        mappings: dict[str, str | list[str]] = {}
        blocks = [
            f"token_refiner.refiner_blocks.{i}" for i in range(self.config.num_refiner_layers)
        ]
        blocks += [f"transformer_blocks.{i}" for i in range(self.config.num_layers)]
        for b in blocks:
            mappings[f"{b}.attn.qkv_proj_weight"] = [
                f"{b}.attn.{proj}.weight" for proj in ("to_q", "to_k", "to_v")
            ]
            mappings[f"{b}.attn.o_proj_weight"] = f"{b}.attn.to_out.0.weight"
            mappings[f"{b}.ff.gate_proj_weight"] = f"{b}.ff.net.0.proj.weight"
            mappings[f"{b}.ff.up_proj_weight"] = f"{b}.ff.net.0.proj.weight"
            mappings[f"{b}.ff.down_proj_weight"] = f"{b}.ff.net.2.weight"
        for i in range(self.config.num_layers):
            for kind in ("weight", "bias"):
                b = f"transformer_blocks.{i}.adaln_proj"
                mappings[f"{b}.{kind}"] = f"{b}.linear.{kind}"
        # An FP8 weight's column scales quantize from the same checkpoint weight.
        for name, _ in self.named_parameters():
            if name.endswith("scale"):
                weight = name.removesuffix("scale") + "weight"
                mappings[name] = mappings.get(weight, weight)

        # Promote the ``_keep_in_fp32_modules`` tensors (rope.inv_freq included) to FP32 before
        # the loaders capture each parameter's dtype.
        for name, tensor in [*self.named_parameters(), *self.named_buffers()]:
            if _FP32_MODULES.intersection(name.split(".")):
                tensor.data = tensor.data.float()

        logged_casts: set = set()
        for name, param in self.named_parameters():
            set_weight_loader(
                param,
                cast_weight_loader(get_weight_loader(param), param.dtype, name, logged_casts),
            )

        checkpoint = SafetensorsCheckpoint(model_name_or_path)
        load_result = checkpoint.load_sharded_pipelined(tp_rank, tp_size, self, mappings, device)
        self.load_state_dict(load_result.state_dict, strict=False, assign=True)

        for block in self.transformer_blocks:
            block.attn.update_ring_bound()
        exact = [i for i, b in enumerate(self.transformer_blocks) if not b.attn.ring_bound_holds]
        if self.cp_size > 1 and exact:
            logger.info("Blocks %s attend over gathered K/V: the ring bound does not hold.", exact)
