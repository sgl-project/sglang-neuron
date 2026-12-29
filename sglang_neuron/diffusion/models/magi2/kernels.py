# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's two NKI kernels, each with the torch form it replaces (used on the host).

- :func:`attention`: non-causal attention with MAGI-2's learned sinks, nkilib's ``attention_cte``. A sink is a logit
  that joins every row's softmax and carries no value; MAGI-2 applies it as ``out * sigmoid(lse - sink)``, the same
  thing, and ``attention_cte`` takes it as its ``sink`` input.
- :func:`routed_experts`: a rank's experts of one MoE head, nkilib's blockwise ``moe_cte`` (shard_on_i_hybrid). The
  experts' clamped SwiGLU, ``g * sigmoid(1.702 g) * (u + 1)`` with ``g <= 7`` and ``-7 <= u <= 7``, is the kernel's
  Swish (``gelu_apprx_sigmoid``: ``x * sigmoid(1.702 x)``) with an up bias of 1 and the up clamp moved by that bias
  to ``[-6, 8]`` (the kernel adds the bias before it clamps).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor

HEAD_DIM = 128
#: tokens per MoE block (the kernel runs blocks of one expert each)
MOE_BLOCK = 256
#: blocks of the kernel's static loop; the hardware's dynamic loop runs the rest
MOE_STATIC_BLOCKS = 1
#: slots per row of nkilib's indexed_flatten: divides MOE_BLOCK
_ROW = 16
GATE_LIMIT, UP_LIMIT = 7.0, 7.0



#: the routed experts' kernel: "experts" (kernels/magi2_experts.py, expert-major) or "moe_cte" (nkilib's blockwise)
MOE_KERNEL = os.environ.get("MAGI2_MOE_KERNEL", "experts")
#: tokens a block of the expert-major kernel
EXPERT_BLOCK = int(os.environ.get("MAGI2_EXPERT_BLOCK", "512"))
#: the expert kernel's block loop: 0 rolled, 1 the compiler's choice of unrolling (A/B)
EXPERT_UNROLL = int(os.environ.get("MAGI2_EXPERT_UNROLL", "0"))
#: A/B: the expert kernel's blocks pipelined (each block's scatter-add and the next block's gather under its
#: matmuls) or run whole
EXPERT_PIPELINE = int(os.environ.get("MAGI2_EXPERT_PIPELINE", "1"))
#: the MoE layers' TP gathers and reduce-scatters fused with their matmuls (FGCC, kernels/fgcc.py; LNC 2)
FGCC = os.environ.get("MAGI2_FGCC", "1") == "1"
#: the MoE router fused into one NKI kernel (kernels/magi2_experts.py ``magi2_router``)
FUSED_ROUTER = os.environ.get("MAGI2_FUSED_ROUTER", "1") == "1"
#: A/B: the mHC post update as one NKI pass (kernels/magi2_mhc.py) or as compiled torch
FUSED_MHC = os.environ.get("MAGI2_FUSED_MHC", "1") == "1"
#: A/B: the mHC pre projection and stream mix as one NKI pass (kernels/magi2_mhc.py) or as compiled torch
FUSED_MHC_PRE = os.environ.get("MAGI2_FUSED_MHC_PRE", "1") == "1"


def _device():
    from sglang_neuron.diffusion.kernels import magi2

    return magi2


def _on_host(t: Tensor) -> bool:
    return t.device.type == "cpu"


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def attention_reference(q: Tensor, k: Tensor, v: Tensor, sink: Tensor) -> Tensor:
    """q [Sq, D] (already scaled), k / v [Skv, D] bf16, sink [] fp32 -> [Sq, D] bf16."""
    s = q.float() @ k.float().T
    lse = torch.logsumexp(s, -1, keepdim=True)
    out = torch.softmax(s, -1) @ v.float()
    return (out * torch.sigmoid(lse - sink.float())).to(q.dtype)


def attention(q: Tensor, k: Tensor, v: Tensor, sink: Tensor) -> Tensor:
    """One head: q [Sq, D] bf16 scaled by ``D ** -0.5``, k / v [Skv, D] bf16, sink [1] fp32 -> [Sq, D] bf16."""
    if _on_host(q):
        return attention_reference(q, k, v, sink.reshape(()))
    return _device().attention_launch(q[None], k[None], v[None], sink.reshape(1, 1).float())[0]


# ---------------------------------------------------------------------------
# Routed experts
# ---------------------------------------------------------------------------


def swiglu7(gate: Tensor, up: Tensor) -> Tensor:
    gate, up = gate.float().clamp(max=GATE_LIMIT), up.float().clamp(-UP_LIMIT, UP_LIMIT)
    return gate * torch.sigmoid(1.702 * gate) * (up + 1)


def routed_experts_reference(x: Tensor, affinities: Tensor, gate_up: Tensor, down: Tensor) -> Tensor:
    """x [T, H] bf16; affinities [T, E] fp32 (zero where not routed); gate_up [E, H, 2, I]; down [E, I, H] ->
    ``sum_e affinities[:, e] * down[e](swiglu7(x gate[e], x up[e]))`` [T, H] fp32."""
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for e in range(affinities.shape[1]):
        rows = affinities[:, e].nonzero().flatten()
        if rows.numel() == 0:
            continue
        xe = x.index_select(0, rows)
        hidden = swiglu7(xe @ gate_up[e, :, 0], xe @ gate_up[e, :, 1]).to(x.dtype)
        out.index_add_(0, rows, (hidden @ down[e]).float() * affinities.index_select(0, rows)[:, e:e + 1])
    return out


def _chunk(tokens: int, limit: int) -> int:
    """find_nonzero_indices' token chunk: the largest multiple of 128 that divides ``tokens`` (a multiple of
    MOE_BLOCK) and fits ``limit`` (one chunk and its indices must fit an SBUF partition)."""
    return max(c for c in range(128, min(tokens, limit) + 1, 128) if tokens % c == 0)


def _cumsum(t: Tensor, tile: int = 128) -> Tensor:
    """Cumulative sum over the rows of a 2-D tensor as tile-local lower-triangular matmuls plus tile offsets."""
    t = t.float()
    rows = t.shape[0]
    tiles = (rows + tile - 1) // tile
    x = F.pad(t, (0, 0, 0, tiles * tile - rows)).reshape(tiles, tile, -1)
    within = torch.matmul(torch.tril(torch.ones(tile, tile, device=t.device)), x)
    offset = torch.tril(torch.ones(tiles, tiles, device=t.device), diagonal=-1) @ within[:, -1, :]
    return (within + offset[:, None, :]).reshape(tiles * tile, -1)[:rows]


def routed_experts(x: Tensor, affinities: Tensor, gate_up: Tensor, down: Tensor, gate_up_bias: Tensor,
                   down_bias: Tensor, top_k: int) -> Tensor:
    """This rank's experts of one head over every token: [T, H] (fp32 on the host, x's dtype on the device).

    x [T, H] bf16; affinities [T, E] fp32, zero for the experts a token was not routed to; gate_up [E, H, 2, I];
    down [E, I, H]; gate_up_bias [E, 2, I] (0 gate, 1 up); down_bias [E, H] zeros; top_k: the experts a token takes
    over every rank. The kernel pays for the routed
    tokens, not for a static capacity: it runs a static loop over the first block and the hardware's dynamic loop
    over the rest while ``conditions`` holds 1."""
    if _on_host(x):
        return routed_experts_reference(x, affinities, gate_up, down)
    if MOE_KERNEL == "experts":
        return _expert_major(x, affinities, gate_up, down, top_k)
    from sglang_neuron.ops.moe.moe_blockwise import _MAX_CHUNK, _mapping_by_kernels

    tokens, local = affinities.shape
    padded = (tokens + MOE_BLOCK - 1) // MOE_BLOCK * MOE_BLOCK
    # every route in full blocks (a token takes at most top_k of the experts), plus a partial block for every expert
    # but one
    blocks = (tokens * min(top_k, local) + MOE_BLOCK - 1) // MOE_BLOCK + local - 1
    selected = (F.pad(affinities, (0, 0, 0, padded - tokens)) != 0).to(torch.float32)
    token_position_to_id, block_to_expert = _mapping_by_kernels(
        selected, local, local, False, blocks, MOE_BLOCK, padded, _chunk(padded, _MAX_CHUNK), _ROW, None)
    used = _cumsum(torch.floor((selected.sum(0) + MOE_BLOCK - 1) / MOE_BLOCK).unsqueeze(1))[-1]
    conditions = (torch.arange(blocks + 1, device=x.device, dtype=torch.float32) < used).to(torch.int32)
    weights = affinities.to(x.dtype).reshape(-1, 1)
    return _device().experts_launch(
        conditions, x, weights, gate_up, down, gate_up_bias, down_bias, token_position_to_id.to(torch.int32),
        block_to_expert.to(torch.int32).reshape(-1, 1))


def _expert_major(x: Tensor, affinities: Tensor, gate_up: Tensor, down: Tensor, top_k: int) -> Tensor:
    """:func:`routed_experts` on the expert-major kernel (kernels/magi2_experts.py), which reads each expert's tokens
    from nkilib's ``find_nonzero_indices`` and runs them in blocks of ``EXPERT_BLOCK``."""
    from sglang_neuron.ops.moe.moe_blockwise import _MAX_CHUNK, _find_nonzero_indices
    from sglang_neuron.backend.stack import wrap_nki
    from sglang_neuron.utils.hardware_config import get_logical_nc_config

    tokens, local = affinities.shape
    block = EXPERT_BLOCK
    if tokens % block:
        raise ValueError(f"{tokens} rows are not a multiple of the expert block {block}")
    selected = (affinities != 0).to(torch.float32)
    indices, per_expert = wrap_nki(_find_nonzero_indices)[get_logical_nc_config()](
        input_tensor=selected, col_start_id=torch.zeros(1, dtype=torch.int32, device=x.device), n_cols=local,
        chunk_size=_chunk(tokens, _MAX_CHUNK))
    blocks = torch.div(per_expert.reshape(1, -1).to(torch.int32) + (block - 1), block, rounding_mode="floor")
    block_end = blocks + torch.arange(local, device=x.device, dtype=torch.int32)[None] * (tokens // block)
    # the blocks, and one of padding for the pipeline's prefetch past the last
    padded = torch.nn.functional.pad(indices.reshape(-1, block).to(torch.int32), (0, 0, 0, 1), value=-1)
    out0, out1 = _device().routed_experts_launch(
        x, affinities, gate_up, down, padded, block_end.to(torch.int32), block=block, gate_limit=GATE_LIMIT,
        up_limit=UP_LIMIT, unroll=EXPERT_UNROLL, pipeline=EXPERT_PIPELINE)
    return (out0 + out1).to(x.dtype)


def router_threshold(biased: Tensor, top_k: int) -> Tensor:
    """The ``top_k``-th largest value of each row of ``biased`` [T, E] fp32: [T, 1]."""
    if _on_host(biased) or biased.shape[0] % 128 or top_k > 8:
        return torch.topk(biased, top_k, dim=-1).values[:, -1:]
    return _device().router_threshold_launch(biased.contiguous(), top_k=top_k)


def split_router_weight(router: Tensor) -> Tensor:
    """The fused router's weights: router [E, D] fp32 -> [D, 2 E] bf16, its bf16 rounding and the rest."""
    hi = router.float().to(torch.bfloat16)
    lo = (router.float() - hi.float()).to(torch.bfloat16)
    return torch.cat([hi, lo]).T.contiguous()


def split_mhc_weight(proj: Tensor) -> Tensor:
    """The fused mHC pre's weights: proj [O, K] fp32 -> [K, 2 O] bf16, its bf16 rounding and the rest."""
    hi = proj.float().to(torch.bfloat16)
    lo = (proj.float() - hi.float()).to(torch.bfloat16)
    return torch.cat([hi, lo], 0).T.contiguous()


def mhc_pre(s: Tensor, w_t: Tensor | None, masks: list[Tensor], bias: Tensor, eps: float):
    """The fused mHC pre pass (kernels/magi2_mhc.py): s [r, n, c] bf16 -> (h [r, 2 n + n n] fp32, the logits;
    mixed [r, c] bf16), or None (on the host, without the split weights, or with the A/B flag off)."""
    if not FUSED_MHC_PRE or w_t is None or _on_host(s):
        return None
    r, n, c = s.shape
    m = w_t.shape[1] // 2 // bias.shape[0]
    mk = torch.cat(masks[:m], 1) if m > 1 else torch.ones(r, 1, dtype=torch.float32, device=s.device)
    return _device().mhc_pre_launch(s.reshape(r, n * c).contiguous(), w_t, mk.contiguous(),
                                    bias.float().reshape(1, -1).contiguous(), eps=eps)


def mhc_post(s: Tensor, out: Tensor, h_post: Tensor, h_res: Tensor) -> Tensor | None:
    """The fused mHC post update (kernels/magi2_mhc.py): s [r, n, c] bf16, out [r, c], h_post [r, n], h_res
    [r, n, n] -> [r, n, c] bf16; None where the torch form runs (the host, or the A/B switch)."""
    if not FUSED_MHC or _on_host(s) or s.dtype != torch.bfloat16:
        return None
    r, n, c = s.shape
    y = _device().mhc_post_launch(s.reshape(r, n * c).contiguous(), out.contiguous(),
                                  h_post.to(s.dtype).contiguous(), h_res.to(s.dtype).reshape(r, n * n).contiguous())
    return y.view(r, n, c)


def router(uh: Tensor, weight: Tensor, bias: Tensor, quarter_cols: Tensor, top_k: int, route_scale: float) -> Tensor:
    """The fused router (kernels/magi2_experts.py ``magi2_router``): uh [T, D] bf16, weight from
    :func:`split_router_weight`, bias [E] fp32, quarter_cols [1, E] fp32 (1 on this rank's quarter) -> this rank's
    quarter's normalized routed scores [T, E / 4] fp32."""
    return _device().router_launch(uh.contiguous(), weight, bias.reshape(1, -1).float(), quarter_cols, top_k=top_k,
                                   route_scale=float(route_scale))


# ---------------------------------------------------------------------------
# FGCC: TP collectives fused with their matmuls
# ---------------------------------------------------------------------------


def _tp_groups() -> tuple:
    from sglang_neuron.diffusion.models.magi2 import mesh

    return tuple(tuple(g) for g in mesh.tp_groups())


def gather_matmul(x: Tensor, w: Tensor, ring: Tensor) -> Tensor:
    """``all_gather_tp(x) @ w``: x [r, K] bf16, w [K, N] bf16, ring [1, TP] int32 (this rank's index in its TP
    group, then the ranks after it) -> [TP * r, N] bf16, the rows in the TP group's order."""
    return _device().gather_matmul_launch(x, w, groups=_tp_groups(), ring_ranks=ring)


def matmul_scatter(a: Tensor, w: Tensor) -> Tensor:
    """``reduce_scatter_tp(a @ w)``: a [TP * r, K] bf16, w [K, N] bf16 -> [r, N] bf16."""
    return _device().matmul_scatter_launch(a, w, groups=_tp_groups(), padded_rows=a.shape[0])

