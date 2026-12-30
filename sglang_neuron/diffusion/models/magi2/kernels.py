# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's NKI kernels on the device, each with the torch form it replaces (used on the host).

- :func:`attention`: non-causal attention with MAGI-2's learned sinks, nkilib's ``attention_cte``. A sink is a logit
  that joins every row's softmax and carries no value; MAGI-2 applies it as ``out * sigmoid(lse - sink)``, the same
  thing, and ``attention_cte`` takes it as its ``sink`` input.
- :func:`routed_experts`: a rank's experts of one MoE head, expert-major (kernels/magi2_experts.py): each expert's
  weights load once and stay in SBUF while its token blocks stream through.
- :func:`router`: the MoE router of one head in one kernel.
- :func:`mhc_pre` / :func:`mhc_post`: the hyper-connection updates, each one pass over the streams
  (kernels/magi2_mhc.py).
- :func:`gather_matmul` / :func:`matmul_scatter`: FGCC, the TP all-gather / reduce-scatter fused with the matmul.
"""

from __future__ import annotations

import torch
from torch import Tensor

HEAD_DIM = 128
GATE_LIMIT, UP_LIMIT = 7.0, 7.0
#: tokens a block of the expert kernel
EXPERT_BLOCK = 512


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


def attention(q: Tensor, k: Tensor, v: Tensor, sink: Tensor, tail: int, tail_used: Tensor) -> Tensor:
    """One head: q [Sq, D] bf16 scaled by ``D ** -0.5``, k / v [Skv, D] bf16, sink [1] fp32 -> [Sq, D] bf16. The
    valid keys are the first ``Skv - tail`` and the first ``tail_used`` ([1] int32, a runtime input) of the last
    ``tail``."""
    head = k.shape[0] - tail
    if _on_host(q):
        valid = head + int(tail_used.reshape(-1)[0])
        return attention_reference(q, k[:valid], v[:valid], sink.reshape(()))
    return _device().attention_launch(q[None], k[None, :head], v[None, :head], k[None, head:], v[None, head:],
                                      tail_used.reshape(1).to(torch.int32), sink.reshape(1, 1).float())[0]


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
    EXPERT_BLOCK) and fits ``limit`` (one chunk and its indices must fit an SBUF partition)."""
    return max(c for c in range(128, min(tokens, limit) + 1, 128) if tokens % c == 0)


def routed_experts(x: Tensor, affinities: Tensor, gate_up: Tensor, down: Tensor) -> Tensor:
    """This rank's experts of one head over every token: [T, H] (fp32 on the host, x's dtype on the device).

    x [T, H] bf16; affinities [T, E] fp32, zero for the experts a token was not routed to; gate_up [E, H, 2, I];
    down [E, I, H]."""
    if _on_host(x):
        return routed_experts_reference(x, affinities, gate_up, down)
    return _expert_major(x, affinities, gate_up, down)


def _expert_major(x: Tensor, affinities: Tensor, gate_up: Tensor, down: Tensor) -> Tensor:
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
        up_limit=UP_LIMIT)
    return (out0 + out1).to(x.dtype)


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
    mixed [r, c] bf16), or None on the host (no split weights)."""
    if w_t is None or _on_host(s):
        return None
    r, n, c = s.shape
    m = w_t.shape[1] // 2 // bias.shape[0]
    mk = torch.cat(masks[:m], 1) if m > 1 else torch.ones(r, 1, dtype=torch.float32, device=s.device)
    return _device().mhc_pre_launch(s.reshape(r, n * c).contiguous(), w_t, mk.contiguous(),
                                    bias.float().reshape(1, -1).contiguous(), eps=eps)


def mhc_post(s: Tensor, out: Tensor, h_post: Tensor, h_res: Tensor) -> Tensor | None:
    """The fused mHC post update (kernels/magi2_mhc.py): s [r, n, c] bf16, out [r, c], h_post [r, n], h_res
    [r, n, n] -> [r, n, c] bf16; None where the torch form runs (the host)."""
    if _on_host(s) or s.dtype != torch.bfloat16:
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

