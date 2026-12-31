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


#: K / V blocks of the blocked attention (one an SP rank's worth of rows: Lp / 8, which fits SBUF up to 720p)
ATTENTION_BLOCKS = 8
#: the blocked attention's offset band: how far above c a score may go (fp32 sums of up to ~2.3e5 keys of
#: exp(s - c) * |v| stay far from overflow), and how far c sits above the row's own score
OVER_MARGIN, SELF_MARGIN = 60.0, 2.0


def key_bound(k_norm: Tensor, head_dim: int, margin: float = 1.01) -> float:
    """B_k >= every key's norm: the keys are ``rms(k) * w`` (sum of squares of rms(k) = D) and RoPE rotates
    feature pairs, so ``||k|| <= sqrt(D) * max|w|`` (over every modality's weight); ``margin`` covers the bf16
    rounding of k."""
    return float(k_norm.float().abs().max()) * head_dim ** 0.5 * margin


def _row_offset(q: Tensor, k: Tensor, k_bound: Tensor) -> Tensor:
    """The per-row offset c [L, 1] fp32 the blocked kernel subtracts before the exp, in place of the row's running
    max: ``max(s_ii + SELF_MARGIN, ||q_i|| * B_k - OVER_MARGIN)`` (q [L, D], k [L, D], row i's own key k_i). No
    score exceeds c by more than OVER_MARGIN (Cauchy-Schwarz), and the row's largest score is at least s_ii, at most
    SELF_MARGIN below c, so ``exp(s - c)`` neither overflows the fp32 sums nor underflows."""
    s_self = (q.float() * k.float()).sum(-1, keepdim=True)
    cb = q.float().pow(2).sum(-1, keepdim=True).sqrt() * k_bound.float()
    return torch.maximum(s_self + SELF_MARGIN, cb - OVER_MARGIN)


def blocked_attention(q: Tensor, k: Tensor, v: Tensor, keep: Tensor, sink: Tensor, k_bound: Tensor,
                      n_pad: Tensor) -> Tensor:
    """One head over a long sequence (kernels/magi2_attention.py): q [L, D] bf16 scaled by ``D ** -0.5``; k / v
    [L, D] bf16 in the same row order as q (any order: no causal mask) with the padding rows zeroed; keep [L, 1]
    (1 on a real key); sink [1] fp32; k_bound [1] fp32 (>= every key's norm); n_pad [1, 1] fp32 (the padding rows)
    -> [L, D] bf16."""
    from sglang_neuron.utils.hardware_config import get_logical_nc_config

    L, D = q.shape
    if _on_host(q):
        real = keep.reshape(-1) > 0
        return attention_reference(q, k[real], v[real], sink.reshape(()))
    groups, n = get_logical_nc_config(), ATTENTION_BLOCKS
    c = _row_offset(q, k, k_bound)  # [L, 1]: row i's own key is k row i
    kb = k.view(n, L // n, D).transpose(1, 2).contiguous()
    vb = v.view(n, L // n, D).contiguous()
    pieces = _attention_pieces(L, groups)
    rows = L // pieces  # one launch's query rows, split into the row groups
    out = []
    for i in range(pieces):
        qp, cp = q[i * rows:(i + 1) * rows], c[i * rows:(i + 1) * rows]
        q_t = qp.view(groups, rows // groups, D).transpose(1, 2).contiguous()
        c_t = cp.view(groups, rows // groups).to(torch.bfloat16)
        fix = torch.exp(sink.float().reshape(()) - c_t.float())
        o = _device().blocked_attention_launch(q_t, kb, vb, c_t, fix, n_pad.float(), roll=-1)  # [rows / G, G * D]
        out.append(o.view(rows // groups, groups, D).transpose(0, 1).reshape(rows, D))
    return out[0] if pieces == 1 else torch.cat(out)


#: query rows one core of a blocked-attention launch takes at most. Measured at 720p (113664 rows a core in one
#: launch): rows up to 46848 exact, from 48128 on wrong (rel. error ~8, static and rolled blocks alike), so longer
#: sequences take several launches (each reads every key / value block again).
BLOCKED_ROWS_PER_CORE = 32768


def _attention_pieces(rows: int, groups: int) -> int:
    """The fewest launches that keep a core's query rows within BLOCKED_ROWS_PER_CORE, each a multiple of 128."""
    for pieces in range(1, rows // (groups * 128) + 1):
        if rows % (pieces * groups * 128) == 0 and rows // (pieces * groups) <= BLOCKED_ROWS_PER_CORE:
            return pieces
    raise ValueError(f"{rows} query rows do not split into launches of at most {BLOCKED_ROWS_PER_CORE} rows a core")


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


#: FP8 (e4m3) weights' largest magnitude: Trn2's e4m3 (``nl.float8_e4m3``) has no 448; below 240 its bits are
#: torch's ``float8_e4m3fn``'s
FP8_MAX = 240.0


def quantize_fp8(w: Tensor, dim: int) -> tuple[Tensor, Tensor]:
    """w -> (FP8 w, fp32 scale with ``dim`` reduced): one scale per slice along ``dim`` (an output channel's
    inputs), its largest magnitude to ``FP8_MAX``."""
    scale = w.float().abs().amax(dim, keepdim=True).clamp_min(1e-12) / FP8_MAX
    return (w.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale.squeeze(dim).contiguous()


def quantize_experts(gate_up: Tensor, down: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """FP8 expert weights, a scale per output channel: gate_up [E, H, 2, I] -> (q [E, H, 2, I] fp8, scale [E, 2, I]
    fp32); down [E, I, H] -> (q [E, I, H] fp8, scale [E, H] fp32). The offline checkpoint (convert_fp8.py) holds the
    same numbers."""
    gu_q, gu_s = quantize_fp8(gate_up, 1)
    dn_q, dn_s = quantize_fp8(down, 1)
    return gu_q, gu_s, dn_q, dn_s


def kernel_scale_layout(gate_up_scale: Tensor) -> Tensor:
    """gate_up's scales [E, 2, I] -> the expert kernel's [E, 128, I / 128, 2] (a partition's scales contiguous)."""
    E, _, I = gate_up_scale.shape
    return gate_up_scale.view(E, 2, I // 128, 128).permute(0, 3, 2, 1).contiguous()


def dequantize_experts(gu_q: Tensor, gu_s: Tensor, dn_q: Tensor, dn_s: Tensor) -> tuple[Tensor, Tensor]:
    """:func:`quantize_experts`'s weights back in fp32 (the host's form)."""
    return gu_q.float() * gu_s[:, None], dn_q.float() * dn_s[:, None]


def routed_experts(x: Tensor, affinities: Tensor, gate_up: Tensor, down: Tensor, gate_up_scale: Tensor | None = None,
                   down_scale: Tensor | None = None) -> Tensor:
    """This rank's experts of one head over every token: [T, H] (fp32 on the host, x's dtype on the device).

    x [T, H] bf16; affinities [T, E] fp32, zero for the experts a token was not routed to; gate_up [E, H, 2, I];
    down [E, I, H]; with the scales, gate_up and down are FP8 (:func:`quantize_experts`), gate_up_scale [E, 2, I] on
    the host and in :func:`kernel_scale_layout` on the device."""
    if _on_host(x):
        if gate_up_scale is not None:
            if gate_up.dtype == torch.uint8:
                gate_up, down = gate_up.view(torch.float8_e4m3fn), down.view(torch.float8_e4m3fn)
            gate_up, down = dequantize_experts(gate_up, gate_up_scale, down, down_scale)
            x = x.float()
        return routed_experts_reference(x, affinities, gate_up, down)
    return _expert_major(x, affinities, gate_up, down, gate_up_scale, down_scale)


#: the bytes a partition gives find_nonzero_indices' index init: past one chunk it sets its whole [columns, T]
#: output to -1 in one SBUF tile, (columns / LNC) * T / 128 int32 a partition (720p: 32 columns, 227 KB > SBUF)
NONZERO_INIT_BYTES = 64 * 1024


def _nonzero_columns(tokens: int, local: int) -> int:
    """The experts (columns) a find_nonzero_indices call takes: all of them (540p), or for long sequences the most
    (a power of two dividing ``local``) whose -1 init fits NONZERO_INIT_BYTES (it is per LNC shard: half of them)."""
    cols = local
    while cols > 2 and cols % 2 == 0 and (cols // 2) * (tokens // 128) * 4 > NONZERO_INIT_BYTES:
        cols //= 2
    return cols


def _expert_major(x: Tensor, affinities: Tensor, gate_up: Tensor, down: Tensor, gate_up_scale: Tensor | None = None,
                  down_scale: Tensor | None = None) -> Tensor:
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
    find = wrap_nki(_find_nonzero_indices)[get_logical_nc_config()]
    cols = _nonzero_columns(tokens, local)
    found = [find(input_tensor=selected, col_start_id=torch.full((1,), c, dtype=torch.int32, device=x.device),
                  n_cols=cols, chunk_size=_chunk(tokens, _MAX_CHUNK)) for c in range(0, local, cols)]
    indices, per_expert = (found[0] if len(found) == 1 else
                           (torch.cat([f[0] for f in found]), torch.cat([f[1] for f in found])))
    blocks = torch.div(per_expert.reshape(1, -1).to(torch.int32) + (block - 1), block, rounding_mode="floor")
    block_end = blocks + torch.arange(local, device=x.device, dtype=torch.int32)[None] * (tokens // block)
    # the blocks, and one of padding for the pipeline's prefetch past the last
    padded = torch.nn.functional.pad(indices.reshape(-1, block).to(torch.int32), (0, 0, 0, 1), value=-1)
    if gate_up.dtype == torch.float8_e4m3fn:
        gate_up, down = gate_up.view(torch.uint8), down.view(torch.uint8)  # the kernel reads them as Trn2 e4m3
    out0, out1 = _device().routed_experts_launch(
        x, affinities, gate_up, down, padded, block_end.to(torch.int32), block=block, gate_limit=GATE_LIMIT,
        up_limit=UP_LIMIT, gate_up_scale=gate_up_scale, down_scale=down_scale)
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


def gather_matmul_f8(x: Tensor, w: Tensor, scale: Tensor, ring: Tensor) -> Tensor:
    """:func:`gather_matmul` on the FP8 double-row matmul: w [K, N] uint8 (e4m3 bits), scale [1, N] fp32 (each
    column's dequant scale); the rows quantize to e4m3 per row inside the kernel."""
    return _device().gather_matmul_f8_launch(x, w, scale, groups=_tp_groups(), ring_ranks=ring)


def matmul_scatter(a: Tensor, w: Tensor) -> Tensor:
    """``reduce_scatter_tp(a @ w)``: a [TP * r, K] bf16, w [K, N] bf16 -> [r, N] bf16."""
    return _device().matmul_scatter_launch(a, w, groups=_tp_groups(), padded_rows=a.shape[0])

