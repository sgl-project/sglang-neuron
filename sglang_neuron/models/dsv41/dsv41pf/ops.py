"""Row-local DSv4.1 ops as plain torch (XLA-lowerable): norms, RoPE, mHC, compressor pooling, routing.
Semantics follow hf/inference/model.py exactly (dtypes noted)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from dsv41pf.quant import act_quant_fq, rb

EPS = 1e-20  # norm_eps
HC_EPS = 1e-6
HC = 4
DIM = 5120


def rmsnorm(x, w, eps=EPS):
    """model.RMSNorm: fp32 math, output in x.dtype."""
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    y = w * (xf * torch.rsqrt(var + eps))
    return rb(y) if x.dtype == torch.bfloat16 else y.to(x.dtype)


_ACTQ = [None]
_IDENT = [None]
# with the NKI act_quant before GEMMs and rb() a plain cast the gathers are not needed (and one 2048-row shape hit a
# neuronx-cc internal error "Unexpected partition broadcast"): off unless DSV41PF_BARRIERS=1
BARRIERS = __import__("os").environ.get("DSV41PF_BARRIERS", "0") == "1"


def set_actq(fn):
    """Device: act_quant as an NKI kernel before GEMMs (DSV41PF_ACTQ_NKI=1)."""
    _ACTQ[0] = fn


def set_ident(ident):
    """A runtime arange (st['ident']) for fusion barriers in the program being traced."""
    _IDENT[0] = ident


def barrier(x):
    """x unchanged, materialized: a gather by a runtime identity index. XLA otherwise fuses the fake-quant chain into
    the consumer GEMM, which then runs ~40x slower (and not on the bf16-rounded operand; tests/bench_attn4.py)."""
    ident = _IDENT[0]
    if ident is None or x.device.type == "cpu" or not BARRIERS:
        return x
    x2 = x.reshape(-1, x.shape[-1])
    return x2.index_select(0, ident[:x2.shape[0]]).view(x.shape)


def actq(x):
    """act_quant(x) as a GEMM operand."""
    if _ACTQ[0] is not None and x.dtype == torch.bfloat16 and x.device.type != "cpu":
        return _ACTQ[0](x)
    return barrier(act_quant_fq(x))


def linear_q(x, w):
    """model.linear on an FP8 weight: act_quant(x) (fp8 block 32) then the exact-bf16 weight [in, out]; bf16 out."""
    return rb(actq(x) @ w)


# ---- RoPE (host tables) ------------------------------------------------------------------------------------------
def freqs(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    """model.precompute_freqs_cis -> (cos, sin) fp32 [seqlen, dim // 2] (host)."""
    fr = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        fr = fr / factor * (1 - smooth) + fr * smooth
    ang = torch.outer(torch.arange(seqlen), fr)
    cis = torch.polar(torch.ones_like(ang), ang)
    return cis.real.contiguous(), cis.imag.contiguous()


def rope_tables(cfg, seqlen):
    """{'base': (cos, sin), 'comp': (cos, sin)}: ratio-0 layers (theta 1e4, no YaRN) and compressing layers."""
    rd = cfg["rope_head_dim"]
    base = freqs(rd, seqlen, 0, cfg["rope_theta"], cfg["rope_factor"], cfg["beta_fast"], cfg["beta_slow"])
    comp = freqs(rd, seqlen, cfg["original_seq_len"], cfg["compress_rope_theta"], cfg["rope_factor"],
                 cfg["beta_fast"], cfg["beta_slow"])
    return {"base": base, "comp": comp}


_SWAP = {}


def _swap_mat(device):
    """[64, 64] fp32 permutation: (t @ P)[2i] = t[2i+1], (t @ P)[2i+1] = t[2i]."""
    key = str(device)
    if key not in _SWAP:
        i = torch.arange(64)
        P = torch.zeros(64, 64)
        P[i ^ 1, i] = 1.0
        _SWAP[key] = P.to(device)
    return _SWAP[key]


import os as _os

ROPE_IMPL = _os.environ.get("DSV41PF_ROPE", "full")  # full (no slice / cat) | slice


def rope(x, cos, sin, inverse=False, row_dim=0):
    if ROPE_IMPL == "full" and x.dtype == torch.bfloat16:
        return rope_full(x, cos, sin, inverse, row_dim)
    return rope_slice(x, cos, sin, inverse, row_dim)


def rope_slice(x, cos, sin, inverse=False, row_dim=0):
    """model.apply_rotary_emb on the last 64 channels (interleaved pairs), without strided (de)interleaving
    (row_dim: the dim of x the cos/sin rows run along):
    out = t * C + (t @ Pswap) * S with C = [c0, c0, c1, c1, ..], S = [-s0, s0, -s1, s1, ..] (inverse: -S): the same
    two fp32 products and one add per element as (a c - b s, a s + b c). cos/sin [rows, 32] fp32."""
    rd = cos.shape[-1] * 2
    head, tail = x[..., :-rd], x[..., -rd:]
    shape = [1] * row_dim + [cos.shape[0]] + [1] * (x.dim() - 2 - row_dim) + [rd]
    C = cos.repeat_interleave(2, -1).view(shape)
    sg = _alt_sign(rd, x.device)
    S = (sin.repeat_interleave(2, -1) * (-sg if inverse else sg)).view(shape)
    t = tail.float()
    if tail.dtype == torch.bfloat16:  # one non-zero per column: the bf16 product is exact
        sw = (tail.reshape(-1, rd) @ _swap_perm(rd, x.device, torch.bfloat16)).float().view(t.shape)
    else:
        sw = (t.reshape(-1, rd) @ _swap_perm(rd, x.device, torch.float32)).view(t.shape)
    out = t * C + sw * S
    out = rb(out) if x.dtype == torch.bfloat16 else out.to(x.dtype)
    return torch.cat([head, out], -1)


def _swap_perm(D, device, dtype):
    """[D, D] permutation (t @ P)[2i] = t[2i+1], (t @ P)[2i+1] = t[2i], built from iota (graph ops, no host data)."""
    i = torch.arange(D, device=device)
    return (i[:, None] == torch.bitwise_xor(i[None, :], 1)).to(dtype)


def _alt_sign(n, device):
    """[-1, 1, -1, 1, ...] of length n (graph ops)."""
    return (torch.arange(n, device=device) % 2).float() * 2.0 - 1.0


def rope_full(x, cos, sin, inverse=False, row_dim=0):
    """rope() without slicing or concatenation (XLA layout-friendly): out = x * C + (x @ Pswap) * S over the full
    head width, C = 1 / S = 0 outside the last 64 channels (x * 1 + finite * 0 is x exactly). x bf16 [.., D]."""
    D = x.shape[-1]
    rd = cos.shape[-1] * 2
    rows = cos.shape[0]
    one = torch.ones(rows, D - rd, dtype=torch.float32, device=x.device)
    zero = torch.zeros(rows, D - rd, dtype=torch.float32, device=x.device)
    sg = _alt_sign(rd, x.device)
    C = torch.cat([one, cos.repeat_interleave(2, -1)], -1)
    S = torch.cat([zero, sin.repeat_interleave(2, -1) * (-sg if inverse else sg)], -1)
    shape = [1] * row_dim + [rows] + [1] * (x.dim() - 2 - row_dim) + [D]
    xb = barrier(x)
    sw = (xb.reshape(-1, D) @ _swap_perm(D, x.device, torch.bfloat16)).view(x.shape).float()
    out = xb.float() * C.view(shape) + sw * S.view(shape)
    return rb(out)


def rope_ref(x, cos, sin, inverse=False):
    """model.apply_rotary_emb on the last 64 channels (interleaved pairs). cos/sin [rows, 32] fp32 broadcast over any
    middle dims of x [rows, ..., D]; returns x.dtype."""
    rd = cos.shape[-1] * 2
    head, tail = x[..., :-rd], x[..., -rd:]
    shape = [cos.shape[0]] + [1] * (x.dim() - 2) + [cos.shape[-1]]
    c, s = cos.view(shape), sin.view(shape)
    if inverse:
        s = -s
    t = tail.float().unflatten(-1, (-1, 2))
    a, b = t[..., 0], t[..., 1]
    out = torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)
    out = rb(out) if x.dtype == torch.bfloat16 else out.to(x.dtype)
    return torch.cat([head, out], -1)


# ---- mHC ---------------------------------------------------------------------------------------------------------
def hc_mixes(h, fn, scale, base, iters=20):
    """Block.hc_mixes + hc_split_sinkhorn. h [R, 4, D] bf16; fn [4D, 24] fp32 -> pre [R,4], post [R,4],
    comb [R,4,4] (fp32)."""
    x = barrier(h.flatten(1)).float()
    rs = torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    m = (x @ fn) * rs
    pre = torch.sigmoid(m[:, :HC] * scale[0] + base[:HC]) + HC_EPS
    post = 2 * torch.sigmoid(m[:, HC:2 * HC] * scale[1] + base[HC:2 * HC])
    comb = (m[:, 2 * HC:] * scale[2] + base[2 * HC:]).unflatten(-1, (HC, HC))
    comb = comb.softmax(-1) + HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    return pre, post, comb


_HC = [None]  # (front, post) NKI kernels (kernels.hc_fns) when DSV41PF_HC_NKI=1


def set_hc(fns):
    _HC[0] = fns


def hc_front(h, pre_prev, fn, scale, base, normw):
    """A sublayer's mixes + its normalized input: (x, pre_next, post, comb) = (rmsnorm(hc_pre(h, pre_prev), normw),
    *hc_mixes(h, fn, scale, base))."""
    if _HC[0] is not None and h.device.type != "cpu":
        return _HC[0][0](h, pre_prev, fn, scale, base, normw)
    pre_next, post, comb = hc_mixes(h, fn, scale, base)
    return rmsnorm(hc_pre(h, pre_prev), normw), pre_next, post, comb


def hc_pre(h, pre):
    """[R,4,D] x [R,4] -> [R,D] (fp32 sum, h.dtype out)."""
    return rb((pre.unsqueeze(-1) * h.float()).sum(1))


def hc_post(x, res, post, comb):
    """y_j = post_j x + sum_i comb[i, j] res_i  -> [R,4,D] in x.dtype."""
    if _HC[0] is not None and res.device.type != "cpu" and x.dtype == torch.bfloat16:
        return _HC[0][1](x, res, post, comb)
    # as Block.hc_post: elementwise products summed over i (no batched matmul / transpose in XLA)
    y = post.unsqueeze(-1) * x.float().unsqueeze(1) + (comb.unsqueeze(-1) * res.float().unsqueeze(2)).sum(1)
    return rb(y)


# ---- compressor (ratio 2) ----------------------------------------------------------------------------------------
def compress2(x, wkv, wgate, norm_w):
    """Compressor ratio 2 over rank-local consecutive pairs (rows 2i, 2i+1 = positions 2j, 2j+1).
    x [R, D] bf16 -> (latent [R/2, 512] bf16 (pre-RoPE), kv [R,512] fp32, score [R,512] fp32)."""
    xf = barrier(x).float()
    kv = xf @ wkv.float()
    sc = xf @ wgate.float()
    k2, s2 = kv.unflatten(0, (-1, 2)), sc.unflatten(0, (-1, 2))
    pooled = (k2 * s2.softmax(dim=1)).sum(1)
    return rmsnorm(rb(pooled), norm_w), kv, sc


# ---- MoE routing -------------------------------------------------------------------------------------------------
def route(x, gate_w, gate_b, topk=6, route_scale=1.5):
    """Gate: fp32 logits, sqrt(softplus), bias-steered top-k, normalized raw-score weights x route_scale."""
    s = F.softplus(barrier(x).float() @ gate_w).sqrt()
    idx = (s + gate_b).topk(topk, dim=-1)[1]
    w = s.gather(1, idx)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * route_scale
    return w, idx


def swiglu(g, u, limit=10.0):
    u = u.float().clamp(-limit, limit)
    g = g.float().clamp(max=limit)
    return F.silu(g) * u


_FENCE = [None]


def set_fence(fn):
    _FENCE[0] = fn


def fence(x):
    """x unchanged, after both LNC2 cores finished writing it (kernels/fence.py), before a collective reads it."""
    f = _FENCE[0]
    return x if f is None or x.device.type == "cpu" else f(x)


_FENCE_OUT = [None]


def set_fence_out(fn):
    _FENCE_OUT[0] = fn


def fence_out(y):
    """A collective's output, read only after both LNC2 cores are past the collective (kernels/fence.py): without it
    a consumer split across the cores can read rows the collective has not written yet (the buffer's zeros; seen in
    the decoder tail's window-KV all-gather)."""
    f = _FENCE_OUT[0]
    return y if f is None or y.device.type == "cpu" else f(y)


COLL_CHECK = __import__("os").environ.get("DSV41PF_COLL_CHECK") == "1"
_CHK = [None]  # [2] int64 device counter: (gathers checked, own-block rows that did not land)


def coll_out(g, x, pg):
    """All-gather output g ([G r, ...] of the local x [r, ...]): fence_out, and with DSV41PF_COLL_CHECK=1 count the
    rows of this rank's own block of g that differ from x (a sender-side read of a not yet written input) into _CHK."""
    g = fence_out(g)
    if COLL_CHECK and _CHK[0] is not None and g.device.type != "cpu":
        import torch.distributed as dist

        k = dist.get_group_rank(pg, dist.get_rank())
        r = x.shape[0]
        own = g[k * r:(k + 1) * r].reshape(r, -1)
        bad = (own != x.reshape(r, -1)).any(-1).sum().to(torch.int64)
        _CHK[0].add_(torch.stack([torch.ones_like(bad), bad]))
    return g


_KVG = [None]


def set_kv_gather(fn):
    _KVG[0] = fn


def kv_gather(comm, x):
    """World all-gather (world / rank-major row order) of KV-like rows x [r, W] (window KV, compressed rows, index
    keys): the two-stage NKI gather (CP then TP all-gather, kernels/coll_kernels.cp_tp_gather_kernel) when set, else the
    XLA collective."""
    f = _KVG[0]
    if f is None or x.device.type == "cpu" or comm.single:
        return comm.world_gather(x, 0)
    g = f(x)
    if COLL_CHECK and _CHK[0] is not None:
        import torch.distributed as dist

        k, r = dist.get_rank(), x.shape[0]
        bad = (g[k * r:(k + 1) * r] != x).any(-1).sum().to(torch.int64)
        _CHK[0].add_(torch.stack([torch.ones_like(bad), bad]))
    return g
