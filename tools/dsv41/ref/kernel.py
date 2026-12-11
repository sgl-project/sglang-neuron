"""Pure-torch (CPU) drop-in for DeepSeek-V4.1 inference/kernel.py (tilelang). Same signatures and semantics:
ue8m0 power-of-two scales, simulated FP8/FP4 quant-dequant, FP32 accumulation. Used as the golden reference
for the trn2 port (model.py imports `kernel` from sys.path; put this directory first)."""
import torch

FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _pow2_ceil(x):
    # fast_round_scale: 2^ceil(log2(x)) exactly via frexp (x>0)
    m, e = torch.frexp(x)
    e = torch.where(m == 0.5, e - 1, e)  # exact power of two stays
    return torch.ldexp(torch.ones_like(x), e)


def round_fp4(x):
    """RNE onto the e2m1 grid (input already clamped to [-6, 6])."""
    a = x.abs()
    g = FP4_GRID.to(x.device)
    hi = torch.bucketize(a, g).clamp(max=7)  # first grid >= a
    lo = (hi - 1).clamp(min=0)
    gl, gh = g[lo], g[hi]
    dl, dh = a - gl, gh - a
    # tie -> even code (code index parity)
    pick_hi = (dh < dl) | ((dh == dl) & (hi % 2 == 0))
    r = torch.where(pick_hi, gh, gl)
    return torch.copysign(r, x)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    N = x.size(-1)
    assert N % block_size == 0
    xf = x.float().unflatten(-1, (-1, block_size))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = _pow2_ceil(amax / 448.0) if scale_fmt is not None else amax / 448.0
    q = (xf / s).clamp(-448, 448).to(torch.float8_e4m3fn)
    if inplace:
        y = (q.float() * s).flatten(-2).to(x.dtype)
        x.copy_(y)
        return x
    return q.flatten(-2), s.squeeze(-1)  # fp32 (exact powers of two)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    N = x.size(-1)
    assert N % block_size == 0
    xf = x.float().unflatten(-1, (-1, block_size))
    amax = xf.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        amax = amax.clamp_min(6 * 2.0**-9)
        s = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp_min(6 * 2.0**-126)
        s = _pow2_ceil(amax / 6.0)
    q = round_fp4((xf / s).clamp(-6, 6))
    if inplace:
        x.copy_((q * s).flatten(-2).to(x.dtype))
        return x
    raise NotImplementedError("packed fp4 output not needed by the reference path")


def _deq_fp8_weight(b, b_s, block):
    N, K = b.shape
    w = b.float()
    s = b_s.float()
    s = s.repeat_interleave(block, 0)[:N].repeat_interleave(block, 1)[:, :K]
    return w * s


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    K = a.size(-1)
    A = a.float().unflatten(-1, (-1, block_size)) * a_s.float().unsqueeze(-1)
    W = getattr(b, "_deq_cache", None)
    if W is None:
        W = _deq_fp8_weight(b, b_s, block_size)
        try:
            b._deq_cache = W  # dense weights are reused every step; experts use fp4_gemm (no cache)
        except Exception:
            pass
    c = A.flatten(-2) @ W.t()
    return c.to(torch.get_default_dtype())


def _deq_fp4_weight(b, b_s):
    u = b.view(torch.uint8)
    t = FP4_TABLE.to(u.device)
    w = torch.stack([t[(u & 0x0F).long()], t[(u >> 4).long()]], -1).flatten(-2)
    return w * b_s.float().repeat_interleave(32, -1)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    A = a.float().unflatten(-1, (-1, act_block_size)) * a_s.float().unsqueeze(-1)
    W = _deq_fp4_weight(b, b_s)
    c = A.flatten(-2) @ W.t()
    return c.to(torch.get_default_dtype())


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """q [b,m,h,d] bf16, kv [b,n,d] bf16, topk_idxs [b,m,k] int (-1 = none). Online-softmax kernel semantics:
    probabilities are cast to bf16 before the PV product; the sink adds exp(sink - max) to the denominator."""
    b, m, h, d = q.shape
    k = topk_idxs.size(-1)
    idx = topk_idxs.long()
    valid = idx >= 0
    g = torch.gather(kv.unsqueeze(1).expand(b, m, kv.size(1), d), 2,
                     idx.clamp_min(0).unsqueeze(-1).expand(b, m, k, d)).float()  # [b,m,k,d]
    g = g * valid.unsqueeze(-1)
    s = torch.einsum("bmhd,bmkd->bmhk", q.float(), g) * softmax_scale
    s = s.masked_fill(~valid.unsqueeze(2), float("-inf"))
    mx = s.amax(-1, keepdim=True).clamp_min(-1e30)
    p = torch.exp(s - mx)
    denom = p.sum(-1, keepdim=True) + torch.exp(attn_sink.float().view(1, 1, h, 1) - mx)
    o = torch.einsum("bmhk,bmkd->bmhd", p.to(torch.bfloat16).float(), g) / denom
    return o.to(q.dtype)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
