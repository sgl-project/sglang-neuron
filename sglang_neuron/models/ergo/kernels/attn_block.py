# SPDX-License-Identifier: Apache-2.0
"""Ergo attention for one attention-TP rank and one query block (NKI, LNC1).

    out_partial[L, H] = o_proj_shard( attention(rope?(qnorm(x Wq)), rope?(knorm(x Wk)), x Wv) )   fp32

One rank holds one KV head and its ``nq`` = 8 query heads (TP8 over the 64/8 heads); the call covers ``L`` query
tokens (the rank's CP block, positions ``pos0 .. pos0 + L - 1``) against a prior (the tokens before the block,
``prior_len`` of them at run time) plus the block itself, causal.

* local layer (``rope=True``, ``window`` = 512): interleaved-pair RoPE on all 128 dims of q and k (the reference's
  complex form: (x0 + i x1)(cos + i sin) in fp32 from the bf16 normed values, rounded to bf16), sliding window: key j
  is visible to query i iff i - 511 <= j <= i (attention_cte sliding_window = 512 counts the diagonal). The prior only
  needs the 511 tokens before the block.
* global layer (``rope=False``, ``window`` = 0): NoPE, full causal; the prior is every earlier token.

Numerics follow the reference model: projections leave the PE in bf16, q/k
RMSNorm in fp32 with fp32 weights -> bf16, RoPE fp32 -> bf16, softmax fp32 (attention_cte; its probabilities are
bf16 before P.V), attention output bf16, o_proj accumulates in fp32 and is returned fp32 so the TP reduction rounds
once (the reference's o_proj is one bf16 GEMM over all 8192 inputs).

Inputs:
  x          [L, H] bf16       attention-normed rows of the block
  w_qkv      [H, (nq + 2) d]   bf16, this rank's q heads | k | v columns (x @ w)
  q_norm_w, k_norm_w [1, d]    fp32
  cos, sin   [L, d/2] fp32     angles of positions pos0 + t (unused when rope=False)
  k_prior    [1, d, S] bf16    K^T of the prior tokens (oldest first; the last prior_len columns are used... the
                               FIRST prior_len columns, attention_cte's prefix-caching convention)
  v_prior    [1, S, d] bf16
  prior_len  [1, 1] int32      prior tokens (<= S); they immediately precede the block
  w_o        [nq d, H] bf16    this rank's rows of o_proj (x @ w)
Returns (out [L, H] fp32, k_blk [1, d, L] bf16 (K^T, post norm/RoPE), v_blk [1, L, d] bf16).
"""
import nki
import nki.isa as nisa
import nki.language as nl

import os as _os

import sglang_neuron.models.qwen35.kernels.giga.core.attention.attention_cte as _acte
from sglang_neuron.models.qwen35.kernels.giga.core.attention.attention_cte import _attention_cte

from .page_attn import kstat_finish, kstat_page, kstat_setup

# attention_cte's compiler-placed arithmetic on fixed engines: the same call then gives the same bits in every Ergo
# program (the chunk, the resume spans), which the position-aligned resume attention relies on
# (kernels/layer.py ALIGN). ERGO_ATTN_PIN_ENGINES=0 at compile time: the compiler's choice.
_acte.PIN_ENGINES = _os.environ.get("ERGO_ATTN_PIN_ENGINES", "1") == "1"
_acte.SB_ACCUM = _os.environ.get("ERGO_ATTN_SB_ACCUM", "0") == "1"
_acte.NO_VECTOR_EXP = _os.environ.get("ERGO_ATTN_NO_VEXP", "1") == "1"
_acte.NO_EXP_CHAIN = _os.environ.get("ERGO_ATTN_EXP_CHAIN", "0") != "1"
TAKE_STATIC = _os.environ.get("ERGO_TAKE_STATIC", "0") == "1"

P = 128
MCH = 512
BANK = 2048
TB = 512


def attn_proj_body(x, w_qkv, q_norm_w, k_norm_w, cos, sin, rope, eps, tag="ab", k_tm=False, after_tail=None,
                   xT_src=None):
    """Phase A: projections, q/k RMSNorm, RoPE -> (q [nq, L, d], k_blk, v_blk [1, L, d]) bf16 HBM; k_blk is K^T
    [1, d, L], or token-major [1, L, d] with ``k_tm`` (the layout the KV stores and gathered priors use).
    after_tail(k_blk, v_blk): called (program order) as soon as the last token block's K and V are written: that block
    runs first, its K / V column chunk first (the same matmuls and stores, reordered), so the caller's halo exchange
    of the tail K / V overlaps the rest of the projections.
    xT_src (xTg, L, H, Tr): x already transposed by its source ranks (layer.py XT_SRC): rows 128 r .. 128 r + 127 of
    xTg hold rank r's [k, (h1, token)] for its Tr tokens (L = 8 Tr), loaded instead of x and its PE transposes (the
    same xT bytes)."""
    L, H = x.shape if x is not None else (xT_src[1], xT_src[2])
    d = q_norm_w.shape[1]
    NQKV = w_qkv.shape[1]
    nq = NQKV // d - 2
    nd = nq * d
    H1 = H // P
    half = d // 2
    bf16, f32 = nl.bfloat16, nl.float32
    TBk = min(TB, L)
    NT = TBk // P
    chunks = []  # (col0, width)
    c0 = 0
    while c0 < NQKV:
        chunks.append((c0, min(MCH, NQKV - c0)))
        c0 += MCH

    q_hbm = nl.ndarray((nq, L, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_q")
    k_blk = nl.ndarray((1, L, d) if k_tm else (1, d, L), dtype=bf16, buffer=nl.private_hbm, name=tag + "_k")
    v_blk = nl.ndarray((1, L, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_v")

    # ---------------- A: projections, q/k norm, RoPE ----------------
    wnq = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
    wnk = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wnq, src=q_norm_w.ap(pattern=[[0, P], [1, d]], offset=0))
    nisa.dma_copy(dst=wnk, src=k_norm_w.ap(pattern=[[0, P], [1, d]], offset=0))
    order = list(range(L // TBk))
    kv_c = [c for c in chunks if c[0] <= nq * d < c[0] + c[1]]
    if after_tail is not None:
        assert k_tm and kv_c and kv_c[0][0] + kv_c[0][1] >= (nq + 2) * d, "after_tail: one chunk holding K and V"
        order = order[::-1]
        chunks = kv_c + [c for c in chunks if c not in kv_c]
    tail_done = after_tail is None
    for blk in order:
        t0 = blk * TBk
        xT = nl.ndarray((P, H1, TBk), dtype=bf16, buffer=nl.sbuf)
        for i in range(NT):
            if xT_src is not None:
                xTg, _, _, Trs = xT_src
                for u in range(P // Trs):
                    r_ = (t0 + i * P) // Trs + u
                    nisa.dma_copy(dst=xT[:, :, i * P + u * Trs: i * P + (u + 1) * Trs],
                                  src=xTg[r_ * P: (r_ + 1) * P].reshape((P, H1, Trs)))
                continue
            xs = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xs, src=x[t0 + i * P: t0 + (i + 1) * P, :])
            for g0 in range(0, H1, 8):
                gn = min(8, H1 - g0)
                tp = nl.ndarray((P, 8, P), dtype=bf16, buffer=nl.psum)
                for k in range(gn):
                    nisa.nc_transpose(dst=tp[:, k, :], data=xs[:, (g0 + k) * P: (g0 + k + 1) * P])
                nisa.tensor_copy(dst=xT[:, g0: g0 + gn, i * P: (i + 1) * P], src=tp[:, 0:gn, :])
        kTb = nl.ndarray((P, TBk), dtype=bf16, buffer=nl.sbuf)  # d == 128
        for (cs, cw) in chunks:
            wq = nl.ndarray((P, H1, MCH), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wq[:, :, 0:cw], src=w_qkv.ap(pattern=[[NQKV, P], [P * NQKV, H1], [1, cw]], offset=cs))
            for i in range(NT):
                tok = t0 + i * P
                acc = nl.ndarray((P, MCH), dtype=f32, buffer=nl.psum)
                for h1 in range(H1):
                    nisa.nc_matmul(acc[:, 0:cw], xT[:, h1, i * P: (i + 1) * P], wq[:, h1, 0:cw])
                qb = nl.ndarray((P, MCH), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qb[:, 0:cw], src=acc[:, 0:cw])  # projections leave the PE in bf16
                head0 = cs // d
                nh = cw // d
                # heads in this chunk: q heads head0.. (< nq), then k (index nq), then v (nq + 1)
                for e in range(nh):
                    hidx = head0 + e
                    src = qb[:, e * d: (e + 1) * d]
                    if hidx == nq + 1:  # v: no norm / RoPE
                        nisa.dma_copy(dst=v_blk[0, tok: tok + P, :], src=src)
                        continue
                    is_k = hidx == nq
                    ss = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                    jk = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(dst=jk, op=nl.square, data=src, reduce_op=nl.add, reduce_res=ss,
                                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
                    rs = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(dst=rs, op=nl.rsqrt, data=ss, scale=1.0 / d, bias=eps)
                    nb = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=nb, data=src, op0=nl.multiply, operand0=rs, op1=nl.multiply,
                                              operand1=wnk if is_k else wnq)
                    if rope:
                        cc = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)
                        sn = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)
                        nisa.dma_copy(dst=cc, src=cos[tok: tok + P, :])
                        nisa.dma_copy(dst=sn, src=sin[tok: tok + P, :])
                        x0 = nb[:, 0:d:2]
                        x1 = nb[:, 1:d:2]
                        t1 = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)
                        t2 = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)
                        r0 = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)
                        r1 = nl.ndarray((P, half), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=t1, data1=x0, data2=cc, op=nl.multiply)
                        nisa.tensor_tensor(dst=t2, data1=x1, data2=sn, op=nl.multiply)
                        nisa.tensor_tensor(dst=r0, data1=t1, data2=t2, op=nl.subtract)
                        nisa.tensor_tensor(dst=t1, data1=x0, data2=sn, op=nl.multiply)
                        nisa.tensor_tensor(dst=t2, data1=x1, data2=cc, op=nl.multiply)
                        nisa.tensor_tensor(dst=r1, data1=t1, data2=t2, op=nl.add)
                        rb = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=rb[:, 0:d:2], src=r0)
                        nisa.tensor_copy(dst=rb[:, 1:d:2], src=r1)
                        nb = rb
                    if is_k and k_tm:
                        nisa.dma_copy(dst=k_blk[0, tok: tok + P, :], src=nb)
                    elif is_k:
                        kp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
                        nisa.nc_transpose(dst=kp, data=nb)
                        nisa.tensor_copy(dst=kTb[:, i * P: (i + 1) * P], src=kp)
                    else:
                        nisa.dma_copy(dst=q_hbm[hidx, tok: tok + P, :], src=nb)
            if not tail_done:
                after_tail(k_blk, v_blk)
                tail_done = True
        if not k_tm:
            nisa.dma_copy(dst=k_blk[0, :, t0: t0 + TBk], src=kTb)

    return q_hbm, k_blk, v_blk


def _take_cols(st, off_i, Gn, tag):
    """attention_cte softmax cache [nq, 128, G8] -> [nq, 128, Gn]: query groups off Gn .. off Gn + Gn - 1 (off_i the
    run-time block index of take_rows), through a static copy (a run-time-offset read right after attention_cte)."""
    nq, _, G8 = st.shape
    f32 = nl.float32
    cp = nl.ndarray((nq, P, G8), dtype=f32, buffer=nl.private_hbm, name=tag + "_st")
    for h in range(nq):
        t = nl.ndarray((P, G8), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=st[h])
        nisa.dma_copy(dst=cp[h], src=t)
    c4 = cp.reshape((nq, P, G8 // Gn, Gn))
    out = nl.ndarray((nq, P, Gn), dtype=f32, buffer=nl.private_hbm, name=tag + "_take")
    for h in range(nq):
        t = nl.ndarray((P, Gn), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=c4.ap(pattern=[[G8, P], [1, Gn]], offset=h * P * G8, scalar_offset=off_i,
                                       indirect_dim=2), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        nisa.dma_copy(dst=out[h], src=t)
    return out


def take_rows(attn, rows, tag, static=False, out_buf=None):
    """attn [nq, L, d] (HBM) -> [nq, n, d] HBM: query rows off .. off + n - 1, rows = (off_i [1, 1] int32 SBUF, a
    run-time multiple of n, n) -- the resume program's real rows of a 1024-row block computed as the chunk program
    computes it (kernels/layer.py, position-aligned attention)."""
    nq, L, d = attn.shape
    off_i, n = rows
    if TAKE_STATIC or static:
        # a static copy first: a run-time-offset read of attention_cte's output was not ordered after its last
        # writes (the block's later query groups came back a rounding step early, hardware)
        st = nl.ndarray((nq, L, d), dtype=attn.dtype, buffer=nl.private_hbm, name=tag + "_st")
        for h in range(nq):
            for r0 in range(0, L, P):
                t = nl.ndarray((P, d), dtype=attn.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=attn[h, r0:r0 + P, :])
                nisa.dma_copy(dst=st[h, r0:r0 + P, :], src=t)
        attn = st
    a4 = attn.reshape((nq, L // n, n, d))
    out = (nl.ndarray((nq, n, d), dtype=attn.dtype, buffer=nl.private_hbm, name=tag + "_take") if out_buf is None
           else nl.ndarray((nq, n, d), dtype=attn.dtype, buffer=out_buf))
    for h in range(nq):
        for r0 in range(0, n, P):
            t = nl.ndarray((P, d), dtype=attn.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=a4.ap(pattern=[[d, P], [1, d]], offset=(h * L + r0) * d, scalar_offset=off_i,
                                           indirect_dim=1), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=out[h, r0:r0 + P, :], src=t)
    return out


def _dbg_attn_cols(attn, out, j_f, tag):
    """Placement probes only (kernels/layer.py ERGO_DBG_STAGE=attnout): out [L, 8 nq d] fp32 = this rank's attention
    output (head j's nq heads, row t: [h d + c]) in column block j, zeros elsewhere, so the device's fixed-order sum
    reassembles every head's output exactly. Static writes of run-time-selected source blocks."""
    nq, L, d = attn.shape
    W = nq * d
    f32 = nl.float32
    src = nl.ndarray((2, L, W), dtype=f32, buffer=nl.private_hbm, name=tag + "_dsrc")
    for t0 in range(0, L, P):
        z = nl.ndarray((P, W), dtype=f32, buffer=nl.sbuf)
        nisa.memset(z, 0.0)
        nisa.dma_copy(dst=src[0, t0:t0 + P, :], src=z)
        a_sb = nl.ndarray((P, nq, d), dtype=attn.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=a_sb, src=attn.ap(pattern=[[d, P], [L * d, nq], [1, d]], offset=t0 * d))
        a32 = nl.ndarray((P, W), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=a32, src=a_sb.reshape((P, W)))
        nisa.dma_copy(dst=src[1, t0:t0 + P, :], src=a32)
    for k in range(out.shape[1] // W):
        e = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=e, data=j_f, op0=nl.equal, operand0=float(k))
        ei = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ei, src=e)
        for t0 in range(0, L, P):
            t = nl.ndarray((P, W), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=src.ap(pattern=[[W, P], [1, W]], offset=t0 * W, scalar_offset=ei, indirect_dim=0),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=out[t0:t0 + P, k * W:(k + 1) * W], src=t)


def attn_core_oproj_body(q_hbm, k_blk, v_blk, k_prior, v_prior, pul, w_o, window, out, attn=None, tp_k=False,
                         rows=None, tag="acb", dbg_j=None):
    """Phase B + C: attention over (prior, causal block) and the o_proj partial -> out [L, H] fp32 HBM.
    pul: [1] int32 HBM prior length. attn: [nq, L, d] bf16 scratch (shared_hbm: a private_hbm attention_cte output
    read back stale at the o_proj, hardware). rows (take_rows): only those query rows go to the o_proj
    (out [n, H])."""
    nq, L, d = q_hbm.shape
    N = w_o.shape[1]
    nd = nq * d
    n_ot = nd // P
    bf16, f32 = nl.bfloat16, nl.float32
    if attn is None:
        attn = nl.ndarray((nq, L, d), dtype=bf16, buffer=nl.shared_hbm)
    # ---------------- B: attention (prior + causal block) ----------------
    _attention_cte(
        q=q_hbm, k=k_blk, v=v_blk, scale=float(d) ** -0.5, causal_mask=True,
        k_prior=k_prior, v_prior=v_prior, prior_used_len=pul,
        sliding_window=window if window else None,
        tp_q=True, tp_k=tp_k, tp_out=False, out_o_hbm=attn,
    )
    if rows is not None:
        attn = take_rows(attn, rows, tag)
    if dbg_j is not None:
        _dbg_attn_cols(attn, out, dbg_j, tag)
        return
    _oproj(attn, w_o, out)


def _oproj(attn, w_o, out):
    """Phase C: o_proj partial (fp32) of attn [nq, L, d] bf16, w_o streamed by column chunk -> out [L, H] fp32.
    out may be a list of (tensor [L, c1 - c0], c0, c1, after): column ranges in order, after() called (program order)
    once its range is written (the caller's reduce of that range overlaps the next range's matmuls)."""
    nq, L, d = attn.shape
    N = w_o.shape[1]
    nd = nq * d
    n_ot = nd // P
    bf16, f32 = nl.bfloat16, nl.float32
    oT = nl.ndarray((P, n_ot, L), dtype=bf16, buffer=nl.sbuf)
    for t in range(L // P):
        tok = t * P
        a_sb = nl.ndarray((P, nq, d), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=a_sb, src=attn.ap(pattern=[[d, P], [L * d, nq], [1, d]], offset=tok * d))
        tpo = nl.ndarray((P, n_ot, P), dtype=bf16, buffer=nl.psum)
        af = a_sb.reshape((P, nd))
        for k in range(n_ot):
            nisa.nc_transpose(dst=tpo[:, k, :], data=af[:, k * P: (k + 1) * P])
        nisa.tensor_copy(dst=oT[:, :, tok: tok + P], src=tpo)
    parts = out if isinstance(out, list) else [(out, 0, N, None)]
    for (o_t, p0, p1, after) in parts:
        for c0 in range(p0, p1, MCH):
            cn = min(MCH, p1 - c0)
            wo = nl.ndarray((P, n_ot, MCH), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wo[:, :, 0:cn], src=w_o.ap(pattern=[[N, P], [P * N, n_ot], [1, cn]], offset=c0))
            for t in range(L // P):
                ps = nl.ndarray((P, MCH), dtype=f32, buffer=nl.psum)
                for k in range(n_ot):
                    nisa.nc_matmul(ps[:, 0:cn], oT[:, k, t * P: (t + 1) * P], wo[:, k, 0:cn])
                o_sb = nl.ndarray((P, MCH), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o_sb[:, 0:cn], src=ps[:, 0:cn])
                nisa.dma_copy(dst=o_t[t * P: (t + 1) * P, c0 - p0: c0 - p0 + cn], src=o_sb[:, 0:cn])
        if after is not None:
            after()


@nki.jit
def ergo_attn_block(x, w_qkv, q_norm_w, k_norm_w, cos, sin, k_prior, v_prior, prior_len, w_o, rope=True, window=512,
                    eps=1e-12, debug=False, k_tm=False):
    """Single-rank test entry (module docstring)."""
    L, H = x.shape
    nq = w_qkv.shape[1] // q_norm_w.shape[1] - 2
    d = q_norm_w.shape[1]
    q_hbm, k_blk, v_blk = attn_proj_body(x, w_qkv, q_norm_w, k_norm_w, cos, sin, rope, eps, k_tm=k_tm)
    pul = nl.ndarray((1,), dtype=nl.int32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=pul.reshape((1, 1)), src=prior_len)
    out = nl.ndarray((L, w_o.shape[1]), dtype=nl.float32, buffer=nl.shared_hbm)
    attn = nl.ndarray((nq, L, d), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    attn_core_oproj_body(q_hbm, k_blk, v_blk, k_prior, v_prior, pul, w_o, window, out, attn, tp_k=k_tm)
    k_o = nl.ndarray((1, L, d) if k_tm else (1, d, L), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    v_o = nl.ndarray((1, L, d), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    for t0 in range(0, L, P):
        kt = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        if k_tm:
            nisa.dma_copy(dst=kt, src=k_blk[0, t0: t0 + P, :])
            nisa.dma_copy(dst=k_o[0, t0: t0 + P, :], src=kt)
        else:
            nisa.dma_copy(dst=kt, src=k_blk[0, :, t0: t0 + P])
            nisa.dma_copy(dst=k_o[0, :, t0: t0 + P], src=kt)
        vt = nl.ndarray((P, d), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=vt, src=v_blk[0, t0: t0 + P, :])
        nisa.dma_copy(dst=v_o[0, t0: t0 + P, :], src=vt)
    if debug:
        return out, k_o, v_o, attn
    return out, k_o, v_o


def _lse(nm, sr, nq, G8):
    """log-sum-exp of attention_cte's softmax cache (nm = -max, sr = 1 / sum; [nq, 128, G8], query row g 128 + p)
    -> SBUF [128, nq G8] fp32, column h G8 + g."""
    f32 = nl.float32
    t1 = nl.ndarray((P, nq * G8), dtype=f32, buffer=nl.sbuf)
    t2 = nl.ndarray((P, nq * G8), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t1.reshape((P, nq, G8)), src=nm.ap(pattern=[[G8, P], [P * G8, nq], [1, G8]], offset=0))
    nisa.dma_copy(dst=t2.reshape((P, nq, G8)), src=sr.ap(pattern=[[G8, P], [P * G8, nq], [1, G8]], offset=0))
    ln = nl.ndarray((P, nq * G8), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=ln, op=nl.log, data=t2)
    lse = nl.ndarray((P, nq * G8), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=lse, data1=t1, data2=ln, op=nl.add)
    nisa.tensor_scalar(dst=lse, data=lse, op0=nl.multiply, operand0=-1.0)
    return lse


LOOP_A_SHARED = _os.environ.get("ERGO_LOOP_A_SHARED", "1") == "1"
# the page loop's attention_cte call with the nq heads folded into the query rows ([1, nq L, d]: GQA, one K/V): one
# software pipeline over nq G8 query groups a section instead of nq pipelines of G8 (each with its fill and drain); a
# row's arithmetic does not depend on the call's other rows (checked on hardware)
LOOP_FOLD = _os.environ.get("ERGO_LOOP_FOLD", "1") == "1"
# the page loop K-stationary with a fixed softmax offset (kernels/page_attn.py, _loop_offset): no row-max pass and no
# probability transposes, 1.33 -> 0.96 ms a page on one core; changes bytes
# (the probabilities are exp(s - c) rounded instead of exp(s - row max) rounded). ERGO_LOOP_KSTAT=0 at compile time:
# the attention_cte page calls.
LOOP_KSTAT = _os.environ.get("ERGO_LOOP_KSTAT", "1") == "1"
KS_DEPTH = int(_os.environ.get("ERGO_KS_DEPTH", "2"))      # QK tiles issued ahead of their P.V
KS_VEXP = _os.environ.get("ERGO_KS_VEXP", "1") == "1"      # every other key tile's exp on the Vector Engine
CMAX_MARGIN = 70.0   # c >= (Cauchy-Schwarz bound of the row's scores) - CMAX_MARGIN: exp(s - c) <= e^70, sums stay finite


def _loop_offset(nm0, q_hbm, kn_w, nq, G8, d, sc):
    # returns (c, -m0), both SBUF [128, nq G8]
    """c, SBUF [128, nq G8] fp32 (column h G8 + g, query row g 128 + p of head h): the per-row softmax offset of the
    fixed-offset page loop. c = max(m0, B - CMAX_MARGIN), m0 the row's max over its own chunk's keys (-nm0, the causal
    call's; it holds the row's diagonal key), B = sc |q| sqrt(d) max|kn_w| (1 + 2^-6) >= every score of the row
    (|k| <= sqrt(d) max|w| after the RMSNorm; the slack covers bf16 roundings). exp(s - c) <= e^CMAX_MARGIN, and a key
    underflows only when s < c - 87: below the row's own max by > 87 (m0 binding), or below B - 157 (the clamp
    binding). Without kn_w: c = m0."""
    NC = nq * G8
    f32, bf16 = nl.float32, nl.bfloat16
    nm = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nm.reshape((P, nq, G8)), src=nm0.ap(pattern=[[G8, P], [P * G8, nq], [1, G8]], offset=0))
    cn = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cn, src=nm)      # nm (the guard's -m0) is changed below; c from the true m0
    if kn_w is not None:
        wk = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wk, src=kn_w.ap(pattern=[[0, P], [1, d]], offset=0))
        wa = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=wa, op=nl.abs, data=wk)
        km = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=km, op=nl.maximum, data=wa, axis=1)
        qs = nl.ndarray((P, NC, d), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=qs, src=q_hbm.ap(pattern=[[d, P], [P * d, NC], [1, d]], offset=0))
        ss = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
        for col in range(NC):
            jk = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=jk, op=nl.square, data=qs[:, col, :], reduce_op=nl.add, reduce_res=ss[:, col: col + 1],
                            reduce_cmd=nisa.reduce_cmd.reset_reduce)
        bq = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=bq, op=nl.sqrt, data=ss)
        # CMAX_MARGIN - B = bq * (-sc sqrt(d) (1 + 2^-6) km) + CMAX_MARGIN
        kf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=kf, data=km, op0=nl.multiply, operand0=-sc * float(d) ** 0.5 * (1.0 + 2.0 ** -6))
        nisa.tensor_scalar(dst=bq, data=bq, op0=nl.multiply, operand0=kf, op1=nl.add, operand1=CMAX_MARGIN)
        nisa.tensor_tensor(dst=cn, data1=cn, data2=bq, op=nl.minimum)            # -c = min(-m0, margin - B)
        # rows with q exactly 0 (the zero rows of a resume span's block, a span's pad rows): every score is 0 and
        # their outputs are dropped; leave them out of the guard's min (-m0 -> -1e30); kstat_finish's floor keeps
        # them finite
        iz = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=iz, data=ss, op0=nl.equal, operand0=0.0)
        nisa.scalar_tensor_tensor(dst=nm, data=iz, op0=nl.multiply, operand0=-1e30, op1=nl.add, operand1=nm)
    cp = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=cp, data=cn, op0=nl.multiply, operand0=-1.0)
    return cp, nm


PRIOR_GROUP = 1   # earlier chunks per loop iteration (4 measured no faster per chunk: the attention itself dominates; masked
# group slots are still computed)


def attn_global_loop_oproj_body(q_hbm, k_blk, v_blk, k_cur, v_cur, pul, ggk, ggv, nd, CT, chunk_i, w_o, out, tag,
                                prior_pos=None, Tp=None, rows=None, dbg_j=None, loop_q=None, kn_w=None):
    """Global (NoPE, full causal) attention of a chunk c >= 0 of a multi-chunk prompt + the o_proj partial.

    The chunk's own part (k_cur / v_cur [1, T, d]: every device's block of this chunk; prior_used_len = d Tb, then
    the causal block) runs first; the earlier chunks run in a run-time loop of c trips, chunk k's keys copied from the
    all-gathered stores ggk / ggv ([device][slot][Tb, d], CT slots, a multiple of PRIOR_GROUP) PRIOR_GROUP at a time,
    the slots past c masked by kv_used_len. The partials merge
    by log-sum-exp (attention_cte's softmax cache), so the program does not grow with the context: static prior
    tiers grew the NEFF ~0.9 MB and its DMA-ring spill ~25 MB per chunk, and 1M did not fit in HBM.

    The resume program (kernels/layer.py, a T_r-token span starting at any 1024-aligned position o) passes
    ``prior_pos`` ([1, 1] f32 SBUF: o, the prior's positions) and ``Tp`` (a prior chunk's keys, 16384; the span's own
    k_cur is T_r keys): the loop then runs ceil(o / Tp) trips, chunk k's valid keys min(max(o - k Tp, 0), Tp) (its
    page rows in position order, so the partial last page is masked at o exactly). The position-aligned resume
    (kernels/layer.py) instead calls it exactly as the chunk program does (1024-row block, chunk_i its chunk, k_cur
    its chunk's keys) and passes ``rows`` (take_rows): only those rows go to the o_proj. With ``loop_q`` (those rows'
    queries, [nq, n, d]) only they run the page loop: the causal call's output and softmax cache are cut to the rows
    first (the page calls are non-causal, so a row's result does not depend on its offset; that it does not depend on
    the call's other rows either is checked on hardware)."""
    nq, L, d = q_hbm.shape
    T = k_cur.shape[1]
    if Tp is None:
        Tp = T
    Tbk = Tp // nd
    G8 = L // P
    NC = nq * G8
    bf16, f32 = nl.bfloat16, nl.float32
    sc = float(d) ** -0.5
    # attention_cte outputs live in shared_hbm (a private_hbm output read back stale, hardware)
    A = nl.ndarray((nq, L, d), dtype=f32, buffer=nl.shared_hbm)
    nm0 = nl.ndarray((nq, P, G8), dtype=f32, buffer=nl.shared_hbm)
    sr0 = nl.ndarray((nq, P, G8), dtype=f32, buffer=nl.shared_hbm)
    _attention_cte(q=q_hbm, k=k_blk, v=v_blk, scale=sc, causal_mask=True, k_prior=k_cur, v_prior=v_cur,
                   prior_used_len=pul, tp_q=True, tp_k=True, tp_out=False, cache_softmax=True,
                   out_o_hbm=A, out_neg_max_hbm=nm0, out_sum_hbm=sr0)
    if loop_q is not None:
        off_i, n = rows
        Gn = n // P
        # A is read and rewritten by the merge in the page loop: shared_hbm, as attention_cte's own output
        A = take_rows(A, rows, tag + "_A", static=True, out_buf=nl.shared_hbm if LOOP_A_SHARED else None)
        nm0 = _take_cols(nm0, off_i, Gn, tag + "_nm")
        sr0 = _take_cols(sr0, off_i, Gn, tag + "_sr")
        q_hbm, L, G8 = loop_q, n, Gn
        NC = nq * G8
    Mh = nl.ndarray((P, NC), dtype=f32, buffer=nl.private_hbm, name=tag + "_M")
    Sh = nl.ndarray((P, NC), dtype=f32, buffer=nl.private_hbm, name=tag + "_S")
    nisa.dma_copy(dst=Mh, src=_lse(nm0, sr0, nq, G8))
    one = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
    nisa.memset(one, 1.0)
    nisa.dma_copy(dst=Sh, src=one)
    if CT:
        GR = PRIOR_GROUP
        assert CT % GR == 0, (CT, GR)
        kpc = nl.ndarray((1, GR * Tp, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_kpc")
        vpc = nl.ndarray((1, GR * Tp, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_vpc")
        ok = nl.ndarray((nq, L, d), dtype=f32, buffer=nl.shared_hbm)
        nmk = nl.ndarray((nq, P, G8), dtype=f32, buffer=nl.shared_hbm)
        srk = nl.ndarray((nq, P, G8), dtype=f32, buffer=nl.shared_hbm)
        gvk = ggk.reshape((nd, CT, Tbk * d))
        gvv = ggv.reshape((nd, CT, Tbk * d))
        ctr = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(ctr, 0)
        cf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                 # c (chunks of prior keys)
        if prior_pos is None:
            nisa.tensor_copy(dst=cf, src=chunk_i)
        else:       # (o + Tp - 1) / Tp: the trip count below floors it, ceil(o / Tp) (the partial page too)
            nisa.tensor_scalar(dst=cf, data=prior_pos, op0=nl.add, operand0=float(Tp - 1), op1=nl.multiply,
                               operand1=1.0 / Tp)
        tr = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                 # ceil(c / GR) iterations
        nisa.tensor_scalar(dst=tr, data=cf, op0=nl.add, operand0=float(GR - 1), op1=nl.multiply, operand1=1.0 / GR)
        tri = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tri, src=tr)                                   # (c + GR - 1) / GR, truncated below
        trf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=trf, src=tri)
        fix = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                 # a rounding int cast overshoots by 1
        nisa.tensor_tensor(dst=fix, data1=trf, data2=tr, op=nl.greater)
        nisa.tensor_tensor(dst=trf, data1=trf, data2=fix, op=nl.subtract)
        nisa.tensor_copy(dst=tri, src=trf)
        reg = nisa.register_alloc()
        nisa.register_load(reg, tri)
        kvl = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        # the fixed-offset loop needs every page key valid: the chunk program and the position-aligned resume (whole
        # earlier pages), not the prior_pos resume (a partial last page, kv_used_len-masked)
        def copy_page(ctr):
            for gv, dst in ((gvk, kpc), (gvv, vpc)):
                dv = dst.reshape((GR * nd, Tbk * d))
                for gi in range(GR):
                    for k_ in range(nd):
                        r_ = gi * nd + k_
                        nisa.dma_copy(dst=dv[r_: r_ + 1], src=gv.ap(pattern=[[Tbk * d, 1], [1, Tbk * d]],
                                                                   offset=(k_ * CT + gi) * Tbk * d, scalar_offset=ctr,
                                                                   indirect_dim=1))

        ks = kstat_setup(q_hbm, *_loop_offset(nm0, q_hbm, kn_w, nq, G8, d, sc), Tp, sc, tag + "_ks") \
            if (LOOP_KSTAT and prior_pos is None) else None
        if ks is not None:
            # run-time choice (kstat_setup's ok): the fixed-offset loop's trips = c ok, the attention_cte loop's
            # trips = c (1 - ok); one of them is 0
            tk = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tk, data1=trf, data2=ks["ok"], op=nl.multiply)
            ta = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ta, data1=trf, data2=tk, op=nl.subtract)
            tki = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tki, src=tk)
            tai = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tai, src=ta)
            reg_k = nisa.register_alloc()
            nisa.register_load(reg_k, tki)
            reg = nisa.register_alloc()
            nisa.register_load(reg, tai)

            def kbody(_, ctr=ctr):
                copy_page(ctr)
                kstat_page(ks, kpc, vpc, depth=KS_DEPTH, vexp=KS_VEXP)
                nisa.tensor_scalar(dst=ctr, data=ctr, op0=nl.add, operand0=GR)

            nl.fori_loop(0, reg_k, kbody)

        def body(_, ctr=ctr):
            copy_page(ctr)
            # valid keys of the group: min(max(c - k0, 0), GR) T (resume: min(max(o - k0 Tp, 0), GR Tp))
            kf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kf, src=ctr)
            if prior_pos is None:
                nisa.tensor_tensor(dst=kf, data1=cf, data2=kf, op=nl.subtract)
                nisa.tensor_scalar(dst=kf, data=kf, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=float(GR))
                nisa.tensor_scalar(dst=kf, data=kf, op0=nl.multiply, operand0=float(T))
            else:
                nisa.scalar_tensor_tensor(dst=kf, data=kf, op0=nl.multiply, operand0=-float(Tp), op1=nl.add,
                                          operand1=prior_pos)
                nisa.tensor_scalar(dst=kf, data=kf, op0=nl.maximum, operand0=0.0, op1=nl.minimum,
                                   operand1=float(GR * Tp))
            nisa.tensor_copy(dst=kvl, src=kf)
            if LOOP_FOLD:
                _attention_cte(q=q_hbm.reshape((1, nq * L, d)), k=kpc, v=vpc, scale=sc, causal_mask=False, tp_q=True,
                               tp_k=True, tp_out=False, cache_softmax=True, out_o_hbm=ok.reshape((1, nq * L, d)),
                               out_neg_max_hbm=nmk.reshape((1, P, NC)), out_sum_hbm=srk.reshape((1, P, NC)),
                               kv_used_len=kvl)
                lse = _lse(nmk.reshape((1, P, NC)), srk.reshape((1, P, NC)), 1, NC)
            else:
                _attention_cte(q=q_hbm, k=kpc, v=vpc, scale=sc, causal_mask=False, tp_q=True, tp_k=True, tp_out=False,
                               cache_softmax=True, out_o_hbm=ok, out_neg_max_hbm=nmk, out_sum_hbm=srk, kv_used_len=kvl)
                lse = _lse(nmk, srk, nq, G8)
            Mt = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
            St = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=Mt, src=Mh)
            nisa.dma_copy(dst=St, src=Sh)
            Mn = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=Mn, data1=Mt, data2=lse, op=nl.maximum)
            a = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a, data1=Mt, data2=Mn, op=nl.subtract)
            nisa.activation(dst=a, op=nl.exp, data=a)
            b = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=b, data1=lse, data2=Mn, op=nl.subtract)
            nisa.activation(dst=b, op=nl.exp, data=b)
            S2 = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=S2, data1=St, data2=a, op=nl.multiply)
            nisa.tensor_tensor(dst=S2, data1=S2, data2=b, op=nl.add)
            nisa.dma_copy(dst=Sh, src=S2)
            nisa.dma_copy(dst=Mh, src=Mn)
            for h in range(nq):
                for g in range(G8):
                    col = h * G8 + g
                    At = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
                    Ot = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=At, src=A[h, g * P: (g + 1) * P, :])
                    nisa.dma_copy(dst=Ot, src=ok[h, g * P: (g + 1) * P, :])
                    nisa.tensor_scalar(dst=Ot, data=Ot, op0=nl.multiply, operand0=b[:, col: col + 1])
                    nisa.scalar_tensor_tensor(dst=At, data=At, op0=nl.multiply, operand0=a[:, col: col + 1],
                                              op1=nl.add, operand1=Ot)
                    nisa.dma_copy(dst=A[h, g * P: (g + 1) * P, :], src=At)
            nisa.tensor_scalar(dst=ctr, data=ctr, op0=nl.add, operand0=GR)

        nl.fori_loop(0, reg, body)
        if ks is not None:
            # folded in only after a fixed-offset page trip (a run-time 0- or 1-trip loop): with none (no page, or
            # the attention_cte loop ran), A / Sh are the causal call's / that loop's
            one = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=one, data=tk, op0=nl.minimum, operand0=1.0)
            onei = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=onei, src=one)
            reg1 = nisa.register_alloc()
            nisa.register_load(reg1, onei)

            def fin(_):
                kstat_finish(ks, A, Mh, Sh, nq, G8)

            nl.fori_loop(0, reg1, fin)
    # normalise -> bf16 attention output, then the o_proj partial
    attn = nl.ndarray((nq, L, d), dtype=bf16, buffer=nl.shared_hbm)
    St = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=St, src=Sh)
    rs = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rs, data=St)
    for h in range(nq):
        for g in range(G8):
            col = h * G8 + g
            At = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=At, src=A[h, g * P: (g + 1) * P, :])
            ab = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ab, data=At, op0=nl.multiply, operand0=rs[:, col: col + 1])
            nisa.dma_copy(dst=attn[h, g * P: (g + 1) * P, :], src=ab)
    if rows is not None and loop_q is None:
        attn = take_rows(attn, rows, tag)
    if dbg_j is not None:
        _dbg_attn_cols(attn, out, dbg_j, tag)
        return
    _oproj(attn, w_o, out)
