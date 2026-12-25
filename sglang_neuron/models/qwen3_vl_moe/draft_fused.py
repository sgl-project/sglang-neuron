# SPDX-License-Identifier: Apache-2.0
"""EAGLE-3 draft head pieces as NKI kernels (QWEN3_VL_SPEC_DRAFT_FUSE=1, default off; eagle3.py keeps the XLA path).

Why: the draft is ~0.64 ms of the 13-stream decode step against a ~0.30 ms ceiling, and about the same at 3 rows, so
it is fixed serial latency: chains of small XLA ops (each norm is ~6 ops, the MLP and the LM head ~4 each, the
accepted-row pick and the cross-rank argmax ~8) that each wait on the one before. Each kernel here replaces one chain:

- ``draft_in``: the head's input [R, 2H] = [rms(emb) * w_in | rms(hid) * w_hid]; core 0 of an LNC2 pair takes the
  embedding half, core 1 the feature half.
- ``draft_mlp``: h = a + hid (the attention all-reduce's output plus the residual), the post-attention norm, gate/up,
  silu(gate) * up and the down projection: returns h and this rank's down partial. Optional ``sel`` [R, 1] int32: only
  those rows of a / hid (the first draft step's accepted rows; every later use of the step reads only them).
  Each core takes half of the output columns (the gate/up weight is read by both).
- ``draft_lm``: h2 = p + h (the MLP all-reduce's output plus the residual), the final norm, the LM head over this
  rank's draft-vocabulary shard and its maximum bf16 logit with the first id holding it (the rank's offset added):
  returns h2 and [R, 2] fp32 (max, id), the payload of the cross-rank all-gather the XLA path gathers. Each core takes
  half of the shard's columns; the two cores swap their (max, id) and keep the lower id on equal maxima.

Rounding follows the XLA path: bf16 residual sums, bf16(x * rsqrt(mean(x^2) + eps)) times the bf16 gamma rounded to
bf16, bf16 matmul outputs (fp32 accumulation), bf16 silu and product. Sums run in another order than XLA's, so the
draft tokens can differ on near ties (the target's verify keeps the output exact up to the batch's own numerics).
"""

import os

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

P = 128
BANK = 512  # fp32 columns of one PSUM bank
FUSE_ENV = "QWEN3_VL_SPEC_DRAFT_FUSE"


def enabled() -> bool:
    return os.environ.get(FUSE_ENV, "0") == "1"


def _load_rows(src, R, H, sel_sb, eng):
    """src [Ra, H] HBM -> [R, H] SBUF: rows 0..R-1, or rows sel_sb (an [R, 1] int32 SBUF tile) by one indirect DMA."""
    t = nl.ndarray((P, H), dtype=src.dtype, buffer=nl.sbuf)[:R]
    if sel_sb is None:
        nisa.dma_copy(dst=t, src=src[0:R, 0:H], dge_mode=nisa.dge_mode.hwdge, engine=eng)
    else:
        nisa.dma_copy(dst=t, src=src.ap(pattern=[[H, R], [1, H]], offset=0, vector_offset=sel_sb, indirect_dim=0),
                      dge_mode=nisa.dge_mode.swdge)
    return t


def _bcast_row(w, R, H, eng):
    """w [1, H] HBM -> [R, H] SBUF (the same row on R partitions)."""
    t = nl.ndarray((P, H), dtype=w.dtype, buffer=nl.sbuf)[:R]
    nisa.dma_copy(dst=t, src=w.ap(pattern=[[0, R], [1, H]], offset=0), dge_mode=nisa.dge_mode.hwdge, engine=eng)
    return t


def _rms(x_sb, w_sb, R, H, eps):
    """eagle3._rms on SBUF rows: bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w)."""
    sq = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)[:R]
    ss = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:R]
    nisa.activation_reduce(dst=sq, op=nl.square, data=x_sb, reduce_op=nl.add, reduce_res=ss)
    rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:R]
    nisa.activation(dst=rs, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=eps)
    t = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf)[:R]
    nisa.tensor_scalar(dst=t, data=x_sb, op0=nl.multiply, operand0=rs, engine=nisa.engine.vector)
    out = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf)[:R]
    nisa.tensor_tensor(dst=out, data1=t, data2=w_sb, op=nl.multiply, engine=nisa.engine.vector)
    return out


def _transpose(x_sb, R, K):
    """[R, K * 128] bf16 SBUF -> [128, K, R] (column k * 128 + p on partition p): K PE transposes into one PSUM tile,
    one copy out (K * R <= 1024)."""
    kernel_assert(K * R <= 1024, "the transposes share one PSUM bank: K * R <= 1024")
    tp = nl.ndarray((P, K, R), dtype=nl.bfloat16, buffer=nl.psum)
    for k in range(K):
        nisa.nc_transpose(dst=tp[0:P, k, 0:R], data=x_sb[0:R, k * P:(k + 1) * P])
    xT = nl.ndarray((P, K, R), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xT, src=tp, engine=nisa.engine.vector)
    return xT


def _load_weight(w, rows0, nrows, c0, cn, eng):
    """w [Kin, N] HBM rows rows0 .. rows0 + nrows (a multiple of 128), columns c0 .. c0 + cn -> [128, nrows / 128, cn]
    SBUF (row k * 128 + p on partition p)."""
    K = nrows // P
    Kin, N = w.shape
    w_t = w.reshape((Kin // P, P, N))
    k0 = rows0 // P
    t = nl.ndarray((P, K, cn), dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=w_t[k0:k0 + K, 0:P, c0:c0 + cn].permute((1, 0, 2)),
                  dge_mode=nisa.dge_mode.hwdge, engine=eng)
    return t


def _matmul_rows(xT, K, R, ws, N, out_dtype):
    """[R, N] = sum_k xT[:, k, :]^T @ ws[k] (ws a list of [128, kk, N] weight pieces covering K tiles), fp32 in PSUM
    banks of 512 columns, rounded to out_dtype in SBUF."""
    nb = -(-N // BANK)
    ps = nl.ndarray((R, nb, BANK), dtype=nl.float32, buffer=nl.psum)
    k = 0
    for w_sb, kk in ws:
        for dk in range(kk):
            for b in range(nb):
                bw = min(BANK, N - b * BANK)
                nisa.nc_matmul(dst=ps[0:R, b, 0:bw], stationary=xT[0:P, k, 0:R],
                               moving=w_sb[0:P, dk, b * BANK:b * BANK + bw], accumulate=k > 0)
            k += 1
    kernel_assert(k == K, "weight pieces must cover the contraction")
    out = nl.ndarray((P, N), dtype=out_dtype, buffer=nl.sbuf)[:R]
    for b in range(nb):
        bw = min(BANK, N - b * BANK)
        nisa.tensor_copy(dst=out[0:R, b * BANK:b * BANK + bw], src=ps[0:R, b, 0:bw],
                         engine=nisa.engine.vector if b % 2 == 0 else nisa.engine.scalar)
    return out


@nki.jit
def draft_in(emb, hid, w_in, w_hid, eps=1e-6):
    """emb, hid [R, H] bf16, w_in, w_hid [1, H] bf16 -> [R, 2H] bf16: [rms(emb) * w_in | rms(hid) * w_hid]."""
    R, H = emb.shape
    kernel_assert(R <= P, "at most 128 rows")
    _, nc, s = get_verified_program_sharding_info("draft_in", (0, 1))
    out = nl.ndarray((R, 2 * H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    halves = [(emb, w_in, 0), (hid, w_hid, 1)]
    mine = halves if nc == 1 else [halves[s]]
    for src, w, j in mine:
        x = _load_rows(src, R, H, None, nisa.engine.sync)
        wb = _bcast_row(w, R, H, nisa.engine.scalar)
        y = _rms(x, wb, R, H, eps)
        nisa.dma_copy(dst=out[0:R, j * H:(j + 1) * H], src=y, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    return out


@nki.jit
def draft_mlp(a, hid, w_post, w_gu, w_down, sel=None, eps=1e-6):
    """a, hid [Ra, H] bf16 (attention all-reduce output, residual), w_post [1, H], w_gu [H, 2I] (gate | up),
    w_down [I, H]; sel [R, 1] int32 (optional: the rows to take, else R = Ra) -> (h [R, H], partial [R, H]) bf16:
    h = a + hid, partial = (silu(g) * u) @ w_down with [g | u] = rms(h) * w_post @ w_gu."""
    Ra, H = a.shape
    R = Ra if sel is None else sel.shape[0]
    I2 = w_gu.shape[1]
    I = I2 // 2
    KT = H // P
    KI = -(-I // P)
    kernel_assert(R <= P and H % P == 0 and I2 <= 2 * BANK, "R <= 128, H % 128 == 0, 2I <= 1024")
    _, nc, s = get_verified_program_sharding_info("draft_mlp", (0, 1))
    Hc = H // nc
    c0 = s * Hc
    h_out = nl.ndarray((R, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    p_out = nl.ndarray((R, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    # weights first (they do not wait on the inputs): gate/up in two halves of the contraction on two queues, then
    # this core's down columns
    half = (KT // 2) * P
    wgu = [(_load_weight(w_gu, 0, half, 0, I2, nisa.engine.sync), KT // 2),
           (_load_weight(w_gu, half, H - half, 0, I2, nisa.engine.scalar), KT - KT // 2)]
    wdn = []
    for j in range(KI):
        rows = min(P, I - j * P)
        t = nl.ndarray((P, 1, Hc), dtype=w_down.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t[0:rows, 0, 0:Hc], src=w_down[j * P:j * P + rows, c0:c0 + Hc],
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync if j % 2 else nisa.engine.scalar)
        wdn.append((t, rows))
    sel_sb = None
    if sel is not None:
        sel_sb = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)[:R]
        nisa.dma_copy(dst=sel_sb, src=sel, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    x_a = _load_rows(a, R, H, sel_sb, nisa.engine.sync)
    x_h = _load_rows(hid, R, H, sel_sb, nisa.engine.scalar)
    wb = _bcast_row(w_post, R, H, nisa.engine.sync)
    h = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf)[:R]
    nisa.tensor_tensor(dst=h, data1=x_a, data2=x_h, op=nl.add, engine=nisa.engine.vector)
    nisa.dma_copy(dst=h_out[0:R, c0:c0 + Hc], src=h[0:R, c0:c0 + Hc], dge_mode=nisa.dge_mode.hwdge,
                  engine=nisa.engine.scalar)
    m = _rms(h, wb, R, H, eps)
    mT = _transpose(m, R, KT)
    gu = _matmul_rows(mT, KT, R, wgu, I2, nl.bfloat16)                                    # [R, 2I] bf16
    sg = nl.ndarray((P, I), dtype=nl.bfloat16, buffer=nl.sbuf)[:R]
    nisa.activation(dst=sg, op=nl.silu, data=gu[0:R, 0:I])
    act = nl.ndarray((P, KI * P), dtype=nl.bfloat16, buffer=nl.sbuf)[:R]
    nisa.tensor_tensor(dst=act[0:R, 0:I], data1=sg, data2=gu[0:R, I:I2], op=nl.multiply, engine=nisa.engine.vector)
    # act^T [128, KI, R]; the last tile holds I - (KI - 1) * 128 rows
    tp = nl.ndarray((P, KI, R), dtype=nl.bfloat16, buffer=nl.psum)
    for j in range(KI):
        rows = min(P, I - j * P)
        nisa.nc_transpose(dst=tp[0:rows, j, 0:R], data=act[0:R, j * P:j * P + rows])
    aT = nl.ndarray((P, KI, R), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(KI):
        rows = min(P, I - j * P)
        nisa.tensor_copy(dst=aT[0:rows, j, 0:R], src=tp[0:rows, j, 0:R], engine=nisa.engine.vector)
    nb = -(-Hc // BANK)
    ps = nl.ndarray((R, nb, BANK), dtype=nl.float32, buffer=nl.psum)
    for j, (w_sb, rows) in enumerate(wdn):
        for b in range(nb):
            bw = min(BANK, Hc - b * BANK)
            nisa.nc_matmul(dst=ps[0:R, b, 0:bw], stationary=aT[0:rows, j, 0:R],
                           moving=w_sb[0:rows, 0, b * BANK:b * BANK + bw], accumulate=j > 0)
    po = nl.ndarray((P, Hc), dtype=nl.bfloat16, buffer=nl.sbuf)[:R]
    for b in range(nb):
        bw = min(BANK, Hc - b * BANK)
        nisa.tensor_copy(dst=po[0:R, b * BANK:b * BANK + bw], src=ps[0:R, b, 0:bw],
                         engine=nisa.engine.vector if b % 2 == 0 else nisa.engine.scalar)
    nisa.dma_copy(dst=p_out[0:R, c0:c0 + Hc], src=po, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    return h_out, p_out


@nki.jit
def draft_lm(p, h, w_norm, w_lm, voff, eps=1e-6, want_h2=True):
    """p, h [R, H] bf16 (MLP all-reduce output, residual), w_norm [1, H], w_lm [H, V] (this rank's draft-vocabulary
    shard), voff [1, 1] fp32 (the shard's first id) -> (h2 [R, H] bf16, cand [R, 2] fp32): h2 = p + h, cand = the
    maximum bf16 logit of rms(h2) * w_norm @ w_lm and the first id holding it (+ voff)."""
    R, H = p.shape
    V = w_lm.shape[1]
    KT = H // P
    kernel_assert(R <= P and H % P == 0, "R <= 128, H % 128 == 0")
    _, nc, s = get_verified_program_sharding_info("draft_lm", (0, 1))
    Vc = -(-V // nc)
    v0 = s * Vc
    Vm = min(Vc, V - v0)
    Hc = H // nc
    c0 = s * Hc
    h2_out = nl.ndarray((R, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    cand = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.shared_hbm)

    half = (KT // 2) * P
    wl = [(_load_weight(w_lm, 0, half, v0, Vm, nisa.engine.sync), KT // 2),
          (_load_weight(w_lm, half, H - half, v0, Vm, nisa.engine.scalar), KT - KT // 2)]
    x_p = _load_rows(p, R, H, None, nisa.engine.sync)
    x_h = _load_rows(h, R, H, None, nisa.engine.scalar)
    wb = _bcast_row(w_norm, R, H, nisa.engine.sync)
    off = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:R]
    nisa.dma_copy(dst=off, src=voff.ap(pattern=[[0, R], [1, 1]], offset=0), dge_mode=nisa.dge_mode.hwdge,
                  engine=nisa.engine.scalar)
    h2 = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf)[:R]
    nisa.tensor_tensor(dst=h2, data1=x_p, data2=x_h, op=nl.add, engine=nisa.engine.vector)
    if want_h2:
        nisa.dma_copy(dst=h2_out[0:R, c0:c0 + Hc], src=h2[0:R, c0:c0 + Hc], dge_mode=nisa.dge_mode.hwdge,
                      engine=nisa.engine.scalar)
    n = _rms(h2, wb, R, H, eps)
    nT = _transpose(n, R, KT)
    lg = _matmul_rows(nT, KT, R, wl, Vm, nl.bfloat16)                                       # [R, Vm] bf16 logits
    top8 = nl.ndarray((P, 8), dtype=nl.bfloat16, buffer=nl.sbuf)[:R]
    nisa.max8(dst=top8, src=lg)
    idx8 = nl.ndarray((P, 8), dtype=nl.uint32, buffer=nl.sbuf)[:R]
    nisa.nc_find_index8(dst=idx8, data=lg, vals=top8)
    mine = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=mine[0:R, 0:1], src=top8[0:R, 0:1], engine=nisa.engine.vector)
    nisa.tensor_copy(dst=mine[0:R, 1:2], src=idx8[0:R, 0:1], engine=nisa.engine.vector)
    # the id: index + this core's first column + the shard's first id
    nisa.scalar_tensor_tensor(dst=mine[0:R, 1:2], data=mine[0:R, 1:2], op0=nl.add, operand0=float(v0),
                              op1=nl.add, operand1=off)
    if nc == 1:
        nisa.dma_copy(dst=cand, src=mine, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        return h2_out, cand
    other = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.sendrecv(src=mine, dst=other, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
    lo, hi = (mine, other) if s == 0 else (other, mine)
    res = nl.ndarray((R, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=res[0:R, 0:1], data1=lo[0:R, 0:1], data2=hi[0:R, 0:1], op=nl.maximum)
    gt = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:R]
    nisa.tensor_tensor(dst=gt, data1=hi[0:R, 0:1], data2=lo[0:R, 0:1], op=nl.greater)
    d = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:R]
    nisa.tensor_tensor(dst=d, data1=hi[0:R, 1:2], data2=lo[0:R, 1:2], op=nl.subtract)
    nisa.tensor_tensor(dst=d, data1=d, data2=gt, op=nl.multiply)
    nisa.tensor_tensor(dst=res[0:R, 1:2], data1=lo[0:R, 1:2], data2=d, op=nl.add)
    if s == 0:
        nisa.dma_copy(dst=cand, src=res, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    return h2_out, cand
