"""The prefill's programs as pure functions of tensors (eager on the host for world-1 checks, torch.compile'd on the
device). Layer behaviour is selected by a static role layer id (groups of identical structure share one program):
encoder groups [2..7], [8..13], [14..19] all run with roles 2..7; decoder tail groups [20..23] (candidate source) and
[24..27], [28..31], [32..35], [36..39] (candidate users) with roles 20..23 / 24..27.
"""
from __future__ import annotations

import torch

from dsv41pf import layer as LY
from dsv41pf import ops

HC = 4
import os as _os

DEBUG = _os.environ.get("DSV41PF_DEBUG_HID") == "1"; DET_DUMP = _os.environ.get("DSV41PF_DET_DUMP") == "1"  # noqa: E702 per-layer hc-mean hidden of P-1; tail group 0 full states


HC_CAP_OFF = __import__("os").environ.get("DSV41PF_HC_CAP_OFF") == "1"  # check only

def _dbg(comm, h, st, acc):
    if DEBUG:
        acc.append(take_rows(comm, h.float().mean(1), st["dbg_take"], st["dbg_own"])[0])


def _tails(win_buf, st):
    return win_buf.index_select(0, st["tail_rows"])


def enc_pre(Ws, cfg, comm, kern, t, h0, emb1, st, prior0, prior1):
    """embed -> L0 -> engram + L1. h0 [R, D] bf16. Returns h, pre, [tail0, tail1] (window KV of the step's last
    128 real positions)."""
    ops.set_ident(st.get("ident"))
    h = h0.unsqueeze(1).expand(-1, HC, -1).contiguous()
    pre = torch.zeros(h.shape[0], HC, dtype=torch.float32, device=h.device)
    pre[:, 0] = 1.0
    tails, dbg = [], []
    for L, W, prior in ((0, Ws[0], prior0), (1, Ws[1], prior1)):
        if L == 1:
            h = LY.engram(W, h, emb1)
        h, pre, wb = LY.attn_block(W, L, cfg, h, pre, st, comm, kern, {}, t, prior=prior)
        tails.append(_tails(wb, st))
        h, pre = LY.ffn_block(W, L, cfg, h, pre, st, comm, kern, t)
        _dbg(comm, h, st, dbg)
    return h, pre, tails + dbg


def enc_engram(W, h, emb, st):
    ops.set_ident(st.get("ident"))
    return LY.engram(W, h, emb)


def enc_group(Ws, cfg, comm, kern, t, h, pre, st, comp2, idxk2, priors):
    """6 layers (source + 5 reuse, roles 2..7). Returns h, pre, comp2, idxk2, tails[6], carry [R, 1024]."""
    ops.set_ident(st.get("ident"))
    ctx = {"comp2": comp2, "idxk2": idxk2}
    tails, dbg = [], []
    for j, W in enumerate(Ws):
        L = 2 + j
        h, pre, wb = LY.attn_block(W, L, cfg, h, pre, st, comm, kern, ctx, t, prior=priors[j])
        tails.append(_tails(wb, st))
        h, pre = LY.ffn_block(W, L, cfg, h, pre, st, comm, kern, t)
        _dbg(comm, h, st, dbg)
    if LY.INPLACE:
        return h, pre, None, None, tails + dbg, ctx["carry"]
    return h, pre, ctx["comp2"], ctx["idxk2"], tails + dbg, ctx["carry"]


def enc_l20(W, cfg, comm, h, pre, st, comp1, idxk1):
    """Layer 20's compressor (ratio 1) + index keys of the step's rows into the replicated caches."""
    ops.set_ident(st.get("ident"))
    x = ops.rmsnorm(ops.hc_pre(h, pre), W["attn_norm"])
    from dsv41pf.quant import rb

    lat = ops.rmsnorm(rb(ops.barrier(x) @ W["cmp_wkv"]), W["cmp_norm"])  # bf16 Linear, no act quant
    from dsv41pf.quant import fp4_e4m3_fq, fp4_fq

    ik = fp4_fq(ops.rope(ops.rmsnorm(rb(ops.barrier(lat) @ W["idx_wk"]), W["idx_knorm"]), st["cos_c"], st["sin_c"]))
    ck = fp4_e4m3_fq(ops.rope(lat, st["cos_c"], st["sin_c"]), 16)
    slots = st["slots1"]
    if LY.INPLACE:
        comp1.index_put_((slots,), ops.kv_gather(comm, ck))
        idxk1.index_put_((slots,), ops.kv_gather(comm, ik))
        return ik[:1]  # (a token output; the caches are updated in place)
    comp1 = comp1.index_put((slots,), comm.world_gather(ck, 0))
    idxk1 = idxk1.index_put((slots,), comm.world_gather(ik, 0))
    return comp1, idxk1


def take_rows(comm, x, take, own):
    """One-hot gather over the world: out[i] = x[take[i]] of the rank with own[i] == 1 (exact: one non-zero term)."""
    y = x.index_select(0, take).float() * own.view(-1, *([1] * (x.dim() - 1)))
    return comm.world_sum(y)


def tail_group(Ws, role0, cfg, comm, kern, t, h, pre, st, comp1, idxk1, sel, cand, capture=False):
    """4 decoder layers on the tail rows (roles role0 .. role0+3; role0 20: candidate source). Returns
    h, pre, sel, cand, wins[4] ([128, 512] in position order), captured mean-hc inputs (capture: L37..39)."""
    ops.set_ident(st.get("ident"))
    ctx = {"comp1": comp1, "idxk1": idxk1, "sel": sel, "cand": cand}
    wins, cap, dbg = [], [], []
    hc_saved = ops._HC[0]
    if capture and HC_CAP_OFF:  # check: XLA mHC in this program
        ops.set_hc(None)
    for j, W in enumerate(Ws):
        L = role0 + j
        if capture and j >= 1:
            cap.append(LY.rb(h.float().mean(1)))
        h, pre, wb = LY.attn_block(W, L, cfg, h, pre, st, comm, kern, ctx, t, tail=True); _det(role0, dbg, h, wb, pre, ctx["x_local"], ctx["kv_local"], ctx["kv_all"])  # noqa: E702
        wins.append(wb.index_select(0, st["tail_rows"]))
        h, pre = LY.ffn_block(W, L, cfg, h, pre, st, comm, kern, t)
        _dbg(comm, h, st, dbg); _det(role0, dbg, h, pre)  # noqa: E702
    ops.set_hc(hc_saved); _det(role0, dbg, ctx["sel"], ctx["cand"])  # noqa: E702
    if "dump" in ctx:  # DSV41PF_TAIL_CHECK: the L20 indexer inputs / selections as extra outputs
        dbg = dbg + list(ctx["dump"])
    return h, pre, ctx["sel"], ctx["cand"], wins + dbg, (torch.cat(cap, -1) if capture else None)


def tail_head(Wm, cfg, comm, t, h, pre, st, mh):
    """After L39 on the tail rows: hc_pre of the final streams (all tail rows, world order) and the DSpark window
    KV of the 3 draft layers ([3, 128, 512] world order) from main_hidden mh [R, 15360] fp32."""
    ops.set_ident(st.get("ident"))
    xf = comm.world_gather(ops.hc_pre(h, pre), 0)  # [128, D] world order
    mhQ = comm.tp_gather(mh.to(torch.bfloat16), 0)  # [Q, 15360]; reference: main_proj(bf16 main_hidden)
    mx = ops.linear_q(mhQ, Wm["main_proj"])  # [Q, 5120 / tp]
    mx = comm.tp_gather(mx, 1) if not comm.single else mx  # [Q, 5120]
    mx = ops.rmsnorm(mx, Wm["main_norm"])
    if not comm.single:
        R = h.shape[0]
        mx = mx.index_select(0, t * R + torch.arange(R, device=mx.device)) if not isinstance(t, int) else mx[t * R:(t + 1) * R]
    kvs = []
    for j in range(3):
        kv = ops.rmsnorm(ops.linear_q(mx, Wm[f"wkv{j}"]), Wm[f"kv_norm{j}"])
        kv = LY.act_quant_fq(ops.rope(kv, st["cos_b"], st["sin_b"]))
        kvs.append(ops.kv_gather(comm, kv))
    return xf, torch.stack(kvs), comm.world_gather(mh, 0)


def _det(role0, acc, *ts):
    """DSV41PF_DET_DUMP: tail group 0's per-layer states as extra outputs (determinism bisect)."""
    if DET_DUMP and role0 == 20:
        acc.extend(t.clone() for t in ts)
