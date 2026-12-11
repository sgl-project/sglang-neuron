"""dsv41cp encoder programs (S2/S4): pure functions of tensors, torch.compile'd per (name, chunk bucket) by the engine.
The layer math is dsv41pf's; attention is dsv41cp.attn (local store writes + gathered reads), the FFN dsv41cp.mlp.

  enc_pre:   embedding rows -> L0 -> (Engram) + L1                         (attention ratio 0)
  enc_group: the 6 layers of a kv-source group [2..7] / [8..13] / [14..19] (ratio 2; the source layer writes CMP2_g /
             IDX2_g and gathers the group's compressed context once)
  enc_l20:   layer 20's ratio-1 compressor + index keys of the step's rows -> CMP1 / IDX1 (local writes)
Program args: (W..., h, pre, st (device tensors), *store tensors); st's Python ints and the store names are closed
over (static per program)."""
from __future__ import annotations

import torch

from dsv41cp import attn as A
from dsv41cp import mlp as M
from dsv41pf import layer as LY
from dsv41pf import ops
from dsv41pf.quant import fp4_e4m3_fq, fp4_fq, rb

HC = 4
GROUPS = ((2, 8), (8, 14), (14, 20))
DBG = __import__("os").environ.get("DSV41CP_DBG", "0") == "1"  # A1 numerics dump: extra per-sublayer outputs (debug only)


def _dbg_route(W, cfg, kern, h, pre, comm):
    """(DBG) the FFN gate of the sublayer about to run: (idx [R, 6] i32, w [R, 6] fp32), recomputed (same ops)."""
    x = ops.hc_front(h, pre, W["hc_ffn_fn"], W["hc_ffn_scale"], W["hc_ffn_base"], W["ffn_norm"])[0]
    rt = kern.extras.get("route") if not comm.single else None
    w, idx = rt(x, W["gate_w"], W["gate_b"], cfg["route_scale"]) if rt is not None else LY.fixed_rows(
        lambda x_: ops.route(x_, W["gate_w"], W["gate_b"], cfg["n_activated_experts"], cfg["route_scale"]), x)
    return idx.to(torch.int32), w.float()


def enc_pre(Ws, cfg, comm, kern, t, h0, emb1, st, stores, tag="pre"):
    ops.set_ident(st.get("ident"))
    h = h0.unsqueeze(1).expand(-1, HC, -1).contiguous()
    pre = torch.zeros(h.shape[0], HC, dtype=torch.float32, device=h.device)
    pre[:, 0] = 1.0
    ctx = {}
    dbg = []
    if DBG:
        ctx["_dbgL"] = []
    for Li, W in ((0, Ws[0]), (1, Ws[1])):
        if Li == 1 and emb1 is not None:
            h = LY.engram(W, h, emb1)
            if DBG:
                dbg.append(h)
        h, pre = A.attn_block(W, Li, cfg, h, pre, st, comm, kern, ctx, t, stores, tag=f"{tag}{Li}")
        if DBG:
            dbg += [h, pre, *_dbg_route(W, cfg, kern, h, pre, comm)]
        if DBG:
            dl = []
            h, pre = M.mlp_block(W, Li, cfg, h, pre, st, comm, kern, t, dbg=dl)
            dbg += [h, pre] + ctx["_dbgL"] + dl
            ctx["_dbgL"] = []
        else:
            h, pre = M.mlp_block(W, Li, cfg, h, pre, st, comm, kern, t)
    return (h, pre, *dbg) if DBG else (h, pre)


def enc_kvsrc(W, first, cfg, comm, kern, t, h, pre, st, stores, emb=None):
    """The group's kv-source compressor writes (layer `first`; Engram first when L14). Returns carry."""
    ops.set_ident(st.get("ident"))
    if first == 14 and emb is not None:
        h = LY.engram(W, h, emb)
    return A.kv_source(W, first, cfg, h, pre, st, comm, kern, stores)


def enc_gather(g, comm, kern, st, stores, tag="gat", bufs=None):
    ops.set_ident(st.get("ident"))
    c, k = A.gather_comp2(g, st, comm, kern, stores, tag=tag, bufs=bufs)
    return (c, k) if bufs is None else c[:1]  # (persistent buffers: written in place; a token output)


def enc_group(Ws, first, cfg, comm, kern, t, h, pre, st, stores, emb=None, tag="grp", comp=None, keys=None):
    """Layers first .. first + len(Ws) - 1 (Engram before L14 when emb is given); comp / keys: the group's gathered
    compressed context (enc_gather), else the source layer writes + gathers itself. Returns h, pre, carry."""
    ops.set_ident(st.get("ident"))
    ctx = {} if comp is None else {"comp2": comp, "idxk2": keys, "carry": None}
    dbg = []
    if DBG:
        ctx["_dbg"] = True
    for j, W in enumerate(Ws):
        Li = first + j
        if Li == 14 and emb is not None:
            h = LY.engram(W, h, emb)
            if DBG:
                dbg.append(h)
        h, pre = A.attn_block(W, Li, cfg, h, pre, st, comm, kern, ctx, t, stores, tag=f"{tag}{Li}")
        if DBG:
            dbg += [h, pre, *_dbg_route(W, cfg, kern, h, pre, comm)]
            if f"iq{Li}" in ctx:
                dbg += [ctx["sel"], ctx[f"iq{Li}"], ctx[f"iw{Li}"]]
        h, pre = M.mlp_block(W, Li, cfg, h, pre, st, comm, kern, t)
        if DBG:
            dbg += [h, pre]
    return (h, pre, ctx["carry"], *dbg) if DBG else (h, pre, ctx["carry"])


def _l20_pre(W, h, pre, cos, sin, x=None):
    """enc_l20's XLA compressor of the step's rows: (ck_pre [R, 512], ik_pre [R, 128]) before the quantizers."""
    if x is None:
        x = ops.rmsnorm(ops.hc_pre(h, pre), W["attn_norm"])
    lat = ops.rmsnorm(rb(ops.barrier(x) @ W["cmp_wkv"]), W["cmp_norm"])
    ik_pre = ops.rope(ops.rmsnorm(rb(ops.barrier(lat) @ W["idx_wk"]), W["idx_knorm"]), cos, sin)
    return ops.rope(lat, cos, sin), ik_pre


_L20K = []


def _l20_pre_nki(W, h, pre, cos, sin):
    """(A1) _l20_pre with every reduction in NKI: x = hc_front's x (hc_pre + rmsnorm), the two GEMMs (kernels/linear),
    the two norms (kernels/a1_fix.rmsnorm_rows_kernel); RoPE stays XLA (elementwise)."""
    if not _L20K:
        from dsv41pf.kernels import LNC, _wrap, linear_fns
        from dsv41pf.kernels.a1_fix import rmsnorm_rows_kernel
        k = _wrap("a1_rmsnorm_rows", rmsnorm_rows_kernel)[LNC]
        _L20K.extend([linear_fns()[0], lambda x_, w_: k(x_.contiguous(), w_.float().reshape(1, -1).contiguous(), float(ops.EPS))])
    lin, rn = _L20K
    x = ops.hc_front(h, pre, W["hc_attn_fn"], W["hc_attn_scale"], W["hc_attn_base"], W["attn_norm"])[0]
    lat = rn(lin(x, W["cmp_wkv"], False), W["cmp_norm"])
    ik_pre = ops.rope(rn(lin(lat, W["idx_wk"], False), W["idx_knorm"]), cos, sin)
    return ops.rope(lat, cos, sin), ik_pre


def enc_l20(W, cfg, comm, h, pre, st, stores):
    """Layer 20's compressor (ratio 1): CMP1 rows (TP rank t: sub-block t of the CP rows) and IDX1 keys (all CP rows)
    of the step's positions, written locally (dsv41pf programs.enc_l20's math)."""
    ops.set_ident(st.get("ident"))
    if LY.FIX_ROWS and h.device.type != "cpu":  # A1 (every bucket): the compressor's GEMMs and norms in row-count-free NKI
        ck_pre, ik_pre = _l20_pre_nki(W, h, pre, st["cos_c"], st["sin_c"])
    elif LY.FIX_ROWS and h.shape[0] < LY.FIX_ROWS:  # (CPU) on the 16384 program's row count (layer.FIX_ROWS)
        ck_pre, ik_pre = LY.fixed_rows(lambda h_, p_, c_, s_: _l20_pre(W, h_, p_, c_, s_), h, pre, st["cos_c"], st["sin_c"])
    else:
        ck_pre, ik_pre = _l20_pre(W, h, pre, st["cos_c"], st["sin_c"])
    if A.L.KV8.NATIVE:  # FP8-native: quantize + emit in NKI on this rank's rows, records over the TP gather
        crec, irec, flags = A.L.KV8.rec_quant_fn()(ck_pre, ik_pre, 32)
        if not comm.single:
            crec, irec = comm.tp_gather(crec, 0), comm.tp_gather(irec, 0)
        stores["cmp1"].index_put_((st["win_slots"],), crec.index_select(0, st["win_mine"]))
        slots = st["idx1_slots"].to(torch.int64)
        stores["idx1"].index_put_((torch.div(slots.reshape(-1, 32)[:, 0], 32, rounding_mode="trunc"),), irec)
        if "kv8_bad" in st:
            fs = flags.sum(0, keepdim=True).to(torch.int32)
            st["kv8_bad"][2, 20:21].add_(fs[0, 1:2])
            st["kv8_bad"][3, 20:21].add_(fs[0, 0:1])
        return crec[:1]
    if A.L.KV8.REC_ON:  # Build 1: records of the bf16 build's exact quantizer outputs (kernels/kv_src_rec)
        # the producer graph is kept exactly the bf16 build's (quantizers -> TP gather): a changed consumer changed
        # L20's fused numerics (rec_c4 / rec_c5: 57 CMP1 / 16 IDX1 elements); the encoder then runs on the CP rows
        ck, ik = fp4_e4m3_fq(ck_pre, 16), fp4_fq(ik_pre)
        if not comm.single:
            ck, ik = comm.tp_gather(ck, 0), comm.tp_gather(ik, 0)
        crec, irec, flags = A.L.KV8.rec_enc_y_fn()(ck, ik, 32)
        stores["cmp1"].index_put_((st["win_slots"],), crec.index_select(0, st["win_mine"]))
        slots = st["idx1_slots"].to(torch.int64)
        stores["idx1"].index_put_((torch.div(slots.reshape(-1, 32)[:, 0], 32, rounding_mode="trunc"),), irec)
        if "kv8_bad" in st:
            fs = flags.sum(0, keepdim=True).to(torch.int32)
            st["kv8_bad"][1, 20:21].add_(fs[0, 2:3])
            st["kv8_bad"][2, 20:21].add_(fs[0, 1:2])
            st["kv8_bad"][3, 20:21].add_(fs[0, 0:1])
        return crec[:1]  # a collective output (as ik[:1] was): an NKI output slice failed to lower (NCC_EBIR030)
    ik = fp4_fq(ik_pre)
    ck = fp4_e4m3_fq(ck_pre, 16)
    if not comm.single:
        ck, ik = comm.tp_gather(ck, 0), comm.tp_gather(ik, 0)  # [Q, *] the CP rows
    stores["cmp1"].index_put_((st["win_slots"],), A.L.KV8.comp_put(ck.index_select(0, st["win_mine"]), st, 20))
    stores["idx1"].index_put_(*A.L.KV8.idx_args((st["idx1_slots"],), ik, 32, st, 20))
    return ik[:1]
