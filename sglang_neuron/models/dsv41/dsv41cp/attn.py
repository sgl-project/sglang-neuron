"""S2: the encoder attention sublayer (L0..19) on the dsv41cp layout: dsv41pf.layer.attn_block's math with Hy4's KV
discipline:

  * the step's window KV / ratio-2 compressed rows / index keys are WRITTEN LOCALLY into the CP-index stores (each TP
    rank writes its sub-block of the CP rows, a TP all-gather of the residual rows first, as Hy4's kv_a parts);
  * READ through the live-piece gathers (kernels/tail_gather, Hy4's tp_pieces / cp_key_pieces kernels with per-call
    names; XLA cp_gather(tp_gather) without them): the window buffer = the WIN_L pages of [S - 128, S + n), the
    compressed context = the CMP2_g pages of [0, S + n), the index keys = IDX2_g in logical group order;
  * the indexer selects logical groups; the sparse attention reads arbitrary rows of the gathered buffers through
    st["win_rows"] (window) and the group -> context-row map of sel (cmp2_row).
No world all-gather of any KV; the remaining collectives are Hy4's (TP gathers / scatters). The math (hc front, attn
front, rope, act_quant, q path, indexer, sparse attention, o-path, hc post) is dsv41pf's, unchanged."""
from __future__ import annotations

import torch

from dsv41cp import layout as L
from dsv41pf import layer as LY
from dsv41pf import ops
from dsv41pf.quant import act_quant_fq

CMP2_PAGE = L.CMP2_SUB  # 4 CMP2 rows a page a rank


def cmp2_row(groups, ctx_pages: int, pieces: int = 1):
    """Row of each logical ratio-2 group in the gathered CMP2 context [pieces, TP, CP, ctx_pages / pieces, 4]."""
    g = groups.to(torch.int64)
    s = torch.div(g, L.GROUPS, rounding_mode="trunc")  # the group's block
    ib = g - s * L.GROUPS
    t = torch.div(ib, CMP2_PAGE, rounding_mode="trunc")
    j = ib - t * CMP2_PAGE
    k = torch.div(s, L.CP, rounding_mode="trunc")
    c = s - k * L.CP
    per = ctx_pages // pieces
    piece = torch.div(k, per, rounding_mode="trunc")
    return (((piece * L.TP + t) * L.CP + c) * per + (k - piece * per)) * CMP2_PAGE + j


def _ctx_gather(comm, kern, local, live, pieces, tag):
    ex = getattr(kern, "extras", {}) or {}
    if comm.single:
        return local
    if "tail_ctx_gather" in ex and local.device.type != "cpu" or pieces > 1:
        return ex["tail_ctx_gather"](local, live, pieces, tag=tag)
    return comm.tp_gather(comm.cp_gather(local, 0), 0)


def _key_gather(comm, kern, local, live, pieces, block, tag):
    """Logical-order keys of `block` rows a page (IDX2: 16 groups, IDX1: 32 positions)."""
    ex = getattr(kern, "extras", {}) or {}
    if comm.single:
        return local
    if "key_gather_block" in ex and local.device.type != "cpu" or pieces > 1:
        return ex["key_gather_block"](local, live, pieces, block, tag=tag)
    rm = comm.cp_gather(local, 0)  # [CP, pages, block] rank-major
    pages = local.shape[0] // block
    return rm.view(L.CP, pages, block, -1).transpose(0, 1).reshape(-1, local.shape[1])


def attn_block(W, Li, cfg, h, pre, st, comm, kern, ctx, t, stores, *, tag="", tl=None):
    """Encoder layer Li's attention on this rank's residual rows (h [R, 4, D], pre [R, 4]); stores: this rank's
    {name: tensor}; ctx carries the group's compressed context / keys / selection between the group's layers.
    Returns (h, pre_ffn). tl (ENC2 reused group program): the group-relative layer slot used in kernel tags and the
    KV8 counter instead of Li (no Li-dependent constant in the traced graph)."""
    lt = Li if tl is None else tl
    ratio = cfg["compress_ratios"][Li]
    fam = "c" if ratio else "b"
    cos, sin = st["cos_" + fam], st["sin_" + fam]
    cosQ, sinQ = st["cosQ_" + fam], st["sinQ_" + fam]
    x, pre_ffn, post, comb = ops.hc_front(h, pre, W["hc_attn_fn"], W["hc_attn_scale"], W["hc_attn_base"],
                                          W["attn_norm"])
    af = kern.extras.get("attn_front") if not comm.single else None
    if af is not None:
        qr, kv = af(x, W["wq_a"], W["wkv"], W["q_norm"], W["kv_norm"], cos, sin)
    else:
        qr = ops.rmsnorm(ops.linear_q(x, W["wq_a"]), W["q_norm"])
        kv = ops.rmsnorm(ops.linear_q(x, W["wkv"]), W["kv_norm"])
        kv = act_quant_fq(ops.rope(kv, cos, sin))  # [R, 512]
    # ---- window KV: write this TP rank's sub-block of the CP rows, then read the window pages
    win = stores[f"win{Li}"]
    kv_cp = comm.tp_gather(kv, 0) if not comm.single else kv  # [Q, 512] CP rows
    win.index_put_((st["win_slots"],), L.KV8.win_put(kv_cp.index_select(0, st["win_mine"]), st, lt))  # KV8 records
    win_buf = _ctx_gather(comm, kern, L.KV8.win_get(win.index_select(0, st["win_ctx"])), st["win_live"], 1, f"{tag}w{lt}")
    if ctx.get("_dbg"):
        ctx[f"wb{Li}"] = win_buf
    # ---- q path (dsv41pf)
    qrQ = comm.tp_gather(qr, 0)
    lin = kern.extras.get("linear") if not comm.single else None
    qh = (lin(qrQ, W["wq_b"], True) if lin is not None else ops.linear_q(qrQ, W["wq_b"])).unflatten(-1, (-1, 512))
    epi = kern.attention is not None and kern.extras.get("attn_epi", False)
    if not epi:
        qh = ops.rope(qh, cosQ, sinQ)
    q = LY._my_rows_of_heads(qh, comm, t)
    dd = ctx.get("_dbgL") if Li in (0, 1) else None  # (DSV41CP_DBG) layer-0/1 attention internals
    if dd is not None:
        dd += [qrQ, qh, q]
    comp, csel = None, None
    if ratio == 2:
        g = {2: 0, 8: 1, 14: 2}.get(Li)  # this layer's kv-source group (source layers only)
        if Li in cfg["kv_source_layers"] and "comp2" not in ctx:  # (preset: kv_source() + gather_comp2() ran)
            carry = L.KV8.kv_src_write(kern, W, x, st, comm, stores, g, Li, L.GROUPS)  # records at the quant point (REC_ON)
            cmp2, idx2 = stores[f"cmp2_{g}"], stores[f"idx2_{g}"]
            ctx["comp2"] = _ctx_gather(comm, kern, L.KV8.comp_get(cmp2.index_select(0, st["cmp2_ctx"])), st["live_pieces"],
                                       st["pieces"], f"{tag}c{lt}")
            keys = _key_gather(comm, kern, (idx2.index_select(0, st["idx2_ctx"]) if idx2.shape[1] == 128 else L.KV8.idx_get(idx2, st["idx2_ctx"], L.GROUPS)), st["live_pieces"], st["pieces"],
                               L.GROUPS, f"{tag}k{lt}")
            kidx = torch.arange(keys.shape[0], device=keys.device)
            ctx["idxk2"] = torch.where((kidx < st["kvalid2"].to(torch.int64).reshape(1))[:, None], keys,
                                       torch.zeros_like(keys))
            ctx["carry"] = carry
        comp = ctx["comp2"]
        if Li in cfg["index_source_layers"]:
            ctx["sel"] = LY._index_encoder(W, x, qr, st, ctx, kern, cfg)  # logical groups, -1 none
            if ctx.get("_dbg"):  # (DSV41CP_DBG) the indexer's query / weights, recomputed (same ops)
                ctx[f"iq{Li}"], ctx[f"iw{Li}"] = LY._index_front(W, x, qr, st, kern)
        s = ctx["sel"]
        csel = torch.where(s >= 0, cmp2_row(s.clamp(min=0), st["ctx_pages"], st["pieces"]).to(s.dtype),
                           torch.full_like(s, -1))
    if comp is None:
        comp = win_buf[:1]
        csel = torch.full((x.shape[0], 512), -1, dtype=torch.int32, device=x.device)
    sel = torch.cat([st["win_rows"], csel], 1)
    att = kern.attention or LY.attention_torch
    if epi:
        o = att(q, win_buf, comp, sel, W["attn_sink"], 512 ** -0.5, cos, sin)
    else:
        o = att(q, win_buf, comp, sel, W["attn_sink"], 512 ** -0.5)
        o = ops.rope(o, cos, sin, inverse=True, row_dim=1 if o.dim() == 4 else 0)
        o = act_quant_fq(o)
    if dd is not None:
        dd.append(o)
    oQ = LY._heads_of_rows(o, comm, t)
    oQ = ops.barrier(oQ.reshape(oQ.shape[0], 2 if not comm.single else 8, 4096))
    op = kern.extras.get("o_path") if not comm.single else None
    if op is not None:
        y = op(oQ.reshape(oQ.shape[0], -1), W["wo_a"], W["wo_b"])
    else:
        og = LY.rb(torch.einsum("qgd,gdr->qgr", oQ, W["wo_a"])).flatten(1)
        y = ops.linear_q(og, W["wo_b"])
    if dd is not None:
        dd.append(y)
    y = LY.rb(comm.tp_scatter(y.float())) if not comm.single else y
    if dd is not None:
        dd.append(y)
    return ops.hc_post(y, h, post, comb), pre_ffn


def make_cp_gathers(lnc: int = 2) -> dict:
    """Kern.extras for the device: "tail_ctx_gather" (CP then TP live-piece gather) and "key_gather_block" (CP
    gather in logical block order, any rows-per-page block: IDX2 16, IDX1 32), the kernels of kernels/tail_gather
    (per-call names from `tag`)."""
    from dsv41cp.kernels import tail_gather as TG

    ex = TG.make_tail_gathers(lnc)
    cpc = tuple(tuple(g) for g in L.cp_groups())

    def key_gather_block(local, live, pieces, block, tag="key"):
        if local.shape[0] % (pieces * block):
            raise ValueError(f"{local.shape[0]} key rows are not {pieces} pieces of whole {block}-row blocks")
        return TG._WRAPPED["key"][lnc](local.contiguous(), live.reshape(1, 1).to(torch.int32), pieces=int(pieces),
                                       block=int(block), cp_cells=cpc, tag=tag)

    ex["key_gather_block"] = key_gather_block
    return ex


def kv_source(W, Li, cfg, h, pre, st, comm, kern, stores):
    """The kv-source layer's compressor + index keys of the step's groups, written locally into CMP2_g / IDX2_g (its
    own program, so the group's context gather can be a separate program). Returns carry [R, 1024]."""
    g = {2: 0, 8: 1, 14: 2}[Li]
    x = ops.hc_front(h, pre, W["hc_attn_fn"], W["hc_attn_scale"], W["hc_attn_base"], W["attn_norm"])[0]
    return L.KV8.kv_src_write(kern, W, x, st, comm, stores, g, Li, L.GROUPS)  # records at the quant point (REC_ON)


def gather_comp2(g, st, comm, kern, stores, tag="", bufs=None):
    """(context [ctx_pages 256, 512] in cmp2_row order, keys [ctx_pages 256, 128] logical, zero past kvalid2) of
    kv-source group g, the live pieces only: program outputs (one live copy, not per-program static scratch)."""
    cmp2, idx2 = stores[f"cmp2_{g}"], stores[f"idx2_{g}"]
    ex = getattr(kern, "extras", {}) or {}
    if bufs is not None and "ctx_into" in ex and not comm.single and L.KV8.READ8:  # FP8 readers
        comp = ex["ctx_into"](cmp2.index_select(0, st["cmp2_ctx"]), st["live_pieces"], st["pieces"], bufs["comp2"],
                              f"{tag}c{g}")  # comp RECORDS [ctx, 288] (cmp2_row order) for sparse_attn_fp8
        pages = torch.div(st["idx2_ctx"].reshape(-1, L.GROUPS)[:, 0], L.GROUPS, rounding_mode="trunc")
        tiles = ex["key_into"](idx2.index_select(0, pages), st["live_pieces"], st["pieces"], 1, bufs["tiles2"],
                               f"{tag}t{g}")  # IDX2 pair tiles in logical tile order
        keys = ex["idx_read8"](tiles, st["kvalid2"], bufs["keys2"], L.GROUPS)  # fp8 keys, zero past kvalid2
        return comp, keys
    if bufs is not None and "ctx_into" in ex and not comm.single:  # into the engine's persistent buffers (aliased)
        comp = ex["ctx_into"](L.KV8.comp_get(cmp2.index_select(0, st["cmp2_ctx"])), st["live_pieces"], st["pieces"], bufs["comp2"],
                              f"{tag}c{g}")
        keys = ex["key_into"]((idx2.index_select(0, st["idx2_ctx"]) if idx2.shape[1] == 128 else L.KV8.idx_get(idx2, st["idx2_ctx"], L.GROUPS)), st["live_pieces"], st["pieces"], L.GROUPS,
                              bufs["keys2"], f"{tag}k{g}")
        kidx = torch.arange(keys.shape[0], device=keys.device)
        keys.masked_fill_((kidx >= st["kvalid2"].to(torch.int64).reshape(1))[:, None], 0)  # in place (NaN-safe)
        return comp, keys
    comp = _ctx_gather(comm, kern, L.KV8.comp_get(cmp2.index_select(0, st["cmp2_ctx"])), st["live_pieces"], st["pieces"],
                       f"{tag}c{g}")
    keys = _key_gather(comm, kern, (idx2.index_select(0, st["idx2_ctx"]) if idx2.shape[1] == 128 else L.KV8.idx_get(idx2, st["idx2_ctx"], L.GROUPS)), st["live_pieces"], st["pieces"], L.GROUPS,
                       f"{tag}k{g}")
    kidx = torch.arange(keys.shape[0], device=keys.device)
    keys = torch.where((kidx < st["kvalid2"].to(torch.int64).reshape(1))[:, None], keys, torch.zeros_like(keys))
    return comp, keys
