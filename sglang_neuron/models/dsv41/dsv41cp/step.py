"""S2 host: a rank's step inputs (st) of an encoder chunk [S, S + n) of a request of P tokens on the dsv41cp layout:
dsv41pf's attention st keys (rope rows, real, ident, qbound2 / kvalid2, cosG / sinG) with the Hy4-store addressing
(attn.attn_block). Tensors are host torch (the engine uploads); "ctx_pages" / "pieces" are Python ints (program
shape)."""
from __future__ import annotations

import os

import torch

from dsv41cp import layout as L
from dsv41cp.ctxmap import context_row
from dsv41pf.layout import StepLayout


def _rows(tab, pos):
    return tab[0][pos].contiguous(), tab[1][pos].contiguous()


def _pages(table, a: int, b: int) -> torch.Tensor:
    pg = torch.as_tensor(table, dtype=torch.int64).reshape(-1)
    out = torch.zeros(b - a, dtype=torch.int64)
    m = min(b, pg.numel())
    if m > a:
        out[:m - a] = pg[a:m].clamp(min=0)
    return out


def encoder_inputs(rank: int, S: int, n: int, P: int, rope: dict, table, *, ctx_pages: int, pieces: int = 1,
                   write_from: int = 0) -> dict:
    """This rank's st of the encoder sub-chunk [S, S + n) of a P-token request. write_from: the call's cached prefix (radix hit / earlier calls): rows at positions < write_from are never
    written (a final sub-chunk that re-runs rows of the prefix for the tail window reads them from the stores, as Hy4
    writes only positions >= its hit boundary): their slots address page 0, SGLang's reserved page."""
    if S % L.GRANULE or n % L.GRANULE:
        raise ValueError(f"chunk [{S}, +{n}) is not {L.GRANULE}-aligned")
    if ctx_pages * L.GRANULE < S + n or ctx_pages % pieces:
        raise ValueError(f"context bucket {ctx_pages} pages / {pieces} pieces for [{S}, +{n})")
    lay = StepLayout(n, L.BLOCK, L.CP, L.TP)
    c, t = L.coords(rank)
    pos = S + lay.res_off[rank]                 # residual rows
    posQ = S + lay.cp_off[c]                    # CP rows
    tt = torch.tensor([t])
    tab = torch.as_tensor(table, dtype=torch.int64).reshape(-1)
    need = max(ctx_pages, (S + n) // L.GRANULE)
    if tab.numel() < need:  # the bucket's padding rows (positions >= P) address page 0 (SGLang's reserved page)
        tab = torch.cat([tab, torch.zeros(need - tab.numel(), dtype=torch.int64)])
    st = {}
    st["cos_b"], st["sin_b"] = _rows(rope["base"], pos)
    st["cos_c"], st["sin_c"] = _rows(rope["comp"], pos)
    st["cosQ_b"], st["sinQ_b"] = _rows(rope["base"], posQ)
    st["cosQ_c"], st["sinQ_c"] = _rows(rope["comp"], posQ)
    st["cosG"], st["sinG"] = _rows(rope["comp"], pos[0::2])
    st["real"] = (pos < P).float()
    st["ident"] = torch.arange(max(n, 256), dtype=torch.int64)
    st["qbound2"] = ((pos + 1) // 2 - 1).to(torch.int32)
    st["kvalid2"] = torch.tensor([(S + n) // 2], dtype=torch.int32)
    st["expert0"] = torch.tensor([rank * 6], dtype=torch.int64)
    st["cp_row0"] = torch.tensor([c * L.TP * lay.R], dtype=torch.int64)  # the shared expert's CP-row slice
    st["moe_ovf"] = torch.zeros(40, 3, dtype=torch.int32)
    # window: this TP rank's sub-block of the CP rows -> WIN_L; the window pages [kp0, kp1) of [S - 128, S + n)
    mine = L.kv_rows_of(n, t)
    st["win_mine"] = mine
    st["win_slots"] = L.latent_slots_t(posQ.index_select(0, mine), tab, tt)
    kp0 = (S - L.WIN) // L.GRANULE if S > 0 else 0
    kp1 = (S + n) // L.GRANULE
    if os.environ.get("DSV41CP_WIN_FIXED", "1") == "1":  # one win_ctx shape a bucket (n // 512 + 1 pages; at S = 0 the last
        kp1 = kp0 + n // L.GRANULE + 1  # page is never read): S = 0 and S > 0 no longer trace two program variants (host RAM)
    wp = kp1 - kp0
    st["win_ctx"] = (_pages(tab, kp0, kp1)[:, None] * L.WIN_SUB + torch.arange(L.WIN_SUB)[None]).reshape(-1)
    st["win_live"] = torch.tensor([1], dtype=torch.int32)
    q = pos[:, None] - (L.WIN - 1) + torch.arange(L.WIN)[None, :]  # [R, 128] window positions
    rows = context_row((q - kp0 * L.GRANULE).clamp(min=0), wp, 1)
    st["win_rows"] = torch.where(q >= 0, rows, torch.full_like(rows, -1)).to(torch.int32)
    # ratio-2 groups: CMP2 sub-block / IDX2 (all) of the CP groups; the compressed context [0, ctx_pages)
    gq = posQ[0::2]
    gm = L.cmp2_rows_of(n, t)
    st["cmp2_mine"] = gm
    st["cmp2_slots"] = L.cmp2_slots_t(gq.index_select(0, gm), tab, tt)
    st["idx2_slots"] = L.idx2_slots_t(gq, tab)
    st["idx1_slots"] = L.index_slots_t(posQ, tab)  # L20's index keys (all CP rows); CMP1 uses win_slots / win_mine
    if write_from > S and os.environ.get("DSV41CP_KEEP_PREFIX", "1") == "1":
        def keep(slots, p, rpp):  # position < write_from -> the same in-page row of page 0
            return torch.where(p >= write_from, slots, slots % rpp)
        st["win_slots"] = keep(st["win_slots"], posQ.index_select(0, mine), L.WIN_SUB)  # (and CMP1's)
        st["cmp2_slots"] = keep(st["cmp2_slots"], gq.index_select(0, gm), L.CMP2_SUB)
        st["idx2_slots"] = keep(st["idx2_slots"], gq, L.GROUPS)
        st["idx1_slots"] = keep(st["idx1_slots"], posQ, L.BLOCK)
    pg = _pages(tab, 0, ctx_pages)
    st["cmp2_ctx"] = (pg[:, None] * L.CMP2_SUB + torch.arange(L.CMP2_SUB)[None]).reshape(-1)
    st["idx2_ctx"] = (pg[:, None] * L.GROUPS + torch.arange(L.GROUPS)[None]).reshape(-1)
    ptok = ctx_pages * L.GRANULE // pieces
    st["live_pieces"] = torch.tensor([max(1, -(-(S + n) // ptok))], dtype=torch.int32)
    st["ctx_pages"], st["pieces"] = int(ctx_pages), int(pieces)
    st["pos"] = pos
    return st
