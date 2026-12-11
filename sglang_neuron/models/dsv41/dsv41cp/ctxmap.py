# SPDX-License-Identifier: Apache-2.0
"""Logical position -> row of a CP-then-TP piece-gathered context (shared by the dsv41cp encoder and tail)."""
from __future__ import annotations

import torch

from dsv41cp import layout as L


def context_row(positions, ctx_pages: int, pieces: int = 1):
    """Row of each logical position in the gathered CMP1 context [pieces, TP, CP, ctx_pages / pieces, WIN_SUB]
    (Hy4 prefill_cp.layer.context_row; graph or host)."""
    p = positions.to(torch.int64)
    s = torch.div(p, L.BLOCK, rounding_mode="trunc")
    ib = p - s * L.BLOCK
    t = torch.div(ib, L.WIN_SUB, rounding_mode="trunc")
    j = ib - t * L.WIN_SUB
    k = torch.div(s, L.CP, rounding_mode="trunc")
    c = s - k * L.CP
    per = ctx_pages // pieces
    piece = torch.div(k, per, rounding_mode="trunc")
    return (((piece * L.TP + t) * L.CP + c) * per + (k - piece * per)) * L.WIN_SUB + j


def sel_to_context(sel, ctx_pages: int, pieces: int, nwin: int = L.WIN):
    """sel [R, 128 + 512] (window rows | logical positions, -1 none) -> the compressed slots as context rows."""
    w, s = sel[:, :nwin], sel[:, nwin:]
    rows = context_row(s.clamp(min=0), ctx_pages, pieces).to(sel.dtype)
    return torch.cat([w, torch.where(s >= 0, rows, torch.full_like(s, -1))], 1)
