"""Row layouts of a prefill step (host-side numpy/torch, static per (n, block)).

A step is n rows at consecutive positions [S, S + n) (an encoder chunk, or the decoder tail). Rows are dealt to the 16
CP indices in blocks of B rows: block s (offsets [s B, (s+1) B)) -> CP index s % 16. CP index c holds Q = n / 16 rows
("CP rows", in position order); TP rank t of CP index c holds the R = Q / 4 CP rows [t R, (t+1) R) ("residual rows").
A TP all-gather of residual rows gives the CP rows; a world all-gather gives rank-major residual rows ("world order").
Encoder chunks: B = 32, n % 2048 == 0 (a rank's residual rows are whole blocks, so ratio-2 groups are rank-local).
"""
from __future__ import annotations

import torch

TP, CP = 4, 16
WORLD = TP * CP
WIN = 128


class StepLayout:
    def __init__(self, n: int, block: int, cp: int = CP, tp: int = TP):
        assert n % (cp * block) == 0, (n, block)
        self.n, self.B, self.cp, self.tp = n, block, cp, tp
        CP_, TP_ = cp, tp
        self.Q = n // cp
        assert self.Q % tp == 0
        self.R = self.Q // tp
        # cp_off[c, k]: chunk offset of CP row k of CP index c
        k = torch.arange(self.Q)
        blk, i = k // block, k % block
        self.cp_off = torch.stack([(blk * CP_ + c) * block + i for c in range(CP_)])  # [CP, Q]
        # res_off[r, j]: chunk offset of residual row j of rank r = c*TP + t
        self.res_off = torch.stack([self.cp_off[r // TP_, (r % TP_) * self.R:(r % TP_ + 1) * self.R]
                                    for r in range(CP_ * TP_)])  # [WORLD, R]
        self.world_off = self.res_off.reshape(-1)  # world-gathered row g -> chunk offset
        self.row_of_off = torch.empty(n, dtype=torch.long)
        self.row_of_off[self.world_off] = torch.arange(n)

    def window_rows(self, rank: int, prior: bool) -> torch.Tensor:
        """[R, WIN] int32: for each residual row of `rank`, the rows of its causal window (positions p-127 .. p) in
        the window buffer cat(prior tail [WIN rows: positions S-128 .. S-1], world-gathered chunk [n rows]); -1 where
        the position is before the step (always when not `prior`)."""
        off = self.res_off[rank]  # [R]
        rel = off[:, None] - (WIN - 1) + torch.arange(WIN)[None, :]  # [R, WIN] chunk offsets (may be < 0)
        rows = torch.where(rel >= 0, WIN + self.row_of_off[rel.clamp(min=0)], rel + WIN)
        if not prior:
            rows = torch.where(rel >= 0, rows, torch.full_like(rows, -1))
        return rows.to(torch.int32)

    def last_window_rows(self) -> torch.Tensor:
        """[WIN] rows (in the window buffer) of the step's last WIN positions, in position order (n >= WIN)."""
        offs = torch.arange(self.n - WIN, self.n)
        return (WIN + self.row_of_off[offs]).to(torch.int32)


def tail_block(n: int) -> int:
    """Block size of a tail step of n rows (n a multiple of 128): 2 rows a block at 128."""
    b = n // WORLD
    assert b >= 2 and n % (CP * b) == 0
    return b
