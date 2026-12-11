"""S1: the speed-capable bounded tail (bounded replay adopted). Behind DSV41CP_BOUNDED_TAIL (default ON since cp_split8; =0 the 3,584-row tail), active only with
DSV41CP_BOUNDED_REPLAY on (dsv41cp/bounded.py); off = today's exact-shape tail (3,584 rows), unchanged.

Under the bounded rule (bounded.py) the decoder layers L20-39 need only the rows of positions [P - 128, P): a query
there reads window keys >= P - 128 and its compressed / sparse context (CMP1 / IDX1, written by the encoder for every
position). So the tail step shrinks from 3,584 to N = 512 rows:

  * the tail plan:  T0 = max(0, ceil32(P) - 512) (a 32-row block multiple), n = 512 -> [P - 128, P) inside, rows >= P
    padding (as today). A function of P only -> hit == cold / chunking invariance as today.
  * the dealing:    512 rows = 16 blocks of 32 = ONE block on each CP index. Block j of the step is dealt to CP index
    (T0 / 32 + j) % 16 -- the CP index the encoder's chunk dealing gives that position (chunk starts are 512
    multiples) -- so a tail row's residual stream is still on its own CP index: the tail streams stay a TP all-gather
    + row pick (tail.tail_streams, unchanged), no new collective. 8 residual rows a rank (R = 8).
    (Why not 128 rows: 128 = 4 blocks of 32 -> only 4 of the 16 CP indices would hold rows; a 2-row-block dealing
    would move streams across CP indices (an extra world gather). Measured tail 233 ms at 512 rows vs ~219 ms
    fitted at 128 (105K) -- 14 ms.)
  * the final plan: the final encoder sub-chunk starts at floor512(min(S, floor512(T0))) when that fits one sub-chunk
    (today: always tail_start(P) = ceil512(P) - 3584, plus a separate sub-chunk for [S, tail_start) when n_new > ~3.5K);
    longer finals: as late as one sub-chunk allows (ceil512(P) - 16384). Any call plan gives bitwise the same rows
    (ONE_BUCKET), so this only removes work.

Host-side only (plans and step inputs); the tail programs are today's code at the new row count."""
from __future__ import annotations

import os

import torch

from dsv41cp import bounded
from dsv41cp import layout as L
from dsv41pf.layout import StepLayout

ON = bounded.ON and os.environ.get("DSV41CP_BOUNDED_TAIL", "1") == "1"
N = 512


def plan(P: int, T0: int, n: int) -> tuple:
    """(T0, n) of the tail step; (T0, n) as given (today's) when off."""
    if not ON:
        return T0, n
    return max(0, -(-P // L.BLOCK) * L.BLOCK - N), N


def _nbf() -> int:
    from dsv41cp import engine as E
    return 16384 if E.ONE_BUCKET else 4096


def final_start(S: int, P: int, nbf: int | None = None) -> int:
    """Start of the final encoder sub-chunk (a 512 multiple <= the tail's T0, <= max(S, ...)); L.tail_start(P) when off."""
    if not ON:
        return L.tail_start(P)
    G = L.GRANULE
    F0 = plan(P, 0, 0)[0] // G * G
    if S >= F0:
        return F0
    nbf = nbf or _nbf()
    return min(F0, max(S // G * G, -(-P // G) * G - nbf))


class RotLayout(StepLayout):
    """StepLayout of a step starting at position T0 (a block multiple): step block j is dealt to CP index
    (T0 / block + j) % cp, i.e. every position keeps the CP index of the chunk dealing (chunk starts 512 multiples)."""

    def __init__(self, n: int, block: int, T0: int, cp: int = L.CP, tp: int = L.TP):
        super().__init__(n, block, cp, tp)
        assert T0 % block == 0, (T0, block)
        b0 = T0 // block
        k = torch.arange(self.Q)
        q, i = k // block, k % block
        self.cp_off = torch.stack([(q * cp + (c - b0) % cp) * block + i for c in range(cp)])  # [CP, Q]
        self.res_off = torch.stack([self.cp_off[r // tp, (r % tp) * self.R:(r % tp + 1) * self.R]
                                    for r in range(cp * tp)])
        self.world_off = self.res_off.reshape(-1)
        self.row_of_off = torch.empty(n, dtype=torch.long)
        self.row_of_off[self.world_off] = torch.arange(n)


def layout(n: int, block: int, T0: int):
    """The tail step's layout: today's StepLayout when off; RotLayout(T0) when on."""
    if not ON:
        return StepLayout(n, block, L.CP, L.TP)
    return RotLayout(n, block, T0)


def from_chunk(lay, rank: int, T0: int, chunk_start: int, t: int) -> torch.Tensor:
    """[R] i64: each tail residual row's row among the last chunk's TP-gathered CP rows (its CP index's chunk rows)."""
    if not ON:
        return (T0 - chunk_start) // L.CP + t * lay.R + torch.arange(lay.R, dtype=torch.int64)
    o = T0 + lay.res_off[rank].to(torch.int64) - chunk_start  # chunk offsets (chunk_start a 512 multiple)
    cpb = L.CP * L.BLOCK
    return (o // cpb) * L.BLOCK + o % L.BLOCK
