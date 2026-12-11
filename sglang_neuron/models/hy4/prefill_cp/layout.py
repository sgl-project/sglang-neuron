# SPDX-License-Identifier: Apache-2.0
"""Where everything of a TP x CP prefill step lives: ranks, tokens, KV rows, and the decode's pull of them.

RANKS. The 64 ranks of a node are ``rank = cp * TP + t`` (tensor-inner): a TP group is the 4 consecutive ranks of one
chip, ``[4 c, 4 c + 4)``; a CP group is the 16 ranks that share ``t``, ``[t, t + 4, ..., t + 60]``. Both are ascending,
as torch-neuronx orders a group's ranks. The CP group is also the experts' EP group: CP index ``c`` holds the routed
experts ``[16 c, 16 c + 16)``, each sliced over the TP group's 4 ranks on the intermediate dimension.

TOKENS. A step is one request's chunk of ``n`` tokens (a bucket: a multiple of ``CP * BLOCK`` = 512) at a prior of
``cached`` tokens (a multiple of 512 too). The chunk's 32-token blocks are dealt round-robin over the CP ranks: global
block ``s`` (positions ``[32 s, 32 s + 32)``) belongs to CP index ``s % CP``, so CP index ``c`` holds the chunk's
``n / CP`` tokens of its blocks, in position order ("the CP rows"). The residual streams split those rows again over
the TP group: rank ``(c, t)`` holds CP rows ``[t n / (CP TP), (t + 1) n / (CP TP))`` ("the residual rows"), so a TP
all-gather on dim 0 rebuilds the CP rows and a TP reduce-scatter splits them back.

KV. A request's block table is the same on every rank and has one page per ``CP`` global blocks (512 tokens): global
block ``s`` sits in page ``table[s // CP]`` of CP index ``s % CP``.

* MLA rows: each rank of the TP group keeps one sub-block of each block, rank ``t`` the rows ``[8 t, 8 t + 8)``
  (``SUB`` rows), as the decode's packed 640-byte rows (kv_rows.py). A rank's latent page is ``SUB`` rows.
* Index keys: every rank of the TP group keeps all 32 keys of each block of its CP index (the indexer reads them on
  every TP rank). A rank's index page is ``BLOCK`` keys.

DECODE PULL. The one-node decode giga kernel holds a sequence on a CP group of ``d_cp`` ranks (4): decode rank ``d``
keeps the global blocks ``s % d_cp == d`` at its local page ``s // d_cp``, 32 packed rows (20,480 bytes) and 32 index
keys. ``CP % d_cp == 0``, so decode rank ``d`` reads only the prefill CP indices ``c % d_cp == d``; a latent page is 4
reads of ``SUB`` rows (5,120 bytes), one from each TP rank of the owning CP index, landing at byte ``t * 5120`` of the
decode page; an index page is one whole read from one TP rank (spread over the four)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

TP = 4
CP = 16
WORLD = TP * CP
BLOCK = 32
SUB = BLOCK // TP
# a chunk's (and a prior's) granule: one block on each CP index
GRANULE = CP * BLOCK
# the packed decode row (kv_rows.py) and the decode's index key
ROW_BYTES = 640
IDX_ROW_BYTES = 128 * 2


# -- ranks -------------------------------------------------------------------------------------------------------------
def rank_of(cp: int, t: int, tp: int = TP) -> int:
    return cp * tp + t


def coords(rank: int, tp: int = TP) -> tuple:
    """(CP index, TP rank) of a rank."""
    return rank // tp, rank % tp


def tp_groups(world: int = WORLD, tp: int = TP) -> list:
    """The TP groups: one chip's ranks each."""
    return [[rank_of(c, t, tp) for t in range(tp)] for c in range(world // tp)]


def cp_groups(world: int = WORLD, tp: int = TP) -> list:
    """The CP (= EP) groups: the ranks that share a TP rank."""
    return [[rank_of(c, t, tp) for c in range(world // tp)] for t in range(tp)]


def local_experts(cp: int, n_experts: int = 256, cp_size: int = CP) -> range:
    per = n_experts // cp_size
    return range(cp * per, (cp + 1) * per)


# -- tokens (host forms: numpy-free torch on the CPU) --------------------------------------------------------------------
def check_chunk(n: int, cached: int = 0) -> None:
    if n <= 0 or n % GRANULE or cached % GRANULE:
        raise ValueError(f"a TP x CP prefill step of {n} tokens at a prior of {cached}: both must be multiples of "
                         f"{GRANULE} (one {BLOCK}-token block on each of the {CP} CP indices)")


def cp_rows(n: int, cp: int, cp_size: int = CP, block: int = BLOCK) -> torch.Tensor:
    """The chunk-relative token indices of CP index ``cp``'s rows, in order: the ``cp``-th block of every ``cp_size``."""
    j = torch.arange(n // (cp_size * block), dtype=torch.int64)[:, None] * (cp_size * block)
    i = torch.arange(block, dtype=torch.int64)[None, :]
    return (j + cp * block + i).reshape(-1)


def residual_rows(n: int, rank: int, tp: int = TP, cp_size: int = CP, block: int = BLOCK) -> torch.Tensor:
    """The chunk-relative token indices of a rank's residual rows."""
    c, t = coords(rank, tp)
    rows = cp_rows(n, c, cp_size, block)
    r = rows.shape[0] // tp
    return rows[t * r:(t + 1) * r]


def world_order(n: int, tp: int = TP, cp_size: int = CP, block: int = BLOCK) -> torch.Tensor:
    """The chunk-relative token index of each row of a world all-gather of the residual rows (rank-major)."""
    return torch.cat([residual_rows(n, r, tp, cp_size, block) for r in range(tp * cp_size)])


def kv_rows_of(n: int, t: int, tp: int = TP, block: int = BLOCK) -> torch.Tensor:
    """The CP-row indices whose MLA row TP rank ``t`` writes: sub-block ``t`` of each block."""
    sub = block // tp
    base = torch.arange((n // CP) // block, dtype=torch.int64)[:, None] * block
    return (base + t * sub + torch.arange(sub, dtype=torch.int64)[None, :]).reshape(-1)


# -- tokens (graph forms: the rank a tensor, so every rank traces one program) ------------------------------------------
def _div(x, d: int):
    """x // d of a non-negative integer tensor, as a truncating divide (no floor sign fix-ups in the graph)."""
    return torch.div(x, d, rounding_mode="trunc")


def cp_rows_t(n: int, cp, device, cp_size: int = CP, block: int = BLOCK) -> torch.Tensor:
    """cp_rows with ``cp`` an int64 tensor [1]."""
    j = torch.arange(n // (cp_size * block), dtype=torch.int64, device=device)[:, None] * (cp_size * block)
    i = torch.arange(block, dtype=torch.int64, device=device)[None, :]
    return (j + cp.reshape(1, 1).to(torch.int64) * block + i).reshape(-1)


def latent_slots_t(positions, table, t, *, cp_size: int = CP, block: int = BLOCK, tp: int = TP):
    """The local latent-page row of each CP row's token on TP rank ``t`` (tensor [1]): ``table[s // CP] * SUB + r - SUB
    t`` for block ``s`` and in-block row ``r``; positions [Q] of the CP rows (whose blocks are this CP index's), table
    [W] int (-1 past the request reads page 0). The caller writes only the rows of kv_rows_of(t)."""
    pos = positions.to(torch.int64)
    s = _div(pos, block)
    page = table.reshape(-1).to(torch.int64).clamp(min=0).index_select(0, _div(s, cp_size))
    sub = block // tp
    r = pos - s * block
    return page * sub + r - t.reshape(()).to(torch.int64) * sub


def index_slots_t(positions, table, *, cp_size: int = CP, block: int = BLOCK):
    """The local index-key row of each CP row's token: ``table[s // CP] * BLOCK + r``."""
    pos = positions.to(torch.int64)
    s = _div(pos, block)
    page = table.reshape(-1).to(torch.int64).clamp(min=0).index_select(0, _div(s, cp_size))
    return page * block + (pos - s * block)


# -- the decode's pull ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Copy:
    """One read of a prefill rank's bytes into a decode rank's page (byte offsets inside one layer's region)."""

    src_rank: int
    src_offset: int
    dst_page: int
    dst_offset: int
    nbytes: int


def decode_latent_copies(n_tokens: int, d: int, table: list, d_cp: int = 4, first_block: int = 0,
                         cp_size: int = CP, tp: int = TP, block: int = BLOCK, row_bytes: int = ROW_BYTES) -> list:
    """The reads that fill decode CP rank ``d``'s latent pages (one layer) with the first ``n_tokens`` of a request
    whose prefill block table is ``table``; the decode holds the blocks before ``first_block`` already."""
    if cp_size % d_cp:
        raise ValueError(f"the decode's CP{d_cp} must divide the prefill's CP{cp_size}")
    sub = block // tp
    blocks = -(-n_tokens // block)
    out = []
    start = first_block + (d - first_block) % d_cp
    for s in range(start, blocks, d_cp):
        c, page = s % cp_size, table[s // cp_size]
        for t in range(tp):
            out.append(Copy(rank_of(c, t, tp), page * sub * row_bytes, s // d_cp, t * sub * row_bytes,
                            sub * row_bytes))
    return out


def decode_index_copies(n_tokens: int, d: int, table: list, d_cp: int = 4, first_block: int = 0,
                        cp_size: int = CP, tp: int = TP, block: int = BLOCK, row_bytes: int = IDX_ROW_BYTES) -> list:
    """The reads that fill decode key rank ``d``'s index pages (one full layer): each a whole page from one TP replica
    of the owning CP index, the replicas taken in turn."""
    blocks = -(-n_tokens // block)
    out = []
    start = first_block + (d - first_block) % d_cp
    for s in range(start, blocks, d_cp):
        c, page = s % cp_size, table[s // cp_size]
        out.append(Copy(rank_of(c, (s // cp_size) % tp, tp), page * block * row_bytes, s // d_cp, 0,
                        block * row_bytes))
    return out
