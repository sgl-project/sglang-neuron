"""lanes.py: residual rows between HBM and the residual tile layout of the LNC2 giga kernel.

A residual tile is ``[P_MAX, T, H1]`` with ``tile[p, t, j] = rows[t, p * H1 + j]`` (H1 = H / P_MAX): partition p holds
column block p of every row. At LNC2 each program owns half of the partitions (its column half). These helpers are the
GK's own (first written for the Hy4 giga kernel); the lane exchange itself is the kernel library's residual_stream.
"""
import nki.isa as nisa
import nki.language as nl

from dsv41gk.nk import tile_ap, unique_name

P_MAX = 128
_LNC_CORES = (0, 1)
_STATIC_DMA = {"dge_mode": nisa.dge_mode.none}


def publish_lane_half(rows_hbm: nl.NkiTensor, tile: nl.NkiTensor, offset: int = 0, row_stride: int = 0) -> None:
    """Write this program's half of a residual tile ``[P_MAX, T, H1]`` (its partitions = its column half) into HBM
    rows ``[T, H]`` (or, with ``offset`` / ``row_stride``, into rows of a wider tensor)."""
    _, T, h1 = tile.shape
    half = P_MAX // len(_LNC_CORES)
    pid = nl.program_id(0)
    stride = row_stride or P_MAX * h1
    nisa.dma_copy(
        dst=rows_hbm.ap(pattern=[[h1, half], [stride, T], [1, h1]], offset=offset + pid * half * h1),
        src=tile[pid * half : (pid + 1) * half, 0:T, 0:h1],
        **_STATIC_DMA,
    )


def publish_rows(tile: nl.NkiTensor, name: str) -> nl.NkiTensor:
    """A residual tile as lane-owned shared-HBM rows ``[T, H]``: the input contract of the row-major components."""
    _, T, h1 = tile.shape
    out = nl.ndarray((T, P_MAX * h1), dtype=tile.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    publish_lane_half(out, tile)
    return out


def load_rows(rows_hbm: nl.NkiTensor) -> nl.NkiTensor:
    """HBM rows ``[T, H]`` that both programs may read whole (written and barriered before) -> a residual tile."""
    T, H = rows_hbm.shape
    tile = nl.ndarray((P_MAX, T, H // P_MAX), dtype=rows_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=tile_ap(rows_hbm, T, H), **_STATIC_DMA)
    return tile


def load_streams(rows_hbm: nl.NkiTensor, n: int) -> list:
    """HBM rows ``[T, n, H]`` (bf16) -> n stream tiles ``[P_MAX, T, H1]``."""
    T, _, H = rows_hbm.shape
    h1 = H // P_MAX
    tiles = []
    for s in range(n):
        t = nl.ndarray((P_MAX, T, h1), dtype=rows_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=rows_hbm.ap(pattern=[[h1, P_MAX], [n * H, T], [1, h1]], offset=s * H), **_STATIC_DMA)
        tiles.append(t)
    return tiles


def store_streams(rows_hbm: nl.NkiTensor, tiles: list) -> None:
    """n stream tiles -> HBM rows ``[T, n, H]``."""
    T, n, H = rows_hbm.shape
    h1 = H // P_MAX
    for s, t in enumerate(tiles):
        nisa.dma_copy(dst=rows_hbm.ap(pattern=[[h1, P_MAX], [n * H, T], [1, h1]], offset=s * H), src=t, **_STATIC_DMA)
