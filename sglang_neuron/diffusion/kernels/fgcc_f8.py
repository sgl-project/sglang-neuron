# SPDX-License-Identifier: Apache-2.0
"""FGCC ``all_gather(x) @ w`` (or its SwiGLU) on Trainium2's FP8 double-row matmul (:mod:`fgcc`'s BF16 kernels' gather
and schedule, the rows in e4m3).

* Each program quantizes the rows it sends, one scale a row: the rows load token-major, scale to e4m3's range (240) by
  their absmax, transpose on the PE to K-major, and the PSUM copy casts them to e4m3; the rows' fp32 dequant scales
  follow each slice's words in the send buffer. The gather moves half the BF16 bytes, and every row is transposed
  once, by its owner, not by every rank that multiplies it.
* The weights are e4m3 (their bits as uint8 [K, N]) with one fp32 dequant scale a column ([1, N]), resident in SBUF.
* Each pair of 128-deep contraction tiles is one double-row matmul; the eviction applies the rows' and the columns'
  scales in one instruction (with gate and up, their SwiGLU).
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil

from sglang_neuron.diffusion.kernels.fgcc import (
    _COL_TILE,
    _OUT_GROUP_COLS,
    _P,
    _PSUM_BANKS,
    _ROW_BUFFERS,
    _load_slices,
    _mx_load_column_scale,
    _row_chunks,
    _store_rows,
    _tiles,
)

E4M3_MAX = 240.0
_F8 = nl.float8_e4m3
#: fp8 slots of a row's fp32 dequant scale after a slice's K-major words.
_SCALE_SLOTS = 4


def f8_sbuf_bytes(contraction: int, cols: int, num_weights: int) -> int:
    """Per-partition SBUF of one program's pass: its e4m3 weight shares and their fp32 column scales, the row tiles
    (e4m3, as loaded plus two K-major copies), the sender's BF16 rows and e4m3 K-major staging, the BF16 result and
    the SwiGLU's two fp32 tiles."""
    k_tiles = div_ceil(contraction, _P)
    weights = num_weights * (k_tiles * cols + 4 * cols)
    rows = (_ROW_BUFFERS + 2) * k_tiles * _COL_TILE
    sender = 2 * contraction + k_tiles * _COL_TILE
    return weights + rows + sender + 2 * cols + 2 * 4 * _OUT_GROUP_COLS


def f8_fits(contraction: int, cols: int, num_weights: int, sbuf_bytes: int) -> bool:
    """Whether one program keeps ``num_weights`` e4m3 [K, cols] shares resident: SBUF and one PSUM bank a weight a
    512 columns."""
    return (contraction % (2 * _P) == 0 and num_weights * div_ceil(cols, _OUT_GROUP_COLS) <= _PSUM_BANKS
            and f8_sbuf_bytes(contraction, cols, num_weights) <= sbuf_bytes)


def _send_rows(x, src, program, row0, rows, contraction, k_tiles, x_sb, xt):
    """x[row0 : row0 + rows] as e4m3 K-major words and their fp32 row scales into this program's slice of ``src``
    ([programs * 128, (k_tiles + 4) * rows] e4m3): partition p, column k * rows + r holds x[row0 + r, 128 k + p] / s_r,
    and partition 0's columns k_tiles * rows .. hold s_r = absmax_r / 240 as fp32."""
    stride = src.shape[1]
    nisa.dma_copy(dst=x_sb[:rows, :contraction], src=x.ap(pattern=[[contraction, rows], [1, contraction]], offset=row0 * contraction),
                  dge_mode=nisa.dge_mode.hwdge)
    hi = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    lo = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=hi[:rows, :], op=nl.maximum, data=x_sb[:rows, :contraction], axis=[1], keepdims=True)
    nisa.tensor_reduce(dst=lo[:rows, :], op=nl.minimum, data=x_sb[:rows, :contraction], axis=[1], keepdims=True)
    # absmax = max(hi, -lo), at least tiny; the row scale and its inverse.
    nisa.tensor_scalar(dst=lo[:rows, :], data=lo[:rows, :], op0=nl.multiply, operand0=-1.0)
    amax = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=amax[:rows, :], data1=hi[:rows, :], data2=lo[:rows, :], op=nl.maximum)
    nisa.tensor_scalar(dst=amax[:rows, :], data=amax[:rows, :], op0=nl.maximum, operand0=1e-20)
    scale = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=scale[:rows, :], data=amax[:rows, :], op0=nl.multiply, operand0=1.0 / E4M3_MAX)
    inv = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv[:rows, :], data=scale[:rows, :])
    nisa.tensor_scalar(dst=x_sb[:rows, :contraction], data=x_sb[:rows, :contraction], op0=nl.multiply, operand0=inv[:rows, :],
                       engine=nisa.engine.scalar)
    for k in range(k_tiles):
        tp = nl.ndarray((_P, _P), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(tp[:, :rows], x_sb[:rows, k * _P : (k + 1) * _P])
        nisa.tensor_copy(dst=xt[:, k * rows : (k + 1) * rows], src=tp[:, :rows],
                         engine=nisa.engine.scalar if k % 2 else nisa.engine.vector)
    base = program * _P * stride
    nisa.dma_copy(dst=src.ap(pattern=[[stride, _P], [1, k_tiles * rows]], offset=base), src=xt[:, : k_tiles * rows],
                  dge_mode=nisa.dge_mode.hwdge)
    nisa.dma_copy(dst=src.ap(pattern=[[1, rows], [1, 1]], offset=(base + k_tiles * rows) // _SCALE_SLOTS, dtype=nl.float32),
                  src=scale[:rows, :], dge_mode=nisa.dge_mode.hwdge)


def _load_row_scales(rs, source, kind, members, slice_rows, k_tiles, num_ranks, programs):
    """A row tile's rows' fp32 dequant scales, slice t's at partitions t * slice_rows .., from ``source``'s slices
    (each [128, (k_tiles + 4) * slice_rows] e4m3, its scales on partition 0 after the words)."""
    stride = source.shape[1]
    slot_elems = _P * stride
    by_rank = source.reshape((num_ranks, programs * slot_elems)) if kind == "ring" else None
    for t, member in enumerate(members):
        dst = rs[t * slice_rows : (t + 1) * slice_rows, :]
        if kind == "ring":
            rank, owner = member
            src = by_rank.ap(pattern=[[1, slice_rows], [1, 1]], offset=(owner * slot_elems + k_tiles * slice_rows) // _SCALE_SLOTS,
                             scalar_offset=rank, indirect_dim=0, dtype=nl.float32)
            nisa.dma_copy(dst=dst, src=src)
            continue
        slot = member[1] if kind == "local" else member
        src = source.ap(pattern=[[1, slice_rows], [1, 1]], offset=(slot * slot_elems + k_tiles * slice_rows) // _SCALE_SLOTS,
                        dtype=nl.float32)
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge)


def _load_weights_f8(weights, col_start, cols, k_tiles):
    """Each e4m3 weight's (uint8 [K, N]) columns col_start .. col_start + cols in 512-column groups, each group's
    k-tiles side by side ([128, k_tiles * group_cols]), loaded k-tile by k-tile across the weights and groups."""
    col_groups = [(g0, min(_OUT_GROUP_COLS, cols - g0)) for g0 in range(0, cols, _OUT_GROUP_COLS)]
    groups = [[nl.ndarray((_P, k_tiles * gc), dtype=_F8, buffer=nl.sbuf) for _, gc in col_groups] for _ in weights]
    for k in range(k_tiles):
        for w, w_groups in zip(weights, groups):
            total = w.shape[1]
            for (g0, gc), w_sb in zip(col_groups, w_groups):
                nisa.dma_copy(dst=w_sb[:, k * gc : (k + 1) * gc],
                              src=w.ap(pattern=[[total, _P], [1, gc]], offset=k * _P * total + col_start + g0, dtype=_F8),
                              dge_mode=nisa.dge_mode.hwdge)
    return col_groups, groups


def _k_major_f8(buf, slices, slice_rows, k_tiles):
    """A row tile of ``slices`` gathered slices, loaded slice-major, K-major with k-tile k's rows at columns
    k * stride .., ``stride`` the tile's rows rounded up to 16 (the double-row matmul's K-pair step must be a
    multiple of 16). Returns the tile and its stride; a single slice of such rows already is one."""
    tile_rows = slices * slice_rows
    stride = div_ceil(tile_rows, 16) * 16
    if slices == 1 and stride == tile_rows:
        return buf, stride
    rows_sb = nl.ndarray((_P, k_tiles * _COL_TILE), dtype=buf.dtype, buffer=nl.sbuf)
    for j in range(slices):
        nisa.tensor_copy(
            dst=rows_sb.ap(pattern=[[rows_sb.shape[1], _P], [stride, k_tiles], [1, slice_rows]], offset=j * slice_rows),
            src=buf.ap(pattern=[[buf.shape[1], _P], [slice_rows, k_tiles], [1, slice_rows]], offset=j * k_tiles * slice_rows),
        )
    return rows_sb, stride


def _matmul_tile_f8(rows_sb, stride, tile_rows, k_tiles, col_groups, weight_groups, col_scales, rs, cols, dtype):
    """The e4m3 K-major ``rows_sb`` (k-tile k's rows at columns k * stride ..) times each resident weight, a
    double-row matmul per pair of k-tiles and 512-column group, dequantized by the rows' ``rs`` and each weight's
    column scales; with gate and up, their SwiGLU. Returns the token-major BF16 tile."""
    width = rows_sb.shape[1]
    accs = [[nl.ndarray((_P, _OUT_GROUP_COLS), dtype=nl.float32, buffer=nl.psum) for _ in col_groups] for _ in weight_groups]
    for j in range(k_tiles // 2):
        stationary = rows_sb.ap(pattern=[[width, _P], [stride, 2], [1, tile_rows]], offset=2 * j * stride)
        for w_list, acc_list in zip(weight_groups, accs):
            for (g0, gc), w_sb, acc in zip(col_groups, w_list, acc_list):
                moving = w_sb.ap(pattern=[[k_tiles * gc, _P], [gc, 2], [1, gc]], offset=2 * j * gc)
                nisa.nc_matmul(dst=acc[:tile_rows, :gc], stationary=stationary, moving=moving, accumulate=j > 0,
                               perf_mode=nisa.matmul_perf_mode.double_row)
    res = nl.ndarray((_P, cols), dtype=dtype, buffer=nl.sbuf)
    rows = nl.ds(0, tile_rows)
    for g, (g0, gc) in enumerate(col_groups):
        dst = res[rows, g0 : g0 + gc]
        if len(weight_groups) == 1:
            nisa.scalar_tensor_tensor(dst=dst, data=accs[0][g][rows, :gc], op0=nl.multiply, operand0=rs[rows, :],
                                      op1=nl.multiply, operand1=col_scales[0][rows, g0 : g0 + gc])
            continue
        gate = nl.ndarray((_P, _OUT_GROUP_COLS), dtype=nl.float32, buffer=nl.sbuf)
        up = nl.ndarray((_P, _OUT_GROUP_COLS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=gate[rows, :gc], data=accs[0][g][rows, :gc], op0=nl.multiply, operand0=rs[rows, :],
                                  op1=nl.multiply, operand1=col_scales[0][rows, g0 : g0 + gc])
        nisa.scalar_tensor_tensor(dst=up[rows, :gc], data=accs[1][g][rows, :gc], op0=nl.multiply, operand0=rs[rows, :],
                                  op1=nl.multiply, operand1=col_scales[1][rows, g0 : g0 + gc])
        nisa.activation(dst=gate[rows, :gc], op=nl.silu, data=gate[rows, :gc])
        nisa.tensor_tensor(dst=dst, data1=gate[rows, :gc], data2=up[rows, :gc], op=nl.multiply)
    return res


def _allgather_matmul_f8(x, weights, scales, groups, ring_ranks):
    rows_per_rank, contraction = x.shape
    w_rows, total_cols = weights[0].shape
    kernel_assert(w_rows == contraction, f"x is [m, {contraction}] but w is [{w_rows}, N]")
    kernel_assert(contraction % (2 * _P) == 0, f"K={contraction} is not a multiple of {2 * _P}")
    num_ranks = len(groups[0])
    sharded = nl.program_ndim() == 1
    programs = nl.num_programs(0) if sharded else 1
    program = nl.program_id(0) if sharded else 0
    kernel_assert(rows_per_rank % programs == 0, f"m={rows_per_rank} does not split over {programs} LNC programs")
    kernel_assert(total_cols % programs == 0, f"N={total_cols} does not split over {programs} LNC programs")
    rows = rows_per_rank // programs
    program_cols = total_cols // programs
    col_start = program * program_cols
    kernel_assert(f8_fits(contraction, program_cols, len(weights), nl.tile_size.sbuf_fmax_bytes),
                  f"[{rows_per_rank}, {contraction}] @ [{contraction}, {total_cols}] e4m3 does not keep the weight resident")
    num_slices = num_ranks * programs
    sizes = _row_chunks(rows)
    k_tiles = contraction // _P
    group = ReplicaGroup(groups)
    out = nl.ndarray((num_ranks * rows_per_rank, total_cols), dtype=x.dtype, buffer=nl.shared_hbm)

    bufs = [[nl.ndarray((_P, k_tiles * _COL_TILE), dtype=_F8, buffer=nl.sbuf)] for _ in range(_ROW_BUFFERS)]
    x_sb = nl.ndarray((_P, contraction), dtype=x.dtype, buffer=nl.sbuf)
    xt = nl.ndarray((_P, k_tiles * _COL_TILE), dtype=_F8, buffer=nl.sbuf)
    gathered, row_off = [], 0
    for c, slice_rows in enumerate(sizes):
        cols = (k_tiles + _SCALE_SLOTS) * slice_rows
        srcs = [nl.ndarray((programs * _P, cols), dtype=_F8, buffer=nl.shared_hbm, name=f"fgcc_f8_src_{c}")]
        recvs = [nl.ndarray((num_slices * _P, cols), dtype=_F8, buffer=nl.shared_hbm, name=f"fgcc_f8_recv_{c}")]
        _send_rows(x, srcs[0], program, program * rows + row_off, slice_rows, contraction, k_tiles, x_sb, xt)
        gathered.append((c, recvs, srcs, row_off, slice_rows))
        row_off += slice_rows
        if programs > 1:
            nisa.core_barrier(srcs[0], tuple(range(programs)))
        ncc.all_gather(dsts=[recvs[0]], srcs=[srcs[0]], replica_group=group, collective_dim=0)

    ring = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(num_ranks)]
    for i, tile in enumerate(ring):
        nisa.dma_copy(dst=tile, src=ring_ranks.ap(pattern=[[num_ranks, 1], [1, 1]], offset=i))
    me, remote = ring[0], ring[1:]
    out_by_rank = out.reshape((num_ranks, rows_per_rank, total_cols))
    schedule = []
    c, recvs, srcs, row_off, slice_rows = gathered[0]
    owner = 0
    for slices in _tiles(programs, slice_rows):
        schedule.append(("local", c, srcs, row_off, slice_rows, [(me, o) for o in range(owner, owner + slices)]))
        owner += slices
    members = [(rank, o) for rank in remote for o in range(programs)]
    j0 = 0
    for slices in _tiles(len(members), slice_rows):
        schedule.append(("ring", c, recvs, row_off, slice_rows, members[j0 : j0 + slices]))
        j0 += slices
    for c, recvs, srcs, row_off, slice_rows in gathered[1:]:
        j0 = 0
        for slices in _tiles(num_slices, slice_rows):
            schedule.append(("static", c, recvs, row_off, slice_rows, list(range(j0, j0 + slices))))
            j0 += slices

    col_groups, resident = _load_weights_f8(weights, col_start, program_cols, k_tiles)
    col_scales = [_mx_load_column_scale(s, col_start, program_cols) for s in scales]
    scale_tiles = [nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf) for _ in range(_ROW_BUFFERS)]
    barriered = set()

    def load(i):
        kind, c, sources, _, slice_rows, members = schedule[i]
        if kind != "local" and programs > 1 and c not in barriered:
            nisa.core_barrier(sources[0], tuple(range(programs)))
            barriered.add(c)
        _load_slices(bufs[i % _ROW_BUFFERS][0], sources[0], kind, members, k_tiles * slice_rows, num_ranks, programs)
        _load_row_scales(scale_tiles[i % _ROW_BUFFERS], sources[0], kind, members, slice_rows, k_tiles, num_ranks, programs)

    for i in range(min(_ROW_BUFFERS - 1, len(schedule))):
        load(i)
    for i, (kind, _, _, row_off, slice_rows, members) in enumerate(schedule):
        if i + _ROW_BUFFERS - 1 < len(schedule):
            load(i + _ROW_BUFFERS - 1)
        tile_rows = len(members) * slice_rows
        rows_sb, stride = _k_major_f8(bufs[i % _ROW_BUFFERS][0], len(members), slice_rows, k_tiles)
        res = _matmul_tile_f8(rows_sb, stride, tile_rows, k_tiles, col_groups, resident, col_scales, scale_tiles[i % _ROW_BUFFERS],
                              program_cols, x.dtype)
        _store_rows(res, out, out_by_rank, members, rows, row_off, slice_rows, col_start, program_cols)
    return out


@nki.jit
def allgather_matmul_f8(x: nl.NkiTensor, w: nl.NkiTensor, w_scale: nl.NkiTensor, groups: tuple,
                        ring_ranks: nl.NkiTensor) -> nl.NkiTensor:
    """``all_gather(x) @ w`` over a replica group on the e4m3 double-row matmul.

    Args:
        x (nl.NkiTensor): [m, K] BF16, this rank's rows; m divides by the LNC program count, K by 256.
        w (nl.NkiTensor): [K, N] uint8, the e4m3 bits of this rank's weight columns; N divides by the program count.
        w_scale (nl.NkiTensor): [1, N] fp32, each column's dequant scale.
        groups (tuple): Every replica group's ranks, in ``all_gather`` order.
        ring_ranks (nl.NkiTensor): [1, R] int32, ``(i + j) % R`` at column j for this rank's index i in its group.

    Returns:
        out (nl.NkiTensor): [R * m, N] BF16 in shared HBM, group rank i's rows at [i * m, (i + 1) * m).
    """
    return _allgather_matmul_f8(x, [w], [w_scale], groups, ring_ranks)


@nki.jit
def allgather_swiglu_f8(x: nl.NkiTensor, w_gate: nl.NkiTensor, gate_scale: nl.NkiTensor, w_up: nl.NkiTensor,
                        up_scale: nl.NkiTensor, groups: tuple, ring_ranks: nl.NkiTensor) -> nl.NkiTensor:
    """``silu(all_gather(x) @ w_gate) * (all_gather(x) @ w_up)`` on the e4m3 double-row matmul (as
    :func:`allgather_matmul_f8`; the up weight and scale shaped as the gate's)."""
    kernel_assert(tuple(w_up.shape) == tuple(w_gate.shape), f"w_up is {w_up.shape} but w_gate is {w_gate.shape}")
    return _allgather_matmul_f8(x, [w_gate, w_up], [gate_scale, up_scale], groups, ring_ranks)
