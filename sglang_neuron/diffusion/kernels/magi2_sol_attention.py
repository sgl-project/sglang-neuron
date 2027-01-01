# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's block-sparse attention, Sol style (SGLang's ``magi2_sol_attn`` / NVlabs Sana's sol-engine): every query
block computes the key tiles it selects exactly, and every other key tile approximately as one key at the tile's mean
key carrying the tile's summed value and its key count.

The selection (which key tiles each query block computes exactly) is made by the caller in torch
(``models/magi2/kernels.py``'s ``sol_attention``); the kernel takes it as a runtime list per query block, so one
graph serves every selection:

- **coarse term** (static, every query block): ``exp(q . kc_j - c) * [vc_j | count_j]`` over every key tile ``j``,
  ``kc`` / ``vc_aug`` resident in SBUF, in fp32; the exact tiles are masked out by a per-key-tile exp bias (0 or
  -30000) of the query block. It initialises the accumulators.
- **exact term** (rolled, runtime trip count): the query block's exact tile list in chunks of ``CHUNK`` tiles, two
  chunks a loop iteration. A chunk is one batched ``vector_offset`` gather of its tiles' keys [D, 128] and one of
  their [V | keep] [128, D + 1] (software DGE), issued a chunk ahead so it runs under the previous chunk's matmuls;
  an iteration's two chunks then go through the dense kernel's MM1 -> exp -> MM2 pipeline as one resident block
  (one pipeline fill / drain an iteration). A list is padded to whole iterations with the zero tile (index ``NT``:
  zero key, zero [V | keep]), which adds nothing.
- the softmax is the blocked kernel's constant-max scheme (kernels/magi2_attention.py): a per-row offset ``c`` in
  place of a running max, so the two terms and the chunks add up with no rescaling, then ``o = sum P V / (sum P +
  exp(sink - c))``. The padding keys carry ``keep`` 0 in the [V | keep] column and are not counted in the coarse
  ``count``, so no padding correction is needed.

Query blocks are ``QB`` rows (a multiple of 128 up to 512); under LNC 2 core 0 takes the first half of them and
core 1 the second, slot by slot, and the two programs' loop trip counts must match (the caller pads each pair).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from sglang_neuron.diffusion.kernels import neurotile as nt
from sglang_neuron.diffusion.kernels.flux.attention_const_max import _O_TILE_SIZE, _process_kv_tiles_pipelined

_P = nl.tile_size.pmax
#: key tiles a chunk of the exact loop covers (one batched gather each for K and [V | keep])
CHUNK = 32
#: floor of a row's denominator before the reciprocal
SUM_CLAMP = 1e-37
#: one softmax offset per query block (the block's largest c, reduced in-kernel), so both terms' exps read the score
#: banks with it as their per-partition bias and the Vector engine's subtract goes away (kernels/magi2_attention.py's
#: BLOCK_C); exp(sink - c) is formed here from ``sink``. MAGI2_ATTN_BLOCK_C=0 for A/B
BLOCK_C = __import__("os").environ.get("MAGI2_ATTN_BLOCK_C", "1") == "1"


def _scores_exp(stationary, q_block, bias_row, probs, shifted, extra_bias):
    """probs [128 keys, QB] = exp(stationary^T q - c + extra_bias (per key)); bias_row None: c is already in
    extra_bias (BLOCK_C)."""
    qb = q_block.shape[1]
    scores = nl.ndarray(shape=(_P, qb), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=scores, stationary=stationary, moving=q_block)
    if bias_row is None:
        nisa.activation(dst=probs, data=scores, op=nl.exp, scale=1.0, bias=extra_bias)
        return
    nisa.tensor_tensor(dst=shifted, data1=scores, data2=bias_row, op=nl.subtract, engine=nisa.engine.vector)
    nisa.activation(dst=probs, data=shifted, op=nl.exp, scale=1.0, bias=extra_bias)


def _mm2(o_psums, probs, v_aug, accumulate):
    for ot in range(len(o_psums)):
        nisa.nc_matmul(dst=o_psums[ot], stationary=probs[:, ot * _P:(ot + 1) * _P], moving=v_aug,
                       accumulate=accumulate)


@nki.jit
def magi2_sol_attention(
    q_b: nl.NkiTensor,
    k_tiles: nl.NkiTensor,
    v_aug: nl.NkiTensor,
    kc_t: nl.NkiTensor,
    vc_aug: nl.NkiTensor,
    cbias: nl.NkiTensor,
    idx: nl.NkiTensor,
    bounds: nl.NkiTensor,
    c_b: nl.NkiTensor,
    fix_b: nl.NkiTensor,
    goff: nl.NkiTensor,
    sink: nl.NkiTensor = None,
):
    """Block-sparse MAGI-2 attention of one query head over one key / value head.

    Args:
        q_b: [NQ, D, QB] bf16, the query rows in blocks of QB, d-major, scaled by D ** -0.5.
        k_tiles: [NT + 1, D, 128] bf16, each key tile d-major; tile NT is zero (:func:`magi2_sol_tiles`).
        v_aug: [NT + 1, 128, D + 1] bf16, each tile's [V | keep] (keep 1 on a real key); tile NT is zero.
        kc_t: [D, NTc] fp32, each tile's mean real key (NTc = NT rounded up to 128, zero past NT).
        vc_aug: [NTc, D + 1] fp32, each tile's [sum of V | real keys].
        cbias: [NQ, NTc] fp32, per query block and key tile: 0 for a coarse tile, -30000 for an exact one.
        idx: [NQ * NCH + 1, 128] int32, per chunk of CHUNK exact tiles (padded with NT) the gather bases: entry
            p = tile[p % CHUNK] * 128; the last row (the zero tile) feeds the final prefetch.
        bounds: [NQ, 2] int32, the query block's [first, end) rows of ``idx`` (an even count).
        c_b: [NQ, QB] bf16, the per-row offset c.
        fix_b: [NQ, QB] fp32, exp(sink - c).
        goff: [128, CHUNK] fp32, (128 / CHUNK) m + p // CHUNK (the gather offsets' constant part).
        sink: [1, 1] fp32, the head's sink (BLOCK_C, which forms exp(sink - c) itself and ignores fix_b).

    Returns:
        o: [NQ, QB, D] bf16.
    """
    kernel_assert(nisa.get_nc_version() > nisa.nc_version.gen2, "magi2_sol_attention needs trn2 or later")
    NQ, d, QB = q_b.shape
    NT1 = k_tiles.shape[0]
    NTc = kc_t.shape[1]
    kernel_assert(d == _P, f"head_dim must be {_P}, got {d}")
    kernel_assert(QB % _P == 0 and QB <= 512, f"QB must be a multiple of {_P} up to 512, got {QB}")
    kernel_assert(NTc % _P == 0 and NTc >= NT1 - 1, f"NTc {NTc} must cover {NT1 - 1} tiles in 128s")
    kernel_assert(tuple(k_tiles.shape) == (NT1, d, _P) and tuple(v_aug.shape) == (NT1, _P, d + 1),
                  f"k_tiles / v_aug must be [NT + 1, D, 128] / [NT + 1, 128, D + 1], got {k_tiles.shape} / {v_aug.shape}")
    kernel_assert(idx.shape[1] == _P and _P % CHUNK == 0, "idx rows must hold the 128 gather bases of a chunk")
    kernel_assert(kc_t.dtype == nl.float32 and vc_aug.dtype == nl.float32, "kc_t / vc_aug must be fp32")
    n_ct = NTc // _P
    n_ot = QB // _P
    hwdge = nisa.dge_mode.hwdge

    o = nl.ndarray((NQ, QB, d), dtype=q_b.dtype, buffer=nl.shared_hbm)
    program_ndims = nl.program_ndim()
    shard_id = nl.program_id(0) if program_ndims == 1 else 0
    num_shards = nl.num_programs(0) if program_ndims == 1 else 1
    kernel_assert(NQ % num_shards == 0, f"{NQ} query blocks do not split over {num_shards} cores")
    nq = NQ // num_shards
    q0 = shard_id * nq
    NR = idx.shape[0]

    # private copies of everything a loop body reads (a loop body reads only private HBM)
    q_s = nl.ndarray((nq, d, QB), dtype=q_b.dtype, buffer=nl.private_hbm, name="m2s_q")
    c_s = nl.ndarray((nq, QB), dtype=c_b.dtype, buffer=nl.private_hbm, name="m2s_c")
    fix_s = nl.ndarray((nq, QB), dtype=nl.float32, buffer=nl.private_hbm, name="m2s_fix")
    cb_s = nl.ndarray((nq, NTc), dtype=nl.float32, buffer=nl.private_hbm, name="m2s_cb")
    bd_s = nl.ndarray((nq, 2), dtype=nl.int32, buffer=nl.private_hbm, name="m2s_bd")
    idx_s = nl.ndarray((NR, _P), dtype=nl.int32, buffer=nl.private_hbm, name="m2s_idx")
    o_s = nl.ndarray((nq, QB, d), dtype=q_b.dtype, buffer=nl.private_hbm, name="m2s_o")
    nisa.dma_copy(dst=q_s, src=q_b[q0:q0 + nq])
    nisa.dma_copy(dst=c_s, src=c_b[q0:q0 + nq])
    nisa.dma_copy(dst=fix_s, src=fix_b[q0:q0 + nq])
    nisa.dma_copy(dst=cb_s, src=cbias[q0:q0 + nq])
    nisa.dma_copy(dst=bd_s, src=bounds[q0:q0 + nq])
    nisa.dma_copy(dst=idx_s, src=idx)
    # the gathers' row views: K row (tile * D + d) holds feature d of the tile's 128 keys, V row (tile * 128 + key)
    k_rows = k_tiles.reshape((NT1 * d, _P))
    v_rows = v_aug.reshape((NT1 * _P, d + 1))
    # the gathers' constant part: a batched gather reads its index [p, m] column-major (row s = m * 128 + p) and
    # lands row s on partition s // CHUNK, slot s % CHUNK; for partition = d (K) / key (V) and slot = tile m',
    # index [p, m] = tile[p % CHUNK] * 128 + (4 m + p // CHUNK): goff holds the bracket, idx rows the first term
    goff_sb = nl.ndarray((_P, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=goff_sb, src=goff)

    # the coarse keys and [sum V | count], resident
    kc_sb = nl.ndarray((d, NTc), dtype=kc_t.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=kc_sb, src=kc_t)
    vc_sb = nl.ndarray((_P, n_ct, d + 1), dtype=vc_aug.dtype, buffer=nl.sbuf)
    for t in range(n_ct):
        nisa.dma_copy(dst=vc_sb[:, t, :], src=vc_aug[t * _P:(t + 1) * _P, :])

    sink_sb = ones_row = None
    if BLOCK_C:
        kernel_assert(sink is not None, "BLOCK_C needs the sink")
        sink_sb = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sink_sb, src=sink.ap(pattern=[[0, _P], [1, 1]], offset=0))
        ones_row = nl.ndarray((1, _P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_row, value=1.0)

    def q_body(j):
        q_block = nl.ndarray((d, QB), dtype=q_b.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_block, src=q_s.ap(pattern=[[QB, d], [1, QB]], offset=0, scalar_offset=j, indirect_dim=0),
                      dge_mode=hwdge)
        bias_row = bias_col = fix_blk = None
        if BLOCK_C:
            # the block's largest c on every partition (K = 1 matmul), negated; and exp(sink - c)
            c_rows = nl.ndarray((1, QB), dtype=c_b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=c_rows, src=c_s.ap(pattern=[[0, 1], [1, QB]], offset=0, scalar_offset=j,
                                                 indirect_dim=0), dge_mode=hwdge)
            c_max = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=c_max, op=nl.maximum, data=c_rows, axis=1)
            c_bc = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=c_bc, stationary=ones_row, moving=c_max)
            bias_col = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=bias_col, data=c_bc, op0=nl.multiply, operand0=-1.0)
            fix_blk = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=fix_blk, data=bias_col, op=nl.exp, scale=1.0, bias=sink_sb)
        else:
            bias_row = nl.ndarray((_P, QB), dtype=c_b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=bias_row, src=c_s.ap(pattern=[[0, _P], [1, QB]], offset=0, scalar_offset=j,
                                                   indirect_dim=0), dge_mode=hwdge)
        q_f32 = nl.ndarray((d, QB), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=q_f32, src=q_block)
        cb = nl.ndarray((_P, n_ct), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cb, src=cb_s.ap(pattern=[[1, _P], [_P, n_ct]], offset=0, scalar_offset=j, indirect_dim=0),
                      dge_mode=hwdge)
        if BLOCK_C:  # the coarse exps' bias: the exact tiles' mask minus the block's c
            nisa.tensor_scalar(dst=cb, data=cb, op0=nl.add, operand0=bias_col)
        bd = nl.ndarray((1, 2), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=bd, src=bd_s.ap(pattern=[[2, 1], [1, 2]], offset=0, scalar_offset=j, indirect_dim=0),
                      dge_mode=hwdge)
        first = nisa.scalar_load(bd[0:1, 0:1])
        end = nisa.scalar_load(bd[0:1, 1:2])

        # the running [sum P V | sum P] in SBUF: a PSUM tile may not live across the exact loop's iterations
        acc = nl.ndarray((_P, n_ot, d + 1), dtype=nl.float32, buffer=nl.sbuf)
        o_psums = []
        for ot in range(n_ot):
            o_psums.append(nl.ndarray((_P, d + 1), dtype=nl.float32, buffer=nl.psum))

        # coarse term over every key tile (its exact tiles masked by cb), fp32 (a tile's weight is its key count:
        # bf16 rounding of the mean key would be multiplied by it); the first initialises the accumulators
        probs_f = nl.ndarray((_P, 2, QB), dtype=nl.float32, buffer=nl.sbuf)
        shifted_f = nl.ndarray((_P, 2, QB), dtype=nl.float32, buffer=nl.sbuf)
        for t in range(n_ct):
            _scores_exp(kc_sb[:, t * _P:(t + 1) * _P], q_f32, bias_row, probs_f[:, t % 2, :], shifted_f[:, t % 2, :],
                        cb[:, t:t + 1])
            _mm2(o_psums, probs_f[:, t % 2, :], vc_sb[:, t, :], accumulate=t > 0)
        for ot in range(n_ot):
            nisa.tensor_copy(dst=acc[:, ot, :], src=o_psums[ot])

        # one resident [K | V] pair holding an iteration's two chunks, each half gathered separately: the first
        # half's next gather is issued once the pipeline has read it, the second half's at the iteration's start
        # (idx has a spare last row for the final prefetch)
        k_all = nl.ndarray((d, 2 * CHUNK * _P), dtype=k_tiles.dtype, buffer=nl.sbuf)
        v_all = nl.ndarray((_P, 2 * CHUNK, d + 1), dtype=v_aug.dtype, buffer=nl.sbuf)
        bufs = []
        for b in range(2):
            ids = nl.ndarray((_P, 1), dtype=nl.int32, buffer=nl.sbuf)
            ids_f = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            offs_f = nl.ndarray((_P, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            offs = nl.ndarray((_P, CHUNK), dtype=nl.uint32, buffer=nl.sbuf)
            bufs.append((ids, ids_f, offs_f, offs, k_all[:, b * CHUNK * _P:(b + 1) * CHUNK * _P],
                         v_all[:, b * CHUNK:(b + 1) * CHUNK, :]))

        def gather(row, buf):
            ids, ids_f, offs_f, offs, k_buf, v_buf = buf
            # the chunk's 128 gather bases (one a partition), plus the constant part (exact in fp32)
            nisa.dma_copy(dst=ids, src=idx_s.ap(pattern=[[1, _P], [1, 1]], offset=0, scalar_offset=row,
                                                 indirect_dim=0), dge_mode=hwdge)
            nisa.tensor_copy(dst=ids_f, src=ids)
            nisa.tensor_scalar(dst=offs_f, data=goff_sb, op0=nl.add, operand0=ids_f)
            nisa.tensor_copy(dst=offs, src=offs_f)
            # one batched gather each: index [p, m] (read column-major) -> partition p, slot m
            nisa.dma_copy(dst=k_buf, src=k_rows.ap(pattern=[[_P, _P * CHUNK], [1, _P]], vector_offset=offs,
                                                   indirect_dim=0), dge_mode=nisa.dge_mode.swdge)
            nisa.dma_copy(dst=v_buf, src=v_rows.ap(pattern=[[d + 1, _P * CHUNK], [1, d + 1]], vector_offset=offs,
                                                   indirect_dim=0), dge_mode=nisa.dge_mode.swdge)

        gather(first, bufs[0])

        def chunk_body(r):
            gather(r + 1, bufs[1])
            # the two chunks as one resident K / [V | keep] block through the dense kernel's MM1 -> exp -> MM2
            # pipeline, two key tiles a subtract / exp
            o_aug_psums = nt.psum_pool(tile_size=(_O_TILE_SIZE, d + 1), element_shape=(QB, d + 1))
            _process_kv_tiles_pipelined(k_stream=None, v_stream=None, q_block=q_block, o_aug_psums=o_aug_psums,
                                        per_row_bias=bias_row, total_kv_tiles=2 * CHUNK, inside_fori_loop=True,
                                        kv_resident=(k_all, v_all), pair_tiles=True, bias_col=bias_col)
            for ot in range(n_ot):
                nisa.tensor_tensor(dst=acc[:, ot, :], data1=acc[:, ot, :], data2=o_aug_psums[ot].data, op=nl.add)
            gather(r + 2, bufs[0])

        nl.fori_loop(first, end, chunk_body, step=2, unroll=False)

        # o = sum P V / max(sum P + exp(sink - c), SUM_CLAMP)
        for ot in range(n_ot):
            stage = acc[:, ot, :]
            if BLOCK_C:
                fix_col = fix_blk
            else:
                fix_col = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=fix_col, src=fix_s.ap(pattern=[[1, _P], [1, 1]], offset=ot * _P, scalar_offset=j,
                                                        indirect_dim=0), dge_mode=hwdge)
            den = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=den, data1=stage[:, d:d + 1], data2=fix_col, op=nl.add)
            nisa.tensor_scalar(dst=den, data=den, op0=nl.maximum, operand0=SUM_CLAMP)
            inv = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=inv, data=den)
            o_tile = nl.ndarray((_P, d), dtype=q_b.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o_tile, data=stage[:, :d], op0=nl.multiply, operand0=inv)
            nisa.dma_copy(dst=o_s.ap(pattern=[[d, _P], [1, d]], offset=ot * _P * d, scalar_offset=j, indirect_dim=0),
                          src=o_tile, dge_mode=hwdge)

    nl.fori_loop(0, nq, q_body, unroll=False)
    nisa.dma_copy(dst=o[q0:q0 + nq], src=o_s)
    return o


#: key tiles a step of :func:`magi2_sol_tiles` moves (one DMA each way per tensor)
TILES_STEP = 16


@nki.jit
def magi2_sol_tiles(k: nl.NkiTensor, v: nl.NkiTensor, keep: nl.NkiTensor):
    """The exact path's key / value layouts in one pass (torch's transpose and odd-width concat of the same cost
    ~40 ms at 720p).

    Args:
        k, v: [L, D] bf16 (L = NT * 128, padding rows zeroed), keep: [L, 1] bf16 (1 on a real key).

    Returns:
        k_tiles: [NT + 1, D, 128], each tile's keys d-major (PE transposes); tile NT zero.
        v_aug: [NT + 1, 128, D + 1], each tile's [V | keep]; tile NT zero.

    Under LNC 2 each core takes half of the tiles.
    """
    L, d = k.shape
    kernel_assert(d == _P and L % _P == 0, f"k must be [L, {_P}] with L a multiple of {_P}, got {k.shape}")
    NT = L // _P
    k_tiles = nl.ndarray((NT + 1, d, _P), dtype=k.dtype, buffer=nl.shared_hbm)
    v_aug = nl.ndarray((NT + 1, _P, d + 1), dtype=v.dtype, buffer=nl.shared_hbm)
    program_ndims = nl.program_ndim()
    shard_id = nl.program_id(0) if program_ndims == 1 else 0
    num_shards = nl.num_programs(0) if program_ndims == 1 else 1
    kernel_assert(NT % num_shards == 0, f"{NT} tiles do not split over {num_shards} cores")
    per = NT // num_shards
    t_base = shard_id * per
    hwdge = nisa.dge_mode.hwdge
    for s in range(0, per, TILES_STEP):
        g = min(TILES_STEP, per - s)
        t0 = t_base + s
        k_sb = nl.ndarray((_P, TILES_STEP, d), dtype=k.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=k_sb[:, :g, :], src=k.ap(pattern=[[d, _P], [_P * d, g], [1, d]], offset=t0 * _P * d),
                      dge_mode=hwdge)
        kt_sb = nl.ndarray((d, TILES_STEP, _P), dtype=k.dtype, buffer=nl.sbuf)
        for m in range(g):
            tp = nl.ndarray((_P, _P), dtype=k.dtype, buffer=nl.psum)
            nisa.nc_transpose(tp, k_sb[:, m, :])
            nisa.tensor_copy(dst=kt_sb[:, m, :], src=tp,
                             engine=nisa.engine.scalar if m % 2 else nisa.engine.vector)
        v_sb = nl.ndarray((_P, TILES_STEP, d + 1), dtype=v.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=v_sb[:, :g, :d], src=v.ap(pattern=[[d, _P], [_P * d, g], [1, d]], offset=t0 * _P * d),
                      dge_mode=hwdge)
        nisa.dma_copy(dst=v_sb[:, :g, d:d + 1], src=keep.ap(pattern=[[1, _P], [_P, g], [1, 1]], offset=t0 * _P),
                      dge_mode=hwdge)
        nisa.dma_copy(dst=k_tiles.ap(pattern=[[_P, d], [d * _P, g], [1, _P]], offset=t0 * d * _P),
                      src=kt_sb[:, :g, :], dge_mode=hwdge)
        nisa.dma_copy(dst=v_aug.ap(pattern=[[d + 1, _P], [_P * (d + 1), g], [1, d + 1]], offset=t0 * _P * (d + 1)),
                      src=v_sb[:, :g, :], dge_mode=hwdge)
    # the zero tile (both cores write the same zeros)
    zk = nl.ndarray((d, _P), dtype=k.dtype, buffer=nl.sbuf)
    nisa.memset(dst=zk, value=0.0)
    nisa.dma_copy(dst=k_tiles[NT], src=zk, dge_mode=hwdge)
    zv = nl.ndarray((_P, d + 1), dtype=v.dtype, buffer=nl.sbuf)
    nisa.memset(dst=zv, value=0.0)
    nisa.dma_copy(dst=v_aug[NT], src=zv, dge_mode=hwdge)
    return k_tiles, v_aug
