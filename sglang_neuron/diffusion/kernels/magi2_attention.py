# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's attention past the rows nkilib's flash attention compiles: one query head over every row against the
TP shard's key / value head, GQA, learned sinks and a runtime number of padding keys, in the Ulysses layout.

nkilib's ``attention_cte`` unrolls every query tile against every key tile, so its code grows with the square of the
rows: at 720p (~227k rows) a layer graph's PE code alone is 284 MB and it no longer loads. Here the code is linear in
the rows: the keys / values go through SBUF one block of ``Rk`` rows at a time (8 blocks, loaded once each), and for
each block the query rows stream past in an ``nl.fori_loop`` of 512-row Q-blocks (``group`` an iteration, plus
``HEAD_START_BLOCKS`` static ones), each a fully unrolled pass over the block's ``Rk / 128`` key tiles. 720p: 8
blocks x 3 Q-blocks x 222 key tiles a core.

The softmax uses the constant-max scheme of ``kernels/flux/attention_const_max.py`` (K-stationary scores, no
running max): the max is a per-row offset ``c_row`` fixed for the whole sequence, so the blocks' ``[sum P V | sum P]``
add up with no rescaling. ``c_i = max(s_ii + 2, ||q_i|| * B_k - 60)`` (``models/magi2/kernels.py``'s ``_row_offset``), with ``B_k`` a
static bound of every key's norm (MAGI-2's keys are RMS-normed: ``||k|| <= sqrt(D) * max|k_norm.weight|``).

- **runtime padding**: the caller zeroes the padding rows of the keys / values; a zero key scores 0 and adds
  ``P_pad = exp(0 - c_i)`` to every row's sum and nothing to ``sum P V``. ``n_pad`` (a [1, 1] fp32 *input*, so one
  graph serves every prompt length) copies of ``P_pad``, rebuilt with the pipeline's own rounding (fp16 shift, bf16
  exp), come off the sum at the end; which rows are padding does not matter (no sequence order needed).
- **sinks**: ``den_fix = exp(sink - c_i)`` (the caller's, fp32) joins each row's denominator once, at the end:
  ``o = sum P V / (sum P - n_pad P_pad + exp(sink - c))``, which is MAGI-2's ``softmax(s) V * sigmoid(lse - sink)``.
- **LNC 2**: the head's rows are split into ``H`` independent row groups (rows do not interact: the keys are
  shared), ``H / 2`` a core.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from sglang_neuron.diffusion.kernels import neurotile as nt
from sglang_neuron.diffusion.kernels.flux.attention_const_max import (
    _O_TILE_SIZE,
    _alloc_resident_kv,
    _load_resident_kv,
    _max_sq_block_size,
    _process_kv_tiles_pipelined,
    _resident_kv_bytes,
    _resident_kv_fits,
    _row_ap,
    rolled_blocks_for,
)

_P = nl.tile_size.pmax
#: floor of a row's denominator before the reciprocal (see flux/ring_attention_const_max_fwd.py's _SUM_CLAMP)
SUM_CLAMP = 1e-37
#: key tiles a rolled loop iteration should cover at least (iteration overhead small next to its work): 540p's 57
#: key tiles a block -> 5 blocks an iteration, 720p's 224 -> 2
LOOP_TILES = 256
#: static Q-blocks of a key block ahead of its loop (entering a loop waits for in-flight transfers: the block's
#: K / V loads overlap them)
HEAD_START_BLOCKS = 1
#: two key tiles a subtract / exp (attention_const_max's pair_tiles): one head 324 -> 286 ms at 720p, 21.4 -> 18.6 ms
#: at 540p. At 720p without Sol a 16-step request runs into the chip's power limit sooner and ends level with the
#: single-tile pipeline (the steps slow from ~18 to ~21.5 s either way); MAGI2_ATTN_PAIR=0 for A/B
PAIR_TILES = __import__("os").environ.get("MAGI2_ATTN_PAIR", "1") == "1"
#: one offset a Q-block, the largest of its rows' c_i (a larger offset only scales a row's exp(s - c) down, which
#: the normalization cancels; on real 720p heads it leaves every row's largest term above e^-11): the exp takes -c
#: as its per-partition bias straight off the score bank, in fp32, so the Vector engine's per-tile subtract (and its
#: fp16 tile) goes away, and exp(sink - c) is formed here from ``sink``. MAGI2_ATTN_BLOCK_C=0 for A/B
BLOCK_C = __import__("os").environ.get("MAGI2_ATTN_BLOCK_C", "1") == "1"


class _Roots(nl.NKIObject):
    """This core's private working set, its ``owned`` query heads stacked along one row axis of ``Rs = owned * R``
    rows (stacked row ``i`` = head ``head0 + i // R``, row ``i % R``): q [1, D, Rs], c / fix [1, Rs], acc
    [1, Rs, D + 1] fp32, o_priv [1, Rs, D]. ``o`` is the kernel's token-major output [R, H * D]; ``o_direct`` stores
    static blocks straight into it (every block static), else every block stores into o_priv, copied out at the end
    (a loop body reads only private HBM, and its stores are kept there too)."""

    def __init__(self, q, c, fix, acc, o_priv, o, n_pad_sb, num_heads, head0, rows, d, o_direct, kv_rows=None,
                 sink_sb=None, ones_row=None):
        self.q = q
        self.c = c
        self.fix = fix
        self.acc = acc
        self.o_priv = o_priv
        self.o = o
        self.n_pad_sb = n_pad_sb
        self.num_heads = num_heads
        self.head0 = head0
        self.rows = rows  # R: one head's rows
        self.stacked = q.shape[2]  # Rs
        self.d = d
        self.o_direct = o_direct
        self.kv_rows = rows if kv_rows is None else kv_rows  # one key / value block's rows
        self.sink_sb = sink_sb  # [_P, 1] fp32 sink (BLOCK_C)
        self.ones_row = ones_row  # [1, _P] fp32 ones (BLOCK_C: the block offset's broadcast)


def _normalize_tile(roots, folded, rows, row0, sq_dyn, block_c=None):
    """o = sum P V / max(sum P - n_pad * P_pad + den_fix, SUM_CLAMP) for one 128-row output tile (stacked rows
    sq_dyn + row0 ..), stored."""
    d, R = roots.d, roots.rows
    hwdge = nisa.dge_mode.hwdge
    # P_pad as the pipeline rounds it: shifted = fp16(0 - c), P = bf16(exp(shifted)) (attention_const_max's
    # _pad_key_sum), or with the block's -c (``block_c``: (neg_c, exp(sink - c)) [_P, 1] fp32) bf16(exp(0 + -c));
    # times the runtime count
    p_pad = nl.ndarray(shape=(_P, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    if block_c is not None:
        neg_c, fix_col = block_c
        nisa.activation(dst=p_pad[:rows, :], data=neg_c[:rows, :], op=nl.exp, scale=1.0, bias=0.0)
    else:
        c_col = nl.ndarray(shape=(_P, 1), dtype=roots.c.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=c_col[:rows, :], src=_row_ap(sq_dyn, roots.c, [[1, rows], [1, 1]], row0, 1),
                      dge_mode=hwdge)
        fix_col = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=fix_col[:rows, :], src=_row_ap(sq_dyn, roots.fix, [[1, rows], [1, 1]], row0, 1),
                      dge_mode=hwdge)
        shifted = nl.ndarray(shape=(_P, 1), dtype=nl.float16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=shifted[:rows, :], data=c_col[:rows, :], op0=nl.multiply, operand0=-1.0)
        nisa.activation(dst=p_pad[:rows, :], data=shifted[:rows, :], op=nl.exp, scale=1.0, bias=0.0)
    den = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=den[:rows, :], data=p_pad[:rows, :], op0=nl.multiply, operand0=roots.n_pad_sb[:rows, :])
    nisa.tensor_tensor(dst=den[:rows, :], data1=folded[:, d:d + 1], data2=den[:rows, :], op=nl.subtract)
    nisa.tensor_tensor(dst=den[:rows, :], data1=den[:rows, :], data2=fix_col[:rows, :], op=nl.add)
    nisa.tensor_scalar(dst=den[:rows, :], data=den[:rows, :], op0=nl.maximum, operand0=SUM_CLAMP)
    inv = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv[:rows, :], data=den[:rows, :])
    o_tile = nl.ndarray(shape=(_P, d), dtype=roots.o.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o_tile[:rows, :], data=folded[:, :d], op0=nl.multiply, operand0=inv[:rows, :])
    if roots.o_direct:
        # a static tile: 128 rows of one head (R is a multiple of 128)
        width = roots.num_heads * d
        head, r0 = roots.head0 + row0 // R, row0 % R
        dst = roots.o.ap(pattern=[[width, rows], [1, d]], offset=r0 * width + head * d)
    else:
        dst = _row_ap(sq_dyn, roots.o_priv, [[d, rows], [1, d]], row0 * d, 1)
    nisa.dma_copy(dst=dst, src=o_tile[:rows, :], dge_mode=hwdge)


def _q_block(roots, kv_resident, sq_start, sq_size, sq_dyn, is_first, is_last):
    """One Q-block (stacked rows sq_dyn + sq_start ..) against the step's resident K/V: MM1 -> exp(s - c) ->
    MM2 [V | 1] over every key tile, folded into the HBM accumulator (or normalized on the last step). ``sq_dyn`` is
    the fori_loop register or None (static block). A block may span two heads: rows are independent, the keys are
    shared."""
    d, Rs = roots.d, roots.stacked
    hwdge = nisa.dge_mode.hwdge
    q_block = nl.ndarray(shape=(d, sq_size), dtype=roots.q.dtype, buffer=nl.sbuf)
    # q arrives scaled by D ** -0.5 (MAGI-2's rope does it), so no softmax_scale multiply here
    nisa.dma_copy(dst=q_block, src=_row_ap(sq_dyn, roots.q, [[Rs, d], [1, sq_size]], sq_start, 2), dge_mode=hwdge)
    bias_col = per_row_bias = block_c = None
    if BLOCK_C:
        # the block's largest c (its rows' on one partition, reduced), on every partition by a K = 1 matmul,
        # negated; and exp(sink - c)
        c_rows = nl.ndarray(shape=(1, sq_size), dtype=roots.c.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=c_rows, src=_row_ap(sq_dyn, roots.c, [[0, 1], [1, sq_size]], sq_start, 1), dge_mode=hwdge)
        c_max = nl.ndarray(shape=(1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=c_max, op=nl.maximum, data=c_rows, axis=1)
        c_bc = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=c_bc, stationary=roots.ones_row, moving=c_max)
        bias_col = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=bias_col, data=c_bc, op0=nl.multiply, operand0=-1.0)
        fix_blk = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=fix_blk, data=bias_col, op=nl.exp, scale=1.0, bias=roots.sink_sb)
        block_c = (bias_col, fix_blk)
    else:
        per_row_bias = nl.ndarray(shape=(_P, sq_size), dtype=roots.c.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=per_row_bias, src=_row_ap(sq_dyn, roots.c, [[0, _P], [1, sq_size]], sq_start, 1),
                      dge_mode=hwdge)
    num_output_tiles = (sq_size + _O_TILE_SIZE - 1) // _O_TILE_SIZE
    o_aug_psums = nt.psum_pool(tile_size=(_O_TILE_SIZE, d + 1), element_shape=(sq_size, d + 1))
    _process_kv_tiles_pipelined(
        k_stream=None,
        v_stream=None,
        q_block=q_block,
        o_aug_psums=o_aug_psums,
        per_row_bias=per_row_bias,
        total_kv_tiles=roots.kv_rows // _P,
        kv_pad_rows=0,
        inside_fori_loop=sq_dyn is not None,
        kv_resident=kv_resident,
        pair_tiles=PAIR_TILES,
        bias_col=bias_col,
    )
    for tile_idx in range(num_output_tiles):
        o_aug_psum = o_aug_psums[tile_idx].data  # [rows, d + 1]: sum P V, then sum P
        rows = o_aug_psum.shape[0]
        row0 = sq_start + tile_idx * _O_TILE_SIZE
        acc_rows = _row_ap(sq_dyn, roots.acc, [[d + 1, rows], [1, d + 1]], row0 * (d + 1), 1)
        if is_first and is_last:
            folded = o_aug_psum
        else:
            stage = nl.ndarray(shape=(_P, d + 1), dtype=nl.float32, buffer=nl.sbuf)
            if is_first:
                nisa.tensor_copy(dst=stage[:rows, :], src=o_aug_psum)
            else:
                nisa.dma_copy(dst=stage[:rows, :], src=acc_rows, dge_mode=hwdge)
                nisa.tensor_tensor(dst=stage[:rows, :], data1=stage[:rows, :], data2=o_aug_psum, op=nl.add)
            folded = stage[:rows, :]
        if is_last:
            _normalize_tile(roots, folded, rows, row0, sq_dyn, block_c)
        else:
            nisa.dma_copy(dst=acc_rows, src=folded, dge_mode=hwdge)


def _block_step(roots, kv_resident, plan, is_first, is_last):
    """Every stacked Q-block of one key block: ``plan`` None emits all of them statically; ``(group, head_start)``
    emits the last ``num_full - rolled`` full blocks and the partial one statically, then one fori_loop of ``group``
    blocks an iteration over the first ``rolled`` (rolled_blocks_for)."""
    Rs = roots.stacked
    max_sq = _max_sq_block_size()
    num_full, tail = Rs // max_sq, Rs % max_sq
    rolled, group = 0, 1
    if plan is not None:
        group, head_start = plan
        rolled = rolled_blocks_for(num_full, group, head_start)
    for block in range(rolled, num_full):
        _q_block(roots, kv_resident, block * max_sq, max_sq, None, is_first, is_last)
    if tail:
        _q_block(roots, kv_resident, num_full * max_sq, tail, None, is_first, is_last)
    if rolled > 0:
        def _body(sq_dyn):
            for local in range(group):
                _q_block(roots, kv_resident, local * max_sq, max_sq, sq_dyn, is_first, is_last)

        nl.fori_loop(0, rolled * max_sq, _body, step=group * max_sq)


def loop_plan(rows: int, kv_tiles: int, roll: int):
    """The (group, head_start) plan of a key block over ``rows`` stacked query rows and ``kv_tiles`` key tiles, or
    None for every block static: ``roll`` -1 picks (LOOP_TILES / HEAD_START_BLOCKS), 0 forces static, n > 0 rolls
    groups of n blocks after HEAD_START_BLOCKS static ones (tests)."""
    if roll == 0:
        return None
    group = roll if roll > 0 else max(1, -(-LOOP_TILES // kv_tiles))
    if rolled_blocks_for(rows // _max_sq_block_size(), group, HEAD_START_BLOCKS) == 0:
        return None
    return group, HEAD_START_BLOCKS


@nki.jit
def magi2_blocked_attention(
    q_t: nl.NkiTensor,
    k_blocks: nl.NkiTensor,
    v_blocks: nl.NkiTensor,
    c_row: nl.NkiTensor,
    den_fix: nl.NkiTensor,
    n_pad: nl.NkiTensor,
    roll: int = -1,
    sink: nl.NkiTensor = None,
):
    """MAGI-2 attention of local query rows over a local key / value sequence held in blocks (non-causal, one key
    / value head, sinks, runtime padding), for the Ulysses layout (a rank's one query head over every row, the key /
    value head gathered).

    Each block is loaded into SBUF once and every query row of the core streams through it, the rows in a rolled
    loop (:func:`loop_plan`), so the code is linear in the sequence (720p: 8 blocks x 3 Q-blocks x 224 key tiles a
    core) where nkilib's unrolled flash attention is quadratic.

    Args:
        q_t: [H, D, R] bf16, H independent query row groups (any rows: the keys are shared), d-major, scaled by
            D ** -0.5. Under LNC 2 each core takes H / 2 of them.
        k_blocks: [N, D, Rk] bf16, the key head in N blocks of Rk rows, d-major, padding rows zeroed.
        v_blocks: [N, Rk, D] bf16, the value head likewise.
        c_row: [H, R] bf16, the per-row offset c (models/magi2/kernels.py's _row_offset).
        den_fix: [H, R] fp32, exp(sink - c) (c as rounded in c_row).
        n_pad: [1, 1] fp32, the zeroed keys over all blocks.
        sink: [1, 1] fp32, the head's sink (BLOCK_C, which forms exp(sink - c) itself and ignores den_fix).
        roll: -1 rolls each key block's Q-blocks (:func:`loop_plan`), 0 keeps them all static, n > 0 rolls groups
            of n.

    Returns:
        o: [R, H * D] bf16 (row group h in columns h*D .. h*D + D - 1).
    """
    kernel_assert(nisa.get_nc_version() > nisa.nc_version.gen2, "magi2_blocked_attention needs trn2 or later")
    H, d, R = q_t.shape
    N, d_k, Rk = k_blocks.shape
    kernel_assert(d == _P and d_k == d, f"head_dim must be {_P}, got {d} / {d_k}")
    kernel_assert(R % _P == 0 and Rk % _P == 0, f"rows must be multiples of {_P}, got {R} / {Rk}")
    kernel_assert(tuple(v_blocks.shape) == (N, Rk, d), f"v_blocks must be [N, Rk, D], got {v_blocks.shape}")
    kernel_assert(tuple(c_row.shape) == (H, R) and tuple(den_fix.shape) == (H, R), "c_row / den_fix must be [H, R]")
    kernel_assert(_resident_kv_fits(Rk, d), f"one K/V block ({_resident_kv_bytes(Rk, d)} B a partition) must fit SBUF")

    o = nl.ndarray((R, H * d), dtype=q_t.dtype, buffer=nl.shared_hbm)
    program_ndims = nl.program_ndim()
    shard_id = nl.program_id(0) if program_ndims == 1 else 0
    num_shards = nl.num_programs(0) if program_ndims == 1 else 1
    kernel_assert(H % num_shards == 0, f"{H} query row groups do not split over {num_shards} cores")
    owned = H // num_shards
    head0 = shard_id * owned
    Rs = owned * R
    plan = loop_plan(Rs, Rk // _P, roll)

    q_s = nl.ndarray((1, d, Rs), dtype=q_t.dtype, buffer=nl.private_hbm, name="m2b_q")
    c_s = nl.ndarray((1, Rs), dtype=c_row.dtype, buffer=nl.private_hbm, name="m2b_c")
    fix_s = nl.ndarray((1, Rs), dtype=nl.float32, buffer=nl.private_hbm, name="m2b_fix")
    for i in range(owned):
        nisa.dma_copy(dst=q_s[0][:, i * R:(i + 1) * R], src=q_t[head0 + i])
        nisa.dma_copy(dst=c_s[0][i * R:(i + 1) * R], src=c_row[head0 + i])
        nisa.dma_copy(dst=fix_s[0][i * R:(i + 1) * R], src=den_fix[head0 + i])
    acc = nl.ndarray((1, Rs, d + 1), dtype=nl.float32, buffer=nl.private_hbm, name="m2b_acc")
    o_priv = None
    if plan is not None:
        o_priv = nl.ndarray((1, Rs, d), dtype=q_t.dtype, buffer=nl.private_hbm, name="m2b_o")
    n_pad_sb = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_pad_sb, src=n_pad.ap(pattern=[[0, _P], [1, 1]], offset=0))
    sink_sb = ones_row = None
    if BLOCK_C:
        kernel_assert(sink is not None, "BLOCK_C needs the sink")
        sink_sb = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sink_sb, src=sink.ap(pattern=[[0, _P], [1, 1]], offset=0))
        ones_row = nl.ndarray((1, _P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_row, value=1.0)
    roots = _Roots(q_s, c_s, fix_s, acc, o_priv, o, n_pad_sb, H, head0, R, d, plan is None, kv_rows=Rk,
                   sink_sb=sink_sb, ones_row=ones_row)
    kv_resident = _alloc_resident_kv(Rk, d, 0, k_blocks.dtype)
    for step in range(N):
        _load_resident_kv(k_blocks, v_blocks, step, kv_resident, Rk, d)
        _block_step(roots, kv_resident, plan, step == 0, step == N - 1)
    if plan is not None:
        width = H * d
        for i in range(owned):
            nisa.dma_copy(dst=o.ap(pattern=[[width, R], [1, d]], offset=(head0 + i) * d),
                          src=o_priv[0][i * R:(i + 1) * R, :])
    return o
