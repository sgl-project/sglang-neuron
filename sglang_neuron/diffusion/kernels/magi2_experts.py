# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's routed experts of one MoE head on one rank, expert-major: each expert's weights load once, by static
offset on the hardware DGE, and stay in SBUF while that expert's token blocks stream through them.

nkilib's blockwise ``moe_cte`` runs blocks in order and loads each block's expert weights by a runtime offset (the
software DGE): ~460 weight loads a call at 540p, against the 64 here. MAGI-2's experts are small (H 512, I 2048), so
a weight load costs about what the block's matmuls do.

Layout: the two LNC programs run every expert's blocks, each on its half of I (gate / up columns, down rows), and
each adds its partial sums into its own output; the caller adds the two. The programs' dynamic loops then run the
same trip counts, which LNC 2 requires (unequal counts hang the cores). Per block of ``B`` tokens of one expert:

1. the block's token ids, and its rows of ``x`` gathered by them (the software DGE: a runtime row list);
2. ``x`` transposed on the PE to H-major (the contraction on the partitions);
3. gate / up: the weight tile stationary, the block's tokens moving (``B`` columns), giving them I-major, which is
   what the down projection takes; the clamped SwiGLU runs in the PSUM eviction;
4. down: each 128-token tile of the activations stationary, the down weights moving (H columns), giving token-major
   rows; scaled by the tokens' affinities and added into the program's output at the tokens' rows (``dma_compute``'s scatter
   read-modify-write). The block's padding slots (token id -1) fall outside ``x``, ``affinities`` and the output
   and are skipped.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

_P = 128
_HW = nisa.dge_mode.hwdge
_SKIP = nisa.oob_mode.skip


@nki.jit
def magi2_routed_experts(x, affinities, gate_up, down, indices, block_end, block: int, gate_limit: float,
                         up_limit: float, unroll: int = 0, pipeline: int = 1):
    """``sum_e affinities[:, e] * down[e](swiglu7(x @ gate[e], x @ up[e]))``, per LNC program.

    Args:
        x: [T, H] bf16, the head's rows; T a multiple of ``block``.
        affinities: [T, E] fp32, zero where a token is not routed to an expert.
        gate_up: [E, H, 2, I] bf16.
        down: [E, I, H] bf16.
        indices: [E T / block + 1, block] int32, each expert's tokens in its ``T / block`` blocks, then -1
            (nkilib's ``find_nonzero_indices``), and a last block of -1 (the pipeline's prefetch past the end).
        block_end: [1, E] int32, ``e * T / block`` plus expert e's blocks: the end of its blocks among the
            ``indices`` rows.
        block: tokens a block (a multiple of 128, at most 512).
        gate_limit, up_limit: SwiGLU's clamps, ``gate <= gate_limit``, ``-up_limit <= up <= up_limit``.
        pipeline: 1 overlaps each block's scatter-add with the next block's matmuls, and gathers the next
            block's rows during this block's (the dynamic loop's iterations do not overlap); 0 runs each block
            whole (A/B).

    Returns:
        out0, out1: [T, H] fp32 in shared HBM, the two LNC programs' partial sums (with one program, out1 is
        zero); the caller adds them.
    """
    T, H = x.shape
    E, _, _, I = gate_up.shape
    programs = nl.num_programs(0) if nl.program_ndim() == 1 else 1
    program = nl.program_id(0) if programs > 1 else 0
    tiles = block // _P
    h_tiles = H // _P
    half = I // programs
    i_off = program * half
    i_tiles = half // _P
    acc = nl.float32
    outs = (nl.ndarray((T, H), dtype=acc, buffer=nl.shared_hbm),
            nl.ndarray((T, H), dtype=acc, buffer=nl.shared_hbm))
    out = outs[program]

    # this program's output zeroed (with one program, the second one too)
    zeros = nl.ndarray((_P, H), dtype=acc, buffer=nl.sbuf)
    nisa.memset(dst=zeros, value=0.0)
    for o in ((out,) if programs > 1 else outs):
        for r in range(T // _P):
            nisa.dma_copy(dst=o[r * _P:(r + 1) * _P, 0:H], src=zeros, dge_mode=_HW)

    per_expert = T // block
    bounds = nl.ndarray((1, E), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bounds, src=block_end[0:1, 0:E], dge_mode=_HW)
    identity = nl.shared_identity_matrix(_P, dtype=x.dtype)
    # the transposes' PSUM dtype: x's from gen3 on (nkilib's transpose_hidden_states_allocated)
    tp_dtype = x.dtype if nisa.get_nc_version() >= nisa.nc_version.gen3 else nl.float32
    blocks = indices

    def load_ids(dst, b, offset):
        # block b's token ids (b a loop register, or None for the static block ``offset``), a column per tile
        if b is None:
            nisa.dma_copy(dst=dst, src=blocks.ap(pattern=[[1, _P], [_P, tiles]], offset=offset * block))
        else:
            nisa.dma_copy(dst=dst, src=blocks.ap(pattern=[[1, _P], [_P, tiles]], offset=offset * block,
                                                 scalar_offset=b, indirect_dim=0))

    def gather_rows(rows, ids):
        # the block's rows of x (zero in the padding slots), token-major [token, tile, h]
        for t in range(tiles):
            nisa.memset(dst=rows[0:_P, t, 0:H], value=0.0)
            nisa.dma_copy(dst=rows[0:_P, t, 0:H], src=x.ap(pattern=[[H, _P], [1, H]], offset=0,
                                                           vector_offset=ids[0:_P, t:t + 1], indirect_dim=0),
                          oob_mode=_SKIP)

    def transpose_rows(x_t, rows):
        # to H-major [h, h tile, token] on the PE
        for t in range(tiles):
            for hk in range(h_tiles):
                tp = nl.ndarray((_P, _P), dtype=tp_dtype, buffer=nl.psum)
                nisa.nc_matmul(dst=tp, stationary=rows[0:_P, t, hk * _P:(hk + 1) * _P], moving=identity,
                               is_transpose=True)
                nisa.tensor_copy(dst=x_t[0:_P, hk, t * _P:(t + 1) * _P], src=tp)

    def scatter_add(o, ids):
        for t in range(tiles):
            target = out.ap(pattern=[[H, _P], [1, H]], offset=0, vector_offset=ids[0:_P, t:t + 1], indirect_dim=0)
            nisa.dma_compute(dst=target, srcs=[target, o[0:_P, t, 0:H]], reduce_op=nl.add, oob_mode=_SKIP)

    def experts_mlp(e, x_t, ids, o, w_gu, w_dn, between=None):
        # gate / up, I-major, with the clamped SwiGLU in the eviction: act [i, i tile, token]
        act = nl.ndarray((_P, i_tiles, block), dtype=x.dtype, buffer=nl.sbuf)
        for it in range(i_tiles):
            g_ps = nl.ndarray((_P, block), dtype=nl.float32, buffer=nl.psum)
            u_ps = nl.ndarray((_P, block), dtype=nl.float32, buffer=nl.psum)
            for hk in range(h_tiles):
                nisa.nc_matmul(dst=g_ps, stationary=w_gu[0:_P, hk, 0, it * _P:(it + 1) * _P],
                               moving=x_t[0:_P, hk, 0:block], accumulate=hk > 0)
            for hk in range(h_tiles):
                nisa.nc_matmul(dst=u_ps, stationary=w_gu[0:_P, hk, 1, it * _P:(it + 1) * _P],
                               moving=x_t[0:_P, hk, 0:block], accumulate=hk > 0)
            g = nl.ndarray((_P, block), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=g, data=g_ps, op0=nl.minimum, operand0=gate_limit)
            gs = nl.ndarray((_P, block), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=gs, op=nl.gelu_apprx_sigmoid, data=g)  # g * sigmoid(1.702 g)
            u = nl.ndarray((_P, block), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=u, data=u_ps, op0=nl.minimum, operand0=up_limit, op1=nl.maximum,
                               operand1=-up_limit)
            nisa.scalar_tensor_tensor(dst=act[0:_P, it, 0:block], data=u, op0=nl.add, operand0=1.0,
                                      op1=nl.multiply, operand1=gs)
        if between is not None:
            between()
        # down, token-major, scaled by the affinities: o [token, tile, h]
        for t in range(tiles):
            o_ps = nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.psum)
            for it in range(i_tiles):
                nisa.nc_matmul(dst=o_ps, stationary=act[0:_P, it, t * _P:(t + 1) * _P],
                               moving=w_dn[0:_P, it, 0:H], accumulate=it > 0)
            weight = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=weight, value=0.0)
            nisa.dma_copy(dst=weight, src=affinities.ap(pattern=[[E, _P], [1, 1]], offset=e,
                                                        vector_offset=ids[0:_P, t:t + 1], indirect_dim=0),
                          oob_mode=_SKIP)
            nisa.tensor_scalar(dst=o[0:_P, t, 0:H], data=o_ps, op0=nl.multiply, operand0=weight)

    if pipeline:
        # carried across the loops' iterations: this block's rows (H-major) and ids, the next block's ids and
        # rows (token-major), and the previous block's output and ids (its scatter-add pending)
        x_t = nl.ndarray((_P, h_tiles, block), dtype=x.dtype, buffer=nl.sbuf)
        ids_cur = nl.ndarray((_P, tiles), dtype=nl.int32, buffer=nl.sbuf)
        ids_next = nl.ndarray((_P, tiles), dtype=nl.int32, buffer=nl.sbuf)
        rows = nl.ndarray((_P, tiles, H), dtype=x.dtype, buffer=nl.sbuf)
        o_prev = nl.ndarray((_P, tiles, H), dtype=acc, buffer=nl.sbuf)
        ids_prev = nl.ndarray((_P, tiles), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=ids_prev, value=-1)
        # defined before the loops (the first iteration's scatter skips it: its ids are -1)
        nisa.memset(dst=o_prev, value=0.0)

    def load_weights(e, w_gu, w_dn):
        # the expert's weights on this program's half of I, resident for its blocks: gate / up H-major
        # [h, h tile, gate | up, i], down I-major [i, i tile, h]
        nisa.dma_copy(
            dst=w_gu,
            src=gate_up.ap(pattern=[[2 * I, _P], [_P * 2 * I, h_tiles], [I, 2], [1, half]],
                           offset=e * H * 2 * I + i_off),
            dge_mode=_HW)
        nisa.dma_copy(
            dst=w_dn, src=down.ap(pattern=[[H, _P], [_P * H, i_tiles], [1, H]], offset=e * I * H + i_off * H),
            dge_mode=_HW)

    if pipeline:
        # the experts' weights and first blocks double-buffered: expert e + 1's loaded before expert e's loop
        w_gus = [nl.ndarray((_P, h_tiles, 2, half), dtype=gate_up.dtype, buffer=nl.sbuf) for _ in range(2)]
        w_dns = [nl.ndarray((_P, i_tiles, H), dtype=down.dtype, buffer=nl.sbuf) for _ in range(2)]
        ids_first = [nl.ndarray((_P, tiles), dtype=nl.int32, buffer=nl.sbuf) for _ in range(2)]
        rows_first = [nl.ndarray((_P, tiles, H), dtype=x.dtype, buffer=nl.sbuf) for _ in range(2)]

        def prefetch(e):
            load_weights(e, w_gus[e % 2], w_dns[e % 2])
            load_ids(ids_first[e % 2], None, e * per_expert)
            gather_rows(rows_first[e % 2], ids_first[e % 2])

        prefetch(0)

    for e in range(E):
        end = nisa.register_alloc()
        nisa.register_load(end, bounds[0:1, e:e + 1])

        if pipeline:
            w_gu, w_dn = w_gus[e % 2], w_dns[e % 2]
            if e + 1 < E:
                prefetch(e + 1)
            # the expert's first block
            nisa.tensor_copy(dst=ids_cur, src=ids_first[e % 2])
            transpose_rows(x_t, rows_first[e % 2])

            def body(b, e=e, w_gu=w_gu, w_dn=w_dn):
                scatter_add(o_prev, ids_prev)
                load_ids(ids_next, b, 1)
                gather_rows(rows, ids_next)
                experts_mlp(e, x_t, ids_cur, o_prev, w_gu, w_dn, between=lambda: transpose_rows(x_t, rows))
                nisa.tensor_copy(dst=ids_prev, src=ids_cur)
                nisa.tensor_copy(dst=ids_cur, src=ids_next)
        else:
            w_gu = nl.ndarray((_P, h_tiles, 2, half), dtype=gate_up.dtype, buffer=nl.sbuf)
            w_dn = nl.ndarray((_P, i_tiles, H), dtype=down.dtype, buffer=nl.sbuf)
            load_weights(e, w_gu, w_dn)

            def body(b, e=e, w_gu=w_gu, w_dn=w_dn):
                ids = nl.ndarray((_P, tiles), dtype=nl.int32, buffer=nl.sbuf)
                load_ids(ids, b, 0)
                rows_b = nl.ndarray((_P, tiles, H), dtype=x.dtype, buffer=nl.sbuf)
                gather_rows(rows_b, ids)
                x_b = nl.ndarray((_P, h_tiles, block), dtype=x.dtype, buffer=nl.sbuf)
                transpose_rows(x_b, rows_b)
                o = nl.ndarray((_P, tiles, H), dtype=acc, buffer=nl.sbuf)
                experts_mlp(e, x_b, ids, o, w_gu, w_dn)
                scatter_add(o, ids)

        nl.fori_loop(e * per_expert, end, body, unroll=None if unroll else False)
    if pipeline:
        scatter_add(o_prev, ids_prev)
    return outs


@nki.jit
def magi2_router_threshold(biased, top_k: int):
    """The ``top_k``-th largest value of each row of ``biased`` [T, E] fp32 (T a multiple of 128): [T, 1] fp32,
    from the vector engine's max8; the LNC programs take alternate row tiles."""
    T, E = biased.shape
    programs = nl.num_programs(0) if nl.program_ndim() == 1 else 1
    program = nl.program_id(0) if programs > 1 else 0
    out = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    for r in range(program, T // _P, programs):
        rows = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows, src=biased[r * _P:(r + 1) * _P, 0:E], dge_mode=_HW)
        top = nl.ndarray((_P, 8), dtype=nl.float32, buffer=nl.sbuf)
        nisa.max8(dst=top, src=rows)
        nisa.dma_copy(dst=out[r * _P:(r + 1) * _P, 0:1], src=top[0:_P, top_k - 1:top_k], dge_mode=_HW)
    return out


@nki.jit
def magi2_router(uh, w, bias, quarter_mask, top_k: int, route_scale: float):
    """MAGI-2's router of one MoE head, fused, for one quarter of its experts: ``sigmoid(uh @ router.T)``, the
    top-``top_k`` of those plus the expert bias (every value at least the ``top_k``-th largest, from the vector
    engine's max8), their scores normalized to sum to ``route_scale``, and the quarter's columns of the result.

    Args:
        uh: [T, D] bf16, the head's rows (T a multiple of 128, D of 128).
        w: [D, 2 E] bf16, the router's weights transposed, split in two bf16 terms: [:, :E] the fp32 weights
            rounded to bf16, [:, E:] the rest. Both accumulate in the fp32 PSUM, which is the fp32 matmul of the
            bf16 rows to about 16 mantissa bits.
        bias: [1, E] fp32, the expert bias (for the selection only).
        quarter_mask: [1, E] fp32, 1 on this rank's quarter of the experts, else 0.

    Returns:
        aff: [T, E / 4] fp32, the quarter's normalized scores of each row (zero where not selected).

    The LNC programs take alternate 128-row tiles.
    """
    T, D = uh.shape
    E = w.shape[1] // 2
    local = E // 4
    d_tiles = D // _P
    programs = nl.num_programs(0) if nl.program_ndim() == 1 else 1
    program = nl.program_id(0) if programs > 1 else 0
    out = nl.ndarray((T, local), dtype=nl.float32, buffer=nl.shared_hbm)

    w_sb = nl.ndarray((_P, d_tiles, 2 * E), dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w.ap(pattern=[[2 * E, _P], [_P * 2 * E, d_tiles], [1, 2 * E]], offset=0), dge_mode=_HW)
    bias_sb = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias_sb, src=bias.ap(pattern=[[0, _P], [1, E]], offset=0), dge_mode=_HW)
    qm_sb = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=qm_sb, src=quarter_mask.ap(pattern=[[0, _P], [1, E]], offset=0), dge_mode=_HW)
    identity = nl.shared_identity_matrix(_P, dtype=uh.dtype)
    tp_dtype = uh.dtype if nisa.get_nc_version() >= nisa.nc_version.gen3 else nl.float32

    for r in range(program, T // _P, programs):
        rows = nl.ndarray((_P, D), dtype=uh.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows, src=uh[r * _P:(r + 1) * _P, 0:D], dge_mode=_HW)
        x_t = nl.ndarray((_P, d_tiles, _P), dtype=uh.dtype, buffer=nl.sbuf)
        for k in range(d_tiles):
            tp = nl.ndarray((_P, _P), dtype=tp_dtype, buffer=nl.psum)
            nisa.nc_matmul(dst=tp, stationary=rows[0:_P, k * _P:(k + 1) * _P], moving=identity, is_transpose=True)
            nisa.tensor_copy(dst=x_t[0:_P, k, 0:_P], src=tp)
        logits = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.psum)
        for k in range(d_tiles):
            for half in range(2):
                nisa.nc_matmul(dst=logits, stationary=x_t[0:_P, k, 0:_P], moving=w_sb[0:_P, k, half * E:(half + 1) * E],
                               accumulate=k > 0 or half > 0)
        scores = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=scores, op=nl.sigmoid, data=logits)
        biased = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=biased, data1=scores, data2=bias_sb, op=nl.add)
        top = nl.ndarray((_P, 8), dtype=nl.float32, buffer=nl.sbuf)
        nisa.max8(dst=top, src=biased)
        # the selected scores: biased >= the k-th largest, times the scores
        probs = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=probs, data=biased, op0=nl.greater_equal, operand0=top[0:_P, top_k - 1:top_k],
                                  op1=nl.multiply, operand1=scores)
        total = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=total, data=probs, op=nl.add, axis=1)
        nisa.tensor_scalar(dst=total, data=total, op0=nl.maximum, operand0=1e-12)
        inv = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv, data=total)
        # the quarter's columns: the quarter mask, then the four quarters added
        nisa.tensor_tensor(dst=probs, data1=probs, data2=qm_sb, op=nl.multiply)
        aff = nl.ndarray((_P, local), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=aff, data1=probs[0:_P, 0:local], data2=probs[0:_P, local:2 * local], op=nl.add)
        for q in range(2, 4):
            nisa.tensor_tensor(dst=aff, data1=aff, data2=probs[0:_P, q * local:(q + 1) * local], op=nl.add)
        nisa.tensor_scalar(dst=aff, data=aff, op0=nl.multiply, operand0=inv, op1=nl.multiply, operand1=route_scale)
        nisa.dma_copy(dst=out[r * _P:(r + 1) * _P, 0:local], src=aff, dge_mode=_HW)
    return out

