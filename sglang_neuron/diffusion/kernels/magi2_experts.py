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
   read-modify-write). The block's padding slots (token id -1) fall outside ``x`` and the output
   and are skipped.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

_P = 128
_HW = nisa.dge_mode.hwdge
_SKIP = nisa.oob_mode.skip
_E4M3_MAX = 240.0


@nki.jit
def magi2_routed_experts(x, affinities, gate_up, down, indices, block_end, block: int, gate_limit: float,
                         up_limit: float, gate_up_scale=None, down_scale=None, w8a8: bool = False):
    """``sum_e affinities[:, e] * down[e](swiglu7(x @ gate[e], x @ up[e]))``, per LNC program.

    Args:
        x: [T, H] bf16, the head's rows; T a multiple of ``block``. Or, with ``affinities`` None, [T, H + 3 E]:
            each row followed by its affinities as three bf16 terms, [hi | mid | lo] (``magi2_router``'s
            ``packed``), which arrive with the rows instead of by a gather of their own (the software DGE's queue
            runs in order, so each gather delays the rest; with w8a8 that queue is the bound).
        affinities: [T, E] fp32, zero where a token is not routed to an expert; or None (``x`` packed).
        gate_up: [E, H, 2, I] bf16, or FP8 (e4m3) with ``gate_up_scale``.
        down: [E, I, H] bf16, or FP8 (e4m3) with ``down_scale``.
        indices: [E T / block + 1, block] int32, each expert's tokens in its ``T / block`` blocks, then -1
            (nkilib's ``find_nonzero_indices``), and a last block of -1 (the pipeline's prefetch past the end).
        block_end: [1, E] int32, ``e * T / block`` plus expert e's blocks: the end of its blocks among the
            ``indices`` rows.
        block: tokens a block (a multiple of 128, at most 512).
        gate_limit, up_limit: SwiGLU's clamps, ``gate <= gate_limit``, ``-up_limit <= up <= up_limit``.
        gate_up_scale: [E, 128, I / 128, 2] fp32, FP8 weights' scale per output channel ``i = tile * 128 + p``
            (gate, up), a partition's contiguous; or None.
        down_scale: [E, H] fp32, the down weights' scale per output channel, or None.
        w8a8: with FP8 weights, the rows and activations in e4m3 too, every matmul in the PE's double-row mode
            (two 128-deep contraction tiles an instruction): the rows with one scale a block (its absmax: e4m3 is
            floating point, so a token's relative precision does not depend on it), the activations with one
            static scale (the clamps bound them); both fold into the evictions' existing channel scales.

    FP8 weights multiply bf16 rows directly on the PE (weight-only: the matmuls run at the bf16 rate, the weights
    take half the HBM and half the DMA); each scale applies in the PSUM eviction that already runs.
    With ``w8a8`` the PE's work halves (540p: 14.4 -> 13.8 ms a call, the e2e step 2.31 -> 2.15 s) and the bound
    moves to the software DGE's in-order queue of gathers and scatter-adds, hence the packed rows.

    The blocks are software-pipelined (the dynamic loop's iterations do not overlap): each block's scatter-add
    runs under the next block's matmuls, the next block's rows are gathered and transposed during this block's,
    and the next expert's weights and first block load during this expert's.

    Returns:
        out: [T, H] in x's dtype: the two LNC programs' fp32 partial sums added (each program adds and rounds
        half of the rows once both have finished).
    """
    T, W = x.shape
    E, H, _, I = gate_up.shape
    packed = affinities is None
    programs = nl.num_programs(0) if nl.program_ndim() == 1 else 1
    program = nl.program_id(0) if programs > 1 else 0
    tiles = block // _P
    h_tiles = H // _P
    half = I // programs
    i_off = program * half
    i_tiles = half // _P
    acc = nl.float32
    quant = gate_up_scale is not None
    w8 = quant and w8a8
    f8 = nl.float8_e4m3
    # the activations' static scale: |gate * sigmoid| <= gate_limit, |up + 1| <= 1 + up_limit
    act_scale = gate_limit * (1.0 + up_limit) / _E4M3_MAX
    mm_dtype = f8 if w8 else x.dtype
    double = dict(perf_mode=nisa.matmul_perf_mode.double_row) if w8 else {}
    pair = 2 if w8 else 1
    a_s = act_scale if w8 else 1.0
    if quant and gate_up.dtype == nl.uint8:
        # FP8 bits in uint8 (torch has no Trn2 e4m3; its float8_e4m3fn's bits are the same below 240)
        gate_up, down = gate_up.view(nl.float8_e4m3), down.view(nl.float8_e4m3)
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
            nisa.memset(dst=rows[0:_P, t, 0:W], value=0.0)
            nisa.dma_copy(dst=rows[0:_P, t, 0:W], src=x.ap(pattern=[[W, _P], [1, W]], offset=0,
                                                           vector_offset=ids[0:_P, t:t + 1], indirect_dim=0),
                          oob_mode=_SKIP)

    def block_weights(dst, rows, e):
        # the block's affinities to expert e, a column per tile: its rows' three terms added
        c = H + e
        nisa.tensor_tensor(dst=dst, data1=rows[0:_P, 0:tiles, c:c + 1], data2=rows[0:_P, 0:tiles, c + E:c + E + 1],
                           op=nl.add)
        nisa.tensor_tensor(dst=dst, data1=dst, data2=rows[0:_P, 0:tiles, c + 2 * E:c + 2 * E + 1], op=nl.add)

    def transpose_rows(x_t, rows):
        # to H-major [h, h tile, token] on the PE; with w8a8 scaled to e4m3's range by the block's absmax (on every
        # partition: the partitions' maxima transposed to one row, its max, and that broadcast by a K = 1 matmul)
        # in the PSUM copies, which alternate the Scalar and Vector engines
        if w8:
            am = nl.ndarray((_P, tiles), dtype=nl.float32, buffer=nl.sbuf)
            for t in range(tiles):
                absb = nl.ndarray((_P, H), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar_reduce(dst=absb, data=rows[0:_P, t, 0:H], op0=nl.abs, operand0=0.0,
                                          reduce_op=nl.maximum, reduce_res=am[0:_P, t:t + 1])
            m = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=m, op=nl.maximum, data=am, axis=1)
            mt = nl.ndarray((1, _P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=mt, data=m)
            mx = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=mt, axis=1)
            bc = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=bc, stationary=ones_row, moving=mx)
            nisa.tensor_scalar(dst=s_blk, data=bc, op0=nl.multiply, operand0=1.0 / _E4M3_MAX, op1=nl.maximum,
                               operand1=1e-20)
            inv = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=inv, data=s_blk)
        for t in range(tiles):
            for hk in range(h_tiles):
                tp = nl.ndarray((_P, _P), dtype=tp_dtype, buffer=nl.psum)
                nisa.nc_matmul(dst=tp, stationary=rows[0:_P, t, hk * _P:(hk + 1) * _P], moving=identity,
                               is_transpose=True)
                dst = x_t[0:_P, hk, t * _P:(t + 1) * _P]
                if not w8:
                    nisa.tensor_copy(dst=dst, src=tp)
                elif hk % 2:
                    nisa.activation(dst=dst, op=nl.copy, data=tp, scale=inv)
                else:
                    nisa.tensor_scalar(dst=dst, data=tp, op0=nl.multiply, operand0=inv)

    def scatter_add(o, ids):
        for t in range(tiles):
            target = out.ap(pattern=[[H, _P], [1, H]], offset=0, vector_offset=ids[0:_P, t:t + 1], indirect_dim=0)
            nisa.dma_compute(dst=target, srcs=[target, o[0:_P, t, 0:H]], reduce_op=nl.add, oob_mode=_SKIP)

    def experts_mlp(e, x_t, ids, o, w_gu, w_dn, s_gu, s_dn, weights, between=None):
        # gate / up, I-major, with the clamped SwiGLU in the eviction: act [i, i tile, token]
        act = nl.ndarray((_P, i_tiles, block), dtype=mm_dtype, buffer=nl.sbuf)
        if w8:
            s_row = nl.ndarray((_P, i_tiles, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=s_row, data=s_gu, op0=nl.multiply, operand0=s_blk)
            s_gu = s_row
        for it in range(i_tiles):
            g_ps = nl.ndarray((_P, block), dtype=nl.float32, buffer=nl.psum)
            u_ps = nl.ndarray((_P, block), dtype=nl.float32, buffer=nl.psum)
            for gu, ps in ((0, g_ps), (1, u_ps)):
                for hk in range(0, h_tiles, pair):
                    k = slice(hk, hk + pair) if w8 else hk
                    nisa.nc_matmul(dst=ps, stationary=w_gu[0:_P, k, gu, it * _P:(it + 1) * _P],
                                   moving=x_t[0:_P, k, 0:block], accumulate=hk > 0, **double)
            g = nl.ndarray((_P, block), dtype=nl.float32, buffer=nl.sbuf)
            gs = nl.ndarray((_P, block), dtype=nl.float32, buffer=nl.sbuf)
            u = nl.ndarray((_P, block), dtype=nl.float32, buffer=nl.sbuf)
            if quant:
                # scale, then the clamps; up as s u + 1 on the Scalar engine (its bias the + 1)
                # (w8a8: the block's row scale in the channel scales, and act / act_scale, which is folded into
                # up's channel scales, the + 1 and the clamps)
                nisa.tensor_scalar(dst=g, data=g_ps, op0=nl.multiply, operand0=s_gu[0:_P, it, 0:1],
                                   op1=nl.minimum, operand1=gate_limit)
                nisa.activation(dst=gs, op=nl.gelu_apprx_sigmoid, data=g)
                nisa.activation(dst=u, op=nl.copy, data=u_ps, scale=s_gu[0:_P, it, 1:2], bias=ones)
                nisa.tensor_scalar(dst=u, data=u, op0=nl.minimum, operand0=(1.0 + up_limit) / a_s, op1=nl.maximum,
                                   operand1=(1.0 - up_limit) / a_s)
                nisa.tensor_tensor(dst=act[0:_P, it, 0:block], data1=u, data2=gs, op=nl.multiply)
            else:
                nisa.tensor_scalar(dst=g, data=g_ps, op0=nl.minimum, operand0=gate_limit)
                nisa.activation(dst=gs, op=nl.gelu_apprx_sigmoid, data=g)  # g * sigmoid(1.702 g)
                nisa.tensor_scalar(dst=u, data=u_ps, op0=nl.minimum, operand0=up_limit, op1=nl.maximum,
                                   operand1=-up_limit)
                nisa.scalar_tensor_tensor(dst=act[0:_P, it, 0:block], data=u, op0=nl.add, operand0=1.0,
                                          op1=nl.multiply, operand1=gs)
        if between is not None:
            between()
        # down, token-major, scaled by the affinities: o [token, tile, h]
        for t in range(tiles):
            o_ps = nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.psum)
            for it in range(0, i_tiles, pair):
                k = slice(it, it + pair) if w8 else it
                nisa.nc_matmul(dst=o_ps, stationary=act[0:_P, k, t * _P:(t + 1) * _P],
                               moving=w_dn[0:_P, k, 0:H], accumulate=it > 0, **double)
            if packed:
                weight = weights[0:_P, t, 0:1]
            else:
                weight = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=weight, value=0.0)
                nisa.dma_copy(dst=weight, src=affinities.ap(pattern=[[E, _P], [1, 1]], offset=e,
                                                            vector_offset=ids[0:_P, t:t + 1], indirect_dim=0),
                              oob_mode=_SKIP)
            if quant:
                nisa.scalar_tensor_tensor(dst=o[0:_P, t, 0:H], data=o_ps, op0=nl.multiply, operand0=weight,
                                          op1=nl.multiply, operand1=s_dn)
            else:
                nisa.tensor_scalar(dst=o[0:_P, t, 0:H], data=o_ps, op0=nl.multiply, operand0=weight)

    # carried across the loops' iterations: this block's rows (H-major) and ids, the next block's ids and
    # rows (token-major), and the previous block's output and ids (its scatter-add pending)
    x_t = nl.ndarray((_P, h_tiles, block), dtype=mm_dtype, buffer=nl.sbuf)
    # the block's row scale (w8a8), on every partition
    s_blk = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf) if w8 else None
    if w8:
        ones_row = nl.ndarray((1, _P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_row, value=1.0)
    ids_cur = nl.ndarray((_P, tiles), dtype=nl.int32, buffer=nl.sbuf)
    ids_next = nl.ndarray((_P, tiles), dtype=nl.int32, buffer=nl.sbuf)
    w_cur = nl.ndarray((_P, tiles, 1), dtype=nl.float32, buffer=nl.sbuf)
    w_next = nl.ndarray((_P, tiles, 1), dtype=nl.float32, buffer=nl.sbuf)
    rows = nl.ndarray((_P, tiles, W), dtype=x.dtype, buffer=nl.sbuf)
    o_prev = nl.ndarray((_P, tiles, H), dtype=acc, buffer=nl.sbuf)
    ids_prev = nl.ndarray((_P, tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=ids_prev, value=-1)
    # defined before the loops (the first iteration's scatter skips it: its ids are -1)
    nisa.memset(dst=o_prev, value=0.0)

    def load_weights(e, w_gu, w_dn, s_gu, s_dn):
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
        if quant:
            # gate / up's scales a partition per channel [i, i tile, gate | up]; down's broadcast [token, h]
            nisa.dma_copy(dst=s_gu, src=gate_up_scale.ap(pattern=[[2 * I // _P, _P], [1, 2 * i_tiles]],
                                                         offset=e * 2 * I + 2 * (i_off // _P)), dge_mode=_HW)
            nisa.dma_copy(dst=s_dn, src=down_scale.ap(pattern=[[0, _P], [1, H]], offset=e * H), dge_mode=_HW)
            if w8:
                # the activations' scale: up's channel scales divided by it, down's multiplied
                nisa.tensor_scalar(dst=s_gu[0:_P, 0:i_tiles, 1:2], data=s_gu[0:_P, 0:i_tiles, 1:2],
                                   op0=nl.multiply, operand0=1.0 / act_scale)
                nisa.tensor_scalar(dst=s_dn, data=s_dn, op0=nl.multiply, operand0=act_scale)

    # the experts' weights and first blocks double-buffered: expert e + 1's loaded before expert e's loop
    w_gus = [nl.ndarray((_P, h_tiles, 2, half), dtype=gate_up.dtype, buffer=nl.sbuf) for _ in range(2)]
    w_dns = [nl.ndarray((_P, i_tiles, H), dtype=down.dtype, buffer=nl.sbuf) for _ in range(2)]
    ids_first = [nl.ndarray((_P, tiles), dtype=nl.int32, buffer=nl.sbuf) for _ in range(2)]
    rows_first = [nl.ndarray((_P, tiles, W), dtype=x.dtype, buffer=nl.sbuf) for _ in range(2)]
    s_gus = [nl.ndarray((_P, i_tiles, 2), dtype=nl.float32, buffer=nl.sbuf) if quant else None for _ in range(2)]
    s_dns = [nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.sbuf) if quant else None for _ in range(2)]
    if quant:
        ones = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0 / a_s)

    def prefetch(e):
        load_weights(e, w_gus[e % 2], w_dns[e % 2], s_gus[e % 2], s_dns[e % 2])
        load_ids(ids_first[e % 2], None, e * per_expert)
        gather_rows(rows_first[e % 2], ids_first[e % 2])

    prefetch(0)

    for e in range(E):
        end = nisa.register_alloc()
        nisa.register_load(end, bounds[0:1, e:e + 1])

        w_gu, w_dn, s_gu, s_dn = w_gus[e % 2], w_dns[e % 2], s_gus[e % 2], s_dns[e % 2]
        if e + 1 < E:
            prefetch(e + 1)
        # the expert's first block
        nisa.tensor_copy(dst=ids_cur, src=ids_first[e % 2])
        transpose_rows(x_t, rows_first[e % 2])
        if packed:
            block_weights(w_cur, rows_first[e % 2], e)

        def body(b, e=e, w_gu=w_gu, w_dn=w_dn, s_gu=s_gu, s_dn=s_dn):
            scatter_add(o_prev, ids_prev)
            load_ids(ids_next, b, 1)
            gather_rows(rows, ids_next)
            experts_mlp(e, x_t, ids_cur, o_prev, w_gu, w_dn, s_gu, s_dn, w_cur,
                        between=lambda: (transpose_rows(x_t, rows), packed and block_weights(w_next, rows, e)))
            nisa.tensor_copy(dst=ids_prev, src=ids_cur)
            nisa.tensor_copy(dst=ids_cur, src=ids_next)
            if packed:
                nisa.tensor_copy(dst=w_cur, src=w_next)

        nl.fori_loop(e * per_expert, end, body, unroll=False)
    scatter_add(o_prev, ids_prev)

    # the programs' partial sums added and rounded, each program half of the rows, a chunk of tiles a DMA
    result = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
    if programs > 1:
        for o in outs:
            nisa.core_barrier(o, tuple(range(programs)))
    row_tiles = T // _P
    mine = row_tiles // programs
    chunk = max(c for c in range(1, 9) if mine % c == 0)
    for ci in range(mine // chunk):
        row = (program * mine + ci * chunk) * _P
        src = outs[0].ap(pattern=[[H, _P], [_P * H, chunk], [1, H]], offset=row * H)
        a = nl.ndarray((_P, chunk, H), dtype=acc, buffer=nl.sbuf)
        nisa.dma_copy(dst=a, src=src, dge_mode=_HW)
        r = nl.ndarray((_P, chunk, H), dtype=x.dtype, buffer=nl.sbuf)
        if programs > 1:
            b2 = nl.ndarray((_P, chunk, H), dtype=acc, buffer=nl.sbuf)
            nisa.dma_copy(dst=b2, src=outs[1].ap(pattern=[[H, _P], [_P * H, chunk], [1, H]], offset=row * H),
                          dge_mode=_HW)
            nisa.tensor_tensor(dst=r, data1=a, data2=b2, op=nl.add)
        else:
            nisa.tensor_copy(dst=r, src=a)
        nisa.dma_copy(dst=result.ap(pattern=[[H, _P], [_P * H, chunk], [1, H]], offset=row * H), src=r,
                      dge_mode=_HW)
    return result


@nki.jit
def magi2_router(uh, w, bias, quarter_mask, top_k: int, route_scale: float, pack: bool = False):
    """MAGI-2's router of one MoE head, fused, for one quarter of its experts: ``sigmoid(uh @ router.T)``, the
    top-``top_k`` of those plus the expert bias (exactly ``top_k``: the values above the ``top_k``-th largest from the
    vector engine's max8, then the ties by expert index), their scores normalized to sum to ``route_scale``, and the
    quarter's columns of the result.

    Args:
        uh: [T, D] bf16, the head's rows (T a multiple of 128, D of 128).
        w: [D, 2 E] bf16, the router's weights transposed, split in two bf16 terms: [:, :E] the fp32 weights
            rounded to bf16, [:, E:] the rest. Both accumulate in the fp32 PSUM, which is the fp32 matmul of the
            bf16 rows to about 16 mantissa bits.
        bias: [1, E] fp32, the expert bias (for the selection only).
        quarter_mask: [1, E] fp32, 1 on this rank's quarter of the experts, else 0.

    Returns:
        aff: [T, E / 4] fp32, the quarter's normalized scores of each row (zero where not selected).
        packed (with ``pack``): [T, D + 3 E / 4] bf16, each row followed by its ``aff`` as three bf16 terms (their
            sum in fp32 is exact): :func:`magi2_routed_experts` gathers a token's affinities with its row.

    The LNC programs take alternate 128-row tiles.
    """
    T, D = uh.shape
    E = w.shape[1] // 2
    local = E // 4
    d_tiles = D // _P
    programs = nl.num_programs(0) if nl.program_ndim() == 1 else 1
    program = nl.program_id(0) if programs > 1 else 0
    out = nl.ndarray((T, local), dtype=nl.float32, buffer=nl.shared_hbm)
    W = D + 3 * local
    packed = nl.ndarray((T, W), dtype=uh.dtype, buffer=nl.shared_hbm) if pack else None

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
        if pack:
            nisa.dma_copy(dst=packed[r * _P:(r + 1) * _P, 0:D], src=rows, dge_mode=_HW)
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
        # exactly top_k a row, as torch.topk (and the host's _route): every value above the k-th largest, then the
        # values equal to it by expert index up to top_k (their running count a scan along the experts)
        kth = top[0:_P, top_k - 1:top_k]
        above = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=above, data=biased, op0=nl.greater, operand0=kth)
        room = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=room, data=above, op=nl.add, axis=1)
        nisa.tensor_scalar(dst=room, data=room, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(top_k))
        tie = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tie, data=biased, op0=nl.equal, operand0=kth)
        ones = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        place = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor_scan(dst=place, data0=ones, data1=tie, initial=0.0, op0=nl.multiply, op1=nl.add)
        # a tie's 1-based place among the row's ties, kept while within the room
        nisa.scalar_tensor_tensor(dst=place, data=place, op0=nl.less_equal, operand0=room, op1=nl.multiply,
                                  operand1=tie)
        nisa.tensor_tensor(dst=above, data1=above, data2=place, op=nl.add)
        probs = nl.ndarray((_P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=probs, data1=above, data2=scores, op=nl.multiply)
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
        if pack:
            # aff = hi + mid + lo, each the bf16 rounding of what the previous terms leave
            terms = nl.ndarray((_P, 3, local), dtype=uh.dtype, buffer=nl.sbuf)
            rest = nl.ndarray((_P, local), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=terms[0:_P, 0, 0:local], src=aff)
            nisa.tensor_tensor(dst=rest, data1=aff, data2=terms[0:_P, 0, 0:local], op=nl.subtract)
            nisa.tensor_copy(dst=terms[0:_P, 1, 0:local], src=rest)
            nisa.tensor_tensor(dst=rest, data1=rest, data2=terms[0:_P, 1, 0:local], op=nl.subtract)
            nisa.tensor_copy(dst=terms[0:_P, 2, 0:local], src=rest)
            nisa.dma_copy(dst=packed[r * _P:(r + 1) * _P, D:W], src=terms, dge_mode=_HW)
    return (out, packed) if pack else out

