# SPDX-License-Identifier: Apache-2.0
"""A SwiGLU MLP shard ``(silu(x @ gate) * (x @ up)) @ down`` on Trainium2's FP8 double-row matmul, one launch, LNC
programs taking contiguous halves of the rows.

x [S, H] BF16; gate / up [H, I] and down [I, H] Trainium2 e4m3 bits as uint8 with fp32 column scales [128, N]
(the row replicated). Rows quantize to e4m3 one scale a row, the SwiGLU product one scale a row.

Layout (per block of up to 512 rows):
  * x rows load token-major, their L2 norm (a bound on the absmax, so the e4m3 never overflows) and scale on the
    scalar / vector engines, PE-transpose to K-major e4m3 xT [h, t].
  * gate / up run feature-major: stationary = the weight [h pair, 128 i], moving = xT [h pair, t]; the PSUM tile is
    [i, t] -- already the down projection's contraction layout, so the SwiGLU product needs no transpose. The row
    scale of x (along t there) enters the gate through a partition-broadcast tile; the up side's row scale is folded
    into the product's row scale.
  * the product's row scale is its L2 norm over I, the squares summed by a ones-matmul on the PE into PSUM and the
    root on the scalar engine.
  * down: stationary = the e4m3 product [i pair, 128 t], moving = the down weight [i pair, 512 h] -> token-major
    output, scaled by the row and column scales on the eviction.
Weights stream from HBM every block through SBUF rings filled ahead of their use (sync-engine HWDGE queue), the
down projection of a block issued after the next block's gate / up so the product's quantization never stalls the PE.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

_P = 128
_N = 512  # moving free size / fp32 PSUM bank
E4M3_MAX = 240.0
#: the row scales' headroom over the L2 norm (x: exact fp32 squares; the product: bf16 squares summed on the PE).
X_MARGIN = 1.001
H_MARGIN = 1.02
#: I tiles the PE's sum of squares trails the product.
SS_LAG = 2
#: of every 4 x-transpose PSUM copies, how many the vector engine takes (the scalar engine the rest).
XT_DVE = 4
#: block 0's row loads on the scalar engine's HWDGE queue (the sync queue starts on the weights meanwhile).
X0_SCALAR = True
#: block 0's row norms: odd tiles on the vector engine (the prologue's critical path).
PRO_SPLIT = True

#: gate / up columns per streamed chunk, the ring's depth, and the down ring's depth.
GU_COLS = 256
GU_DEPTH = 2
D_DEPTH = 3
#: tokens a block (moving free size of gate / up, at most 512).
BLOCK = 512
#: weight items the prefetcher may run ahead of the PE.
AHEAD = 8
#: the HWDGE queue of the output stores.
STORE_ENGINE = nisa.engine.sync


def _div_ceil(a, b):
    return (a + b - 1) // b


@nki.jit
def swiglu_fp8_mlp(x, gate, up, down, gate_scale, up_scale, down_scale):
    """[S, H] BF16 -> [S, H] BF16 ``(silu(x @ gate) * (x @ up)) @ down`` (e4m3 weights, column scales)."""
    rows_total, hidden = x.shape
    h_w, inter = gate.shape
    kernel_assert(h_w == hidden and tuple(up.shape) == (hidden, inter) and tuple(down.shape) == (inter, hidden),
                  "gate/up [H, I], down [I, H]")
    kernel_assert(hidden % (2 * _P) == 0 and hidden % _N == 0, "H a multiple of 512")
    kernel_assert(BLOCK <= _N and BLOCK % _P == 0, "BLOCK a multiple of 128 up to 512")
    k_tiles = hidden // _P              # 32 contraction tiles of gate / up
    i_tiles = _div_ceil(inter, _P)      # 22 I tiles (the last partial)
    i_tiles_pad = i_tiles + (i_tiles % 2)
    i_last = inter - (i_tiles - 1) * _P
    n_groups = hidden // _N             # 8 output column groups
    f8 = nl.float8_e4m3
    bf16 = nl.bfloat16
    f32 = nl.float32

    out = nl.ndarray((rows_total, hidden), dtype=x.dtype, buffer=nl.shared_hbm)

    sharded = nl.program_ndim() == 1
    programs = nl.num_programs(0) if sharded else 1
    program = nl.program_id(0) if sharded else 0

    # This program's contiguous 128-row tiles, grouped into blocks.
    n_row_tiles = _div_ceil(rows_total, _P)
    per = _div_ceil(n_row_tiles, programs)
    t_lo = program * per
    t_hi = min(n_row_tiles, t_lo + per)
    tiles = [(t * _P, min(_P, rows_total - t * _P)) for t in range(t_lo, t_hi)]
    tpb = BLOCK // _P
    blocks = [tiles[i:i + tpb] for i in range(0, len(tiles), tpb)]
    nb = len(blocks)

    # ---------------- constants ----------------
    ones = nl.ndarray((_P, _P), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ones_bf = nl.ndarray((_P, _P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_bf, value=1.0)
    junk8 = nl.ndarray((_P, hidden), dtype=f8, buffer=nl.sbuf)  # the x square-reduce's discarded output
    junk8v = nl.ndarray((_P, hidden), dtype=f8, buffer=nl.sbuf) if PRO_SPLIT else None
    # Column scales of gate / up, I on partitions: [i_local, i_tile].
    sg = nl.ndarray((_P, i_tiles), dtype=f32, buffer=nl.sbuf)
    su = nl.ndarray((_P, i_tiles), dtype=f32, buffer=nl.sbuf)
    for dst_t, src_t in ((sg, gate_scale), (su, up_scale)):
        if i_tiles > 1:
            nisa.dma_copy(dst=dst_t[:, 0:i_tiles - 1], src=src_t.ap(pattern=[[1, _P], [_P, i_tiles - 1]], offset=0),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=dst_t[0:i_last, i_tiles - 1:i_tiles],
                      src=src_t.ap(pattern=[[1, i_last], [1, 1]], offset=(i_tiles - 1) * _P),
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    # Down column scales along the free dim, the row replicated over partitions.
    sd = nl.ndarray((_P, hidden), dtype=f32, buffer=nl.sbuf)
    if down_scale.shape[0] == _P:
        nisa.dma_copy(dst=sd, src=down_scale, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    else:
        nisa.dma_copy(dst=sd, src=down_scale.ap(pattern=[[0, _P], [1, hidden]], offset=0),
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)

    # ---------------- persistent buffers ----------------
    x_ring = nl.ndarray((_P, tpb, hidden), dtype=bf16, buffer=nl.sbuf)       # one block of token-major rows
    xT = nl.ndarray((_P, k_tiles, BLOCK), dtype=f8, buffer=nl.sbuf)          # K-major e4m3 rows
    sx = nl.ndarray((_P, 2, tpb), dtype=f32, buffer=nl.sbuf)                 # row dequant scales (token layout)
    bx = nl.ndarray((_P, 2, BLOCK), dtype=f32, buffer=nl.sbuf)               # sx broadcast over partitions
    hbuf = nl.ndarray((_P, i_tiles, BLOCK), dtype=bf16, buffer=nl.sbuf)      # SwiGLU product / sx, I-major
    hq = nl.ndarray((_P, i_tiles_pad, BLOCK), dtype=f8, buffer=nl.sbuf)      # its e4m3
    hsq = nl.ndarray((_P, SS_LAG + 1, BLOCK), dtype=bf16, buffer=nl.sbuf)
    xinv = nl.ndarray((_P, tpb), dtype=f32, buffer=nl.sbuf)
    bxa = nl.ndarray((_P, tpb, _P), dtype=f32, buffer=nl.sbuf)             # the product squared (sum over I on the PE)
    comb = nl.ndarray((_P, tpb), dtype=f32, buffer=nl.sbuf)                  # sx * sh, the down eviction's row scale
    binv = nl.ndarray((_P, BLOCK), dtype=f32, buffer=nl.sbuf)                # 1 / sh broadcast over partitions
    if i_last < _P:
        nisa.memset(dst=hq[:, i_tiles - 1, :], value=0.0)
    if i_tiles_pad != i_tiles:
        nisa.memset(dst=hq[:, i_tiles_pad - 1, :], value=0.0)

    gu_chunks = [(c0, min(GU_COLS, inter - c0)) for c0 in range(0, inter, GU_COLS)]
    wg_ring = nl.ndarray((_P, GU_DEPTH, k_tiles, GU_COLS), dtype=f8, buffer=nl.sbuf)
    wu_ring = nl.ndarray((_P, GU_DEPTH, k_tiles, GU_COLS), dtype=f8, buffer=nl.sbuf)
    d_ring = nl.ndarray((_P, D_DEPTH, i_tiles_pad, _N), dtype=f8, buffer=nl.sbuf)
    for s in range(D_DEPTH):
        if i_last < _P:
            nisa.memset(dst=d_ring[:, s, i_tiles - 1, :], value=0.0)
        if i_tiles_pad != i_tiles:
            nisa.memset(dst=d_ring[:, s, i_tiles_pad - 1, :], value=0.0)

    # PSUM: 3 banks gate / up (rotating g0 u0 g1 u1 ..), 2 down, 1 x transposes, 1 small transposes, 1 sum of
    # the product's squares.
    ps_gu = nl.ndarray((_P, 3, _N), dtype=f32, buffer=nl.psum)
    ps_ss = nl.ndarray((_P, _N), dtype=f32, buffer=nl.psum)
    ps_d = nl.ndarray((_P, 2, _N), dtype=f32, buffer=nl.psum)
    ps_xt = nl.ndarray((_P, 2, 4, _P), dtype=bf16, buffer=nl.psum)
    ps_sm = nl.ndarray((_P, 4, _P), dtype=f32, buffer=nl.psum)

    # ---------------- the weight item sequence and its prefetcher ----------------
    # Items in PE consumption order: ("gu", b, chunk), ("d", b, group); block b's down after block b + 1's gate / up.
    seq = []
    for b in range(nb + 1):
        if b < nb:
            for c in range(len(gu_chunks)):
                seq.append(("gu", b, c))
        if b >= 1:
            for n in range(n_groups):
                seq.append(("d", b - 1, n))
    depth = {"gu": GU_DEPTH, "d": D_DEPTH}
    kind_idx = []
    counts = {"gu": 0, "d": 0}
    pos_of = {"gu": [], "d": []}
    for i, it in enumerate(seq):
        kind_idx.append(counts[it[0]])
        counts[it[0]] += 1
        pos_of[it[0]].append(i)
    state = {"next": 0}

    def issue_load(j):
        kind, b, idx = seq[j]
        slot = kind_idx[j] % depth[kind]
        if kind == "gu":
            c0, cw = gu_chunks[idx]
            for w_hbm, ring in ((gate, wg_ring), (up, wu_ring)):
                nisa.dma_copy(dst=ring[:, slot, :, 0:cw],
                              src=w_hbm.ap(pattern=[[inter, _P], [_P * inter, k_tiles], [1, cw]], offset=c0, dtype=f8),
                              dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        else:
            n0 = idx * _N
            if i_tiles > 1:
                nisa.dma_copy(dst=d_ring[:, slot, 0:i_tiles - 1, :],
                              src=down.ap(pattern=[[hidden, _P], [_P * hidden, i_tiles - 1], [1, _N]], offset=n0,
                                          dtype=f8),
                              dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=d_ring[0:i_last, slot, i_tiles - 1, :],
                          src=down.ap(pattern=[[hidden, i_last], [1, _N]], offset=(i_tiles - 1) * _P * hidden + n0,
                                      dtype=f8),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)

    def prefetch(i):
        """Issue loads in sequence order through item i, and on to i + AHEAD while the item's ring slot is free (its
        last occupant consumed before item i)."""
        while state["next"] < len(seq):
            j = state["next"]
            kind = seq[j][0]
            prev = kind_idx[j] - depth[kind]
            free = prev < 0 or pos_of[kind][prev] < i
            if j > i and (j > i + AHEAD or not free):
                break
            kernel_assert(free, "ring too shallow")
            issue_load(j)
            state["next"] = j + 1

    def x_load(b):
        q = nisa.engine.scalar if (b == 0 and X0_SCALAR) else nisa.engine.sync
        for tt, (r0, rows) in enumerate(blocks[b]):
            nisa.dma_copy(dst=x_ring[0:rows, tt, :], src=x[r0:r0 + rows, 0:hidden],
                          dge_mode=nisa.dge_mode.hwdge, engine=q)

    def x_prep(b, tt, dve=False):
        """Row norm and scales of block b's tile tt (ring slot tt)."""
        rows = blocks[b][tt][1]
        xs = x_ring[0:rows, tt, :]
        # The row's L2 norm bounds its absmax: sx = |x|_2 / 240 never overflows e4m3 (the scalar engine's square-sum;
        # the vector engine's max-reduce is 4x slower).
        ss = nl.ndarray((_P, 1), dtype=f32, buffer=nl.sbuf)
        if dve:
            nisa.scalar_tensor_tensor(dst=junk8v[0:rows], data=xs, op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                      operand1=xs, reduce_op=nl.add, reduce_res=ss[0:rows])
        else:
            nisa.activation(dst=junk8[0:rows], op=nl.square, data=xs, reduce_op=nl.add, reduce_res=ss[0:rows],
                            reduce_cmd=nisa.reduce_cmd.reset_reduce)
        nisa.tensor_scalar(dst=ss[0:rows], data=ss[0:rows], op0=nl.maximum, operand0=1e-30)
        nisa.activation(dst=sx[0:rows, b % 2, tt:tt + 1], op=nl.sqrt, data=ss[0:rows],
                        scale=(X_MARGIN / E4M3_MAX) ** 2)
        nisa.reciprocal(dst=xinv[0:rows, tt:tt + 1], data=sx[0:rows, b % 2, tt:tt + 1])
        # ones * sx, transposed on the PE (x_prep_pe) into bx
        nisa.tensor_scalar(dst=bxa[0:rows, tt, :], data=ones[0:rows], op0=nl.multiply,
                           operand0=sx[0:rows, b % 2, tt:tt + 1])

    def x_prep_scale(b, tt):
        rows = blocks[b][tt][1]
        xs = x_ring[0:rows, tt, :]
        nisa.activation(dst=xs, op=nl.copy, data=xs, scale=xinv[0:rows, tt:tt + 1])

    def x_prep_pe(b, tt):
        """bx[:, b % 2, tile cols] = sx[t] on every partition."""
        rows = blocks[b][tt][1]
        tp = ps_sm[:, tt % 4, :]
        nisa.nc_transpose(dst=tp[:, 0:rows], data=bxa[0:rows, tt, :])
        nisa.tensor_copy(dst=bx[:, b % 2, tt * _P:tt * _P + rows], src=tp[:, 0:rows], engine=nisa.engine.vector)

    def x_transpose(b):
        """Block b's scaled rows -> xT (e4m3, K-major)."""
        for tt in range(len(blocks[b])):
            x_prep_pe(b, tt)
        for tt, (r0, rows) in enumerate(blocks[b]):
            slot = tt
            for k4 in range(k_tiles // 4):
                tp = ps_xt[:, (tt * (k_tiles // 4) + k4) % 2, :, :]
                for q in range(4):
                    k = k4 * 4 + q
                    nisa.nc_transpose(dst=tp[:, q, 0:rows], data=x_ring[0:rows, slot, k * _P:(k + 1) * _P])
                nisa.tensor_copy(dst=xT[:, k4 * 4:k4 * 4 + 4, tt * _P:tt * _P + rows], src=tp[:, :, 0:rows],
                                 engine=nisa.engine.vector if (k4 % 4) < XT_DVE else nisa.engine.scalar)

    pending = []

    def gu_chunk(b, c, j):
        T = sum(r for _, r in blocks[b])
        c0, cw = gu_chunks[c]
        slot = kind_idx[j] % GU_DEPTH
        for ml in range(_div_ceil(cw, _P)):
            m = (c0 // _P) + ml
            mw = min(_P, inter - m * _P)
            pg = ps_gu[:, (2 * m) % 3, :]
            pu = ps_gu[:, (2 * m + 1) % 3, :]
            for jj in range(k_tiles // 2):
                nisa.nc_matmul(dst=pg[0:mw, 0:T], stationary=wg_ring[:, slot, 2 * jj:2 * jj + 2, ml * _P:ml * _P + mw],
                               moving=xT[:, 2 * jj:2 * jj + 2, 0:T], accumulate=jj > 0,
                               perf_mode=nisa.matmul_perf_mode.double_row)
            for jj in range(k_tiles // 2):
                nisa.nc_matmul(dst=pu[0:mw, 0:T], stationary=wu_ring[:, slot, 2 * jj:2 * jj + 2, ml * _P:ml * _P + mw],
                               moving=xT[:, 2 * jj:2 * jj + 2, 0:T], accumulate=jj > 0,
                               perf_mode=nisa.matmul_perf_mode.double_row)
            g = nl.ndarray((_P, BLOCK), dtype=f32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=g[0:mw, 0:T], data=pg[0:mw, 0:T], op0=nl.multiply, operand0=sg[0:mw, m:m + 1],
                                      op1=nl.multiply, operand1=bx[0:mw, b % 2, 0:T])
            s = nl.ndarray((_P, BLOCK), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=s[0:mw, 0:T], op=nl.silu, data=g[0:mw, 0:T])
            nisa.scalar_tensor_tensor(dst=hbuf[0:mw, m, 0:T], data=pu[0:mw, 0:T], op0=nl.multiply,
                                      operand0=su[0:mw, m:m + 1], op1=nl.multiply, operand1=s[0:mw, 0:T])
            # the product squared (scalar engine); its sum over I runs on the PE one I tile later
            nisa.activation(dst=hsq[0:mw, m % (SS_LAG + 1), 0:T], op=nl.square, data=hbuf[0:mw, m, 0:T])
            pending.append((m, mw, T))
            if len(pending) > SS_LAG:
                ss_matmul(*pending.pop(0))

    def ss_matmul(m, mw, T):
        """ps_ss[:, t] += sum_i hsq[i, t] on every partition (ones stationary)."""
        nisa.nc_matmul(dst=ps_ss[:, 0:T], stationary=ones_bf[0:mw, :], moving=hsq[0:mw, m % (SS_LAG + 1), 0:T],
                       accumulate=m > 0)

    def h_scale(b):
        """End of block b's gate / up: the last sums of squares; binv[:, t] = 240 / (H_MARGIN * |h_t|) on every
        partition."""
        T = sum(r for _, r in blocks[b])
        while pending:
            ss_matmul(*pending.pop(0))
        nisa.activation(dst=binv[:, 0:T], op=nl.rsqrt, data=ps_ss[:, 0:T], scale=(H_MARGIN / E4M3_MAX) ** 2)

    def h_finish(b):
        """Block b's product row scales (L2 norm over I, from the PE's sum of squares) and its e4m3 (I-major)."""
        T = sum(r for _, r in blocks[b])
        for m in range(i_tiles):
            mw = min(_P, inter - m * _P)
            nisa.tensor_tensor(dst=hq[0:mw, m, 0:T], data1=hbuf[0:mw, m, 0:T], data2=binv[0:mw, 0:T], op=nl.multiply)
        # the down eviction's row scale, token-major: comb[t] = sx[t] / binv[t]
        for tt, (r0, rows) in enumerate(blocks[b]):
            tp = ps_sm[:, tt % 4, :]
            nisa.nc_transpose(dst=tp[0:rows, :], data=binv[:, tt * _P:tt * _P + rows])
            rb = nl.ndarray((_P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rb[0:rows], data=tp[0:rows, 0:1])
            nisa.tensor_tensor(dst=comb[0:rows, tt:tt + 1], data1=rb[0:rows], data2=sx[0:rows, b % 2, tt:tt + 1],
                               op=nl.multiply)

    def d_group(b, n, j):
        slot = kind_idx[j] % D_DEPTH
        for tt, (r0, rows) in enumerate(blocks[b]):
            acc = ps_d[:, (n * len(blocks[b]) + tt) % 2, :]
            for jj in range(i_tiles_pad // 2):
                nisa.nc_matmul(dst=acc[0:rows, :], stationary=hq[:, 2 * jj:2 * jj + 2, tt * _P:tt * _P + rows],
                               moving=d_ring[:, slot, 2 * jj:2 * jj + 2, :], accumulate=jj > 0,
                               perf_mode=nisa.matmul_perf_mode.double_row)
            o = nl.ndarray((_P, _N), dtype=bf16, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=o[0:rows], data=acc[0:rows, :], op0=nl.multiply, operand0=comb[0:rows, tt:tt + 1],
                                      op1=nl.multiply, operand1=sd[0:rows, n * _N:(n + 1) * _N])
            nisa.dma_copy(dst=out[r0:r0 + rows, n * _N:(n + 1) * _N], src=o[0:rows],
                          dge_mode=nisa.dge_mode.hwdge, engine=STORE_ENGINE)

    # ---------------- main loop ----------------
    x_load(0)
    for tt in range(len(blocks[0])):
        x_prep(0, tt, dve=PRO_SPLIT and tt % 2 == 1)
        x_prep_scale(0, tt)
    x_transpose(0)
    i = 0
    n_chunks = len(gu_chunks)
    for b in range(nb + 1):
        if b < nb:
            # block b + 1's row prep, one step a chunk from chunk 1 on (the rest after the last chunk)
            steps = []
            if b + 1 < nb:
                for tt in range(len(blocks[b + 1])):
                    steps.append((x_prep, tt))
                    steps.append((x_prep_scale, tt))
            for c in range(n_chunks):
                if c == 0 and b + 1 < nb:
                    prefetch(i)
                    x_load(b + 1)
                if c >= 1 and steps:
                    fn, tt = steps.pop(0)
                    fn(b + 1, tt)
                prefetch(i)
                gu_chunk(b, c, i)
                i += 1
            while steps:
                fn, tt = steps.pop(0)
                fn(b + 1, tt)
            h_scale(b)
            if b + 1 < nb:
                x_transpose(b + 1)
        if b >= 1:
            for n in range(n_groups):
                prefetch(i)
                d_group(b - 1, n, i)
                i += 1
        if b < nb:
            h_finish(b)
    return out


#: Rows per kernel call above which one call drops into sustained PE throttling (activity_1, 4/8 duty):
#: S=13312 per call runs at 78% of FP8 peak, S=14336 at 31%. Chained calls of <=12288 rows do not throttle.
MAX_ROWS_PER_CALL = 12288


def split_rows(rows, max_rows=MAX_ROWS_PER_CALL):
    """Fewest near-equal row chunks (multiples of 128) of at most max_rows each; returns boundaries."""
    n = -(-rows // max_rows)
    tiles = -(-rows // _P)
    return [min(rows, _P * (tiles * i // n)) for i in range(n + 1)]


def swiglu_fp8_mlp_call(launch, x, *weights):
    """Torch-side entry: launch = wrap_nki_kernel(swiglu_fp8_mlp, ...); splits long S into separate calls."""
    import torch

    e = split_rows(x.shape[0])
    if len(e) == 2:
        return launch(x, *weights)
    return torch.cat([launch(x[e[i]:e[i + 1]], *weights) for i in range(len(e) - 1)], 0)
