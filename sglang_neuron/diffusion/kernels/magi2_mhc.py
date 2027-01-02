# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's hyper-connection update (mHC ``post``) of a rank's residual rows in one pass over SBUF.

``s_new[:, i] = h_post[:, i] * out + sum_j h_res[:, i, j] * s[:, j]`` for the ``n`` streams of every row. As
compiled torch the fp32 intermediates of the ``n`` broadcast multiply-adds round-trip through HBM (~5 ms a call at
540p, the engines mostly idle); here each row tile's streams load once, the multiply-adds run on the vector engine
in fp32 (the torch form's order: the ``h_post`` product, then the ``n`` terms in stream order) and only the bf16
result is stored.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

_P = 128
_HW = nisa.dge_mode.hwdge
#: columns of a stream processed at once
_CHUNK = 2048


@nki.jit
def magi2_mhc_post(s, out, h_post, h_res):
    """MAGI-2's HyperConnection.post on rows of the residual stream.

    Args:
        s: [R, n * C] bf16, the rows' ``n`` streams side by side.
        out: [R, C] bf16 or fp32, the branch's output.
        h_post: [R, n] bf16.
        h_res: [R, n * n] bf16, row-major ``[i, j]``: stream ``i`` takes ``h_res[i, j]`` of stream ``j``.

    Returns:
        [R, n * C] bf16, the updated streams.

    The LNC programs take alternate 128-row tiles.
    """
    R, NC = s.shape
    C = out.shape[1]
    n = NC // C
    chunk = _CHUNK if C % _CHUNK == 0 else C
    programs = nl.num_programs(0) if nl.program_ndim() == 1 else 1
    program = nl.program_id(0) if programs > 1 else 0
    res = nl.ndarray((R, NC), dtype=s.dtype, buffer=nl.shared_hbm)
    tiles = (R + _P - 1) // _P

    for t in range(program, tiles, programs):
        r0 = t * _P
        p = min(_P, R - r0)
        hp_b = nl.ndarray((_P, n), dtype=h_post.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=hp_b[0:p, 0:n], src=h_post[r0:r0 + p, 0:n], dge_mode=_HW)
        hp = nl.ndarray((_P, n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hp[0:p, 0:n], src=hp_b[0:p, 0:n])
        hr_b = nl.ndarray((_P, n * n), dtype=h_res.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=hr_b[0:p, 0:n * n], src=h_res[r0:r0 + p, 0:n * n], dge_mode=_HW)
        hr = nl.ndarray((_P, n * n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hr[0:p, 0:n * n], src=hr_b[0:p, 0:n * n])
        for c0 in range(0, C, chunk):
            o_t = nl.ndarray((_P, chunk), dtype=out.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=o_t[0:p, 0:chunk], src=out[r0:r0 + p, c0:c0 + chunk], dge_mode=_HW)
            s_t = nl.ndarray((_P, n, chunk), dtype=s.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=s_t[0:p, 0:n, 0:chunk],
                          src=s.ap(pattern=[[NC, p], [C, n], [1, chunk]], offset=r0 * NC + c0), dge_mode=_HW)
            for i in range(n):
                acc = nl.ndarray((_P, chunk), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=acc[0:p, 0:chunk], data=o_t[0:p, 0:chunk], op0=nl.multiply,
                                   operand0=hp[0:p, i:i + 1])
                for j in range(n):
                    if j < n - 1:
                        nxt = nl.ndarray((_P, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    else:
                        nxt = nl.ndarray((_P, chunk), dtype=s.dtype, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=nxt[0:p, 0:chunk], data=s_t[0:p, j, 0:chunk], op0=nl.multiply,
                                              operand0=hr[0:p, i * n + j:i * n + j + 1], op1=nl.add,
                                              operand1=acc[0:p, 0:chunk])
                    acc = nxt
                nisa.dma_copy(dst=res[r0:r0 + p, i * C + c0:i * C + c0 + chunk], src=acc[0:p, 0:chunk],
                              dge_mode=_HW)
    return res


@nki.jit
def magi2_mhc_pre(s, w_t, masks, bias, eps: float):
    """MAGI-2's HyperConnection.pre on rows of the residual stream, up to the n x n mix's Sinkhorn: one pass over
    each row tile's streams gives the projection's logits and the pre-weighted stream sum.

    ``x = rms(s)``, ``h = blend(x @ proj.T) + bias``; ``mixed = sum_i bf16(sigmoid(h[:, i])) * s[:, i]``.

    Args:
        s: [R, n * C] bf16, the rows' ``n`` streams side by side.
        w_t: [n * C, 2 O] bf16, ``proj.T`` (proj [O, n C] fp32, O = M * (2 n + n * n)) in two bf16 terms: [:, :O]
            the fp32 weights rounded to bf16, [:, O:] the rest; both accumulate in the fp32 PSUM.
        masks: [R, M] fp32, each row's modality one-hot (M = 1: all ones).
        bias: [1, 2 n + n * n] fp32.

    Returns:
        h: [R, 2 n + n * n] fp32, the logits (pre | post | res).
        mixed: [R, C] bf16, the branch input.

    The rms scale applies to the projection's result (``rms(s) @ P = (s @ P) * rsqrt(mean(s^2) + eps)``). The
    LNC programs take alternate 128-row tiles.
    """
    R, NC = s.shape
    O = w_t.shape[1] // 2
    M = masks.shape[1]
    G = O // M
    n = 1
    while 2 * n + n * n < G:
        n += 1
    C = NC // n
    chunk = _CHUNK if C % _CHUNK == 0 else C
    k_tiles = NC // _P
    group = 4  # transposes a PSUM tile
    programs = nl.num_programs(0) if nl.program_ndim() == 1 else 1
    program = nl.program_id(0) if programs > 1 else 0
    h_out = nl.ndarray((R, G), dtype=nl.float32, buffer=nl.shared_hbm)
    mixed = nl.ndarray((R, C), dtype=s.dtype, buffer=nl.shared_hbm)
    tiles = (R + _P - 1) // _P

    w_sb = nl.ndarray((_P, k_tiles, 2 * O), dtype=w_t.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w_t.ap(pattern=[[2 * O, _P], [_P * 2 * O, k_tiles], [1, 2 * O]], offset=0),
                  dge_mode=_HW)
    bias_sb = nl.ndarray((_P, G), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias_sb, src=bias.ap(pattern=[[0, _P], [1, G]], offset=0), dge_mode=_HW)
    identity = nl.shared_identity_matrix(_P, dtype=s.dtype)
    tp_dtype = s.dtype if nisa.get_nc_version() >= nisa.nc_version.gen3 else nl.float32

    for t in range(program, tiles, programs):
        r0 = t * _P
        p = min(_P, R - r0)
        s_t = nl.ndarray((_P, NC), dtype=s.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_t[0:p, 0:NC], src=s[r0:r0 + p, 0:NC], dge_mode=_HW)
        # the rows' sum of squares on the scalar engine
        parts = NC // chunk
        ss_p = nl.ndarray((_P, parts), dtype=nl.float32, buffer=nl.sbuf)
        for c in range(parts):
            sq = nl.ndarray((_P, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation_reduce(dst=sq[0:p, 0:chunk], op=nl.square, data=s_t[0:p, c * chunk:(c + 1) * chunk],
                                   reduce_op=nl.add, reduce_res=ss_p[0:p, c:c + 1])
        ss = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ss[0:p, 0:1], data=ss_p[0:p, 0:parts], op=nl.add, axis=1)
        nisa.tensor_scalar(dst=ss[0:p, 0:1], data=ss[0:p, 0:1], op0=nl.multiply, operand0=1.0 / NC, op1=nl.add,
                           operand1=eps)
        root = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=root[0:p, 0:1], op=nl.sqrt, data=ss[0:p, 0:1])
        rinv = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rinv[0:p, 0:1], data=root[0:p, 0:1])
        # s @ proj.T: the row tile transposed on the PE (K on the partitions), then K-accumulated
        y_ps = nl.ndarray((_P, 2 * O), dtype=nl.float32, buffer=nl.psum)
        for k0 in range(0, k_tiles, group):
            tp = nl.ndarray((_P, group, _P), dtype=tp_dtype, buffer=nl.psum)
            for g in range(group):
                k = k0 + g
                nisa.nc_matmul(dst=tp[0:_P, g, 0:p], stationary=s_t[0:p, k * _P:(k + 1) * _P],
                               moving=identity[0:p, 0:p], is_transpose=True)
            x_t = nl.ndarray((_P, group, _P), dtype=s.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=x_t[0:_P, 0:group, 0:p], src=tp[0:_P, 0:group, 0:p])
            for g in range(group):
                k = k0 + g
                nisa.nc_matmul(dst=y_ps[0:p, 0:2 * O], stationary=x_t[0:_P, g, 0:p], moving=w_sb[0:_P, k, 0:2 * O],
                               accumulate=k > 0)
        y_lo = nl.ndarray((_P, O), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=y_lo[0:p, 0:O], src=y_ps[0:p, O:2 * O])
        y = nl.ndarray((_P, O), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y[0:p, 0:O], data1=y_ps[0:p, 0:O], data2=y_lo[0:p, 0:O], op=nl.add)
        nisa.tensor_scalar(dst=y[0:p, 0:O], data=y[0:p, 0:O], op0=nl.multiply, operand0=rinv[0:p, 0:1])
        # each row's own modality's block, plus the bias
        m_sb = nl.ndarray((_P, M), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=m_sb[0:p, 0:M], src=masks[r0:r0 + p, 0:M], dge_mode=_HW)
        h = nl.ndarray((_P, G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=h[0:p, 0:G], data=y[0:p, 0:G], op0=nl.multiply, operand0=m_sb[0:p, 0:1],
                                  op1=nl.add, operand1=bias_sb[0:p, 0:G])
        for m in range(1, M):
            nisa.scalar_tensor_tensor(dst=h[0:p, 0:G], data=y[0:p, m * G:(m + 1) * G], op0=nl.multiply,
                                      operand0=m_sb[0:p, m:m + 1], op1=nl.add, operand1=h[0:p, 0:G])
        nisa.dma_copy(dst=h_out[r0:r0 + p, 0:G], src=h[0:p, 0:G], dge_mode=_HW)
        # the pre weights, rounded to s's dtype as in the torch form
        pw_b = nl.ndarray((_P, n), dtype=s.dtype, buffer=nl.sbuf)
        nisa.activation(dst=pw_b[0:p, 0:n], op=nl.sigmoid, data=h[0:p, 0:n])
        pw = nl.ndarray((_P, n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pw[0:p, 0:n], src=pw_b[0:p, 0:n])
        for c0 in range(0, C, chunk):
            acc = nl.ndarray((_P, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=acc[0:p, 0:chunk], data=s_t[0:p, c0:c0 + chunk], op0=nl.multiply,
                               operand0=pw[0:p, 0:1])
            for i in range(1, n):
                dt = s.dtype if i == n - 1 else nl.float32
                nxt = nl.ndarray((_P, chunk), dtype=dt, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=nxt[0:p, 0:chunk], data=s_t[0:p, i * C + c0:i * C + c0 + chunk],
                                          op0=nl.multiply, operand0=pw[0:p, i:i + 1], op1=nl.add,
                                          operand1=acc[0:p, 0:chunk])
                acc = nxt
            nisa.dma_copy(dst=mixed[r0:r0 + p, c0:c0 + chunk], src=acc[0:p, 0:chunk], dge_mode=_HW)
    return h_out, mixed
