# SPDX-License-Identifier: Apache-2.0
"""Ergo decode / speculative-verify attention for one rank (NKI, LNC1): one KV head ``j`` and its nq = 8 query heads.

A step carries R requests x S new tokens (S = 7: DSPARK verify block), rows ``b = S i + t`` of a Bp-row batch
(Bp = 128 >= R S, the pad rows are ignored). Request i's tokens sit at positions ``p0_i + t``. For one request the
score rows are ``r = S h + t`` (nq S = 56 rows, one KV head: K / V read once for all 8 query heads).

global layer (NoPE, full causal), DCP16 over devices: rank (d, j) stores the K / V of the positions p < p0 with
    (p // 1024) % 16 == d, row (p // 16384) 1024 + p % 1024 (the prefill store layout), a prefix of n_d rows.
    partial over the store  -> (O, M, L) [56, 128 | 1 | 1] fp32, a run-time loop of ceil(n_d / KB) key blocks
    all_gather over the head group (16 ranks: one per device) -> every device merges the 16 partials and the
    current block (the S new keys, causal within the request: identical on every device, so added once here).
local layer (interleaved RoPE, window 511): every device keeps the same per-request ring [RING, 128] of the last
    RING positions (index p % RING) and their positions ``rpos`` [RING] fp32 (-1e9 empty). Row t sees ring entries
    with p0 + t - 511 <= pos <= p0 - 1, plus the current block. No collective.

The S new K / V rows are written before the attention reads (global: the owner device's store row, every other
device to the sink row NS; local: ring index (p0 + t) % RING); neither read ever exposes them (n_d, pos <= p0 - 1),
so rejected drafts need no rollback: the next step's tokens overwrite them.

Numerics: scores fp32 (bf16 operands), softmax fp32, probabilities bf16 for P.V (attention_cte's convention), the
merge in fp32, output bf16. Masked scores get -1e30; a block whose row is fully masked uses a stabilizer floor
(FLOOR) so its probabilities are exactly 0, never exp(0).
"""
import os as _os

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

P = 128
KB = 512          # keys per global-loop block (one fp32 PSUM bank of scores)
RING = 1024       # local-layer ring positions per request
WIN = 511         # local window: keys p - 511 .. p
NEGM = -1.0e30    # masked score
FLOOR = -3.0e4    # row-max floor: a fully masked block gives exp(-1e30 - FLOOR) = 0
f32, bf16 = nl.float32, nl.bfloat16
# request outputs placed with one DMA a request (HBM -> HBM, [nq, S, d] view of attn) instead of an SBUF load + nq
# stores, and the global partials stored straight into the all_to_all send rows (no send buffer copy loop): the same
# bytes, ~R (nq + 1) fewer DMAs a layer (ERGO_ATTN_DIRECT=0 restores the per-head copies)
DIRECT = _os.environ.get("ERGO_ATTN_DIRECT", "1") == "1"
# local layers, S = 1: the request's nq query rows by ONE run-time-offset DMA (q [nq, Be, d] at row ro of every head)
# instead of nq: each run-time DMA costs the Sync queue ~1 us (register load + ALU + trigger), and the q transpose
# waited for all 8 (ERGO_LOC_Q1=0 restores the per-head loads; same bytes, bit-identical)
LOC_Q1 = _os.environ.get("ERGO_LOC_Q1", "1") == "1"
# local layers, R > 2: the requests' output blocks placed by one indirect gather (lsrc as vector offsets, software
# DGE) into SBUF + one store into attn, instead of R run-time-offset DMAs on the Sync queue after the ring all-gather
# (ERGO_LOC_OUT_GATHER=0 restores them; same bytes, bit-identical)
LOC_OUT_GATHER = _os.environ.get("ERGO_LOC_OUT_GATHER", "1") == "1"
# softmax exponentials on the Vector engine (nisa.exponential: exp(x - max) with the row sum from one instruction,
# reset_reduce: no accumulator chained across instructions) instead of the Scalar engine's activation; ulp-level
# different numerics (ERGO_DEC_VEXP=1; 2: also the merges' exp(M - Mnew) / exp(M_k - max); off by default)
VEXP_LVL = int(_os.environ.get("ERGO_DEC_VEXP", "0"))
VEXP = VEXP_LVL >= 1
VEXP_MERGE = VEXP_LVL >= 2


# single-pass partials written in place: the global path's (O, M, L) straight into the all_to_all row tile, the
# local path's normalized output as bf16 from PSUM (no fp32 tile, no copies / cast after; ERGO_ATTN_TOUT=0 restores)
TOUT = _os.environ.get("ERGO_ATTN_TOUT", "1") == "1"
# engine of the probability-transpose PSUM -> SBUF copies (the global R-request loop is Vector-bound: ~4.4 of its
# ~4.7 us a request): v = Vector (the compiler's choice before), s = Scalar, alt = alternate per tile
PT_ENG = _os.environ.get("ERGO_ATTN_PT_ENG", "v")
# global layers, S = 1: request i's queries as a strided view of q_all_T's tile instead of a copy. Bit-identical but
# off: in the long-context path (NS > SP_MAX) it cost +3.3 ms a step at R 8 (row probe NS 8192: 39.3 vs 35.9 ms)
QVIEW = _os.environ.get("ERGO_ATTN_QVIEW", "0") == "1"


def _pt_copy(dst, src, k):
    if PT_ENG == "s" or (PT_ENG == "alt" and k % 2 == 1):
        nisa.tensor_copy(dst=dst, src=src, engine=nisa.scalar_engine)
    elif PT_ENG == "v":
        nisa.tensor_copy(dst=dst, src=src)
    else:
        nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)


def _exp_rows(dst, src, nk, m, negm, l):
    """dst[:, :nk] = exp(src[:, :nk] - m) (bf16 probabilities), l = the fp32 row sums, in one instruction (Scalar
    activation with bias -m, or the Vector exponential with max m when VEXP). The Vector exponential's fused sum
    needs an even element count (its 2x / 4x modes): an odd nk exponentiates one more column, set to the masked
    score first (exp(-1e30 - m) = 0 exactly: the sum and the nk probabilities are unchanged), so dst / src need
    nk + 1 columns then."""
    if VEXP:
        ne = nk + nk % 2
        if ne != nk:
            nisa.memset(src[:, nk:ne], NEGM)
        nisa.exponential(dst=dst[:, 0:ne], src=src[:, 0:ne], max_value=m, reduce_res=l,
                         reduce_cmd=nisa.reduce_cmd.reset_reduce)
    else:
        nisa.activation(dst=dst[:, 0:nk], op=nl.exp, data=src[:, 0:nk], bias=negm, reduce_op=nl.add, reduce_res=l,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)


def _u8(t):
    R, W = t.shape
    sz = {bf16: 2, f32: 4, nl.uint8: 1, nl.int32: 4}[t.dtype]
    return t.view(nl.uint8).reshape((R, W * sz))


def _bcast_col(src_hbm_2d, i, c, n):
    """[n, 1] fp32 SBUF column of the scalar src[i, c] (HBM fp32 [R, W]) on every partition."""
    W = src_hbm_2d.shape[1]
    col = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.dma_copy(dst=col, src=src_hbm_2d.ap(pattern=[[0, n], [1, 1]], offset=i * W + c))
    return col


def load_qT(q_hbm, i, S, d, qT_hbm):
    """Request i's query rows (row S h + t = q_hbm[h, S i + t]) -> K-major qT [d, nq S] bf16, stored to qT_hbm."""
    nq = q_hbm.shape[0]
    n = nq * S
    qs = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
    for h in range(nq):
        nisa.dma_copy(dst=qs[h * S:(h + 1) * S, :], src=q_hbm[h, i * S:(i + 1) * S, :])
    tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=tp[:, 0:n], data=qs)
    qT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qT[:, 0:n], src=tp[:, 0:n])
    nisa.dma_copy(dst=qT_hbm, src=qT[:, 0:n])
    return qT


def _kT_tiles(k_src_tiles, n_tiles, d):
    """K-major K^T [d, 128 n_tiles] bf16 SBUF from token-major [128, d] HBM tiles (PE transposes)."""
    kT = nl.ndarray((P, KB), dtype=bf16, buffer=nl.sbuf)
    tp = nl.ndarray((P, KB), dtype=bf16, buffer=nl.psum)
    for k in range(n_tiles):
        kt = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=kt, src=k_src_tiles(k))
        nisa.nc_transpose(dst=tp[:, k * P:(k + 1) * P], data=kt)
    nisa.tensor_copy(dst=kT[:, 0:n_tiles * P], src=tp[:, 0:n_tiles * P])
    return kT


def _block(qT, n, kT, nk, v_src_tiles, n_vt, bias, scale, d):
    """One key block: scores [n, nk] = q . k * scale + bias -> (O [n, d], M [n, 1], L [n, 1]) fp32 SBUF, the
    block's unnormalized softmax partial (M floored at FLOOR). v_src_tiles(k) gives token-major [128 | nk, d]."""
    ps = nl.ndarray((P, KB), dtype=f32, buffer=nl.psum)[:n]
    nisa.nc_matmul(ps[:, 0:nk], qT[:, 0:n], kT[:, 0:nk])
    s = nl.ndarray((P, KB), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.scalar_tensor_tensor(dst=s[:, 0:nk], data=ps[:, 0:nk], op0=nl.multiply, operand0=scale, op1=nl.add,
                              operand1=bias[:, 0:nk])
    m = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_reduce(dst=m, op=nl.maximum, data=s[:, 0:nk], axis=1)
    nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=FLOOR)
    negm = None
    if not VEXP:
        negm = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=negm, data=m, op0=nl.multiply, operand0=-1.0)
    pb = nl.ndarray((P, KB), dtype=bf16, buffer=nl.sbuf)[:n]
    l = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    _exp_rows(pb, s, nk, m, negm, l)
    po = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)[:n]
    for k in range(n_vt):
        kw = min(P, nk - k * P)
        tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[0:kw, 0:n], data=pb[:, k * P:k * P + kw])
        pT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pT[0:kw, 0:n], src=tp[0:kw, 0:n])
        vt = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=vt[0:kw], src=v_src_tiles(k))
        nisa.nc_matmul(po[:, 0:d], pT[0:kw, 0:n], vt[0:kw])
    o = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_copy(dst=o[:, 0:d], src=po[:, 0:d])
    return o, m, l


def _merge(acc, part, n, d):
    """acc (O, M, L) <- merge(acc, part), fp32 SBUF; returns the new triple."""
    O, M, L = acc
    O2, M2, L2 = part
    Mn = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_tensor(dst=Mn, data1=M, data2=M2, op=nl.maximum)
    a = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    b = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    if VEXP_MERGE:      # exp(M - Mn) on the Vector engine, the subtraction inside the instruction
        nisa.exponential(dst=a, src=M, max_value=Mn)
        nisa.exponential(dst=b, src=M2, max_value=Mn)
    else:
        nisa.tensor_tensor(dst=a, data1=M, data2=Mn, op=nl.subtract)
        nisa.activation(dst=a, op=nl.exp, data=a)
        nisa.tensor_tensor(dst=b, data1=M2, data2=Mn, op=nl.subtract)
        nisa.activation(dst=b, op=nl.exp, data=b)
    Ln = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_tensor(dst=Ln, data1=L, data2=a, op=nl.multiply)
    lb = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_tensor(dst=lb, data1=L2, data2=b, op=nl.multiply)
    nisa.tensor_tensor(dst=Ln, data1=Ln, data2=lb, op=nl.add)
    ob = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_scalar(dst=ob[:, 0:d], data=O2[:, 0:d], op0=nl.multiply, operand0=b)
    On = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.scalar_tensor_tensor(dst=On[:, 0:d], data=O[:, 0:d], op0=nl.multiply, operand0=a, op1=nl.add,
                              operand1=ob[:, 0:d])
    return On, Mn, Ln


def current_block(qT, n, kb, vb, i, S, cbias, scale, d):
    """Partial of request i's S new keys (causal within the request; cbias [n, S] fp32 SBUF: 0 / -1e30)."""
    ks = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
    nisa.dma_copy(dst=ks, src=kb[0, i * S:(i + 1) * S, :])
    tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=tp[:, 0:S], data=ks)
    kT = nl.ndarray((P, KB), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kT[:, 0:S], src=tp[:, 0:S])
    return _block(qT, n, kT, S, lambda k: vb[0, i * S:(i + 1) * S, :], 1, cbias, scale, d)


def write_out(attn, acc, i, S, n, d):
    """attn[h, S i + t, :] = bf16(O / L) of score row S h + t."""
    O, M, L = acc
    nq = attn.shape[0]
    rl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.reciprocal(dst=rl, data=L)
    ob = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)[:n]
    nisa.tensor_scalar(dst=ob[:, 0:d], data=O[:, 0:d], op0=nl.multiply, operand0=rl)
    for h in range(nq):
        nisa.dma_copy(dst=attn[h, i * S:(i + 1) * S, :], src=ob[h * S:(h + 1) * S, 0:d])


def scatter_rows(dst2d, src_rows, idx_sb, n):
    """dst2d[idx[b], :] = src_rows[b, :] for b < n (idx int32 [n, 1] SBUF, src HBM [>= n, W])."""
    W = dst2d.shape[1]
    t = nl.ndarray((P, W), dtype=dst2d.dtype, buffer=nl.sbuf)[:n]
    nisa.dma_copy(dst=t, src=src_rows[0:n, :])
    nisa.dma_copy(dst=dst2d.ap(pattern=[[W, n], [1, W]], offset=0, vector_offset=idx_sb, indirect_dim=0), src=t)


def load_idx(idx_hbm, n):
    """int32 [n, 1] SBUF from an int32 HBM [Bp, 1] column."""
    t = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)[:n]
    nisa.dma_copy(dst=t, src=idx_hbm[0:n, :])
    return t


def global_partial(qT_hbm, n, kst_i, vst_i, nd_col_src, d, tag):
    """Request i's partial over this device's store share: kst_i / vst_i [NB, KB, d] HBM (block-major view),
    nd_col_src(): fresh [n, 1] fp32 column of n_d (valid rows). Run-time loop of ceil(n_d / KB) blocks; the
    partial lives in HBM ([n, d + 2] fp32: O | M | L) across iterations. Returns that HBM tensor."""
    st = nl.ndarray((n, d + 2), dtype=f32, buffer=nl.private_hbm, name=tag + "_st")
    z = nl.ndarray((P, d + 2), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.memset(z, 0.0)
    nisa.memset(z[:, d:d + 1], NEGM)
    nisa.dma_copy(dst=st, src=z)
    # trips = ceil(n_d / KB) (exact small integers in fp32; the int cast rounds, fixed below)
    ndc = nd_col_src()
    tr = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tr, data=ndc[0:1, :], op0=nl.add, operand0=float(KB - 1), op1=nl.multiply,
                       operand1=1.0 / KB)
    tri = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tri, src=tr)
    trf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=trf, src=tri)
    fix = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=fix, data1=trf, data2=tr, op=nl.greater)
    nisa.tensor_tensor(dst=trf, data1=trf, data2=fix, op=nl.subtract)
    nisa.tensor_copy(dst=tri, src=trf)
    reg = nisa.register_alloc()
    nisa.register_load(reg, tri)
    ctr = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(ctr, 0)
    rem = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]       # valid keys from this block on
    nisa.tensor_copy(dst=rem, src=ndc)
    scale = float(d) ** -0.5
    NT = KB // P

    def body(_, ctr=ctr, rem=rem):
        qT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=qT[:, 0:n], src=qT_hbm)
        kT = _kT_tiles(lambda k: kst_i.ap(pattern=[[d, P], [1, d]], offset=k * P * d, scalar_offset=ctr,
                                          indirect_dim=0), NT, d)
        io = nl.ndarray((P, KB), dtype=nl.int32, buffer=nl.sbuf)[:n]
        nisa.iota(io, pattern=[[1, KB]], offset=0, channel_multiplier=0)
        iof = nl.ndarray((P, KB), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_copy(dst=iof, src=io)
        bias = nl.ndarray((P, KB), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=bias, data=iof, op0=nl.less, operand0=rem)           # 1 valid / 0
        nisa.tensor_scalar(dst=bias, data=bias, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=-NEGM)
        part = _block(qT, n, kT, KB, lambda k: vst_i.ap(pattern=[[d, P], [1, d]], offset=k * P * d,
                                                        scalar_offset=ctr, indirect_dim=0), NT, bias, scale, d)
        old = nl.ndarray((P, d + 2), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.dma_copy(dst=old, src=st)
        O, M, L = _merge((old[:, 0:d], old[:, d:d + 1], old[:, d + 1:d + 2]), part, n, d)
        new = nl.ndarray((P, d + 2), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_copy(dst=new[:, 0:d], src=O[:, 0:d])
        nisa.tensor_copy(dst=new[:, d:d + 1], src=M)
        nisa.tensor_copy(dst=new[:, d + 1:d + 2], src=L)
        nisa.dma_copy(dst=st, src=new)
        nisa.tensor_scalar(dst=rem, data=rem, op0=nl.add, operand0=-float(KB))
        nisa.tensor_scalar(dst=ctr, data=ctr, op0=nl.add, operand0=1)

    nl.fori_loop(0, reg, body)
    return st


LB = 1024   # keys per block of the long-context loop (two PSUM banks of scores)


LDMA_T = __import__("os").environ.get("ERGO_DEC_LONG_DMAT", "1") == "1"   # K^T of each block by DMA transpose


def global_partial2(qT_hbm, n, kv_k, kv_v, ndc, d, tag, base=None, ptab=None, prow=0):
    """The device's partial (O, M, L) [n, d | 1 | 1] fp32 SBUF over its store share kv_k / kv_v [NB, LB, d] HBM
    (block view of the first NS rows), the first n_d rows valid (ndc [n, 1] fp32): a run-time loop of
    ceil(n_d / LB) blocks, one K and one V DMA per block, the running partial in SBUF (fully rewritten each
    iteration). The 512-key loop with its partial in HBM cost ~25 us per block (hardware).
    Paged (``ptab`` [R MAXC, 1] int32 HBM, the request's entries from row ``prow`` MAXC): block ctr of the request is
    page ptab[prow MAXC + ctr] of kv_k / kv_v [NPAGE, 1024, d], looked up each iteration."""
    O = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)[:n]
    M = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    Lsum = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.memset(O, 0.0)
    nisa.memset(M, NEGM)
    nisa.memset(Lsum, 0.0)
    LB = kv_k.shape[1]          # keys per block (1024 or 2048)
    tr = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tr, data=ndc[0:1, :], op0=nl.add, operand0=float(LB - 1), op1=nl.multiply,
                       operand1=1.0 / LB)
    tri = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tri, src=tr)
    trf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=trf, src=tri)
    fix = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=fix, data1=trf, data2=tr, op=nl.greater)
    nisa.tensor_tensor(dst=trf, data1=trf, data2=fix, op=nl.subtract)
    nisa.tensor_copy(dst=tri, src=trf)
    reg = nisa.register_alloc()
    nisa.register_load(reg, tri)
    ctr = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    if base is None:
        nisa.memset(ctr, 0)
    else:                                    # the slot's first block onwards
        nisa.tensor_copy(dst=ctr, src=base)
    rem = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_copy(dst=rem, src=ndc)
    scale = float(d) ** -0.5          # keys per block (1024 or 2048)
    NT = LB // P

    def body(_, ctr=ctr, rem=rem, O=O, M=M, Lsum=Lsum):
        qT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=qT[:, 0:n], src=qT_hbm)
        blk = ctr
        if ptab is not None:        # the block's page id, read at run time
            blk = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.memset(blk, 0)
            _dyn(blk, ptab.ap(pattern=[[1, 1], [1, 1]], offset=prow, scalar_offset=ctr, indirect_dim=0))
        vt = nl.ndarray((P, NT, d), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=vt, src=kv_v.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=0, scalar_offset=blk,
                                           indirect_dim=0), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
        kT = nl.ndarray((P, LB), dtype=bf16, buffer=nl.sbuf)
        if LDMA_T:      # [1, LB, d] -> [d, LB, 1]: no PE transposes
            nisa.dma_transpose(dst=kT.reshape((P, LB, 1)),
                               src=kv_k.ap(pattern=[[0, 1], [d, LB], [1, d]], offset=0, scalar_offset=blk,
                                           indirect_dim=0), dge_mode=nisa.dge_mode.hwdge)
        else:
            kt = nl.ndarray((P, NT, d), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=kt, src=kv_k.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=0, scalar_offset=blk,
                                               indirect_dim=0), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            for k0 in range(0, NT, 4):
                tp = nl.ndarray((P, 4 * P), dtype=bf16, buffer=nl.psum)
                for k in range(4):
                    nisa.nc_transpose(dst=tp[:, k * P:(k + 1) * P], data=kt[:, k0 + k, :])
                nisa.tensor_copy(dst=kT[:, k0 * P:(k0 + 4) * P], src=tp)
        io = nl.ndarray((P, LB), dtype=nl.int32, buffer=nl.sbuf)[:n]
        nisa.iota(io, pattern=[[1, LB]], offset=0, channel_multiplier=0)
        bias = nl.ndarray((P, LB), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_copy(dst=bias, src=io)
        nisa.tensor_scalar(dst=bias, data=bias, op0=nl.less, operand0=rem)           # 1 valid / 0
        nisa.tensor_scalar(dst=bias, data=bias, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=-NEGM)
        sc = nl.ndarray((P, LB), dtype=f32, buffer=nl.sbuf)[:n]
        for c0 in range(0, LB, PB):
            ps = nl.ndarray((P, PB), dtype=f32, buffer=nl.psum)[:n]
            nisa.nc_matmul(ps, qT[:, 0:n], kT[:, c0:c0 + PB])
            nisa.scalar_tensor_tensor(dst=sc[:, c0:c0 + PB], data=ps, op0=nl.multiply, operand0=scale, op1=nl.add,
                                      operand1=bias[:, c0:c0 + PB])
        m = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_reduce(dst=m, op=nl.maximum, data=sc, axis=1)
        nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=FLOOR)
        negm = None
        if not VEXP:
            negm = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
            nisa.tensor_scalar(dst=negm, data=m, op0=nl.multiply, operand0=-1.0)
        pb = nl.ndarray((P, LB), dtype=bf16, buffer=nl.sbuf)[:n]
        l = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
        _exp_rows(pb, sc, LB, m, negm, l)
        po = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)[:n]
        for k in range(NT):
            tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[:, 0:n], data=pb[:, k * P:(k + 1) * P])
            pT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pT[:, 0:n], src=tp[:, 0:n])
            nisa.nc_matmul(po[:, 0:d], pT[:, 0:n], vt[:, k, :])
        ob = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_copy(dst=ob[:, 0:d], src=po[:, 0:d])
        On, Mn, Ln = _merge((O, M, Lsum), (ob, m, l), n, d)
        nisa.tensor_copy(dst=O, src=On[:, 0:d])
        nisa.tensor_copy(dst=M, src=Mn)
        nisa.tensor_copy(dst=Lsum, src=Ln)
        nisa.tensor_scalar(dst=rem, data=rem, op0=nl.add, operand0=-float(LB))
        nisa.tensor_scalar(dst=ctr, data=ctr, op0=nl.add, operand0=1)

    nl.fori_loop(0, reg, body)
    return O, M, Lsum


def ring_attention(qT, n, kr_i, vr_i, rpos_i, p0col, tcol, kb, vb, i, S, cbias, d):
    """Request i's local-layer attention over its ring (kr_i / vr_i [RING, d] HBM, rpos_i [1, RING] fp32 HBM) and
    the current block -> merged (O, M, L) SBUF."""
    scale = float(d) ** -0.5
    lo = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]           # p0 + t - WIN
    nisa.tensor_scalar(dst=lo, data=tcol, op0=nl.add, operand0=p0col, op1=nl.add, operand1=-float(WIN))
    hi = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]           # p0 - 1
    nisa.tensor_scalar(dst=hi, data=p0col, op0=nl.add, operand0=-1.0)
    acc = current_block(qT, n, kb, vb, i, S, cbias, scale, d)
    NT = KB // P
    for blk in range(RING // KB):
        pos = nl.ndarray((P, KB), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.dma_copy(dst=pos, src=rpos_i.ap(pattern=[[0, n], [1, KB]], offset=blk * KB))
        m1 = nl.ndarray((P, KB), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=m1, data=pos, op0=nl.greater_equal, operand0=lo)
        m2 = nl.ndarray((P, KB), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=m2, data=pos, op0=nl.less_equal, operand0=hi)
        bias = nl.ndarray((P, KB), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_tensor(dst=bias, data1=m1, data2=m2, op=nl.multiply)
        nisa.tensor_scalar(dst=bias, data=bias, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=-NEGM)
        r0 = blk * KB
        kT = _kT_tiles(lambda k: kr_i[r0 + k * P:r0 + (k + 1) * P, :], NT, d)
        part = _block(qT, n, kT, KB, lambda k: vr_i[r0 + k * P:r0 + (k + 1) * P, :], NT, bias, scale, d)
        acc = _merge(acc, part, n, d)
    return acc


# ------------------------------------------------------------------ single-pass attention (contexts <= SP_MAX keys)
SP_MAX = 2048     # store rows per device and request the single-pass global path handles (beyond: the block loop)
PB = 512          # keys per PSUM bank (fp32)


def q_all_T(q, d):
    """q [nq, Bp, d] bf16 HBM -> SBUF [d, nq, Bp] bf16 (K-major, every head and row), 8 PE transposes."""
    nq, Bp, _ = q.shape
    qT = nl.ndarray((P, nq, Bp), dtype=bf16, buffer=nl.sbuf)
    for h0 in range(0, nq, 4):
        tp = nl.ndarray((P, 4, Bp), dtype=bf16, buffer=nl.psum)
        for k in range(4):
            qs = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:Bp]
            _hq(qs, q[h0 + k], k)
            nisa.nc_transpose(dst=tp[:, k, :], data=qs)
        nisa.tensor_copy(dst=qT[:, h0:h0 + 4, :], src=tp)
    return qT


def q_req(qT_all, i, S):
    """Request i's stationary operand [d, nq S] (score row S h + t) from q_all_T's tile."""
    nq = qT_all.shape[1]
    if QVIEW and S == 1:        # the strided [d, nq] view as the stationary operand: no copy
        return qT_all[:, :, i]
    t = nl.ndarray((P, nq, S), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=t, src=qT_all[:, :, i * S:(i + 1) * S])
    return t.reshape((P, nq * S))


def _hq(dst, src, k=0):
    """Static DMA on a hardware-DGE queue (sync / scalar): the GpSimd software-DGE queue is kept for the indirect
    (vector-offset) scatters, which need it."""
    nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=(nisa.engine.sync, nisa.engine.scalar)[k % 2])


def kv_tiles(src2d, n_rows, d, k=0):
    """Token-major [n_rows, d] HBM rows (n_rows a multiple of 128) -> SBUF [128, n_rows / 128, d] in one DMA."""
    nt = n_rows // P
    t = nl.ndarray((P, nt, d), dtype=bf16, buffer=nl.sbuf)
    _hq(t, src2d.ap(pattern=[[d, P], [P * d, nt], [1, d]], offset=0), k)
    return t


SINK_ROWS = 2048   # store rows per slot past the context: the write sink of the non-owner devices (row NS)


def store_ns(st_k):
    """Context rows NS of a global store pool [NSLOT, NBS, 512, d] (NBS 512 = NS + SINK_ROWS)."""
    return st_k.shape[1] * st_k.shape[2] - SINK_ROWS


def load_i32(src_hbm_2d, r, name=None):
    """int32 [1, 1] SBUF = src[r, 0] (HBM int32 [n, 1])."""
    t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=src_hbm_2d[r:r + 1, :])
    return t


def kT_dma_dyn(src3, slot_sb, n_rows, d):
    """K^T [d, n_rows] of slot ``slot_sb`` ([1, 1] int32 SBUF) of a [slots, rows, d] HBM pool, by a hardware-DGE DMA
    transpose at a run-time offset."""
    t = nl.ndarray((P, n_rows), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_transpose(dst=t.reshape((P, n_rows, 1)),
                       src=src3.ap(pattern=[[0, 1], [d, n_rows], [1, d]], offset=0, scalar_offset=slot_sb,
                                   indirect_dim=0), dge_mode=nisa.dge_mode.hwdge)
    return t


def kv_tiles_dyn(src3, slot_sb, n_rows, d, k=0):
    """Token-major rows 0 .. n_rows of slot ``slot_sb`` of a [slots, rows, d] HBM pool -> SBUF [128, n_rows / 128, d]."""
    nt = n_rows // P
    t = nl.ndarray((P, nt, d), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=src3.ap(pattern=[[d, P], [P * d, nt], [1, d]], offset=0, scalar_offset=slot_sb,
                                     indirect_dim=0), dge_mode=nisa.dge_mode.hwdge,
                  engine=(nisa.engine.sync, nisa.engine.scalar)[k % 2])
    return t


def kT_dma_pages(pool3, pids, d):
    """K^T tiles [d, 1024] of pages ``pids`` ([1, 1] int32 SBUF each) of a [NPAGE, 1024, d] pool (single_pass takes
    the list as kT_pre)."""
    return [kT_dma_dyn(pool3, pid, pool3.shape[1], d) for pid in pids]


def kv_tiles_pages(pool3, pids, d, k=0):
    """Token-major rows of pages ``pids`` of a [NPAGE, 1024, d] pool -> SBUF [128, len(pids) 1024 / 128, d]."""
    npg = pool3.shape[1] // P
    t = nl.ndarray((P, npg * len(pids), d), dtype=bf16, buffer=nl.sbuf)
    for c, pid in enumerate(pids):
        nisa.dma_copy(dst=t[:, c * npg:(c + 1) * npg, :],
                      src=pool3.ap(pattern=[[d, P], [P * d, npg], [1, d]], offset=0, scalar_offset=pid,
                                   indirect_dim=0), dge_mode=nisa.dge_mode.hwdge,
                      engine=(nisa.engine.sync, nisa.engine.scalar)[(k + c) % 2])
    return t


def kT_dma(src2d, n_rows, d, k=0):
    """K^T [d, n_rows] bf16 SBUF straight from token-major HBM rows by a hardware-DGE DMA transpose (the source as
    [1, n_rows, d]: permutation [2, 1, 0] -> [d, n_rows, 1]); replaces n_rows / 128 PE transposes per request."""
    t = nl.ndarray((P, n_rows), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_transpose(dst=t.reshape((P, n_rows, 1)), src=src2d.reshape((1, n_rows, d)), dge_mode=nisa.dge_mode.hwdge)
    return t


def single_pass(qT, n, kt, nt, kcur, vt, vcur, S, bias_hbm, scale, d, normalize, kT_pre=None, out=None, out_bf16=None,
                bias_sb=None):
    """Scores of qT [d, n] against nt 128-key tiles kt [128, nt, d] (token-major) + the S current keys kcur [S, d]
    (SBUF), + bias [n, nt 128 + S] (HBM fp32, 0 / -1e30): one softmax, P.V -> (O [n, d], M [n, 1], L [n, 1]) fp32 SBUF;
    O normalized (bf16-ready fp32) when ``normalize``.
    ``out`` ([n, d + 2] fp32 SBUF): O | M | L written into it in place (no copies after); ``out_bf16`` ([n, d] bf16,
    with ``normalize``): the normalized O written as bf16 straight from PSUM (no fp32 tile + cast). ``bias_sb``: the
    bias already in SBUF ([n, NK] fp32; bias_hbm unused)."""
    NK = nt * P + S
    kT = nl.ndarray((P, NK), dtype=bf16, buffer=nl.sbuf)
    if isinstance(kT_pre, list):         # paged: one [d, 1024] tile per page
        w = kT_pre[0].shape[1]
        for c, t_ in enumerate(kT_pre):
            nisa.tensor_copy(dst=kT[:, c * w:(c + 1) * w], src=t_)
    elif kT_pre is not None:
        nisa.tensor_copy(dst=kT[:, 0:nt * P], src=kT_pre)
    for k0 in range(0, nt if kT_pre is None else 0, 4):
        kn_ = min(4, nt - k0)
        tp = nl.ndarray((P, 4 * P), dtype=bf16, buffer=nl.psum)
        for k in range(kn_):
            nisa.nc_transpose(dst=tp[:, k * P:(k + 1) * P], data=kt[:, k0 + k, :])
        nisa.tensor_copy(dst=kT[:, k0 * P:(k0 + kn_) * P], src=tp[:, 0:kn_ * P])
    tpc = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=tpc[:, 0:S], data=kcur)
    nisa.tensor_copy(dst=kT[:, nt * P:NK], src=tpc[:, 0:S])
    if bias_sb is not None:
        bias = bias_sb
    else:
        bias = nl.ndarray((P, NK), dtype=f32, buffer=nl.sbuf)[:n]
        _hq(bias, bias_hbm, 1)
    NKe = NK + NK % 2           # the Vector exponential's even width (_exp_rows)
    s = nl.ndarray((P, NKe), dtype=f32, buffer=nl.sbuf)[:n]
    for c0 in range(0, NK, PB):
        cw = min(PB, NK - c0)
        ps = nl.ndarray((P, PB), dtype=f32, buffer=nl.psum)[:n]
        nisa.nc_matmul(ps[:, 0:cw], qT[:, 0:n], kT[:, c0:c0 + cw])
        nisa.scalar_tensor_tensor(dst=s[:, c0:c0 + cw], data=ps[:, 0:cw], op0=nl.multiply, operand0=scale, op1=nl.add,
                                  operand1=bias[:, c0:c0 + cw])
    m = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n] if out is None else out[:, d:d + 1]
    nisa.tensor_reduce(dst=m, op=nl.maximum, data=s[:, 0:NK], axis=1)
    nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=FLOOR)
    negm = None
    if not VEXP:
        negm = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=negm, data=m, op0=nl.multiply, operand0=-1.0)
    pb = nl.ndarray((P, NKe), dtype=bf16, buffer=nl.sbuf)[:n]
    l = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n] if out is None else out[:, d + 1:d + 2]
    _exp_rows(pb, s, NK, m, negm, l)
    po = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)[:n]
    ntt = nt + 1
    for k in range(ntt):
        kw = P if k < nt else S
        tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[0:kw, 0:n], data=pb[:, k * P:k * P + kw])
        pT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        _pt_copy(pT[0:kw, 0:n], tp[0:kw, 0:n], k)
        nisa.nc_matmul(po[:, 0:d], pT[0:kw, 0:n], vt[:, k, :] if k < nt else vcur)
    if out_bf16 is not None:
        rl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.reciprocal(dst=rl, data=l)
        nisa.tensor_scalar(dst=out_bf16[:, 0:d], data=po[:, 0:d], op0=nl.multiply, operand0=rl)
        return None, m, l
    o = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:n] if out is None else out
    if normalize:
        rl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.reciprocal(dst=rl, data=l)
        nisa.tensor_scalar(dst=o[:, 0:d], data=po[:, 0:d], op0=nl.multiply, operand0=rl)
    else:
        nisa.tensor_copy(dst=o[:, 0:d], src=po[:, 0:d])
    return o, m, l


# global layers, single pass, S = 1: GROUP requests (2..4) share one set of Vector / Scalar instructions. Request r of a
# group puts its score rows at partitions 32 r .. 32 r + n of one tile (PE column tiling: its score and P.V matmuls at
# tile_position (0, 32 r)), so the scale + bias, row max, exp and the probability transposes / PSUM copies run once
# for the group instead of once a request (the R-request loop was Vector-bound: ~4.4 of ~4.7 us a request at R 8).
# Every row's arithmetic is its own (row-wise ops; the PE transposes move data): bit-identical by construction,
# checked on hardware (row probes R 4 / 8 byte-equal to the ungrouped NEFF, 8 / 8 rows). ERGO_GLOB_GROUP=0 or 1: one
# request at a time.
GROUP = int(_os.environ.get("ERGO_GLOB_GROUP", "4"))
GW = 32          # partition band a request (PE column tile width)


def single_pass_group(qTs, n, kTs, nt, kcs, vts, vcs, S, biases, scale, d, t_out):
    """single_pass for G = len(qTs) requests at once (S = 1 path of the global layers): request r's (O | M | L) at
    partitions GW r .. GW r + n of t_out [GW (G - 1) + n, d + 2] fp32 SBUF (unnormalized, like single_pass with
    normalize=False). kTs[r] [d, nt 128] bf16 (K^T of the store), kcs / vcs [S, d], vts[r] [128, nt, d], biases[r]
    [n, nt 128 + S] fp32 HBM."""
    G = len(qTs)
    Pg = GW * (G - 1) + n
    NK = nt * P + S
    NKe = NK + NK % 2
    assert (nt * P) % PB == 0 and n <= GW and G * GW <= P
    kTc = []
    for r in range(G):
        tpc = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tpc[:, 0:S], data=kcs[r])
        kc_ = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=kc_[:, 0:S], src=tpc[:, 0:S])
        kTc.append(kc_)
    bias = nl.ndarray((P, NK), dtype=f32, buffer=nl.sbuf)[:Pg]
    for r in range(G):
        _hq(bias[GW * r:GW * r + n, :], biases[r], r + 1)
    s = nl.ndarray((P, NKe), dtype=f32, buffer=nl.sbuf)[:Pg]
    for c0 in range(0, NK, PB):
        cw = min(PB, NK - c0)
        ps = nl.ndarray((P, PB), dtype=f32, buffer=nl.psum)[:Pg]
        for r in range(G):
            mov = kTs[r][:, c0:c0 + cw] if c0 < nt * P else kTc[r][:, 0:S]
            nisa.nc_matmul(ps[GW * r:GW * r + n, 0:cw], qTs[r], mov, tile_position=(0, GW * r), tile_size=(P, GW))
        nisa.scalar_tensor_tensor(dst=s[:, c0:c0 + cw], data=ps[:, 0:cw], op0=nl.multiply, operand0=scale, op1=nl.add,
                                  operand1=bias[:, c0:c0 + cw])
    m = t_out[:, d:d + 1]
    nisa.tensor_reduce(dst=m, op=nl.maximum, data=s[:, 0:NK], axis=1)
    nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=FLOOR)
    negm = None
    if not VEXP:
        negm = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
        nisa.tensor_scalar(dst=negm, data=m, op0=nl.multiply, operand0=-1.0)
    pb = nl.ndarray((P, NKe), dtype=bf16, buffer=nl.sbuf)[:Pg]
    _exp_rows(pb, s, NK, m, negm, t_out[:, d + 1:d + 2])
    po = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)[:Pg]
    for k in range(nt + 1):
        kw = P if k < nt else S
        tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[0:kw, 0:Pg], data=pb[:, k * P:k * P + kw])
        pT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        _pt_copy(pT[0:kw, 0:Pg], tp[0:kw, 0:Pg], k)
        for r in range(G):
            nisa.nc_matmul(po[GW * r:GW * r + n, 0:d], pT[0:kw, GW * r:GW * r + n],
                           vts[r][:, k, :] if k < nt else vcs[r], tile_position=(0, GW * r), tile_size=(P, GW))
    nisa.tensor_copy(dst=t_out[:, 0:d], src=po[:, 0:d])


# global layers, long contexts (NS > SP_MAX: the run-time block loop, the served 128K shape), S = 1: LGROUP requests
# (2..4) share ONE run-time loop and one set of Vector / Scalar instructions, request r in partition band 32 r (PE
# column tiling for its score and P.V matmuls), instead of one loop a request. The loop runs max_r(trips_r) times; a
# request past its own blocks sees a fully masked block (rem <= 0), whose merge is exact: with real keys merged before
# (M > FLOOR) a = 1, b = 0 (O, L unchanged); with none, the partial stays (0, FLOOR, 0) instead of (0, -1e30, 0), and
# its weight in the 16-device merge is exp(FLOOR - max) = 0 either way. The current block (S keys) is grouped too.
# ERGO_GLOB_LGROUP=0 or 1: one loop a request.
LGROUP = int(_os.environ.get("ERGO_GLOB_LGROUP", "4"))
# grouped long loop: K^T of each block by a plain DMA (alternating Sync / Scalar queues) + PE transposes instead of the
# hardware-DGE DMA transpose, which the compiler puts on one queue: the group's block transposes (512 KB each at
# LB 2048) ran back to back, ~5 us apiece, ahead of the score matmuls. 1: PSUM copies on Scalar, 2: Scalar / Vector.
LG_KPE = int(_os.environ.get("ERGO_LG_KPE", "0"))
# grouped long loop: two requests a 32-partition band (8 requests a group: one loop at R 8; global_long_group sub=2).
# Off: byte-identical, R 8 30.6 vs 30.8 ms at p0 5000 (noise) but +1.5 ms with mixed context lengths (one group runs
# to its longest request), R 16 40.1 vs 40.3 ms
# (1M decode, row probe R 8 NS 65536, all byte-identical): with LG_PIPE, step 56.1 -> 36.6 ms at 1M, 38.8 ->
# 29.1 at 520K, 25.8 -> 23.4 at 131K, 22.1 -> 21.9 at 5K, mixed 1M..3K 56.1 -> 36.6; R 4 1M 34.5 -> 31.0 but 5K 18.05
# -> 18.61, R 1 1M 30.2 -> 26.9 but 5K 15.94 -> 16.16. Default "auto": on for step programs of R >= LG_AUTO_R requests
# (1 / 0 force it).
LG_AUTO_R = 8
_LG_PACK2 = _os.environ.get("ERGO_LG_PACK2", "auto")
LG_PACK2 = _LG_PACK2 == "1"
# grouped long loop: software-pipelined page fetch (block c + 1's K^T / V DMAs under block c's compute; two blocks a
# trip, A / B buffers, an exact odd tail). Byte-identical. On top of LG_LK1 (served 128K paged shape): R 8 120K
# 25.99 -> 25.09, mixed 24.66 -> 24.24, R 4 120K / mixed -0.45, R 1 120K -0.3 ms, but short contexts +0.4 (R 8) /
# +0.2 (R 4) / +0.13 (R 1) ms (each extra fori_loop is expensive): "auto" (above)
_LG_PIPE = _os.environ.get("ERGO_LG_PIPE", "auto")
LG_PIPE = _LG_PIPE == "1"


def _lg_on(flag: str, R: int) -> bool:
    """A grouped-long-loop flag's value for a step of R requests: "1" / "0" as set, "auto" on for R >= LG_AUTO_R."""
    return flag == "1" or (flag == "auto" and R >= LG_AUTO_R)
# grouped long loop (paged): one page-table lookup DMA a block for the whole group, before the page DMAs (each
# request's lookup round trip used to sit on the Sync queue ahead of its K^T transpose, ~5 us a request a block).
# Byte-identical. Served 128K paged, step vs the ungrouped loop: R 8 p0 5000 22.71 -> 22.30, 120K 29.36 -> 25.99, mixed
# 26.99 -> 24.66; R 4 18.37 -> 18.13, 21.75 -> 20.05, 21.82 -> 20.08; R 1 16.40 -> 16.36, 17.97 -> 17.95 ms
LG_LK1 = _os.environ.get("ERGO_LG_LK1", "1") == "1"
# local layers, R even > 2 (S 1): the gathered request outputs handed to the o_proj in SBUF (no store to attn + reload).
# Byte-identical; step R 4 -0.3 ms, R 8 +-0 (ERGO_ATT_SB=0 restores the store)
ATT_SB = _os.environ.get("ERGO_ATT_SB", "1") == "1"
# global layers, R even <= 16 (S 1): the merged outputs loaded straight from the gather into the o_proj operand
GATT_SB = _os.environ.get("ERGO_GATT_SB", "0") == "1"


def _band_col(dst, src_hbm_2d, i, c, n):
    """dst [n, 1] fp32 SBUF (a partition band) = the scalar src[i, c] (HBM fp32 [R, W]) on each of its partitions."""
    W = src_hbm_2d.shape[1]
    nisa.dma_copy(dst=dst, src=src_hbm_2d.ap(pattern=[[0, n], [1, 1]], offset=i * W + c))


def global_long_group(qTs, n, kv_k, kv_v, ids, meta, kcs, vcs, cb_hbm, dfh, S, d, scale, t_out, bases=None,
                      ptab=None, maxc=0, sub=1, pipe=False):
    """Long-context partials of requests ids (len G) at once: (O | M | L) of request r at partitions GW r .. GW r + n
    of t_out [GW (G - 1) + n, d + 2] fp32 SBUF, the same per-row arithmetic as global_partial2 + current_block + the
    device-0 gate of long_partial. kv_k / kv_v [NB, LB, d] HBM (block view; paged: pages); bases[r] [1, 1] int32 the
    request's first block (non-paged) or ptab rows r maxc (paged); kcs / vcs [S, d] SBUF current keys / values;
    cb_hbm [n, S] fp32 causal bias; dfh [1, 1] fp32 HBM the device index.
    sub = 2 (LG_PACK2): two requests a band, request r at rows GW (r // 2) + n (r % 2): its score matmul's stationary
    is [q_r | 0] or [0 | q_r] (n S wide), the two accumulating into the band exactly (+0); its P.V matmul takes the
    band's 2 n columns into its own PSUM tile (sub-0 / sub-1), and the two tiles are combined with 0 / 1 row masks
    (x * 1 + y * 0 = x exactly, the products finite)."""
    G = len(ids)
    W = n * sub
    nb = (G + sub - 1) // sub
    Pg = GW * (nb - 1) + W
    LB_ = kv_k.shape[1]
    NT = LB_ // P
    assert W <= GW and nb * GW <= P and LB_ % PB == 0
    ro = [GW * (r // sub) + n * (r % sub) for r in range(G)]
    bo = [GW * (r // sub) for r in range(G)]
    if sub > 1:     # row masks of the sub-0 / sub-1 requests (band starts are quadrant starts: memsets legal)
        mk0 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
        nisa.memset(mk0, 0.0)
        for b in range(nb):
            nisa.memset(mk0[GW * b:GW * b + n, :], 1.0)
        mk1 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
        nisa.tensor_scalar(dst=mk1, data=mk0, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)

    def _combine(dst, pos):
        """dst[:, 0:d] (SBUF fp32) = the sub tiles' rows (pos: one PSUM tile a sub)."""
        if sub == 1:
            nisa.tensor_copy(dst=dst[:, 0:d], src=pos[0][:, 0:d])
            return
        t1 = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:Pg]
        nisa.tensor_scalar(dst=t1[:, 0:d], data=pos[1][:, 0:d], op0=nl.multiply, operand0=mk1)
        nisa.scalar_tensor_tensor(dst=dst[:, 0:d], data=pos[0][:, 0:d], op0=nl.multiply, operand0=mk0, op1=nl.add,
                                  operand1=t1[:, 0:d])
    O = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)[:Pg]
    M = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
    Lsum = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
    nisa.memset(O, 0.0)
    nisa.memset(M, NEGM)
    nisa.memset(Lsum, 0.0)
    rem = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
    nisa.memset(rem, 0.0)
    for r, i in enumerate(ids):
        _band_col(rem[ro[r]:ro[r] + n, :], meta["am"], i, 0, n)
    # trips = max_r ceil(n_d_r / LB)
    ndr = nl.ndarray((1, P), dtype=f32, buffer=nl.sbuf)
    for r, i in enumerate(ids):
        nisa.dma_copy(dst=ndr[0:1, r:r + 1], src=meta["am"][i:i + 1, 0:1])
    tr = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=tr, op=nl.maximum, data=ndr[0:1, 0:G], axis=1)
    nisa.tensor_scalar(dst=tr, data=tr, op0=nl.add, operand0=float(LB_ - 1), op1=nl.multiply, operand1=1.0 / LB_)
    tri = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tri, src=tr)
    trf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=trf, src=tri)
    fix = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=fix, data1=trf, data2=tr, op=nl.greater)
    nisa.tensor_tensor(dst=trf, data1=trf, data2=fix, op=nl.subtract)
    nisa.tensor_copy(dst=tri, src=trf)
    reg = nisa.register_alloc()
    nisa.register_load(reg, tri)
    ctr = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(ctr, 0)
    qTg = nl.ndarray((P, G, W), dtype=bf16, buffer=nl.sbuf)
    if sub > 1:
        nisa.memset(qTg, 0.0)
    for r in range(G):
        nisa.tensor_copy(dst=qTg[:, r, n * (r % sub):n * (r % sub) + n], src=qTs[r])

    def fetch(cix, bufs=None):
        """The block cix ([1, 1] int32 SBUF) of every request: V token-major, K^T (into bufs when given)."""
        kTs, vts = [], []
        blks = None
        if ptab is not None and LG_LK1 and ids == list(range(ids[0], ids[0] + G)):
            # the group's page ids of block cix in ONE lookup DMA (rows ids are consecutive in the page table:
            # entries i maxc + cix), issued before any page DMA: the per-request lookup round trips no longer
            # serialize the Sync queue (each K^T transpose waited ~3 us for its own lookup)
            blks = nl.ndarray((1, P), dtype=nl.int32, buffer=nl.sbuf)
            nisa.memset(blks[0:1, 0:G], 0)
            _dyn(blks[0:1, 0:G], ptab.ap(pattern=[[1, 1], [maxc, G]], offset=ids[0] * maxc, scalar_offset=cix,
                                         indirect_dim=0))
        for r in range(G):
            if blks is not None:
                blk = blks[0:1, r:r + 1]
            elif ptab is not None:
                blk = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.memset(blk, 0)
                _dyn(blk, ptab.ap(pattern=[[1, 1], [1, 1]], offset=ids[r] * maxc, scalar_offset=cix, indirect_dim=0))
            else:
                blk = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=blk, data1=bases[r], data2=cix, op=nl.add)
            vt = nl.ndarray((P, NT, d), dtype=bf16, buffer=nl.sbuf) if bufs is None else bufs[1][r]
            nisa.dma_copy(dst=vt, src=kv_v.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=0, scalar_offset=blk,
                                               indirect_dim=0), dge_mode=nisa.dge_mode.hwdge,
                          engine=(nisa.engine.scalar, nisa.engine.sync)[r % 2])
            kT = nl.ndarray((P, LB_), dtype=bf16, buffer=nl.sbuf) if bufs is None else bufs[0][r]
            if LG_KPE:      # K token-major by a plain DMA, transposed on the PE (4 tiles a PSUM bank)
                kt = nl.ndarray((P, NT, d), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=kt, src=kv_k.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=0, scalar_offset=blk,
                                                   indirect_dim=0), dge_mode=nisa.dge_mode.hwdge,
                              engine=(nisa.engine.sync, nisa.engine.scalar)[r % 2])
                for k0 in range(0, NT, 4):
                    tpk = nl.ndarray((P, 4 * P), dtype=bf16, buffer=nl.psum)
                    for k in range(4):
                        nisa.nc_transpose(dst=tpk[:, k * P:(k + 1) * P], data=kt[:, k0 + k, :])
                    eng = nisa.scalar_engine
                    if LG_KPE == 2 and (k0 // 4) % 2 == 1:
                        eng = nisa.vector_engine
                    nisa.tensor_copy(dst=kT[:, k0 * P:(k0 + 4) * P], src=tpk, engine=eng)
            else:
                nisa.dma_transpose(dst=kT.reshape((P, LB_, 1)),
                                   src=kv_k.ap(pattern=[[0, 1], [d, LB_], [1, d]], offset=0, scalar_offset=blk,
                                               indirect_dim=0), dge_mode=nisa.dge_mode.hwdge)
            kTs.append(kT)
            vts.append(vt)
        return kTs, vts

    def compute(kTs, vts, rem, O, M, Lsum):
        bias = nl.ndarray((P, LB_), dtype=f32, buffer=nl.sbuf)[:Pg]
        io = nl.ndarray((P, LB_), dtype=nl.int32, buffer=nl.sbuf)[:Pg]
        nisa.iota(io, pattern=[[1, LB_]], offset=0, channel_multiplier=0)
        nisa.tensor_copy(dst=bias, src=io)
        nisa.tensor_scalar(dst=bias, data=bias, op0=nl.less, operand0=rem)
        nisa.tensor_scalar(dst=bias, data=bias, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=-NEGM)
        sc = nl.ndarray((P, LB_), dtype=f32, buffer=nl.sbuf)[:Pg]
        for c0 in range(0, LB_, PB):
            ps = nl.ndarray((P, PB), dtype=f32, buffer=nl.psum)[:Pg]
            for r in range(G):
                nisa.nc_matmul(ps[bo[r]:bo[r] + W, :], qTg[:, r, :], kTs[r][:, c0:c0 + PB],
                               tile_position=(0, bo[r]), tile_size=(P, GW))
            nisa.scalar_tensor_tensor(dst=sc[:, c0:c0 + PB], data=ps, op0=nl.multiply, operand0=scale, op1=nl.add,
                                      operand1=bias[:, c0:c0 + PB])
        m = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
        nisa.tensor_reduce(dst=m, op=nl.maximum, data=sc, axis=1)
        nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=FLOOR)
        negm = None
        if not VEXP:
            negm = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
            nisa.tensor_scalar(dst=negm, data=m, op0=nl.multiply, operand0=-1.0)
        pb = nl.ndarray((P, LB_), dtype=bf16, buffer=nl.sbuf)[:Pg]
        l = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
        _exp_rows(pb, sc, LB_, m, negm, l)
        pos = [nl.ndarray((P, P), dtype=f32, buffer=nl.psum)[:Pg] for _ in range(sub)]
        for k in range(NT):
            tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[:, 0:Pg], data=pb[:, k * P:(k + 1) * P])
            pT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
            _pt_copy(pT[:, 0:Pg], tp[:, 0:Pg], k)
            for r in range(G):
                nisa.nc_matmul(pos[r % sub][bo[r]:bo[r] + W, 0:d], pT[:, bo[r]:bo[r] + W], vts[r][:, k, :],
                               tile_position=(0, bo[r]), tile_size=(P, GW))
        ob = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:Pg]
        _combine(ob, pos)
        On, Mn, Ln = _merge((O, M, Lsum), (ob, m, l), Pg, d)
        nisa.tensor_copy(dst=O, src=On[:, 0:d])
        nisa.tensor_copy(dst=M, src=Mn)
        nisa.tensor_copy(dst=Lsum, src=Ln)
        nisa.tensor_scalar(dst=rem, data=rem, op0=nl.add, operand0=-float(LB_))

    if not pipe:
        def body(_, ctr=ctr, rem=rem, O=O, M=M, Lsum=Lsum):
            kTs, vts = fetch(ctr)
            compute(kTs, vts, rem, O, M, Lsum)
            nisa.tensor_scalar(dst=ctr, data=ctr, op0=nl.add, operand0=1)

        nl.fori_loop(0, reg, body)
    else:
        # two blocks a trip, each block's K^T / V fetched one block ahead into the other buffer set (A / B), so the
        # page DMAs of block c + 1 run under block c's compute: floor(T / 2) trips, then the odd block (already in
        # A) by a 0 / 1-trip loop, so exactly T blocks are computed (same merges, same order: byte-identical). An even
        # T fetches one block past the end: the slot's sink block (store layout) or, through an out-of-bounds-skipped
        # page-table read, page 0 (paged).
        bA = ([nl.ndarray((P, LB_), dtype=bf16, buffer=nl.sbuf) for _ in range(G)],
              [nl.ndarray((P, NT, d), dtype=bf16, buffer=nl.sbuf) for _ in range(G)])
        bB = ([nl.ndarray((P, LB_), dtype=bf16, buffer=nl.sbuf) for _ in range(G)],
              [nl.ndarray((P, NT, d), dtype=bf16, buffer=nl.sbuf) for _ in range(G)])
        # pairs = floor(T / 2) pipelined trips, then a tail of T - 2 pairs (0 or 1) block already fetched into A
        tr2 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tr2, data=trf, op0=nl.multiply, operand0=0.5)
        t2i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=t2i, src=tr2)
        t2f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=t2f, src=t2i)
        fx2 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=fx2, data1=t2f, data2=tr2, op=nl.greater)
        nisa.tensor_tensor(dst=t2f, data1=t2f, data2=fx2, op=nl.subtract)
        nisa.tensor_copy(dst=t2i, src=t2f)
        tl = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                  # T - 2 floor(T / 2)
        nisa.scalar_tensor_tensor(dst=tl, data=t2f, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=trf)
        tli = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tli, src=tl)
        reg2 = nisa.register_alloc()
        reg3 = nisa.register_alloc()
        nisa.register_load(reg2, t2i)
        nisa.register_load(reg3, tli)
        fetch(ctr, bA)
        nxt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

        def body2(_, ctr=ctr, nxt=nxt, rem=rem, O=O, M=M, Lsum=Lsum):
            nisa.tensor_scalar(dst=nxt, data=ctr, op0=nl.add, operand0=1)
            kB, vB = fetch(nxt, bB)
            compute(bA[0], bA[1], rem, O, M, Lsum)
            nisa.tensor_scalar(dst=nxt, data=ctr, op0=nl.add, operand0=2)
            fetch(nxt, bA)
            compute(kB, vB, rem, O, M, Lsum)
            nisa.tensor_scalar(dst=ctr, data=ctr, op0=nl.add, operand0=2)

        nl.fori_loop(0, reg2, body2)

        def body3(_, rem=rem, O=O, M=M, Lsum=Lsum):     # odd T: the last block, in A
            compute(bA[0], bA[1], rem, O, M, Lsum)

        nl.fori_loop(0, reg3, body3)
    # the current block (S keys, causal), as current_block / _block, then gated to device 0 (long_partial)
    psc = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)[:Pg]
    for r in range(G):
        tpc = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tpc[:, 0:S], data=kcs[r])
        kTc = nl.ndarray((P, KB), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=kTc[:, 0:S], src=tpc[:, 0:S])
        nisa.nc_matmul(psc[bo[r]:bo[r] + W, 0:S], qTg[:, r, :], kTc[:, 0:S], tile_position=(0, bo[r]),
                       tile_size=(P, GW))
    cbg = nl.ndarray((P, S), dtype=f32, buffer=nl.sbuf)[:Pg]
    nisa.memset(cbg, 0.0)
    for r in range(G):
        nisa.dma_copy(dst=cbg[ro[r]:ro[r] + n, :], src=cb_hbm)
    s2 = nl.ndarray((P, KB), dtype=f32, buffer=nl.sbuf)[:Pg]
    nisa.scalar_tensor_tensor(dst=s2[:, 0:S], data=psc[:, 0:S], op0=nl.multiply, operand0=scale, op1=nl.add,
                              operand1=cbg)
    mc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
    nisa.tensor_reduce(dst=mc, op=nl.maximum, data=s2[:, 0:S], axis=1)
    nisa.tensor_scalar(dst=mc, data=mc, op0=nl.maximum, operand0=FLOOR)
    negc = None
    if not VEXP:
        negc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
        nisa.tensor_scalar(dst=negc, data=mc, op0=nl.multiply, operand0=-1.0)
    pbc = nl.ndarray((P, KB), dtype=bf16, buffer=nl.sbuf)[:Pg]
    lc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
    _exp_rows(pbc, s2, S, mc, negc, lc)
    pocs = [nl.ndarray((P, P), dtype=f32, buffer=nl.psum)[:Pg] for _ in range(sub)]
    tpp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=tpp[0:S, 0:Pg], data=pbc[:, 0:S])
    pTc = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pTc[0:S, 0:Pg], src=tpp[0:S, 0:Pg])
    for r in range(G):
        nisa.nc_matmul(pocs[r % sub][bo[r]:bo[r] + W, 0:d], pTc[0:S, bo[r]:bo[r] + W], vcs[r],
                       tile_position=(0, bo[r]), tile_size=(P, GW))
    oc = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:Pg]
    _combine(oc, pocs)
    dz = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
    nisa.dma_copy(dst=dz, src=dfh.ap(pattern=[[0, Pg], [1, 1]], offset=0))
    nisa.tensor_scalar(dst=dz, data=dz, op0=nl.equal, operand0=0.0)
    moff = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
    nisa.tensor_scalar(dst=moff, data=dz, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=-NEGM)
    Og = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:Pg]
    nisa.tensor_scalar(dst=Og[:, 0:d], data=oc[:, 0:d], op0=nl.multiply, operand0=dz)
    Lg = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
    nisa.tensor_tensor(dst=Lg, data1=lc, data2=dz, op=nl.multiply)
    Mg = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Pg]
    nisa.scalar_tensor_tensor(dst=Mg, data=mc, op0=nl.multiply, operand0=dz, op1=nl.add, operand1=moff)
    Of, Mf, Lf = _merge((O, M, Lsum), (Og, Mg, Lg), Pg, d)
    nisa.tensor_copy(dst=t_out[:, 0:d], src=Of[:, 0:d])
    nisa.tensor_copy(dst=t_out[:, d:d + 1], src=Mf)
    nisa.tensor_copy(dst=t_out[:, d + 1:d + 2], src=Lf)


def build_biases(meta, consts, rpos, d_sb, R, S, nq, NS, tag):
    """Per-step score biases shared by every layer of the step (0 visible / -1e30), [R, nq S, keys] fp32 HBM:
      local  [.., RING + S]: ring entry visible iff p0 + t - WIN <= pos <= p0 - 1; current block causal.
      global [.., NS + S]:   store row visible iff row < n_d; the current block (causal) only on device 0, so the
                             16-device merge counts it once."""
    n = nq * S
    cb = nl.ndarray((P, S), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.dma_copy(dst=cb, src=consts["cbias"])
    tcol = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.dma_copy(dst=tcol, src=consts["tcol"])
    # device-0 gate of the current block in the global partials: cb0 = cb (d == 0) | -1e30
    dfi = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dfi, src=d_sb)
    dfh = nl.ndarray((1, 1), dtype=f32, buffer=nl.private_hbm, name=tag + "_df")
    nisa.dma_copy(dst=dfh, src=dfi)
    dcol = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.dma_copy(dst=dcol, src=dfh.ap(pattern=[[0, n], [1, 1]], offset=0))
    dz = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_scalar(dst=dz, data=dcol, op0=nl.equal, operand0=0.0)
    off = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_scalar(dst=off, data=dz, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=-NEGM)
    cb0 = nl.ndarray((P, S), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_scalar(dst=cb0, data=cb, op0=nl.multiply, operand0=dz, op1=nl.add, operand1=off)
    lb = nl.ndarray((R, n, RING + S), dtype=f32, buffer=nl.private_hbm, name=tag + "_lb")
    short = NS <= SP_MAX        # beyond: the block loop masks its own blocks (an [n, NS] bias would not fit SBUF)
    gb = nl.ndarray((R, n, NS + S), dtype=f32, buffer=nl.private_hbm, name=tag + "_gb") if short else None
    if short:
        io = nl.ndarray((P, NS), dtype=nl.int32, buffer=nl.sbuf)[:n]
        nisa.iota(io, pattern=[[1, NS]], offset=0, channel_multiplier=0)
        iof = nl.ndarray((P, NS), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_copy(dst=iof, src=io)
    if rpos is None:
        rio = nl.ndarray((P, RING), dtype=nl.int32, buffer=nl.sbuf)[:n]
        nisa.iota(rio, pattern=[[1, RING]], offset=0, channel_multiplier=0)
        riof = nl.ndarray((P, RING), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_copy(dst=riof, src=rio)
    for i in range(R):
        p0 = _bcast_col(meta["am"], i, 1, n)
        lo = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=lo, data=tcol, op0=nl.add, operand0=p0, op1=nl.add, operand1=-float(WIN))
        hi = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=hi, data=p0, op0=nl.add, operand0=-1.0)
        pos = nl.ndarray((P, RING), dtype=f32, buffer=nl.sbuf)[:n]
        if rpos is not None:
            nisa.dma_copy(dst=pos, src=rpos.ap(pattern=[[0, n], [1, RING]], offset=i * RING))
        else:
            # derived from p0 alone: ring entry e holds the latest position p < p0 with p % RING == e, i.e.
            # pos = e + RING floor((p0 - 1 - e) / RING) (negative: never written). Entries a rejected draft wrote
            # (positions >= p0) derive to a position RING below theirs, outside every row's window: masked.
            x = nl.ndarray((P, RING), dtype=f32, buffer=nl.sbuf)[:n]
            nisa.tensor_scalar(dst=x, data=riof, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=p0)
            nisa.tensor_scalar(dst=x, data=x, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=1.0 / RING)
            qi = nl.ndarray((P, RING), dtype=nl.int32, buffer=nl.sbuf)[:n]
            nisa.tensor_copy(dst=qi, src=x)                                  # rounds; fixed to floor below
            qf = nl.ndarray((P, RING), dtype=f32, buffer=nl.sbuf)[:n]
            nisa.tensor_copy(dst=qf, src=qi)
            fx = nl.ndarray((P, RING), dtype=f32, buffer=nl.sbuf)[:n]
            nisa.tensor_tensor(dst=fx, data1=qf, data2=x, op=nl.greater)
            nisa.tensor_tensor(dst=qf, data1=qf, data2=fx, op=nl.subtract)
            nisa.scalar_tensor_tensor(dst=pos, data=qf, op0=nl.multiply, operand0=float(RING), op1=nl.add,
                                      operand1=riof)
            neg = nl.ndarray((P, RING), dtype=f32, buffer=nl.sbuf)[:n]       # never written: far below every window
            nisa.tensor_scalar(dst=neg, data=pos, op0=nl.less, operand0=0.0, op1=nl.multiply, operand1=-1.0e9)
            nisa.tensor_tensor(dst=pos, data1=pos, data2=neg, op=nl.add)
        m1 = nl.ndarray((P, RING), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=m1, data=pos, op0=nl.greater_equal, operand0=lo)
        m2 = nl.ndarray((P, RING), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=m2, data=pos, op0=nl.less_equal, operand0=hi)
        bl = nl.ndarray((P, RING + S), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_tensor(dst=bl[:, 0:RING], data1=m1, data2=m2, op=nl.multiply)
        nisa.tensor_scalar(dst=bl[:, 0:RING], data=bl[:, 0:RING], op0=nl.add, operand0=-1.0, op1=nl.multiply,
                           operand1=-NEGM)
        nisa.tensor_copy(dst=bl[:, RING:RING + S], src=cb)
        nisa.dma_copy(dst=lb[i], src=bl)
        if not short:
            continue
        ndc = _bcast_col(meta["am"], i, 0, n)
        bg = nl.ndarray((P, NS + S), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=bg[:, 0:NS], data=iof, op0=nl.less, operand0=ndc, op1=nl.add, operand1=-1.0)
        nisa.tensor_scalar(dst=bg[:, 0:NS], data=bg[:, 0:NS], op0=nl.multiply, operand0=-NEGM)
        nisa.tensor_copy(dst=bg[:, NS:NS + S], src=cb0)
        nisa.dma_copy(dst=gb[i], src=bg)
    return lb, gb


def merge16(recv, R, i, n, d, ND=16):
    """Request i's 16 device partials (recv [ND R n, d + 2] fp32: O | M | L, device-major) -> normalized O [n, d]."""
    t = nl.ndarray((P, ND, d + 2), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.dma_copy(dst=t, src=recv.ap(pattern=[[d + 2, n], [R * n * (d + 2), ND], [1, d + 2]], offset=i * n * (d + 2)))
    Ms = nl.ndarray((P, ND), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_copy(dst=Ms, src=t[:, :, d])
    Mx = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_reduce(dst=Mx, op=nl.maximum, data=Ms, axis=1)
    w = nl.ndarray((P, ND), dtype=f32, buffer=nl.sbuf)[:n]
    if VEXP_MERGE:
        nisa.exponential(dst=w, src=Ms, max_value=Mx)
    else:
        nmx = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.tensor_scalar(dst=nmx, data=Mx, op0=nl.multiply, operand0=-1.0)
        nisa.activation(dst=w, op=nl.exp, data=Ms, bias=nmx)
    wl = nl.ndarray((P, ND), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_tensor(dst=wl, data1=w, data2=t[:, :, d + 1], op=nl.multiply)
    Lt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_reduce(dst=Lt, op=nl.add, data=wl, axis=1)
    acc = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_scalar(dst=acc, data=t[:, 0, 0:d], op0=nl.multiply, operand0=w[:, 0:1])
    for k in range(1, ND):
        a2 = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.scalar_tensor_tensor(dst=a2, data=t[:, k, 0:d], op0=nl.multiply, operand0=w[:, k:k + 1], op1=nl.add,
                                  operand1=acc)
        acc = a2
    rl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.reciprocal(dst=rl, data=Lt)
    o = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=rl)
    return o


def write_rows(attn, o, i, S, n, d):
    """attn[h, S i + t, :] = bf16(o[S h + t]) (o normalized fp32 SBUF [n, d])."""
    nq = attn.shape[0]
    ob = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
    nisa.tensor_copy(dst=ob, src=o[:, 0:d])
    for h in range(nq):
        nisa.dma_copy(dst=attn[h, i * S:(i + 1) * S, :], src=ob[h * S:(h + 1) * S, :])


def _dyn(dst, src_ap, engine=None):
    """Run-time-offset DMA on hardware DGE, out-of-bounds skipped (dst pre-zeroed by the caller)."""
    nisa.dma_copy(dst=dst, src=src_ap, dge_mode=nisa.dge_mode.hwdge, engine=engine or nisa.engine.sync,
                  oob_mode=nisa.oob_mode.skip)


# local layers: the request-independent part of local_dp (slot lookup, bias rows, the ring's K^T and V) issued at the
# layer start (decode/layer.py, before the QKV projection) and the ring append moved after the attention: the reads no
# longer wait for this layer's QKV (the append wrote the same tensor first) nor queue behind the q loads. The appended
# rows (positions p0 .. p0 + S - 1, ring index p % RING) are never in a row's window (<= p0 - 1), so the reads see
# the same visible keys: bit-identical, but OFF: the local span shrank in the trace, yet the R 8 step got slower
# (row probe 32.3 -> 33.1 ms with it, NS 2048; the early ring reads compete with the QKV-phase DMAs). ERGO_LOC_PREFETCH=1
LOC_PREFETCH = _os.environ.get("ERGO_LOC_PREFETCH", "0") == "1"


def local_prefetch(st, meta, R, S, nq, d, tag, ND=16):
    """Per ring slot s of this device: the owning batch row ii (or R), its ring slot rs (s or the scratch), first row
    ro = S ii, ring rows ri of its S new tokens, the bias rows [n, RING + S] (SBUF) and the ring's K^T [d, RING] / V
    [128, RING / 128, d] (SBUF). Depends on the step metadata and the pools only."""
    n = nq * S
    NRS = st["k"].shape[0] - 1
    NK = RING + S
    i32 = nl.int32
    out = []
    for s_ in range(NRS):
        oi = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=oi, data=meta["d_sb"], op0=nl.add, operand0=s_ * ND)
        ii = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        _dyn(ii, meta["own"].ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=oi, indirect_dim=0))
        act = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=act, src=ii)
        nisa.tensor_scalar(dst=act, data=act, op0=nl.less, operand0=float(R))
        rsf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rsf, data=act, op0=nl.multiply, operand0=float(s_ - NRS), op1=nl.add,
                           operand1=float(NRS))
        rs = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=rs, src=rsf)
        ro = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ro, data=ii, op0=nl.multiply, operand0=S)
        bt = nl.ndarray((P, NK), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.memset(bt, 0.0)
        _dyn(bt, meta["lbias"].ap(pattern=[[NK, n], [1, NK]], offset=0, scalar_offset=ii, indirect_dim=0),
             nisa.engine.scalar)
        kTp = kT_dma_dyn(st["k"], rs, RING, d)
        vt = kv_tiles_dyn(st["v"], rs, RING, d, 1)
        ri = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:S]
        nisa.memset(ri, 0)
        _dyn(ri, meta["ridx"].ap(pattern=[[1, S], [1, 1]], offset=0, scalar_offset=ro, indirect_dim=0))
        rsh = nl.ndarray((1, 1), dtype=f32, buffer=nl.private_hbm, name=f"{tag}_rs{s_}")
        nisa.tensor_scalar(dst=rsf, data=rsf, op0=nl.multiply, operand0=float(RING))
        nisa.dma_copy(dst=rsh, src=rsf)
        rbase = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:S]
        nisa.dma_copy(dst=rbase, src=rsh.ap(pattern=[[0, S], [1, 1]], offset=0))
        rif = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:S]
        nisa.tensor_copy(dst=rif, src=ri)
        nisa.tensor_tensor(dst=rif, data1=rif, data2=rbase, op=nl.add)          # ring row rs RING + p % RING
        nisa.tensor_copy(dst=ri, src=rif)
        out.append(dict(ro=ro, ri=ri, bt=bt, kTp=kTp, vt=vt))
    lidx = None
    if DIRECT and LOC_OUT_GATHER and R > 2:
        lidx = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:R]
        nisa.dma_copy(dst=lidx, src=meta["lsrc"][0:R, :])
    return dict(slots=out, lidx=lidx)


def _local_dp_pre(q, kb, vb, attn, R, S, st, meta, head, scale, tag, pre, ND=16):
    """local_dp with the prefetched slot state (local_prefetch): q / current K, V loads, the single pass, the
    all-gather, then the ring appends (off the chain) and the output placement."""
    nq, Be, d = q.shape
    n = nq * S
    NRS = st["k"].shape[0] - 1
    send = nl.ndarray((NRS * n, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_lsend")
    kb2 = kb.reshape((Be, d))
    vb2 = vb.reshape((Be, d))
    kr2 = st["k"].reshape(((NRS + 1) * RING, d))
    vr2 = st["v"].reshape(((NRS + 1) * RING, d))
    cur = []
    for s_, sl in enumerate(pre["slots"]):
        ro = sl["ro"]
        qs = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
        nisa.memset(qs, 0.0)
        if LOC_Q1 and S == 1:
            _dyn(qs, q.ap(pattern=[[Be * d, nq], [1, d]], offset=0, scalar_offset=ro, indirect_dim=1))
        else:
            for h in range(nq):
                _dyn(qs[h * S:(h + 1) * S], q[h].ap(pattern=[[d, S], [1, d]], offset=0, scalar_offset=ro,
                                                    indirect_dim=0))
        kc = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
        vc = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
        nisa.memset(kc, 0.0)
        nisa.memset(vc, 0.0)
        _dyn(kc, kb2.ap(pattern=[[d, S], [1, d]], offset=0, scalar_offset=ro, indirect_dim=0), nisa.engine.scalar)
        _dyn(vc, vb2.ap(pattern=[[d, S], [1, d]], offset=0, scalar_offset=ro, indirect_dim=0), nisa.engine.scalar)
        cur.append((kc, vc))
        tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[:, 0:n], data=qs)
        qT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qT[:, 0:n], src=tp[:, 0:n])
        ob = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
        if TOUT:
            single_pass(qT[:, 0:n], n, None, RING // P, kc, sl["vt"], vc, S, None, scale, d, True, kT_pre=sl["kTp"],
                        out_bf16=ob, bias_sb=sl["bt"])
        else:
            o, _, _ = single_pass(qT[:, 0:n], n, None, RING // P, kc, sl["vt"], vc, S, None, scale, d, True,
                                  kT_pre=sl["kTp"], bias_sb=sl["bt"])
            nisa.tensor_copy(dst=ob, src=o[:, 0:d])
        nisa.dma_copy(dst=send[s_ * n:(s_ + 1) * n, :], src=ob)
    recv = nl.ndarray((ND * NRS * n, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_lrecv")
    ncc.all_gather(dsts=[_u8(recv)], srcs=[_u8(send)], replica_group=head, collective_dim=0)
    # the S new rows into the ring, after the reads (never visible this step: pos <= p0 - 1)
    for s_, sl in enumerate(pre["slots"]):
        kc, vc = cur[s_]
        for src2d, src in ((kr2, kc), (vr2, vc)):
            nisa.dma_copy(dst=src2d.ap(pattern=[[d, S], [1, d]], offset=0, vector_offset=sl["ri"], indirect_dim=0),
                          src=src)
    rv3 = recv.reshape((ND * NRS, n, d))
    Bp = attn.shape[1]
    if pre["lidx"] is not None:
        og = nl.ndarray((P, nq, S * d), dtype=bf16, buffer=nl.sbuf)[:R]
        nisa.dma_copy(dst=og, src=rv3.ap(pattern=[[n * d, R], [S * d, nq], [1, S * d]], offset=0,
                                         vector_offset=pre["lidx"], indirect_dim=0))
        nisa.dma_copy(dst=attn.ap(pattern=[[S * d, R], [Bp * d, nq], [1, S * d]], offset=0), src=og)
        return
    for i in range(R):
        li = load_i32(meta["lsrc"], i)
        if DIRECT:
            _dyn(attn.ap(pattern=[[Bp * d, nq], [d, S], [1, d]], offset=i * S * d),
                 rv3.ap(pattern=[[S * d, nq], [d, S], [1, d]], offset=0, scalar_offset=li, indirect_dim=0))
            continue
        t = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
        _dyn(t, rv3.ap(pattern=[[d, n], [1, d]], offset=0, scalar_offset=li, indirect_dim=0))
        for h in range(nq):
            nisa.dma_copy(dst=attn[h, i * S:(i + 1) * S, :], src=t[h * S:(h + 1) * S, :])


def local_dp(q, kb, vb, attn, R, S, st, meta, head, scale, tag, ND=16, pre=None):
    """Local (window) attention, request-parallel over the devices: cache slot g's ring lives on device g % 16, ring
    slot g // 16 (st k / v [NRS + 1, RING, d], the last the scratch of inactive entries); device d computes the batch
    rows that own its slots (meta own [16 NRS, 1]: the row of cache slot g, or R), and a head-group all-gather of the
    [NRS, nq S, d] outputs rebuilds attn [nq, Bp, d] for every row (meta lsrc [R, 1]: row i's output block). Every
    device computing every request cost ~12 us per request per layer (~217 us at R = 18, hardware)."""
    if pre is not None:
        return _local_dp_pre(q, kb, vb, attn, R, S, st, meta, head, scale, tag, pre, ND)
    nq, Be, d = q.shape
    n = nq * S
    NRS = st["k"].shape[0] - 1          # ring slots per device; the last is the scratch of inactive entries
    i32 = nl.int32
    send = nl.ndarray((NRS * n, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_lsend")
    kb2 = kb.reshape((Be, d))
    vb2 = vb.reshape((Be, d))
    NK = RING + S
    kr2 = st["k"].reshape(((NRS + 1) * RING, d))
    vr2 = st["v"].reshape(((NRS + 1) * RING, d))
    gat = DIRECT and LOC_OUT_GATHER and R > 2
    if gat:     # the output blocks of the batch rows (host table lsrc), loaded off the chain
        lidx = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:R]
        nisa.dma_copy(dst=lidx, src=meta["lsrc"][0:R, :])
    for s_ in range(NRS):
        # the batch row (request index) whose cache slot is d + 16 s (its ring: this device, ring slot s), or R
        oi = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=oi, data=meta["d_sb"], op0=nl.add, operand0=s_ * ND)               # own[] is by cache slot g = d + 16 s
        ii = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        _dyn(ii, meta["own"].ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=oi, indirect_dim=0))
        act = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)            # 1 when a request of this batch owns it
        nisa.tensor_copy(dst=act, src=ii)
        nisa.tensor_scalar(dst=act, data=act, op0=nl.less, operand0=float(R))
        rsf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)             # ring slot: s, or the scratch NRS
        nisa.tensor_scalar(dst=rsf, data=act, op0=nl.multiply, operand0=float(s_ - NRS), op1=nl.add,
                           operand1=float(NRS))
        rs = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=rs, src=rsf)
        ro = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)        # its first row S i
        nisa.tensor_scalar(dst=ro, data=ii, op0=nl.multiply, operand0=S)
        ri = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:S]
        nisa.memset(ri, 0)
        _dyn(ri, meta["ridx"].ap(pattern=[[1, S], [1, 1]], offset=0, scalar_offset=ro, indirect_dim=0))
        rsh = nl.ndarray((1, 1), dtype=f32, buffer=nl.private_hbm, name=f"{tag}_rs{s_}")
        nisa.tensor_scalar(dst=rsf, data=rsf, op0=nl.multiply, operand0=float(RING))
        nisa.dma_copy(dst=rsh, src=rsf)
        rbase = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:S]
        nisa.dma_copy(dst=rbase, src=rsh.ap(pattern=[[0, S], [1, 1]], offset=0))
        rif = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:S]
        nisa.tensor_copy(dst=rif, src=ri)
        nisa.tensor_tensor(dst=rif, data1=rif, data2=rbase, op=nl.add)          # ring row rs RING + p % RING
        nisa.tensor_copy(dst=ri, src=rif)
        kc = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
        vc = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
        nisa.memset(kc, 0.0)
        nisa.memset(vc, 0.0)
        _dyn(kc, kb2.ap(pattern=[[d, S], [1, d]], offset=0, scalar_offset=ro, indirect_dim=0))
        _dyn(vc, vb2.ap(pattern=[[d, S], [1, d]], offset=0, scalar_offset=ro, indirect_dim=0))
        # append the S new rows to the ring (reads below never see them: pos <= p0 - 1)
        for src2d, src in ((kr2, kc), (vr2, vc)):
            nisa.dma_copy(dst=src2d.ap(pattern=[[d, S], [1, d]], offset=0, vector_offset=ri, indirect_dim=0),
                          src=src)
        qs = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
        nisa.memset(qs, 0.0)
        if LOC_Q1 and S == 1:       # score row h = q[h, ro]: one DMA over the heads
            _dyn(qs, q.ap(pattern=[[Be * d, nq], [1, d]], offset=0, scalar_offset=ro, indirect_dim=1))
        else:
            for h in range(nq):
                _dyn(qs[h * S:(h + 1) * S], q[h].ap(pattern=[[d, S], [1, d]], offset=0, scalar_offset=ro,
                                                    indirect_dim=0))
        tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[:, 0:n], data=qs)
        qT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qT[:, 0:n], src=tp[:, 0:n])
        bh = nl.ndarray((n, NK), dtype=f32, buffer=nl.private_hbm, name=f"{tag}_lb{s_}")
        bt = nl.ndarray((P, NK), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.memset(bt, 0.0)
        _dyn(bt, meta["lbias"].ap(pattern=[[NK, n], [1, NK]], offset=0, scalar_offset=ii, indirect_dim=0))
        nisa.dma_copy(dst=bh, src=bt)
        kTp = kT_dma_dyn(st["k"], rs, RING, d)
        vt = kv_tiles_dyn(st["v"], rs, RING, d, 1)
        ob = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
        if TOUT:
            single_pass(qT[:, 0:n], n, None, RING // P, kc, vt, vc, S, bh, scale, d, True, kT_pre=kTp, out_bf16=ob)
        else:
            o, _, _ = single_pass(qT[:, 0:n], n, None, RING // P, kc, vt, vc, S, bh, scale, d, True, kT_pre=kTp)
            nisa.tensor_copy(dst=ob, src=o[:, 0:d])
        nisa.dma_copy(dst=send[s_ * n:(s_ + 1) * n, :], src=ob)
    recv = nl.ndarray((ND * NRS * n, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_lrecv")
    ncc.all_gather(dsts=[_u8(recv)], srcs=[_u8(send)], replica_group=head, collective_dim=0)
    rv3 = recv.reshape((ND * NRS, n, d))
    Bp = attn.shape[1]
    if gat:     # block lsrc[i] -> SBUF row i (one gather), then attn[h, S i + t] = row i's (h, t) (one store)
        og = nl.ndarray((P, nq, S * d), dtype=bf16, buffer=nl.sbuf)[:R]
        nisa.dma_copy(dst=og, src=rv3.ap(pattern=[[n * d, R], [S * d, nq], [1, S * d]], offset=0,
                                         vector_offset=lidx, indirect_dim=0))
        if ATT_SB and S == 1 and R % 2 == 0:
            return og       # the o_proj's [rows, nq, d] operand as it is (decode/proj.py oproj_split a_sb)
        nisa.dma_copy(dst=attn.ap(pattern=[[S * d, R], [Bp * d, nq], [1, S * d]], offset=0), src=og)
        return
    for i in range(R):
        # request i's output block: device g % 16, ring slot g // 16 of its cache slot g (host table lsrc)
        li = load_i32(meta["lsrc"], i)
        if DIRECT:      # block row S h + t -> attn[h, S i + t]: one HBM -> HBM DMA
            _dyn(attn.ap(pattern=[[Bp * d, nq], [d, S], [1, d]], offset=i * S * d),
                 rv3.ap(pattern=[[S * d, nq], [d, S], [1, d]], offset=0, scalar_offset=li, indirect_dim=0))
            continue
        t = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
        _dyn(t, rv3.ap(pattern=[[d, n], [1, d]], offset=0, scalar_offset=li, indirect_dim=0))
        for h in range(nq):
            nisa.dma_copy(dst=attn[h, i * S:(i + 1) * S, :], src=t[h * S:(h + 1) * S, :])


def decode_attention(q, kb, vb, attn, is_global, R, S, st, meta, consts, head, tag, pre=None):
    """q [nq, Bp, d] bf16, kb / vb [1, Bp, d] bf16 token-major (post norm / RoPE), attn [nq, Bp, d] bf16 (out).

    st: global {"k", "v": [R, NBS, KB, d]} (NBS = NS / KB + 1: the last block holds the sink row NS)
        local {"k", "v": [R, RING, d], "rpos": [R, RING] fp32}
    meta: {"am": [R, 8] fp32 per-request (col 0 n_d of this rank's device, col 1 p0),
           "kdst": [Bp, 1] int32 global store row per new token (NS = sink), "ridx": [Bp, 1] int32 ring index}
    consts: {"tcol": [nq S, 1] fp32 t of score row S h + t, "cbias": [nq S, S] fp32 causal 0 / -1e30}
    head: the head-group ReplicaGroup (one rank per device, same j)."""
    nq, Bp, d = q.shape
    n = nq * S
    B = R * S
    cbias = nl.ndarray((P, S), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.dma_copy(dst=cbias, src=consts["cbias"])
    tcol = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
    nisa.dma_copy(dst=tcol, src=consts["tcol"])
    # ---- append the S new K / V rows of every request (read never sees them: n_d / pos <= p0 - 1) ----
    if is_global:
        # kdst: each new row's absolute row in the [NSLOT NBS 512, d] stack (its slot's row on the owner device,
        # the slot's sink row elsewhere)
        nrow = 1
        for x_ in st["k"].shape[:-1]:
            nrow *= x_
        ki = load_idx(meta["kdst"], B)
        for nm, src in (("k", kb), ("v", vb)):
            scatter_rows(st[nm].reshape((nrow, d)), src[0, 0:B, :], ki, B)
    scale = float(d) ** -0.5
    paged = is_global and "ptab" in meta      # stores [NPAGE, 1024, d], request pages from meta ptab [R MAXC, 1]
    NS = (meta["NS"] if paged else store_ns(st["k"])) if is_global else 0
    if "lbias" in meta:
        # single pass per request over the ring / the device's store share + the current block
        if not is_global:
            return local_dp(q, kb, vb, attn, R, S, st, meta, head, scale, tag, pre=pre)
        qT_all = q_all_T(q, d)
        send = nl.ndarray((R * n, d + 2), dtype=f32, buffer=nl.private_hbm, name=f"{tag}_gsend")
        if NS > SP_MAX:
            # long contexts: the device's store share by the block loop + the current block, the latter only on
            # device 0 (gated), so the 16-way merge counts it once
            cb = nl.ndarray((P, S), dtype=f32, buffer=nl.sbuf)[:n]
            nisa.dma_copy(dst=cb, src=consts["cbias"])
            dfi = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=dfi, src=meta["d_sb"])
            dfh = nl.ndarray((1, 1), dtype=f32, buffer=nl.private_hbm, name=f"{tag}_df")
            nisa.dma_copy(dst=dfh, src=dfi)
            dz = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
            nisa.dma_copy(dst=dz, src=dfh.ap(pattern=[[0, n], [1, 1]], offset=0))
            nisa.tensor_scalar(dst=dz, data=dz, op0=nl.equal, operand0=0.0)
            moff = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
            nisa.tensor_scalar(dst=moff, data=dz, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=-NEGM)
            NSL_, NBS_, KB_ = st["k"].shape[0], st["k"].shape[1], st["k"].shape[2]

            def long_partial(i):
                qT = q_req(qT_all, i, S)
                qT_hbm = nl.ndarray((d, n), dtype=bf16, buffer=nl.private_hbm, name=f"{tag}_lqT{i}")
                nisa.dma_copy(dst=qT_hbm, src=qT)
                if paged:                                 # one page (1024 rows) per iteration, looked up
                    part = global_partial2(qT_hbm, n, st["k"], st["v"], _bcast_col(meta["am"], i, 0, n), d,
                                           f"{tag}_gp{i}", ptab=meta["ptab"], prow=i * meta["MAXC"])
                else:
                    lb_ = 2048 if NS % 2048 == 0 else LB     # bigger blocks halve the loop overhead
                    rps = NBS_ * KB_                          # rows per slot (NS + SINK_ROWS: whole blocks)
                    kv_k = st["k"].reshape((NSL_ * rps // lb_, lb_, d))
                    kv_v = st["v"].reshape((NSL_ * rps // lb_, lb_, d))
                    gb0 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # the slot's first block
                    nisa.tensor_scalar(dst=gb0, data=load_i32(meta["gslot"], i), op0=nl.multiply,
                                       operand0=rps // lb_)
                    part = global_partial2(qT_hbm, n, kv_k, kv_v, _bcast_col(meta["am"], i, 0, n), d,
                                           f"{tag}_gp{i}", base=gb0)
                Oc, Mc, Lc = current_block(qT, n, kb, vb, i, S, cb, scale, d)
                Og = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)[:n]
                nisa.tensor_scalar(dst=Og[:, 0:d], data=Oc[:, 0:d], op0=nl.multiply, operand0=dz)
                Lg = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
                nisa.tensor_tensor(dst=Lg, data1=Lc, data2=dz, op=nl.multiply)
                Mg = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:n]
                nisa.scalar_tensor_tensor(dst=Mg, data=Mc, op0=nl.multiply, operand0=dz, op1=nl.add, operand1=moff)
                return _merge(part, (Og, Mg, Lg), n, d)
        ND = 16
        RPD = (R + ND - 1) // ND
        a2a_s = nl.ndarray((ND * RPD * n, d + 2), dtype=f32, buffer=nl.private_hbm, name=f"{tag}_a2s")
        if DIRECT:      # the empty partials first (no request: max -1e30, sum 0), off the chain
            for k in range(ND):
                for s_ in range(RPD):
                    if k + ND * s_ >= R:
                        r0 = (k * RPD + s_) * n
                        t = nl.ndarray((P, d + 2), dtype=f32, buffer=nl.sbuf)[:n]
                        nisa.memset(t, 0.0)
                        nisa.memset(t[:, d:d + 1], NEGM)
                        nisa.dma_copy(dst=a2a_s[r0:r0 + n, :], src=t)
        if not paged:
            st_k3 = st["k"].reshape((st["k"].shape[0], st["k"].shape[1] * st["k"].shape[2], d))
            st_v3 = st["v"].reshape((st["v"].shape[0], st["v"].shape[1] * st["v"].shape[2], d))
        lgrp = LGROUP if (LGROUP > 1 and S == 1 and NS > SP_MAX and DIRECT and n <= GW) else 1
        lsub = 2 if (lgrp > 1 and _lg_on(_LG_PACK2, R) and 2 * n <= GW) else 1
        lgrp *= lsub
        if lgrp > 1:
            lb_ = st["k"].shape[1] if paged else (2048 if NS % 2048 == 0 else LB)
            if paged:
                kv_k, kv_v = st["k"], st["v"]
            else:
                rps = NBS_ * KB_
                kv_k = st["k"].reshape((NSL_ * rps // lb_, lb_, d))
                kv_v = st["v"].reshape((NSL_ * rps // lb_, lb_, d))
            for i0 in range(0, R, lgrp):
                ids = list(range(i0, min(R, i0 + lgrp)))
                qTs, kcs, vcs, bases = [], [], [], []
                for i in ids:
                    qTs.append(q_req(qT_all, i, S))
                    kc = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
                    nisa.dma_copy(dst=kc, src=kb[0, i * S:(i + 1) * S, :])
                    vc = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
                    nisa.dma_copy(dst=vc, src=vb[0, i * S:(i + 1) * S, :])
                    kcs.append(kc)
                    vcs.append(vc)
                    if not paged:
                        gb0 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=gb0, data=load_i32(meta["gslot"], i), op0=nl.multiply,
                                           operand0=(NBS_ * KB_) // lb_)
                        bases.append(gb0)
                # a group of one request keeps its own band (sub 2 with a lone request: neuronx-cc walrus aborts,
                # "isa<> used on a null pointer", R 1 at 1M)
                gsub = lsub if len(ids) > 1 else 1
                nb_ = (len(ids) + gsub - 1) // gsub
                t = nl.ndarray((P, d + 2), dtype=f32, buffer=nl.sbuf)[:GW * (nb_ - 1) + n * gsub]
                global_long_group(qTs, n, kv_k, kv_v, ids, meta, kcs, vcs, consts["cbias"], dfh, S, d, scale, t,
                                  bases=None if paged else bases, ptab=meta["ptab"] if paged else None,
                                  maxc=meta["MAXC"] if paged else 0, sub=gsub,
                                  pipe=_lg_on(_LG_PIPE, R) and (paged or (NS // lb_) % 2 == 0))   # fetches past the end in bounds
                for r, i in enumerate(ids):
                    r0 = ((i % ND) * RPD + i // ND) * n
                    q0 = GW * (r // gsub) + n * (r % gsub)
                    nisa.dma_copy(dst=a2a_s[r0:r0 + n, :], src=t[q0:q0 + n, :])
        grp = GROUP if (GROUP > 1 and S == 1 and NS <= SP_MAX and DIRECT and n <= GW) else 1
        if grp > 1:
            for i0 in range(0, R, grp):
                ids = list(range(i0, min(R, i0 + grp)))
                qTs, kTs, kcs, vts, vcs, bs = [], [], [], [], [], []
                for i in ids:
                    if paged:
                        pids = [load_i32(meta["ptab"], i * meta["MAXC"] + c) for c in range(NS // st["k"].shape[1])]
                        kp = kT_dma_pages(st["k"], pids, d)
                        kT_ = nl.ndarray((P, NS), dtype=bf16, buffer=nl.sbuf)
                        w_ = kp[0].shape[1]
                        for c, t_ in enumerate(kp):
                            nisa.tensor_copy(dst=kT_[:, c * w_:(c + 1) * w_], src=t_)
                        vt = kv_tiles_pages(st["v"], pids, d, 1)
                    else:
                        gsl = load_i32(meta["gslot"], i)
                        kT_ = kT_dma_dyn(st_k3, gsl, NS, d)
                        vt = kv_tiles_dyn(st_v3, gsl, NS, d, 1)
                    kc = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
                    nisa.dma_copy(dst=kc, src=kb[0, i * S:(i + 1) * S, :])
                    vc = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
                    nisa.dma_copy(dst=vc, src=vb[0, i * S:(i + 1) * S, :])
                    qTs.append(q_req(qT_all, i, S))
                    kTs.append(kT_)
                    kcs.append(kc)
                    vts.append(vt)
                    vcs.append(vc)
                    bs.append(meta["gbias"][i])
                t = nl.ndarray((P, d + 2), dtype=f32, buffer=nl.sbuf)[:GW * (len(ids) - 1) + n]
                single_pass_group(qTs, n, kTs, NS // P, kcs, vts, vcs, S, bs, scale, d, t)
                for r, i in enumerate(ids):
                    r0 = ((i % ND) * RPD + i // ND) * n
                    nisa.dma_copy(dst=a2a_s[r0:r0 + n, :], src=t[GW * r:GW * r + n, :])
        for i in (range(R) if grp == 1 and lgrp == 1 else []):
            kt = None
            if NS > SP_MAX:
                kTp = vt = None
            elif paged:                 # the request's NS / 1024 pages, ids from its page-table row
                pids = [load_i32(meta["ptab"], i * meta["MAXC"] + c) for c in range(NS // st["k"].shape[1])]
                kTp = kT_dma_pages(st["k"], pids, d)
                vt = kv_tiles_pages(st["v"], pids, d, 1)
            else:
                gsl = load_i32(meta["gslot"], i)
                kTp = kT_dma_dyn(st_k3, gsl, NS, d)
                vt = kv_tiles_dyn(st_v3, gsl, NS, d, 1)
            kc = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
            nisa.dma_copy(dst=kc, src=kb[0, i * S:(i + 1) * S, :])
            vc = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:S]
            nisa.dma_copy(dst=vc, src=vb[0, i * S:(i + 1) * S, :])
            t = nl.ndarray((P, d + 2), dtype=f32, buffer=nl.sbuf)[:n]
            if NS <= SP_MAX and TOUT:
                single_pass(q_req(qT_all, i, S), n, kt, NS // P, kc, vt, vc, S, meta["gbias"][i], scale, d, False,
                            kT_pre=kTp, out=t)
            else:
                o, m, l = single_pass(q_req(qT_all, i, S), n, kt, NS // P, kc, vt, vc, S, meta["gbias"][i], scale,
                                      d, False, kT_pre=kTp) if NS <= SP_MAX else long_partial(i)
                nisa.tensor_copy(dst=t[:, 0:d], src=o[:, 0:d])
                nisa.tensor_copy(dst=t[:, d:d + 1], src=m)
                nisa.tensor_copy(dst=t[:, d + 1:d + 2], src=l)
            if DIRECT:  # request i = k + ND s_ -> all_to_all rows (k RPD + s_) n
                r0 = ((i % ND) * RPD + i // ND) * n
                nisa.dma_copy(dst=a2a_s[r0:r0 + n, :], src=t)
            else:
                nisa.dma_copy(dst=send[i * n:(i + 1) * n, :], src=t)
        # request-parallel merge: request i's 16 partials go to device i % 16 only (all_to_all over the head group),
        # which merges its <= RPD requests; a head-group all-gather of the bf16 outputs rebuilds every request (an
        # all-gather of every partial to every device moved 8.4 MB and merged 18 requests per device at R = 18)
        for k in ([] if DIRECT else range(ND)):
            for s_ in range(RPD):
                i = k + ND * s_
                r0 = (k * RPD + s_) * n
                t = nl.ndarray((P, d + 2), dtype=f32, buffer=nl.sbuf)[:n]
                if i < R:
                    nisa.dma_copy(dst=t, src=send[i * n:(i + 1) * n, :])
                else:              # no such request: a finite empty partial (max -1e30, sum 0)
                    nisa.memset(t, 0.0)
                    nisa.memset(t[:, d:d + 1], NEGM)
                nisa.dma_copy(dst=a2a_s[r0:r0 + n, :], src=t)
        a2a_r = nl.ndarray((ND * RPD * n, d + 2), dtype=f32, buffer=nl.private_hbm, name=f"{tag}_a2r")
        ncc.all_to_all(srcs=[_u8(a2a_s)], dsts=[_u8(a2a_r)], replica_group=head, collective_dim=0)
        ob_s = nl.ndarray((RPD * n, d), dtype=bf16, buffer=nl.private_hbm, name=f"{tag}_gos")
        for s_ in range(RPD):
            o = merge16(a2a_r, RPD, s_, n, d)
            ob = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
            nisa.tensor_copy(dst=ob, src=o[:, 0:d])
            nisa.dma_copy(dst=ob_s[s_ * n:(s_ + 1) * n, :], src=ob)
        ob_r = nl.ndarray((ND * RPD * n, d), dtype=bf16, buffer=nl.private_hbm, name=f"{tag}_gor")
        ncc.all_gather(dsts=[_u8(ob_r)], srcs=[_u8(ob_s)], replica_group=head, collective_dim=0)
        if GATT_SB and S == 1 and RPD == 1 and R % 2 == 0:
            # request i's block is rows i n .. (n = nq): the o_proj's [rows, nq, d] operand in one load (no attn
            # write + reload)
            a_sb = nl.ndarray((P, nq, d), dtype=bf16, buffer=nl.sbuf)[:R]
            nisa.dma_copy(dst=a_sb, src=ob_r[0:R * n, :].reshape((R, nq, d)))
            return a_sb
        for i in range(R):
            r0 = ((i % ND) * RPD + i // ND) * n
            if DIRECT:  # block row S h + t -> attn[h, S i + t]: one HBM -> HBM DMA
                nisa.dma_copy(dst=attn.ap(pattern=[[attn.shape[1] * d, nq], [d, S], [1, d]], offset=i * S * d),
                              src=ob_r.ap(pattern=[[S * d, nq], [d, S], [1, d]], offset=r0 * d))
                continue
            t = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
            nisa.dma_copy(dst=t, src=ob_r[r0:r0 + n, :])
            for h in range(nq):
                nisa.dma_copy(dst=attn[h, i * S:(i + 1) * S, :], src=t[h * S:(h + 1) * S, :])
        return
    if not is_global:
        for i in range(R):
            qT_hbm = nl.ndarray((d, n), dtype=bf16, buffer=nl.private_hbm, name=f"{tag}_qT{i}")
            qT = load_qT(q, i, S, d, qT_hbm)
            p0col = _bcast_col(meta["am"], i, 1, n)
            acc = ring_attention(qT, n, st["k"][i], st["v"][i], st["rpos"][i:i + 1, :], p0col, tcol, kb, vb, i, S,
                                 cbias, d)
            write_out(attn, acc, i, S, n, d)
        return
    # ---- global: per-request partial over this device's share, gathered over the head group ----
    send = nl.ndarray((R * n, d + 2), dtype=f32, buffer=nl.private_hbm, name=f"{tag}_gsend")
    for i in range(R):
        qT_hbm = nl.ndarray((d, n), dtype=bf16, buffer=nl.private_hbm, name=f"{tag}_qT{i}")
        load_qT(q, i, S, d, qT_hbm)
        stp = global_partial(qT_hbm, n, st["k"][i], st["v"][i], lambda i=i: _bcast_col(meta["am"], i, 0, n), d,
                             f"{tag}_g{i}")
        t = nl.ndarray((P, d + 2), dtype=f32, buffer=nl.sbuf)[:n]
        nisa.dma_copy(dst=t, src=stp)
        nisa.dma_copy(dst=send[i * n:(i + 1) * n, :], src=t)
    ND = 16
    recv = nl.ndarray((ND * R * n, d + 2), dtype=f32, buffer=nl.private_hbm, name=f"{tag}_grecv")
    ncc.all_gather(dsts=[_u8(recv)], srcs=[_u8(send)], replica_group=head, collective_dim=0)
    for i in range(R):
        qT = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        # the current block (identical on every device) once, then the 16 device partials
        qs = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)[:n]
        for h in range(nq):
            nisa.dma_copy(dst=qs[h * S:(h + 1) * S, :], src=q[h, i * S:(i + 1) * S, :])
        tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[:, 0:n], data=qs)
        nisa.tensor_copy(dst=qT[:, 0:n], src=tp[:, 0:n])
        acc = current_block(qT, n, kb, vb, i, S, cbias, scale, d)
        for k in range(ND):
            t = nl.ndarray((P, d + 2), dtype=f32, buffer=nl.sbuf)[:n]
            r0 = (k * R + i) * n
            nisa.dma_copy(dst=t, src=recv[r0:r0 + n, :])
            acc = _merge(acc, (t[:, 0:d], t[:, d:d + 1], t[:, d + 1:d + 2]), n, d)
        write_out(attn, acc, i, S, n, d)
