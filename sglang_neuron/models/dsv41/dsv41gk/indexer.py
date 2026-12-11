"""DeepSeek-V4.1 decode indexer (CSA2 index-source layers): score -> local top-k -> lane merge.

The slot's 8 lanes (4 ranks x 2 programs) split the compressed key cache into interleaved tiles of W keys (tile j
-> lane j % 8) and score only the tiles below the slot's actual length (runtime loop, see idx_select), for all 8
rows and all 32 heads (inference/model.py Indexer.forward):

    q   = fp4_ue8m0(rope(wq_b(act_quant(qr))))                   [8, 32, 128]
    w   = weights_proj(x) * 128^-0.5 * 32^-0.5                     [8, 32]   (bf16; the fold is 2^-6, exact)
    s   = sum_h w[t, h] * relu(q[t, h] . k[key])                    token-major, masked: key >= len_t -> -BIG
          (+ the candidate-block mask on layers that use layer 20's candidates)
    top = top-512(s)  -- kaena stage 1 per lane, all-gather over the lanes, kaena stage 2 merge

Layer 20 (candidate source) also emits blk[t, b] = max(s[t, 8b : 8b + 8]) with the block holding key len_t - 1
pinned to +BIG, selects the global top-2048 blocks the same way and scatters them into a per-lane additive block
mask (0 selected, -BIG not) that layers 24..36 add to their scores. Ranking is on bf16 (nisa.topk), as in GLM.
"""

import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc
from nki.collectives import ReplicaGroup

from dsv41gk.nk import indexer_topk_merge

from . import fq
from . import idx_exact

P_MAX = 128
ROWS = 8
QL = 1280
IDX_H = 32
IDX_D = 128
RD = 64
TOPK = 512
CAND_BLOCKS = 2048
CAND_BS = 8
BIG = 1.0e30
CHUNK = 512
LANES = 8
_DMA = {"dge_mode": nisa.dge_mode.none}
_DYN = {}  # DMAs inside runtime loops / branches (a precomputed-descriptor DMA there fails to compile)
_HW = {"dge_mode": nisa.dge_mode.hwdge}  # runtime-offset reads of kernel inputs inside runtime loops
# shared-HBM names must be the same in both programs' traces: hy4 unique_name (reset at each kernel trace by
# reset_trace_names); a module counter of our own gave the two programs different buffers
from dsv41gk.nk import reset_trace_names, unique_name as _uname  # noqa: E402


_PIPE_CAND = 22
SNAKE_PARTITIONS = 16
TOPK_SEL_MAX = 32768  # keys of one nisa.topk select (kaena TOPK_SELECT_MAX_KEYS)
# long context: lane tile of the ratio-1 index caches (ratio 2: half), keys; = the static GK's per-lane range at a
# 16K capacity, so short contexts select exactly as before
LAST_BLOCK_SEL = [None]
IDX_TILE = int(__import__("os").environ.get("DSV41_IDX_TILE", "2048"))
# DSV41_INDEXER_RERANK=1: exact FP32 selection (lowest-position ties), the rule agreed with the prefill:
# FP32 relu x FP32 head weights (PE FP32), the BF16 stage-1 ranks the TRUNCATED high halves of the FP32 scores (their
# low halves go to a uint16 lane buffer), the lanes' candidates carry their exact FP32 scores, and idx_exact picks
# the exact top-k of the union (radix search, ties to the lowest position); merge = a top-k of the 0/1 selection.
RERANK = __import__("os").environ.get("DSV41_INDEXER_RERANK", "0") == "1"
LANE_ONLY = [False]  # test hook: idx_select returns the lane's stage-1 candidates (no collectives)
# layer 20's candidate-mask writes (the -BIG fill + the zero scatters) -> one fence instruction with explicit runtime
# dependencies on all of them; every candidate user's in-loop mask read depends on it (DSV41_MASK_FENCE=1; default off until gated).
# Without it the users' runtime-offset HWDGE reads were NOT ordered after the writer's indirect scatter at 1M (seen as
# NRT 1006 / garbage selections at layer 24, nondeterministic: a race; the first call read uninitialized memory).
GATHER_CHECK = __import__("os").environ.get("DSV41_IDX_GATHER_CHECK", "1") == "1"  # detector (_check_positions)
LAST_BAD = []  # trace-time handles: per lane gather [1, 1] fp32 = positions neither -1 nor in range (this program)
_GFENCE = __import__("os").environ.get("DSV41_IDX_GFENCE", "0") == "1"
GATHER_HBM = __import__("os").environ.get("DSV41_IDX_GATHER_HBM", "1") == "1"  # lane gather in HBM (default)
_AG_DBG = __import__("os").environ.get("DSV41_IDX_AG_DBG", "")  # debug / fix arms of the lane gather (sent | dep)
LAST_DBG = []  # debug (DSV41_IDX_DBG_L2): each idx_select's lane / gathered candidates and merge output
_KP_OFF = int(__import__("os").environ.get("DSV41_IDX_DBG_KPOFF", "0"))  # debug: keypos iota offset (exact shift)
MASK_FENCE = __import__("os").environ.get("DSV41_MASK_FENCE", "0") == "1"  # default OFF until gated
LAST_MASK_FENCE = [None]
# FP8 index keys (DSV41_KV_FP8 contains "idx"; default OFF): the cache is uint8 [Nc / 32, REC]:
# per 32-key block, 128 x 32 e4m3 codes pre-transposed ([d][key]: a plain DMA gives the score loop its [d, keys]
# tile; dma_transpose moves only 2-byte dtypes), then the 32 keys' fp32 pow2 row scales. Lossless against the bf16
# keys (the keys are the checkpoint's MXFP4 fake-quant; tests/kvfp8_ref.py): codes x scale = the bf16 key, and the
# scale is applied to the head-summed score (relu and a power of two commute with every fp32 rounding), so the
# scores are bitwise the bf16 path's.
IDXK_FP8 = "idx" in __import__("os").environ.get("DSV41_KV_FP8", "")
# DSV41_KV_FP8_IDX_CONST=k (candidate contract amendment): every key of the cache is stored against the ONE
# scale 2^k (real caches: row max in [0.75, 4], exact at 2^-5 for 100 % of 2.5M rows at 1M), so the score loop reads
# no scales: 2^k is folded into the head weights (pow2: exact) and the per-key multiply disappears
IDXK_CONST = __import__("os").environ.get("DSV41_KV_FP8_IDX_CONST", "")
# TIMING ONLY (wrong outputs): DSV41_IDX_ABL=comma list of score-loop parts to drop - kdma (key reads), mm (both
# matmuls + relu), relu, mask (mask / candidate ops), write (score snake writes)
# DSV41_KV_FP8_PAIR=1 (race diagnosis / candidate layout): the idx record's codes as KEY PAIRS [KB/2][128 d][2]
# so the score loop reads them with the bf16 path's dma_transpose of 2-byte elements (a pair = one uint16), instead of
# the plain runtime-offset dma_copy whose FP8 results were nondeterministic
_FP8_PAIR = __import__("os").environ.get("DSV41_KV_FP8_PAIR", "1") == "1"  # default (the plain read raced)
# profile-driven score-loop restructure (PROFILE P1): DSV41_IDX_NR = raw / relu ring depth (2 today: the next q.k
# waited on the previous relu freeing its PSUM tile), DSV41_IDX_FUSE=1: the mask add writes the bf16 snake tile
# directly (no separate CAST; the block max reads the bf16 scores: max and pow2-free round commute)
_SC_ENG = __import__("os").environ.get("DSV41_KV_FP8_SCALE_ENG", "")  # the per-key scale multiply engine (gpsimd / scalar; default Vector)
_NR = int(__import__("os").environ.get("DSV41_IDX_NR", "2"))
# DSV41_IDX_STR = head-sum PSUM (st) ring depth (in-situ profile: PE head-sum waited 2.1 ms a step on Vector
# freeing the 2 st tiles); independent of the raw / relu ring (NR)
_CASTF = __import__("os").environ.get("DSV41_CAST_FOLD", "0") == "1"  # r2: fold casts into producers
_STR = int(__import__("os").environ.get("DSV41_IDX_STR", "2"))
_CMR = int(__import__("os").environ.get("DSV41_IDX_CMR", "2"))  # cand-mask tile ring depth (DMA waited on Vector WAR)
_FUSE = __import__("os").environ.get("DSV41_IDX_FUSE", "1") == "1"  # default on (1M -2.3 ms a step, token-identical)
_FP8_RAW = __import__("os").environ.get("DSV41_KV_FP8_RAW", "0") == "1"  # diagnosis: explicit key-DMA -> matmul dependency
_ABL = set(x for x in __import__("os").environ.get("DSV41_IDX_ABL", "").split(",") if x)
# keys a block: 32 for the ratio-1 index (one prefill IDX1 page row-group), 16 for ratio 2 (IDX2): KB = REC / 132
def _kb_rec(cache):
    rec = int(cache.shape[1]) * (2 if cache.dtype == nl.bfloat16 else 1)  # a 2-byte-typed cache (DSV41_KV_FP8_PAIR)
    assert rec % (IDX_D + 4) == 0, rec
    return rec // (IDX_D + 4), rec
LAST_FLAGS = []  # trace-time handles: per index layer [128, 1] fp32 = incomplete stage-1 groups of the row (RERANK)


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def idx_query(qr: nl.NkiTensor, wq_b: nl.NkiTensor, cos_q: nl.NkiTensor, sin_q: nl.NkiTensor):
    """qr [8, 1280] bf16 SBUF, wq_b [128, 10, 4096] bf16 HBM (k = c*128 + p), cos/sin [8, 32] fp32 SBUF ->
    q_t [128 (dim), 2 (group), 128 (4 tokens x 32 heads)] bf16 SBUF: the score's stationary per token group."""
    KQ = QL // P_MAX
    xq = fq.fq_fp8_block(qr, 32)
    pst = nl.ndarray((P_MAX, KQ, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KQ):
        nisa.nc_transpose(dst=pst[0:P_MAX, c, 0:ROWS], data=xq[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    xt = _sb((P_MAX, KQ, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=xt, src=pst)
    w = _sb((P_MAX, KQ, IDX_H * IDX_D), nl.bfloat16)
    nisa.dma_copy(dst=w, src=wq_b, **_DMA)
    q = _sb((ROWS, IDX_H * IDX_D), nl.bfloat16)
    for n in range(IDX_H * IDX_D // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KQ):
            nisa.nc_matmul(dst=ps, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c, n * 512:(n + 1) * 512],
                           accumulate=(c > 0))
        nisa.tensor_copy(dst=q[0:ROWS, n * 512:(n + 1) * 512], src=ps)
    q3 = q.reshape((ROWS, IDX_H, IDX_D))
    fq.rope_tail(q3, cos_q, sin_q, RD)
    qf = fq.fq_fp4_block(q, 32, False)
    # feature-major: qt[d, h, t] then regroup to [d, g, (t - 4g) * 32 + h]
    pq = nl.ndarray((P_MAX, IDX_H, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for h in range(IDX_H):
        nisa.nc_transpose(dst=pq[0:P_MAX, h, 0:ROWS], data=qf[0:ROWS, h * IDX_D:(h + 1) * IDX_D])
    q_t = _sb((P_MAX, 2, 4, IDX_H), nl.bfloat16)
    for g in range(2):
        for i in range(4):
            nisa.tensor_copy(dst=q_t[0:P_MAX, g, i, 0:IDX_H], src=pq[0:P_MAX, 0:IDX_H, 4 * g + i])
    return q_t.reshape((P_MAX, 2, 4 * IDX_H))


def head_weights(widx: nl.NkiTensor):
    """widx [8, 32] bf16 SBUF -> [W_0, W_1], W_g [128, 4] bf16: W_g[i*32 + h, i] = w[4g + i, h] / 64, else 0."""
    ws = _sb((ROWS, IDX_H), nl.bfloat16)
    nisa.tensor_scalar(dst=ws, data=widx, op0=nl.multiply, operand0=1.0 / 64.0)
    # stacked[i*32 + h, t] = ws[t, h] for each slot i (one whole-tile transpose per slot, 32-aligned blocks)
    pw = nl.ndarray((P_MAX, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for i in range(4):
        nisa.nc_transpose(dst=pw[i * IDX_H:(i + 1) * IDX_H, 0:ROWS], data=ws[0:ROWS, 0:IDX_H])
    out = []
    for g in range(2):
        blk = _sb((P_MAX, 4), nl.bfloat16)
        nisa.memset(dst=blk, value=0.0)
        for i in range(4):
            t = 4 * g + i
            nisa.tensor_copy(dst=blk[i * IDX_H:(i + 1) * IDX_H, i:i + 1], src=pw[i * IDX_H:(i + 1) * IDX_H, t:t + 1])
        out.append(blk)
    return out


def _gather_lane_candidates(vals: nl.NkiTensor, pos: nl.NkiTensor, k: int, chip_group: ReplicaGroup, slots: int = 1,
                            f32: bool = False, bound: int = 0):
    """Every lane's (vals bf16, pos int32) [8, 16, k/16] HBM -> [8, 8 * k] values / positions HBM (identical on
    every lane). Row t's candidates are ordered (merge partition q, slot, lane, 32 columns): with slots > 1 (one
    top-512 per 32K-key chunk) a merge partition still begins with exactly the static GK's 256 slot-0 candidates
    (lane-major), the other slots follow, so with only slot 0 live (short context) the merge sees the static
    kernel's snake plus dead columns and returns its selection in the same order."""
    prg = nl.program_id(0)
    cols = k // 16
    vwords = cols if f32 else cols // 2
    vdt = nl.float32 if f32 else nl.bfloat16
    slot = vwords + cols
    if GATHER_HBM:  # mitigation: the whole exchange in HBM (no SBUF tile in the program-pair / collective path)
        cv, cp = _gather_lane_candidates_hbm(vals, pos, cols, vwords, vdt, slot, slots, chip_group)
        _check_positions(cp, LANES * cols, bound)
        return cv, cp
    _AG_CALLS[0] += 1
    if _AG_PAD and _AG_CALLS[0] - 1 == _AG_PADCALL and prg == _AG_PADPRG:  # debug: a prg-only dummy tile right before
        pad = _sb((P_MAX, _AG_PAD), nl.int32)  # this gather's loc (falsification of the placement hypothesis)
        nisa.memset(dst=pad, value=0)
        _PADS.append(pad)
    if _AG_DBG == "sym" and slot in _GT:  # tiles allocated once at kernel entry: same address on both programs
        loc, pair, allc = _GT[slot]
    else:
        loc = _sb((P_MAX, slot), nl.int32)
        pair = allc = None
    nisa.dma_copy(dst=loc.view(vdt)[0:P_MAX, 0:cols], src=vals.reshape((P_MAX, cols)))
    nisa.dma_copy(dst=loc[0:P_MAX, vwords:slot], src=pos.reshape((P_MAX, cols)))
    if pair is None:
        pair = _sb((P_MAX, 2, slot), nl.int32)
    if _AG_DBG == "psent":  # debug: a sentinel in the pair (a collective read before the sendrecv landed shows -9)
        nisa.memset(dst=pair.reshape((P_MAX, 2 * slot)), value=-9)
    nisa.tensor_copy(dst=pair[0:P_MAX, prg, 0:slot], src=loc)
    nisa.sendrecv(src=loc, dst=pair[0:P_MAX, 1 - prg, 0:slot], send_to_rank=1 - prg, recv_from_rank=1 - prg,
                  pipe_id=_PIPE_CAND)
    if _AG_DBG == "src":  # fix candidate: the collective reads an ENGINE-written copy of the pair (both halves)
        pair2 = _sb((P_MAX, 2, slot), nl.int32)
        nisa.tensor_copy(dst=pair2.reshape((P_MAX, 2 * slot)), src=pair.reshape((P_MAX, 2 * slot)),
                         engine=nisa.engine.vector)
        pair = pair2
    if allc is None:
        allc = _sb((P_MAX, 4, 2, slot), nl.int32)
    if _AG_DBG == "sent":  # debug: a sentinel in the gather destination (a stale read then shows -7)
        nisa.memset(dst=allc.reshape((P_MAX, 8 * slot)), value=-7)
    ag = ncc.all_gather(srcs=[pair.reshape((P_MAX, 2 * slot))], dsts=[allc.reshape((P_MAX, 8 * slot))],
                        replica_group=chip_group, collective_dim=1)
    if _AG_DBG == "copy":  # fix candidate: an engine copy of the gathered tile (engine reads wait on the collective)
        allc2 = _sb((P_MAX, 4, 2, slot), nl.int32)
        nisa.tensor_copy(dst=allc2.reshape((P_MAX, 8 * slot)), src=allc.reshape((P_MAX, 8 * slot)),
                         engine=nisa.engine.vector)
        allc = allc2
    lanes = allc.reshape((P_MAX, LANES, slot))
    sc = cols // slots
    cv = nl.ndarray((P_MAX, slots, LANES, sc), dtype=vdt, buffer=nl.private_hbm)
    cp = nl.ndarray((P_MAX, slots, LANES, sc), dtype=nl.int32, buffer=nl.private_hbm)
    for j in range(slots):
        r1 = nisa.dma_copy(dst=cv[0:P_MAX, j, 0:LANES, 0:sc],
                           src=lanes.view(vdt)[0:P_MAX, 0:LANES, j * sc:(j + 1) * sc])
        r2 = nisa.dma_copy(dst=cp[0:P_MAX, j, 0:LANES, 0:sc],
                           src=lanes[0:P_MAX, 0:LANES, vwords + j * sc:vwords + (j + 1) * sc])
        if _AG_DBG == "dep":  # (does not compile: NCC_IXDR001, no runtime dependency on a collective)
            r1.depends_on(ag, kind=nisa.dependency.runtime)
            r2.depends_on(ag, kind=nisa.dependency.runtime)
    # row t = partitions 16t .. 16t+15: [8, 16, slots, 8, sc] flattens to row t's 8 * k candidates
    cv, cp = cv.reshape((ROWS, 16 * LANES * cols)), cp.reshape((ROWS, 16 * LANES * cols))
    _check_positions(cp, LANES * cols, bound)
    return cv, cp


_AG_PAD = int(__import__("os").environ.get("DSV41_IDX_AG_PAD", "0"))  # debug: int32 elems of a prg-only dummy tile
_AG_PADCALL = int(__import__("os").environ.get("DSV41_IDX_AG_PADCALL", "2"))  # ... before this gather call (0-based)
_AG_PADPRG = int(__import__("os").environ.get("DSV41_IDX_AG_PADPRG", "1"))  # ... on this program
_AG_CALLS, _PADS = [0], []
_GT = {}  # DSV41_IDX_AG_DBG=sym: lane-gather tiles by slot size, allocated at kernel entry


def prealloc_gather_tiles(kl, cand_source: bool):
    """sym arm: allocate the lane gathers' (loc, pair, allc) tiles FIRST in the kernel, so both programs place them
    at the same SBUF address (the sendrecv pulls the peer's loc by its own address)."""
    if _AG_DBG != "sym":
        return
    _GT.clear()
    KL = kl[0] if isinstance(kl, (tuple, list)) else kl
    ks = [max(1, KL // TOPK_SEL_MAX) * TOPK]
    if cand_source:
        ks.append(min(CAND_BLOCKS, KL // CAND_BS))
    for k in ks:
        cols = k // 16
        slot = cols // 2 + cols  # bf16 values (no RERANK)
        if slot not in _GT:
            _GT[slot] = (_sb((P_MAX, slot), nl.int32), _sb((P_MAX, 2, slot), nl.int32), _sb((P_MAX, 4, 2, slot), nl.int32))


def _check_positions(cp, F: int, bound: int):
    """Detector (DSV41_IDX_GATHER_CHECK, default on): the gathered candidate positions cp [8, 16 F] int32 HBM must be
    -1 (dead) or in [0, bound). Per partition, the count of the others (this program) -> LAST_BAD ([128, 1] fp32
    SBUF; summed on the host). The gather corruption put fp32 bit patterns (~1.1e9) there.
    Cheap form: valid <=> |p - m| <= h with m = (bound - 2) / 2, h = bound / 2 ([-1, bound - 1]) (one ACT op), then one
    compare+reduce op; no partition reduce (GpSimd) on the step's path."""
    if not GATHER_CHECK or not bound:
        return
    ci = _sb((P_MAX, F), nl.int32)
    nisa.dma_copy(dst=ci, src=cp.reshape((P_MAX, F)))
    mb = _sb((P_MAX, 1))
    nisa.memset(dst=mb, value=-(bound - 2) / 2.0)
    d = _sb((P_MAX, F))
    nisa.activation(dst=d, op=nl.abs, data=ci, bias=mb)  # |p - m| on the Scalar engine (abs_max keeps the sign)
    junk = _sb((P_MAX, F))
    r = _sb((P_MAX, 1))
    nisa.tensor_scalar_reduce(dst=junk, data=d, op0=nl.greater, operand0=bound / 2.0, reduce_op=nl.add,
                              reduce_res=r)
    LAST_BAD.append(r)


def _gather_lane_candidates_hbm(vals, pos, cols, vwords, vdt, slot, slots, chip_group):
    """DSV41_IDX_GATHER_HBM: _gather_lane_candidates with the chip all_gather in HBM. The program pair still swaps
    halves through the SBUF sendrecv (its descriptors address the peer's real tile, verified), the pair then goes
    to private HBM, all_gather HBM -> private HBM (collective_dim 0, rank-major), then the cv / cp copies HBM -> HBM.
    Same values and order as the SBUF path. (A shared-HBM pair written by both programs + core_barrier read the peer
    half early, measured.)"""
    prg = nl.program_id(0)
    loc = _sb((P_MAX, slot), nl.int32)
    nisa.dma_copy(dst=loc.view(vdt)[0:P_MAX, 0:cols], src=vals.reshape((P_MAX, cols)))
    nisa.dma_copy(dst=loc[0:P_MAX, vwords:slot], src=pos.reshape((P_MAX, cols)))
    pair = _sb((P_MAX, 2, slot), nl.int32)
    nisa.tensor_copy(dst=pair[0:P_MAX, prg, 0:slot], src=loc)
    nisa.sendrecv(src=loc, dst=pair[0:P_MAX, 1 - prg, 0:slot], send_to_rank=1 - prg, recv_from_rank=1 - prg,
                  pipe_id=_PIPE_CAND)
    # MoE's LNC2 HBM gather form (moe._all_gather_shared_lnc2): shared-HBM src and dst, both programs issue it,
    # core-barriered. Both programs write the SAME full pair into the shared src (identical bytes).
    # uint8-typed exchange buffers: the HBM all_gather of int32 data was NOT bit-exact (remote words came back with
    # their low bits rounded, as if through fp32; measured); bytes are exact through any such conversion
    pr = nl.ndarray((P_MAX, 2, 4 * slot), dtype=nl.uint8, buffer=nl.shared_hbm, name=_uname("lc_gpair"))
    w = nisa.dma_copy(dst=pr.view(nl.int32), src=pair)
    if _GFENCE:  # the fenced form (a runtime dependency on the DMA): NCC_IXDR001 in some graphs
        m0 = nisa.memset(dst=_sb((1, 1)), value=0.0, engine=nisa.engine.gpsimd)
        m0.depends_on(w, kind=nisa.dependency.runtime)
        b = nisa.core_barrier(data=pr, cores=(0, 1))
        b.depends_on(m0, kind=nisa.dependency.schedule)
    else:  # both programs write the SAME full pair: each one's collective needs only its own write (ordinary tracking)
        nisa.core_barrier(data=pr, cores=(0, 1))
    allb = nl.ndarray((4, P_MAX, 2, 4 * slot), dtype=nl.uint8, buffer=nl.shared_hbm, name=_uname("lc_gall"))
    ncc.all_gather(srcs=[pr.reshape((1, P_MAX * 2 * 4 * slot))], dsts=[allb.reshape((4, P_MAX * 2 * 4 * slot))],
                   replica_group=chip_group, collective_dim=0)
    nisa.core_barrier(data=allb, cores=(0, 1))
    allc = allb.view(nl.int32)  # [4, P, 2, slot], rank-major
    sc = cols // slots
    cv = nl.ndarray((P_MAX, slots, LANES, sc), dtype=vdt, buffer=nl.private_hbm)
    cp = nl.ndarray((P_MAX, slots, LANES, sc), dtype=nl.int32, buffer=nl.private_hbm)
    cvw = cv.view(nl.int32) if vdt == nl.bfloat16 else None  # [P, slots, LANES, sc / 2] words
    for j in range(slots):
        for r in range(4):
            for h in range(2):
                ln = 2 * r + h
                # values moved as int32 WORDS (bf16 views of the HBM gather buffer mis-addressed ranks >= 1)
                if vdt == nl.float32:
                    nisa.dma_copy(dst=cv.view(nl.int32)[0:P_MAX, j, ln, 0:sc], src=allc[r, 0:P_MAX, h, j * sc:(j + 1) * sc])
                else:
                    nisa.dma_copy(dst=cvw[0:P_MAX, j, ln, 0:sc // 2],
                                  src=allc[r, 0:P_MAX, h, j * sc // 2:(j + 1) * sc // 2])
                nisa.dma_copy(dst=cp[0:P_MAX, j, ln, 0:sc], src=allc[r, 0:P_MAX, h, vwords + j * sc:vwords + (j + 1) * sc])
    return cv.reshape((ROWS, 16 * LANES * cols)), cp.reshape((ROWS, 16 * LANES * cols))


def _log2(x: int) -> int:
    r = x.bit_length() - 1
    assert x > 0 and (1 << r) == x, f"{x} is not a power of two"
    return r


def _plan(lens: nl.NkiTensor, W: int, NT: int, fill_min: int = 0):
    """Runtime trip counts from the slot's longest row (lens[7], rows are position-ordered):
    n = clamp(ceil(lens[7] / (8 W)), 1, NT) tiles per lane, flag_v = (2^(v-1) < n <= 2^v) for v = 0 .. log2(NT)
    (exactly one is 1: the select variant), nfill = max(2^ceil(log2 n), fill_min) - n (tiles past n a select reads).
    Returns (n, [flag_v], nfill) NkiScalars and n as fp32 [128, 1] SBUF."""
    lf = _sb((P_MAX, 1))
    nisa.dma_copy(dst=lf, src=lens.ap(pattern=[[0, P_MAX], [1, 1]], offset=ROWS - 1), **_DMA)  # broadcast lens[7]
    li = _sb((P_MAX, 1), nl.int32)
    nisa.tensor_copy(dst=li, src=lf)
    nisa.tensor_scalar(dst=li, data=li, op0=nl.add, operand0=8 * W - 1)
    nisa.tensor_scalar(dst=li, data=li, op0=nl.right_shift, operand0=_log2(8 * W))
    nf = _sb((P_MAX, 1))
    nisa.tensor_copy(dst=nf, src=li)
    nisa.tensor_scalar(dst=nf, data=nf, op0=nl.maximum, operand0=1.0, op1=nl.minimum, operand1=float(NT))
    ni = _sb((1, 1), nl.int32)
    nisa.tensor_copy(dst=ni, src=nf[0:1, 0:1])
    n = nisa.scalar_load(ni)
    flags = []
    V = _log2(NT) + 1
    acc = _sb((1, 1))
    nisa.memset(dst=acc, value=1.0)
    for v in range(V):
        a = _sb((1, 1))
        nisa.tensor_scalar(dst=a, data=nf[0:1, 0:1], op0=nl.greater, operand0=float(1 << (v - 1)) if v else 0.0)
        b = _sb((1, 1))
        nisa.tensor_scalar(dst=b, data=nf[0:1, 0:1], op0=nl.less_equal, operand0=float(1 << v))
        f = _sb((1, 1))
        nisa.tensor_tensor(dst=f, data1=a, data2=b, op=nl.multiply)
        fi = _sb((1, 1), nl.int32)
        nisa.tensor_copy(dst=fi, src=f)
        flags.append(nisa.scalar_load(fi))
        if v < V - 1:  # acc = 1 + sum_v (n > 2^v) 2^v = 2^ceil(log2 n)
            gt = _sb((1, 1))
            nisa.tensor_scalar(dst=gt, data=nf[0:1, 0:1], op0=nl.greater, operand0=float(1 << v), op1=nl.multiply,
                               operand1=float(1 << v))
            nisa.tensor_tensor(dst=acc, data1=acc, data2=gt, op=nl.add)
    nisa.tensor_scalar(dst=acc, data=acc, op0=nl.maximum, operand0=float(fill_min))
    nisa.tensor_tensor(dst=acc, data1=acc, data2=nf[0:1, 0:1], op=nl.subtract)
    fl = _sb((1, 1), nl.int32)
    nisa.tensor_copy(dst=fl, src=acc)
    return n, flags, nisa.scalar_load(fl), nf


def _sbz(shape, dtype=nl.float32):
    """SBUF tile used INSIDE a runtime loop / branch: allocated and DEFINED (memset) in the enclosing scope. Tiles
    allocated inside a runtime region (or only written there) were not reliably kept apart under SBUF pressure
    (kaena attention_tkg: "the compiler cannot spill such a tensor without a define outside the loop"); every
    in-region tile of the indexer comes from here."""
    t = _sb(shape, dtype)
    nisa.memset(dst=t, value=0)
    return t


def _sel_tiles(n_cols_max: int, k: int):
    """One select's hoisted tiles (snake of up to n_cols_max columns, top-k outputs, index / position work)."""
    kc = k // SNAKE_PARTITIONS
    return dict(snake=_sbz((P_MAX, n_cols_max), nl.bfloat16), val=_sbz((P_MAX, k), nl.bfloat16),
                idx=_sbz((P_MAX, k), nl.uint32), ii=_sbz((P_MAX, kc), nl.int32), hi=_sbz((P_MAX, kc), nl.int32),
                lo=_sbz((P_MAX, kc), nl.int32), loc=_sbz((P_MAX, kc), nl.int32), vs=_sbz((P_MAX, kc), nl.bfloat16),
                lf=_sbz((P_MAX, kc)), live=_sbz((P_MAX, kc), nl.int32), mh=_sbz((P_MAX, kc), nl.int32),
                ml=_sbz((P_MAX, kc), nl.int32), si=_sbz((P_MAX, kc), nl.int32))


def _sn_write(buf, rstride: int, src, g: int, sub: int, i, cw: int, per_sub: int):
    """One (sub-chunk, token group) of scores / block maxima [4, per_sub] (token-major SBUF) -> the lane buffer in
    TILE-BLOCKED snake layout buf [128 (16 t + q), cols]: tile i, tile-local index q cw + c at column i cw + c. The
    sub-chunk covers per_sub / cw consecutive q of each of its 4 rows: one DMA (runtime column offset i cw)."""
    nq = per_sub // cw
    q0 = sub * nq
    return nisa.dma_copy(dst=buf.ap(pattern=[[SNAKE_PARTITIONS * rstride, 4], [rstride, nq], [1, cw]],
                             offset=(SNAKE_PARTITIONS * 4 * g + q0) * rstride, scalar_offset=i * cw, indirect_dim=1),
                  src=src.reshape((4, nq, cw)), **_HW)


def _topk_publish(t, snake: nl.NkiTensor, n: int, k: int, c0: int, w: int, lane: int):
    """top-k of each row's snake (a column range [c0, c0 + n/16) of the tile-blocked lane buffer, n live entries)
    -> (values t["vs"] [128, k/16] bf16, GLOBAL positions [128, k/16] int32, -1 for a dead (<= -BIG/2) slot).
    Snake position s -> partition q = s % 16, column col = c0 + s // 16 -> tile col // cw, tile-local q cw + col % cw
    (cw = w / 16) -> global ((tile << 3) | lane) w + q cw + col % cw (bitwise; for one tile = the static kernel's
    blocked candidate index). All tiles hoisted (t)."""
    k_cols = k // SNAKE_PARTITIONS
    cw = w // SNAKE_PARTITIONS
    lw, lcw = _log2(w), _log2(cw)
    nisa.topk(val_dst=t["val"][:, 0:k], idx_dst=t["idx"][:, 0:k], src=snake, n=n)
    ii, q, col, g = t["ii"], t["hi"], t["lo"], t["loc"]
    nisa.dma_copy(dst=ii, src=t["idx"][0:P_MAX, 0:k_cols], **_DYN)  # DMA: ordered after the GpSimd write
    nisa.tensor_scalar(dst=ii, data=ii, op0=nl.minimum, operand0=n - 1, op1=nl.maximum, operand1=0)
    if RERANK:  # place in the lane buffer: column c0 + ii // 16, row partition ii % 16 -> ii + 16 c0
        nisa.tensor_scalar(dst=t["si"], data=ii, op0=nl.add, operand0=SNAKE_PARTITIONS * c0)
    nisa.tensor_scalar(dst=q, data=ii, op0=nl.bitwise_and, operand0=SNAKE_PARTITIONS - 1)
    nisa.tensor_scalar(dst=col, data=ii, op0=nl.right_shift, operand0=4)
    if c0:
        nisa.tensor_scalar(dst=col, data=col, op0=nl.add, operand0=c0)
    # g = (col >> lcw) << (lw + 3)  |  q << lcw  |  col & (cw - 1)  |  lane w
    nisa.tensor_scalar(dst=g, data=col, op0=nl.right_shift, operand0=lcw)
    nisa.tensor_scalar(dst=g, data=g, op0=nl.left_shift, operand0=lw + 3)
    nisa.tensor_scalar(dst=q, data=q, op0=nl.left_shift, operand0=lcw)
    nisa.tensor_tensor(dst=g, data1=g, data2=q, op=nl.bitwise_or)
    nisa.tensor_scalar(dst=col, data=col, op0=nl.bitwise_and, operand0=cw - 1)
    nisa.tensor_tensor(dst=g, data1=g, data2=col, op=nl.bitwise_or)
    if lane:
        nisa.tensor_scalar(dst=g, data=g, op0=nl.bitwise_or, operand0=lane * w)
    nisa.dma_copy(dst=t["vs"], src=t["val"][0:P_MAX, 0:k_cols], **_DYN)  # DMA read of the GpSimd tile
    nisa.tensor_scalar(dst=t["lf"], data=t["vs"], op0=nl.greater, operand0=-0.5 * BIG)
    nisa.tensor_copy(dst=t["live"], src=t["lf"])
    nisa.tensor_scalar(dst=g, data=g, op0=nl.add, operand0=1)
    nisa.tensor_tensor(dst=g, data1=g, data2=t["live"], op=nl.multiply)
    nisa.tensor_scalar(dst=g, data=g, op0=nl.subtract, operand0=1)
    return t["vs"], g, t["si"]


def _select_into(tiles, snake_all, n: int, k: int, w: int, lane: int, out_v, out_p, out_s=None, dead=None,
                 slots: int = 1):
    """Lane-local candidates of the first n (a power of two) entries of each row of the tile-blocked SBUF snake
    snake_all [128, *] (tiles[c] = _sel_tiles of chunk slot c) -> the enclosing-scope SBUF staging out_v / out_p
    [128, slots * k/16] (= [8, 16, slots * k/16]; global positions): the top-k of every TOPK_SEL_MAX-entry chunk (a
    column range: chunks are whole tiles) in its own slot (exact: a key of the lane's top-k is in its chunk's top-k;
    the cross-lane merge takes the union), slots past the prefix dead (-BIG, -1). Runs inside a runtime branch: reads
    only SBUF loaded before it, results leave through compute-engine copies (a branch ending with DMAs whose results
    are read after it raced; a branch reading HBM written by the score loop raced), no gathers (NRT 1006)."""
    k_cols = k // SNAKE_PARTITIONS
    sz = min(n, TOPK_SEL_MAX)
    nch = n // sz
    cs_cols = sz // SNAKE_PARTITIONS
    assert nch <= slots, (n, slots)
    for c in range(slots):
        cs = slice(c * k_cols, (c + 1) * k_cols)
        if c < nch:
            vs, g, si = _topk_publish(tiles[c], snake_all[0:P_MAX, c * cs_cols:(c + 1) * cs_cols], sz, k,
                                      c * cs_cols, w, lane)
        else:
            vs, g = dead[0], dead[1]
            si = dead[2] if len(dead) > 2 else None
        nisa.tensor_copy(dst=out_v[0:P_MAX, cs], src=vs, engine=nisa.engine.vector)
        nisa.tensor_copy(dst=out_p[0:P_MAX, cs], src=g, engine=nisa.engine.vector)
        if out_s is not None:
            nisa.tensor_copy(dst=out_s[0:P_MAX, cs], src=si, engine=nisa.engine.vector)


def _exact_union(cv, cp, k: int, sc: int, xc):
    """RERANK: the gathered union (cv fp32 / cp int32 [8, 16 F] HBM, groups of sc columns = one lane chunk) -> the
    merge's ranking values [8, 16 F] bf16 HBM of the exact top-k (idx_exact.exact_topk); records the row's incomplete
    stage-1 groups in LAST_FLAGS."""
    F = cv.shape[1] // SNAKE_PARTITIONS
    v = _sb((P_MAX, F))
    nisa.dma_copy(dst=v, src=cv.reshape((P_MAX, F)))
    pi = _sb((P_MAX, F), nl.int32)
    nisa.dma_copy(dst=pi, src=cp.reshape((P_MAX, F)))
    pf = _sb((P_MAX, F))
    nisa.tensor_copy(dst=pf, src=pi)
    dbg = {}
    selv = idx_exact.exact_topk(v, pf, k, xc, dbg)
    LAST_FLAGS.append(idx_exact.incomplete_groups(v, pf, dbg["t"], sc, sc * SNAKE_PARTITIONS, xc))
    out = nl.ndarray((ROWS, SNAKE_PARTITIONS * F), dtype=nl.bfloat16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=out.reshape((P_MAX, F)), src=selv)
    return out


def idx_select(
    q_t: nl.NkiTensor,  # [128, 2, 128] bf16 SBUF (idx_query)
    head_w: list,  # head_weights()
    idxk_cache: nl.NkiTensor,  # [Nc, 128] bf16 HBM
    lens: nl.NkiTensor,  # [8, 1] fp32 HBM: keys visible to each row (compress length), non-decreasing over rows
    lane: int,  # this program's lane in the chip (0..7)
    kl,  # keys per lane (Nc / 8), or (keys per lane, lane tile W)
    chip_group: ReplicaGroup,
    cand_mask: nl.NkiTensor = None,  # [8, kl / 8] fp32 private HBM additive block mask (candidate users)
    cand_source: bool = False,
    last_blk: nl.NkiTensor = None,  # [8, 1] fp32 HBM: (len_t - 1) // 8 (candidate source)
):
    """Runtime-length-bounded indexer selection (long context).

    Keys are split over the chip's 8 lanes in INTERLEAVED tiles of W keys: global tile j (keys [j W, (j+1) W)) is
    lane j % 8's local tile j // 8 (local columns [(j // 8) W, (j // 8 + 1) W) of its score buffer). A lane scores
    only its first n = ceil(lens[7] / 8W) tiles (dynamic loop): the work follows the slot's actual length, not the
    cache capacity, and is balanced over the lanes. Local top-512: one select variant per power-of-two prefix
    (2^v tiles; the one with 2^(v-1) < n <= 2^v runs, through a 0/1-trip dynamic loop); the prefix's unscored tail
    tiles [n, 2^v) are masked to -BIG on chip every call, so no stale score (an earlier, longer request's, or
    never-written scratch) is ever selected; keys >= len_t are -BIG by the length mask. A prefix wider than one nisa.topk
    (32K keys) offers one top-512 per 32K chunk (NCH = KL / 32K candidate slots a lane, unused slots dead), and the
    exact cross-lane merge takes the top-512 of the 8 NCH 512 candidates. With n = 1 and W = Nc_base / 8 the lane
    layout and the select are the static GK's (identical selections at short context).

    Returns (positions [8, 16, 32] int32 private HBM (global key positions, -1 none), new block mask [8, kl/8] fp32
    private HBM (lane-local tile-major block columns) or None, positions_km [128, 8, 4] int32)."""
    KL, W = (kl if isinstance(kl, (tuple, list)) else (kl, min(kl, IDX_TILE)))
    assert KL % W == 0 and W % CHUNK == 0, (KL, W)
    NT = KL // W
    Wb = W // CAND_BS
    NBL = KL // CAND_BS
    kloc = min(CAND_BLOCKS, NBL)
    # lane score / block-max buffers in TILE-BLOCKED snake layout (see _sn_write): a select prefix of 2^v tiles is
    # a column prefix, so one static DMA brings every variant's snake on chip after the score loop
    RS, RB = KL // SNAKE_PARTITIONS, NBL // SNAKE_PARTITIONS
    CW, CWB = W // SNAKE_PARTITIONS, Wb // SNAKE_PARTITIONS
    scores = nl.ndarray((P_MAX, RS), dtype=nl.bfloat16, buffer=nl.private_hbm)
    blocks = nl.ndarray((P_MAX, RB), dtype=nl.bfloat16, buffer=nl.private_hbm) if cand_source else None
    # RERANK: the low 16 bits of every FP32 score / block maximum (the snakes hold the high halves), same layout
    los = nl.ndarray((P_MAX, RS), dtype=nl.uint16, buffer=nl.private_hbm) if RERANK else None
    lob = nl.ndarray((P_MAX, RB), dtype=nl.uint16, buffer=nl.private_hbm) if (RERANK and cand_source) else None
    if RERANK:  # FP32 head weights (exact copies of the bf16 values) for the FP32 relu x weight PE sum
        hw32 = []
        for g in range(2):
            h = _sb((P_MAX, 4))
            nisa.tensor_copy(dst=h, src=head_w[g])
            hw32.append(h)
    n, flags, nfill, nf = _plan(lens, W, NT, -(-kloc // Wb) if cand_source else 0)

    # loop-carried per-row bounds relative to the current tile: rel = len_t - tile base, relb = last_blk_t - base/8
    rel, relb = [], []
    for g in range(2):
        ln = _sb((4, 1))
        nisa.dma_copy(dst=ln, src=lens[4 * g:4 * g + 4, 0:1], **_DMA)
        r = _sb((4, 1))
        nisa.tensor_scalar(dst=r, data=ln, op0=nl.subtract, operand0=float(lane * W - _KP_OFF))
        rel.append(r)
        if cand_source:
            lb = _sb((4, 1))
            nisa.dma_copy(dst=lb, src=last_blk[4 * g:4 * g + 4, 0:1], **_DMA)
            rb = _sb((4, 1))
            nisa.tensor_scalar(dst=rb, data=lb, op0=nl.subtract, operand0=float(lane * Wb))
            relb.append(rb)
    keypos = _sb((4, W))
    nisa.iota(dst=keypos, pattern=[[1, W]], offset=_KP_OFF, channel_multiplier=0)
    blkpos = None
    if cand_source:
        blkpos = _sb((4, Wb))
        nisa.iota(dst=blkpos, pattern=[[1, Wb]], offset=0, channel_multiplier=0)

    nsub = W // CHUNK
    if IDXK_FP8:
        assert not RERANK, "DSV41_KV_FP8=idx: the RERANK key gathers read bf16 rows"
        KB, REC = _kb_rec(idxk_cache)
        assert W % KB == 0 and CHUNK % KB == 0
        kc8 = idxk_cache.view(nl.float8_e4m3)  # [Nc / KB, REC]
        ks32 = idxk_cache.view(nl.float32)  # [Nc / KB, REC / 4]: scales at columns 32 KB ..
        T_scw = _sbz((4, W))  # the tile's key scales, one DMA a tile (broadcast to the 4 score partitions)
        if IDXK_CONST:  # fold the cache's one scale into the head weights (exact: a power of two)
            sk = 2.0 ** int(IDXK_CONST)
            hws = []
            for g in range(2):
                h = _sb(tuple(head_w[g].shape), head_w[g].dtype)
                nisa.tensor_scalar(dst=h, data=head_w[g], op0=nl.multiply, operand0=sk)
                hws.append(h)
            head_w = hws
        T_stx = [_sbz((4, CHUNK)) for _ in range(2)]
    if IDXK_FP8 and _FP8_PAIR:
        T_kt = [_sbz((IDX_D, CHUNK // 2), nl.bfloat16) for _ in range(nsub)]
        k16 = idxk_cache  # [Nc / KB, REC / 2] bf16-TYPED record cache (2-byte elements: bits only, never arithmetic)
    else:
        T_kt = [_sbz((IDX_D, CHUNK), nl.float8_e4m3 if IDXK_FP8 else nl.bfloat16) for _ in range(nsub)]
    T_raw = [nl.ndarray((P_MAX, CHUNK), dtype=nl.float32, buffer=nl.psum) for _ in range(max(2, _NR))]
    T_st = [nl.ndarray((4, CHUNK), dtype=nl.float32, buffer=nl.psum) for _ in range(max(2, _STR))]
    T_relu = [_sbz((P_MAX, CHUNK), nl.float32 if RERANK else nl.bfloat16) for _ in range(max(2, _NR))]
    T_m = [_sbz((4, CHUNK)) for _ in range(2)]
    T_s = [_sbz((4, CHUNK)) for _ in range(2)]
    # per (group, sub-chunk): after the loop they hold the LAST tile's scores (re-written statically, see below)
    # tiles per loop iteration (ratio 2: 2 x 1024 keys, as long as a ratio-1 iteration); never more than the lane
    # holds: with NT = 1 (16K capacity, ratio 2) a second tile would read keys past the cache and write past the lane
    # buffer (runtime-offset DMA out of bounds, NRT 1006). Both are powers of two, so UT divides NT and the last
    # group's second tile (n_it - 1) UT + 1 <= NT - 1.
    UT = min(max(1, 2048 // W), NT)
    T_sb = [[[_sbz((4, CHUNK), nl.bfloat16) for _ in range(nsub)] for _ in range(2)] for _ in range(UT)]
    T_lo = ([[[_sbz((4, CHUNK), nl.uint16) for _ in range(nsub)] for _ in range(2)] for _ in range(UT)]
            if RERANK else None)
    T_cm = [_sbz((4, CHUNK // CAND_BS)) for _ in range(max(2, _CMR))] if cand_mask is not None else None
    T_bm = [_sbz((4, CHUNK // CAND_BS)) for _ in range(2)] if cand_source else None
    T_pin = [_sbz((4, CHUNK // CAND_BS)) for _ in range(2)] if cand_source else None
    T_bb = ([[[_sbz((4, CHUNK // CAND_BS), nl.bfloat16) for _ in range(nsub)] for _ in range(2)] for _ in range(UT)]
            if cand_source else None)
    T_lb = ([[[_sbz((4, CHUNK // CAND_BS), nl.uint16) for _ in range(nsub)] for _ in range(2)] for _ in range(UT)]
            if (cand_source and RERANK) else None)

    T_w32 = [_sbz((4, CHUNK), nl.uint32), _sbz((4, CHUNK // CAND_BS), nl.uint32)] if RERANK else None

    def split16(dst_hi, dst_lo, src, n):
        """FP32 [4, n] -> its high halves (a TRUNCATED bf16: monotone in the value) and low halves (uint16)."""
        su = src.view(nl.uint32)
        w32 = T_w32[0 if n == CHUNK else 1]
        nisa.tensor_scalar(dst=w32, data=su, op0=nl.right_shift, operand0=16)  # bit ops: dst dtype == src dtype
        nisa.tensor_copy(dst=dst_hi.view(nl.uint16), src=w32)  # < 2^16: exact
        nisa.tensor_scalar(dst=w32, data=su, op0=nl.bitwise_and, operand0=0xFFFF)
        nisa.tensor_copy(dst=dst_lo, src=w32)

    def score_tile(i, u=0):
        base = i * (8 * W) + lane * W  # global key of this lane's local tile i
        if IDXK_FP8 and not IDXK_CONST:
            bblk0 = i * (8 * W // KB) + lane * (W // KB)
            nisa.dma_copy(dst=T_scw, src=ks32.ap(pattern=[[0, 4], [REC // 4, W // KB], [1, KB]],
                                                 offset=IDX_D * KB // 4, scalar_offset=bblk0, indirect_dim=0), **_HW)
        for sub in range(nsub):
            c0 = sub * CHUNK
            kt = T_kt[sub]
            # runtime-offset read of a kernel INPUT inside a dynamic loop: must be a DGE DMA (a static one is
            # refused, NCC_IBIR251). HWDGE transpose wants src.shape[0] <= 16: key = a + 16 b as src
            # [a 16, b 32, 1, d 128] -> dst [d, b, 1, a] (permutation [3, 1, 2, 0]): kt[d, 16 b + a] = key 16b+a
            if "kdma" in _ABL:
                kr = None
                sc = T_scw[0:4, c0:c0 + CHUNK] if IDXK_FP8 else None
            elif IDXK_FP8 and _FP8_PAIR:
                # pair a of block b = keys (b KB + 2a, +1) at k16[bblk + b, 128 a + d]: the bf16 path's transpose with a
                # pair per 2-byte element: src [a KB/2, b, 1, d 128] -> dst [d, b, 1, a]
                # HWDGE transpose needs src.shape[0] * src.shape[-2] % 16 == 0: KB 16 (8 pairs a tile) groups GT = 2
                # consecutive tiles on dim -2: src [a 8, b2, t 2, d] -> dst [d, b2, t, a] = column 8 (2 b2 + t) + a
                bblk = i * (8 * W // KB) + lane * (W // KB)
                GT = max(1, 16 // (KB // 2))
                kr = nisa.dma_transpose(
                    kt.reshape((IDX_D, CHUNK // KB // GT, GT, KB // 2)),
                    k16.ap(pattern=[[IDX_D, KB // 2], [GT * REC // 2, CHUNK // KB // GT], [REC // 2, GT], [1, IDX_D]],
                           offset=(c0 // KB) * (REC // 2), scalar_offset=bblk, indirect_dim=0),
                    **_HW,
                )
                sc = T_scw[0:4, c0:c0 + CHUNK]
                kt = kt.view(nl.float8_e4m3)
            elif IDXK_FP8:
                # [d 128 partitions, CHUNK keys]: block b of the tile at kc8[base / 32 + b, d * 32 + key % 32]
                bblk = i * (8 * W // KB) + lane * (W // KB)
                kr = nisa.dma_copy(dst=kt, src=kc8.ap(pattern=[[KB, IDX_D], [REC, CHUNK // KB], [1, KB]],
                                                      offset=(c0 // KB) * REC, scalar_offset=bblk, indirect_dim=0),
                                   **_HW)
                sc = T_scw[0:4, c0:c0 + CHUNK]
            else:
                kr = nisa.dma_transpose(
                    kt.reshape((IDX_D, CHUNK // 16, 1, 16)),
                    idxk_cache.ap(pattern=[[IDX_D, 16], [16 * IDX_D, CHUNK // 16], [1, 1], [1, IDX_D]],
                                  offset=c0 * IDX_D, scalar_offset=base, indirect_dim=0),
                    **_HW,
                )
            from .attn_front import CACHE_FENCE_ON, CACHE_FENCE
            if CACHE_FENCE_ON and CACHE_FENCE.get("idxk") is not None and kr is not None:
                kr.depends_on(CACHE_FENCE["idxk"], kind=nisa.dependency.runtime)
            for g in range(2):
                ri = (sub * 2 + g) % max(2, _NR) if _NR > 2 else g
                si_ = (sub * 2 + g) % _STR if _STR > 2 else g  # head-sum PSUM ring (DSV41_IDX_STR)
                raw, st, relu, m, s, sb = T_raw[ri], T_st[si_], T_relu[ri], T_m[g], T_s[g], T_sb[u][g][sub]
                fuse = _FUSE and not RERANK and "mask" not in _ABL
                if "mm" not in _ABL:
                    mq = nisa.nc_matmul(dst=raw, stationary=q_t[0:IDX_D, g, 0:P_MAX], moving=kt, accumulate=False)
                    if IDXK_FP8 and _FP8_RAW and kr is not None:  # explicit RAW: the codes' DMA before the PE reads
                        mq.depends_on(kr, kind=nisa.dependency.runtime)
                    if "relu" not in _ABL:
                        nisa.activation(dst=relu, op=nl.relu, data=raw)
                    # hoisted PSUM: overwrite explicitly (the default infers accumulate on reuse)
                    nisa.nc_matmul(dst=st, stationary=hw32[g] if RERANK else head_w[g], moving=relu,
                                   accumulate=False)
                if IDXK_FP8 and not IDXK_CONST:  # the per-key pow2 scale on the head-summed score (exact)
                    if _SC_ENG == "gpsimd":  # GpSimd reads SBUF only: ACT moves the PSUM score out, GpSimd multiplies
                        nisa.activation(dst=T_stx[g], op=nl.copy, data=st)
                        nisa.tensor_tensor(dst=T_stx[g], data1=T_stx[g], data2=sc, op=nl.multiply,
                                           engine=nisa.engine.gpsimd)
                    else:
                        nisa.tensor_tensor(dst=T_stx[g], data1=st, data2=sc, op=nl.multiply)
                    st = T_stx[g]
                # mask: key >= len_t -> -BIG  ((key - base < len - base) - 1) * BIG
                if "mask" not in _ABL:
                    nisa.tensor_scalar(dst=m, data=keypos[0:4, c0:c0 + CHUNK], op0=nl.less, operand0=rel[g],
                                       op1=nl.subtract, operand1=1.0)
                if "mask" in _ABL:
                    nisa.tensor_copy(dst=s, src=st)
                elif cand_mask is not None:
                    # s = st + min(m BIG, cand): a key past len_t gets exactly the static kernel's -BIG + st whatever
                    # its block's candidate state (an additional -BIG changed the dead slots' values, hence the
                    # merge's ORDER, hence the attention's summation order: greedy flips at short context)
                    cm = T_cm[(sub * 2 + g) % _CMR if _CMR > 2 else g]  # cand-mask ring (DSV41_IDX_CMR)
                    rd = nisa.dma_copy(dst=cm, src=cand_mask.ap(pattern=[[NBL, 4], [1, CHUNK // CAND_BS]],
                                                                offset=4 * g * NBL + c0 // CAND_BS,
                                                                scalar_offset=i * Wb, indirect_dim=1), **_HW)
                    if MASK_FENCE and LAST_MASK_FENCE[0] is not None:
                        rd.depends_on(LAST_MASK_FENCE[0], kind=nisa.dependency.runtime)
                    nisa.tensor_scalar(dst=m, data=m, op0=nl.multiply, operand0=BIG)
                    m3 = m.reshape((4, CHUNK // CAND_BS, CAND_BS))
                    # (a broadcast operand1 of scalar_tensor_tensor was NOT applied per block: tensor_tensor here)
                    nisa.tensor_tensor(dst=m3, data1=m3,
                                       data2=cm.reshape((4, CHUNK // CAND_BS, 1)).broadcast(2, CAND_BS), op=nl.minimum)
                    nisa.tensor_tensor(dst=sb if fuse else s, data1=m, data2=st, op=nl.add)
                else:
                    nisa.scalar_tensor_tensor(dst=sb if fuse else s, data=m, op0=nl.multiply, operand0=BIG, op1=nl.add,
                                              operand1=st)
                if fuse:
                    pass  # sb already holds the bf16 scores
                elif RERANK:
                    split16(sb, T_lo[u][g][sub], s, CHUNK)
                    _sn_write(los, RS, T_lo[u][g][sub], g, sub, i, CW, CHUNK)
                else:
                    nisa.tensor_copy(dst=sb, src=s)
                if "write" not in _ABL:
                    _sn_write(scores, RS, sb, g, sub, i, CW, CHUNK)
                if cand_source:
                    b0 = c0 // CAND_BS
                    bm, pin, bb = T_bm[g], T_pin[g], T_bb[u][g][sub]
                    nisa.tensor_reduce(dst=bm, op=nl.maximum, data=(sb if fuse else s).reshape((4, CHUNK // CAND_BS, CAND_BS)),
                                       axis=2)
                    # the block holding key len_t - 1: +2 BIG (always a candidate)
                    nisa.tensor_scalar(dst=pin, data=blkpos[0:4, b0:b0 + CHUNK // CAND_BS], op0=nl.equal,
                                       operand0=relb[g], op1=nl.multiply, operand1=2.0 * BIG)
                    if _CASTF and not RERANK:  # cast fold: the add writes the bf16 block tile (same single rounding)
                        nisa.tensor_tensor(dst=bb, data1=bm, data2=pin, op=nl.add)
                    else:
                        nisa.tensor_tensor(dst=bm, data1=bm, data2=pin, op=nl.add)
                    if _CASTF and not RERANK:
                        pass
                    elif RERANK:
                        split16(bb, T_lb[u][g][sub], bm, CHUNK // CAND_BS)
                        _sn_write(lob, RB, T_lb[u][g][sub], g, sub, i, CWB, CHUNK // CAND_BS)
                    else:
                        nisa.tensor_copy(dst=bb, src=bm)
                    _sn_write(blocks, RB, bb, g, sub, i, CWB, CHUNK // CAND_BS)
        for g in range(2):
            nisa.tensor_scalar(dst=rel[g], data=rel[g], op0=nl.subtract, operand0=float(8 * W))
            if cand_source:
                nisa.tensor_scalar(dst=relb[g], data=relb[g], op0=nl.subtract, operand0=float(8 * Wb))

    if UT > 1:
        n_it = (n + (UT - 1)) // UT

        def score_group(jj):
            for u in range(UT):
                score_tile(jj * UT + u, u)

        nl.fori_loop(0, n_it, score_group)
    else:
        n_it = n
        nl.fori_loop(0, n, score_tile)

    k_cols = TOPK // SNAKE_PARTITIONS
    NCH = max(1, KL // TOPK_SEL_MAX)  # candidate slots a lane offers: one top-512 per 32K-key chunk
    lv = nl.ndarray((P_MAX, NCH * k_cols), dtype=nl.bfloat16, buffer=nl.private_hbm)  # = [8, 16, NCH * k/16]
    lp = nl.ndarray((P_MAX, NCH * k_cols), dtype=nl.int32, buffer=nl.private_hbm)
    dv = _sb((P_MAX, k_cols), nl.bfloat16)
    nisa.memset(dst=dv, value=-BIG)
    dp = _sb((P_MAX, k_cols), nl.int32)
    nisa.memset(dst=dp, value=-1)
    bcols = kloc // SNAKE_PARTITIONS
    lbv = lbp = None
    if cand_source:
        assert NBL <= TOPK_SEL_MAX, NBL
        lbv = nl.ndarray((P_MAX, bcols), dtype=nl.bfloat16, buffer=nl.private_hbm)
        lbp = nl.ndarray((P_MAX, bcols), dtype=nl.int32, buffer=nl.private_hbm)
    outs_m = (_sbz((P_MAX, NCH * k_cols), nl.bfloat16), _sbz((P_MAX, NCH * k_cols), nl.int32))
    outs_b = (_sbz((P_MAX, bcols), nl.bfloat16), _sbz((P_MAX, bcols), nl.int32)) if cand_source else None
    ds = None
    if RERANK:  # + each candidate's place in the lane buffer (idx_exact.lane_fp32)
        outs_m = outs_m + (_sbz((P_MAX, NCH * k_cols), nl.int32),)
        outs_b = outs_b + (_sbz((P_MAX, bcols), nl.int32),) if cand_source else None
        ds = _sb((P_MAX, k_cols), nl.int32)
        nisa.memset(dst=ds, value=0)
    sel_m = [_sel_tiles(1, TOPK) for _ in range(NCH)]
    sel_b = [_sel_tiles(1, kloc)] if cand_source else None
    # Ordering. A runtime loop's DMA writes are not reliably ordered before code after the loop. Every
    # iteration but the last is complete before the loop ends (the next iteration overwrites the DMA's SBUF source:
    # WAR inside the loop); the LAST tile(s) are DMA-written once more here, statically, from the SBUF tiles that
    # still hold them (same data, so the race with the in-loop copy is harmless), and then the whole lane buffer(s)
    # come on chip by static DMAs (ordinary RAW tracking, no runtime loop in between): RS bf16 a partition (16 KB at
    # 1M ratio 1, ~2 MB of DMA a ratio-1 layer: the one capacity-proportional cost left).
    for u in range(UT):
        last = (n_it - 1) * UT + u
        for g in range(2):
            for sub in range(nsub):
                _sn_write(scores, RS, T_sb[u][g][sub], g, sub, last, CW, CHUNK)
                if RERANK:
                    _sn_write(los, RS, T_lo[u][g][sub], g, sub, last, CW, CHUNK)
                if cand_source:
                    _sn_write(blocks, RB, T_bb[u][g][sub], g, sub, last, CWB, CHUNK // CAND_BS)
                    if RERANK:
                        _sn_write(lob, RB, T_lb[u][g][sub], g, sub, last, CWB, CHUNK // CAND_BS)
    snk = _sb((P_MAX, RS), nl.bfloat16)
    nisa.dma_copy(dst=snk, src=scores)
    snkb = None
    if cand_source:
        snkb = _sb((P_MAX, RB), nl.bfloat16)
        nisa.dma_copy(dst=snkb, src=blocks)
    slo = slob = None
    if RERANK:
        slo = _sb((P_MAX, RS), nl.uint16)
        nisa.dma_copy(dst=slo, src=los)
        if cand_source:
            slob = _sb((P_MAX, RB), nl.uint16)
            nisa.dma_copy(dst=slob, src=lob)
    # unscored tiles (columns >= n tile widths) -> -BIG on chip, static code right after the load (a predicated
    # overwrite: never-written scratch may hold NaN). 2 DVE ops per 2048 columns (~13 us a ratio-1 layer at 1M).
    mc = 2048
    io = _sb((P_MAX, mc))
    nisa.iota(dst=io, pattern=[[1, mc]], offset=0, channel_multiplier=0)
    for buf_sb, cols, cw_ in ((snk, RS, CW), (snkb, RB, CWB)):
        if buf_sb is None:
            continue
        thr = _sb((P_MAX, 1))
        nisa.tensor_scalar(dst=thr, data=nf, op0=nl.multiply, operand0=float(cw_))
        for c0 in range(0, cols, mc):
            cw = min(mc, cols - c0)
            th = _sb((P_MAX, 1))
            nisa.tensor_scalar(dst=th, data=thr, op0=nl.subtract, operand0=float(c0))
            inv = _sb((P_MAX, mc), nl.uint8)
            nisa.tensor_scalar(dst=inv[0:P_MAX, 0:cw], data=io[0:P_MAX, 0:cw], op0=nl.greater_equal, operand0=th)
            nisa.tensor_copy_predicated(dst=buf_sb[0:P_MAX, c0:c0 + cw], src=-BIG, predicate=inv[0:P_MAX, 0:cw])
    for v, flag in enumerate(flags):
        nv = W << v
        nb = min(NBL, max(kloc, nv // CAND_BS))

        # ONE runtime branch per variant (main and block selects together), results into the staging tiles
        def variant(_, nv=nv, nb=nb):
            _select_into(sel_m, snk, nv, TOPK, W, lane, *outs_m, dead=(dv, dp, ds) if RERANK else (dv, dp),
                         slots=NCH)
            if cand_source:
                _select_into(sel_b, snkb, nb, kloc, Wb, lane, *outs_b)

        nl.fori_loop(0, flag, variant)
    if RERANK:
        xc = idx_exact.consts()
        lv = nl.ndarray((P_MAX, NCH * k_cols), dtype=nl.float32, buffer=nl.private_hbm)
        nisa.dma_copy(dst=lv, src=idx_exact.lane_fp32(outs_m[0], outs_m[2], outs_m[1], slo, xc))
        if cand_source:
            lbv = nl.ndarray((P_MAX, bcols), dtype=nl.float32, buffer=nl.private_hbm)
            nisa.dma_copy(dst=lbv, src=idx_exact.lane_fp32(outs_b[0], outs_b[2], outs_b[1], slob, xc))
    else:
        nisa.dma_copy(dst=lv, src=outs_m[0])
    nisa.dma_copy(dst=lp, src=outs_m[1])
    if cand_source:
        if not RERANK:
            nisa.dma_copy(dst=lbv, src=outs_b[0])
        nisa.dma_copy(dst=lbp, src=outs_b[1])
    if LANE_ONLY[0]:  # simulator test hook (tests/idx_rerank_sim.py): this lane's candidates only
        return lv, lp, (lbv, lbp) if cand_source else None
    lv, lp = (lv.reshape((ROWS, SNAKE_PARTITIONS, NCH * k_cols)), lp.reshape((ROWS, SNAKE_PARTITIONS, NCH * k_cols)))
    if cand_source:
        lbv, lbp = lbv.reshape((ROWS, SNAKE_PARTITIONS, bcols)), lbp.reshape((ROWS, SNAKE_PARTITIONS, bcols))

    cv, cp = _gather_lane_candidates(lv, lp, NCH * TOPK, chip_group, slots=NCH, f32=RERANK, bound=8 * KL)
    LAST_DBG.append(dict(lv=lv, lp=lp, cv=cv, cp=cp))
    if RERANK:
        cv = _exact_union(cv, cp, TOPK, k_cols, xc)
    positions, positions_km = indexer_topk_merge(cv, cp, TOPK, rows_contiguous=True, publish_key_major=True)
    LAST_DBG[-1]["pos"] = positions

    new_mask = None
    if cand_source:
        bcv, bcp = _gather_lane_candidates(lbv, lbp, kloc, chip_group, f32=RERANK, bound=8 * NBL)
        if RERANK:
            bcv = _exact_union(bcv, bcp, CAND_BLOCKS, bcols, xc)
        sel = indexer_topk_merge(bcv, bcp, CAND_BLOCKS, rows_contiguous=True)  # [8, 16, 128] global block ids
        LAST_BLOCK_SEL[0] = sel  # trace-time handle for the GK's debug_sel outputs
        # this lane's additive mask: -BIG everywhere (one static DMA of the whole lane buffer, [128, KL/128]
        # fp32 = 4 KB a partition at 1M: cheap, and ordered before the zero scatters), 0.0 at its own selected blocks
        # shared halves (one per program) + a core_barrier after the zero scatter: the users' reads of the mask (inside
        # their score loops) are ordered after it
        mask_sh = nl.ndarray((2, ROWS, NBL), dtype=nl.float32, buffer=nl.shared_hbm, name=_uname("lc_cmask"))
        new_mask = mask_sh[nl.program_id(0)]
        negm = _sb((P_MAX, ROWS * NBL // P_MAX))
        nisa.memset(dst=negm, value=-BIG)
        mask_writes = [nisa.dma_copy(dst=new_mask.reshape((P_MAX, ROWS * NBL // P_MAX)), src=negm)]
        per = CAND_BLOCKS // P_MAX
        zeros = _sb((P_MAX, per))
        nisa.memset(dst=zeros, value=0.0)
        flat = new_mask.reshape((ROWS * NBL, 1))
        lwb = _log2(Wb)
        for t in range(ROWS):
            ids = _sb((P_MAX, per), nl.int32)
            nisa.dma_copy(dst=ids, src=sel[t].reshape((P_MAX, per)))
            # owner tile T = id >> log2(Wb): lane T & 7, local column ((T >> 3) << log2(Wb)) | (id & (Wb - 1))
            tl = _sb((P_MAX, per), nl.int32)
            nisa.tensor_scalar(dst=tl, data=ids, op0=nl.right_shift, operand0=lwb)
            own = _sb((P_MAX, per), nl.int32)
            nisa.tensor_scalar(dst=own, data=tl, op0=nl.bitwise_and, operand0=7)
            bad = _sb((P_MAX, per), nl.int32)
            nisa.tensor_scalar(dst=bad, data=own, op0=nl.not_equal, operand0=lane)
            neg = _sb((P_MAX, per), nl.int32)
            nisa.tensor_scalar(dst=neg, data=ids, op0=nl.less, operand0=0)
            nisa.tensor_tensor(dst=bad, data1=bad, data2=neg, op=nl.bitwise_or)
            loc = _sb((P_MAX, per), nl.int32)
            nisa.tensor_scalar(dst=loc, data=tl, op0=nl.right_shift, operand0=3)
            nisa.tensor_scalar(dst=loc, data=loc, op0=nl.left_shift, operand0=lwb)
            lo = _sb((P_MAX, per), nl.int32)
            nisa.tensor_scalar(dst=lo, data=ids, op0=nl.bitwise_and, operand0=Wb - 1)
            nisa.tensor_tensor(dst=loc, data1=loc, data2=lo, op=nl.bitwise_or)
            if t:
                nisa.tensor_scalar(dst=loc, data=loc, op0=nl.add, operand0=t * NBL)
            # slot = bad ? 2^30 (skipped) : t * NBL + local
            good = _sb((P_MAX, per), nl.int32)
            nisa.tensor_scalar(dst=good, data=bad, op0=nl.subtract, operand0=1, op1=nl.multiply, operand1=-1)
            nisa.tensor_tensor(dst=loc, data1=loc, data2=good, op=nl.multiply)
            nisa.scalar_tensor_tensor(dst=loc, data=bad, op0=nl.multiply, operand0=1 << 30, op1=nl.add, operand1=loc)
            slu = _sb((P_MAX, per), nl.uint32)
            nisa.tensor_copy(dst=slu, src=loc)
            for j in range(per):  # the scatter's vector_offset must be [P, 1]
                mask_writes.append(nisa.dma_copy(
                    dst=flat.ap(pattern=[[1, P_MAX], [1, 1]], offset=0, vector_offset=slu[0:P_MAX, j:j + 1],
                                indirect_dim=0),
                    src=zeros[0:P_MAX, j:j + 1],
                    oob_mode=nisa.oob_mode.skip,
                ))
        if MASK_FENCE:  # one fence after every mask write (hardware semaphore waits), read by the users
            fz = _sb((1, 1))
            fence = nisa.memset(dst=fz, value=0.0)
            fence.depends_on(*mask_writes, kind=nisa.dependency.runtime)
            LAST_MASK_FENCE[0] = fence
    if cand_source:
        nisa.core_barrier(data=mask_sh, cores=(0, 1))
    return positions, new_mask, positions_km


def idx_select_test(qr, widx, wq_b, cos_q, sin_q, idxk_cache, lens, last_blk, chip_group, lane_bases, kl,
                    cand_source, qr2=None, widx2=None, wq_b2=None):
    """Unit-test entry: lane_bases = this rank's [2] lane ids (2 q, 2 q + 1); kl = keys per lane or (keys per lane, tile). With qr2/widx2/wq_b2 a second index layer
    (a candidate user) runs on the same keys with the first layer's candidate mask."""
    reset_trace_names()  # shared-HBM names identical in both programs' traces (the HBM gather's pair buffer)
    prg = nl.program_id(0)
    _AG_CALLS[0] = 0
    LAST_BAD.clear()
    prealloc_gather_tiles(kl, cand_source)

    def run(qr_, widx_, wq_, cand_mask, src):
        qs = _sb((ROWS, QL), nl.bfloat16)
        nisa.dma_copy(dst=qs, src=qr_, **_DMA)
        ws = _sb((ROWS, IDX_H), nl.bfloat16)
        nisa.dma_copy(dst=ws, src=widx_, **_DMA)
        cs = _sb((ROWS, 32)); nisa.dma_copy(dst=cs, src=cos_q, **_DMA)
        ss = _sb((ROWS, 32)); nisa.dma_copy(dst=ss, src=sin_q, **_DMA)
        q_t = idx_query(qs, wq_, cs, ss)
        hw = head_weights(ws)
        return idx_select(q_t, hw, idxk_cache, lens, lane_bases[prg], kl, chip_group, cand_mask=cand_mask,
                          cand_source=src, last_blk=last_blk)

    pos, mask, _ = run(qr, widx, wq_b, None, cand_source)
    outs = []
    o = nl.ndarray((ROWS, 16, 32), dtype=nl.int32, buffer=nl.shared_hbm, name="o_pos")
    if prg == 0:
        nisa.dma_copy(dst=o, src=pos)
    outs.append(o)
    if mask is not None:
        nb = (kl[0] if isinstance(kl, (tuple, list)) else kl) // CAND_BS
        om = nl.ndarray((2, ROWS, nb), dtype=nl.float32, buffer=nl.shared_hbm, name="o_mask")
        nisa.dma_copy(dst=om[prg], src=mask)
        nisa.core_barrier(data=om, cores=(0, 1))
        outs.append(om)
        if qr2 is not None:
            npad = int(__import__("os").environ.get("DSV41_IDX_L2PAD", "0"))
            if npad:  # tests: a dummy SBUF allocation before layer 2 (varies the layout deliberately)
                pt = _sb((P_MAX, npad))
                nisa.memset(dst=pt, value=0.0)
                _PADS.append(pt)
            pos2, _, _ = run(qr2, widx2, wq_b2, mask, False)
            o2 = nl.ndarray((ROWS, 16, 32), dtype=nl.int32, buffer=nl.shared_hbm, name="o_pos2")
            if prg == 0:
                nisa.dma_copy(dst=o2, src=pos2)
            outs.append(o2)
    if GATHER_CHECK and LAST_BAD:  # detector counts [program, lane gather, partition]
        gb = nl.ndarray((2, len(LAST_BAD), P_MAX, 1), dtype=nl.float32, buffer=nl.shared_hbm, name="o_gbad")
        for j, t in enumerate(LAST_BAD):
            nisa.dma_copy(dst=gb[prg][j], src=t)
        nisa.core_barrier(data=gb, cores=(0, 1))
        outs.append(gb)
    if qr2 is not None and mask is not None and __import__("os").environ.get("DSV41_IDX_DBG_L2") == "1":
        d = LAST_DBG[-1]  # layer 2's intermediates, both programs
        for nm in ("lv", "lp", "cv", "cp", "pos"):
            t = d[nm]
            sh = tuple(t.shape)
            od = nl.ndarray((2,) + sh, dtype=t.dtype, buffer=nl.shared_hbm, name=f"o_dbg_{nm}")
            nisa.dma_copy(dst=od[prg], src=t)
            nisa.core_barrier(data=od, cores=(0, 1))
            outs.append(od)
    return tuple(outs)


def idx_select_qtest(qt_in, widx, idxk_cache, lens, chip_group, lane_bases, kl):
    """Unit-test entry (tests/idx_rows_case.py): the selection of 8 rows from a GIVEN index query q_t [128, 2, 128] bf16
    (idx_query's layout) and widx [8, 32] bf16 (weights_proj output: head_weights folds 2^-6), no candidate mask.
    Returns (positions [8, 16, 32] int32 shared HBM, RERANK: flags [128, 1] fp32 = incomplete stage-1 groups)."""
    reset_trace_names()
    prg = nl.program_id(0)
    LAST_FLAGS.clear()
    qt = _sb((P_MAX, 2, P_MAX), nl.bfloat16)
    nisa.dma_copy(dst=qt, src=qt_in, **_DMA)
    ws = _sb((ROWS, IDX_H), nl.bfloat16)
    nisa.dma_copy(dst=ws, src=widx, **_DMA)
    pos, _, _ = idx_select(qt, head_weights(ws), idxk_cache, lens, lane_bases[prg], kl, chip_group)
    o = nl.ndarray((ROWS, 16, 32), dtype=nl.int32, buffer=nl.shared_hbm, name="o_pos")
    if prg == 0:
        nisa.dma_copy(dst=o, src=pos)
    outs = (o,)
    if RERANK:
        of = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.shared_hbm, name="o_flags")
        if prg == 0:
            nisa.dma_copy(dst=of, src=LAST_FLAGS[-1])
        outs = outs + (of,)
    for t in outs:
        nisa.core_barrier(data=t, cores=(0, 1))
    return outs
