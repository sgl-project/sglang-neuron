"""DSv4.1 target-GK head with per-row sampling + optional top-k / top-p (the ``sample_filter`` variant).

``dsv41_head_tail`` = glm53_mtp_greedy_tail (same norm / LM-head / Gumbel-max draw / global argmax, built from its
helpers) plus, when ``filt`` is given, a per-row logit threshold tau applied to the draw score: tokens with
logit < tau are excluded (score - 3e38), so the Gumbel-max draw samples softmax(logits / T) restricted to the kept set
and renormalized -- SGLang's top_k_top_p sampling (keep sorted rank < top_k and exclusive cumulative probability
<= top_p, of the tempered distribution).

tau comes from a pool of the global top POOL logits of each row: every program takes its column half's top POOL
(max8 / match_replace8 rounds) and its tempered partial sum sum exp((l - m_local) / T); the programs' lanes all-gather
them over the vocab group and swap halves, so every program holds 2 * ranks partial pools; their global top POOL gives
the sorted candidates, the partial sums the global normalizer Z, then n = min(top_k, #(exclusive cumsum <= top_p)) and
tau = pool[n - 1]. Exact for top_k <= POOL and nucleus sets inside the pool (a larger nucleus is truncated to the pool,
as sglang_neuron's topk_topp). Rows without a filter (k > POOL and p >= 1) get tau = -3e38: score unchanged (exact).

filt: dict(k=[R, 1] fp32 top_k (POOL + 1 when off), p=[R, 1] fp32 top_p (1 when off)).
"""

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from dsv41gk.nk import mtp_greedy_tail as T_
from dsv41gk.nk import TiledRange
from dsv41gk.nk import div_ceil

P_MAX, F_MAX = T_.P_MAX, T_.F_MAX
POOL = 32
_FILTER_PIPE = 29
_NEG = -3.0e38


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _top_pool(src, rows, cols, k):
    """Sorted (descending) top-k values [rows, k] of src [rows, cols] (k multiple of 8), src untouched."""
    work = _sb((P_MAX, cols))
    nisa.tensor_copy(dst=work[0:rows, 0:cols], src=src[0:rows, 0:cols])
    vals = _sb((P_MAX, k))
    for r in range(k // 8):
        nisa.max8(dst=vals[0:rows, 8 * r:8 * r + 8], src=work[0:rows, 0:cols])
        if r + 1 < k // 8:
            nisa.nc_match_replace8(dst=work[0:rows, 0:cols], data=work[0:rows, 0:cols],
                                   vals=vals[0:rows, 8 * r:8 * r + 8], imm=_NEG)
    return vals


def filter_threshold(logits_sb, rows, cols, inv, filt, group):
    """Per-row tau [P, 1] fp32 (see the module doc)."""
    degree = len(group._value[0])
    W = POOL + 2
    part = _sb((P_MAX, W))
    lv = _top_pool(logits_sb, rows, cols, POOL)
    nisa.tensor_copy(dst=part[0:rows, 0:POOL], src=lv[0:rows, 0:POOL])
    # local tempered mass about the local max: sum exp((l - m) * inv)
    nb = _sb((P_MAX, 1))
    nisa.tensor_tensor(dst=nb[0:rows, 0:1], data1=lv[0:rows, 0:1], data2=inv[0:rows, 0:1], op=nl.multiply)
    nisa.tensor_scalar(dst=nb[0:rows, 0:1], data=nb[0:rows, 0:1], op0=nl.multiply, operand0=-1.0)
    junk = _sb((P_MAX, cols))
    nisa.activation(dst=junk[0:rows, 0:cols], op=nl.exp, data=logits_sb[0:rows, 0:cols], bias=nb[0:rows, 0:1],
                    scale=inv[0:rows, 0:1], reduce_op=nl.add, reduce_res=part[0:rows, POOL:POOL + 1])
    nisa.tensor_copy(dst=part[0:rows, POOL + 1:POOL + 2], src=lv[0:rows, 0:1])
    # this lane's partial pools of every rank, then the peer program's lane
    own = _sb((P_MAX, degree * W))
    ncc.all_gather(srcs=[part[0:rows, 0:W]], dsts=[own[0:rows, 0:degree * W]], replica_group=group, collective_dim=1)
    other = _sb((P_MAX, degree * W))
    peer = 1 - nl.program_id(0)
    nisa.sendrecv(src=own[0:rows, 0:degree * W], dst=other[0:rows, 0:degree * W], send_to_rank=peer,
                  recv_from_rank=peer, pipe_id=_FILTER_PIPE)
    both = _sb((P_MAX, 2, degree * W))
    nisa.tensor_copy(dst=both[0:rows, 0, 0:degree * W], src=own[0:rows, 0:degree * W])
    nisa.tensor_copy(dst=both[0:rows, 1, 0:degree * W], src=other[0:rows, 0:degree * W])
    srcs = both.reshape((P_MAX, 2 * degree, W))
    # global max m and Z = sum_s mass_s * exp((m_s - m) * inv)
    mx = _sb((P_MAX, 2 * degree))
    nisa.tensor_copy(dst=mx[0:rows, 0:2 * degree], src=srcs[0:rows, 0:2 * degree, POOL + 1])
    ms = _sb((P_MAX, 2 * degree))
    nisa.tensor_copy(dst=ms[0:rows, 0:2 * degree], src=srcs[0:rows, 0:2 * degree, POOL])
    m = _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=m[0:rows, 0:1], op=nl.maximum, data=mx[0:rows, 0:2 * degree], axis=1)
    d = _sb((P_MAX, 2 * degree))
    nisa.tensor_tensor(dst=d[0:rows, 0:2 * degree], data1=mx[0:rows, 0:2 * degree],
                       data2=m[0:rows, 0:1].broadcast(1, 2 * degree), op=nl.subtract)
    nisa.activation(dst=d[0:rows, 0:2 * degree], op=nl.exp, data=d[0:rows, 0:2 * degree], scale=inv[0:rows, 0:1])
    nisa.tensor_tensor(dst=d[0:rows, 0:2 * degree], data1=d[0:rows, 0:2 * degree], data2=ms[0:rows, 0:2 * degree],
                       op=nl.multiply)
    z = _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=z[0:rows, 0:1], op=nl.add, data=d[0:rows, 0:2 * degree], axis=1)
    # global sorted pool
    flat = _sb((P_MAX, 2 * degree, POOL))
    nisa.tensor_copy(dst=flat[0:rows, 0:2 * degree, 0:POOL], src=srcs[0:rows, 0:2 * degree, 0:POOL])
    gv = _top_pool(flat.reshape((P_MAX, 2 * degree * POOL)), rows, 2 * degree * POOL, POOL)
    # pool probabilities q_j = exp((gv_j - m) * inv) / Z; inclusive cumsum by sequential adds
    q = _sb((P_MAX, POOL))
    nisa.tensor_tensor(dst=q[0:rows, 0:POOL], data1=gv[0:rows, 0:POOL], data2=m[0:rows, 0:1].broadcast(1, POOL),
                       op=nl.subtract)
    nisa.activation(dst=q[0:rows, 0:POOL], op=nl.exp, data=q[0:rows, 0:POOL], scale=inv[0:rows, 0:1])
    rz = _sb((P_MAX, 1))
    nisa.reciprocal(dst=rz[0:rows, 0:1], data=z[0:rows, 0:1])
    nisa.tensor_scalar(dst=q[0:rows, 0:POOL], data=q[0:rows, 0:POOL], op0=nl.multiply, operand0=rz[0:rows, 0:1])
    ex = _sb((P_MAX, POOL))  # exclusive cumsum
    nisa.memset(dst=ex[0:rows, 0:1], value=0.0)
    for j in range(1, POOL):
        nisa.tensor_tensor(dst=ex[0:rows, j:j + 1], data1=ex[0:rows, j - 1:j], data2=q[0:rows, j - 1:j], op=nl.add)
    keep = _sb((P_MAX, POOL))
    nisa.tensor_scalar(dst=keep[0:rows, 0:POOL], data=ex[0:rows, 0:POOL], op0=nl.less_equal,
                       operand0=filt["p"][0:rows, 0:1])
    npk = _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=npk[0:rows, 0:1], op=nl.add, data=keep[0:rows, 0:POOL], axis=1)
    n = _sb((P_MAX, 1))
    nisa.tensor_tensor(dst=n[0:rows, 0:1], data1=npk[0:rows, 0:1], data2=filt["k"][0:rows, 0:1], op=nl.minimum)
    # tau = gv[n - 1]: one-hot of the column index n - 1
    col = _sb((P_MAX, POOL), nl.int32)
    nisa.iota(col[0:rows, 0:POOL], pattern=[[1, POOL]], offset=1, channel_multiplier=0)
    colf = _sb((P_MAX, POOL))
    nisa.tensor_copy(dst=colf[0:rows, 0:POOL], src=col[0:rows, 0:POOL])
    oh = _sb((P_MAX, POOL))
    nisa.tensor_scalar(dst=oh[0:rows, 0:POOL], data=colf[0:rows, 0:POOL], op0=nl.equal, operand0=n[0:rows, 0:1])
    tv = _sb((P_MAX, POOL))
    nisa.tensor_tensor(dst=tv[0:rows, 0:POOL], data1=oh[0:rows, 0:POOL], data2=gv[0:rows, 0:POOL], op=nl.multiply)
    tau = _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=tau[0:rows, 0:1], op=nl.add, data=tv[0:rows, 0:POOL], axis=1)
    # rows without a filter (k > POOL and p >= 1): tau = -3e38
    on = _sb((P_MAX, 1))
    nisa.tensor_scalar(dst=on[0:rows, 0:1], data=filt["k"][0:rows, 0:1], op0=nl.less, operand0=float(POOL + 1))
    onp = _sb((P_MAX, 1))
    nisa.tensor_scalar(dst=onp[0:rows, 0:1], data=filt["p"][0:rows, 0:1], op0=nl.less, operand0=1.0)
    nisa.tensor_tensor(dst=on[0:rows, 0:1], data1=on[0:rows, 0:1], data2=onp[0:rows, 0:1], op=nl.maximum)
    off = _sb((P_MAX, 1))
    nisa.tensor_scalar(dst=off[0:rows, 0:1], data=on[0:rows, 0:1], op0=nl.multiply, operand0=-1.0, op1=nl.add,
                       operand1=1.0)
    nisa.tensor_tensor(dst=tau[0:rows, 0:1], data1=tau[0:rows, 0:1], data2=on[0:rows, 0:1], op=nl.multiply)
    nisa.scalar_tensor_tensor(dst=tau[0:rows, 0:1], data=off[0:rows, 0:1], op0=nl.multiply, operand0=_NEG,
                              op1=nl.add, operand1=tau[0:rows, 0:1])
    return tau


_MIX_C1, _MIX_C2 = 0x05EBCA6B, 0x42B2AE35


def _mix31_inplace(h, rows, cols):
    """sglang_neuron.sampling._mix31 on a [rows, cols] int32 tile of 31-bit values, in place: h ^= h >> 16;
    h = (h * C1) & 0x7FFFFFFF; h ^= h >> 13; h = (h * C2) & 0x7FFFFFFF; h ^= h >> 16. The products wrap mod 2**32 on
    the Vector engine's tensor_scalar (tools/test_int_hash.py); the 31-bit mask is a left then a (logical) right shift."""
    t = nl.ndarray((P_MAX, cols), dtype=nl.int32, buffer=nl.sbuf)
    for sh, c in ((16, _MIX_C1), (13, _MIX_C2), (16, None)):
        nisa.tensor_scalar(dst=t[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.right_shift, operand0=sh)
        nisa.tensor_tensor(dst=h[0:rows, 0:cols], data1=h[0:rows, 0:cols], data2=t[0:rows, 0:cols], op=nl.bitwise_xor)
        if c is not None:
            nisa.tensor_scalar(dst=h[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.multiply, operand0=c)
            nisa.tensor_scalar(dst=h[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.left_shift, operand0=1)
            nisa.tensor_scalar(dst=h[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.right_shift, operand0=1)


def gumbel_scores(logits_sb, rows: int, cols: int, col0: int, sample: dict):
    """The draw score of sglang_neuron.sampling._tempered_scores on this program's columns: logits * inv + G for
    sampled rows (neg = -1), logits for greedy rows (inv = 1, neg = 0), padded ids -inf (colbias), with
    G = gumbel_noise(row_key, id) = -log(-log(u)), u = ((mix31(key ^ mix31(id ^ salt)) & 0x7FFFFF) + 0.5) / 2**23.
    ``sample``: colhash [1, V_s] int32 = mix31(id ^ salt) and colbias [1, V_s] fp32 of this rank's ids (resident),
    keys [rows, 1] int32 = noise_row_keys(folded seed, position), inv / neg [rows, 1] fp32 (per step)."""
    # colhash / colbias are resident pre-replicated to [P_MAX, V_s] (a partition-broadcast DMA is per-element
    # descriptors): plain contiguous rows
    h = nl.ndarray((P_MAX, cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=h[0:rows, 0:cols], src=sample["colhash"][0:rows, col0:col0 + cols])
    bias = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias[0:rows, 0:cols], src=sample["colbias"][0:rows, col0:col0 + cols])
    key = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=key[0:rows, 0:1], src=sample["keys"][0:rows, 0:1])
    inv = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=inv[0:rows, 0:1], src=sample["inv"][0:rows, 0:1])
    neg = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=neg[0:rows, 0:1], src=sample["neg"][0:rows, 0:1])
    # the row key over the columns: a stride-0 engine read of the [rows, 1] key (a per-partition tensor_scalar operand
    # must be fp32; a free-dim broadcast DMA is per-element descriptors)
    nisa.tensor_tensor(dst=h[0:rows, 0:cols], data1=h[0:rows, 0:cols], data2=key[0:rows, 0:1].broadcast(1, cols),
                       op=nl.bitwise_xor)
    _mix31_inplace(h, rows, cols)
    # low 23 bits -> u in (0, 1) -> -log(u) > 0 -> l2 = log(-log(u)); G = -l2
    nisa.tensor_scalar(dst=h[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.left_shift, operand0=9)
    nisa.tensor_scalar(dst=h[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.right_shift, operand0=9)
    u = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=u[0:rows, 0:cols], src=h[0:rows, 0:cols])
    nisa.tensor_scalar(dst=u[0:rows, 0:cols], data=u[0:rows, 0:cols], op0=nl.add, operand0=0.5,
                       op1=nl.multiply, operand1=1.0 / 8388608.0)
    l1 = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=l1[0:rows, 0:cols], op=nl.log, data=u[0:rows, 0:cols])
    nisa.activation(dst=u[0:rows, 0:cols], op=nl.log, data=l1[0:rows, 0:cols], scale=-1.0)
    lt = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lt[0:rows, 0:cols], data=logits_sb[0:rows, 0:cols], op0=nl.multiply,
                       operand0=inv[0:rows, 0:1])
    score = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=score[0:rows, 0:cols], data=u[0:rows, 0:cols], op0=nl.multiply,
                              operand0=neg[0:rows, 0:1], op1=nl.add, operand1=lt[0:rows, 0:cols])
    nisa.tensor_tensor(dst=score[0:rows, 0:cols], data1=score[0:rows, 0:cols], data2=bias[0:rows, 0:cols], op=nl.add)
    return score


def dsv41_head_tail(hidden_states, gamma, lm_head_weight_t, vocab_base, vocab_replica_group, vocab_size, eps,
                    emit_logits=False, sample=None, logits_out=None, filt=None):
    """The head tail (RMSNorm, LM head on this rank's vocabulary shard, global argmax) built from the library tail's
    stages, with what the GK adds: per-row sampling (``sample``: the Gumbel-max draw of gumbel_scores), the optional
    top-k / top-p filter (``filt``, module doc) and a caller-owned logits output (``logits_out``). LNC2 only.
    Returns (tokens,) or (logits, tokens)."""
    if sample is None and filt is None and logits_out is None:
        return T_.glm53_mtp_greedy_tail(hidden_states=hidden_states, gamma=gamma, lm_head_weight_t=lm_head_weight_t,
                                        vocab_base=vocab_base, vocab_replica_group=vocab_replica_group,
                                        vocab_size=vocab_size, eps=eps, emit_logits=emit_logits)
    T, H = hidden_states.shape
    v_s = lm_head_weight_t.shape[1]
    T_._validate_mtp_greedy_tail(hidden_states, gamma, lm_head_weight_t, vocab_base, vocab_size, T, H, v_s)
    xt, rms = T_._norm_stage(hidden_states, eps, T, H)
    if H % P_MAX == 0 and H // P_MAX <= P_MAX and (H // P_MAX) * T <= F_MAX:
        xt_chunks = T_._transpose_activations_banked(xt, gamma, T, H)
    else:
        xt_chunks = T_._transpose_activations(xt, T_._load_gamma_broadcast(gamma, H, T), T, H)
    cols = v_s // 2  # each LNC2 program computes its half of the shard's columns
    col0 = nl.program_id(0) * cols
    logits_sb = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    for v_tile in TiledRange(cols, F_MAX):
        v0, v_len = v_tile.start_offset, v_tile.size
        acc_ps = nl.ndarray((P_MAX, F_MAX), dtype=nl.float32, buffer=nl.psum)
        for c in range(div_ceil(H, P_MAX)):
            h0 = c * P_MAX
            h_len = min(P_MAX, H - h0)
            w_sb = nl.ndarray((P_MAX, F_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=w_sb[0:h_len, 0:v_len], src=lm_head_weight_t[h0:h0 + h_len, col0 + v0:col0 + v0 + v_len],
                          dge_mode=nisa.dge_mode.none)
            nisa.nc_matmul(dst=acc_ps[0:T, 0:v_len], stationary=xt_chunks[c][0:h_len, 0:T],
                           moving=w_sb[0:h_len, 0:v_len], accumulate=c > 0)
        nisa.tensor_scalar(dst=logits_sb[0:T, v0:v0 + v_len], data=acc_ps[0:T, 0:v_len], op0=nl.multiply,
                           operand0=rms[0:T, 0:1])
    logits = None
    if emit_logits:
        logits = logits_out if logits_out is not None else nl.ndarray((T, v_s), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=logits[0:T, col0:col0 + cols], src=logits_sb[0:T, 0:cols])
    score_sb = gumbel_scores(logits_sb, T, cols, col0, sample) if sample is not None else logits_sb
    if filt is not None:
        _filter_scores(score_sb, logits_sb, T, cols, sample, filt, vocab_replica_group)
    local_max, local_idx = T_._local_argmax(score_sb, vocab_base, T, cols, col0)
    tokens = T_._global_argmax_lnc2(local_max, local_idx, vocab_replica_group, vocab_size, T)
    return (logits, tokens) if emit_logits else (tokens,)


def _filter_scores(score_sb, logits_sb, T, cols, sample, filt, vocab_replica_group):
    """The top-k / top-p filter: tokens below the row's threshold leave the draw (their score becomes -inf)."""
    inv = _sb((P_MAX, 1))
    nisa.dma_copy(dst=inv[0:T, 0:1], src=sample["inv"][0:T, 0:1])
    fk = _sb((P_MAX, 1))
    nisa.dma_copy(dst=fk[0:T, 0:1], src=filt["k"][0:T, 0:1])
    fp = _sb((P_MAX, 1))
    nisa.dma_copy(dst=fp[0:T, 0:1], src=filt["p"][0:T, 0:1])
    tau = filter_threshold(logits_sb, T, cols, inv, dict(k=fk, p=fp), vocab_replica_group)
    low = _sb((P_MAX, cols))
    nisa.tensor_scalar(dst=low[0:T, 0:cols], data=logits_sb[0:T, 0:cols], op0=nl.less, operand0=tau[0:T, 0:1])
    nisa.scalar_tensor_tensor(dst=score_sb[0:T, 0:cols], data=low[0:T, 0:cols], op0=nl.multiply, operand0=_NEG,
                              op1=nl.add, operand1=score_sb[0:T, 0:cols])
