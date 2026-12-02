# SPDX-License-Identifier: Apache-2.0
"""Ergo prefill's prior-page attention with a fixed softmax offset, K-stationary (ERGO_LOOP_KSTAT, off by default).

The global layer's page loop (attn_block.attn_global_loop_oproj_body) runs one non-causal attention of the chunk's
nq L query rows (the 8 heads folded, row r = h L + l) against each earlier page's Tp keys. attention_cte computes each
page with an online row max (the Vector Engine's mask + max pass over every score) and transposes the probabilities
for P.V (DMA transposes): ~1.33 ms a page on one core, PE / Vector / ACT ~80% busy each.

Here the softmax offset is fixed for the whole loop: one value c_T per tile of QT = 512 query rows (the max over the
tile's rows of attn_block._loop_offset's per-row c, which is >= the row's own-chunk max and >= its Cauchy-Schwarz
score bound - CMAX_MARGIN). With no running max nothing is rescaled between pages, so a page adds its unnormalized
[sum_j p_ij v_j | sum_j p_ij] (p = exp(s - c_T)) into an SBUF accumulator, and the scores are produced K-stationary:

    S^T [128 keys, 512 rows] = K_j^T . Q_T^T     (stationary K^T tile, moving Q^T tile; fp32 PSUM)
    P^T = exp(S^T - c_T)                          (ACT activation / Vector nisa.exponential, scalar offset, bf16)
    O_g [128 rows, d + 1] += P^T[:, g] ^T . [V_j | 1]    (P^T is already the stationary operand: no transposes)

so neither the max pass nor the probability transposes run. Changes bytes (vs attention_cte's exp(s - row max)
rounded to bf16, the scores here are the same fp32 values; the probabilities are exp(s - c_T) rounded, and the row
sums add the rounded bf16 probabilities on the PE). A row underflows only for keys below c_T - 87.
"""
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast

P = 128
QT = 512        # query rows per QK matmul (moving free size) and per offset tile
GQ = QT // P    # 128-row groups per q tile


import os as _os

# the fixed-offset loop runs only when every row's own-chunk max is within this of its tile's offset (ERGO_KS_GAP_MAX:
# a probe knob; 1e30 disables the guard)
GAP_MAX = float(_os.environ.get("ERGO_KS_GAP_MAX", "60"))
# probe: ERGO_KS_GAPFLAG=1 at compile time collects each call's max gap (GAP_DBG); the segment's flag output then
# carries 100 x the max over its global layers instead of the MoE flag (kernels/layer.py)
GAP_DBG = [] if _os.environ.get("ERGO_KS_GAPFLAG", "0") == "1" else None


def kstat_setup(q_hbm, cpos, nm0, Tp, sc, tag):
    """Loop-invariant state: Q^T (prescaled by sc, bf16, rows on the free axis), the per-q-tile offsets, the
    zeroed accumulator, the [V | 1] page buffer, and st["ok"] ([1, 1] fp32 on partition 0: 1.0 when the fixed offset
    is safe for every row of the call, else 0.0 and the caller runs the attention_cte loop instead). cpos, nm0: SBUF
    [128, NC] fp32 per-row c and -(own-chunk max) (column h G8 + g, row g 128 + p of head h, NC = nq L / 128).

    Safety: a row's terms are exp(s - c_T) with c_T its tile's offset (the max of its rows' c). If c_T - m0 > GAP_MAX
    for some row (m0 its own-chunk max: one row's large |q| or a sink raised the tile's offset), its own part
    exp(lse0 - c_T) and its page terms could underflow to 0 (0 / 0) or drop terms that matter, so the call falls
    back. Within GAP_MAX the own part is >= e^-60 of the denominator and a dropped key (s < c_T - 87) is >= 27 below
    its row's own max."""
    nq, L, d = q_hbm.shape
    NR = nq * L
    NC = NR // P
    NT = NR // QT
    NKT = Tp // P
    bf16, f32 = nl.bfloat16, nl.float32
    assert d == P and NR % QT == 0 and Tp % 512 == 0, (q_hbm.shape, Tp)
    # Q^T [d, NR], scaled like attention_cte's q prescale ((q sc) rounded to bf16)
    qs = nl.ndarray((P, NC, d), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=qs, src=q_hbm.ap(pattern=[[d, P], [P * d, NC], [1, d]], offset=0))
    qT = nl.ndarray((d, NR), dtype=bf16, buffer=nl.sbuf, name=tag + "_qT")
    for col in range(NC):
        tp = nl.ndarray((d, P), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=qs[:, col, :])
        nisa.activation(dst=qT[:, col * P: (col + 1) * P], op=nl.copy, data=tp, scale=sc)
    # c_T = max over the tile's 512 rows: the 4 columns 4T .. 4T + 3, then across the partitions (GpSimd), then
    # broadcast to every partition (no HBM scratch: a buffer dead before a collective may alias its destination)
    cm = nl.ndarray((P, NT), dtype=f32, buffer=nl.sbuf)
    for t in range(NT):
        nisa.tensor_reduce(dst=cm[:, t: t + 1], op=nl.maximum, data=cpos[:, t * GQ: (t + 1) * GQ], axis=1)
    cr = nl.ndarray((1, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_partition_reduce(dst=cr, op=nl.maximum, data=cm)
    cT = nl.ndarray((P, NT), dtype=f32, buffer=nl.sbuf, name=tag + "_cT")       # c_T on every partition
    stream_shuffle_broadcast(src=cr, dst=cT)
    # gap_T = c_T - min over the tile's rows of m0 = c_T + max over them of -m0; ok = (max_T gap_T <= GAP_MAX)
    nm = nl.ndarray((P, NT), dtype=f32, buffer=nl.sbuf)
    for t in range(NT):
        nisa.tensor_reduce(dst=nm[:, t: t + 1], op=nl.maximum, data=nm0[:, t * GQ: (t + 1) * GQ], axis=1)
    nmr = nl.ndarray((1, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_partition_reduce(dst=nmr, op=nl.maximum, data=nm)
    gap = nl.ndarray((1, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gap, data1=cr, data2=nmr, op=nl.add)
    gmax = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=gap, axis=1)
    ok = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf, name=tag + "_ok")
    nisa.tensor_scalar(dst=ok, data=gmax, op0=nl.less_equal, operand0=GAP_MAX)
    if GAP_DBG is not None:
        GAP_DBG.append(gmax)
    nT = nl.ndarray((P, NT), dtype=f32, buffer=nl.sbuf, name=tag + "_nT")       # -c_T (the ACT bias)
    nisa.tensor_scalar(dst=nT, data=cT, op0=nl.multiply, operand0=-1.0)
    acc = nl.ndarray((P, NC, d + 1), dtype=f32, buffer=nl.sbuf, name=tag + "_acc")
    nisa.memset(acc, 0.0)
    vb = nl.ndarray((P, NKT, d + 1), dtype=bf16, buffer=nl.sbuf, name=tag + "_vb")
    nisa.memset(vb[:, :, d: d + 1], 1.0)
    kT = nl.ndarray((d, Tp), dtype=bf16, buffer=nl.sbuf, name=tag + "_kT")
    return dict(ok=ok, qT=qT, cT=cT, nT=nT, acc=acc, vb=vb, kT=kT, NR=NR, NC=NC, NT=NT, NKT=NKT, d=d, Tp=Tp)


def kstat_page(st, kpc, vpc, depth=2, vexp=True, nsb=4, npb=5):
    """One page: kpc / vpc [1, Tp, d] bf16 HBM (token-major) -> st["acc"] += [sum p v | sum p]."""
    qT, cT, nT, acc, vb, kT = st["qT"], st["cT"], st["nT"], st["acc"], st["vb"], st["kT"]
    NT, NKT, d, Tp = st["NT"], st["NKT"], st["d"], st["Tp"]
    bf16, f32 = nl.bfloat16, nl.float32
    # [V | 1]: token 128 t + p of the page on partition p, tile t
    VCH = 8
    for t0 in range(0, NKT, VCH):
        nisa.dma_copy(dst=vb[:, t0: t0 + VCH, 0: d],
                      src=vpc.ap(pattern=[[d, P], [P * d, VCH], [1, d]], offset=t0 * P * d))
    # K^T [d, Tp]
    for k0 in range(0, Tp, 512):
        nisa.dma_transpose(dst=kT.ap([[Tp, d], [1, 1], [1, 1], [1, 512]], offset=k0),
                           src=kpc.ap([[d, 512], [1, 1], [1, 1], [1, d]], offset=k0 * d))
    steps = [(t, j) for t in range(NT) for j in range(NKT)]
    n = len(steps)
    sbanks = [nl.ndarray((P, QT), dtype=f32, buffer=nl.psum, address=(0, b * 2048)) for b in range(nsb)]
    obanks = []          # [parity][group] -> [128 rows, d + 1] fp32, two groups a bank (1 KiB apart)
    for par in range(2):
        obanks.append([nl.ndarray((P, d + 1), dtype=f32, buffer=nl.psum,
                                  address=(0, (nsb + 2 * par + g // 2) * 2048 + (g % 2) * 1024))
                       for g in range(GQ)])
    pbuf = nl.ndarray((P, npb, QT), dtype=bf16, buffer=nl.sbuf)

    def qk(s):
        t, j = steps[s]
        sp = sbanks[s % nsb]
        # accumulate=False: the bank is reused every nsb steps (None would accumulate onto the previous scores)
        nisa.nc_matmul(dst=sp, stationary=kT[:, j * P: (j + 1) * P], moving=qT[:, t * QT: (t + 1) * QT],
                       accumulate=False)
        pb = pbuf[:, s % npb, :]
        if vexp and j % 2 == 1:
            nisa.exponential(dst=pb, src=sp, max_value=cT[:, t: t + 1])
        else:
            nisa.activation(dst=pb, op=nl.exp, data=sp, bias=nT[:, t: t + 1], scale=1.0)

    def pv(s):
        t, j = steps[s]
        ob = obanks[t % 2]
        for g in range(GQ):
            nisa.nc_matmul(dst=ob[g], stationary=pbuf[:, s % npb, g * P: (g + 1) * P], moving=vb[:, j, :],
                           accumulate=j > 0)
        if j == NKT - 1:
            for g in range(GQ):
                col = t * GQ + g
                nisa.tensor_tensor(dst=acc[:, col, :], data1=acc[:, col, :], data2=ob[g], op=nl.add)

    for s in range(min(depth, n)):
        qk(s)
    for s in range(n):
        if s + depth < n:
            qk(s + depth)
        pv(s)


def kstat_finish(st, A, Mh, Sh, nq, G8):
    """Fold the chunk's own (causal) part in and leave A / Sh in the page loop's form (attn = A / Sh): A [nq, L, d]
    fp32 HBM holds the causal call's normalized output, Mh [128, NC] its log-sum-exp. With w0 = exp(lse0 - c):
    A <- A w0 + acc[:, :, :d], Sh <- w0 + acc[:, :, d]."""
    cT, acc, d = st["cT"], st["acc"], st["d"]
    NC = nq * G8
    f32 = nl.float32
    lse = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lse, src=Mh)
    w0 = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
    for col in range(NC):
        t = col // GQ
        nisa.activation(dst=w0[:, col: col + 1], op=nl.exp, data=lse[:, col: col + 1], bias=st["nT"][:, t: t + 1],
                        scale=1.0)
    S2 = nl.ndarray((P, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=S2, data1=w0, data2=acc[:, :, d], op=nl.add)
    # floor: a row inside the guard has S >= w0 >= e^-60 (~9e-27), so only a row left out of the guard's min (q = 0)
    # can reach it; it then comes out finite (~0) instead of 0 / 0
    nisa.tensor_scalar(dst=S2, data=S2, op0=nl.maximum, operand0=1e-30)
    nisa.dma_copy(dst=Sh, src=S2)
    for h in range(nq):
        for g in range(G8):
            col = h * G8 + g
            At = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=At, src=A[h, g * P: (g + 1) * P, :])
            nisa.scalar_tensor_tensor(dst=At, data=At, op0=nl.multiply, operand0=w0[:, col: col + 1], op1=nl.add,
                                      operand1=acc[:, col, 0: d])
            nisa.dma_copy(dst=A[h, g * P: (g + 1) * P, :], src=At)
