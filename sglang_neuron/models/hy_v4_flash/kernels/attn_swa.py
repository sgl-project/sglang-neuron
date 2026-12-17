# SPDX-License-Identifier: Apache-2.0
"""Hy4-Flash's decode attention half of a sliding layer in one NKI kernel: from the residual streams to this rank's
partial of the attention output, the iHC post weights and the rows' MLA rows (attention.Attention.decode, sliding).

Per layer and rank, for T <= 128 decode rows and the rank's ``h`` heads (2 at TP32):
  iHC mix (common.hc_mix), input_layernorm
  -> q_a, q_a_layernorm, q_b; kv_a, kv_a_layernorm on the latent; interleaved RoPE of the query's and the key's last
     64 channels (x cos + (x @ Pm) sin, Pm the pair swap with the sign: no strided access)
  -> the absorbed query (q_nope @ w_uk) and the sigmoid output gate
  -> per row: its window's keys, a DMA a page from the pool at the page its table names (a register offset; the
     graph's gather of the pages copied them through HBM first, and per-partition gathers were software-DGE DMAs, a
     notification each, that overflowed the runtime's notification queue at 64 rows, NRT_EXEC_SW_NQ_OVERFLOW),
     the keys transposed on the PE, the scores of the row's heads by matmuls (queries stationary, 512 keys a matmul),
     the window mask (positions after the window's start and before the row's own), softmax with the head's sink and
     the row's own key (its MLA row from SBUF: the pool's copy is written after the kernel), the probabilities
     transposed on the PE and the attended latent by a matmul (_attend, shared with attn_gathered: a sparse layer's
     chosen keys with a [T, K] additive mask)
  -> w_uv, the gate, o_proj: this rank's partial [T, H] for the all-reduce
Outputs: the partial [T, H] bf16, post [T, hc] fp32, the rows' MLA rows [T, 576] bf16 (the caller writes them to
the pool). The two programs of a logical core split the rows of the attention and the columns of o_proj; both run the
projections before (common.hc_mix and the q / kv path).

Inputs (this rank's shapes at TP32: H 3072, hc 4, q_lora 1024, h 2, nope 192, rope 64, v 256, latent 512):
  streams [T, hc, H] bf16; fn_hi / fn_lo [hc H, 2 hc] bf16; hc_base [1, 2 hc]; hc_scale [1, 2] fp32; ln_w [1, H]
  q_a [H, q_lora]; qa_ln [1, q_lora]; q_b [q_lora, h x (nope + rope)]; kv_a [H, latent + rope]; kv_ln [1, latent]
  w_uk [h, nope, latent]; w_uvT [h, latent, v]; gate_w [H, h x v]; o_w [h x v, H] (bf16); sinks [1, h] fp32
  cos / sin [T, rope] fp32, each frequency on both channels of its pair; pm [rope, rope] bf16
  keys, vals [T, blocks x 128, (latent + rope) / 2] (bf16 or FP8): each row's window pages of the pool gathered (the K
  half and the V half of each slot's MLA row), the graph's page gathers; first [T, 1] fp32, the position of each
  one's first slot;
  pos [T, 1] fp32, each row's position"""

import nki
import nki.isa as nisa
import nki.language as nl

from sglang_neuron.models.hy_v4_flash.kernels import common

P = 128
NEG = -1.0e30


def _rope(x, T: int, n: int, cos, sin, pmT):
    """[128, n] fp32 of the interleaved RoPE of ``x`` [128, n] bf16 (n = 64 a head, several heads side by side):
    x cos + (x @ Pm) sin."""
    xT = common.transpose(x, T, n, nl.bfloat16)
    sw = nl.ndarray((P, n), dtype=nl.float32, buffer=nl.sbuf)
    R = 64
    for c in range(n // R):
        ps = nl.ndarray((P, R), dtype=nl.float32, buffer=nl.psum)
        t, off = (c * R) // P, (c * R) % P
        nisa.nc_matmul(dst=ps[0:T, 0:R], stationary=xT[off:off + R, t, 0:T], moving=pmT[0:R, 0:R])
        nisa.tensor_copy(dst=sw[0:T, c * R:(c + 1) * R], src=ps[0:T, 0:R])
    out = nl.ndarray((P, n), dtype=nl.float32, buffer=nl.sbuf)
    for c in range(n // R):
        a = nl.ndarray((P, R), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(a[0:T, 0:R], x[0:T, c * R:(c + 1) * R], cos[0:T, 0:R], nl.multiply)
        b = nl.ndarray((P, R), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(b[0:T, 0:R], sw[0:T, c * R:(c + 1) * R], sin[0:T, 0:R], nl.multiply)
        nisa.tensor_tensor(out[0:T, c * R:(c + 1) * R], a[0:T, 0:R], b[0:T, 0:R], nl.add)
    return out


def _heads(xT, qrT, q_b, kv_a, kv_ln, w_uk, gate_w, cos, sin, pm, T: int, eps: float, name: str):
    """(the rows' queries [128, h x 576] bf16 ([latent | rope] a head), their MLA rows [128, 576] bf16, the sigmoid
    gate [128, h x v] fp32) of the normed input ``xT`` and q_resid ``qrT``
    (transposed); the MLA rows stored to ``name`` [T, 576] in shared HBM."""
    h, NOPE, LAT = w_uk.shape
    QD = q_b.shape[1] // h
    ROPE = QD - NOPE
    KD = LAT + ROPE
    V = gate_w.shape[1] // h
    n_prg = nl.num_programs(axes=0)
    pid = nl.program_id(axis=0)
    q = common.project(qrT, T, q_b, nl.bfloat16)  # [T, h x QD]
    cs = nl.ndarray((P, ROPE), dtype=nl.float32, buffer=nl.sbuf)
    sn = nl.ndarray((P, ROPE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs[0:T, 0:ROPE], src=cos)
    nisa.dma_copy(dst=sn[0:T, 0:ROPE], src=sin)
    pmT = nl.ndarray((P, ROPE), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=pmT[0:ROPE, 0:ROPE], src=pm)
    # the row's queries, a head after the other: [latent | rope] in bf16, as the graph's einsums take them
    qcat = nl.ndarray((P, h * KD), dtype=nl.bfloat16, buffer=nl.sbuf)
    for i in range(h):
        qrope_in = nl.ndarray((P, ROPE), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qrope_in[0:T, 0:ROPE], src=q[0:T, i * QD + NOPE:(i + 1) * QD])
        qrope = _rope(qrope_in, T, ROPE, cs, sn, pmT)
        nisa.tensor_copy(dst=qcat[0:T, i * KD + LAT:(i + 1) * KD], src=qrope[0:T, 0:ROPE])
        qn = nl.ndarray((P, NOPE), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qn[0:T, 0:NOPE], src=q[0:T, i * QD:i * QD + NOPE])
        qnT = common.transpose(qn, T, NOPE, nl.bfloat16)
        ql = common.project(qnT, T, w_uk.reshape((h * NOPE, LAT)), nl.bfloat16, row0=i * NOPE, rows=NOPE)
        nisa.tensor_copy(dst=qcat[0:T, i * KD:i * KD + LAT], src=ql[0:T, 0:LAT])

    # ---- the rows' MLA rows: kv_a, the latent's norm, the key's RoPE ----
    ckv = common.project(xT, T, kv_a, nl.bfloat16)  # [T, KD]
    lat_in = nl.ndarray((P, LAT), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lat_in[0:T, 0:LAT], src=ckv[0:T, 0:LAT])
    kl = common.rms_norm(lat_in, T, LAT, kv_ln, eps)
    kr_in = nl.ndarray((P, ROPE), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kr_in[0:T, 0:ROPE], src=ckv[0:T, LAT:KD])
    kr = _rope(kr_in, T, ROPE, cs, sn, pmT)
    own = nl.ndarray((P, KD), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=own[0:T, 0:LAT], src=kl[0:T, 0:LAT])
    nisa.tensor_copy(dst=own[0:T, LAT:KD], src=kr[0:T, 0:ROPE])
    # both programs hold the same rows: each stores its share of the columns
    rows_out = nl.ndarray((T, KD), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=name)
    KH = KD // n_prg
    nisa.dma_copy(dst=rows_out.ap(pattern=[[KD, T], [1, KH]], offset=pid * KH),
                  src=own[0:T, pid * KH:(pid + 1) * KH])
    # ---- the output gate ----
    gl = common.project(xT, T, gate_w, nl.bfloat16)
    gs = nl.ndarray((P, h * V), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=gs[0:T, 0:h * V], op=nl.sigmoid, data=gl[0:T, 0:h * V])

    return qcat, own, gs, rows_out



def gathered_rows(keys_hbm, vals_hbm):
    """_attend's ``load_row`` of keys gathered before the kernel: ``keys_hbm`` and ``vals_hbm`` [T, NB x 128, 288],
    the K and V halves of each row's MLA rows, one DMA a half."""
    HALF = keys_hbm.shape[-1]
    NB = keys_hbm.shape[1] // P

    def load(r, kraw):
        for src, c0 in ((keys_hbm, 0), (vals_hbm, HALF)):
            nisa.dma_copy(dst=kraw[0:P, 0:NB, c0:c0 + HALF],
                          src=src.ap(pattern=[[HALF, P], [P * HALF, NB], [1, HALF]], offset=r * NB * P * HALF),
                          dge_mode=nisa.dge_mode.hwdge)
    return load


def pool_pages(k_pool, v_pool, table, T: int):
    """_attend's ``load_row`` straight from the pool's pages: ``k_pool`` and ``v_pool`` [pages, 128 x 288] (the K and
    V halves), ``table`` [T, NB] int32 each row's pages (whole, in order; no -1). One DMA a page and half, at the page
    the row's table names (a register offset): the graph's gather of the pages was a copy of them through HBM, about
    a third of a sliding layer at 64 rows."""
    HALF = k_pool.shape[1] // P
    NB = table.shape[1]
    tbl = nl.ndarray((1, T * NB), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tbl[0:1, 0:T * NB], src=table.reshape((1, T * NB)))

    def load(r, kraw):
        for j in range(NB):
            page = tbl[0:1, r * NB + j:r * NB + j + 1]
            for src, c0 in ((k_pool, 0), (v_pool, HALF)):
                nisa.dma_copy(dst=kraw[0:P, j, c0:c0 + HALF],
                              src=src.ap(pattern=[[HALF, P], [1, HALF]], offset=0, scalar_offset=page,
                                         indirect_dim=0))
    return load


def _attend(q_sb, own, sinks, load_row, kdtype, HALF: int, bias_row, T: int, NB: int, scale: float, name: str,
            rope: int = 64):
    """[T, h x latent] bf16 in shared HBM (``name``) of each row's attention over its keys (``load_row(r, kraw)``
    fills kraw [128, NB, 576] ``kdtype``, key j x 128 + p at [p, j], with the row's MLA rows), the row's own key
    from ``own`` [128, 576] (None: the gathered keys hold it) and the head's sink in the softmax; the two programs split
    the rows. The scores and the softmax run on the heads' partitions: each row's keys transposed on the tensor engine
    (the contraction dim on the partitions), the scores of both heads one matmul a 512-key group against the
    transposed queries, the softmax along the free dim, the probabilities transposed back for the value matmul (the
    vector engine's per-head products of every [128, 576] key tile took twice as long at 64 rows).

    ``bias_row(r)`` is row r's additive mask [128, NB x 128] fp32 (heads' partitions), key j x 128 + p at column
    j x 128 + p."""
    h = sinks.shape[1]
    KD = 2 * HALF
    LAT = KD - rope
    K = NB * P
    NC = (KD + P - 1) // P
    G = 512
    n_prg = nl.num_programs(axes=0)
    pid = nl.program_id(axis=0)
    sk = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sk[0:h, 0:1], src=sinks.ap(pattern=[[1, h], [1, 1]], offset=0))
    row_ids = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(row_ids[0:P, 0:P], pattern=[[0, P]], offset=0, channel_multiplier=1)
    # every row's queries (and own MLA rows) transposed: [d chunk on the partitions, chunk, row, head]
    qT = nl.ndarray((P, NC, T, h), dtype=nl.bfloat16, buffer=nl.sbuf)
    for i in range(h):
        for c in range(NC):
            c0 = c * P
            cw = min(P, KD - c0)
            tp = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:cw, 0:T], data=q_sb[0:T, i * KD + c0:i * KD + c0 + cw])
            nisa.tensor_copy(dst=qT[0:cw, c, 0:T, i], src=tp[0:cw, 0:T])
    if own is not None:
        ownT = nl.ndarray((P, NC, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        for c in range(NC):
            c0 = c * P
            cw = min(P, KD - c0)
            tp = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:cw, 0:T], data=own[0:T, c0:c0 + cw])
            nisa.tensor_copy(dst=ownT[0:cw, c, 0:T], src=tp[0:cw, 0:T])
    att = nl.ndarray((T, h * LAT), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=name)
    for r in range(pid, T, n_prg):
        kraw = nl.ndarray((P, NB, KD), dtype=kdtype, buffer=nl.sbuf)
        load_row(r, kraw)
        keys = nl.ndarray((P, NB, KD), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=keys[0:P, 0:NB, 0:KD], src=kraw[0:P, 0:NB, 0:KD], engine=nisa.gpsimd_engine)
        # the keys transposed: [d chunk on the partitions, chunk, key]
        kT = nl.ndarray((P, NC, K), dtype=nl.bfloat16, buffer=nl.sbuf)
        for c in range(NC):
            c0 = c * P
            cw = min(P, KD - c0)
            for g0 in range(0, NB, G // P):
                gn = min(G // P, NB - g0)
                tp = nl.ndarray((P, G), dtype=nl.bfloat16, buffer=nl.psum)
                for jj in range(gn):
                    nisa.nc_transpose(dst=tp[0:cw, jj * P:(jj + 1) * P], data=keys[0:P, g0 + jj, c0:c0 + cw])
                eng = nisa.vector_engine if (c + g0) % 2 == 0 else nisa.scalar_engine
                nisa.tensor_copy(dst=kT[0:cw, c, g0 * P:(g0 + gn) * P], src=tp[0:cw, 0:gn * P], engine=eng)
        # the scores of the heads [h, K]: scale x q . k + the row's mask
        bias = bias_row(r)
        sc = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
        for k0 in range(0, K, G):
            kw = min(G, K - k0)
            ps = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.psum)
            for c in range(NC):
                cw = min(P, KD - c * P)
                nisa.nc_matmul(dst=ps[0:h, 0:kw], stationary=qT[0:cw, c, r, 0:h], moving=kT[0:cw, c, k0:k0 + kw])
            nisa.scalar_tensor_tensor(dst=sc[0:h, k0:k0 + kw], data=ps[0:h, 0:kw], op0=nl.multiply, operand0=scale,
                                      op1=nl.add, operand1=bias[0:h, k0:k0 + kw])
        # the max over the keys, the sink and the own score
        m = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(m[0:h, 0:1], op=nl.maximum, data=sc[0:h, 0:K], axis=1, keepdims=True)
        nisa.tensor_tensor(m[0:h, 0:1], m[0:h, 0:1], sk[0:h, 0:1], nl.maximum)
        if own is not None:
            so = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
            for c in range(NC):
                cw = min(P, KD - c * P)
                nisa.nc_matmul(dst=so[0:h, 0:1], stationary=qT[0:cw, c, r, 0:h], moving=ownT[0:cw, c, r:r + 1])
            nisa.tensor_scalar(dst=m[0:h, 1:2], data=so[0:h, 0:1], op0=nl.multiply, operand0=scale)
            nisa.tensor_tensor(m[0:h, 0:1], m[0:h, 0:1], m[0:h, 1:2], nl.maximum)
        negm = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=negm[0:h, 0:1], data=m[0:h, 0:1], op0=nl.multiply, operand0=-1.0)
        # the probabilities and the sink's and the own key's exp(s - m)
        pr = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=pr[0:h, 0:K], op=nl.exp, data=sc[0:h, 0:K], bias=negm[0:h, 0:1])
        prb = nl.ndarray((P, K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=prb[0:h, 0:K], src=pr[0:h, 0:K])
        ex = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ex[0:h, 0:1], src=sk[0:h, 0:1])
        if own is not None:
            nisa.tensor_copy(dst=ex[0:h, 1:2], src=m[0:h, 1:2])
        nisa.activation(dst=ex[0:h, 0:2], op=nl.exp, data=ex[0:h, 0:2], bias=negm[0:h, 0:1])
        # the denominator from the bf16 probabilities, as the graph's (they are what the values are weighted by)
        dsum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dsum[0:h, 0:1], op=nl.add, data=prb[0:h, 0:K], axis=1, keepdims=True)
        nisa.tensor_tensor(dsum[0:h, 0:1], dsum[0:h, 0:1], ex[0:h, 0:1], nl.add)
        if own is not None:
            nisa.tensor_tensor(dsum[0:h, 0:1], dsum[0:h, 0:1], ex[0:h, 1:2], nl.add)
        rden = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rden[0:h, 0:1], data=dsum[0:h, 0:1])
        # the probabilities back on the keys' partitions, then the attended latent of both heads [h, latent]
        # (each transpose into a PSUM tile of its own: at an offset inside one tile the server's compile refused the
        # matmul, NCC_IINAR001 s3d3_mm_check_dst_tensor, though a lone kernel compiled)
        pT = nl.ndarray((P, NB * h), dtype=nl.bfloat16, buffer=nl.sbuf)
        for j in range(NB):
            pT_ps = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=pT_ps[0:P, 0:h], data=prb[0:h, j * P:(j + 1) * P])
            nisa.tensor_copy(dst=pT[0:P, j * h:(j + 1) * h], src=pT_ps[0:P, 0:h])
        av = nl.ndarray((P, LAT), dtype=nl.float32, buffer=nl.psum)
        for j in range(NB):
            nisa.nc_matmul(dst=av[0:h, 0:LAT], stationary=pT[0:P, j * h:(j + 1) * h], moving=keys[0:P, j, 0:LAT])
        o_row = nl.ndarray((P, LAT), dtype=nl.float32, buffer=nl.sbuf)
        if own is not None:
            # the own MLA row on the heads' partitions, weighted by its bf16 probability
            sel = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=sel[0:T, 0:h], data=row_ids[0:T, 0:h], op0=nl.equal, operand0=float(r))
            own_ps = nl.ndarray((P, LAT), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=own_ps[0:h, 0:LAT], stationary=sel[0:T, 0:h], moving=own[0:T, 0:LAT])
            own_lat = nl.ndarray((P, LAT), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=own_lat[0:h, 0:LAT], src=own_ps[0:h, 0:LAT])
            exb = nl.ndarray((P, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=exb[0:h, 0:1], src=ex[0:h, 1:2])
            nisa.scalar_tensor_tensor(dst=o_row[0:h, 0:LAT], data=own_lat[0:h, 0:LAT], op0=nl.multiply,
                                      operand0=exb[0:h, 0:1], op1=nl.add, operand1=av[0:h, 0:LAT])
        else:
            nisa.tensor_copy(dst=o_row[0:h, 0:LAT], src=av[0:h, 0:LAT])
        o_b = nl.ndarray((P, LAT), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=o_b[0:h, 0:LAT], data=o_row[0:h, 0:LAT], op0=nl.multiply, operand0=rden[0:h, 0:1])
        nisa.dma_copy(dst=att.ap(pattern=[[LAT, h], [1, LAT]], offset=r * h * LAT), src=o_b[0:h, 0:LAT])
    if n_prg > 1:
        nisa.core_barrier(data=att, cores=(0, 1))
    return att


def _output(att, gs, w_uvT, o_w, T: int):
    """[128, H / programs] bf16 (rows 0 .. T - 1) of this program's columns of o_proj(w_uv(att) x gate)."""
    h, LAT, V = w_uvT.shape
    H = o_w.shape[1]
    n_prg = nl.num_programs(axes=0)
    pid = nl.program_id(axis=0)
    HH = H // n_prg
    h0 = pid * HH
    at = nl.ndarray((P, h * LAT), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=at[0:T, 0:h * LAT], src=att)
    vals = nl.ndarray((P, h * V), dtype=nl.bfloat16, buffer=nl.sbuf)
    for i in range(h):
        ai = nl.ndarray((P, LAT), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ai[0:T, 0:LAT], src=at[0:T, i * LAT:(i + 1) * LAT])
        aT = common.transpose(ai, T, LAT, nl.bfloat16)
        vi = common.project(aT, T, w_uvT.reshape((h * LAT, V)), nl.bfloat16, row0=i * LAT, rows=LAT)
        vg = nl.ndarray((P, V), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(vg[0:T, 0:V], vi[0:T, 0:V], gs[0:T, i * V:(i + 1) * V], nl.multiply)
        nisa.tensor_copy(dst=vals[0:T, i * V:(i + 1) * V], src=vg[0:T, 0:V])
    vT = common.transpose(vals, T, h * V, nl.bfloat16)
    part = common.project(vT, T, o_w, nl.bfloat16, col0=h0, cols=HH)
    return part


@nki.jit
def attn_swa(streams, fn_hi, fn_lo, hc_base, hc_scale, ln_w, q_a, qa_ln, q_b, kv_a, kv_ln, w_uk, w_uvT, gate_w, o_w,
             sinks, cos, sin, pm, k_pool, v_pool, table, first, pos, eps=1e-5, hc_eps=1e-6, hc_mag=2.0, scale=1.0,
             window=512):
    T, HC, H = streams.shape
    QL = q_a.shape[1]
    NB = table.shape[1]
    n_prg = nl.num_programs(axes=0)
    pid = nl.program_id(axis=0)
    HH = H // n_prg
    h0 = pid * HH

    # ---- iHC mix, input_layernorm, q_a and its norm ----
    _, post, xb = common.hc_mix(streams, fn_hi, fn_lo, hc_base, hc_scale, T, eps, hc_eps, hc_mag)
    xn = common.rms_norm(xb, T, H, ln_w, eps)
    xT = common.transpose(xn, T, H, nl.bfloat16)
    qa = common.project(xT, T, q_a, nl.bfloat16)
    qr = common.rms_norm(qa, T, QL, qa_ln, eps)
    qrT = common.transpose(qr, T, QL, nl.bfloat16)
    qcat, own, gs, rows_out = _heads(xT, qrT, q_b, kv_a, kv_ln, w_uk, gate_w, cos, sin, pm, T, eps, "attn_swa_rows")

    # ---- per row: the window's attention ----
    fa = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    pa = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=fa[0:P, 0:T], src=first.reshape((1, T)).ap(pattern=[[0, P], [1, T]], offset=0))
    nisa.dma_copy(dst=pa[0:P, 0:T], src=pos.reshape((1, T)).ap(pattern=[[0, P], [1, T]], offset=0))
    K = NB * P
    kpos = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(kpos[0:P, 0:K], pattern=[[1, K]], offset=0, channel_multiplier=0)

    def window_bias(r):
        # the slots after the window's start and before the row's own (its own key comes from its MLA row)
        hh = sinks.shape[1]
        kp = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=kp[0:hh, 0:K], data=kpos[0:hh, 0:K], op0=nl.add, operand0=fa[0:hh, r:r + 1])
        lo = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lo[0:hh, 0:1], data=pa[0:hh, r:r + 1], op0=nl.subtract, operand0=float(window))
        m1 = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=m1[0:hh, 0:K], data=kp[0:hh, 0:K], op0=nl.less, operand0=pa[0:hh, r:r + 1])
        m2 = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=m2[0:hh, 0:K], data=kp[0:hh, 0:K], op0=nl.greater, operand0=lo[0:hh, 0:1])
        b = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(b[0:hh, 0:K], m1[0:hh, 0:K], m2[0:hh, 0:K], nl.multiply)
        nisa.tensor_scalar(dst=b[0:hh, 0:K], data=b[0:hh, 0:K], op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                           operand1=-NEG)
        return b

    att = _attend(qcat, own, sinks, pool_pages(k_pool, v_pool, table, T), k_pool.dtype, k_pool.shape[1] // P,
                  window_bias, T, NB, scale, "attn_swa_attended")
    part = _output(att, gs, w_uvT, o_w, T)
    out = nl.ndarray((T, H), dtype=streams.dtype, buffer=nl.shared_hbm, name="attn_swa_out")
    nisa.dma_copy(dst=out.ap(pattern=[[H, T], [1, HH]], offset=h0), src=part[0:T, 0:HH])
    post_out = common.store_post(post, T, HC, "attn_swa_post")
    return out, post_out, rows_out



@nki.jit
def attn_gathered(qcat, keys, vals, bias, sinks, scale=1.0):
    """A sparse layer's decode attention over each row's gathered keys: [T, h x latent] bf16 of the attended latents.

    qcat [T, h x 576] bf16 (each head's absorbed query then its RoPE part); keys, vals [T, NB x 128, 288] (bf16 or
    FP8): the K and V halves of each row's chosen groups' MLA rows, the graph's gathers (the step's own row written
    before them); bias [T, NB x 128] fp32, 0 or NEG for each row's keys; sinks [1, h] fp32. The scores and the softmax
    with the head's sink as attn_swa's, without a separate own key."""
    T = qcat.shape[0]
    NB = keys.shape[1] // P
    assert keys.shape[1] == NB * P, f"{keys.shape[1]} keys a row: pad them to whole tiles of {P}"
    q_sb = nl.ndarray((P, qcat.shape[1]), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_sb[0:T, 0:qcat.shape[1]], src=qcat)
    K = NB * P
    h = sinks.shape[1]

    def row_bias(r):
        b = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=b[0:h, 0:K], src=bias.ap(pattern=[[0, h], [1, K]], offset=r * K))
        return b

    return _attend(q_sb, None, sinks, gathered_rows(keys, vals), keys.dtype, keys.shape[-1], row_bias, T, NB, scale,
                   "attn_gathered_out")
