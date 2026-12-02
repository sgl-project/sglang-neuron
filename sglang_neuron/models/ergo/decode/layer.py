# SPDX-License-Identifier: Apache-2.0
"""One Ergo decoder layer for a decode / speculative-verify step on the 128 ranks of a trn3.48xlarge (NKI, LNC1).

A step has Bp = 8 Tr token rows (R requests x S tokens, rows b = S i + t; rows >= R S are padding). Tr (1, 2, 4, 8
or 16) is compile-time, the smallest block holding the step's rows (step_tr), so every collective and row pass moves
Bp rows, not 128. Every device holds every row: rank (d, j) owns rows j Tr .. j Tr + Tr - 1 of the fp32 residual,
identical on all 16 devices (the devices run the same row work; only the global-attention KV and the routed experts are split across
devices). Per layer:

attention:  xn = bf16(rms(h))                          own rows
            x_blk = all_gather[device](xn)             all Bp rows
            q, k, v = attn_proj(x_blk) on KV head j    (decode/proj.py: device-split QKV, then norm / RoPE)
            attention (decode/attn.py): global = DCP16 partials over the head group + current block;
                                        local  = the per-request ring + current block (no collective)
            o = o_proj partial (fp32); a = reduce_scatter[device](o) -> own rows; h1 = gres(rms(a), h)
ffn:        x2 = bf16(rms(h1)); meta = router(x2)     own rows
            x2_blk, mg = all_gather[device](x2, meta)  (pad rows' routes removed)
  MoE       shared: TP8 partial -> reduce_scatter[device] -> rms(shared scale)
            routed: moe_device_body (the device's 16 experts, I / H slices of rank j) -> e [Bp, H-slice j]
                    all_to_all[device] -> own rows; their sum over the 16 devices (all_gather[head group] + a
                    device-order sum: kernels/fixed_order.py)
  dense     TP8 partial -> reduce_scatter[device]
            h2 = gres(rms(f), h1)

Byte-moving collectives use uint8 views (a 4-byte all_gather is not byte-exact on trn3); the reductions are fp32.
"""
import os as _os

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ..kernels.fixed_order import ar_fixed
from ..kernels.layer import _bc_row, _copy_hbm, _u8
from ..kernels.moe_device import moe_device_body
from ..kernels.moe_lists import _zero_hbm
from ..kernels.router import NMETA, TOPK, router_meta
from .attn import LOC_PREFETCH, build_biases, decode_attention, local_prefetch, store_ns
from .moe import moe_decode_body
from .moe_tp import moe_tp_body
from .proj import ffn_split, oproj_split, qkv_post, qkv_split, x_kmajor

P = 128
# expert-TP: where the shared expert goes. "first": its FFN before the routed experts, its norm after them; "mid":
# its FFN after the first routed fetches, the norm after; "mid_norm": FFN and norm after the first fetches
TP_SHARED = _os.environ.get("ERGO_TP_SHARED", "mid")
# the MoE result straight into the own-row view (the routed rows' DMAs land in [128, Tr H / 128]; the shared expert's
# normalized rows stay in SBUF), so the post-ffn norm needs no HBM round trip of f_rows: the same values, fewer HBM
# hops on the layer's tail (ERGO_TAIL_VIEW=0: the [8 Tr, H / 8] combine and the f_rows hop)
TAIL_VIEW = _os.environ.get("ERGO_TAIL_VIEW", "1") == "1"
f32, bf16 = nl.float32, nl.bfloat16


# ---- own-row elementwise ops at full lane width: the [Tr, H] own rows viewed as [128, H / K], K = 128 / Tr (row r
# on partitions K r .. K r + K - 1, column slice c on partition K r + c); per-row sums through a block-ones matmul
# (bones: K x K blocks). 16-row tiles kept 16 of the 128 lanes busy (~5 us per op on [16, 8192], hardware). The step block is Bp = 8 Tr rows, Tr in TRS (the smallest holding the step's real rows). ----
TRS = (1, 2, 4, 8, 16)


def step_tr(B):
    """Own rows a rank of the smallest step block holding B real rows (and the even pad row of an odd B)."""
    for tr in TRS:
        if 8 * tr >= B + B % 2:
            return tr
    raise ValueError(f"{B} rows: a step block holds at most {8 * TRS[-1]}")


def _tile128(w_hbm, H, nrow=1, Tr=16):
    """[nrow, H] fp32 HBM (a norm weight / residual coefficients) -> SBUF [128, nrow, H / K] (K = 128 / Tr):
    partition K r + c holds columns c H / K .. of every row (the [Tr, H] -> [128, H / K] view of a Tr-row tile)."""
    K = P // Tr
    C = H // K
    t = nl.ndarray((P, nrow, C), dtype=f32, buffer=nl.sbuf)
    for r in range(Tr):     # static DMAs on the hardware-DGE queues (the GpSimd queue is for the indirect scatters)
        nisa.dma_copy(dst=t[K * r:K * r + K], src=w_hbm.ap(pattern=[[C, K], [H, nrow], [1, C]], offset=0),
                      dge_mode=nisa.dge_mode.hwdge, engine=(nisa.engine.sync, nisa.engine.scalar)[r % 2])
    return t


def _load128(src, H):
    """[Tr, H] HBM rows -> SBUF [128, Tr H / 128] (the K-partition view), src's dtype."""
    C = src.shape[0] * H // P
    xr = nl.ndarray((P, C), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xr, src=src.reshape((P, C)))
    return xr


def _rms_core(xr, w128, eps, H, out_dtype, bones, pre_round=False):
    """SBUF [128, C] rows (the [Tr, H] view) -> SBUF [128, C] rms(x) * w in out_dtype (fp32 math)."""
    C = xr.shape[1]
    if xr.dtype == f32 and not pre_round:
        xs = xr                     # the fp32 copy of an fp32 tile is the identity
    else:
        xs = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
        if pre_round:
            xb = nl.ndarray((P, C), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xb, src=xr)
            nisa.tensor_copy(dst=xs, src=xb)
        else:
            nisa.tensor_copy(dst=xs, src=xr)
    part = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    junk = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=junk, op=nl.square, data=xs, reduce_op=nl.add, reduce_res=part,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
    tp = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(tp, bones, part)                         # row totals on each of the row's 8 partitions
    rs = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=rs, op=nl.rsqrt, data=tp, scale=1.0 / H, bias=eps)
    o = nl.ndarray((P, C), dtype=out_dtype, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=o, data=xs, op0=nl.multiply, operand0=rs, op1=nl.multiply, operand1=w128[:, 0, :])
    return o


def _rms128(src, w128, eps, dst, H, out_dtype, bones, pre_round=False):
    """dst[Tr, H] = rms(src[Tr, H]) * w, on the [128, Tr H / 128] view (bones: the matching K x K block ones)."""
    o = _rms_core(_load128(src, H), w128, eps, H, out_dtype, bones, pre_round)
    nisa.dma_copy(dst=dst.reshape((P, o.shape[1])), src=o)


def _gres_core(b, r, co128):
    """SBUF [128, C] fp32: cb * branch + cr * resid (co128 [128, 2, C])."""
    C = b.shape[1]
    t = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t, data1=b, data2=co128[:, 0, :], op=nl.multiply)
    u = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=u, data1=r, data2=co128[:, 1, :], op=nl.multiply)
    nisa.tensor_tensor(dst=t, data1=t, data2=u, op=nl.add)
    return t


def decode_layer_body(h, W, G, st, is_global, is_moe, tag):
    """h: [Tr, H] fp32 HBM (own rows) -> new rows [Tr, H] fp32 HBM. W: the layer's operands (prefill names),
    st: the layer's KV state (decode/attn.py), G: step constants / groups."""
    Tr, H = h.shape
    Bp, R, S, eps = G["Bp"], G["R"], G["S"], G["eps"]
    B = R * S
    n = lambda s: f"{tag}_{s}"

    # The own-row residual chain stays in SBUF ([128, Tr H / 128] view): h -> attention norm, the o_proj rows ->
    # post-attention norm -> gres -> h1 -> ffn norm, and the ffn rows -> post-ffn norm -> gres -> h2, which the next
    # layer takes from G["carry"] (an HBM hop of a small tile costs ~2 us of latency, and the decode layer is a
    # latency chain). Only the collective inputs (xn, x2) and h2 (the layer's result) go to HBM. Same arithmetic.
    # The norm weights load at the layer start (off the chain).
    assert Tr in TRS and Bp == 8 * Tr and B + B % 2 <= Bp, (Tr, Bp, B)
    bones = G["bones"]
    C = Tr * H // P
    w_an = _tile128(W["attn_norm"], H, Tr=Tr)
    w_pan = _tile128(W["post_attn_norm"], H, Tr=Tr)
    co_a = _tile128(W["gres_attn"], H, 2, Tr)
    w_fn = _tile128(W["ffn_norm"], H, Tr=Tr)
    w_pfn = _tile128(W["post_ffn_norm"], H, Tr=Tr)
    co_f = _tile128(W["gres_ffn"], H, 2, Tr)
    carry = G.pop("carry", None)
    h_t = carry[1] if carry is not None and carry[0] is h else _load128(h, H)

    # ---------------- attention ----------------
    pre = None
    if not is_global and "lbias" in G["meta"] and LOC_PREFETCH:     # the ring reads, off the QKV chain
        G["meta"]["d_sb"] = G["d_sb"]
        pre = local_prefetch(st, G["meta"], R, S, 8, 128, n("lpf"))
    xn = nl.ndarray((Tr, H), dtype=bf16, buffer=nl.private_hbm, name=n("xn"))
    nisa.dma_copy(dst=xn.reshape((P, C)), src=_rms_core(h_t, w_an, eps, H, bf16, bones))
    x_blk = nl.ndarray((Bp, H), dtype=bf16, buffer=nl.private_hbm, name=n("xblk"))
    ncc.all_gather(dsts=[_u8(x_blk)], srcs=[_u8(xn)], replica_group=G["dev"], collective_dim=0)
    Be = B + B % 2          # the step's real rows (even): projections run on these only
    raw = qkv_split(x_kmajor(x_blk, H, Be), W["wqkv"], G["d_sb"], G["head"], n("qkv"))
    q, kb, vb = qkv_post(raw, W["qn"], W["kn"], G["cos"], G["sin"], not is_global, eps, n("qp"))
    nq, _, d = q.shape
    attn = nl.ndarray((nq, Bp, d), dtype=bf16, buffer=nl.shared_hbm, name=n("attn"))
    if B < Bp:  # pad rows: zeros (never stale HBM into the o_proj)
        z = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(z, 0.0)
        for h_ in range(nq):
            nisa.dma_copy(dst=attn[h_, B:Bp, :], src=z[0:Bp - B])
    G["meta"]["d_sb"] = G["d_sb"]
    a_sb = decode_attention(q, kb, vb, attn, is_global, R, S, st, G["meta"], G["consts"], G["head"], n("da"),
                            pre=pre)
    a_t = oproj_split(attn, W["wo"], G["d_sb"], G["dev"], G["head"], Tr, n("op"), n=Be, ret128=True, a_sb=a_sb)
    h1_t = _gres_core(_rms_core(a_t, w_pan, eps, H, f32, bones, pre_round=True), h_t, co_a)

    # ---------------- ffn ----------------
    x2 = nl.ndarray((Tr, H), dtype=bf16, buffer=nl.private_hbm, name=n("x2"))
    nisa.dma_copy(dst=x2.reshape((P, C)), src=_rms_core(h1_t, w_fn, eps, H, bf16, bones))
    x2_blk = nl.ndarray((Bp, H), dtype=bf16, buffer=nl.private_hbm, name=n("x2blk"))
    f_rows = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=n("frows"))
    if is_moe:
        E = W["gate"].shape[1]
        H1 = H // P
        wr = nl.ndarray((P, H1, E), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wr, src=W["gate"].ap(pattern=[[E, P], [P * E, H1], [1, E]], offset=0))
        bias_bc = _bc_row(W["router_bias"], E)
        # every rank routes every real row from the K-major x2 the shared expert uses (no own-row transposes, no
        # meta gather; identical on every rank)
        ncc.all_gather(dsts=[_u8(x2_blk)], srcs=[_u8(x2)], replica_group=G["dev"], collective_dim=0)
        x2T = x_kmajor(x2_blk, H, Be)
        mt = nl.ndarray((P, NMETA), dtype=f32, buffer=nl.sbuf)[:Be]
        router_meta(x2T[:, :, 0:Be], Be, wr, bias_bc, W["rsf"], mt)
        if Be > B:  # the pad row of an odd count routes nowhere (id -1 matches no expert), weight 0
            # built at partition 0 and DMA'd in: a 1-partition memset must start at partition 0 / 32 / 64 / 96
            pz = nl.ndarray((1, NMETA), dtype=f32, buffer=nl.sbuf)
            nisa.memset(pz[:, 0:TOPK], 0.0)
            nisa.memset(pz[:, TOPK:NMETA], -1.0)
            nisa.dma_copy(dst=mt[B:Be, :], src=pz)
        mg = nl.ndarray((Be, NMETA), dtype=f32, buffer=nl.private_hbm, name=n("mg"))
        nisa.dma_copy(dst=mg, src=mt)
        # routed experts (this device's 16, rank j's I / H slices, the step's real rows) with the shared expert
        # (intermediate split over the 128 ranks) issued while the first experts' weights stream in
        if G.get("moe") != "tp":
            Hs = W["dn_w"].shape[3]
            e_full = nl.ndarray((Bp, Hs), dtype=f32, buffer=nl.private_hbm, name=n("efull"))
        s_n = nl.ndarray((Tr, H), dtype=bf16, buffer=nl.private_hbm, name=n("sn"))

        sh_rows = {}

        def shared_ffn():
            sh_rows["r"] = ffn_split(x2T, W["sh_up"], W["sh_dn"], G["d_sb"], G["dev"], G["head"], Tr, n("sh"),
                                     Bfull=Bp)

        def shared_norm():
            if TAIL_VIEW:
                sh_rows["n"] = _rms_core(_load128(sh_rows["r"], H), _tile128(W["sh_scale"], H, Tr=Tr), eps, H, bf16,
                                         bones, pre_round=True)
                return
            _rms128(sh_rows["r"], _tile128(W["sh_scale"], H, Tr=Tr), eps, s_n, H, bf16, bones, pre_round=True)

        def shared():
            shared_ffn()
            shared_norm()

        if G.get("moe") == "tp":
            # expert-TP (decode node pack, pack_dec.py): every rank 1/128 of every touched expert, own rows out.
            # The shared expert's norm after the routed experts: issued with the FFN (mid), the scheduler put its
            # Scalar ACTIVATE (and the Sync load of its rows) ahead of the routed weight fetches on both hardware-DGE
            # queues, which then waited ~40 us for the shared expert's collectives (hardware).
            if TP_SHARED == "first":
                shared_ffn()
            acc = moe_tp_body(x2_blk, mg, W["up_w"], W["up_s"], W["dn_w"], W["dn_s"], W["esc"], G, B + B % 2, Tr,
                              eps, tag=n("mt"), mid={"first": None, "mid": shared_ffn, "mid_norm": shared}[TP_SHARED],
                              view128=TAIL_VIEW, b_real=B)
            if TP_SHARED != "mid_norm":
                shared_norm()
            Hs = acc.shape[1]
        else:
            if G.get("moe") == "prefill":
                shared()
                e_pf = nl.ndarray((Bp + P, Hs), dtype=f32, buffer=nl.private_hbm, name=n("epf"))
                _zero_hbm(e_pf, f32)
                flag_sb = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                moe_device_body(x2_blk, mg, W["gid"], W["up_w"], W["up_s"], W["dn_w"], W["dn_s"], W["esc"], G["dev"],
                                8, G["C"], eps, e_pf, flag_sb, tag=n("emd"))
                G["flags"].append(flag_sb)
                _copy_hbm(e_full, e_pf[0:Bp], Bp, Hs, f32)
            else:
                moe_decode_body(x2_blk, mg, W["gid"], W["up_w"], W["up_s"], W["dn_w"], W["dn_s"], W["esc"],
                                G["dev"], B + B % 2, eps, e_full, tag=n("md"), mid=shared)
            # rows to their owners (bytes), then the sum over the 16 devices (head group: one rank per device, same
            # slice j) in device order: an all_reduce of [Bp, Hs] summed a row in an order set by its offset (its
            # batch row)
            e_own = nl.ndarray((Bp, Hs), dtype=f32, buffer=nl.private_hbm, name=n("eown"))
            ncc.all_to_all(srcs=[_u8(e_full)], dsts=[_u8(e_own)], replica_group=G["dev"], collective_dim=0)
            ea = nl.ndarray((Bp, Hs), dtype=f32, buffer=nl.private_hbm, name=n("ea"))
            ar_fixed(ea, e_own, G["head"], 16, n("ear"), one_row=Tr == 1)
            if TAIL_VIEW and Tr == 1:       # ea row s = columns s Hs ..: the [128, H / 128] view as it lies
                acc = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=acc, src=ea.reshape((P, C)))
            elif TAIL_VIEW:                 # row r, slice s (ea row s Tr + r) -> partitions K r + s K / 8 ..
                K = P // Tr
                acc = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
                for r_ in range(Tr):
                    for s_ in range(8):
                        p0 = K * r_ + s_ * (K // 8)
                        nisa.dma_copy(dst=acc[p0:p0 + K // 8], src=ea.ap(pattern=[[C, K // 8], [1, C]],
                                                                         offset=(s_ * Tr + r_) * Hs))
            else:
                # [8 Tr, H / 8] view: partition 8 r + s = row r, column slice s = ea row s Tr + r
                acc = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)[:Bp]
                for r_ in range(Tr):
                    nisa.dma_copy(dst=acc[8 * r_:8 * r_ + 8], src=ea.ap(pattern=[[Tr * Hs, 8], [1, Hs]],
                                                                         offset=r_ * Hs))
        if TAIL_VIEW:
            # bf16(routed + shared) (fp32 add) on the own-row view; the post-ffn norm reads it without an HBM hop
            fb = nl.ndarray((P, C), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=fb, data1=acc, data2=sh_rows["n"], op=nl.add)
            f_view = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=f_view, src=fb)
        else:
            sb = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)[:Bp]
            nisa.dma_copy(dst=sb, src=s_n.reshape((Bp, Hs)))
            fb = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)[:Bp]
            nisa.tensor_tensor(dst=fb, data1=acc, data2=sb, op=nl.add)      # bf16(routed + shared), fp32 add
            ff = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)[:Bp]
            nisa.tensor_copy(dst=ff, src=fb)
            nisa.dma_copy(dst=f_rows.reshape((Bp, Hs)), src=ff)
    else:
        ncc.all_gather(dsts=[_u8(x2_blk)], srcs=[_u8(x2)], replica_group=G["dev"], collective_dim=0)
        d_rows = ffn_split(x_kmajor(x2_blk, H, Be), W["d_up"], W["d_dn"], G["d_sb"], G["dev"], G["head"], Tr,
                           n("dn"), Bfull=Bp)
        a_ = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)[:Tr]
        nisa.dma_copy(dst=a_, src=d_rows)
        b_ = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:Tr]
        nisa.tensor_copy(dst=b_, src=a_)
        c_ = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)[:Tr]
        nisa.tensor_copy(dst=c_, src=b_)
        nisa.dma_copy(dst=f_rows, src=c_)
    f_t = f_view if is_moe and TAIL_VIEW else _load128(f_rows, H)
    h2_t = _gres_core(_rms_core(f_t, w_pfn, eps, H, f32, bones), h1_t, co_f)
    h2 = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=n("h2"))
    nisa.dma_copy(dst=h2.reshape((P, C)), src=h2_t)
    G["carry"] = (h2, h2_t)
    return h2


def _load_bones(bones, Tr=16):
    """SBUF [128, 128] fp32 block-diagonal ones in K x K blocks, K = 128 / Tr (the row-sum matmul of _rms128): the
    operand bones (8 x 8 blocks) at Tr = 16, else built here as A^T A with A [Tr, 128] the row selector
    A[r, p] = (K r <= p < K r + K) (a memset of K-partition blocks would start off the 0 / 32 / 64 / 96 grid)."""
    t = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
    if Tr == 16:
        nisa.dma_copy(dst=t, src=bones)
        return t
    K = P // Tr
    io = nl.ndarray((Tr, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(io, pattern=[[1, P]], offset=0, channel_multiplier=-K)          # p - K r
    v = nl.ndarray((Tr, P), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=v, src=io)
    lo = nl.ndarray((Tr, P), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo, data=v, op0=nl.greater, operand0=-0.5)
    a = nl.ndarray((Tr, P), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=a, data=v, op0=nl.less, operand0=K - 0.5)
    nisa.tensor_tensor(dst=a, data1=a, data2=lo, op=nl.multiply)
    ps = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(ps, a, a)
    nisa.tensor_copy(dst=t, src=ps)
    return t


def _dev_index(rinfo):
    """int32 [1, 1] SBUF device index d of this rank (rinfo [1, 4] int32 = (d, j, 0, 0))."""
    di = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=di, src=rinfo)
    return di[0:1, 0:1]


def _flag_out(flags):
    flag = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    fi = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    if flags:
        acc = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(acc, 0.0)
        for fl in flags:
            nisa.tensor_tensor(dst=acc, data1=acc, data2=fl, op=nl.maximum)
        nisa.tensor_copy(dst=fi, src=acc)
    else:
        nisa.memset(fi, 0)
    nisa.dma_copy(dst=flag, src=fi)
    return flag


@nki.jit
def ergo_dec_layer_test(h, rinfo, am, kdst, ridx, gslot, own, lsrc, cos, sin, tcol, cbias, bones, attn_norm, post_attn_norm, ffn_norm, post_ffn_norm,
                        gres_attn, gres_ffn, wqkv, qn, kn, wo, gate, router_bias, sh_up, sh_dn, sh_scale, gid, up_w,
                        up_s, dn_w, dn_s, esc, d_up, d_dn, kst, vst, kr, vr, rpos, ptab=None, dev=None, head=None,
                        is_global=False, is_moe=True, R=1, S=7, C=2176, rsf=2.8284271247461903, eps=1e-12,
                        ret_state=False, derive_rpos=False, NS=0, world=None, moe_tp=False):
    """One decode layer for this rank's rows h [Tr, H] fp32 -> (rows [Tr, H] fp32, flag [1, 1] int32).
    am [R, 8] fp32 (n_d, p0, ..) per request (this rank's device), kdst / ridx [Bp, 1] int32, cos / sin [Bp, 64],
    tcol [nq S, 1], cbias [nq S, S]; kst / vst [R, NBS, 512, 128] bf16 (global), kr / vr [R, 1024, 128] bf16 and
    rpos [R, 1024] fp32 (local). The KV state is written in place (returned with ret_state)."""
    Tr, H = h.shape
    G = dict(Bp=8 * Tr, R=R, S=S, eps=eps, C=C, dev=dev, head=head, cos=cos, sin=sin, flags=[],
             meta=dict(am=am, kdst=kdst, ridx=ridx, gslot=gslot, own=own, lsrc=lsrc), consts=dict(tcol=tcol, cbias=cbias),
             d_sb=_dev_index(rinfo), bones=_load_bones(bones, Tr), world=world, moe="tp" if moe_tp else None)
    W = dict(attn_norm=attn_norm, post_attn_norm=post_attn_norm, ffn_norm=ffn_norm, post_ffn_norm=post_ffn_norm,
             gres_attn=gres_attn, gres_ffn=gres_ffn, wqkv=wqkv, qn=qn, kn=kn, wo=wo, gate=gate, router_bias=router_bias,
             rsf=rsf, sh_up=sh_up, sh_dn=sh_dn, sh_scale=sh_scale, gid=gid, up_w=up_w, up_s=up_s, dn_w=dn_w, dn_s=dn_s,
             esc=esc, d_up=d_up, d_dn=d_dn)
    st = dict(k=kst, v=vst) if is_global else dict(k=kr, v=vr, rpos=rpos)
    if ptab is not None:        # paged global store [NPAGE, 1024, 128]: request i's pages at ptab rows i MAXC ..
        G["meta"].update(ptab=ptab, MAXC=ptab.shape[0] // R, NS=NS)
    lb, gb = build_biases(G["meta"], G["consts"], None if derive_rpos else rpos, G["d_sb"], R, S, 8,
                          NS if ptab is not None else store_ns(kst), "bb")
    G["meta"].update(lbias=lb, gbias=gb)
    h_in = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name="dl_hin")
    _copy_hbm(h_in, h, Tr, H, f32)
    h2 = decode_layer_body(h_in, W, G, st, is_global, is_moe, "D")
    out = nl.ndarray((Tr, H), dtype=f32, buffer=nl.shared_hbm)
    _copy_hbm(out, h2, Tr, H, f32)
    flag = _flag_out(G["flags"])
    if ret_state:
        return out, flag, kst, vst, kr, vr
    return out, flag
