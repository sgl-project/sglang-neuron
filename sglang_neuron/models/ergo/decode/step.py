# SPDX-License-Identifier: Apache-2.0
"""Ergo decode step program: layers L0 .. L1 - 1 of one decode / verify step in one NEFF (NKI, LNC1, 128 ranks).

A collective NEFF costs ~7 ms per nrt_execute beyond its device time, so a step is one program over every layer.
Operands are whole-model stacks (leading dim = layer, layer 0's MoE entries zero; the runner gives prefill's
segment NEFFs slices of the same device tensors), the KV pools stacked per layer kind:
  kst / vst [n_global, R, NBS, 512, 128] bf16   global layers (l + 1) % 4 == 0, in layer order
  kr / vr   [n_local, R, 1024, 128] bf16        local layers l >= 1 with (l + 1) % 4 != 0 (and layer 0)
  rpos      [R, 1024] fp32                      ring positions (shared by the local layers)
The pools are written in place (aliased outputs). Per-step operands: h [Tr, H] fp32 (own rows of the step's
embeddings; the block Bp = 8 Tr is compile-time, decode/layer.py step_tr), am [R, 8], kdst / ridx [Bp, 1],
cos / sin [Bp, 64]; constants tcol / cbias (decode/attn.py).
"""
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ..kernels.layer import _copy_hbm
from .attn import build_biases, store_ns
from .head import head_argmax
from .layer import _dev_index, _flag_out, _load_bones, _rms128, _tile128, decode_layer_body

f32 = nl.float32
P = 128
STACKED = ("attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm", "gres_attn", "gres_ffn", "wqkv", "qn", "kn",
           "wo", "gate", "router_bias", "sh_up", "sh_dn", "sh_scale", "gid", "up_w", "up_s", "dn_w", "dn_s", "esc")


def layer_kind(l):
    return "dense" if l == 0 else ("global" if (l + 1) % 4 == 0 else "local")


def pool_index(l):
    """(kind, index in its pool) of layer l: globals 3, 7, .. -> 0, 1, ..; the rest (layer 0 included) in order."""
    if (l + 1) % 4 == 0:
        return "global", l // 4
    return "local", l - (l + 1) // 4


def _layers(x, G, stacks, d_up, d_dn, kst, vst, kr, vr, rpos, L0, L1, rsf, pre=""):
    """The step's layers L0 .. L1 - 1 over own rows x [Tr, H] fp32 HBM -> new rows."""
    g0 = L0 // 4                                    # global layers before L0
    l0 = L0 - L0 // 4                               # local layers before L0
    for l in range(L0, L1):
        W = {k: v[l - L0] for k, v in stacks.items()}
        W.update(rsf=rsf, d_up=d_up, d_dn=d_dn)
        kind, idx = pool_index(l)
        st = dict(k=kst[idx - g0], v=vst[idx - g0]) if kind == "global" else \
            dict(k=kr[idx - l0], v=vr[idx - l0], rpos=rpos)
        x = decode_layer_body(x, W, G, st, kind == "global", layer_kind(l) != "dense", f"{pre}L{l}")
    return x


def _rank_f(rinfo):
    """fp32 [1, 1] SBUF global rank index r = 8 d + j."""
    di = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=di, src=rinfo)
    rf = nl.ndarray((1, 4), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rf, src=di)
    rk = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rk, data=rf[0:1, 0:1], op0=nl.multiply, operand0=8.0, op1=nl.add, operand1=rf[0:1, 1:2])
    return rk


@nki.jit
def ergo_dec_step(h, rinfo, am, kdst, ridx, gslot, own, lsrc, cos, sin, tcol, cbias, bones, w_attn_norm, w_post_attn_norm, w_ffn_norm,
                  w_post_ffn_norm, w_gres_attn, w_gres_ffn, w_wqkv, w_qn, w_kn, w_wo, w_gate, w_router_bias, w_sh_up,
                  w_sh_dn, w_sh_scale, w_gid, w_up_w, w_up_s, w_dn_w, w_dn_s, w_esc, d_up, d_dn, kst, vst, kr, vr,
                  rpos, final_norm=None, w_head=None, ptab=None, dev=None, head=None, world=None, L0=0, L1=64, R=1, S=7,
                  C=2176, rsf=2.8284271247461903, eps=1e-12, ret_state=True, NS=0, moe_tp=False):
    """Layers L0 .. L1 - 1 (absolute indices; the stacks' leading dim is L1 - L0, the pools hold exactly the
    range's global / local layers) -> (rows [Tr, H] fp32, flag [1, 1] int32[, kst, vst, kr, vr]).
    Paged (``ptab`` [R MAXC, 1] int32, request i's page ids at rows i MAXC ..; NS the context rows a device): the
    global stores are [n_global, NPAGE, 1024, 128] (page 0 the write sink), kdst absolute rows of a layer's pool.
    moe_tp: the routed experts in the decode node's expert-TP layout (pack_dec.py, decode/moe_tp.py; needs world)."""
    Tr, H = h.shape
    G = dict(Bp=8 * Tr, R=R, S=S, eps=eps, C=C, dev=dev, head=head, cos=cos, sin=sin, flags=[],
             meta=dict(am=am, kdst=kdst, ridx=ridx, gslot=gslot, own=own, lsrc=lsrc), consts=dict(tcol=tcol, cbias=cbias),
             d_sb=_dev_index(rinfo), bones=_load_bones(bones, Tr), world=world, moe="tp" if moe_tp else None)
    stacks = dict(attn_norm=w_attn_norm, post_attn_norm=w_post_attn_norm, ffn_norm=w_ffn_norm,
                  post_ffn_norm=w_post_ffn_norm, gres_attn=w_gres_attn, gres_ffn=w_gres_ffn, wqkv=w_wqkv, qn=w_qn,
                  kn=w_kn, wo=w_wo, gate=w_gate, router_bias=w_router_bias, sh_up=w_sh_up, sh_dn=w_sh_dn,
                  sh_scale=w_sh_scale, gid=w_gid, up_w=w_up_w, up_s=w_up_s, dn_w=w_dn_w, dn_s=w_dn_s, esc=w_esc)
    if ptab is not None:
        G["meta"].update(ptab=ptab, MAXC=ptab.shape[0] // R, NS=NS)
    lb, gb = build_biases(G["meta"], G["consts"], rpos, G["d_sb"], R, S, 8, NS if ptab is not None else store_ns(kst[0]),
                          "bb")
    G["meta"].update(lbias=lb, gbias=gb)      # once per step, shared by every layer
    x = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name="st_hin")
    _copy_hbm(x, h, Tr, H, f32)
    x = _layers(x, G, stacks, d_up, d_dn, kst, vst, kr, vr, rpos, L0, L1, rsf)
    out = nl.ndarray((Tr, H), dtype=f32, buffer=nl.shared_hbm)
    _copy_hbm(out, x, Tr, H, f32)
    flag = _flag_out(G["flags"])
    extra = ()
    if w_head is not None:     # final norm + vocab-sharded lm head + greedy argmax on device -> ids [R S, 1] int32
        extra = (head_argmax(x, _tile128(final_norm, H, Tr=Tr), w_head, _rank_f(rinfo), R * S, dev, world, eps,
                             _rms128, G["bones"], "hd"),)
    if ret_state:
        return (out, flag) + extra + (kst, vst, kr, vr)
    return (out, flag) + extra


def _ring_entry(ring, ctr, name, dtype):
    """Step ctr's entry of a per-step ring [NSTEP, a, b] (HBM) -> a private HBM [a, b] copy (via SBUF)."""
    _, a_, b_ = ring.shape
    t = nl.ndarray((P, b_), dtype=dtype, buffer=nl.sbuf)[:a_]
    nisa.dma_copy(dst=t, src=ring.ap(pattern=[[b_, a_], [1, b_]], offset=0, scalar_offset=ctr, indirect_dim=0),
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    dst = nl.ndarray((a_, b_), dtype=dtype, buffer=nl.private_hbm, name=name)
    nisa.dma_copy(dst=dst, src=t)
    return dst


def _relay_one(pre, tok, ctr, rinfo, gslot, own, lsrc, r_am, r_kdst, r_ridx, r_cos, r_sin, r_rpos, r_nsrc, emb, tcol, cbias, bones,
                   w_attn_norm, w_post_attn_norm, w_ffn_norm, w_post_ffn_norm, w_gres_attn, w_gres_ffn, w_wqkv, w_qn,
                   w_kn, w_wo, w_gate, w_router_bias, w_sh_up, w_sh_dn, w_sh_scale, w_gid, w_up_w, w_up_s, w_dn_w,
                   w_dn_s, w_esc, d_up, d_dn, kst, vst, kr, vr, final_norm, w_head, dev=None, head=None, world=None,
                   L0=0, L1=64, R=1, S=7, C=2176, rsf=2.8284271247461903, eps=1e-12, r_tok=None, moe_tp=False):
    """One relay step (pre: buffer-name prefix of this sub-step; r_tok [NSTEP, Bp, 1]: teacher forcing, the step's
    block from the ring instead of tok, for validation). A decode step that feeds the next one on device (device relay): no host data per step.

    tok [Bp, 1] int32 (the block's token ids; -1 on pad rows) and ctr [1, 1] int32 (the step index) are state, read
    and rewritten in place. Per-step metadata comes from rings [NSTEP, ...] written once by the host (the acceptance
    schedule is fixed: simulated DSPARK acceptance): r_am [., R, 8], r_kdst / r_ridx [., Bp, 1] (this rank's device),
    r_cos / r_sin [., Bp, 64], r_rpos [., R, 1024], r_nsrc [., Bp, 1] (the row of this step's argmax that becomes
    each row of the next block). emb [V / 128, H] fp32: this rank's vocab rows of the embedding table.
    Returns (ids [R S, 1] int32, flag, tok, ctr, kst, vst, kr, vr)."""
    Bp = tok.shape[0]
    Tr = Bp // 8
    H = w_wqkv.shape[1]
    Vs = emb.shape[0]
    B = R * S
    i32 = nl.int32
    c_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=c_sb, src=ctr)
    am = _ring_entry(r_am, c_sb, pre + "rl_am", f32)
    kdst = _ring_entry(r_kdst, c_sb, pre + "rl_kd", i32)
    ridx = _ring_entry(r_ridx, c_sb, pre + "rl_ri", i32)
    cos = _ring_entry(r_cos, c_sb, pre + "rl_cos", f32)
    sin = _ring_entry(r_sin, c_sb, pre + "rl_sin", f32)
    rpos = _ring_entry(r_rpos, c_sb, pre + "rl_rpos", f32)
    nsrc = _ring_entry(r_nsrc, c_sb, pre + "rl_ns", i32)
    rk = _rank_f(rinfo)
    G = dict(Bp=Bp, R=R, S=S, eps=eps, C=C, dev=dev, head=head, cos=cos, sin=sin, flags=[],
             meta=dict(am=am, kdst=kdst, ridx=ridx, gslot=gslot, own=own, lsrc=lsrc), consts=dict(tcol=tcol, cbias=cbias),
             d_sb=_dev_index(rinfo), bones=_load_bones(bones, Tr), world=world, moe="tp" if moe_tp else None)
    stacks = dict(attn_norm=w_attn_norm, post_attn_norm=w_post_attn_norm, ffn_norm=w_ffn_norm,
                  post_ffn_norm=w_post_ffn_norm, gres_attn=w_gres_attn, gres_ffn=w_gres_ffn, wqkv=w_wqkv, qn=w_qn,
                  kn=w_kn, wo=w_wo, gate=w_gate, router_bias=w_router_bias, sh_up=w_sh_up, sh_dn=w_sh_dn,
                  sh_scale=w_sh_scale, gid=w_gid, up_w=w_up_w, up_s=w_up_s, dn_w=w_dn_w, dn_s=w_dn_s, esc=w_esc)
    lb, gb = build_biases(G["meta"], G["consts"], rpos, G["d_sb"], R, S, 8, store_ns(kst[0]), pre + "bb")
    G["meta"].update(lbias=lb, gbias=gb)
    # ---- embeddings on device: rows of this rank's vocab shard (others out of bounds: skipped, left 0), summed
    # over the device (reduce_scatter -> own rows) and the head group (all_reduce) ----
    tk = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:Bp]
    if r_tok is not None:
        nisa.dma_copy(dst=tk, src=_ring_entry(r_tok, c_sb, pre + "rl_tk", i32))
    else:
        nisa.dma_copy(dst=tk, src=tok)
    tf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Bp]
    nisa.tensor_copy(dst=tf, src=tk)
    rkh = nl.ndarray((1, 1), dtype=f32, buffer=nl.private_hbm, name=pre + "rl_rk")
    nisa.dma_copy(dst=rkh, src=rk)
    rkc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Bp]
    nisa.dma_copy(dst=rkc, src=rkh.ap(pattern=[[0, Bp], [1, 1]], offset=0))
    nisa.tensor_scalar(dst=rkc, data=rkc, op0=nl.multiply, operand0=-float(Vs))
    nisa.tensor_tensor(dst=tf, data1=tf, data2=rkc, op=nl.add)           # local row (negative / >= Vs: not ours)
    neg = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:Bp]
    nisa.tensor_scalar(dst=neg, data=tf, op0=nl.less, operand0=0.0, op1=nl.multiply, operand1=4194304.0)
    nisa.tensor_tensor(dst=tf, data1=tf, data2=neg, op=nl.add)            # negative rows -> far out of bounds
    li = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:Bp]
    nisa.tensor_copy(dst=li, src=tf)
    part = nl.ndarray((Bp, H), dtype=f32, buffer=nl.private_hbm, name=pre + "rl_emb")
    for c0 in range(0, H, 2048):
        zt = nl.ndarray((P, 2048), dtype=f32, buffer=nl.sbuf)[:Bp]
        nisa.memset(zt, 0.0)
        nisa.dma_copy(dst=zt, src=emb.ap(pattern=[[H, Bp], [1, 2048]], offset=c0, vector_offset=li, indirect_dim=0),
                      oob_mode=nisa.oob_mode.skip)
        nisa.dma_copy(dst=part[:, c0:c0 + 2048], src=zt)
    own = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=pre + "rl_own")
    ncc.reduce_scatter(dsts=[own], srcs=[part], op=nl.add, replica_group=dev, collective_dim=0)
    x = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=pre + "rl_x")
    ncc.all_reduce(srcs=[own], dsts=[x], replica_group=head, op=nl.add)
    x = _layers(x, G, stacks, d_up, d_dn, kst, vst, kr, vr, rpos, L0, L1, rsf, pre)
    flag = _flag_out(G["flags"])
    ids = head_argmax(x, _tile128(final_norm, H, Tr=Tr), w_head, rk, B, dev, world, eps, _rms128, G["bones"],
                      pre + "hd")
    # ---- the next block's tokens and the step index ----
    ns = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:B]
    nisa.dma_copy(dst=ns, src=nsrc[0:B, :])
    nt = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)[:B]
    nisa.dma_copy(dst=nt, src=ids.ap(pattern=[[1, B], [1, 1]], offset=0, vector_offset=ns, indirect_dim=0))
    nisa.dma_copy(dst=tok[0:B, :], src=nt)
    nisa.tensor_scalar(dst=c_sb, data=c_sb, op0=nl.add, operand0=1)
    nisa.dma_copy(dst=ctr, src=c_sb)
    return ids, flag


@nki.jit
def ergo_dec_relay(tok, ctr, rinfo, gslot, own, lsrc, r_am, r_kdst, r_ridx, r_cos, r_sin, r_rpos, r_nsrc, emb, tcol, cbias, bones,
                   w_attn_norm, w_post_attn_norm, w_ffn_norm, w_post_ffn_norm, w_gres_attn, w_gres_ffn, w_wqkv, w_qn,
                   w_kn, w_wo, w_gate, w_router_bias, w_sh_up, w_sh_dn, w_sh_scale, w_gid, w_up_w, w_up_s, w_dn_w,
                   w_dn_s, w_esc, d_up, d_dn, kst, vst, kr, vr, final_norm, w_head, r_tok=None, dev=None, head=None,
                   world=None, L0=0, L1=64, R=1, S=7, C=2176, rsf=2.8284271247461903, eps=1e-12, NSUB=1, moe_tp=False):
    """NSUB relay steps in one execution (each nrt_execute of the 64-layer program costs ~6.5 ms beyond its device
    time, hardware). Returns (ids of the last step, flag, tok, ctr, kst, vst, kr, vr)."""
    args = (tok, ctr, rinfo, gslot, own, lsrc, r_am, r_kdst, r_ridx, r_cos, r_sin, r_rpos, r_nsrc, emb, tcol, cbias, bones, w_attn_norm,
            w_post_attn_norm, w_ffn_norm, w_post_ffn_norm, w_gres_attn, w_gres_ffn, w_wqkv, w_qn, w_kn, w_wo, w_gate,
            w_router_bias, w_sh_up, w_sh_dn, w_sh_scale, w_gid, w_up_w, w_up_s, w_dn_w, w_dn_s, w_esc, d_up, d_dn, kst,
            vst, kr, vr, final_norm, w_head)
    for k in range(NSUB):
        ids, flag = _relay_one(f"s{k}_" if NSUB > 1 else "", *args, dev=dev, head=head, world=world, L0=L0, L1=L1, R=R,
                               S=S, C=C, rsf=rsf, eps=eps, r_tok=r_tok, moe_tp=moe_tp)
    return ids, flag, tok, ctr, kst, vst, kr, vr
