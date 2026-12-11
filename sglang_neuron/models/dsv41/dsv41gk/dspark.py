"""DeepSeek-V4.1 DSpark drafter (3 draft blocks + Markov head), one GK call after the target's verify call.

Inputs per slot (inference/model.py DSparkBlock / Transformer.forward_spec):
  main_hidden  [3, 2, H] bf16 per rank: the verify call's mean-over-hc attention inputs of layers 37/38/39 (own rows)
  dwin_slot    [8, 1] int32: ring slot (pos % 128) of each verify row whose position is now COMMITTED (else OOB)
  x_shard      [2, H] bf16: embeddings of the draft block rows [t_a, noise x 4, pad x 3] (own rows)
  bwin_slot    [8, 1] int32: block row t -> scratch slot 128 + t (rows 5..7 -> OOB)
  bwin_mask    [8, 136] fp32: every block row sees the window slots holding positions <= s (last 128) and the 5
               block slots (DSparkAttention attends the whole window and the whole block)
  cos_m/sin_m  [8, 32]: base-theta RoPE of the verify rows' positions (main_kv), cos_b/sin_b of the block rows
  t_a          [16, 1] int32: every slot's first block token (the newly committed bonus token)

  main_x = main_norm(main_proj(act_quant(cat(main_hidden))))          [8, H]
  for each draft layer j: window[j][pos % 128] <- fp8(rope(kv_norm(wkv_j(main_x))))   (committed rows only)
  x = embed(block); 3 x Block(window-only attention over window + block, MoE 128 experts top-3, mHC)
  logits = head(norm(hc_pre(x)));  for i in 0..4: tok[i+1] = argmax(logits[i] + markov(tok[i]))
"""

import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc
from nki.collectives import ReplicaGroup

from dsv41gk.nk import load_lane_residual_lnc2, load_residual
from dsv41gk.nk import gather_head_rows as _gather_head_rows
from dsv41gk.nk import _publish_rows, _publish_lane_half
from .head_sample import dsv41_head_tail
from dsv41gk.nk import reset_trace_names, unique_name

from . import attn_front, attn_layer, fq, mhc
from .moe import dsv41_moe_decode_layer

P_MAX = 128
H = 5120
HC = 4
ROWS = 8
T_SHARD = 2
LANES = 8
NBLK = 5
MR = 256  # markov rank
V_S = 2020
NSLOT = 16
_DMA = {"dge_mode": nisa.dge_mode.none}
_PIPE_A = 12
_PIPE_M = 13
_PIPE_MP = 25


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def main_x_rows(main_hidden, main_proj, main_norm_w, chip_group, eps):
    """main_hidden [3, 2, H] bf16 HBM, main_proj [2, 128, 120, 640] bf16 (lane slices, k = c*128 + p over the
    concatenated 15360), main_norm_w [H] fp32 -> this rank's main_x rows [2, H] bf16 in shared HBM (both halves)."""
    prg = nl.program_id(0)
    K = 3 * H
    KC = K // P_MAX
    NLc = H // LANES  # 640
    own = _sb((T_SHARD, K), nl.bfloat16)
    for j in range(3):
        nisa.dma_copy(dst=own[0:T_SHARD, j * H:(j + 1) * H], src=main_hidden[j], **_DMA)
    oq = fq.fq_fp8_block(own, 32)
    allr = _sb((ROWS, K), nl.bfloat16)
    ncc.all_gather(srcs=[oq], dsts=[allr], replica_group=chip_group, collective_dim=0)
    pst = nl.ndarray((P_MAX, KC, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KC):
        nisa.nc_transpose(dst=pst[0:P_MAX, c, 0:ROWS], data=allr[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    xt = _sb((P_MAX, KC, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=xt, src=pst)
    lane = _sb((ROWS, NLc))
    # perf: streamed in contraction chunks (all 640 columns each), 512 + 128-column matmuls accumulating in PSUM in the
    # same c order as before (bit-identical), 240 matmuls instead of 600
    KCH = 24
    ps0 = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
    ps1 = nl.ndarray((ROWS, NLc - 512), dtype=nl.float32, buffer=nl.psum)
    for k0 in range(0, KC, KCH):
        w = _sb((P_MAX, KCH, NLc), nl.bfloat16)
        nisa.dma_copy(dst=w, src=main_proj[prg, 0:P_MAX, k0:k0 + KCH, 0:NLc], **_DMA)
        for c in range(k0, k0 + KCH):
            nisa.nc_matmul(dst=ps0, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c - k0, 0:512],
                           accumulate=(c > 0))
            nisa.nc_matmul(dst=ps1, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c - k0, 512:NLc],
                           accumulate=(c > 0))
    nisa.tensor_copy(dst=lane[0:ROWS, 0:512], src=ps0)
    nisa.tensor_copy(dst=lane[0:ROWS, 512:NLc], src=ps1)
    pair = _sb((ROWS, 2, NLc))
    nisa.tensor_copy(dst=pair[0:ROWS, prg, 0:NLc], src=lane)
    nisa.sendrecv(src=lane, dst=pair[0:ROWS, 1 - prg, 0:NLc], send_to_rank=1 - prg, recv_from_rank=1 - prg,
                  pipe_id=_PIPE_MP)
    full = _sb((ROWS, 4, 2, NLc))
    ncc.all_gather(srcs=[pair.reshape((ROWS, 2 * NLc))], dsts=[full.reshape((ROWS, 8 * NLc))],
                   replica_group=chip_group, collective_dim=1)
    mp = _sb((ROWS, H), nl.bfloat16)  # the FP8 Linear's bf16 output
    nisa.tensor_copy(dst=mp, src=full.reshape((ROWS, H)))
    mx = fq.rmsnorm_rows(mp, fq.load_row_bcast(main_norm_w, ROWS, H), eps)
    rows = nl.ndarray((ROWS, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name("dspark_main_x"))
    if prg == 0:
        nisa.dma_copy(dst=rows, src=mx)
    nisa.core_barrier(data=rows, cores=(0, 1))
    return rows


def _argmax_global(l: nl.NkiTensor, vocab_base_f: nl.NkiTensor, vocab_group: ReplicaGroup):
    """l [16, V_S] fp32 SBUF (this rank's vocab shard) -> global argmax token ids [16, 1] fp32 SBUF (same on all
    ranks; ties -> smallest id)."""
    R = l.shape[0]
    mx8 = _sb((R, 8))
    nisa.max8(dst=mx8, src=l)
    ix8 = _sb((R, 8), nl.uint32)
    nisa.nc_find_index8(dst=ix8, data=l, vals=mx8)
    pair = _sb((R, 2))
    nisa.tensor_copy(dst=pair[0:R, 0:1], src=mx8[0:R, 0:1])
    ixf = _sb((R, 1))
    nisa.tensor_copy(dst=ixf, src=ix8[0:R, 0:1])
    nisa.tensor_scalar(dst=ixf, data=ixf, op0=nl.minimum, operand0=float(V_S - 1))
    nisa.tensor_tensor(dst=pair[0:R, 1:2], data1=ixf, data2=vocab_base_f, op=nl.add)
    allp = _sb((R, 64, 2))
    ncc.all_gather(srcs=[pair], dsts=[allp.reshape((R, 128))], replica_group=vocab_group, collective_dim=1)
    vals = _sb((R, 64))
    ids = _sb((R, 64))
    nisa.tensor_copy(dst=vals, src=allp[0:R, 0:64, 0])
    nisa.tensor_copy(dst=ids, src=allp[0:R, 0:64, 1])
    gmax = _sb((R, 1))
    nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=vals, axis=1, keepdims=True)
    # candidates: id where value == gmax else +BIG; take the min id
    eq = _sb((R, 64))
    nisa.tensor_scalar(dst=eq, data=vals, op0=nl.equal, operand0=gmax)
    cand = _sb((R, 64))
    # cand = id * eq + (1 - eq) * 1e9
    nisa.tensor_tensor(dst=cand, data1=ids, data2=eq, op=nl.multiply)
    pen = _sb((R, 64))
    nisa.tensor_scalar(dst=pen, data=eq, op0=nl.multiply, operand0=-1e9, op1=nl.add, operand1=1e9)
    nisa.tensor_tensor(dst=cand, data1=cand, data2=pen, op=nl.add)
    tok = _sb((R, 1))
    nisa.tensor_reduce(dst=tok, op=nl.minimum, data=cand, axis=1, keepdims=True)
    return tok


def dsv41_dspark_kernel(
    # per step
    main_hidden, dwin_slot, x_shard, bwin_slot, bwin_mask, cos_m, sin_m, cos_b, sin_b, t_a,
    # draft-layer attention / mHC weights (store_dspark layout, stacked over the 3 draft layers)
    d_attn_norm, d_w1, d_q_norm, d_kv_norm, d_wq_b, d_sinks, d_wo_a, d_wo_b, d_hc_attn_fn, d_hc_attn_aff,
    d_hc_ffn_fn, d_hc_ffn_aff, main_proj, main_norm_w, d_norm_w, markov_embed, markov_head_t, lm_head_t, vocab_base,
    # draft-layer MoE (128 experts, 2 a rank)
    gamma_all, router_w_all, router_b_all, rgu_w_all, rgu_s_all, rd_w_all, rd_s_all, sgu_w_all, sgu_s_all, sd_w_all,
    sd_s_all, shared_affinities, rank_id, shared_rank_id,
    # draft window caches [3, 136, 512] (mutated) and the persistent drafts buffer [16, 5] fp32
    dwin_cache, io_drafts,
    chip_group: ReplicaGroup, ep_group: ReplicaGroup, tp_group: ReplicaGroup, vocab_group: ReplicaGroup,
    q_in_chip: int, eps: float, hc_eps: float, sinkhorn_iters: int, ep_size: int, tp_size: int, top_k: int,
    routed_scaling_factor: float, swiglu_limit: float, vocab_size: int, debug_trace: bool = False,
    _reset: bool = True,
):
    """Returns (drafts [16, 5] fp32 token ids (identical on every rank), dwin_cache)."""
    if _reset:
        reset_trace_names()
    prg = nl.program_id(0)
    cfg = dict(ratio=0, kv_source=False, index_source=False, cand_source=False, cand_user=False, eps=eps,
               scale=512 ** -0.5)
    # ---- 1. main_x of the verify rows -> each draft layer's window KV at the committed positions
    mx_rows = main_x_rows(main_hidden, main_proj, main_norm_w, chip_group, eps)
    own_mx = mx_rows[2 * q_in_chip:2 * q_in_chip + 2]
    # debug trace [8, T_SHARD, H]: 0 own main_x, 1+2j / 2+2j draft layer j's attn / block out (stream mean), 7 head in
    trace = nl.ndarray((8, T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="dsp_trace") \
        if debug_trace else None
    if debug_trace and prg == 0:
        nisa.dma_copy(dst=trace[0], src=own_mx)
    for j in range(3):
        attn_front.attn_front(own_mx, None, d_w1[j], None, d_q_norm[j], d_kv_norm[j], cos_m, sin_m,
                              dwin_slot, dwin_cache[j], chip_group, 0, False, False, eps, pre_normed=True)
    # ---- 2. the draft block through the 3 draft layers
    x0 = load_lane_residual_lnc2(x_shard, _PIPE_A)
    tiles = [x0] * HC
    pre_prev = _sb((P_MAX, T_SHARD, HC))
    nisa.memset(dst=pre_prev, value=0.0)
    nisa.memset(dst=pre_prev[0:P_MAX, 0:T_SHARD, 0:1], value=1.0)
    for j in range(3):
        # perf (as the target GK): mixers emitted into the sublayers' ReduceScatter waits; deltas loaded whole
        wa = mhc.load_mixer_weights(d_hc_attn_fn[j], d_hc_attn_aff[j], HC, H // P_MAX)
        sf = mhc.streams_fp32(tiles)
        bg_a = mhc.Background(mhc.mixer_gen(sf, wa, eps, hc_eps, sinkhorn_iters))
        x_rows = _publish_rows(mhc.combine(sf, pre_prev, nl.bfloat16), f"dspark_attn_in_{j}")
        nisa.core_barrier(data=x_rows, cores=(0, 1))
        w = dict(norm_w=d_attn_norm[j], w1=d_w1[j], q_norm_w=d_q_norm[j], kv_norm_w=d_kv_norm[j], wq_b=d_wq_b[j],
                 sinks=d_sinks[j], wo_a=d_wo_a[j], wo_b=d_wo_b[j])
        out_rows = nl.ndarray((T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name(f"dsp_ao{j}"))
        attn_layer.attn_layer(x_rows, w, dict(win=dwin_cache[j]),
                              dict(cos_q=cos_b, sin_q=sin_b, win_slot=bwin_slot, win_mask=bwin_mask), chip_group, cfg,
                              [0, 0], 0, out_rows=out_rows,
                              row_hook=bg_a.step, rs_hook=bg_a.finish)
        apre, apost, acomb = bg_a.finish()
        tiles = mhc.post(sf, apost, acomb, load_residual(out_rows))
        if debug_trace:
            _publish_lane_half(trace[1 + 2 * j], mhc.mean_streams(mhc.streams_fp32(tiles), nl.bfloat16))
        wf = mhc.load_mixer_weights(d_hc_ffn_fn[j], d_hc_ffn_aff[j], HC, H // P_MAX)
        sf2 = mhc.streams_fp32(tiles)
        bg_f = mhc.Background(mhc.mixer_gen(sf2, wf, eps, hc_eps, sinkhorn_iters))
        x2_rows = _publish_rows(mhc.combine(sf2, apre, nl.bfloat16), f"dspark_mlp_in_{j}")
        from . import moe as _moe_mod
        _moe_mod._IN_DRAFTER[0] = True
        mlp_out = dsv41_moe_decode_layer(
            x_shard=x2_rows, gamma=gamma_all[j], router_weights=router_w_all[j], router_bias=router_b_all[j],
            routed_gate_up_weights=rgu_w_all.view(nl.float8_e4m3)[j], routed_gate_up_weights_scale=rgu_s_all[j],
            routed_down_weights=rd_w_all.view(nl.float8_e4m3)[j], routed_down_weights_scale=rd_s_all[j],
            shared_gate_up_weights=sgu_w_all.view(nl.float8_e4m3)[j], shared_gate_up_weights_scale=sgu_s_all[j],
            shared_down_weights=sd_w_all.view(nl.float8_e4m3)[j], shared_down_weights_scale=sd_s_all[j],
            shared_affinities=shared_affinities, rank_id=rank_id, shared_rank_id=shared_rank_id,
            ep_replica_group=ep_group, tp_replica_group=tp_group, ep_size=ep_size, tp_size=tp_size, top_k=top_k,
            eps=eps, routed_scaling_factor=routed_scaling_factor, swiglu_limit=swiglu_limit, direct_out=True,
            expert_hook=bg_f.step, rs_hook=bg_f.finish, lane_pe=False)  # e23: slower in the drafter
        _moe_mod._IN_DRAFTER[0] = False
        fpre, fpost, fcomb = bg_f.finish()
        tiles = mhc.post(sf2, fpost, fcomb, load_residual(mlp_out))
        if debug_trace:
            _publish_lane_half(trace[2 + 2 * j], mhc.mean_streams(mhc.streams_fp32(tiles), nl.bfloat16))
        pre_prev = fpre
    # ---- 3. head logits of the block rows, then the sequential Markov chain
    hx = mhc.combine(mhc.streams_fp32(tiles), pre_prev, nl.bfloat16)
    hin = nl.ndarray((T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="dspark_head_in")
    _publish_lane_half(hin, hx)
    nisa.core_barrier(data=hin, cores=(0, 1))
    if debug_trace:
        if prg == 0:
            nisa.dma_copy(dst=trace[7], src=hin)
        nisa.core_barrier(data=trace, cores=(0, 1))
    rows = _gather_head_rows(hin, vocab_group, T_SHARD, H)
    logits, _tok = dsv41_head_tail(hidden_states=rows, gamma=d_norm_w, lm_head_weight_t=lm_head_t,
                                         vocab_base=vocab_base, vocab_replica_group=vocab_group,
                                         vocab_size=vocab_size, eps=eps, emit_logits=True,
                                         logits_out=nl.ndarray((NSLOT * ROWS, V_S), dtype=nl.float32,
                                                               buffer=nl.shared_hbm, name="dspark_logits"))
    # logits [128 rows (slot * 8 + block row), V_S] fp32, this rank's vocab shard; each LNC program wrote the columns
    # it computed, and both read all of them below
    nisa.core_barrier(data=logits, cores=(0, 1))
    vb = _sb((NSLOT, 1), nl.int32)  # this rank's vocab base on every slot partition (stride-0 DMA)
    nisa.dma_copy(dst=vb, src=vocab_base.ap(pattern=[[0, NSLOT], [1, 1]], offset=0), **_DMA)
    vbf = _sb((NSLOT, 1))
    nisa.tensor_copy(dst=vbf, src=vb)
    mh = _sb((P_MAX, MR // P_MAX, V_S), nl.bfloat16)  # k = c * 128 + p of the 256-wide markov rank
    nisa.dma_copy(dst=mh, src=markov_head_t.ap(pattern=[[V_S, P_MAX], [P_MAX * V_S, MR // P_MAX], [1, V_S]], offset=0),
                  **_DMA)
    tok = _sb((NSLOT, 1))
    ti = _sb((NSLOT, 1), nl.int32)
    nisa.dma_copy(dst=ti, src=t_a, **_DMA)
    nisa.tensor_copy(dst=tok, src=ti)
    drafts = _sb((NSLOT, NBLK))
    for i in range(NBLK):
        # markov bias of every slot's current token: embed row [256] -> @ markov_head^T shard [256, V_S]
        tc = _sb((NSLOT, 1))
        nisa.tensor_scalar(dst=tc, data=tok, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=float(vocab_size - 1))
        tu = _sb((NSLOT, 1), nl.uint32)
        nisa.tensor_copy(dst=tu, src=tc)
        emb = _sb((NSLOT, MR), nl.bfloat16)
        nisa.dma_copy(dst=emb, src=markov_embed.ap(pattern=[[MR, NSLOT], [1, MR]], offset=0,
                                                   vector_offset=tu[0:NSLOT, 0:1], indirect_dim=0))
        et = _sb((P_MAX, MR // P_MAX, NSLOT), nl.bfloat16)
        pe = nl.ndarray((P_MAX, MR // P_MAX, NSLOT), dtype=nl.bfloat16, buffer=nl.psum)
        for c in range(MR // P_MAX):
            nisa.nc_transpose(dst=pe[0:P_MAX, c, 0:NSLOT], data=emb[0:NSLOT, c * P_MAX:(c + 1) * P_MAX])
        nisa.tensor_copy(dst=et, src=pe)
        l = _sb((NSLOT, V_S))
        for c0 in range(0, V_S, 512):
            cw = min(512, V_S - c0)
            ps = nl.ndarray((NSLOT, 512), dtype=nl.float32, buffer=nl.psum)
            for c in range(MR // P_MAX):
                nisa.nc_matmul(dst=ps[0:NSLOT, 0:cw], stationary=et[0:P_MAX, c, 0:NSLOT], moving=mh[0:P_MAX, c, c0:c0 + cw],
                               accumulate=(c > 0))
            base = _sb((NSLOT, 512))
            nisa.dma_copy(dst=base[0:NSLOT, 0:cw], src=logits.ap(pattern=[[ROWS * V_S, NSLOT], [1, cw]],
                                                                  offset=i * V_S + c0), **_DMA)
            nisa.tensor_tensor(dst=l[0:NSLOT, c0:c0 + cw], data1=ps[0:NSLOT, 0:cw], data2=base[0:NSLOT, 0:cw],
                               op=nl.add)
        tok = _argmax_global(l, vbf, vocab_group)
        nisa.tensor_copy(dst=drafts[0:NSLOT, i:i + 1], src=tok)
    if prg == 0:
        nisa.dma_copy(dst=io_drafts, src=drafts)
    nisa.core_barrier(data=io_drafts, cores=(0, 1))
    if debug_trace:
        return io_drafts, dwin_cache, logits, trace
    return io_drafts, dwin_cache

