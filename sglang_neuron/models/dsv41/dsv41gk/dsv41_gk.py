"""DeepSeek-V4.1-Flash one-node decode giga kernel (Trn2 LNC2, 64 ranks): one call = 40 layers + head.

Topology (as Hy4's GK): 16 slots, one per chip; chip = 4 ranks x 2 programs = 8 lanes; ROWS = 8 verify rows a slot,
T_SHARD = 2 a rank (rank-in-chip q owns rows 2q, 2q+1). MoE EP64. Vocab-parallel head over all 64 ranks.

Per layer L (inference/model.py Transformer.forward / Block.forward):
    [engram L in (1, 14)]  streams += gate * value
    attn mixer (pre_a, post_a, comb_a) from the streams;  x = sum pre_prev * streams  (pre_prev: last FFN mixer)
    delta = attention(attn_norm(x));  streams = post_a delta + comb_a^T streams
    ffn mixer (pre_f, post_f, comb_f);  x = sum pre_a * streams;  delta = MoE(ffn_norm(x))
    streams = post_f delta + comb_f^T streams;  pre_prev = pre_f
head: x = sum pre_prev * streams -> final norm -> vocab-parallel lm_head -> sample/argmax.

CSA2 wiring: compressed KV of layer L comes from its latest KV source (2, 8, 14: ratio-2 caches comp_r2[0..2];
20: comp_r1); its selection from its latest index source (2, 8, 14, 20, 24, 28, 32, 36); index keys from the
latest owner (2, 8, 14, 20); layers 24..36 restrict scoring to layer 20's candidate blocks.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from dsv41gk.nk import load_lane_residual_lnc2, load_residual
from dsv41gk.nk import gather_head_rows as _gather_head_rows
from dsv41gk.nk import _publish_rows, _publish_lane_half
from dsv41gk.nk import reset_trace_names, unique_name

from . import attn_layer, engram, indexer, mhc, rows_device
from .engram_kernel import engram_device
from .head_sample import dsv41_head_tail
from .moe import dsv41_moe_decode_layer

P_MAX = 128
H = 5120
NL = 40
HC = 4
ROWS = 8
T_SHARD = 2
KV_SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
OWNERS = (2, 8, 14, 20)
CAND_SOURCE = 20
ENGRAM = (1, 14)
DSPARK_TARGETS = (37, 38, 39)
RATIOS = [0, 0] + [2] * 18 + [1] * 20
_PIPE_ATTN = 10
_PIPE_MLP = 11


def _latest(seq, L):
    return max(s for s in seq if s <= L)


def layer_cfg(L: int, eps: float):
    ratio = RATIOS[L]
    return dict(ratio=ratio, kv_source=L in KV_SOURCES, index_source=L in INDEX_SOURCES,
                cand_source=L == CAND_SOURCE, cand_user=L in INDEX_SOURCES and L > CAND_SOURCE, eps=eps,
                scale=512 ** -0.5)


@nki.jit
def dsv41_decode_giga_kernel_trn2(
    # ---- per step
    cos_c, sin_c, cos_s, sin_s, cos_g2, sin_g2, win_slot, win_mask, comp_slot_r2, comp_slot_r1,
    carry_r2, lens_r2, lens_r1, last_blk,
    # ---- attention / mHC / engram weights (store_attn layout)
    attn_norm, w1, w2_r2, w2_r1, w2_ix, q_norm, kv_norm, comp_norm, idx_wk_t, idx_k_norm, idx_wq_b, wq_b, sinks,
    wo_a, wo_b, hc_attn_fn, hc_attn_aff, hc_ffn_fn, hc_ffn_aff, eng_wkv, eng_qkw, norm_w, lm_head_t, vocab_base,
    # ---- MoE weights (store_moe layout, stacked over the 40 layers)
    gamma_all, router_w_all, router_b_all, rgu_w_all, rgu_s_all, rd_w_all, rd_s_all, sgu_w_all, sgu_s_all, sd_w_all,
    sd_s_all, shared_affinities, rank_id, shared_rank_id,
    # ---- caches (mutated in place)
    win_cache, comp_r2, comp_r1, idxk_r2, idxk_r1,
    # ---- persistent IO buffers (written in place: one IO address set for every call)
    io_tokens, io_state, io_main_hidden,
    # ---- groups / scalars
    chip_group: ReplicaGroup, ep_group: ReplicaGroup, tp_group: ReplicaGroup, vocab_group: ReplicaGroup,
    q_in_chip: int, num_layers: int, eps: float, hc_eps: float, sinkhorn_iters: int, ep_size: int, tp_size: int,
    top_k: int, routed_scaling_factor: float, swiglu_limit: float, vocab_size: int, debug_trace: bool = False,
    # ---- per-row sampling (None: greedy): resident [128, V_s] column hash / pad bias of this rank's vocab shard,
    # per-step [128, 1] noise key (int32), 1/T and noise sign (fp32: -1 sampled, 0 greedy) of every head row
    smp_colhash=None, smp_colbias=None, smp_keys=None, smp_inv=None, smp_neg=None,
    smp_topk=None, smp_topp=None,  # [128, 1] fp32 top_k (32 = off) / top_p (1 = off): the sample_filter variant
    debug_sel: bool = False,
    debug_route: bool = False,
    # ---- DSV41_ATTN_FP8: w1 / wq_b / wo_a / wo_b hold e4m3 codes (uint8); their [40, 2, N] fp32 output-column scales
    w1_s=None, wq_b_s=None, wo_a_s=None, wo_b_s=None,
    w1_q=None, wq_b_q=None, wo_a_q=None, wo_b_q=None,  # debug bisect (DSV41_ATTN_FP8_LAYERS): codes, bf16 kept  # debug (DSV41_DEBUG_ROUTE): every MoE layer's gathered [128, 384] affinities -> an output
    x_shard=None,
    # ---- engram rows: host-gathered emb_rows [2 layers, 2 rows, 6144] bf16 (per step), or on device
    # (engram_kernel.engram_device: eng_win [128, 4] int32 per step; the rest resident, this rank's table shards)
    emb_rows=None, eng_win=None, eng_limb0=None, eng_limb1=None, eng_cc=None, eng_pc=None, eng_oc=None, eng_ic=None,
    eng_sfirst=None, eng_sheld=None, eng_wt0=None, eng_st0=None, eng_wt1=None, eng_st1=None,
    # ---- verify rows built on the device (single-call step, step_kernel): x_shard = None; the rows' ids from
    # row_host_ids [128, 1] fp32 / the drafter's io_drafts [16, 5] fp32 (row_didx [128, 1] int32 >= 0), embeddings from
    # this rank's vocab shard embed_shard [2020, 5120] bf16, engram windows from row_tails [16, 3] int32
    row_host_ids=None, row_didx=None, row_tails=None, embed_shard=None, io_drafts=None,
    # ---- DSV41_KV_FP8=idx: [8, 2] int32 per step, each row's FP8 index-key record offsets (code byte, scale fp32
    # element) in the ratio-2 / ratio-1 caches (host-computed: device integer math is not exact above 2^24)
    idxo_r2=None, idxo_r1=None,
    _reset: bool = True,
    eng_debug: bool = False,  # tests: the device engram rows / ids as extra outputs (after the logits)
    emit_logits: bool = False,  # the head's [128, V_s] fp32 logit shard as an extra output (platform sampler rows)
):
    """Returns (tokens [128, 1] uint32, state_r2 [3, 8, 1024] fp32, win_cache, comp_r2, comp_r1, idxk_r2, idxk_r1)."""
    if _reset:
        reset_trace_names()
    indexer.LAST_MASK_FENCE[0] = None  # this trace's layer-20 mask fence (set by idx_select)
    from .attn_front import CACHE_FENCE
    CACHE_FENCE.clear()  # this trace's cache-write fences (DSV41_CACHE_FENCE)
    prg = nl.program_id(0)
    if row_host_ids is not None:
        rids = rows_device.verify_row_ids(row_host_ids, row_didx, io_drafts)
        x_shard = rows_device.embed_own_rows(rids, embed_shard, vocab_base, ep_group)
        if eng_limb0 is not None:
            eng_win = rows_device.windows(rids, row_tails)
    # long context: keys per lane (capacity / 8) and the lane tile of the runtime-length-bounded indexer
    # (indexer.idx_select); lanes are interleaved tiles, so attn_layer's lane_bases are lane ids
    kl2 = (comp_r2.shape[1] // 8, min(comp_r2.shape[1] // 8, indexer.IDX_TILE // 2))
    kl1 = (comp_r1.shape[0] // 8, min(comp_r1.shape[0] // 8, indexer.IDX_TILE))
    lb2 = lb1 = [2 * q_in_chip, 2 * q_in_chip + 1]

    if eng_win is not None:  # device engram: hash + world-sharded table lookup for both engram layers up front
        emb_rows, eng_ids = engram_device(eng_win, eng_limb0, eng_limb1, eng_cc, eng_pc, eng_oc, eng_ic, eng_sfirst,
                                    eng_sheld, eng_wt0, eng_st0, eng_wt1, eng_st1, ep_group)
    x0 = load_lane_residual_lnc2(x_shard, _PIPE_ATTN)
    tiles = [x0] * HC
    # initial pre mix: one-hot on stream 0 (make_identity_pre_mix)
    pre_prev = nl.ndarray((P_MAX, T_SHARD, HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=pre_prev, value=0.0)
    nisa.memset(dst=pre_prev[0:P_MAX, 0:T_SHARD, 0:1], value=1.0)

    state_r2 = io_state  # [3, 8, 1024] fp32
    # debug trace: per layer, [attn-sublayer out, block out] mean over the streams, this rank's rows
    trace = nl.ndarray((num_layers, 2, T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_trace") \
        if debug_trace else None
    # DSpark's target hidden: mean over the hc copies of the block inputs of layers 37, 38, 39 (own rows)
    main_hidden = io_main_hidden  # [3, T_SHARD, H] bf16
    positions = None
    cand_mask = None
    # long-context debug (DSV41_DEBUG_SEL): every index layer's inputs (qr, widx) and selection, layer 20's candidate
    # blocks -> extra outputs, so the host can re-derive the selections from the caches (tests/lc_sel_check.py)
    # DSV41_INDEXER_RERANK: per index layer, the rows' incomplete stage-1 groups (0 = the exact top-k is proven exact;
    # idx_exact.incomplete_groups), layer 20 = its selection + its candidate blocks -> the LAST output (runtime_core
    # takes it off the tuple and counts it)
    dbg_route = None
    if debug_route:
        dbg_route = nl.ndarray((num_layers, 128, 384), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_dbg_route")
    gbad = None
    if indexer.GATHER_CHECK:  # detector: per program and index layer, gathered positions neither -1 nor in range
        indexer.LAST_BAD.clear()
        gbad = nl.ndarray((2, len(INDEX_SOURCES), P_MAX, 1), dtype=nl.float32, buffer=nl.shared_hbm, name="o_gbad")
    idx_flags = None
    if indexer.RERANK:
        indexer.LAST_FLAGS.clear()
        idx_flags = nl.ndarray((len(INDEX_SOURCES), P_MAX, 1), dtype=nl.float32, buffer=nl.shared_hbm,
                               name="o_idx_flags")
    if debug_sel:
        dbg_qr = nl.ndarray((len(INDEX_SOURCES), ROWS, 1280), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_dbg_qr")
        dbg_w = nl.ndarray((len(INDEX_SOURCES), ROWS, 32), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_dbg_w")
        dbg_pos = nl.ndarray((len(INDEX_SOURCES), ROWS, 16, 32), dtype=nl.int32, buffer=nl.shared_hbm,
                             name="o_dbg_pos")
        dbg_blk = nl.ndarray((ROWS, 16, 128), dtype=nl.int32, buffer=nl.shared_hbm, name="o_dbg_blk")
    for L in range(num_layers):
        cfg = layer_cfg(L, eps)
        if comp_r1.shape[0] // 8 <= 2048:  # <= 2048 blocks in all: every block is a candidate
            cfg["cand_source"] = False
            cfg["cand_user"] = False
        ratio = cfg["ratio"]
        # ---- engram
        if L in ENGRAM:
            e = ENGRAM.index(L)
            kv = engram.engram(tiles, emb_rows[e], eng_wkv[e], eng_qkw[e], chip_group, eps)
            tiles = engram.engram_apply(tiles, kv, 2 * q_in_chip, eng_qkw[e], eps)
        if L in DSPARK_TARGETS:
            _publish_lane_half(main_hidden[DSPARK_TARGETS.index(L)], mhc.mean_streams(mhc.streams_fp32(tiles), nl.bfloat16))
        # ---- attention sublayer
        # perf: the sublayer input needs only the streams and the lagged pre; the mixer (mixes + Sinkhorn) is emitted
        # after the attention, where it fills the attention-out collective wait (same ops, bit-identical)
        wa = mhc.load_mixer_weights(hc_attn_fn[L], hc_attn_aff[L], HC, H // P_MAX)
        sf = mhc.streams_fp32(tiles)
        x_tile = mhc.combine(sf, pre_prev, nl.bfloat16)
        x_rows = _publish_rows(x_tile, f"attn_in_L{L}")
        nisa.core_barrier(data=x_rows, cores=(0, 1))
        _fl = __import__("os").environ.get("DSV41_ATTN_FP8_LAYERS")
        _in = _fl is None or int(_fl.split("-")[0]) <= L <= int(_fl.split("-")[1])
        if w1_s is not None and _in:  # FP8 attention weights: the codes as e4m3, the scales next to them
            cw = (w1_q, wq_b_q, wo_a_q, wo_b_q) if w1_q is not None else (w1, wq_b, wo_a, wo_b)
            w = dict(norm_w=attn_norm[L], w1=cw[0].view(nl.float8_e4m3)[L], q_norm_w=q_norm[L], kv_norm_w=kv_norm[L],
                     wq_b=cw[1].view(nl.float8_e4m3)[L], sinks=sinks[L], wo_a=cw[2].view(nl.float8_e4m3)[L],
                     wo_b=cw[3].view(nl.float8_e4m3)[L], w1_s=w1_s[L], wq_b_s=wq_b_s[L], wo_a_s=wo_a_s[L],
                     wo_b_s=wo_b_s[L])
        else:
            w = dict(norm_w=attn_norm[L], w1=w1[L], q_norm_w=q_norm[L], kv_norm_w=kv_norm[L], wq_b=wq_b[L],
                     sinks=sinks[L], wo_a=wo_a[L], wo_b=wo_b[L])
        caches = dict(win=win_cache[L])
        step = dict(cos_q=cos_c if ratio else cos_s, sin_q=sin_c if ratio else sin_s, win_slot=win_slot,
                    win_mask=win_mask)
        if ratio:
            src = _latest(KV_SOURCES, L)
            if ratio == 2:
                si = (2, 8, 14).index(src)
                caches["comp"] = comp_r2[si]
                caches["idxk"] = idxk_r2[(2, 8, 14).index(_latest(OWNERS, L))]
                step.update(cos_g=cos_g2, sin_g=sin_g2, comp_slot=comp_slot_r2, carry=carry_r2[si], lens=lens_r2,
                            idxo=idxo_r2)
            else:
                caches["comp"] = comp_r1
                caches["idxk"] = idxk_r1
                step.update(cos_g=cos_c, sin_g=sin_c, comp_slot=comp_slot_r1, lens=lens_r1, last_blk=last_blk,
                            idxo=idxo_r1)
        if cfg["kv_source"]:
            oi = OWNERS.index(L)
            w["comp_norm_w"] = comp_norm[oi]
            w["idx_wk_t"] = idx_wk_t[oi]
            w["idx_k_norm_w"] = idx_k_norm[oi]
            w["w2"] = w2_r2[(2, 8, 14).index(L)] if ratio == 2 else w2_r1[0]
        elif cfg["index_source"]:
            w["w2"] = w2_ix[(24, 28, 32, 36).index(L)]
        if cfg["index_source"]:
            w["idx_wq_b"] = idx_wq_b[INDEX_SOURCES.index(L)]
        out_rows = nl.ndarray((T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name(f"attn_out_L{L}"))
        bg_a = mhc.Background(mhc.mixer_gen(sf, wa, eps, hc_eps, sinkhorn_iters))
        nflag0 = len(indexer.LAST_FLAGS)
        nbad0 = len(indexer.LAST_BAD)
        _, pos_l, mask_l, fr = attn_layer.attn_layer(
            x_rows, w, caches, step, chip_group, cfg, lb2 if ratio == 2 else lb1, kl2 if ratio == 2 else kl1,
            carried_positions=positions, cand_mask=cand_mask, out_rows=out_rows,
            row_hook=bg_a.step, rs_hook=bg_a.finish)
        if cfg["index_source"]:
            positions = pos_l
        if cfg["cand_source"]:
            cand_mask = mask_l
        if gbad is not None and cfg["index_source"]:
            bl = indexer.LAST_BAD[nbad0:]
            j = INDEX_SOURCES.index(L)
            if not bl:
                bz = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=bz, value=0.0)
                nisa.dma_copy(dst=gbad[prg][j], src=bz)
            elif len(bl) == 1:
                nisa.dma_copy(dst=gbad[prg][j], src=bl[0])
            else:
                bacc = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=bacc, data1=bl[0], data2=bl[1], op=nl.add)
                for b_ in bl[2:]:
                    nisa.tensor_tensor(dst=bacc, data1=bacc, data2=b_, op=nl.add)
                nisa.dma_copy(dst=gbad[prg][j], src=bacc)
        if idx_flags is not None and cfg["index_source"] and prg == 0:
            fl = indexer.LAST_FLAGS[nflag0:]
            acc = fl[0]
            for f_ in fl[1:]:
                nisa.tensor_tensor(dst=acc, data1=acc, data2=f_, op=nl.add)
            nisa.dma_copy(dst=idx_flags[INDEX_SOURCES.index(L)], src=acc)
        if debug_sel and cfg["index_source"] and prg == 0:
            j = INDEX_SOURCES.index(L)
            nisa.dma_copy(dst=dbg_qr[j], src=fr["qr"])
            nisa.dma_copy(dst=dbg_w[j], src=fr["widx"])
            nisa.dma_copy(dst=dbg_pos[j], src=pos_l[0])
            if cfg["cand_source"]:
                nisa.dma_copy(dst=dbg_blk, src=indexer.LAST_BLOCK_SEL[0])
        if cfg["kv_source"] and ratio == 2 and prg == 0:
            nisa.dma_copy(dst=state_r2[(2, 8, 14).index(L)], src=fr["state"])
        apre, apost, acomb = bg_a.finish()
        delta = load_residual(out_rows)  # perf: out_rows is core-barriered, both halves readable
        tiles = mhc.post(sf, apost, acomb, delta)
        if debug_trace:
            _publish_lane_half(trace[L, 0], mhc.mean_streams(mhc.streams_fp32(tiles), nl.bfloat16))
        # ---- FFN (MoE) sublayer
        wf = mhc.load_mixer_weights(hc_ffn_fn[L], hc_ffn_aff[L], HC, H // P_MAX)
        sf2 = mhc.streams_fp32(tiles)
        bg_f = mhc.Background(mhc.mixer_gen(sf2, wf, eps, hc_eps, sinkhorn_iters))
        x2 = mhc.combine(sf2, apre, nl.bfloat16)
        x2_rows = _publish_rows(x2, f"mlp_in_L{L}")
        mlp_out = dsv41_moe_decode_layer(publish_affinities=debug_route,
            x_shard=x2_rows, gamma=gamma_all[L], router_weights=router_w_all[L], router_bias=router_b_all[L],
            routed_gate_up_weights=rgu_w_all.view(nl.float8_e4m3)[L], routed_gate_up_weights_scale=rgu_s_all[L],
            routed_down_weights=rd_w_all.view(nl.float8_e4m3)[L], routed_down_weights_scale=rd_s_all[L],
            shared_gate_up_weights=sgu_w_all.view(nl.float8_e4m3)[L], shared_gate_up_weights_scale=sgu_s_all[L],
            shared_down_weights=sd_w_all.view(nl.float8_e4m3)[L], shared_down_weights_scale=sd_s_all[L],
            shared_affinities=shared_affinities, rank_id=rank_id, shared_rank_id=shared_rank_id,
            ep_replica_group=ep_group, tp_replica_group=tp_group, ep_size=ep_size, tp_size=tp_size, top_k=top_k,
            eps=eps, routed_scaling_factor=routed_scaling_factor, swiglu_limit=swiglu_limit, direct_out=True,
            expert_hook=bg_f.step, rs_hook=bg_f.finish)
        if debug_route:
            mlp_out, aff_l = mlp_out
            if prg == 0:
                ra = nl.ndarray((128, 384), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=ra, src=aff_l)
                nisa.dma_copy(dst=dbg_route[L], src=ra)
        fpre, fpost, fcomb = bg_f.finish()  # perf: the FFN mixer is emitted into the MoE ReduceScatter wait
        delta2 = load_residual(mlp_out)
        tiles = mhc.post(sf2, fpost, fcomb, delta2)
        if debug_trace:
            _publish_lane_half(trace[L, 1], mhc.mean_streams(mhc.streams_fp32(tiles), nl.bfloat16))
        pre_prev = fpre
    nisa.core_barrier(data=state_r2, cores=(0, 1))
    if debug_trace:
        nisa.core_barrier(data=trace, cores=(0, 1))
    nisa.core_barrier(data=main_hidden, cores=(0, 1))
    # ---- head
    hx = mhc.combine(mhc.streams_fp32(tiles), pre_prev, nl.bfloat16)
    out = nl.ndarray((T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="dsv41_head_in")
    _publish_lane_half(out, hx)
    nisa.core_barrier(data=out, cores=(0, 1))
    rows = _gather_head_rows(out, vocab_group, T_SHARD, H)
    res = dsv41_head_tail(hidden_states=rows, gamma=norm_w, lm_head_weight_t=lm_head_t,
                                vocab_base=vocab_base, vocab_replica_group=vocab_group,
                                vocab_size=vocab_size, eps=eps, emit_logits=debug_trace or emit_logits,
                                sample=None if smp_keys is None else dict(colhash=smp_colhash, colbias=smp_colbias,
                                                                          keys=smp_keys, inv=smp_inv, neg=smp_neg),
                                logits_out=nl.ndarray((rows.shape[0], lm_head_t.shape[1]), dtype=nl.float32,
                                                      buffer=nl.shared_hbm, name="dsv41_head_logits")
                                if debug_trace or emit_logits else None,
                                filt=None if smp_topk is None else dict(k=smp_topk, p=smp_topp))
    tokens = res[-1]
    if debug_trace or emit_logits:
        nisa.core_barrier(data=res[0], cores=(0, 1))
    if prg == 0:
        nisa.dma_copy(dst=io_tokens, src=tokens)
    nisa.core_barrier(data=io_tokens, cores=(0, 1))
    out = (io_tokens, io_state, io_main_hidden, win_cache, comp_r2, comp_r1, idxk_r2, idxk_r1)
    if emit_logits:
        out = out + (res[0],)
    if eng_debug and eng_win is not None:
        out = out + (emb_rows, eng_ids)
    if debug_trace:
        out = out + (res[0], trace)
    if debug_sel:
        for t in (dbg_qr, dbg_w, dbg_pos, dbg_blk):
            nisa.core_barrier(data=t, cores=(0, 1))
        out = out + (dbg_qr, dbg_w, dbg_pos, dbg_blk)
    if dbg_route is not None:
        nisa.core_barrier(data=dbg_route, cores=(0, 1))
        out = out + (dbg_route,)
    if idx_flags is not None:
        nisa.core_barrier(data=idx_flags, cores=(0, 1))
        out = out + (idx_flags,)
    if gbad is not None:
        nisa.core_barrier(data=gbad, cores=(0, 1))
        out = out + (gbad,)
    return out
