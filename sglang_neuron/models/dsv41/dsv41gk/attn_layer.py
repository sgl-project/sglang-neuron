"""One DeepSeek-V4.1 decode attention layer on a chip: front -> (indexer | carried selection) -> core.

attn_layer returns (out_rows [2, H] bf16 shared HBM = this rank's attention delta rows, lane-owned halves,
positions [8, 16, 32] int32 private HBM = the selection this layer used (index sources publish theirs for the
following reuse layers), the candidate mask (layer 20), front tiles)."""

import nki.isa as nisa
import nki.language as nl

from . import attn_front, attn_core, indexer

_DMA = {"dge_mode": nisa.dge_mode.none}


def attn_layer(x_rows, w, caches, step, chip_group, layer_cfg, lane_bases, kl, carried_positions=None,
               cand_mask=None, out_rows=None, force_positions=None, rs_hook=None, row_hook=None):
    """w: dict of this layer's weights; caches: dict win / comp / idxk (HBM, mutated); step: dict of per-step
    tensors (cos_q, sin_q, cos_g, sin_g, win_slot, comp_slot, carry, win_mask, lens, last_blk);
    layer_cfg: dict(ratio, kv_source, index_source, cand_source, cand_user, eps, scale)."""
    prg = nl.program_id(0)
    c = layer_cfg
    fr = attn_front.attn_front(
        x_rows, w["norm_w"], w["w1"], w.get("w2"), w["q_norm_w"], w["kv_norm_w"], step["cos_q"], step["sin_q"],
        step["win_slot"], caches["win"], chip_group, c["ratio"], c["kv_source"], c["index_source"], c["eps"],
        comp_norm_w=w.get("comp_norm_w"), idx_wk_t=w.get("idx_wk_t"), idx_k_norm_w=w.get("idx_k_norm_w"),
        cos_g=step.get("cos_g"), sin_g=step.get("sin_g"), comp_slot=step.get("comp_slot"),
        carry_in=step.get("carry"), comp_cache=caches.get("comp"), idxk_cache=caches.get("idxk"),
        w1_pre=w.get("w1_pre"), w1_s=w.get("w1_s"), idxo=step.get("idxo"))
    positions, new_mask = carried_positions, None  # positions: (selection [8,16,32], key-major [128, 8, 4])
    if c["index_source"]:
        q_t = indexer.idx_query(fr["qr"], w["idx_wq_b"], fr["cos_q"], fr["sin_q"])
        hw = indexer.head_weights(fr["widx"])
        sel, new_mask, sel_km = indexer.idx_select(
            q_t, hw, caches["idxk"], step["lens"], lane_bases[prg], kl, chip_group,
            cand_mask=cand_mask if c.get("cand_user") else None, cand_source=c.get("cand_source", False),
            last_blk=step.get("last_blk"))
        positions = (sel, sel_km)
    if force_positions is not None:  # test hook: attend over a given selection
        positions = (None, force_positions)  # key-major [128, 8, 4]
    if out_rows is None:
        out_rows = nl.ndarray((2, x_rows.shape[1]), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    attn_core.attn_core(fr["qr"], step["cos_q"], step["sin_q"], w["wq_b"], w["sinks"], caches["win"],
                        step["win_mask"], w["wo_a"], w["wo_b"], out_rows, chip_group, c["scale"],
                        comp_cache=caches.get("comp") if c["ratio"] else None,
                        positions_km=positions[1] if c["ratio"] else None, rs_hook=rs_hook,
                        row_hook=row_hook, wq_pre=w.get("wq_pre"), wq_b_s=w.get("wq_b_s"),
                        wo_a_s=w.get("wo_a_s"), wo_b_s=w.get("wo_b_s"))
    return out_rows, positions, new_mask, fr


def attn_layer_test(x_rows, norm_w, w1, w2, q_norm_w, kv_norm_w, comp_norm_w, idx_wk_t, idx_k_norm_w, idx_wq_b,
                    wq_b, sinks, wo_a, wo_b, cos_q, sin_q, cos_g, sin_g, win_slot, comp_slot, carry, win_mask, lens,
                    last_blk, win_cache, comp_cache, idxk_cache, force_pos, chip_group, lane_bases, kl, ratio,
                    kv_source, index_source, eps, scale, use_force=False):
    w = dict(norm_w=norm_w, w1=w1, w2=w2 if w2.shape[-1] > 1 else None, q_norm_w=q_norm_w, kv_norm_w=kv_norm_w,
             comp_norm_w=comp_norm_w, idx_wk_t=idx_wk_t, idx_k_norm_w=idx_k_norm_w, idx_wq_b=idx_wq_b, wq_b=wq_b,
             sinks=sinks, wo_a=wo_a, wo_b=wo_b)
    caches = dict(win=win_cache, comp=comp_cache, idxk=idxk_cache)
    step = dict(cos_q=cos_q, sin_q=sin_q, cos_g=cos_g, sin_g=sin_g, win_slot=win_slot, comp_slot=comp_slot,
                carry=carry, win_mask=win_mask, lens=lens, last_blk=last_blk)
    cfg = dict(ratio=ratio, kv_source=kv_source, index_source=index_source, cand_source=False, cand_user=False,
               eps=eps, scale=scale)
    out = nl.ndarray((2, x_rows.shape[1]), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_attn")
    _, pos, _, _ = attn_layer(x_rows, w, caches, step, chip_group, cfg, lane_bases, kl, out_rows=out,
                              force_positions=force_pos if use_force else None)
    op = nl.ndarray((8, 16, 32), dtype=nl.int32, buffer=nl.shared_hbm, name="o_pos")
    if nl.program_id(0) == 0 and pos is not None and not use_force:
        nisa.dma_copy(dst=op, src=pos[0])
    return out, win_cache, comp_cache, idxk_cache, op
