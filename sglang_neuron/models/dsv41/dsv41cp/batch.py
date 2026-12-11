"""Batched finals (design, step 1): several requests' final segments in ONE encoder sub-chunk of n rows.

Each segment j covers true positions [S_j, S_j + n_j) of request j (S_j, n_j multiples of 512; the request's final segment
[tail_start(P_j), ceil512(P_j)) in exact mode), at chunk offsets [base_j, base_j + n_j) (base_j = sum of the earlier n's).
Request j's compressed context lives at a VIRTUAL offset O_j in one concatenated page table T (O_0 = 0, O_j = O_{j-1} +
512 * pages_{j-1}, pages_j = ceil512(P_j) / 512); every ADDRESS uses virtual positions v = O_j + p (slots, window rows,
context rows, qbound2, the indexer's per-row lower bound O_j / 2), every VALUE uses the true position p (rope, real,
Engram, ids). Since O_j is a multiple of 512, T[v // 512] = table_j[p // 512] and in-page offsets are unchanged.
Rows past the last segment are padding (real 0, page-0 slots). The returned st has the keys of step.encoder_inputs plus
"qlower2" [R] int32 (the indexer's first eligible ratio-2 group of each row)."""
from __future__ import annotations

import os
import time as _time_mod

import numpy as np
import torch

from dsv41cp import layout as L
from dsv41cp.ctxmap import context_row
from dsv41cp.step import _pages, _rows
from dsv41pf.layout import StepLayout

ON = os.environ.get("DSV41CP_BATCH_FINALS", "1") == "1"


def plan(segs, n: int, ctx_pages: int):
    """segs: [(S, n_seg, P, table)] -> (offset maps over the chunk: true pos, virtual pos, segment id, real) and the
    concatenated table T. Raises if the segments do not fit the chunk or the virtual context the bucket."""
    true = np.zeros(n, dtype=np.int64)
    virt = np.zeros(n, dtype=np.int64)
    seg = np.full(n, -1, dtype=np.int64)
    real = np.zeros(n, dtype=bool)
    T, O, base = [], 0, 0
    offs = []
    for j, (S, nj, P, table) in enumerate(segs):
        if S % L.GRANULE or nj % L.GRANULE or base + nj > n:
            raise ValueError(f"segment {j} [{S}, +{nj}) does not fit the {n}-row chunk at {base}")
        pages = -(-(S + nj) // L.GRANULE)
        tab = np.asarray(table, dtype=np.int64).reshape(-1)
        tj = np.zeros(pages, dtype=np.int64)
        m = min(pages, tab.size)
        tj[:m] = np.clip(tab[:m], 0, None)
        p = S + np.arange(nj)
        true[base:base + nj] = p
        virt[base:base + nj] = O + p
        seg[base:base + nj] = j
        real[base:base + nj] = p < P
        offs.append(O)
        T.append(tj)
        O += pages * L.GRANULE
        base += nj
    if O > ctx_pages * L.GRANULE:
        raise ValueError(f"virtual context {O} exceeds the bucket {ctx_pages * L.GRANULE}")
    return true, virt, seg, real, np.concatenate(T), offs, O


def encoder_inputs_multi(rank: int, segs, n: int, rope: dict, *, ctx_pages: int, pieces: int = 1, write_from=None) -> dict:
    """This rank's st of a batched encoder sub-chunk (see the module doc). write_from[j]: request j's cached prefix
    (KEEP_PREFIX: rows below it address page 0); default S_j."""
    true, virt, seg, real, T, offs, vend = plan(segs, n, ctx_pages)
    lay = StepLayout(n, L.BLOCK, L.CP, L.TP)
    c, t = L.coords(rank)
    tt = torch.tensor([t])
    tab = torch.as_tensor(T, dtype=torch.int64)
    need = max(ctx_pages, -(-vend // L.GRANULE))
    if tab.numel() < need:
        tab = torch.cat([tab, torch.zeros(need - tab.numel(), dtype=torch.int64)])
    res, cpo = lay.res_off[rank].numpy(), lay.cp_off[c].numpy()
    pos_t, pos_v = torch.as_tensor(true[res]), torch.as_tensor(virt[res])      # residual rows: true / virtual
    posQ_t, posQ_v = torch.as_tensor(true[cpo]), torch.as_tensor(virt[cpo])    # CP rows
    seg_r, seg_q = seg[res], seg[cpo]
    st = {}
    st["cos_b"], st["sin_b"] = _rows(rope["base"], pos_t)
    st["cos_c"], st["sin_c"] = _rows(rope["comp"], pos_t)
    st["cosQ_b"], st["sinQ_b"] = _rows(rope["base"], posQ_t)
    st["cosQ_c"], st["sinQ_c"] = _rows(rope["comp"], posQ_t)
    st["cosG"], st["sinG"] = _rows(rope["comp"], pos_t[0::2])
    st["real"] = torch.as_tensor(real[res]).float()
    st["ident"] = torch.arange(max(n, 256), dtype=torch.int64)
    st["qbound2"] = ((pos_v + 1) // 2 - 1).to(torch.int32)
    lower = np.array([offs[s] // 2 if s >= 0 else 0 for s in seg_r], dtype=np.int32)
    st["qlower2"] = torch.as_tensor(lower) if os.environ.get("DSV41CP_BATCH_NOLOWER") != "1" else torch.zeros_like(torch.as_tensor(lower))  # noqa: E501 NOLOWER: negative control only
    st["kvalid2"] = torch.tensor([vend // 2], dtype=torch.int32)
    st["expert0"] = torch.tensor([rank * 6], dtype=torch.int64)
    st["cp_row0"] = torch.tensor([c * L.TP * lay.R], dtype=torch.int64)
    st["moe_ovf"] = torch.zeros(40, 3, dtype=torch.int32)
    mine = L.kv_rows_of(n, t)
    st["win_mine"] = mine
    st["win_slots"] = L.latent_slots_t(posQ_v.index_select(0, mine), tab, tt)
    # window: the union of every segment's window pages [kp0_j, kp1_j) (virtual page indices, segment order)
    wpages, kbase = [], []
    for j, (S, nj, P, table) in enumerate(segs):
        v0 = offs[j] + S
        kp0 = (v0 - L.WIN) // L.GRANULE if S > 0 else v0 // L.GRANULE
        kp1 = kp0 + nj // L.GRANULE + 1  # WIN_FIXED shape (a segment's first page is never read at S = 0)
        kbase.append((kp0, len(wpages)))
        wpages.extend(range(kp0, kp1))
    # one window-union shape a batch size: b x (TAIL_N / 512 + 1) pages (exact segments are <= TAIL_N rows), padded with
    # virtual page 0 (never referenced by a row's window rows) -> one program variant per batched program
    wp_fixed = len(segs) * (L.TAIL_N // L.GRANULE + 1)
    if len(wpages) > wp_fixed:
        raise ValueError(f"window union {len(wpages)} pages > {wp_fixed}")
    wpages += [0] * (wp_fixed - len(wpages))
    wp_total = len(wpages)
    st["win_ctx"] = (_pages(tab, 0, tab.numel())[torch.as_tensor(wpages)][:, None] * L.WIN_SUB
                     + torch.arange(L.WIN_SUB)[None]).reshape(-1)
    st["win_live"] = torch.tensor([1], dtype=torch.int32)
    q = pos_v[:, None] - (L.WIN - 1) + torch.arange(L.WIN)[None, :]  # [R, 128] virtual window positions
    qt = pos_t[:, None] - (L.WIN - 1) + torch.arange(L.WIN)[None, :]  # true (for the q >= 0 test)
    rows = torch.full(q.shape, -1, dtype=torch.int64)
    for j in range(len(segs)):
        kp0, at = kbase[j]
        sel = torch.as_tensor(seg_r == j)
        if sel.any():
            qj = q[sel] - (kp0 - at) * L.GRANULE  # position within the union page list
            rows[sel] = context_row(qj.clamp(min=0), wp_total, 1)
    st["win_rows"] = torch.where((qt >= 0) & torch.as_tensor(seg_r >= 0)[:, None], rows, torch.full_like(rows, -1)).to(torch.int32)
    gq_v = posQ_v[0::2]
    gm = L.cmp2_rows_of(n, t)
    st["cmp2_mine"] = gm
    st["cmp2_slots"] = L.cmp2_slots_t(gq_v.index_select(0, gm), tab, tt)
    st["idx2_slots"] = L.idx2_slots_t(gq_v, tab)
    st["idx1_slots"] = L.index_slots_t(posQ_v, tab)
    # KEEP_PREFIX per request (+ padding rows -> page 0): rows below the request's write_from never written
    wf = [offs[j] + (write_from[j] if write_from is not None else segs[j][0]) for j in range(len(segs))]
    wfq = torch.as_tensor(np.array([wf[s] if s >= 0 else 1 << 40 for s in seg_q], dtype=np.int64))

    def keep(slots, p, w, rpp):
        return torch.where(p >= w, slots, slots % rpp)
    st["win_slots"] = keep(st["win_slots"], posQ_v.index_select(0, mine), wfq.index_select(0, mine), L.WIN_SUB)
    st["cmp2_slots"] = keep(st["cmp2_slots"], gq_v.index_select(0, gm), wfq[0::2].index_select(0, gm), L.CMP2_SUB)
    st["idx2_slots"] = keep(st["idx2_slots"], gq_v, wfq[0::2], L.GROUPS)
    st["idx1_slots"] = keep(st["idx1_slots"], posQ_v, wfq, L.BLOCK)
    pg = _pages(tab, 0, ctx_pages)
    st["cmp2_ctx"] = (pg[:, None] * L.CMP2_SUB + torch.arange(L.CMP2_SUB)[None]).reshape(-1)
    st["idx2_ctx"] = (pg[:, None] * L.GROUPS + torch.arange(L.GROUPS)[None]).reshape(-1)
    ptok = ctx_pages * L.GRANULE // pieces
    st["live_pieces"] = torch.tensor([max(1, -(-vend // ptok))], dtype=torch.int32)
    st["ctx_pages"], st["pieces"] = int(ctx_pages), int(pieces)
    st["pos"] = pos_t
    st["seg"] = torch.as_tensor(seg_r)
    return st


def eligible(eng, S: int, P: int) -> bool:
    """A final fits one segment when its new tokens start at or after the tail window: S >= tail_start(P)."""
    return S >= L.tail_start(P) and P > 0


def fallback_reason(eng, reqs):
    """Why reqs cannot run as one batched call (None = they can): the switch off, not exactly 2 requests, a final with
    S < tail_start(P) (n_new > ~3,500), or their pages over the context bucket."""
    if not ON:
        return "DSV41CP_BATCH_FINALS off"
    if len(reqs) != 2:
        return f"{len(reqs)} requests (b = 2 only)"
    pages = 0
    for r in reqs:
        P, S = len(r["ids_full"]), int(r["prefix_len"])
        if not eligible(eng, S, P):
            return f"request {r['key']}: S {S} < tail_start {L.tail_start(P)}"
        pages += -(-P // L.GRANULE)
    if pages > eng.ctx_pages:
        return f"{pages} pages > the {eng.ctx_pages}-page bucket"
    return None


def warm(eng, out=None):
    """warm_serving hook (DSV41CP_BATCH_FINALS=1): one batched pair on scratch pages traces / loads every batched program
    variant (one shape a program), so no compile happens under traffic. Returns None."""
    if not ON or eng.stub:
        return None
    from dsv41cp import engine as _E
    pairs = [(3000, 20001)] + ([(300, 1000), (1000, 3000)] if _E.SMALL_FINAL else [])  # A1: 1536 -> 2048, 4096 -> 4096 rows
    dt = sum(_warm_pair(eng, pr) for pr in pairs)  # the batched finals' time (as before: not the pairs' chunk calls)
    if out is not None:
        out["batched_finals"] = round(dt, 1)
    eng.log(f"warm_serving: batched finals warm {dt:.1f} s") if eng.rank == 0 else None
    return None


def _warm_pair(eng, pair):
    rng = np.random.default_rng(1)
    reqs = []
    for j, P in enumerate(pair):
        ids = rng.integers(1000, 100000, size=P).tolist()
        table = (np.arange(-(-P // L.GRANULE)) + 1 + j * 64).astype(np.int32)
        S = L.tail_start(P)
        s = 0
        while s < S:
            n = min(16384, S - s)
            eng.prefill_step(ids[s:s + n], None, table, s, False, key=f"__bw{j}", ids_full=ids[:s + n])
            s += n
        eng.abort(f"__bw{j}")
        reqs.append(dict(ids_chunk=ids[S:], block_table=table, prefix_len=S, key=f"__bw{j}", ids_full=ids))
    t0 = _time_mod.time()
    prefill_finals(eng, reqs)
    for r in reqs:
        eng.release(r["key"])
    return _time_mod.time() - t0


def small_batch_nb(segs, default: int) -> int:
    """SMALL_FINAL: the batched chunk's bucket (one for all members): the smallest small bucket holding every member's
    segment and tail rows at its chunk offset (engine.final_need), else `default`."""
    from dsv41cp import engine as _E
    need, base = 0, 0
    for F, n, P, _t in segs:
        need, base = max(need, base + max(n, _E.final_need(P, F))), base + n
    return _E.small_nb(need, default)


def prefill_finals(eng, reqs, sampling=None):
    """(DSV41CP_FENCE: the call inside the platform fence's model_call, as engine.prefill_step.) See _prefill_finals."""
    f = getattr(eng, "_fence", None)
    if f is not None and not getattr(eng, "_fence_enc", False):
        return f.model_call(_prefill_finals)(eng, reqs, sampling)
    return _prefill_finals(eng, reqs, sampling)


def _prefill_finals(eng, reqs, sampling=None):
    """Batched finals: reqs = [dict(ids_chunk, block_table, prefix_len, key, ids_full)], every one eligible().
    One encoder sub-chunk of 16,384 rows holds each request's final segment [tail_start(P), ceil512(P)); then one tail
    (today's programs) a request. Returns a list of outs (as prefill_step's final), small regions stored per key.
    The program names are today's (the engine's compiled functions are reused; the batched inputs -- qlower2, the union
    window -- make dynamo trace a second variant of each encoder program); warm_serving must have run."""
    from dsv41cp import programs as PR
    from dsv41cp import tail as T
    from dsv41cp.mlp import mlp_block
    import time as _time
    t_start = _time.time()
    fb = fallback_reason(eng, reqs)
    if fb:  # not batchable: the engine runs them as two single finals itself (same results, no new program)
        eng.log(f"batched finals: fallback to single finals ({fb})") if eng.rank == 0 else None
        outs = []
        for r in reqs:
            ids = np.asarray(r["ids_full"], dtype=np.int64)
            S = int(r["prefix_len"])
            outs.append(eng.prefill_step(ids[S:], None, r["block_table"], S, True, key=r["key"], sampling=sampling,
                                         ids_full=ids))
        return outs
    b, nb = eng.base, 16384
    assert eng.single, "batched finals need the single context bucket"
    cp, pc = eng.ctx_pages, eng.pieces
    segs, wfs, R = [], [], []
    for r in reqs:
        ids = np.asarray(r["ids_full"], dtype=np.int64)
        S = int(r["prefix_len"]); P = len(ids)  # noqa: E702
        if not eligible(eng, S, P):
            raise ValueError(f"request {r['key']}: S {S} < tail_start {L.tail_start(P)}")
        T0 = __import__("dsv41cp.btail", fromlist=["plan"]).final_start(S, P)  # the segment start: L.tail_start(P); S1: btail.final_start
        segs.append((T0, -(-P // L.GRANULE) * L.GRANULE - T0, P, np.asarray(r["block_table"])))
        wfs.append(S)
        R.append((r, ids, S, P, T0))
    from dsv41cp import engine as _E
    if _E.SMALL_FINAL:  # A1: one chunk for both members -> the smallest small bucket holding the segments (+ tails)
        nb = small_batch_nb(segs, nb)
    true, virt, seg, real, Tcat, offs, vend = plan(segs, nb, cp)
    for r, _i, _S, P_, _T in R:  # DSV41CP_WINHEAD_EARLY: every final's win_head inputs before the encoder launches
        __import__("dsv41cp.winhead", fromlist=["prep"]).prep(eng, r["key"], torch.as_tensor(np.asarray(r["block_table"]), dtype=torch.int64), P_)
    st = __import__("dsv41cp.kv8", fromlist=["kv8"]).add_counter(encoder_inputs_multi(eng.rank, segs, nb, eng.rope, ctx_pages=cp, pieces=pc, write_from=wfs), eng)
    dv = lambda x: x.to(eng.dev) if isinstance(x, torch.Tensor) else x  # noqa: E731
    ints = {k: v for k, v in st.items() if not isinstance(v, torch.Tensor)}
    std = {k: dv(v) for k, v in st.items() if isinstance(v, torch.Tensor) and k not in ("seg", "pos")}
    if _E._enc2_on():  # ENC2: the batched sub-chunk as the engine's 4 executions (dsv41cp/enc2.py)
        from dsv41cp import enc2 as E2
        es, base = [], 0
        for j, (r, ids, S, P, T0) in enumerate(R):
            es.append((base, T0, segs[j][1], P, ids))
            base += segs[j][1]
        st.update(E2.host_rows(nb, eng.rank, es))
        st.update(E2.carry_sel(nb, eng.rank, [(T0 - b_, P) for b_, T0, _n, P, _i in es]))
        ints = {k: v for k, v in st.items() if not isinstance(v, torch.Tensor)}
        std = {k: dv(v) for k, v in st.items() if isinstance(v, torch.Tensor) and k not in ("seg", "pos")}
        h, pre, _own, carry_r2e = E2.subchunk(eng, nb, cp, pc, st, ints, std)
        carries = None
    else:
        h, pre, carries, carry_r2e = _encoder_today(eng, b, nb, cp, pc, st, ints, std, R)
    return _finals_tail(eng, b, nb, cp, pc, R, segs, h, pre, carries, carry_r2e, sampling, t_start)


def _encoder_today(eng, b, nb, cp, pc, st, ints, std, R):
    from dsv41cp import programs as PR
    dv = lambda x: x.to(eng.dev) if isinstance(x, torch.Tensor) else x  # noqa: E731
    pos, sg = st["pos"].numpy(), st["seg"].numpy()
    tok = np.zeros(len(pos), dtype=np.int64)
    hr = None
    eg = [np.zeros((len(pos), 6144), dtype=np.float32) for _ in range(2)]
    eg = [torch.zeros((len(pos), 6144), dtype=torch.bfloat16) for _ in range(2)]
    for j, (r, ids, S, P, T0) in enumerate(R):
        m = np.nonzero(sg == j)[0]
        if not len(m):
            continue
        pj = np.minimum(pos[m], P - 1)
        tok[m] = np.where(pos[m] < P, ids[pj], 0)
        hj = b.tables.engram_hashes(ids, pj)
        for li in range(2):
            eg[li][torch.as_tensor(m)] = b.tables.engram_rows(li, hj[:, li])
    h0 = dv(b.tables.embed_rows(tok))
    emb = [dv(e) for e in eg]
    sv, names = list(eng.stores.values()), list(eng.stores.keys())

    def stores_of(svals):
        return dict(zip(names, svals))
    h, pre = b._run(f"cp_pre{nb}_{cp}", lambda W0, W1, h0_, e1, st_, *svals, ints=ints: PR.enc_pre(
        [W0, W1], eng.cfg, eng.comm, eng.kern, eng.t, h0_, e1, dict(st_, **ints), stores_of(svals), tag=f"p{nb}"),
        b.W[0], b.W[1], h0, emb[0], std, *sv)
    carries = []
    for gi, (a_, z_) in enumerate(PR.GROUPS):
        Ws = b.W[a_:z_]
        carry = b._run(f"cp_kvsrc{a_}_{nb}", lambda W_, h_, pre_, e_, st_, *svals, a_=a_, ints=ints:
                       PR.enc_kvsrc(W_, a_, eng.cfg, eng.comm, eng.kern, eng.t, h_, pre_, dict(st_, **ints),
                                    stores_of(svals), emb=e_ if a_ == 14 else None), b.W[a_], h, pre, emb[1], std, *sv)
        cb = eng.cbuf
        sgk = {k: std[k] for k in ("cmp2_ctx", "idx2_ctx", "live_pieces", "kvalid2")}
        if "tiles2" in cb:  # READ8 (the engine's gatB signature: the IDX2 tile buffer is a program input too)
            b._run(f"cp_gatB{gi}_{cp}_{pc}", lambda st_, c2, k2, t2, *svals, gi=gi, ints=ints: PR.enc_gather(
                gi, eng.comm, eng.kern, dict(st_, **ints), stores_of(svals), tag=f"q{gi}",
                bufs={"comp2": c2, "keys2": k2, "tiles2": t2}), sgk, cb["comp2"], cb["keys2"], cb["tiles2"], *sv)
        else:
            b._run(f"cp_gatB{gi}_{cp}_{pc}", lambda st_, c2, k2, *svals, gi=gi, ints=ints: PR.enc_gather(
                gi, eng.comm, eng.kern, dict(st_, **ints), stores_of(svals), tag=f"q{gi}",
                bufs={"comp2": c2, "keys2": k2}), sgk, cb["comp2"], cb["keys2"], *sv)
        h, pre, _ = b._run(f"cp_grpS{a_}_{nb}_{cp}", lambda Ws_, h_, pre_, e_, st_, comp_, keys_, *svals, a_=a_, ints=ints:
                           PR.enc_group(Ws_, a_, eng.cfg, eng.comm, eng.kern, eng.t, h_, pre_, dict(st_, **ints),
                                        stores_of(svals), emb=e_ if a_ == 14 else None, tag=f"g{a_}_{nb}",
                                        comp=comp_, keys=keys_), Ws, h, pre, emb[1], std, cb["comp2"], cb["keys2"], *sv)
        carries.append(carry)
    if eng.nL > 20:
        b._run(f"cp_l20_{nb}", lambda W, h_, pre_, st_, *svals, ints=ints: PR.enc_l20(
            W, eng.cfg, eng.comm, h_, pre_, dict(st_, **ints), stores_of(svals)), b.W[20], h, pre, std, *sv)
    return h, pre, carries, None


def _finals_tail(eng, b, nb, cp, pc, R, segs, h, pre, carries, carry_r2e, sampling, t_start):
    from dsv41cp import engine as _E
    from dsv41cp import tail as T
    from dsv41cp.mlp import mlp_block
    import time as _time
    dv = lambda x: x.to(eng.dev) if isinstance(x, torch.Tensor) else x  # noqa: E731
    outs, base = [], 0
    for j, (r, ids, S, P, T0) in enumerate(R):
        key, table = r["key"], torch.as_tensor(np.asarray(r["block_table"]), dtype=torch.int64)
        s0 = T0 - base  # the chunk as if it started s0 (this request's rows at chunk offset `base`)
        base += segs[j][1]
        out = {"P": P, "timing": {"chunks": [("batched", nb)]}}
        stt = T.tail_inputs(eng.rank, P, eng.rope, table, chunk_start=s0, chunk_n=nb, ctx_pages=cp, pieces=pc)
        Rt = T.tail_plan(P)[1] // L.WORLD
        stt.update({"expert0": torch.tensor([eng.rank * 6], dtype=torch.int64),
                    "moe_ovf": torch.zeros(40, 3, dtype=torch.int32),
                    "cp_row0": torch.tensor([eng.c * L.TP * Rt], dtype=torch.int64)})
        stt = {k: dv(v) for k, v in stt.items()}
        W = {i: b.W[i] for i in range(20, 40)}
        kt = getattr(eng, "kern_tail", None) or eng.kern
        sgt = {k: stt[k] for k in ("lat_ctx", "idx_ctx", "live_pieces", "vcs")}
        if "tiles1" in eng.cbuf:  # READ8: the IDX1 tile buffer too (as the engine's cp_tgat)
            b._run(f"cp_tgat_{cp}_{pc}", lambda st_, c1, i1, ob, kb, tb: T.gather_context(
                eng.comm, eng._kern_into(ob, kb, tb), c1, i1, st_, cp, pc, tag="tg")[0][:1],
                sgt, eng.stores["cmp1"], eng.stores["idx1"], eng.cbuf["comp1"], eng.cbuf["keys1"], eng.cbuf["tiles1"])
        else:
            b._run(f"cp_tgat_{cp}_{pc}", lambda st_, c1, i1, ob, kb: T.gather_context(
                eng.comm, eng._kern_into(ob, kb), c1, i1, st_, cp, pc, tag="tg")[0][:1],
                sgt, eng.stores["cmp1"], eng.stores["idx1"], eng.cbuf["comp1"], eng.cbuf["keys1"])
        res = T.run_tail(W, b.Wm, eng.cfg, eng.comm, kt, eng.t, h, pre, stt, eng.cbuf["comp1"], eng.cbuf["keys1"],
                         ctx_pages=cp, pieces=pc, ffn=mlp_block, run=_E.nb_run(b._run, nb), gathered=True)
        carry_r2 = __import__("dsv41cp.winhead", fromlist=["run"]).run(eng, key, table, P, carry_r2e[j] if carries is None else eng._carry(carries, (s0, nb), P))  # contract v2 win_head (ENC2: picked in-graph)
        from dsv41cp import engine as E
        if E.HEAD_DEV:
            if getattr(eng, "_head_w", None) is None:
                raise RuntimeError("device head not loaded: run warm_serving first")
            lg = b._run("cp_head_dev", lambda w_, n_, x_: E._head_dev(eng.comm, w_, n_, x_), eng._head_w, eng._head_n,
                        res["x_last"].reshape(1, -1))
        if eng.rank == 0:
            logits = (lg.reshape(-1).float().cpu() if E.HEAD_DEV else
                      b.head.logits(res["x_last"].reshape(-1).cpu().to(torch.bfloat16)))
            out["logits"] = logits
            from dsv41pf.engine import _sample
            out["first_token"] = _sample(logits, sampling)
            eng._small[key] = {"win_tail": res["win_tail"], "dspark_win": res["dspark_win"],
                               "carry_r2": carry_r2.to(eng.dev)}
            out["main_hidden"] = res["main_hidden"].cpu()
        eng._inflight.pop(key, None)
        out["timing"]["s"] = __import__("dsv41cp.kv8", fromlist=["kv8"]).final_check(eng, out, round(_time.time() - t_start, 3))
        outs.append(out)
    total = round(_time.time() - t_start, 3)
    for j, o in enumerate(outs):  # timing: "chunks" [("batched", 16384)], "s" = call start -> this request's logits,
        o["timing"].update(batched=len(outs), batch_index=j, call_s=total)  # call_s = the whole engine call
    return outs
