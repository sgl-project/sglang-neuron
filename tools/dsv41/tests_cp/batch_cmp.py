"""Boundary-suite cell "co-batched == alone" (batched finals step 1, b = 2): for each pair (A, B) the two requests' finals
run (i) alone (prefill_step, each on its own pages) and (ii) together (dsv41cp.batch.prefill_finals, on fresh pages with
the same history); every store row of positions < P (28 stores, this rank's rows), the logits, win_tail / dspark_win /
carry_r2 must be bitwise equal, for both requests, both orders. Config as the suite (cp_split6 defaults).
  torchrun --nproc-per-node 64 tests_cp/batch_cmp.py"""
import os
import sys
import time
import traceback

sys.path.insert(0, os.environ.get("BS_TREE", __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))))
os.environ["DSV41CP_STUB"] = "0"
from dsv41pf.dist import Dist  # noqa: E402

D = Dist()
torch = D.torch
try:
    import numpy as np
    from transformers import AutoTokenizer

    from dsv41cp import batch as BA
    from dsv41cp import layout as L
    from dsv41cp.engine import PrefillEngineCP

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"])
    base = tok.encode(open(os.path.join(os.environ["DSV41_TESTDATA"], "long.txt")).read(), add_special_tokens=False)
    eng = PrefillEngineCP(dist=D, n_layers=40, log=D.log)
    eng.build_stores(1 << 22)
    eng.warm_serving()
    G = L.GRANULE
    c, t = eng.rank // 4, eng.rank % 4
    ids_a = (base * 60)[:1 << 20]
    ids_b = (base[777:] + base) * 60
    ids_b = ids_b[:1 << 20]
    NP = eng.pages
    alloc = [1]

    def pages(P):
        n = -(-P // G) + 1
        if alloc[0] + n >= NP:
            alloc[0] = 1
        p = np.arange(alloc[0], alloc[0] + n, dtype=np.int32)
        alloc[0] += n
        return p

    def history(ids, S, pg, key):
        s = 0
        while s < S:
            n = min(16384, S - s)
            eng.prefill_step(ids[s:s + n], None, pg, s, False, key=key, ids_full=ids[:s + n])
            s += n
        eng.abort(key)

    def owned(P, pg):
        """{store: rows}, {family: positions} of positions < P this rank owns (as boundary_suite.owned_rows)."""
        pos = np.arange(P)
        mine = pos[((pos // 32) % 16) == c]
        tab = pg.astype(np.int64)
        r32 = mine % 32
        w = mine[(r32 // 8) == t]
        win = tab[w // G] * L.WIN_SUB + (w % 32) - 8 * t
        rows = {f"win{li}": win for li in range(20)}
        rows["cmp1"] = win
        rows["idx1"] = tab[mine // G] * L.BLOCK + r32
        ev = mine[(mine % 2 == 0) & (mine + 1 < P)]
        r2 = (ev % 32) // 2
        e2 = ev[(r2 // 4) == t]
        for g in range(3):
            rows[f"cmp2_{g}"] = tab[e2 // G] * L.CMP2_SUB + (e2 % 32) // 2 - 4 * t
            rows[f"idx2_{g}"] = tab[ev // G] * L.GROUPS + r2
        return {k: torch.as_tensor(v, dtype=torch.int64) for k, v in rows.items()}, {"win": w, "idx1": mine, "cmp2": e2,
                                                                                    "idx2": ev}

    def snap(P, pg):
        rows, po = owned(P, pg)
        # decoded rows (any store format: FP8 record stores hold one IDX tile a page, not one row a key)
        return {k: __import__("dsv41cp.kv8", fromlist=["kv8"]).view_rows(k, eng.stores[k], r).cpu() for k, r in rows.items()}, po

    def outs(o, key):
        sm = eng.small_regions(key)
        lg = o.get("logits")
        res = (o.get("first_token"), None if lg is None else lg.cpu().clone(),
               {k: v.detach().cpu().clone() for k, v in sm.items()} if sm else None)
        eng.release(key)
        return res

    def diff_st(a, b):
        for k in a:
            if not torch.equal(a[k], b[k]):
                return f"{k} ({int((a[k] != b[k]).reshape(a[k].shape[0], -1).any(-1).sum())} rows)"
        return None

    def diff_out(a, b):
        if eng.rank != 0:
            return None
        if a[0] != b[0]:
            return f"first token {a[0]} != {b[0]}"
        if not torch.equal(a[1], b[1]):
            return f"logits (max |d| {float((a[1] - b[1]).abs().max()):.3g})"
        for k in a[2]:
            if not torch.equal(a[2][k], b[2][k]):
                return f"{k}"
        return None

    NPASS, NFAIL = [0], [0]

    def verdict(cell, ds, do):
        allst = [None] * D.world
        D.dist.all_gather_object(allst, ds)
        bad = [(r, s) for r, s in enumerate(allst) if s]
        ok = not bad and do is None
        if eng.rank == 0:
            (NPASS if ok else NFAIL)[0] += 1
            why = ([f"stores: {len(bad)} ranks (rank {bad[0][0]}: {bad[0][1]})"] if bad else []) + ([do] if do else [])
            D.log(f"BATCH {'PASS' if ok else 'FAIL'} {cell}" + ("" if ok else ": " + "; ".join(why)))

    def tail_ok(S, P):
        return S >= L.tail_start(P)

    # (P_A, S_A, P_B, S_B): short + 1M, both hits, hit + cold, odd / even P, page-edge P
    pairs = [(1000, 0, 1000000, 997376), (20001, 17408, 131073, 129536), (3584, 0, 5001, 1536), (129, 0, 40000, 36864),
             (16385, 13312, 20480, 16896), (2, 0, 7, 0), (100000, 96768, 3585, 512), (524289, 521216, 300, 0)]
    # the same request R as A (offset 0) and as B behind A's of 512 / 2,048 / 3,584 rows (different TP ranks)
    pairs += [(40000, 36864, 500, 0), (500, 0, 40000, 36864), (2000, 0, 40000, 36864), (3584, 0, 40000, 36864)]
    t0 = time.time()
    for (PA, SA, PB, SB) in pairs:
        assert tail_ok(SA, PA) and tail_ok(SB, PB), (PA, SA, PB, SB)
        for order in ("AB", "BA"):
            reqs = {"A": (ids_a[:PA], SA), "B": (ids_b[:PB], SB)}
            alone = {}
            for nm in order:
                ids, S = reqs[nm]
                pg = pages(len(ids))
                history(ids, S, pg, f"h{nm}")
                o = eng.prefill_step(ids[S:], None, pg, S, True, key=f"a{nm}", ids_full=ids)
                alone[nm] = (snap(len(ids), pg), outs(o, f"a{nm}"))
            pgs, batch = {}, []
            for nm in order:
                ids, S = reqs[nm]
                pgs[nm] = pages(len(ids))
                history(ids, S, pgs[nm], f"g{nm}")
                batch.append(dict(ids_chunk=ids[S:], block_table=pgs[nm], prefix_len=S, key=f"b{nm}", ids_full=ids))
            res = BA.prefill_finals(eng, batch)
            for nm, o in zip(order, res):
                ids, S = reqs[nm]
                sb, _ = snap(len(ids), pgs[nm])
                ob = outs(o, f"b{nm}")
                (sa, _), oa = alone[nm]
                verdict(f"pair A(P={PA},S={SA}) B(P={PB},S={SB}) order {order}: {nm} co-batched == alone",
                        diff_st(sa, sb), diff_out(oa, ob))
    # negative control: A long, B short (B's eligible keys < 2048): with the lower bound forced to 0 the cell must FAIL
    def run_pair(PA, SA, PB, SB, tag):
        reqs = {"A": (ids_a[:PA], SA), "B": (ids_b[:PB], SB)}
        alone = {}
        for nm in "AB":
            ids, S = reqs[nm]
            pg = pages(len(ids)); history(ids, S, pg, f"h{nm}")  # noqa: E702
            o = eng.prefill_step(ids[S:], None, pg, S, True, key=f"a{nm}", ids_full=ids)
            alone[nm] = (snap(len(ids), pg), outs(o, f"a{nm}"))
        pgs, batch = {}, []
        for nm in "AB":
            ids, S = reqs[nm]
            pgs[nm] = pages(len(ids)); history(ids, S, pgs[nm], f"g{nm}")  # noqa: E702
            batch.append(dict(ids_chunk=ids[S:], block_table=pgs[nm], prefix_len=S, key=f"b{nm}", ids_full=ids))
        res = BA.prefill_finals(eng, batch)
        nm, o = "B", res[1]
        sb, _ = snap(PB, pgs["B"]); ob = outs(o, "bB"); outs(res[0], "bA")  # noqa: E702
        (sa, _), oa = alone["B"]
        ds, do = diff_st(sa, sb), diff_out(oa, ob)
        allst = [None] * D.world
        D.dist.all_gather_object(allst, ds)
        leak = any(allst) or do is not None
        if eng.rank == 0:
            D.log(f"BATCH {tag}: B {'DIFFERS' if leak else 'equal'} vs alone ({do or next((x for x in allst if x), '')})")
        return leak
    os.environ["DSV41CP_BATCH_NOLOWER"] = "1"
    leak = run_pair(100000, 96768, 600, 0, "NEGCTRL lower=0")
    os.environ.pop("DSV41CP_BATCH_NOLOWER")
    ok = not run_pair(100000, 96768, 600, 0, "NEGCTRL lower on")
    if eng.rank == 0:
        D.log(f"BATCH NEGCTRL {'PASS' if leak and ok else 'FAIL'}: leakage seen with lower=0: {leak}; clean with lower: {ok}")
    # b = 2 wall time vs two alone finals (warm)
    for (PA, SA, PB, SB) in [(105000, 102400, 105000, 102400), (10000, 7168, 1000000, 997376)]:
        for order in ("AB", "BA"):
            reqs = {"A": (ids_a[:PA], SA), "B": (ids_b[:PB], SB)}
            pgs = {nm: pages(len(reqs[nm][0])) for nm in "AB"}
            for nm in "AB":
                history(reqs[nm][0], reqs[nm][1], pgs[nm], f"t{nm}")
            walls_b, walls_1 = [], []
            for rep in range(4):
                batch = [dict(ids_chunk=reqs[nm][0][reqs[nm][1]:], block_table=pgs[nm], prefix_len=reqs[nm][1],
                              key=f"tb{nm}{rep}", ids_full=reqs[nm][0]) for nm in order]
                eng.base._sync(next(iter(eng.stores.values()))); tb = time.time()  # noqa: E702
                BA.prefill_finals(eng, batch)
                eng.base._sync(next(iter(eng.stores.values()))); walls_b.append(time.time() - tb)  # noqa: E702
                for nm in order:
                    eng.release(f"tb{nm}{rep}")
                tb = time.time()
                for nm in order:
                    ids, S = reqs[nm]
                    eng.prefill_step(ids[S:], None, pgs[nm], S, True, key=f"t1{nm}{rep}", ids_full=ids)
                    eng.release(f"t1{nm}{rep}")
                eng.base._sync(next(iter(eng.stores.values()))); walls_1.append(time.time() - tb)  # noqa: E702
            if eng.rank == 0:
                D.log(f"BATCH TIME A(P={PA}) B(P={PB}) order {order}: batched {min(walls_b[1:]):.3f} s vs two alone "
                      f"{min(walls_1[1:]):.3f} s (walls b {[round(x, 3) for x in walls_b]}, 1 {[round(x, 3) for x in walls_1]})")
    eng.base._sync(next(iter(eng.stores.values()))); D.barrier()  # noqa: E702
    D.log(f"BATCH_DONE pass {NPASS[0]} fail {NFAIL[0]} in {time.time() - t0:.0f}s")
except Exception:
    traceback.print_exc(); sys.stdout.flush(); os._exit(1)  # noqa: E702
os._exit(0)
