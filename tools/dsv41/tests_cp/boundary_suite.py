"""Boundary suite, oracle A (device vs device, exact): in the configuration where every result must be bit-identical
(DSV41CP_KEEP_PREFIX=1, DSV41CP_ONE_BUCKET=1, the layout-independent indexer DSV41PF_INDEXER_RANK=f32 + RERANK=1),
any difference is a logic bug. One PASS / FAIL line per cell, with the first differing store / region / position.

Properties (cells = property x length / hit point):
  prefix   stores of positions < P from prompt[:P] == from prompt[:P+k] (k in KS): causality, no dependence on later
           tokens, padding or the final call
  chunk    the same prompt under several legal call plans (16K calls, one call, random page-aligned splits, a final call
           of one token) -> identical stores (< P), hand-off (win_tail, dspark_win, carry_r2) and logits
  hit      hit at S (an earlier request computed [0, S + d) and ended; the follow-up's calls start at S) == cold of the
           same prompt, for S at every boundary and NEW new tokens
  turns    N turns with random increments == cold of the final prompt
  batch    a request alone == the same request with another request's calls interleaved between its calls
Compared rows (per rank, the rows it owns): WIN_L / CMP1 (8 rows a 32-block a TP rank), CMP2 (pairs completed below P,
4 groups a TP rank), IDX2 (all 16 groups), IDX1 (all 32 rows), at their store slots (layout.py's contract).
  torchrun --nproc-per-node 64 tests_cp/boundary_suite.py  (env SUITE=prefix,chunk,hit,turns,batch  QUICK=1: short P only)"""
import os
import random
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

    from dsv41cp import layout as L
    from dsv41cp.engine import PrefillEngineCP

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"])
    base = tok.encode(open(os.path.join(os.environ["DSV41_TESTDATA"], "long.txt")).read(), add_special_tokens=False)
    eng = PrefillEngineCP(dist=D, n_layers=40, log=D.log)
    eng.build_stores(1 << 22)
    G, MAXP = L.GRANULE, eng.ctx_pages * L.GRANULE
    c, t = eng.rank // 4, eng.rank % 4
    rng = random.Random(int(os.environ.get("SEED", "5")))
    ids_all = (base * (MAXP // len(base) + 2))[:MAXP + 8192]
    QUICK = os.environ.get("QUICK", "0") == "1"
    SUITE = os.environ.get("SUITE", "prefix,chunk,hit,turns,batch,recompute,trace").split(",")
    if "trace" in SUITE:  # the serving warm-up first; afterwards no cell may trace / load a new program (graph)
        eng.warm_serving()
    from torch._dynamo.utils import counters as _dc
    N_PROG0, N_GRAPH0 = len(eng.base.compiled), int(_dc["stats"]["unique_graphs"])
    REGION = [0]
    NFAIL, NPASS = [0], [0]

    def pages_for(P):  # a fresh page range per run (two regions alternate so a comparison pair never shares pages)
        REGION[0] ^= 1
        npg = -(-(P + 4096) // G)
        lo = 1 + REGION[0] * (eng.pages // 2)
        assert lo + npg <= eng.pages, P
        return np.arange(lo, lo + npg, dtype=np.int32)

    def run(ids, plan, pages, key):
        """plan: [(S, n)] calls in order (the last one final). Returns (first, logits, small)."""
        o = None
        for i, (S, n) in enumerate(plan):
            o = eng.prefill_step(ids[S:S + n], None, pages, S, i == len(plan) - 1, key=key, ids_full=ids[:S + n])
        sm = eng.small_regions(key)
        lg = o.get("logits")
        mh = o.get("main_hidden")  # handed off to the decode too (prefill_host put("main_hidden")): in the bitwise set
        res = (o.get("first_token"), None if lg is None else lg.detach().cpu().clone(),
               dict(({k: v.detach().cpu().clone() for k, v in sm.items()} if sm else {}),
                    **({"main_hidden": mh.detach().cpu().clone()} if mh is not None else {})) if (sm or mh is not None) else None)
        eng.release(key)
        return res

    def plan16(S, P):
        out, s = [], S
        while s < P:
            n = min(16384, P - s); out.append((s, n)); s += n  # noqa: E702
        return out

    def owned_rows(P, pages):
        """{store: LongTensor rows} of positions < P this rank owns (layout.py's S0 contract)."""
        pos = np.arange(P)
        mine = pos[((pos // 32) % 16) == c]
        tab = pages.astype(np.int64)
        pg = tab[mine // G]
        r32 = mine % 32
        w = mine[(r32 // 8) == t]
        rows = {}
        win = (tab[w // G] * L.WIN_SUB + (w % 32) - 8 * t)
        for li in range(20):
            rows[f"win{li}"] = win
        rows["cmp1"] = win
        rows["idx1"] = pg * L.BLOCK + r32
        ev = mine[(mine % 2 == 0) & (mine + 1 < P)]  # completed ratio-2 pairs
        r2 = (ev % 32) // 2
        e2 = ev[(r2 // 4) == t]
        cm2 = tab[e2 // G] * L.CMP2_SUB + (e2 % 32) // 2 - 4 * t
        ix2 = tab[ev // G] * L.GROUPS + r2
        for g in range(3):
            rows[f"cmp2_{g}"], rows[f"idx2_{g}"] = cm2, ix2
        pos_of = {"win": w, "cmp1": w, "idx1": mine, "cmp2": e2, "idx2": ev}
        return {k: torch.as_tensor(v, dtype=torch.int64) for k, v in rows.items()}, pos_of

    ACC = os.environ.get("BS_ACC", "0") == "1"
    ACC_LOGIT, ACC_SMALL = float(os.environ.get("BS_ACC_LOGIT", "0.99")), float(os.environ.get("BS_ACC_SMALL", "0.98"))
    ACC_INFO = ["", None, ""]
    SAVE_LAST, SAVED = [None], {}

    def snap(P, pages):
        rows, pos_of = owned_rows(P, pages)
        return {k: __import__("dsv41cp.kv8", fromlist=["kv8"]).view_rows(k, eng.stores[k], r).cpu() for k, r in rows.items()}, pos_of

    def first_diff(a, b, pos_of):
        if ACC and os.environ.get("BS_ROWS", "0") == "1" and eng.rank in (0, 1, 2, 3):  # per-row cosine of differing rows
            for k in a:
                if torch.equal(a[k], b[k]) or not a[k].dtype.is_floating_point:
                    continue
                x, y = a[k].reshape(a[k].shape[0], -1).double(), b[k].reshape(b[k].shape[0], -1).double()
                c = torch.nn.functional.cosine_similarity(x, y, dim=1)
                nz = (x.norm(dim=1) > 0) | (y.norm(dim=1) > 0)
                bad = ((c < 0.999) & nz).nonzero().flatten()
                if bad.numel():
                    fam = k.rstrip("0123456789_") if not k.startswith(("cmp2", "idx2")) else k[:4]
                    ps = pos_of[fam if fam in pos_of else k]
                    pp = [int(ps[int(i)]) for i in bad[:400]]
                    worst = sorted(((float(c[int(i)]), int(ps[int(i)])) for i in bad[:4000]))[:6]
                    D.log(f"BSROWS rank {eng.rank} {k}: {int(bad.numel())} rows cos<0.999 of {int((a[k] != b[k]).reshape(a[k].shape[0], -1).any(-1).sum())} differing; pos {min(pp)}..{max(pp)}; worst {worst}")
        for k in a:
            if not torch.equal(a[k], b[k]):
                bad = (a[k] != b[k]).reshape(a[k].shape[0], -1).any(-1).nonzero().flatten()
                fam = k.rstrip("0123456789_") if not k.startswith(("cmp2", "idx2")) else k[:4]
                p = pos_of[fam if fam in pos_of else k][int(bad[0])]
                return f"{k} pos {int(p)} ({int(bad.numel())} rows)"
        return None

    def cmp_out(a, b):
        if eng.rank != 0:
            return None
        SAVE_LAST[0] = (a, b)  # BS_SAVE: this cell's (reference path, test path) outputs
        if ACC:  # BS_ACC=1 (A1 accuracy criterion, user no bitwise): first token equal, logits / small-region cosine
            t5 = (len(set(a[1].reshape(-1).topk(5).indices.tolist()) & set(b[1].reshape(-1).topk(5).indices.tolist()))
                  if a[1] is not None else -1)
            if a[0] != b[0]:
                srt = a[1].reshape(-1).float().sort(descending=True).values if a[1] is not None else None
                gap = float(srt[0] - srt[1]) if srt is not None else -1
                ACC_INFO[0] = f"first {a[0]} vs {b[0]} top5 {t5}/5 cold top1-top2 gap {gap:.4f}"
                return f"first token {a[0]} != {b[0]} ({ACC_INFO[0]})"
            cs = lambda x, y: (1.0 if not x.any() and not y.any() else  # noqa: E731 (two all-zero vectors, e.g. carry_r2 at even P, are equal)
                               float(torch.nn.functional.cosine_similarity(x.reshape(1, -1).double(), y.reshape(1, -1).double())))
            c = {"logits": cs(a[1], b[1])} if a[1] is not None else {}
            c.update({k: cs(a[2][k].float(), b[2][k].float()) for k in a[2] if a[2][k].dtype.is_floating_point})
            ACC_INFO[0] = f"first equal top5 {t5}/5 logits_bitwise {torch.equal(a[1], b[1]) if a[1] is not None else None} " + " ".join(f"{k} {v:.5f}" for k, v in c.items())
            bad = [k for k, v in c.items() if v < (ACC_LOGIT if k == "logits" else ACC_SMALL)]
            return f"cosine below threshold: {bad} ({ACC_INFO[0]})" if bad else None
        if a[0] != b[0]:
            return f"first token {a[0]} != {b[0]}"
        if not torch.equal(a[1], b[1]):
            return f"logits differ (max |d| {float((a[1] - b[1]).abs().max()):.4g})"
        for k in a[2]:
            if not torch.equal(a[2][k], b[2][k]):
                bad = (a[2][k] != b[2][k]).reshape(-1, a[2][k].shape[-1]).any(-1).nonzero().flatten()
                return f"{k} differs (first flat row {int(bad[0])}, {int(bad.numel())} rows)"
        return None

    def verdict(cell, d_store, d_out):
        if ACC:  # store differences are reported, not failed (the final's numerics differ by program shape)
            if d_store is not None:
                ACC_INFO[1] = d_store
            d_store = None
            ACC_INFO[2] = cell
        flag = torch.tensor([0 if d_store is None else 1], dtype=torch.int64)
        D.dist.all_reduce(flag)
        allst = [None] * D.world
        D.dist.all_gather_object(allst, d_store)
        first_bad = next(((r, s) for r, s in enumerate(allst) if s), None)
        ok = int(flag.item()) == 0 and (d_out is None)
        if eng.rank == 0:
            (NPASS if ok else NFAIL)[0] += 1
            why = [] if ok else ([f"stores ({int(flag.item())} ranks; rank {first_bad[0]}: {first_bad[1]})"] if first_bad else []) + \
                ([d_out] if d_out else [])
            D.log(f"BSUITE {'PASS' if ok else 'FAIL'} {cell}" + ("" if ok else ": " + "; ".join(why)))
            if SAVE_LAST[0] is not None:
                SAVED[cell] = {"ref": SAVE_LAST[0][0], "test": SAVE_LAST[0][1]}
                SAVE_LAST[0] = None
            if ACC:
                D.log(f"BSACC {cell}: {ACC_INFO[0]} | rank0 store diff: {ACC_INFO[1]}")
        ACC_INFO[0], ACC_INFO[1] = "", None

    tiny = [1, 2, 3, 4, 5, 7]
    bounds = [31, 32, 33, 127, 128, 129, 135, 136, 137, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049,
              3583, 3584, 3585, 4095, 4096, 4097, 16383, 16384, 16385, 32767, 32768, 32769]
    longs = [] if QUICK else [131071, 131072, 131073, 524287, 524288, MAXP - 1, MAXP]
    LENS = [int(x) for x in os.environ["LENS"].split(",")] if os.environ.get("LENS") else tiny + bounds + longs
    t_all = time.time()

    if "prefix" in SUITE:
        for P in LENS:
            for k in ((1, 511, 4096) if P < MAXP - 4096 else (1,)):
                if P + k > MAXP:
                    continue
                pg = pages_for(P + k)
                run(ids_all, plan16(0, P), pg, "a"); sa, po = snap(P, pg)  # noqa: E702
                run(ids_all, plan16(0, P + k), pg, "b"); sb, _ = snap(P, pg)  # noqa: E702
                verdict(f"prefix P={P} +{k}", first_diff(sa, sb, po), None)

    if "chunk" in SUITE:
        for P in LENS:
            plans = {"16K": plan16(0, P), "one": [(0, P)]}
            if P > G:
                cut = (P - 1) // G * G
                plans["final1"] = plan16(0, cut) + [(cut, P - cut)]
                cuts = sorted(set(rng.randrange(1, -(-P // G)) * G for _ in range(3)))
                cuts = [x for x in cuts if x < P]
                prev, pl = 0, []
                for x in cuts + [P]:
                    pl.append((prev, x - prev)); prev = x  # noqa: E702
                plans["rand"] = pl
            ref = None
            for nm, pl in plans.items():
                pg = pages_for(P)
                out = run(ids_all, pl, pg, nm)
                s, po = snap(P, pg)
                if ref is None:
                    ref = (out, s)
                    continue
                verdict(f"chunk P={P} {nm} vs 16K", first_diff(ref[1], s, po), cmp_out(ref[0], out))

    if "hit" in SUITE:
        hpts = [512, 1024, 3584, 4096, 16384, 16896, 32768] + ([] if QUICK else [131072, 524288, MAXP - 8192])
        hpts = [int(x) for x in os.environ["HPTS"].split(",")] if os.environ.get("HPTS") else hpts
        for S in hpts:
            for n in ([int(x) for x in os.environ["NS"].split(",")] if os.environ.get("NS") else (1, 127, 128, 2047, 2048, 3584, 4096, 4097) if S <= 32768 else (1, 4097)):
                P = S + n
                if P > MAXP:
                    continue
                pg = pages_for(P)
                cold = run(ids_all, plan16(0, P), pg, "c"); sc, po = snap(P, pg)  # noqa: E702
                for d in ((0, 300) if S <= 32768 else (0,)):
                    pg = pages_for(P)
                    run(ids_all, plan16(0, S + d), pg, "t1")  # the earlier request (its own final call)
                    hit = run(ids_all, plan16(S, P), pg, "t2"); sh, _ = snap(P, pg)  # noqa: E702
                    verdict(f"hit S={S} (+{d}) n={n} vs cold", first_diff(sc, sh, po), cmp_out(cold, hit))

    if "turns" in SUITE:
        for trial in range(4 if QUICK else 8):
            incs = [rng.choice([1, 2, 127, 600, 2047, 3000, 5000, 17000]) for _ in range(4)]
            P0 = rng.randint(1, 40000)
            pg = pages_for(P0 + sum(incs))
            Pt, S = P0, 0
            run(ids_all, plan16(0, P0), pg, "u0")
            for j, k in enumerate(incs):
                S, Pt = Pt // G * G, Pt + k
                last = run(ids_all, plan16(S, Pt), pg, f"u{j + 1}")
            st, po = snap(Pt, pg)
            pc = pages_for(Pt)
            cold = run(ids_all, plan16(0, Pt), pc, "uc"); sc, _ = snap(Pt, pc)  # noqa: E702
            verdict(f"turns P0={P0} incs={incs}", first_diff(sc, st, po), cmp_out(cold, last))

    if "batch" in SUITE:
        for P in ([5000, 20001, 40000] if QUICK else [5000, 20001, 40000, 131073]):
            pa = pages_for(P)
            alone = run(ids_all, plan16(0, P), pa, "x"); sx, po = snap(P, pa)  # noqa: E702
            pb = pages_for(P)
            other = (ids_all[7777:] + ids_all)[:P + 3000]
            ob = np.arange(eng.pages - 1 - (-(-(P + 3000) // G)), eng.pages - 1, dtype=np.int32)
            plA, plB = plan16(0, P), plan16(0, P + 3000)
            o = None
            for i in range(max(len(plA), len(plB))):
                if i < len(plB):
                    S, n = plB[i]
                    eng.prefill_step(other[S:S + n], None, ob, S, i == len(plB) - 1, key="y", ids_full=other[:S + n])
                if i < len(plA):
                    S, n = plA[i]
                    o = eng.prefill_step(ids_all[S:S + n], None, pb, S, i == len(plA) - 1, key="z",
                                         ids_full=ids_all[:S + n])
            sm = eng.small_regions("z")
            lg = o.get("logits")
            mh = o.get("main_hidden")
            mix = (o.get("first_token"), None if lg is None else lg.detach().cpu().clone(),
                   dict(({k: v.detach().cpu().clone() for k, v in sm.items()} if sm else {}),
                        **({"main_hidden": mh.detach().cpu().clone()} if mh is not None else {})) if (sm or mh is not None) else None)
            eng.release("z"); eng.release("y")  # noqa: E702
            sz, _ = snap(P, pb)
            verdict(f"batch P={P} interleaved vs alone", first_diff(sx, sz, po), cmp_out(alone, mix))

    if "recompute" in SUITE:  # a HiCache load failure: the prefix (built turn by turn) recomputed in one call == cold
        for P in ([5000, 20001, 40000] if QUICK else [5000, 20001, 40000, 131073, 500001]):
            pc = pages_for(P)
            cold = run(ids_all, plan16(0, P), pc, "rc"); sc, po = snap(P, pc)  # noqa: E702
            S = (P - 1 - rng.randrange(1, 4000)) // G * G
            for mode in ("one_final", "prefix_call+final"):
                pg = pages_for(P)
                Pt = rng.randint(1, max(1, S // 3)); run(ids_all, plan16(0, Pt), pg, "h0")  # noqa: E702 history
                while Pt < S:
                    S0, Pt = Pt // G * G, min(S, Pt + rng.choice([600, 3000, 17000]))
                    run(ids_all, plan16(S0, Pt), pg, "h1")
                plan = [(0, P)] if mode == "one_final" else [(0, S), (S, P - S)]
                rec = run(ids_all, plan, pg, "rr"); sr, _ = snap(P, pg)  # noqa: E702
                verdict(f"recompute P={P} S={S} {mode} vs cold", first_diff(sc, sr, po), cmp_out(cold, rec))
    if "trace" in SUITE:
        newp = len(eng.base.compiled) - N_PROG0
        newg = int(_dc["stats"]["unique_graphs"]) - N_GRAPH0
        allc = [None] * D.world
        D.dist.all_gather_object(allc, (newp, newg))
        bad = [(r, x) for r, x in enumerate(allc) if x != (0, 0)]
        names = sorted(set(eng.base.compiled) - set()) if eng.rank == 0 else None
        verdict(f"trace: programs / dynamo graphs traced after warm_serving (warm {N_PROG0} programs)",
                None if not bad else f"{len(bad)} ranks traced new: rank {bad[0][0]} programs+{bad[0][1][0]} graphs+{bad[0][1][1]}",
                None)
        if eng.rank == 0:
            D.log(f"BSUITE_TRACE warm programs {N_PROG0}, after suite {len(eng.base.compiled)}, new graphs {newg}")
    eng.base._sync(next(iter(eng.stores.values()))); D.barrier()
    D.log(f"BSUITE_DONE pass {NPASS[0]} fail {NFAIL[0]} in {time.time() - t_all:.0f}s")
    if eng.rank == 0 and os.environ.get("BS_SAVE"):
        torch.save(SAVED, os.environ["BS_SAVE"]); D.log(f"BS_SAVE {len(SAVED)} cells -> {os.environ['BS_SAVE']}")  # noqa: E702
except Exception:
    traceback.print_exc(); sys.stdout.flush(); os._exit(1)
os._exit(0)
