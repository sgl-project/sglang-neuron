"""FP8 KV P1 gate (contract v1): run the same prefills with DSV41CP_KV8=0 and =win (two launches, same seed) and
save, per rank, every final's outputs (first token, logits, win_tail, dspark_win, carry_r2, main_hidden) and the
request's store rows (win stores DECODED); then tests_cp/kv8_cmp.py --compare A B: all bitwise equal, counter 0.
  torchrun --nproc-per-node 64 tests_cp/kv8_cmp.py   (env KV8_OUT=runs/kv8_<mode>  KV8_LENS=...)"""
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def compare(a, b):
    import glob

    import torch
    fa = sorted(glob.glob(f"{a}/r*.pt"))
    bad = 0
    for f in fa:
        x, y = torch.load(f, weights_only=False), torch.load(f.replace(a, b), weights_only=False)
        for case in x:
            for k, v in x[case].items():
                w = y[case].get(k)
                if isinstance(v, torch.Tensor):
                    ok = w is not None and v.dtype == w.dtype and v.shape == w.shape and torch.equal(
                        v.view(torch.uint8) if v.dtype != torch.uint8 else v, w.view(torch.uint8) if w.dtype != torch.uint8 else w)
                else:
                    ok = v == w or k == "kv8_bad"
                if not ok:
                    bad += 1
                    if bad <= 20:
                        print(f"DIFF {f.split('/')[-1]} {case} {k}")
            if y[case].get("kv8_bad", 0):
                bad += 1
                print(f"KV8 counter {f.split('/')[-1]} {case}: {y[case]['kv8_bad']}")
    print(f"KV8_CMP files {len(fa)} diffs {bad}: {'BITWISE_EQUAL' if bad == 0 and fa else 'MISMATCH'}")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--compare":
    compare(sys.argv[2], sys.argv[3])
    sys.exit(0)

os.environ["DSV41CP_STUB"] = "0"
from dsv41pf.dist import Dist  # noqa: E402

D = Dist()
torch = D.torch
try:
    import numpy as np
    from transformers import AutoTokenizer

    from dsv41cp import kv8
    from dsv41cp import layout as L
    from dsv41cp.engine import PrefillEngineCP

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"])
    base = tok.encode(open(os.path.join(os.environ["DSV41_TESTDATA"], "long.txt")).read(), add_special_tokens=False)
    eng = PrefillEngineCP(dist=D, n_layers=40, log=D.log)
    eng.build_stores(1 << 22)
    eng.warm_serving()
    out = os.environ.get("KV8_OUT") or os.path.join(os.environ["DEVPF"], "runs", f"kv8_{kv8.MODE}")
    os.makedirs(out, exist_ok=True)
    G = L.GRANULE
    ids_all = (base * 40)[:1 << 20]
    # (name, plan [(S, n)], first page): cold chunked, hit finals, short, near-1M
    cases = [("cold20001", [(0, 16384), (16384, 3617)], 1), ("p127", [(0, 127)], 200),
             ("cold100k", [(s, min(16384, 100000 - s)) for s in range(0, 100000, 16384)], 300),
             ("hit100k", [(96768, 3232)], 300), ("hit_n10k", [(90112, 9888)], 300),
             ("cold1m", [(s, min(16384, 1048000 - s)) for s in range(0, 1048000, 16384)], 2100)]
    only = [c for c in os.environ.get("KV8_CASES", "").split(",") if c]
    if only:
        cases = [c for c in cases if c[0] in only]
    res = {}
    for name, plan, p0 in cases:
        P = plan[-1][0] + plan[-1][1]
        pages = np.arange(p0, p0 + -(-P // G), dtype=np.int32)
        t0 = time.time()
        for i, (S, n) in enumerate(plan):
            o = eng.prefill_step(ids_all[S:S + n], None, pages, S, i == len(plan) - 1, key=name,
                                 ids_full=ids_all[:S + n])
        sm = eng.small_regions(name) or {}
        r = {k: v.detach().cpu().clone() for k, v in sm.items()}
        for k in ("logits", "main_hidden"):
            if isinstance(o.get(k), torch.Tensor):
                r[k] = o[k].detach().cpu().clone()
        r["first_token"] = o.get("first_token")
        r["kv8_bad"] = o.get("kv8_bad", 0)
        sel = np.arange(len(pages)) if len(pages) <= 256 else np.unique(np.concatenate(
            [np.linspace(0, len(pages) - 5, 64).astype(np.int64), np.arange(len(pages) - 4, len(pages))]))
        pg = torch.as_tensor(pages[sel].astype(np.int64))
        for sname, t in eng.stores.items():
            rpp = 8 if sname.startswith(("win", "cmp1")) else 4 if sname.startswith("cmp2") else 16 if \
                sname.startswith("idx2") else 32
            rows = (pg[:, None] * rpp + torch.arange(rpp)[None]).reshape(-1)
            r["store_" + sname] = kv8.view_rows(sname, t, rows).cpu().clone()
        eng.release(name)
        res[name] = r
        D.log(f"KV8 {kv8.MODE} {name} P={P} {time.time() - t0:.1f}s first {o.get('first_token')} bad {r['kv8_bad']}")
    torch.save(res, f"{out}/r{eng.rank:02d}.pt")
    ref = os.environ.get("KV8_REF")
    if ref and eng.rank == 0:  # in-job iteration check vs cached reference dumps (rank 0's file)
        x = torch.load(f"{ref}/r00.pt", weights_only=False)
        for case in res:
            a, b = x[case], res[case]
            parts = []
            for k in sorted(b):
                if not k.startswith("store_") or k not in a:
                    continue
                va, vb = a[k].float(), b[k].float()
                d = va != vb
                n = int(d.sum())
                if n:
                    nz = d & (va != 0) & (vb != 0)
                    r = (vb[nz] / va[nz]).abs() if nz.any() else torch.ones(1)
                    st = float(torch.log2(torch.maximum(r, 1 / r)).max())
                    parts.append(f"{k[6:]} {100 * n / va.numel():.2f}% max_log2_step {st:.2f}")
            def cos(u, v):
                u, v = u.float().flatten(), v.float().flatten()
                return float((u @ v) / (u.norm() * v.norm() + 1e-30))
            D.log(f"ITER {case}: first {b.get('first_token')} vs ref {a.get('first_token')}; counters {b.get('kv8_bad')}; "
                  f"logits cos {cos(a['logits'], b['logits']):.6f}; hidden cos {cos(a['main_hidden'], b['main_hidden']):.6f}; "
                  f"stores differing: {'; '.join(parts) if parts else 'none'}")
    D.barrier()
    D.log(f"KV8_DONE mode {kv8.MODE} -> {out}")
except Exception:
    traceback.print_exc(); sys.stdout.flush(); os._exit(1)
os._exit(0)
