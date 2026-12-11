"""64-rank time breakdown of the dsv41cp prefill (serving build): each program launch through eng.base._run is timed
with a device sync after it (so the time is that program's execution + its launch), plus the host time between
programs (input prep, uploads, sampling) -- per program name, per scenario. The same scenarios also run unprofiled
(async, as serving) for the real wall time.
Scenarios:
  cold:   one cold request of P tokens in 16384-token calls (SGLang chunked prefill), final call included
  replay: forwards F0..F1 of a captured PD call log (calls.jsonl + ids; cached prefixes rebuilt first, not timed)
  torchrun --nproc-per-node 64 tests_cp/prof_prefill.py   (env: PS=131072, DIR=..., F0=, F1=)"""
import collections
import json
import os
import sys
import time
import traceback

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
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
    G, b = L.GRANULE, eng.base
    orig_run = b._run
    PROF = {"on": False, "t": collections.defaultdict(float), "n": collections.Counter(), "last_end": None,
            "host": 0.0}

    def prof_run(name, fn, *args):
        if not PROF["on"]:
            return orig_run(name, fn, *args)
        t0 = time.time()
        if PROF["last_end"] is not None:
            PROF["host"] += t0 - PROF["last_end"]
        out = orig_run(name, fn, *args)
        b._sync(out)
        t1 = time.time()
        parts = name.split("_")
        if name.startswith("tail_cp") and "_L" in name:
            key = "_".join(parts[:2]) + "(per layer)"
        elif name.startswith(("cp_kvsrc", "cp_gatB", "cp_grpS")):
            key = "_".join(["cp", "".join(ch for ch in parts[1] if not ch.isdigit())] + parts[2:3])
        else:
            key = name
        PROF["t"][key] += t1 - t0
        PROF["n"][key] += 1
        PROF["last_end"] = t1
        return out
    b._run = prof_run

    def report(tag, wall, ntok):
        tot = sum(PROF["t"].values())
        D.log(f"PROF {tag}: profiled {tot + PROF['host']:.3f} s = programs {tot:.3f} + host gaps {PROF['host']:.3f}; "
              f"async wall {wall:.3f} s; {ntok} tokens -> {ntok / wall:.0f} tok/s async")
        for k, v in sorted(PROF["t"].items(), key=lambda kv: -kv[1]):
            D.log(f"PROF {tag}:   {k:34s} {v:8.3f} s  x{PROF['n'][k]:4d}  ({1000 * v / PROF['n'][k]:7.1f} ms each, "
                  f"{100 * v / max(tot, 1e-9):4.1f}%)")

    def reset():
        PROF.update(t=collections.defaultdict(float), n=collections.Counter(), last_end=None, host=0.0)

    def cold(P, key, pages):
        ids = (base * (P // len(base) + 1))[:P]
        S = 0
        while S < P:
            n = min(16384, P - S)
            o = eng.prefill_step(ids[S:S + n], None, pages, S, S + n >= P, key=key, ids_full=ids[:S + n])
            S += n
        eng.release(key)
        return o

    free = list(range(1, eng.pages))
    for P in [int(x) for x in os.environ.get("PS", "16384,131072").split(",")]:
        pages = np.asarray(free[:-(-P // G)], np.int32)
        cold(P, f"w{P}", pages)  # warm (compiles / loads)
        t0 = time.time(); cold(P, f"a{P}", pages); wall = time.time() - t0  # noqa: E702
        reset(); PROF["on"] = True
        cold(P, f"p{P}", pages)
        PROF["on"] = False
        report(f"cold P={P}", wall, P)

    FOLLOW = os.environ.get("FOLLOW")  # "S:P": a follow-up final [S, P) on a prefix built to S (the PD case)
    if FOLLOW:
        S0, P = (int(x) for x in FOLLOW.split(":"))
        ids = (base * (P // len(base) + 1))[:P]
        pages = np.asarray(free[:-(-P // G)], np.int32)
        for s_ in range(0, S0, 16384):
            n = min(16384, S0 - s_)
            eng.prefill_step(ids[s_:s_ + n], None, pages, s_, False, key="fp", ids_full=ids[:s_ + n])
        eng.abort("fp")
        walls = []
        for rep in range(4):
            b._sync(next(iter(eng.stores.values()))); t0 = time.time()  # noqa: E702
            eng.prefill_step(ids[S0:P], None, pages, S0, True, key=f"f{rep}", ids_full=ids[:P]); eng.release(f"f{rep}")  # noqa: E702
            walls.append(time.time() - t0)
        reset(); PROF["on"] = True
        eng.prefill_step(ids[S0:P], None, pages, S0, True, key="fprof", ids_full=ids[:P]); eng.release("fprof")  # noqa: E702
        PROF["on"] = False
        report(f"follow-up S={S0} P={P} (async walls {[round(w, 3) for w in walls]})", min(walls[1:]), P - S0)
    DIR = os.environ.get("DIR")
    if DIR:
        F0, F1 = int(os.environ["F0"]), int(os.environ["F1"])
        calls = [json.loads(x) for x in open(f"{DIR}/calls.jsonl")]
        win = [c for c in calls if F0 <= c["fwd"] <= F1]
        ids = {r: np.load(f"{DIR}/{r}.npy").astype(np.int64).tolist() for r in {c["rid"] for c in win}}
        off, pages = 0, {}
        for c in win:
            if c["rid"] not in pages:
                k = -(-c["P"] // G); pages[c["rid"]] = np.asarray([free[(off + i) % len(free)] for i in range(k)], np.int32); off += k  # noqa: E501 (overlap ok: timing only)
        first = {}
        for c in win:
            first.setdefault(c["rid"], c["prefix_len"])

        def build(rep):
            for r, S0 in first.items():
                S = 0
                while S < S0:
                    n = min(16384, S0 - S)
                    eng.prefill_step(ids[r][S:S + n], None, pages[r], S, False, key=f"{r}{rep}", ids_full=ids[r][:S + n])
                    S += n

        def replay(rep):
            ntok = 0
            for c in win:
                r, S, n = c["rid"], c["prefix_len"], c["n"]
                eng.prefill_step(ids[r][S:S + n], None, pages[r], S, c["is_last"], key=f"{r}{rep}",
                                 ids_full=ids[r][:S + n])
                ntok += n
                if c["is_last"]:
                    eng.release(f"{r}{rep}")
            return ntok

        build("w"); replay("w")
        build("a"); b._sync(eng.stores[next(iter(eng.stores))]); t0 = time.time(); ntok = replay("a"); wall = time.time() - t0  # noqa: E702
        build("p"); reset(); PROF["on"] = True; replay("p"); PROF["on"] = False  # noqa: E702
        nfin = sum(c["is_last"] for c in win)
        D.log(f"PROF replay fwd {F0}..{F1}: {len(win)} calls ({nfin} finals) over {F1 - F0 + 1} forwards")
        report(f"replay {F0}..{F1}", wall, ntok)
    eng.base._sync(eng.cbuf["keys1"]); D.barrier()
    if eng.rank == 0:  # per-core HBM while the engine is alive (tools/hbm_snap.sh: total / tensors / peak / scratchpad)
        import subprocess
        hb = subprocess.run(["bash", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pd", "hbm_snap.sh")], capture_output=True, text=True).stdout
        tot = [float(x.split()[2]) for x in hb.splitlines() if len(x.split()) > 2 and x.split()[2] != "NA"]
        D.log(f"PROF HBM total GiB per logical core: max {max(tot):.2f} min {min(t for t in tot if t > 0):.2f}")
    D.barrier()
    D.log("PROF_DONE")
except Exception:
    traceback.print_exc(); sys.stdout.flush(); os._exit(1)
os._exit(0)
