"""Replay a captured PD prefill call sequence (the serving glue's replay log: calls.jsonl + <rid>.npy prompt ids)
on the dev box, 64 ranks.  Forwards F0..F1 are replayed call by call in batch order; a request whose first replayed
call starts at a cached prefix gets that prefix built first (cold 16K chunks of its own ids, not timed). Pages: each
rid its own shuffled pages. The whole window is replayed REPS times (fresh rid keys / pages each time).
  DIR=runs/hang_2241/replay F0=2158 F1=2162 REPS=5 torchrun --nproc-per-node 64 tests_cp/replay_calls.py"""
import json
import os
import random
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

    from dsv41cp import layout as L
    from dsv41cp.engine import PrefillEngineCP

    DIR = os.environ["DIR"]  # a replay log directory of the PD prefill ($DSV41_PF_REPLAY_DIR: calls.jsonl + <rid>.npy)
    F0, F1 = int(os.environ["F0"]), int(os.environ["F1"])
    REPS = int(os.environ.get("REPS", "3")); POOL = int(os.environ.get("POOL", str(1 << 22)))
    calls = [json.loads(x) for x in open(f"{DIR}/calls.jsonl")]
    win = [c for c in calls if F0 <= c["fwd"] <= F1]
    ids = {r: np.load(f"{DIR}/{r}.npy").astype(np.int64).tolist() for r in {c["rid"] for c in win}}
    eng = PrefillEngineCP(dist=D, n_layers=40, log=D.log)
    eng.build_stores(POOL)
    G = L.GRANULE
    rng = random.Random(0)
    free = list(range(1, eng.pages)); rng.shuffle(free)
    t_all = time.time()
    for rep in range(REPS):
        pages, first = {}, {}
        for c in win:
            r = c["rid"]
            if r not in pages:
                pages[r] = [free.pop() for _ in range(-(-c["P"] // G))]
                first[r] = c["prefix_len"]
        # build the cached prefixes (cold, chunked like a cold request)
        for r, S0 in first.items():
            S = 0
            while S < S0:
                n = min(16384, S0 - S)
                eng.prefill_step(ids[r][S:S + n], None, np.asarray(pages[r], np.int32), S, False, key=f"{r}_{rep}",
                                 ids_full=ids[r][:S + n])
                S += n
        D.log(f"REPLAY rep {rep}: prefixes built ({len(first)} rids) {time.time() - t_all:.0f}s")
        for c in win:
            r, S, n, last = c["rid"], c["prefix_len"], c["n"], c["is_last"]
            t0 = time.time()
            out = eng.prefill_step(ids[r][S:S + n], None, np.asarray(pages[r], np.int32), S, last, key=f"{r}_{rep}",
                                   ids_full=ids[r][:S + n])
            D.log(f"REPLAY rep {rep} fwd {c['fwd']}.{c['i']}/{c['n_in_batch']} {r[:8]} [{S}, {S + n}) of {c['P']} "
                  f"last {last} {time.time() - t0:.2f}s first {out.get('first_token')}")
            if last:
                eng.release(f"{r}_{rep}")
        for r in pages:
            free.extend(pages[r])
        rng.shuffle(free)
    eng.base._sync(eng.cbuf["keys1"] if eng.cbuf else next(iter(eng.stores.values()))); D.barrier()  # all device work done on every rank before any exits
    D.log(f"REPLAY_DONE {REPS} reps {time.time() - t_all:.0f}s")
except Exception:
    traceback.print_exc(); sys.stdout.flush(); os._exit(1)
os._exit(0)
