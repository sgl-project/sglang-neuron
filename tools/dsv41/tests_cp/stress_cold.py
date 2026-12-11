"""64 ranks: a loop of N cold prefills of ~P tokens (16384-token calls; with DSV41CP_ONE_BUCKET=4096 each is ~P/4096
sub-chunks x ~11 programs), one log line per cold; a hang shows as no new line (watch_trace.sh). Logs the
runtime-barrier env actually set in this rank.  torchrun --nproc-per-node 64 tests_cp/stress_cold.py (env N=50 P=100000)"""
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
    from transformers import AutoTokenizer

    from dsv41cp import layout as L
    from dsv41cp.engine import PrefillEngineCP

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"])
    base = tok.encode(open(os.path.join(os.environ["DSV41_TESTDATA"], "long.txt")).read(), add_special_tokens=False)
    eng = PrefillEngineCP(dist=D, n_layers=40, log=D.log)
    eng.build_stores(1 << 22)
    N, P0 = int(os.environ.get("N", "50")), int(os.environ.get("P", "100000"))
    D.log(f"COLD env: NEURON_RT_DISABLE_EXECUTION_BARRIER={os.environ.get('NEURON_RT_DISABLE_EXECUTION_BARRIER', '<unset>')} "
          f"DSV41PF_FENCE={os.environ.get('DSV41PF_FENCE', '0')} ONE_BUCKET={os.environ.get('DSV41CP_ONE_BUCKET', '')} "
          f"INDEXER_RANK={os.environ.get('DSV41PF_INDEXER_RANK', 'f32')} RERANK={os.environ.get('DSV41PF_INDEXER_RERANK', '1')}")
    rng = random.Random(int(os.environ.get("SEED", "7")))
    G, t_all = L.GRANULE, time.time()
    for i in range(N):
        P = P0 + rng.randint(-3000, 3000)
        s0 = rng.randint(0, len(base) - 1); ids = (base[s0:] + base * 3)[:P]  # noqa: E702
        pages = np.asarray(list(range(1 + (i % 8) * 300, 1 + (i % 8) * 300 + -(-P // G))), np.int32)
        t0 = time.time(); S = 0  # noqa: E702
        while S < P:
            n = min(16384, P - S)
            o = eng.prefill_step(ids[S:S + n], None, pages, S, S + n >= P, key=f"c{i}", ids_full=ids[:S + n])
            S += n
        eng.release(f"c{i}")
        D.log(f"COLD {i + 1}/{N}: P={P} {time.time() - t0:.2f}s first {o.get('first_token')} fences "
              f"{getattr(eng.base, 'fences', 0)} ({1000 * getattr(eng.base, 'fence_s', 0.0) / max(1, getattr(eng.base, 'fences', 0)):.2f} ms each) stock_fences {getattr(getattr(eng, '_fence', None), 'fences', '-')} total {time.time() - t_all:.0f}s")
    eng.base._sync(next(iter(eng.stores.values()))); D.barrier()
    D.log(f"COLD_DONE {N}")
except Exception:
    traceback.print_exc(); sys.stdout.flush(); os._exit(1)
os._exit(0)
