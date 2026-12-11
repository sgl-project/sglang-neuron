"""CPU unit check of prefill_host_cp's next-call hint + cached id arrays (no SGLang / engine): a fake engine records
prefetch_hint calls; fake requests / batch / waiting queue. Prints PF_HINT_UNIT PASS / FAIL."""
import os, sys, types
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "..", "..", "sglang_neuron", "models", "dsv41"))
import dsv41serve  # noqa: E402
sa = types.ModuleType("dsv41serve.sched_aging"); sa.QUEUE = [None]; sys.modules["dsv41serve.sched_aging"] = sa; dsv41serve.sched_aging = sa
from dsv41serve import prefill_host_cp as M  # noqa: E402


class Eng:
    def __init__(self): self.h = []
    def prefetch_hint(self, rid, ids_full, prefix_len, end, is_last): self.h.append((rid, len(ids_full), prefix_len, end, is_last, ids_full.dtype))


class Req:
    def __init__(self, rid, P, prefix, end, pi=0, hh=0):
        self.rid, self.origin_input_ids, self.prefix_len, self.extend_end = rid, list(range(P)), prefix, end
        self.fill_ids = self.origin_input_ids[:end]; self.prefix_indices = [0] * pi; self.host_hit_length = hh
    def finished(self): return False


h = M.PrefillHostCP.__new__(M.PrefillHostCP); h.eng = Eng(); h._ids = {}; h._hint = True; h._hinted = None
ok = True
def c_of(r): return dict(req=r, rid=r.rid, P=len(r.origin_input_ids), prefix=r.prefix_len, end=r.extend_end, is_last=r.extend_end >= len(r.origin_input_ids))
a, b = Req("a", 100000, 98304, 100000), Req("b", 50000, 0, 16384)
B = types.SimpleNamespace(reqs=[a, b])
h._next_hint(B, 0, c_of(a), 512); ok &= h.eng.h[-1][:5] == ("b", 16384, 0, 16384, False)          # next in the forward
h._next_hint(B, 1, c_of(b), 512); ok &= h.eng.h[-1][:5] == ("b", 32768, 16384, 32768, False)      # b's next chunk
w = Req("w", 300000, 0, 0, pi=1000, hh=200000)
sa.QUEUE[0] = [b, w]
f = Req("f", 7000, 6144, 7000); B2 = types.SimpleNamespace(reqs=[f])
h._next_hint(B2, 0, c_of(f), 512); ok &= h.eng.h[-1][:5] == ("b", 16384, 0, 16384, False)  # queue head b (not in this forward)
sa.QUEUE[0] = [f, w]
h._next_hint(B2, 0, c_of(f), 512); ok &= h.eng.h[-1][:5] == ("w", 200704 + 16384, 200704, 200704 + 16384, False)  # f is in the forward: skip; w, prefix 1000 + 200000 -> page 200704
print(h.eng.h[-1])
n = len(h.eng.h); h._next_hint(B2, 0, c_of(f), 512); ok &= len(h.eng.h) == n                      # same hint not repeated
ok &= all(x[5] == np.int64 for x in h.eng.h)
x1 = h._arr("a", a.origin_input_ids); x2 = h._arr("a", a.origin_input_ids); ok &= x1 is x2 and x1.dtype == np.int64
ok &= h._ids_full.__func__ is not None
print("hints", h.eng.h)
print("PF_HINT_UNIT", "PASS" if ok else "FAIL")
