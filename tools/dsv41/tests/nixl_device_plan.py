"""CPU check of the M2 device-push geometry (src/dsv41serve/xfer_device.py): 64 prefill ranks' shares (as
dsv41pf.engine._fill_slot / _share deals them) + rank 0's small regions, applied as byte copies into a simulated
decode slot (4 replicas of the resident caches + the host record) == the reference hand-off placed as the GK expects.
No NIXL, no device: addresses are offsets into one numpy arena."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "sglang_neuron", "models", "dsv41"))
from dsv41serve import xfer_device as X  # noqa: E402

CTX, WORLD = 4096, 64
rng = np.random.default_rng(0)


class Arena:
    def __init__(self):
        self.mem, self.off = bytearray(), 0

    def alloc(self, a):
        b = a.tobytes()
        addr = len(self.mem)
        self.mem += b + bytes((-len(b)) % 64)
        return addr

    def view(self, addr, like):
        return np.frombuffer(self.mem, dtype=like.dtype, count=like.size, offset=addr).reshape(like.shape)


def share(rank, a, b):  # dsv41pf.engine._share
    per = -(-(b - a) // WORLD)
    s = min(b, a + rank * per)
    return s, min(b, s + per)


def run(P, R0, slot=5):
    ar = Arena()
    # the full hand-off (reference) in the prefill's terms
    ref = {"comp_r1": rng.integers(0, 65535, (CTX, 512), dtype=np.uint16),
           "idxk_r1": rng.integers(0, 65535, (CTX, 128), dtype=np.uint16),
           "comp_r2": rng.integers(0, 65535, (3, CTX // 2, 512), dtype=np.uint16),
           "idxk_r2": rng.integers(0, 65535, (3, CTX // 2, 128), dtype=np.uint16),
           "win": rng.integers(0, 65535, (40, 136, 512), dtype=np.uint16),
           "dspark_win": rng.integers(0, 65535, (3, 136, 512), dtype=np.uint16),
           "carry_r2": rng.standard_normal((3, 1, 1024)).astype(np.float32),
           "main_hidden": rng.standard_normal((3, 5120)).astype(np.float32)}
    # decode replicas: prior content (a previous turn) + the null key row
    init = {"comp_r1": rng.integers(0, 65535, (CTX + 1, 512), dtype=np.uint16),
            "idxk_r1": rng.integers(0, 65535, (CTX, 128), dtype=np.uint16),
            "comp_r2": rng.integers(0, 65535, (3, CTX // 2 + 1, 512), dtype=np.uint16),
            "idxk_r2": rng.integers(0, 65535, (3, CTX // 2, 128), dtype=np.uint16),
            "win_cache": np.zeros((40, 136, 512), np.uint16), "dwin_cache": np.zeros((3, 136, 512), np.uint16)}
    dst = {}
    for r in X.decode_ranks(slot):
        dst[r] = {k: ar.alloc(v) for k, v in init.items()}
    ref["meta"] = rng.integers(0, 1 << 40, (16,), dtype=np.int64)
    host = {slot: {"carry_r2": ar.alloc(np.zeros((3, 1, 1024), np.float32)), "meta": ar.alloc(np.zeros(16, np.int64))}}
    small = {k: ar.alloc(ref[k]) for k in ("win", "dspark_win", "carry_r2", "meta")}
    nspans = 0
    for k in range(WORLD):
        regions = {}
        for name in ("comp_r1", "idxk_r1", "comp_r2", "idxk_r2"):
            r2 = name.endswith("r2")
            s, e = share(k, R0 // 2 if r2 else R0, P // 2 if r2 else P)
            if r2:
                bufs = [ar.alloc(np.ascontiguousarray(ref[name][j, s:e])) for j in range(3)]
            else:
                bufs = [ar.alloc(np.ascontiguousarray(ref[name][s:e]))]
            regions[name] = (0, bufs, s, e - s)
        pl = X.plan(k, regions, small, dst, host, slot, P, CTX)
        for r, spans in pl.items():
            for sp in spans:
                ar.mem[sp.dst:sp.dst + sp.nbytes] = ar.mem[sp.src:sp.src + sp.nbytes]
                nspans += 1
    ok = True
    for r in X.decode_ranks(slot):
        got = {k: ar.view(dst[r][k], v) for k, v in init.items()}
        exp = {k: v.copy() for k, v in init.items()}
        exp["comp_r1"][R0:P] = ref["comp_r1"][R0:P]
        exp["idxk_r1"][R0:P] = ref["idxk_r1"][R0:P]
        exp["comp_r2"][:, R0 // 2:P // 2] = ref["comp_r2"][:, R0 // 2:P // 2]
        exp["idxk_r2"][:, R0 // 2:P // 2] = ref["idxk_r2"][:, R0 // 2:P // 2]
        exp["win_cache"][:] = ref["win"]
        for p in range(max(0, P - 128), P):
            exp["dwin_cache"][:, p % 128] = ref["dspark_win"][:, p % 136]
        for k in init:
            if not np.array_equal(got[k], exp[k]):
                ok = False
                print(f"  rank {r} {k}: {int((got[k] != exp[k]).sum())} elements differ")
    for k in ("carry_r2", "meta"):
        if not np.array_equal(ar.view(host[slot][k], ref[k]), ref[k]):
            ok = False
            print(f"  host {k} differs")
    print(f"P {P} rows_from {R0}: {nspans} spans, {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    res = [run(P, R0) for P, R0 in ((4000, 0), (4001, 0), (100, 0), (3000, 2048), (130, 64), (64, 0))]
    print("DEVICE_PLAN", "PASS" if all(res) else "FAIL")
