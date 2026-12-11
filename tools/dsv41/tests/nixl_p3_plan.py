"""CPU check of the S5 P3 placement (src/dsv41serve/xfer_p3.py) against the S0 stores (prefill/dsv41cp/layout.py):
64 prefill ranks' stores are filled from a reference hand-off through layout.py's own slot functions (latent_slots_t,
index_slots_t, cmp2_slots_t, idx2_slots_t) at a random block table; every rank's plan is applied as whole-item byte
copies into a decode replica with prior content; the replica must hold the reference at positions [rows_from, P), the
prior below rows_from and past the last block, untouched null rows, and the window ring (p % 136) of the last 128
positions of L0..19."""
import os
import sys

import numpy as np
import torch

# this check covers the bf16 push over bf16 stores, not the release default (FP8 records into kv_stage, nixl_p3_stage.py):
# the pre-release code defaults are set here
os.environ.update(DSV41_XFER_FP8="0", DSV41CP_KV8="0", DSV41CP_WINHEAD="0")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "sglang_neuron", "models", "dsv41"))
from dsv41cp import layout as LO  # noqa: E402
from dsv41serve import xfer_p3 as X  # noqa: E402

CTX = 16384
rng = np.random.default_rng(0)


def u16(*s):
    return rng.integers(0, 65535, s, dtype=np.uint16)


def run(P, R, npages_pool=40):
    npg = -(-P // 512)
    table = rng.permutation(npages_pool)[:npg].astype(np.int64)  # this request's pool pages
    tt = torch.from_numpy(table)
    ref = {f"win{L}": u16(CTX, 512) for L in range(20)}
    ref.update({"cmp1": u16(CTX, 512), "idx1": u16(CTX, 128)})
    ref.update({f"cmp2_{g}": u16(CTX // 2, 512) for g in range(3)})
    ref.update({f"idx2_{g}": u16(CTX // 2, 128) for g in range(3)})
    shapes = LO.store_shapes(npages_pool)
    # the 64 ranks' stores, written as the prefill writes them (S0: layout.py slot functions)
    stores = {}
    pos = np.arange(0, npg * 512)
    blk = pos // 32
    for rank in range(64):
        c, t = LO.coords(rank)
        st = {n: np.zeros(sh, np.uint16) for n, sh in shapes.items()}
        mine = pos[(blk % 16) == c]  # this CP index's positions
        sub = mine[((mine % 32) // 8) == t]
        rows = LO.latent_slots_t(torch.from_numpy(sub), tt, torch.tensor([t])).numpy()
        for L in range(20):
            st[f"win{L}"][rows] = ref[f"win{L}"][sub]
        st["cmp1"][rows] = ref["cmp1"][sub]
        st["idx1"][LO.index_slots_t(torch.from_numpy(mine), tt).numpy()] = ref["idx1"][mine]
        gpos = mine[mine % 2 == 0]
        gsub = gpos[((gpos % 32) // 2) // 4 == t]
        r2 = LO.cmp2_slots_t(torch.from_numpy(gsub), tt, torch.tensor([t])).numpy()
        ri = LO.idx2_slots_t(torch.from_numpy(gpos), tt).numpy()
        for g in range(3):
            st[f"cmp2_{g}"][r2] = ref[f"cmp2_{g}"][gsub // 2]
            st[f"idx2_{g}"][ri] = ref[f"idx2_{g}"][gpos // 2]
        stores[rank] = st
    # one decode replica with prior content
    prior = {"win_cache": u16(40, 136, 512), "comp_r1": u16(CTX + 1, 512), "idxk_r1": u16(CTX, 128),
             "comp_r2": u16(3, CTX // 2 + 1, 512), "idxk_r2": u16(3, CTX // 2, 128)}
    dec = {k: v.copy() for k, v in prior.items()}
    items = 0
    for rank in range(64):
        pl = X.plan(rank, table, P, R, CTX)
        for reg in X.REGIONS:
            si, di = pl[reg.name]
            items += len(si)
            src = stores[rank][reg.name].reshape(-1, reg.rows, stores[rank][reg.name].shape[1])
            d = dec[reg.dst] if reg.layer < 0 else dec[reg.dst][reg.layer]
            n_items = X.dst_items(CTX)[reg.name][3]
            dv = d[:n_items * reg.rows].reshape(n_items, reg.rows, d.shape[-1])
            dv[di] = src[si]
    ok = True

    def chk(what, a, b):
        nonlocal ok
        if not np.array_equal(a, b):
            ok = False
            print(f"  {what}: {int((a != b).sum())} elements differ")

    P32, G = -(-P // 32) * 32, P // 2
    chk("comp_r1 [R, P)", dec["comp_r1"][R:P], ref["cmp1"][R:P])
    chk("idxk_r1 [R, P)", dec["idxk_r1"][R:P], ref["idx1"][R:P])
    chk("comp_r1 < R", dec["comp_r1"][:R], prior["comp_r1"][:R])
    chk("comp_r1 past last block + null", dec["comp_r1"][P32:], prior["comp_r1"][P32:])
    chk("idxk_r1 past last block", dec["idxk_r1"][P32:], prior["idxk_r1"][P32:])
    for g in range(3):
        chk(f"comp_r2[{g}] [R/2, P/2)", dec["comp_r2"][g, R // 2:G], ref[f"cmp2_{g}"][R // 2:G])
        chk(f"idxk_r2[{g}] [R/2, P/2)", dec["idxk_r2"][g, R // 2:G], ref[f"idx2_{g}"][R // 2:G])
        chk(f"comp_r2[{g}] < R/2", dec["comp_r2"][g, :R // 2], prior["comp_r2"][g, :R // 2])
        chk(f"comp_r2[{g}] past last block + null", dec["comp_r2"][g, P32 // 2:], prior["comp_r2"][g, P32 // 2:])
    for L in range(20):
        for p in range(max(0, P - 128), P):
            if not np.array_equal(dec["win_cache"][L, p % 136], ref[f"win{L}"][p]):
                ok = False
                print(f"  win L{L} p {p} differs")
                break
    chk("win_cache L20..39 untouched", dec["win_cache"][20:], prior["win_cache"][20:])
    print(f"P {P} rows_from {R}: {items} items, {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    res = [run(P, R) for P, R in ((10000, 0), (10001, 0), (100, 0), (16000, 8192), (513, 512), (7, 0),
                                  (16380, 15872))]
    print("P3_PLAN", "PASS" if all(res) else "FAIL")
