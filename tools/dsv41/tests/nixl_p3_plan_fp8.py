"""CPU check of the xfer_p3 placement in the FP8 KV records (DSV41_KV_FP8_PUSH pieces), with
mock record bytes: the 64 prefill ranks' stores are filled as the FP8 writers would (comp / win: the bf16 rows' slots
with 576 / 528 B rows; idx: one pre-transposed tile a page a rank, IDX1 32 keys = 4224 B, IDX2 16 keys = 2112 B, the
tile of block s = 16 k + c at pool page table[k]); every rank's plan is applied as whole-item byte copies into a decode
replica with prior bytes (idxk caches tile-major); the replica must hold the reference records at [rows_from, P) (tiles
of the blocks of [rows_from, P)), the prior elsewhere, the window ring of the last 128 positions (win piece). Also
checks every item size against the golden codec's record bytes (tests/kvfp8_ref.py) and against the bf16 mode (item
indices identical)."""
import os
import sys

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__))
# this check covers the DSV41_KV_FP8_PUSH pieces over bf16 stores, not the release default (FP8 records into kv_stage, nixl_p3_stage.py):
# the pre-release code defaults are set here
os.environ.update(DSV41_XFER_FP8="0", DSV41CP_KV8="0", DSV41CP_WINHEAD="0")
sys.path.insert(0, os.path.join(H, "..", "..", "..", "sglang_neuron", "models", "dsv41")); sys.path.insert(0, H)
from dsv41cp import layout as LO  # noqa: E402
from dsv41serve import xfer_p3 as X  # noqa: E402

CTX = 16384
rng = np.random.default_rng(0)
B = lambda *s: rng.integers(0, 256, s, dtype=np.uint8)  # noqa: E731


def golden_sizes():
    import kvfp8_ref as K
    x = torch.zeros(64, 512, dtype=torch.bfloat16); k = torch.zeros(32, 128, dtype=torch.bfloat16)
    return {"win": K.win_record(x).shape[1], "comp": K.comp_record(x).shape[1], "idx1": K.idx_records(k).shape[1],
            "idx2": K.idx_records(k[:16], kb=16).shape[1]}


def run(P, R, f, npages_pool=40):
    npg = -(-P // 512)
    table = rng.permutation(npages_pool)[:npg].astype(np.int64)
    tt = torch.from_numpy(table)
    regs = {r.name: r for r in X.regions(f)}
    rb = lambda n: regs[n].row_bytes  # noqa: E731
    nblk = CTX // 32
    ref = {f"win{L}": B(CTX, rb(f"win{L}")) for L in range(20)}
    ref["cmp1"] = B(CTX, rb("cmp1"))
    ref.update({f"cmp2_{g}": B(CTX // 2, rb(f"cmp2_{g}")) for g in range(3)})
    if "idx" in f:
        ref["idx1"] = B(nblk, rb("idx1")); ref.update({f"idx2_{g}": B(nblk, rb(f"idx2_{g}")) for g in range(3)})
    else:
        ref["idx1"] = B(CTX, 256); ref.update({f"idx2_{g}": B(CTX // 2, 256) for g in range(3)})
    pos = np.arange(0, npg * 512); blk = pos // 32
    shapes = LO.store_shapes(npages_pool)
    stores = {}
    for rank in range(64):
        c, t = LO.coords(rank)
        st = {}
        for n, r in regs.items():  # the S0 store row counts (layout.store_shapes), FP8 idx: one tile a pool page
            nrows = npages_pool if ("idx" in f and n.startswith("idx")) else shapes[n][0]
            st[n] = np.zeros((nrows, r.row_bytes), np.uint8)
        mine = pos[(blk % 16) == c]
        sub = mine[((mine % 32) // 8) == t]
        rows = LO.latent_slots_t(torch.from_numpy(sub), tt, torch.tensor([t])).numpy()
        for L in range(20):
            st[f"win{L}"][rows] = ref[f"win{L}"][sub]
        st["cmp1"][rows] = ref["cmp1"][sub]
        gpos = mine[mine % 2 == 0]
        gsub = gpos[((gpos % 32) // 2) // 4 == t]
        r2 = LO.cmp2_slots_t(torch.from_numpy(gsub), tt, torch.tensor([t])).numpy()
        for g in range(3):
            st[f"cmp2_{g}"][r2] = ref[f"cmp2_{g}"][gsub // 2]
        if "idx" in f:  # one tile a page: the tile of block 16 k + c at pool page table[k]
            for k in range(npg):
                s = 16 * k + c
                st["idx1"][table[k]] = ref["idx1"][s]
                for g in range(3):
                    st[f"idx2_{g}"][table[k]] = ref[f"idx2_{g}"][s]
        else:
            st["idx1"] = np.zeros((npages_pool * 512, 256), np.uint8)
            st["idx1"][LO.index_slots_t(torch.from_numpy(mine), tt).numpy()] = ref["idx1"][mine]
            ri = LO.idx2_slots_t(torch.from_numpy(gpos), tt).numpy()
            for g in range(3):
                st[f"idx2_{g}"] = np.zeros((npages_pool * 256, 256), np.uint8)
                st[f"idx2_{g}"][ri] = ref[f"idx2_{g}"][gpos // 2]
        stores[rank] = st
    di = X.dst_items(CTX, f)
    idx_rows1 = nblk if "idx" in f else CTX
    idx_rows2 = nblk if "idx" in f else CTX // 2
    prior = {"win_cache": B(40, 136, rb("win0")), "comp_r1": B(CTX + 1, rb("cmp1")), "idxk_r1": B(idx_rows1, rb("idx1")),
             "comp_r2": B(3, CTX // 2 + 1, rb("cmp2_0")), "idxk_r2": B(3, idx_rows2, rb("idx2_0"))}
    dec = {k: v.copy() for k, v in prior.items()}
    items = 0
    for rank in range(64):
        pl = X.plan(rank, table, P, R, CTX, f)
        for n, reg in regs.items():
            si, dj = pl[n]
            items += len(si)
            src = stores[rank][n].reshape(-1, reg.rows, reg.row_bytes)
            d = dec[reg.dst] if reg.layer < 0 else dec[reg.dst][reg.layer]
            ni = di[n][3]
            d[:ni * reg.rows].reshape(ni, reg.rows, reg.row_bytes)[dj] = src[si]
    ok = True

    def chk(what, a, b):
        nonlocal ok
        if not np.array_equal(a, b):
            ok = False; print(f"  {what}: {int((a != b).sum())} bytes differ")
    P32, G = -(-P // 32) * 32, P // 2
    chk("comp_r1 [R, P)", dec["comp_r1"][R:P], ref["cmp1"][R:P]); chk("comp_r1 < R", dec["comp_r1"][:R], prior["comp_r1"][:R])
    chk("comp_r1 past last block + null", dec["comp_r1"][P32:], prior["comp_r1"][P32:])
    if "idx" in f:
        b0, b1 = R // 32, -(-P // 32)
        chk("idxk_r1 tiles [R/32, ceil(P/32))", dec["idxk_r1"][b0:b1], ref["idx1"][b0:b1])
        chk("idxk_r1 tiles < R/32", dec["idxk_r1"][:b0], prior["idxk_r1"][:b0]); chk("idxk_r1 tiles past", dec["idxk_r1"][b1:], prior["idxk_r1"][b1:])
    else:
        chk("idxk_r1 [R, P)", dec["idxk_r1"][R:P], ref["idx1"][R:P])
    for g in range(3):
        chk(f"comp_r2[{g}] [R/2, P/2)", dec["comp_r2"][g, R // 2:G], ref[f"cmp2_{g}"][R // 2:G])
        chk(f"comp_r2[{g}] < R/2", dec["comp_r2"][g, :R // 2], prior["comp_r2"][g, :R // 2])
        if "idx" in f:
            b0, b1 = R // 32, -(-(P // 2) // 16)
            chk(f"idxk_r2[{g}] tiles", dec["idxk_r2"][g, b0:b1], ref[f"idx2_{g}"][b0:b1])
            chk(f"idxk_r2[{g}] tiles < R", dec["idxk_r2"][g, :b0], prior["idxk_r2"][g, :b0])
        else:
            chk(f"idxk_r2[{g}] [R/2, P/2)", dec["idxk_r2"][g, R // 2:G], ref[f"idx2_{g}"][R // 2:G])
    for L in range(20):
        for p in range(max(0, P - 128), P):
            if not np.array_equal(dec["win_cache"][L, p % 136], ref[f"win{L}"][p]):
                ok = False; print(f"  win L{L} p {p} differs"); break
    chk("win_cache L20..39 untouched", dec["win_cache"][20:], prior["win_cache"][20:])
    print(f"fp8 {sorted(f) or 'none'} P {P} rows_from {R}: {items} items, item bytes "
          f"{ {k: v[4] for k, v in di.items() if k in ('win0', 'cmp1', 'cmp2_0', 'idx1', 'idx2_0')} }: {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    gs = golden_sizes()
    sz = {r.name: r.rows * r.row_bytes for r in X.regions({"win", "comp", "idx"})}
    sizes_ok = (sz["win0"] == 8 * gs["win"] and sz["cmp1"] == 8 * gs["comp"] and sz["cmp2_0"] == 4 * gs["comp"]
                and sz["idx1"] == gs["idx1"] and sz["idx2_0"] == gs["idx2"])
    print("golden record bytes", gs, "-> items", {k: sz[k] for k in ("win0", "cmp1", "cmp2_0", "idx1", "idx2_0")}, "OK" if sizes_ok else "FAIL")
    # item indices must be the same in both formats
    same = all(np.array_equal(X.plan(r, np.arange(40), 16000, 8192, CTX, set())[n][1], X.plan(r, np.arange(40), 16000, 8192, CTX, {"win", "comp", "idx"})[n][1])
               for r in (0, 17, 63) for n in X.plan(0, np.arange(40), 16000, 8192, CTX, set()))
    print("item indices identical bf16 vs fp8:", same)
    res = [run(P, R, f) for f in (set(), {"idx"}, {"comp"}, {"win", "comp", "idx"})
           for P, R in ((10000, 0), (10001, 0), (100, 0), (16000, 8192), (513, 512), (7, 0), (16380, 15872))]
    print("P3_PLAN_FP8", "PASS" if all(res) and sizes_ok and same else "FAIL")
