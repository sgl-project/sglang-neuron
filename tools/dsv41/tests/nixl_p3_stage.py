"""CPU check of the FP8-KV Stage A push (DSV41_XFER_FP8=1): the real xfer_p3.descs() address math (VRAM descriptors)
of all 64 prefill ranks applied as byte copies into a mock decode replica = one flat address space holding the resident
caches (prior bytes) and kv_stage (prior bytes) at the dsv41gk.kvstage.stage_layout(ctx) offsets. The prefill stores hold
mock FP8 records (comp 576 B rows, idx one pre-transposed pair tile a page a rank, IDX1 4224 B / IDX2 2112 B), the
window: NO WIN_L pages (contract v2, WINHEAD): rank 0's small regions win_head [20, W, 512] (W 128 / 136), win_tail
[20, 128, 512], dspark_win [3, 128, 512] bf16 (mock bytes) -> the decode rings. Must hold: kv_stage regions = the reference records at [R, P) (comp rows; idx tiles of the
blocks of [R, P), the tile containing P whole), the prior bytes elsewhere in kv_stage; the resident comp / idx caches
untouched; the window rings (win_cache L0..19 from win_head, L20..39 from win_tail, dwin_cache from dspark_win) = the last
min(P, 128) positions; no WIN_L region in the plan; kv_fmt / meta field; a one-sided
switch is refused. Also stage_check (layout vs items). Prints P3_STAGE PASS / FAIL.
Also: (1) the frame-published layout: the decode frame carries kv_stage_layout (JSON round trip) and
the prefill addresses kv_stage from it with dsv41gk.kvstage NOT importable (the prefill node of a frozen-GK bundle);
a layout with wrong item bytes, overlapping regions or regions past kv_stage_bytes is refused. (2) P3_WINL=1 (env of
this test) = DSV41_XFER_WINHEAD=0: comp / idx records staged as above, the window ring L0..19 from the bf16 WIN_L
pages (cp_split9 without P1 / win_head), no win_head in rank 0's small regions; prints P3_STAGE_WINL PASS / FAIL."""
import os
import sys

os.environ["DSV41_XFER_FP8"] = "1"
WINL = os.environ.get("P3_WINL", "0") == "1"
os.environ.pop("DSV41_XFER_WINHEAD", None)
if WINL:
    os.environ["DSV41_XFER_WINHEAD"] = "0"
import json  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, "..", "..", "..", "sglang_neuron", "models", "dsv41")); sys.path.insert(0, H)
from dsv41cp import layout as LO  # noqa: E402
from dsv41gk import kvstage  # noqa: E402
from dsv41serve import stage as ST  # noqa: E402
from dsv41serve import xfer_p3 as X  # noqa: E402
import types  # noqa: E402

XDS = types.ModuleType("dsv41serve.xfer_device")  # a stub (the real one needs NIXL): addr() of the mock small regions
XDS._ADDR = {}
XDS.addr = lambda t: XDS._ADDR[id(getattr(t, "a", t))]
sys.modules["dsv41serve.xfer_device"] = XDS
import dsv41serve  # noqa: E402

dsv41serve.xfer_device = XDS


class _Shape:  # a small region as descs() sees it: .shape, and XD.addr() of the array
    def __init__(self, a):
        self.a, self.shape = a, a.shape

CTX = 16384
rng = np.random.default_rng(0)
B = lambda *s: rng.integers(0, 256, s, dtype=np.uint8)  # noqa: E731


def run(P, R, npages_pool=40, W=136, frame_lay=False):
    npg = -(-P // 512)
    table = rng.permutation(npages_pool)[:npg].astype(np.int64); tt = torch.from_numpy(table)
    regs = {r.name: r for r in X.REGIONS}
    rb = lambda n: regs[n].row_bytes  # noqa: E731
    nblk = CTX // 32
    assert WINL == any(n.startswith("win") for n in regs), "WIN_L regions <=> DSV41_XFER_WINHEAD=0"
    assert not WINL or all(regs[f"win{L}"].row_bytes == 1024 and regs[f"win{L}"].dst == "win_cache" for L in range(20))
    ref = {f"win{L}": B(CTX, 1024) for L in range(40)}
    dsp = B(3, CTX, 1024)
    ref["cmp1"] = B(CTX, rb("cmp1")); ref.update({f"cmp2_{g}": B(CTX // 2, rb(f"cmp2_{g}")) for g in range(3)})
    ref["idx1"] = B(nblk, rb("idx1")); ref.update({f"idx2_{g}": B(nblk, rb(f"idx2_{g}")) for g in range(3)})
    pos = np.arange(0, npg * 512); blk = pos // 32
    shapes = LO.store_shapes(npages_pool)
    # flat decode address space: resident caches, then kv_stage
    lay = kvstage.stage_layout(CTX)
    res_shapes = {"win_cache": (40, 136, 1024), "comp_r1": (CTX + 1, 1024), "idxk_r1": (CTX, 256),
                  "comp_r2": (3, CTX // 2 + 1, 1024), "idxk_r2": (3, CTX // 2, 256), "dwin_cache": (3, 136, 1024)}
    fr, off = {"slot": 0, "dev": 0, "rctx": CTX, "ctx": CTX, "kv_fmt": 1}, 0
    for n, sh in res_shapes.items():
        fr[n] = off; off += int(np.prod(sh))
    fr["kv_stage"] = off; fr["kv_stage_bytes"] = lay["_total"][0]; off += lay["_total"][0]
    if frame_lay:  # as xfer_device.decode_register publishes it, through the frame's JSON
        fr["kv_stage_layout"] = json.loads(json.dumps({k: [int(x) for x in v] for k, v in lay.items()}))
        X._LAY.clear()
    prior = B(off); dec = prior.copy()
    items = 0
    for rank in range(64):
        c, t = LO.coords(rank)
        st = {}
        for n, r in regs.items():
            nrows = npages_pool if n.startswith("idx") else shapes[n][0]
            st[n] = np.zeros((nrows, r.row_bytes), np.uint8)
        mine = pos[(blk % 16) == c]; sub = mine[((mine % 32) // 8) == t]
        rows = LO.latent_slots_t(torch.from_numpy(sub), tt, torch.tensor([t])).numpy()
        st["cmp1"][rows] = ref["cmp1"][sub]
        for L in range(20 if WINL else 0):  # WIN_L pages: this rank's 8 rows of each of its blocks, bf16 rows
            st[f"win{L}"][rows] = ref[f"win{L}"][sub]
        gpos = mine[mine % 2 == 0]; gsub = gpos[((gpos % 32) // 2) // 4 == t]
        r2 = LO.cmp2_slots_t(torch.from_numpy(gsub), tt, torch.tensor([t])).numpy()
        for g in range(3):
            st[f"cmp2_{g}"][r2] = ref[f"cmp2_{g}"][gsub // 2]
        for k in range(npg):
            s = 16 * k + c
            st["idx1"][table[k]] = ref["idx1"][s]
            for g in range(3):
                st[f"idx2_{g}"][table[k]] = ref[f"idx2_{g}"][s]
        # this rank's source arena (flat), _SRC as prefill_register would set it
        arena, base, o = [], {}, 0
        for r in X.REGIONS:
            base[r.name] = o; a = st[r.name].reshape(-1); arena.append(a); o += a.size
        small = None
        if rank == 0:  # the per-request small regions: positions max(0, P - w) + i, i < min(P, w)
            def win(rows_of, layers, w):
                a = np.zeros((layers, w, 1024), np.uint8); p0 = max(0, P - w); n = min(P, w)
                for j in range(layers):
                    a[j, :n] = rows_of(j)[p0:p0 + n]
                return a
            small = {**({} if WINL else {"win_head": win(lambda j: ref[f"win{j}"], 20, W)}), "win_tail": win(lambda j: ref[f"win{20 + j}"], 20, 128),
                     "dspark_win": win(lambda j: dsp[j], 3, 128)}
            for n, a in small.items():
                base[n] = o; arena.append(a.reshape(-1)); o += a.size
        arena = np.concatenate(arena)
        X._SRC.clear(); X._SRC.update(base=base, dev=0)
        XDS._ADDR.clear()
        if small:
            XDS._ADDR.update({id(a): base[n] for n, a in small.items()})
            small = {n: _Shape(a) for n, a in small.items()}
        loc, rem = X.descs(rank, fr, ("k", P, R, 0, table), small)
        if loc is None:
            continue
        for (sa, n, _), (da, n2, _) in zip(loc, rem):
            assert n == n2
            dec[da:da + n] = arena[sa:sa + n]
        items += len(loc)
    ok = True

    def chk(what, a, b):
        nonlocal ok
        if not np.array_equal(a, b):
            ok = False; print(f"  {what}: {int((a != b).sum())} bytes differ")
    view = lambda buf, n, rows_b: buf[fr["kv_stage"] + lay[n][0]: fr["kv_stage"] + lay[n][0] + lay[n][1] * lay[n][2]].reshape(-1, rows_b)  # noqa: E731
    P32 = -(-P // 32) * 32
    s1, p1 = view(dec, "cmp1", 576), view(prior, "cmp1", 576)
    chk("stage cmp1 [R, P)", s1[R:P], ref["cmp1"][R:P]); chk("stage cmp1 < R", s1[:R], p1[:R]); chk("stage cmp1 past last block", s1[P32:], p1[P32:])
    b0, b1 = R // 32, -(-P // 32)
    si, pi = view(dec, "idx1", 4224), view(prior, "idx1", 4224)
    chk("stage idx1 tiles [R/32, ceil(P/32))", si[b0:b1], ref["idx1"][b0:b1]); chk("stage idx1 other tiles", np.concatenate([si[:b0], si[b1:]]), np.concatenate([pi[:b0], pi[b1:]]))
    for g in range(3):
        s2, p2 = view(dec, f"cmp2_{g}", 576), view(prior, f"cmp2_{g}", 576)
        chk(f"stage cmp2_{g} [R/2, P/2)", s2[R // 2:P // 2], ref[f"cmp2_{g}"][R // 2:P // 2]); chk(f"stage cmp2_{g} < R/2", s2[:R // 2], p2[:R // 2])
        sj, pj = view(dec, f"idx2_{g}", 2112), view(prior, f"idx2_{g}", 2112)
        chk(f"stage idx2_{g} tiles", sj[b0:b1], ref[f"idx2_{g}"][b0:b1]); chk(f"stage idx2_{g} other tiles", np.concatenate([sj[:b0], sj[b1:]]), np.concatenate([pj[:b0], pj[b1:]]))
    for n in ("comp_r1", "idxk_r1", "comp_r2", "idxk_r2"):
        a = fr[n]; z = int(np.prod(res_shapes[n])); chk(f"resident {n} untouched", dec[a:a + z], prior[a:a + z])
    end = fr["kv_stage"] + lay["_total"][0]
    Wc = dec[fr["win_cache"]:fr["win_cache"] + int(np.prod(res_shapes["win_cache"]))].reshape(res_shapes["win_cache"])
    for L in range(40):
        for p in range(max(0, P - 128), P):
            if not np.array_equal(Wc[L, p % 136], ref[f"win{L}"][p]):
                ok = False; print(f"  win L{L} p {p} differs"); break
    Dw = dec[fr["dwin_cache"]:fr["dwin_cache"] + int(np.prod(res_shapes["dwin_cache"]))].reshape(res_shapes["dwin_cache"])
    for g in range(3):
        for p in range(max(0, P - 128), P):
            if not np.array_equal(Dw[g, p % 128], dsp[g, p]):
                ok = False; print(f"  dspark {g} p {p} differs"); break
    print(f"stage {'WIN_L pages' if WINL else f'W {W}'}{' frame-layout' if frame_lay else ''} P {P} rows_from {R}: "
          f"{items} descriptors, kv_stage {lay['_total'][0]} B: {'OK' if ok else 'FAIL'}")
    return ok


CASES = ((7, 0), (100, 0), (531, 0), (5000, 512), (16380, 15872), (12345, 4096), (16384, 0))


def frame_layout_checks():
    """The published layout with dsv41gk.kvstage unimportable; bad layouts refused."""
    good = {k: list(v) for k, v in kvstage.stage_layout(CTX).items()}
    tot = good["_total"][0]
    saved = sys.modules.get("dsv41gk.kvstage")
    sys.modules["dsv41gk.kvstage"] = None  # 'from dsv41gk import kvstage' now raises ImportError
    import dsv41gk
    had = dsv41gk.__dict__.pop("kvstage", None)
    ok = True
    try:
        X._LAY.clear()
        try:
            X.stage_check(CTX)
            ok = False; print("  no frame layout and no dsv41gk.kvstage: NOT refused")
        except RuntimeError as e:
            print("  no frame layout, no dsv41gk.kvstage -> refused:", str(e)[:70])
        res = [run(P, R, W=136, frame_lay=True) for P, R in CASES[:1] + CASES[3:6]]
        ok &= all(res)
        bads = {"item bytes": {**good, "idx1": [good["idx1"][0], 4096, good["idx1"][2]]},
                "item count": {**good, "cmp1": [good["cmp1"][0], good["cmp1"][1], good["cmp1"][2] - 1]},
                "missing region": {k: v for k, v in good.items() if k != "idx2_2"},
                "overlap": {**good, "cmp2_0": [good["cmp1"][0] + 4096, good["cmp2_0"][1], good["cmp2_0"][2]]},
                "past the stage": {**good, "idx2_2": [tot, good["idx2_2"][1], good["idx2_2"][2]]}}
        for what, lay in bads.items():
            try:
                X.stage_check(CTX, lay=json.loads(json.dumps(lay)), stage_bytes=tot)
                ok = False; print(f"  bad layout ({what}): NOT refused")
            except RuntimeError:
                print(f"  bad layout ({what}) -> refused")
        if X.stage_check(CTX, lay=json.loads(json.dumps(good)), stage_bytes=tot) != kvstage.stage_layout(CTX):
            ok = False; print("  the frame layout != kvstage.stage_layout after the JSON round trip")
    finally:
        if saved is not None:
            sys.modules["dsv41gk.kvstage"] = saved
        else:
            sys.modules.pop("dsv41gk.kvstage", None)
        if had is not None:
            dsv41gk.kvstage = had
        X._LAY.clear()
    return ok


if __name__ == "__main__":
    lay = X.stage_check(CTX); lay1m = X.stage_check(1 << 20)
    print("stage_check OK; 1M kv_stage", lay1m["_total"][0], "B; KV_FMT", X.KV_FMT, "meta slot", ST.META["KV_FMT"],
          "WINHEAD", X.WINHEAD)
    if WINL:
        res = [run(P, R) for P, R in CASES]
        res.append(frame_layout_checks())
        print("P3_STAGE_WINL", "PASS" if all(res) and not X.WINHEAD and X.KV_FMT == 1 else "FAIL")
        sys.exit(0)
    res = [run(P, R, W=w) for w in (136, 128) for P, R in CASES]
    res.append(frame_layout_checks())
    os.environ["DSV41_XFER_FP8"] = "0"  # a one-sided switch (decode FP8, prefill bf16) must be refused
    import importlib
    X0 = importlib.reload(X)
    refused = X0.KV_FMT != 1
    print("one-sided switch: prefill KV_FMT", X0.KV_FMT, "vs decode kv_fmt 1 ->", "refused" if refused else "NOT refused")
    print("defaults with the switches unset: WINHEAD", X0.WINHEAD, "win regions", sum(r.name.startswith("win") for r in X0.REGIONS))
    print("P3_STAGE", "PASS" if all(res) and refused and not X0.WINHEAD and len(X0.REGIONS) == 28 else "FAIL")
