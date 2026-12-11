"""push_oracle.py <push dump dir> <decode slot dump dir>: the audit's pushed-rows oracle, bitwise. For each dumped room
(prefill side: DSV41CP_DUMP_PUSH, xfer_p3._dump_push, one file per prefill rank: per region the plan's (src items,
dst items) + the source item rows; rank 0 also the small regions) and the landed decode slot's caches (DSV41_DUMP_SLOT,
runtime_core: win / comp_r1 / comp_r2 / idxk_r1 / idxk_r2 / dwin, rows [0, P)), every pushed row at a position < P
must equal the decode replica's row bit for bit, on each of the slot's 4 decode ranks. Prints per room and region the
rows compared / different, then PUSH_ORACLE_PASS or PUSH_ORACLE_FAIL.

FP8 push (DSV41_XFER_FP8=1, E1): a pushed comp / idx item that is an FP8 record (contract v1 / v1.1: comp rows
of 576 B, idx one pair tile an item of 132 B a key; told from the bf16 rows by its width) is decoded on the host
(codes x scales, exact) and its rows compared bitwise with the decode's bf16 caches AFTER the admit's device
conversion: one check of the push's byte alignment (item -> kv_stage offset), the layout of the record and the
conversion kernel. Rank 0's win_head (contract v2: layers 0..19, positions max(0, P - W) + i) is compared with the
decode's window ring on the positions a query can see ([P - 128, P)). The summary line names the format per region
group ("fp8rec"); PUSH_ORACLE_FP8=require fails a room whose comp / idx items are not all records (a pair that was
meant to run the FP8 push but did not)."""
import collections, glob, os, re, sys
import numpy as np
import torch

ROWS = {"win": 8, "cmp1": 8, "cmp2": 4, "idx1": 32, "idx2": 16}
COMP_REC, KEY_REC = 576, 132  # contract v1 record bytes: a comp row, an index key


def _kind(name):
    return "win" if name.startswith("win") else ("cmp2" if name.startswith("cmp2") else
           ("idx2" if name.startswith("idx2") else name))


def comp_rows_of_records(rec):
    """uint8 [n, 576] comp records (512 e4m3fn code bytes, 32 bf16 per-16 scales) -> bf16 [n, 512]."""
    import ml_dtypes
    rec = np.ascontiguousarray(rec).reshape(-1, COMP_REC)
    c = rec[:, :512].copy().view(ml_dtypes.float8_e4m3fn).astype(np.float32).reshape(-1, 32, 16)
    sc = rec[:, 512:].copy().view(ml_dtypes.bfloat16).astype(np.float32)
    return torch.from_numpy((c * sc[..., None]).reshape(-1, 512)).to(torch.bfloat16)


def idx_rows_of_tile(tile):
    """uint8 [132 kb] contract-v1.1 pair tile ([kb / 2 pairs][128 d][2] e4m3 code bytes, then kb fp32 key scales) ->
    bf16 [kb, 128] keys (pair a holds keys 2a, 2a + 1)."""
    import ml_dtypes
    tile = np.ascontiguousarray(tile).reshape(-1)
    kb = tile.size // KEY_REC
    c = tile[:128 * kb].copy().view(ml_dtypes.float8_e4m3fn).astype(np.float32).reshape(kb // 2, 128, 2)
    keys = c.transpose(0, 2, 1).reshape(kb, 128)
    sc = tile[128 * kb:].copy().view(np.float32).reshape(kb, 1)
    return torch.from_numpy(keys * sc).to(torch.bfloat16)


def item_rows(kind, item):
    """One pushed source item ([rows a page, width] as the store holds it) -> (its rows as int16 [n, W], fp8?)."""
    n = ROWS[kind]
    b = item.contiguous().view(torch.uint8).reshape(item.shape[0], -1)
    if kind in ("cmp1", "cmp2") and b.shape[1] == COMP_REC:
        return comp_rows_of_records(b.numpy()).view(torch.int16), True
    if kind in ("idx1", "idx2") and b.shape[0] == 1 and b.shape[1] == KEY_REC * n:
        return idx_rows_of_tile(b.numpy()).view(torch.int16), True
    if kind == "win" and b.shape[1] != 1024:
        raise ValueError(f"a pushed WIN_L item of {b.shape[1]} B rows: the WIN_L FP8 records are prefill-only "
                         "(contract v2), the push must not carry them")
    return item.contiguous().view(torch.int16).reshape(item.shape[0], -1), False


def main(pdir, ddir, require_fp8=None):
    require_fp8 = (os.environ.get("PUSH_ORACLE_FP8", "") == "require") if require_fp8 is None else require_fp8
    rooms = collections.defaultdict(list)
    for f in glob.glob(pdir + "/room*_pr*.pt"):
        m = re.search(r"room(\d+)_slot(\d+)_pr(\d+)_P(\d+)_R(\d+)", f)
        rooms[(m.group(1), int(m.group(2)), int(m.group(4)), int(m.group(5)))].append(f)
    bad_all = 0
    checked = 0
    for (room, slot, P, R), files in sorted(rooms.items()):
        tag = f"landed_rf{R}"
        dfiles = sorted(glob.glob(f"{ddir}/slot{slot}_r*_{tag}_P{P}.pt"))
        if not dfiles:
            print(f"room {room} slot {slot} P {P} R {R}: no decode dump ({tag}) - skipped"); continue
        dec = [torch.load(f, weights_only=False) for f in dfiles]
        stats = collections.defaultdict(lambda: [0, 0])
        fmt = collections.defaultdict(set)
        for f in files:
            pd = torch.load(f, weights_only=False)
            for name, (src, dst, rows) in pd["regions"].items():
                if rows is None or len(src) == 0:
                    continue
                kind = _kind(name)
                n = ROWS[kind]
                for i, d in enumerate(dst.tolist()):
                    src_rows, f8 = item_rows(kind, rows[i])
                    fmt["win" if kind == "win" else kind[:3]].add("fp8rec" if f8 else "bf16")
                    for D in dec:
                        if kind == "win":
                            L = int(name[3:])
                            for j in range(n):
                                ring = d * 8 + j
                                p = [q for q in range(max(0, P - 135), P) if q % 136 == ring]
                                if not p:
                                    continue
                                a, b = src_rows[j], D["win"][L, ring].view(torch.int16)
                                stats[name][0] += 1; stats[name][1] += int(not torch.equal(a, b))
                            continue
                        if kind == "cmp1":
                            dst_t, lim = D["comp_r1"], P
                        elif kind == "idx1":
                            dst_t, lim = D["idxk_r1"], P
                        elif kind == "cmp2":
                            dst_t, lim = D["comp_r2"][int(name[-1])], P // 2
                        else:
                            dst_t, lim = D["idxk_r2"][int(name[-1])], P // 2
                        for j in range(n):
                            row = d * n + j
                            if row >= lim or row >= dst_t.shape[0]:
                                continue
                            a, b = src_rows[j], dst_t[row].view(torch.int16)
                            stats[name][0] += 1; stats[name][1] += int(not torch.equal(a, b))
            if "small" in pd:  # rank 0: decoder window rows L20..39, drafter window, positions P-128..P-1
                sm = pd["small"]; npos = min(sm["win_tail"].shape[1], P)  # P < 128: the buffer holds rows [0, P)
                for D in dec:
                    for k in range(npos):
                        p = P - npos + k
                        for L in range(sm["win_tail"].shape[0]):
                            a, b = sm["win_tail"][L, k].view(torch.int16), D["win"][20 + L, p % 136].view(torch.int16)
                            stats["win_tail"][0] += 1; stats["win_tail"][1] += int(not torch.equal(a, b))
                        if "dwin" in D:
                            for g in range(sm["dspark_win"].shape[0]):
                                a, b = sm["dspark_win"][g, k].view(torch.int16), D["dwin"][g, p % 128].view(torch.int16)
                                stats["dspark_win"][0] += 1; stats["dspark_win"][1] += int(not torch.equal(a, b))
                    if "win_head" in sm:  # contract v2: layers 0..19, row i = position max(0, P - W) + i
                        wh = sm["win_head"]; W = wh.shape[1]; p0 = max(0, P - W)
                        for i in range(min(P, W)):
                            p = p0 + i
                            if p < P - 128:  # (ring slots a decode step may already have rewritten: never visible)
                                continue
                            for L in range(wh.shape[0]):
                                a, b = wh[L, i].view(torch.int16), D["win"][L, p % 136].view(torch.int16)
                                stats["win_head"][0] += 1; stats["win_head"][1] += int(not torch.equal(a, b))
        bad = sum(v[1] for v in stats.values())
        agg = collections.defaultdict(lambda: [0, 0])
        for k, v in stats.items():
            g = k if k in ("win_tail", "win_head", "dspark_win") else re.sub(r"\d+$", "", k).rstrip("_")
            agg[g][0] += v[0]; agg[g][1] += v[1]
        notrec = sorted(g for g in ("cmp", "idx") if fmt[g] != {"fp8rec"})
        if require_fp8 and notrec:
            bad += 1
            print(f"room {room}: PUSH_ORACLE_FP8=require but {notrec} items are not all FP8 records "
                  f"({ {g: sorted(fmt[g]) for g in notrec} })")
        if require_fp8 and not any("win_head" in k for k in agg) and not any(k.startswith("win") and k != "win_tail"
                                                                             for k in agg):
            bad += 1
            print(f"room {room}: no L0..19 window rows compared (neither win_head nor WIN_L items in the dumps)")
        bad_all += bad; checked += 1
        print(f"room {room} slot {slot} P {P} rows_from {R} ({len(files)} prefill ranks, {len(dec)} decode ranks): "
              + ", ".join(f"{k} {v[0]} rows {v[1]} diff" for k, v in sorted(agg.items()))
              + "; format " + " ".join(f"{g}={'/'.join(sorted(v))}" for g, v in sorted(fmt.items())))
    ok = bad_all == 0 and checked > 0
    print("PUSH_ORACLE_PASS" if ok else "PUSH_ORACLE_FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], sys.argv[2]) else 1)
