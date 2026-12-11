"""S5: the P3 push of the Hy4-layout prefill (S0 contract, the S0 store contract) into the GK decode's slot
replicas.

Prefill rank (c, t) = divmod(rank, 4) holds, for each 32-position block s with s % 16 == c (page k = s // 16, pool page
table[k]):
  WIN_L (L 0..19), CMP1: rows [8t, 8t + 8) of the block      -> store rows table[k] * 8 + r        (8 x 1024 B a page)
  CMP2_g (g 0..2):       group rows [4t, 4t + 4) of its 16    -> store rows table[k] * 4 + r        (4 x 1024 B)
  IDX2_g:                all 16 group rows (TP-replicated)    -> store rows table[k] * 16 + r       (16 x 256 B)
  IDX1:                  all 32 rows (TP-replicated)          -> store rows table[k] * 32 + r       (32 x 256 B)
(each IDX block is pushed by one TP replica, t == k % 4, as Hy4's placement).

Decode slot q: ranks 4q .. 4q + 3, each a full replica: comp_r1 [CTX + 1, 512], idxk_r1
[CTX, 128], comp_r2 [3, CTX/2 + 1, 512], idxk_r2 [3, CTX/2, 128] at absolute positions (the null rows never written),
win_cache [40, 136, 512] (p % 136), dwin_cache [3, 136, 512] (p % 128); carry_r2 + meta in dstage record q.

Transfer items (one prepared-dlist entry = one source page's rows of a region = a destination run of the same bytes):
  WIN_L 8 rows -> win_cache[L] ring item (p0 % 136) / 8 (136 = 17 x 8: an 8-aligned run never wraps), only the items
                  with p0 > P - 136 (the ring's live part; older items would land on newer positions' slots), and
                  whatever rows_from (the ring is always sent whole);
  CMP1  8 rows -> comp_r1 item p0 / 8;        CMP2_g 4 group rows -> comp_r2[g] item (16 s + 4 t) / 4;
  IDX1 32 rows -> idxk_r1 item s;             IDX2_g 16 group rows -> idxk_r2[g] item s.
Whole items: a request's last block also writes its rows >= P (Hy4's behaviour; pending the GK check); rows_from is
a multiple of 512 (S0 GRANULE), so no block before it is touched. The small regions (decoder windows L20..39,
dspark_win, carry) come from rank 0's per-request buffer (S3) and stay xfer_device's row-wise writes.

This module: the region geometry (REGIONS), the item tables of both sides (for the prepared dlists) and the per-request
(source item, destination item) index pairs a rank sends to a decode replica (``plan``). Pure numpy; CPU-checked by
tests/nixl_p3_plan.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TP, CP, BLOCK, PAGE = 4, 16, 32, 512
D_CP = 4
N_WIN = 20  # encoder layers whose window rows come from WIN_L


@dataclass(frozen=True)
class Region:
    name: str          # source store name (S0)
    rows: int          # rows of one source item (a page's rows on this rank)
    row_bytes: int
    dst: str           # decode resident cache
    layer: int         # index into the decode cache's leading (layer) dimension, -1 none
    replicated: bool   # TP-replicated source: one replica (k % 4 == t) sends


# FP8 KV records (frozen contract v1; golden codec tests/kvfp8_ref.py): DSV41_KV_FP8_PUSH =
# comma list of the pieces pushed in the new records (default none = today's bf16 rows, unchanged):
#   comp: CMP1 / CMP2_g rows of 576 B (512 code bytes + 32 bf16 per-16 scales)       (bf16: 1024 B)
#   idx:  IDX1 / IDX2_g as pre-transposed tiles, one tile a page a rank: IDX1 32 keys = 4224 B, IDX2 16 keys = 2112 B
#         ([128 d][keys] codes, then the keys' fp32 scales); the decode's idxk caches are tile-major, item = tile
#                                                                                      (bf16: 32 / 16 rows of 256 B)
#   win:  WIN_L rows of 528 B (512 code bytes + 16 ue8m0)                              (bf16: 1024 B)
#         (contract v2 drops the WIN_L push: the window ring comes from win_tail for all 40 layers)
# Only the item geometry changes: item indices (blocks / sub-blocks / ring slots) are the same in both formats.
import os as _os

FP8 = frozenset(p.strip() for p in _os.environ.get("DSV41_KV_FP8_PUSH", "").split(",") if p.strip())
# FP8-KV Stage A: DSV41_XFER_FP8=1 on both sides pushes
# comp / idx as FP8 records (contract v1.1) into the decode rank's uint8 staging buffer kv_stage at the absolute byte
# offsets of dsv41gk.kvstage.stage_layout(ctx); the decode converts [R, P) into its bf16 caches at admit. The window /
# dspark / carry pushes are unchanged. Meta KV_FMT = 1 (stage.META); a one-sided switch fails at bootstrap.
XFER_FP8 = _os.environ.get("DSV41_XFER_FP8", "1") == "1"
STAGED = frozenset({"comp", "idx"})  # pieces staged in kv_stage under XFER_FP8
if XFER_FP8:
    FP8 = FP8 | STAGED
KV_FMT = 1 if XFER_FP8 else 0
# contract v2 window: under DSV41_XFER_FP8 the push carries NO WIN_L pages; rank 0 sends
# layers 0..19's last window rows from the final's bf16 win_head (prefill DSV41CP_WINHEAD=1, a small region like
# win_tail) into the decode's win_cache ring, L20..39 from win_tail as today. ~80% fewer pushed store bytes, and the
# push no longer depends on the WIN_L store format (P1: WIN_L in FP8).
# DSV41_XFER_WINHEAD (default = DSV41_XFER_FP8, the behaviour above): 0 under DSV41_XFER_FP8=1 keeps the WIN_L page
# push (bf16 rows, as cp_split8) beside the staged comp / idx records, for a prefill build without P1 / win_head
# (cp_split9 with DSV41CP_KV8=ci and no DSV41CP_WINHEAD). Prefill-side only: the decode's
# window ring gets the same bytes either way.
WINHEAD = _os.environ.get("DSV41_XFER_WINHEAD", "1" if XFER_FP8 else "0") == "1"
# The record geometry, table-driven: a contract amendment (e.g. the idx keys as 2-byte typed key PAIRS) is an edit of
# this table only. Per piece: the item of each of its regions as (rows per item, item bytes) in bf16 and in FP8, and
# for idx (tile-major on the decode) the positions one FP8 item (tile) covers = the divisor of the decode cache's rows.
#   win / comp: FP8 keeps the bf16 item indices (rows of the same sub-blocks), only the row bytes change.
#   idx: one tile a page a rank = TILE_POS[kind] positions of KEY_BYTES each (codes [128 d][keys] + the keys' fp32 scale).
KEY_BYTES = 132                                 # FP8 idx bytes a position (contract v1: 128 code bytes + 4 B fp32 scale)
TILE_POS = {"idx1": 32, "idx2": 16}             # positions an FP8 idx tile covers (IDX1 32 keys, IDX2 16 keys)
TILE_BYTES = {k: n * KEY_BYTES for k, n in TILE_POS.items()}  # override per kind if a tile is not KEY_BYTES x positions
GEOM = {  # kind: (piece, decode cache, bf16 (rows, row bytes), fp8 (rows, row bytes))
    "win":  ("win",  "win_cache", (8, 1024),  (8, 528)),
    "cmp1": ("comp", "comp_r1",   (8, 1024),  (8, 576)),
    "cmp2": ("comp", "comp_r2",   (4, 1024),  (4, 576)),
    "idx1": ("idx",  "idxk_r1",   (32, 256),  (1, TILE_BYTES["idx1"])),
    "idx2": ("idx",  "idxk_r2",   (16, 256),  (1, TILE_BYTES["idx2"])),
}
TILED = {"idx"}  # pieces whose FP8 decode caches are tile-major (item = tile)
REC = {"win": GEOM["win"][3][1], "comp": GEOM["cmp1"][3][1], "idx": KEY_BYTES}  # (v1 names, kept)
IDX1_KEYS, IDX2_KEYS = TILE_POS["idx1"], TILE_POS["idx2"]


def _item(kind, f):
    piece, _, b, q = GEOM[kind]
    return q if piece in f else b


def regions(fp8=None, winl=None):
    """The S0 stores (dsv41cp/layout.store_shapes names) and their decode caches, in bf16 rows or (``fp8`` pieces) the
    FP8 records (GEOM). An FP8 idx region's item is one tile (rows = 1, row_bytes = the tile)."""
    f = FP8 if fp8 is None else frozenset(fp8)
    reg = lambda name, kind, layer, rep: Region(name, *_item(kind, f), GEOM[kind][1], layer, rep)  # noqa: E731
    out = [reg(f"win{L}", "win", L, False) for L in range(N_WIN)] if (not WINHEAD if winl is None else winl) else []
    out += [reg("cmp1", "cmp1", -1, False), reg("idx1", "idx1", -1, True)]
    for g in range(3):
        out += [reg(f"cmp2_{g}", "cmp2", g, False), reg(f"idx2_{g}", "idx2", g, True)]
    return out


def _cache_rows(ctx, f):
    """Rows (FP8 tiled pieces: tiles) of each decode cache's layer."""
    rows = {"win_cache": 136, "comp_r1": ctx, "idxk_r1": ctx, "comp_r2": ctx // 2, "idxk_r2": ctx // 2}
    for kind, (piece, cache, _, _) in GEOM.items():
        if piece in f and piece in TILED:
            rows[cache] //= TILE_POS[kind]
    return rows


REGIONS = regions()


def dst_items(ctx: int, fp8=None) -> dict:
    """{region name: (decode cache, layer, first item, items, item bytes)}: the destination dlist entry of each region
    (items of the region's source item size, counted from the cache's layer start; null rows excluded). In the FP8 idx
    records the decode's idxk caches are tile-major: its 'rows' are tiles (ctx / 32, ctx / 2 / 16)."""
    f = FP8 if fp8 is None else frozenset(fp8)
    rows = _cache_rows(ctx, f)
    out = {}
    for r in regions(f):
        n = rows[r.dst] // r.rows
        out[r.name] = (r.dst, r.layer, 0, n, r.rows * r.row_bytes)
    return out


def layer_stride_rows(cache: str, ctx: int, fp8=None) -> int:
    f = FP8 if fp8 is None else frozenset(fp8)
    rows = _cache_rows(ctx, f)
    return {"win_cache": 136, "comp_r2": ctx // 2 + 1, "idxk_r2": rows["idxk_r2"]}.get(cache, 0)


def plan(prefill_rank: int, pages, P: int, rows_from: int, ctx: int, fp8=None):
    """{region name: (src items, dst items)} (int64 arrays; the same for each of the slot's 4 replicas) prefill rank
    ``prefill_rank`` sends for one request of P positions from rows_from (a multiple of 512), block table ``pages``
    (pool page of page k). Whole items (rows >= P of the last block included), clipped at the decode region's end."""
    c, t = divmod(int(prefill_rank), TP)
    if rows_from % PAGE:
        raise ValueError(f"rows_from {rows_from} is not a multiple of {PAGE}")
    pages = np.asarray(pages, np.int64)
    s0, s1 = rows_from // BLOCK, -(-P // BLOCK)
    s = np.arange(s0 + (c - s0) % CP, s1, CP, dtype=np.int64)  # this CP index's blocks of [rows_from, P)
    k = s // CP
    if len(k) and k.max() >= len(pages):
        raise ValueError(f"{len(pages)} pages for {P} positions")
    src = pages[k]
    key = (k % TP) == t
    nmax = {n: v[3] for n, v in dst_items(ctx, fp8).items()}
    out = {}

    def put(name, sel, dst):
        ok = sel & (dst < nmax[name])
        out[name] = (src[ok], dst[ok])

    # the window ring: the last 128 positions whatever rows_from (the slot's ring holds other positions), from the
    # blocks of [P - 136, P) (the prefix pages are in the block table too)
    w0 = max(0, P - 136) // BLOCK
    sw = np.arange(w0 + (c - w0) % CP, s1, CP, dtype=np.int64)
    pw = sw * BLOCK + 8 * t
    lw = (pw < P) & (pw > P - 136)
    for L in range(N_WIN if "win0" in nmax else 0):  # (no WIN_L regions under WINHEAD)
        ok = lw & ((pw % 136) // 8 < nmax[f"win{L}"])
        out[f"win{L}"] = (pages[sw // CP][ok], ((pw % 136) // 8)[ok])
    p0 = s * BLOCK + 8 * t  # this rank's 8-row sub-block of block s
    put("cmp1", p0 < P, p0 // 8)
    put("idx1", key, s)
    j0 = s * 16 + 4 * t  # this rank's 4-group sub-block
    for g in range(3):
        put(f"cmp2_{g}", j0 < P // 2, j0 // 4)
        put(f"idx2_{g}", key & (s * 16 < P // 2), s)
    return out


# ---- NIXL side ---------------------------------------------------------------------------------------------------
# prefill: dsv41serve.prefill_host_cp: ENGINE (store_regions() -> {name: (tensor, rows_per_page)}, small_regions(key)
# on rank 0), PREFILL_DEVICE[room] = (key, P, rows_from, first_token, block_table), record_done(room).
_SRC = {}
_SMALL_REG = {}  # room -> registration of rank 0's per-request small regions (win_tail, dspark_win, carry_r2)


def release_room(mgr, room):
    """Deregister rank 0's small regions of ``room`` (after every write of the room settled, or failed)."""
    reg = _SMALL_REG.pop(room, None)
    if reg is not None:
        try:
            mgr.agent.deregister_memory(reg)
        except Exception as e:  # noqa: BLE001
            import logging

            logging.getLogger(__name__).warning("DSv4.1 P3: deregistering room %s's small regions: %s", room, e)


def prefill_register(mgr):
    """Register this rank's 26 stores as VRAM, once (the stores are SGLang's pool pages, persistent)."""
    if _SRC:
        return
    from dsv41serve import prefill_host_cp
    from dsv41serve import xfer_device as XD

    dev = XD.check_dev(mgr)
    st = prefill_host_cp.ENGINE.store_regions()
    if WINHEAD:  # fail at the bootstrap, not at the first push (descs: "small regions lack win_head")
        try:
            from dsv41cp import winhead as _wh
            wh_on = bool(_wh.ON)
        except ImportError:
            wh_on = False
        if not wh_on:
            raise RuntimeError("DSv4.1 P3: this prefill pushes the window from win_head (DSV41_XFER_WINHEAD=1, the "
                               "default under DSV41_XFER_FP8=1) but its engine runs without DSV41CP_WINHEAD=1; set "
                               "DSV41CP_WINHEAD=1, or DSV41_XFER_WINHEAD=0 to push the bf16 WIN_L pages")
    for r in REGIONS:
        t, rpp = st[r.name]
        if int(rpp) != r.rows or int(t.shape[1]) * t.element_size() != r.row_bytes:
            raise RuntimeError(f"DSv4.1 P3: store {r.name} is {tuple(t.shape)} {t.dtype} at {rpp} rows a page, the "
                               f"placement expects {r.rows} rows of {r.row_bytes} B")
    regs = [XD.tensor_reg(st[r.name][0], dev) for r in REGIONS]
    _SRC["reg"] = mgr.agent.register_memory(regs, "VRAM")
    _SRC["base"] = {r.name: regs[i][0] for i, r in enumerate(REGIONS)}
    _SRC["dev"] = dev


def _ring_runs(n_valid: int, P: int, ring: int, window: int = 128):
    """[(src row, dst ring row, rows)] of rows i in [0, n) at positions p = i + max(0, P - window) into a p % ring
    ring, split where the ring wraps."""
    p0 = max(0, P - window)
    out, i = [], 0
    while i < n_valid:
        d = (p0 + i) % ring
        n = min(n_valid - i, ring - d)
        out.append((i, d, n))
        i += n
    return out


def piece_of(name: str) -> str:
    return "win" if name.startswith("win") else "comp" if name.startswith("cmp") else "idx"


def staged(name: str, xfer_fp8=None) -> bool:
    return (XFER_FP8 if xfer_fp8 is None else xfer_fp8) and piece_of(name) in STAGED


def stage_check(ctx: int, regs=None, lay=None, stage_bytes=None):
    """The kv_stage layout must agree with this module's FP8 items: item bytes and item counts of every staged region
    (the plan's destination item indices are the stage's items). ``lay`` = the layout the decode rank published in its
    registration frame (kv_stage_layout: {region: [offset, item bytes, items]}, the one its conversion kernel reads;
    the prefill node then needs no dsv41gk); None: dsv41gk.kvstage.stage_layout(ctx) (same node / tests / a decode
    that does not publish it). With ``stage_bytes`` (the decode's kv_stage size) every region must also lie inside it
    and no two may overlap."""
    if lay is None:
        try:
            from dsv41gk import kvstage
        except ImportError as e:
            raise RuntimeError("DSv4.1 P3: the decode's frame has no kv_stage_layout and dsv41gk.kvstage is not "
                               f"importable on this node ({e}): deploy a decode with the frame layout") from e
        lay = kvstage.stage_layout(ctx)
    else:
        lay = {str(k): tuple(int(x) for x in v) for k, v in lay.items()}
    di = dst_items(ctx, FP8 | STAGED)
    bad = [(r.name, lay.get(r.name), di[r.name]) for r in (regs or regions(FP8 | STAGED)) if piece_of(r.name) in STAGED
           and (r.name not in lay or lay[r.name][1] != r.rows * r.row_bytes or lay[r.name][2] != di[r.name][3])]
    if bad:
        raise RuntimeError(f"DSv4.1 P3: kv_stage layout disagrees with the FP8 items: {bad}")
    if stage_bytes is not None:
        spans = sorted((o, o + ib * n, k) for k, (o, ib, n) in lay.items() if k != "_total")
        over = [(a[2], b[2]) for a, b in zip(spans, spans[1:]) if a[1] > b[0]]
        if over or (spans and (spans[0][0] < 0 or spans[-1][1] > int(stage_bytes))):
            raise RuntimeError(f"DSv4.1 P3: kv_stage layout regions overlap {over} or pass the decode's kv_stage of "
                               f"{stage_bytes} B (last region ends at {spans[-1][1] if spans else 0})")
    return lay


_LAY = {}


def dst_base(fr: dict, r, ctx: int, di=None, xfer_fp8=None) -> int:
    """Decode address of item 0 of region ``r`` in replica ``fr``: a resident cache (+ its layer), or under
    DSV41_XFER_FP8 for comp / idx the region's offset in kv_stage."""
    if staged(r.name, xfer_fp8):
        if ctx not in _LAY:  # (every decode rank of one context publishes the same layout: checked at the bootstrap)
            _LAY[ctx] = stage_check(ctx, lay=fr.get("kv_stage_layout"), stage_bytes=fr.get("kv_stage_bytes"))
        return int(fr["kv_stage"]) + _LAY[ctx][r.name][0]
    di = di or dst_items(ctx)
    cache, layer = di[r.name][0], di[r.name][1]
    return int(fr[cache]) + (layer * layer_stride_rows(cache, ctx) * r.row_bytes if layer >= 0 else 0)


def descs(prefill_rank: int, fr: dict, entry, room_small=None):
    """(local descs, remote descs) [N, 3] int64 (addr, bytes, device) of this rank's VRAM writes into decode replica
    ``fr`` for one request entry = (key, P, rows_from, first_token, block_table); room_small = rank 0's
    small_regions(key) (win_tail, dspark_win) or None."""
    from dsv41serve import xfer_device as XD

    _, P, R = entry[:3]
    table = np.asarray(entry[4], np.int64)
    ctx = int(fr.get("rctx", fr["ctx"]))
    pl = plan(prefill_rank, table, int(P), int(R), ctx)
    di = dst_items(ctx)
    loc, rem = [], []
    for r in REGIONS:
        si, dj = pl[r.name]
        if not len(si):
            continue
        ib = r.rows * r.row_bytes
        dbase = dst_base(fr, r, ctx, di)
        loc.append(np.stack([_SRC["base"][r.name] + si * ib, np.full(len(si), ib), np.full(len(si), _SRC["dev"])], 1))
        rem.append(np.stack([dbase + dj * ib, np.full(len(dj), ib), np.full(len(dj), int(fr["dev"]))], 1))
    if room_small is not None:  # rank 0: the decoder windows (L20..39; under WINHEAD L0..19 too) and the DSpark
        # window, row runs; a small region [layers, W, 512] bf16 holds positions max(0, P - W) + i, i < min(P, W)
        row = 512 * 2
        for name, cache, ring, l0, layers in ((("win_head", "win_cache", 136, 0, N_WIN),) if WINHEAD else ()) + (
                ("win_tail", "win_cache", 136, N_WIN, 20), ("dspark_win", "dwin_cache", 128, 0, 3)):
            if name not in room_small:
                raise RuntimeError(f"DSv4.1 P3: rank 0's small regions lack {name} (DSV41_XFER_FP8=1 needs the "
                                   "prefill's DSV41CP_WINHEAD=1)")
            W = int(room_small[name].shape[1])
            n = min(int(P), W)
            src_base = XD.addr(room_small[name])
            for j in range(layers):
                for i, d, m in _ring_runs(n, int(P), ring, W):
                    loc.append(np.array([[src_base + (j * W + i) * row, m * row, _SRC["dev"]]], np.int64))
                    rem.append(np.array([[int(fr[cache]) + ((l0 + j) * 136 + d) * row, m * row, int(fr["dev"])]],
                                        np.int64))
    if not loc:
        return None, None
    return np.concatenate(loc).astype(np.int64), np.concatenate(rem).astype(np.int64)


def push_room(mgr, peer_name, fr: dict, room, entry, slot: int):
    """This rank's part of ``room`` to decode peer ``fr``: the VRAM writes (one transfer, posted: its handle), and
    on rank 0 to decode rank 0 the host record (carry_r2, then meta; synchronous). Returns (bytes, handle or None)."""
    from dsv41serve import prefill_host_cp
    from dsv41serve import stage as ST
    from dsv41serve import xfer_device as XD

    rank = int(mgr.kv_args.engine_rank)
    small = prefill_host_cp.ENGINE.small_regions(entry[0]) if rank == 0 else None
    if rank == 0 and small is None:
        raise RuntimeError(f"DSv4.1 P3: room {room}: rank 0 has no small regions for key {entry[0]!r}")
    if small is not None and room not in _SMALL_REG:  # per-request device buffers: registered for this room only
        _SMALL_REG[room] = mgr.agent.register_memory(
            [XD.tensor_reg(small[n], _SRC["dev"]) for n in (("win_head",) if WINHEAD else ()) + ("win_tail", "dspark_win",
                                                                                              "carry_r2")], "VRAM")
    nb, handle = 0, None
    _dump_push(rank, fr, room, entry, slot, small)
    if int(fr["slot"]) == slot:
        loc, rem = descs(rank, fr, entry, small)
        if loc is not None:
            h = mgr.agent.initialize_xfer("WRITE", mgr.agent.get_xfer_descs(loc, "VRAM"),
                                          mgr.agent.get_xfer_descs(rem, "VRAM"), peer_name)
            if not h:
                raise RuntimeError(f"DSv4.1 P3: NIXL refused the cache writes of room {room}")
            if mgr.agent.transfer(h) == "ERR":
                raise RuntimeError(f"DSv4.1 P3: NIXL could not post the cache writes of room {room}")
            handle = h
            nb += int(loc[:, 1].sum())
    if rank == 0 and int(fr["rank"]) == 0:  # host record: carry_r2, then meta (dstage record `slot`)
        lay, _ = ST.layout()
        base = int(fr["base"]) + slot * int(fr["rec"])
        c = small["carry_r2"]
        cb = int(c.numel() * c.element_size())
        XD._xfer(mgr, peer_name, [(XD.addr(c), cb, _SRC["dev"])], "VRAM", [(base + lay["carry_r2"][0], cb, 0)], "DRAM",
                 f"carry of room {room}")
        m = XD._meta_buf(mgr)
        M = ST.META
        m[:] = 0
        XD._META["seq"] = XD._META.get("seq", 0) + 1
        m[M["MAGIC"]], m[M["ROOM"]], m[M["P"]], m[M["ROWS_FROM"]] = ST.MAGIC, int(room), int(entry[1]), int(entry[2])
        m[M["FIRST_TOKEN"]] = int(entry[3])
        m[M["KV_FMT"]] = KV_FMT
        m[M["SEQ"]] = m[M["SEQ_END"]] = XD._META["seq"]
        XD._xfer(mgr, peer_name, [(int(m.ctypes.data), 128, 0)], "DRAM", [(base + lay["meta"][0], 128, 0)], "DRAM",
                 f"meta of room {room}")
        nb += cb + 128
    return nb, handle


_DUMPED = set()


def _dump_push(rank, fr, room, entry, slot, small):
    """DSV41CP_DUMP_PUSH=<dir> (diagnostic; the pushed-rows oracle): for the first
    DSV41CP_DUMP_PUSH_N (8) rooms, each prefill rank saves what it pushes: per region (src items, dst items, the
    source item rows) of plan(), plus rank 0's small regions. File room<room>_slot<slot>_pr<rank>_P<P>_R<R>.pt.
    Compared with the decode's DSV41_DUMP_SLOT caches by tests/push_oracle.py (bitwise, positions [0, P))."""
    import os
    d = os.environ.get("DSV41CP_DUMP_PUSH", "")
    if not d or room in _DUMPED or len(_DUMPED) >= int(os.environ.get("DSV41CP_DUMP_PUSH_N", "8")):
        return
    _DUMPED.add(room)
    import torch
    from dsv41serve import prefill_host_cp
    _, P, R = entry[0], int(entry[1]), int(entry[2])
    bt = entry[4]
    ctx = int(fr.get("rctx", fr.get("ctx", 1048576)))
    regs = prefill_host_cp.ENGINE.store_regions()
    out = {"P": P, "R": R, "slot": slot, "rank": rank, "regions": {}}
    for name, (src, dst) in plan(rank, bt, P, R, ctx).items():
        t, rpp = regs[name]
        rows = t.view(-1, rpp, t.shape[-1])[torch.as_tensor(src, dtype=torch.long)].cpu() if len(src) else None
        out["regions"][name] = (src, dst, rows)
    if small is not None:
        out["small"] = {k: v.cpu() for k, v in small.items()}
    os.makedirs(d, exist_ok=True)
    torch.save(out, os.path.join(d, f"room{room}_slot{slot}_pr{rank}_P{P}_R{R}.pt"))
