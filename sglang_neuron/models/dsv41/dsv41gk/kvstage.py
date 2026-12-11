"""kvstage.py: the decode staging buffer kv_stage of FP8-KV Stage A (contract v1.1 records).
Pure Python (the prefill imports it too: no torch / neuron). One kv_stage (uint8) on each decode rank = one slot
(slot = rank // 4; the slot's 4 ranks each hold a full replica). Regions at ABSOLUTE positions, so a push of rows
[R, P) lands where the admit's conversion reads it; regions 4 KiB aligned.

stage_layout(ctx) -> {xfer_p3 region name: (byte offset of item 0, item bytes, items)}:
  cmp1      comp_r1 rows in 8-row items (8 x 576 B)            items ctx / 8
  cmp2_g    comp_r2[g] rows in 4-row items (4 x 576 B)          items ctx / 2 / 4
  idx1      idxk_r1 pair tiles of 32 keys (4224 B)              items ctx / 32
  idx2_g    idxk_r2[g] pair tiles of 16 keys (2112 B)           items ctx / 2 / 16
plus "_total": (total bytes, 0, 0)."""

COMP_ROW = 576  # 512 e4m3fn code bytes (e2m1-grid values) + 32 bf16 per-16 scales
KB1, KB2 = 32, 16  # keys a tile: IDX1, IDX2 (contract v1.1)


def stage_layout(ctx: int) -> dict:
    out, off = {}, 0

    def put(name, item_bytes, items):
        nonlocal off
        out[name] = (off, item_bytes, items)
        off += -(-item_bytes * items // 4096) * 4096

    put("cmp1", 8 * COMP_ROW, ctx // 8)
    for g in range(3):
        put(f"cmp2_{g}", 4 * COMP_ROW, ctx // 2 // 4)
    put("idx1", 132 * KB1, ctx // KB1)
    for g in range(3):
        put(f"idx2_{g}", 132 * KB2, ctx // 2 // KB2)
    out["_total"] = (off, 0, 0)
    return out
