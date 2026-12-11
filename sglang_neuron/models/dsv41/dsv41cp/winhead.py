"""FP8 KV contract v2: the final hands off the window KV rows of layers 0-19 at positions P-136 .. P-1 (the decode
ring's L0-19 rows) as a small region "win_head" [20, 136, 512] bf16 (rank 0), read from this call's stores by one small
program after the encoder (each position lives on one (CP, TP) rank: <= 8 of the 136 a rank) + a world all-gather, so the
push no longer reads WIN_L pages (and P1's FP8 WIN_L stays off the decode path). Behind DSV41CP_WINHEAD=1.
Row j = position P - 136 + j (P >= 136); P < 136: rows [0, P) = positions 0 .. P-1, rows >= P zero."""
from __future__ import annotations

import os

import numpy as np
import torch

from dsv41cp import kv8
from dsv41cp import layout as L

ON = os.environ.get("DSV41CP_WINHEAD", "1") == "1"
# build the inputs and their H2D at the start of the final (before the encoder launches). Late, the H2D after
# the tail's launches waits for the device queue to drain (LAUNCHT: ~140 ms host stall, ~45-50 ms a 105K final).
EARLY = os.environ.get("DSV41CP_WINHEAD_EARLY", "1") == "1"
N, K = 136, 8  # rows handed off; rows a rank holds at most (136 consecutive positions touch <= 1 block a CP index)


def positions(P: int) -> np.ndarray:
    return np.arange(P - N, P) if P >= N else np.where(np.arange(N) < P, np.arange(N), -1)


def inputs(rank: int, P: int, table) -> dict:
    """Host: this rank's local store rows (idx [K] i64, pad 0) and the world pick (pick [N] i64, mask [N, 1])."""
    c, t = L.coords(rank)
    pos = positions(P)
    tab = np.asarray(torch.as_tensor(table).reshape(-1).cpu().numpy() if isinstance(table, torch.Tensor) else table,
                     dtype=np.int64)
    idx = np.zeros(K, dtype=np.int64)
    pick = np.zeros(N, dtype=np.int64)
    sub = L.BLOCK // L.TP
    cnt = {}
    for j, p in enumerate(pos):
        if p < 0:
            continue
        cc, tt = (p // L.BLOCK) % L.CP, (p % L.BLOCK) // sub
        r = cc * L.TP + tt
        k = cnt.get(r, 0)
        assert k < K, (P, p, r)
        cnt[r] = k + 1
        pick[j] = r * K + k
        if r == rank:
            idx[k] = max(0, int(tab[p // L.GRANULE])) * L.WIN_SUB + (p % L.BLOCK) - tt * sub
    mask = (pos >= 0).astype(np.float32)[:, None]
    return {"wh_idx": torch.as_tensor(idx), "wh_pick": torch.as_tensor(pick), "wh_mask": torch.as_tensor(mask)}


def program(comm, st, *wins):
    """Graph: [20, 136, 512] bf16 on every rank."""
    rows = torch.stack([kv8.win_get(w.index_select(0, st["wh_idx"])) for w in wins], 1)  # [K, 20, 512]
    g = comm.world_gather(rows.reshape(K, -1), 0) if not comm.single else rows.reshape(K, -1)  # [WORLD K, 20 512]
    out = g.index_select(0, st["wh_pick"]).reshape(N, len(wins), -1) * st["wh_mask"][:, :, None].to(g.dtype)
    return out.transpose(0, 1).contiguous()


def prep(eng, key, table, P: int):
    """Engine hook at the start of a final call (every rank): device copies of this final's inputs."""
    if not ON or not EARLY or eng.stub:
        return
    if not hasattr(eng, "_wh_st"):
        eng._wh_st = {}
    eng._wh_st[key] = (P, {k: v.to(eng.dev) for k, v in inputs(eng.rank, P, table).items()})


def run(eng, key, table, P: int, carry):
    """Engine hook (every rank, the final's carry line): run the program, keep rank 0's result for small_regions.
    Returns carry unchanged."""
    if not ON or eng.stub:
        return carry
    pre = getattr(eng, "_wh_st", {}).pop(key, None)
    st = pre[1] if pre is not None and pre[0] == P else {
        k: v.to(eng.dev) for k, v in inputs(eng.rank, P, table).items()}
    wins = [eng.stores[f"win{i}"] for i in range(20)]
    out = eng.base._run("cp_winhead", lambda st_, *w: program(eng.comm, st_, *w), st, *wins)
    if eng.rank == 0:
        if not hasattr(eng, "_winhead"):
            eng._winhead = {}
        eng._winhead[key] = out
    return carry


def merge(eng, key, small):
    """small_regions hook: add 'win_head' to rank 0's small regions."""
    wh = getattr(eng, "_winhead", {}).get(key)
    if small is not None and wh is not None:
        small["win_head"] = wh
    return small
