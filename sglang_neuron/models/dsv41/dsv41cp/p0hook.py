"""FP8 KV P0 hook (diagnostic; for integration's PD dump runs): save this rank's PREFILL store rows of a request's pages
in the format tests_cp/p0_check.py reads (the same as tests_cp/p0_dump.py). Call on EVERY rank after the request's final
call (before its pages can be reused), e.g. from prefill_host_cp's final path:
    from dsv41cp.p0hook import dump_stores; dump_stores(eng, block_table, P, "/path/p0pd", tag="hc25d_9.1_6")
All pages when the request has <= pages_all of them, else `sample` evenly spaced + the last 4 (~27 MB a rank at 1M)."""
from __future__ import annotations

import os

import numpy as np
import torch

from dsv41cp import layout as L


def dump_stores(eng, block_table, P: int, out: str, tag: str = "", sample: int = 128, pages_all: int = 256) -> str:
    npg = -(-int(P) // L.GRANULE)
    pages = np.asarray(block_table, dtype=np.int64).reshape(-1)[:npg]
    sel = np.arange(npg) if npg <= pages_all else np.unique(np.concatenate(
        [np.linspace(0, npg - 5, sample).astype(np.int64), np.arange(npg - 4, npg)]))
    pg = torch.as_tensor(pages[sel])
    rec = {"P": int(P), "rank": int(eng.rank), "tag": tag, "page_idx": torch.as_tensor(sel), "rpp": {}}
    for name, t in eng.stores.items():
        rpp = t.shape[0] // eng.pages
        rows = (pg[:, None] * rpp + torch.arange(rpp)[None]).reshape(-1)
        rec[name] = t.index_select(0, rows.to(t.device)).cpu().clone()
        rec["rpp"][name] = rpp
    os.makedirs(out, exist_ok=True)
    f = f"{out}/r{int(eng.rank):02d}_P{int(P)}.pt" if not tag else f"{out}/{tag}/r{int(eng.rank):02d}_P{int(P)}.pt"
    os.makedirs(os.path.dirname(f), exist_ok=True)
    torch.save(rec, f)
    return f
