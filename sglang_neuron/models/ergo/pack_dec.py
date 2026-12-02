# SPDX-License-Identifier: Apache-2.0
"""Re-pack an Ergo pack (pack_model.py: routed experts EP16 x TP8) into the P/D decode node's expert-TP layout
(decode/moe_tp.py): every expert split over all 128 ranks, so each rank streams 1/128 of every touched expert.

    python -m sglang_neuron.models.ergo.pack_dec --src <pack> --dst <decode pack> [--layers 1-63]

Per layer ``L<ii>/`` the five routed-expert arrays are replaced (same names, new shapes; rank q = 8 d + j):

  up_w [128, 256, 128, 16, 32] uint32   rank q's up columns of expert e (global id): column c = 4 t + s is the
                                        intermediate index t * 512 + 4 q + s (x4 word p, contraction tile k as in
                                        pack.pack_consecutive), so after a world all_gather of h rank q's columns are
                                        partition q of every K-major MX tile of the down projection's contraction
  up_s [128, 256, 16, 16, 32] uint8     their MX scales (row s = partition group 8 s .. 8 s + 7)
  dn_w [128, 256, 128, 8, 64] uint32    rank (d, j)'s down columns: hidden index j * 1024 + 64 d + c (a device
                                        all_to_all + head all_gather of the [B, 64] outputs give the own-row layout)
  dn_s [128, 256, 16, 8, 64] uint8
  esc  [128, 256, 64] fp32              the expert output-norm scale of those hidden columns

The values are the source pack's bytes (a permutation: the MX groups run along the contraction axis, so a column
subset keeps its scales); ``gid`` becomes [128, 1, 16] zeros (unused). Every other file is hard-linked from the source.
A ``layout.json`` at the root marks the pack ({"moe": "tp"}).

``--blob`` (from an expert-TP pack, ``--src <decode pack>``) writes the slot-blob layout instead: a slot's up and
down weights are one contiguous run a partition, and its up and down scales one run a row, so the decode MoE fetches a
touched expert with two run-time-offset DMAs instead of four (at small batches the fetch is bound by DMA issue):

  up_w [128, 256, 128, 1024] uint32  partition p of expert e: [0:512] = up_w[e, p] (k 16, c 32) flattened,
                                     [512:1024] = dn_w[e, p] (k 8, c 64) flattened
  up_s [128, 256, 16, 1024] uint8    row r: [0:512] = up_s[e, r], [512:1024] = dn_s[e, r] (same flattening)
  dn_w [128, 1, 1, 8, 64] uint32, dn_s [128, 1, 1, 8, 64] uint8: zero placeholders (shapes only)

Same bytes, so the same values (``layout.json`` {"moe": "tp", "blob": 1}); esc, gid and every other file hard-linked.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

E, NDEV, NPOS, N = 256, 16, 8, 128
EXPERT_KEYS = ("up_w", "up_s", "dn_w", "dn_s", "esc", "gid")


def _expert_index(gid: np.ndarray):
    """(device, local slot) of every global expert id, from the source pack's gid [128, 1, 16]."""
    dev_of = np.full(E, -1, np.int64)
    li_of = np.full(E, -1, np.int64)
    for dv in range(NDEV):
        for li in range(16):
            e = int(gid[NPOS * dv, 0, li])
            dev_of[e], li_of[e] = dv, li
    assert (dev_of >= 0).all(), "the source pack's gid is not a permutation of the 256 experts"
    return dev_of, li_of


def _par_copy(out: np.ndarray, view: np.ndarray, workers: int) -> None:
    """out[q] = view[q] for every rank q, over a thread pool (numpy copies release the GIL)."""
    def one(q):
        out[q] = view[q]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(out.shape[0])))


def tp_view(k: str, a: np.ndarray, dev_of, li_of):
    """Source array ``a`` of key k -> (view in the new order, new shape): indexed [q, ...] (up) or [d, j, ...]."""
    if k == "up_w":     # [r = (dv, t), li, p, k, n = (q, s)] -> [q, e, p, k, (t, s)]
        v = a.reshape(NDEV, NPOS, 16, 128, 16, N, 4)[dev_of, :, li_of]            # [e, t, p, k, q, s]
        return v.transpose(4, 0, 2, 3, 1, 5), (N, E, 128, 16, 32)
    if k == "up_s":
        v = a.reshape(NDEV, NPOS, 16, 16, 16, N, 4)[dev_of, :, li_of]             # [e, t, row, k, q, s]
        return v.transpose(4, 0, 2, 3, 1, 5), (N, E, 16, 16, 32)
    if k == "dn_w":     # [r = (dv, j), li, p, k, n = (d, c)] -> [q = (d, j), e, p, k, c]
        v = a.reshape(NDEV, NPOS, 16, 128, 8, NDEV, 64)[dev_of, :, li_of]         # [e, j, p, k, d, c]
        return v.transpose(4, 1, 0, 2, 3, 5), (N, E, 128, 8, 64)
    if k == "dn_s":
        v = a.reshape(NDEV, NPOS, 16, 16, 8, NDEV, 64)[dev_of, :, li_of]          # [e, j, row, k, d, c]
        return v.transpose(4, 1, 0, 2, 3, 5), (N, E, 16, 8, 64)
    if k == "esc":
        v = a.reshape(NDEV, NPOS, 16, NDEV, 64)[dev_of, :, li_of]                 # [e, j, d, c]
        return v.transpose(2, 1, 0, 3), (N, E, 64)
    raise KeyError(k)


def spot_check(src: dict, dst: dict, dev_of, li_of, n: int = 2000, seed: int = 0) -> None:
    """Random elements of the new arrays against their source by the documented index maps."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        q, e = int(rng.integers(N)), int(rng.integers(E))
        d, j = q // NPOS, q % NPOS
        dv, li = dev_of[e], li_of[e]
        p, t, s = int(rng.integers(128)), int(rng.integers(8)), int(rng.integers(4))
        k16, k8, row, c = int(rng.integers(16)), int(rng.integers(8)), int(rng.integers(16)), int(rng.integers(64))
        assert dst["up_w"][q, e, p, k16, 4 * t + s] == src["up_w"][NPOS * dv + t, li, p, k16, 4 * q + s]
        assert dst["up_s"][q, e, row, k16, 4 * t + s] == src["up_s"][NPOS * dv + t, li, row, k16, 4 * q + s]
        assert dst["dn_w"][q, e, p, k8, c] == src["dn_w"][NPOS * dv + j, li, p, k8, 64 * d + c]
        assert dst["dn_s"][q, e, row, k8, c] == src["dn_s"][NPOS * dv + j, li, row, k8, 64 * d + c]
        assert dst["esc"][q, e, c] == src["esc"][NPOS * dv + j, li, 64 * d + c]


def repack_layer(src: Path, dst: Path, workers: int = 32) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.suffix == ".npy" and f.stem not in EXPERT_KEYS and not (dst / f.name).exists():
            os.link(f, dst / f.name)
    if not (src / "up_w.npy").exists():         # the dense layer: nothing routed
        return
    gid = np.load(src / "gid.npy")
    dev_of, li_of = _expert_index(gid)
    s_mm = {k: np.load(src / f"{k}.npy", mmap_mode="r") for k in ("up_w", "up_s", "dn_w", "dn_s", "esc")}
    out = {}
    for k in ("up_w", "up_s", "dn_w", "dn_s", "esc"):
        a = np.empty(s_mm[k].shape, s_mm[k].dtype)        # the whole source array in RAM (8 GB for up_w / dn_w)
        _par_copy(a, s_mm[k], workers)
        view, shape = tp_view(k, a, dev_of, li_of)         # [q, ...] (the fancy index already copied: [e, ...])
        tmp = dst / f"{k}.npy.tmp"
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=a.dtype, shape=shape)
        _par_copy(mm, _Rows(view, shape), workers)
        mm.flush()
        del mm, view
        os.replace(tmp, dst / f"{k}.npy")
        out[k] = np.load(dst / f"{k}.npy", mmap_mode="r")
        del a
    np.save(dst / "gid.npy", np.zeros((N, 1, 16), np.float32))
    spot_check(s_mm, out, dev_of, li_of)


BLOB_SHAPES = {"up_w": ((E, 128, 1024), np.uint32), "up_s": ((E, 16, 1024), np.uint8),
               "dn_w": ((1, 1, 8, 64), np.uint32), "dn_s": ((1, 1, 8, 64), np.uint8)}


def blob_of(up: np.ndarray, dn: np.ndarray) -> np.ndarray:
    """One rank's slot blob [E, rows, 1024]: up [E, rows, 16, 32] and dn [E, rows, 8, 64] flattened side by side."""
    e, r = up.shape[:2]
    return np.concatenate([up.reshape(e, r, -1), dn.reshape(e, r, -1)], axis=2)


def blob_layer(src: Path, dst: Path, workers: int = 32) -> None:
    """An expert-TP layer (pack_dec.py layout) -> the slot-blob layout (module docstring), rank by rank."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.suffix == ".npy" and f.stem not in ("up_w", "up_s", "dn_w", "dn_s") and not (dst / f.name).exists():
            os.link(f, dst / f.name)
    if not (src / "up_w.npy").exists():
        return
    s_mm = {k: np.load(src / f"{k}.npy", mmap_mode="r") for k in ("up_w", "up_s", "dn_w", "dn_s")}
    n = s_mm["up_w"].shape[0]
    for k, dk in (("up_w", "dn_w"), ("up_s", "dn_s")):
        tmp = dst / f"{k}.npy.tmp"
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=s_mm[k].dtype, shape=(n, *BLOB_SHAPES[k][0]))

        def one(q, k=k, dk=dk, mm=mm):
            mm[q] = blob_of(np.asarray(s_mm[k][q]), np.asarray(s_mm[dk][q]))
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, range(n)))
        mm.flush()
        del mm
        os.replace(tmp, dst / f"{k}.npy")
    for k in ("dn_w", "dn_s"):
        np.save(dst / f"{k}.npy", np.zeros((n, *BLOB_SHAPES[k][0]), BLOB_SHAPES[k][1]))
    out = {k: np.load(dst / f"{k}.npy", mmap_mode="r") for k in ("up_w", "up_s")}
    rng = np.random.default_rng(0)
    for _ in range(64):
        q, e = int(rng.integers(n)), int(rng.integers(E))
        assert (out["up_w"][q, e, :, :512] == s_mm["up_w"][q, e].reshape(128, 512)).all()
        assert (out["up_w"][q, e, :, 512:] == s_mm["dn_w"][q, e].reshape(128, 512)).all()
        assert (out["up_s"][q, e, :, :512] == s_mm["up_s"][q, e].reshape(16, 512)).all()
        assert (out["up_s"][q, e, :, 512:] == s_mm["dn_s"][q, e].reshape(16, 512)).all()


class _Rows:
    """view[q] as a contiguous [shape[1:]] block on access (the transposed view is not contiguous)."""

    def __init__(self, view, shape):
        self.view, self.shape = view, shape

    def __getitem__(self, q):
        v = self.view[q // NPOS, q % NPOS] if self.view.shape[0] == NDEV else self.view[q]  # (d, j) leads
        return np.ascontiguousarray(v).reshape(self.shape[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="a prefill pack (pack_model.py)")
    ap.add_argument("--dst", required=True, help="the decode pack to write")
    ap.add_argument("--layers", default="0-63")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--blob", action="store_true", help="--src is an expert-TP pack: write the slot-blob layout")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    if a.blob and json.loads((src / "layout.json").read_text()).get("moe") != "tp":
        raise SystemExit(f"--blob converts an expert-TP pack; {src}/layout.json is not one")
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("head", "emb"):
        if (src / sub).is_dir():
            (dst / sub).mkdir(exist_ok=True)
            for f in (src / sub).iterdir():
                if not (dst / sub / f.name).exists():
                    os.link(f, dst / sub / f.name)
    for f in ("placement.json",):
        if (src / f).exists() and not (dst / f).exists():
            os.link(src / f, dst / f)
    (dst / "layout.json").write_text(json.dumps({"moe": "tp", "src": str(src), **({"blob": 1} if a.blob else {})}))
    lo, hi = (int(x) for x in a.layers.split("-"))
    for layer in range(lo, hi + 1):
        t0 = time.time()
        (blob_layer if a.blob else repack_layer)(src / f"L{layer:02d}", dst / f"L{layer:02d}", a.workers)
        print(f"layer {layer} repacked in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
