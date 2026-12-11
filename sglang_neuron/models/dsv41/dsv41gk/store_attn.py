"""store_attn.py: the non-MoE weight store of the DeepSeek-V4.1 GK (attention, mHC, engram projection, head).

Layout (numpy .npy; bf16 stored as uint16 bit patterns, see manifest.json):
  <store>/common/   tensors every rank shares
      attn_norm [40, H] f32, q_norm [40, 1280] f32, kv_norm [40, 512] f32, comp_norm [4, 512] f32,
      idx_wk_t [4, 512, 128] bf16, idx_k_norm [4, 128] f32, idx_wq_b [8, 128, 10, 4096] bf16,
      hc_attn_fn / hc_ffn_fn [40, 24, 4H] f32, hc_attn_aff / hc_ffn_aff [40, 2, 24] f32, eng_qkw [2, 4, H] f32,
      norm_w [1, H] f32
  <store>/q<q>/     the two lanes (2q, 2q+1) of rank-in-chip q (q = rank % 4): identical for every chip
      w1 [40, 2, 128, 40, 224] bf16, w2_r2 [3, 2, 128, 40, 132], w2_r1 [1, 2, 128, 40, 68], w2_ix [4, 2, 128, 40, 4],
      wq_b [40, 2, 128, 10, 4096] bf16, sinks [40, 2, 8] f32, wo_a [40, 2, 128, 32, 1024] bf16,
      wo_b [40, 2, 128, 8, 5120] bf16, eng_wkv [2, 2, 128, 48, 3200] bf16
  <store>/head/rank<r>.npy   lm_head^T shard [H, 2020] bf16 (vocab-parallel over 64 ranks)

Dense FP8 (e4m3fn, ue8m0 32x32 blocks) weights are dequantized to bf16 exactly (an FP8 value times a power of two).
K-major layouts put contraction index k = c * 128 + p at [p, c].

CLI: python -m dsv41gk.store_attn <store> [--workers 8]
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dsv41gk import paths as _paths

MODEL = _paths.model_dir()
H, LANES, NL = 5120, 8, 40
KV_SOURCES_R2 = (2, 8, 14)
OWNERS = (2, 8, 14, 20)
INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
INDEX_ONLY = (24, 28, 32, 36)
ENGRAM = (1, 14)
VOCAB = 129280
V_S = VOCAB // 64

_wm = None


def _wmap():
    global _wm
    if _wm is None:
        _wm = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    return _wm


def get(n):
    from safetensors import safe_open
    with safe_open(f"{MODEL}/{_wmap()[n]}", "pt") as f:
        return f.get_tensor(n)


def deq(n):
    w, s = get(n + ".weight").float(), get(n + ".scale").float()
    return w * s.repeat_interleave(32, 0)[: w.size(0)].repeat_interleave(32, 1)[:, : w.size(1)]


def kmajor(wt: torch.Tensor) -> torch.Tensor:
    """W^T [K, N] -> [128, K/128, N] (k = c * 128 + p)."""
    return wt.reshape(wt.size(0) // 128, 128, -1).permute(1, 0, 2).contiguous()


def lane_pack(cols, l):
    return kmajor(torch.cat([wt[:, l * w:(l + 1) * w] for wt, w in cols], 1))


def bf16(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


def f32(t: torch.Tensor) -> np.ndarray:
    return t.float().contiguous().numpy()


def save(d: Path, name: str, arr: np.ndarray, kind: str, manifest: dict):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{name}.npy", arr)
    manifest[f"{d.name}/{name}"] = {"dtype": kind, "shape": list(arr.shape)}


def layer_lane_tensors(L: int):
    """All 8 lanes' tensors of one layer: dict name -> list of 8 torch tensors (fp32)."""
    pre = f"layers.{L}.attn."
    qw, kw = 1280 // LANES, 512 // LANES
    Wqa, Wkv = deq(pre + "wq_a"), deq(pre + "wkv")
    out = {"w1": [lane_pack([(Wqa.t(), qw), (Wkv.t(), kw)], l) for l in range(LANES)]}
    c2 = []
    if L in OWNERS:
        c2.append((get(pre + "compressor.wkv.weight").float().t(), kw))
        if L in KV_SOURCES_R2:
            c2.append((get(pre + "compressor.wgate.weight").float().t(), kw))
    if L in INDEX_SOURCES:
        c2.append((get(pre + "indexer.weights_proj.weight").float().t(), 32 // LANES))
    if c2:
        out["w2"] = [lane_pack(c2, l) for l in range(LANES)]
    Wqb = deq(pre + "wq_b")
    out["wq_b"] = [kmajor(Wqb[l * 4096:(l + 1) * 4096].t()) for l in range(LANES)]
    sink = get(pre + "attn_sink").float()
    out["sinks"] = [sink[8 * l:8 * l + 8] for l in range(LANES)]
    w, s = get(pre + "wo_a.weight").float(), get(pre + "wo_a.scale").float()
    woa = (w.unflatten(0, (-1, 32)).unflatten(-1, (-1, 32)) * s[:, None, :, None]).flatten(2, 3).flatten(0, 1)
    out["wo_a"] = [kmajor(woa[l * 1024:(l + 1) * 1024].t()) for l in range(LANES)]
    Wob = deq(pre + "wo_b")
    out["wo_b"] = [kmajor(Wob[:, l * 1024:(l + 1) * 1024].t()) for l in range(LANES)]
    return out


def build_layer(args):
    """Worker: write one layer's per-q slices into <store>/tmp/L<L>/q<q>/<name>.npy."""
    store, L = args
    torch.set_num_threads(8)
    t = layer_lane_tensors(L)
    for q in range(4):
        d = Path(store) / "tmp" / f"L{L}" / f"q{q}"
        d.mkdir(parents=True, exist_ok=True)
        for name, lanes in t.items():
            pair = torch.stack([lanes[2 * q], lanes[2 * q + 1]])
            np.save(d / f"{name}.npy", f32(pair) if name == "sinks" else bf16(pair))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    store = Path(a.store)
    store.mkdir(parents=True, exist_ok=True)
    manifest = {}
    torch.set_num_threads(32)
    # ---- per-layer lane slices, in parallel
    with ProcessPoolExecutor(a.workers) as ex:
        for L in ex.map(build_layer, [(str(store), L) for L in range(NL)]):
            print("layer", L, "done", flush=True)
    for q in range(4):
        d = store / f"q{q}"
        for name in ("w1", "wq_b", "sinks", "wo_a", "wo_b"):
            arr = np.stack([np.load(store / "tmp" / f"L{L}" / f"q{q}" / f"{name}.npy") for L in range(NL)])
            save(d, name, arr, "f32" if name == "sinks" else "bf16", manifest)
        for name, layers in (("w2_r2", KV_SOURCES_R2), ("w2_r1", (20,)), ("w2_ix", INDEX_ONLY)):
            arr = np.stack([np.load(store / "tmp" / f"L{L}" / f"q{q}" / "w2.npy") for L in layers])
            save(d, name, arr, "bf16", manifest)
        print("q", q, "done", flush=True)
    # ---- engram projection, lane-split over 3200 columns
    for q in range(4):
        per = []
        for L in ENGRAM:
            W = deq(f"layers.{L}.engram.wkv")  # [25600, 6144]
            per.append(torch.stack([kmajor(W[l * 3200:(l + 1) * 3200].t()) for l in (2 * q, 2 * q + 1)]))
        save(store / f"q{q}", "eng_wkv", bf16(torch.stack(per)), "bf16", manifest)
    # ---- common
    c = store / "common"
    save(c, "attn_norm", f32(torch.stack([get(f"layers.{L}.attn_norm.weight") for L in range(NL)])), "f32", manifest)
    save(c, "q_norm", f32(torch.stack([get(f"layers.{L}.attn.q_norm.weight") for L in range(NL)])), "f32", manifest)
    save(c, "kv_norm", f32(torch.stack([get(f"layers.{L}.attn.kv_norm.weight") for L in range(NL)])), "f32", manifest)
    save(c, "comp_norm", f32(torch.stack([get(f"layers.{L}.attn.compressor.norm.weight") for L in OWNERS])), "f32",
         manifest)
    save(c, "idx_wk_t", bf16(torch.stack([get(f"layers.{L}.attn.indexer.wk.weight").t() for L in OWNERS])), "bf16",
         manifest)
    save(c, "idx_k_norm", f32(torch.stack([get(f"layers.{L}.attn.indexer.k_norm.weight") for L in OWNERS])), "f32",
         manifest)
    save(c, "idx_wq_b", bf16(torch.stack([kmajor(deq(f"layers.{L}.attn.indexer.wq_b").t()) for L in INDEX_SOURCES])),
         "bf16", manifest)
    for sub in ("attn", "ffn"):
        save(c, f"hc_{sub}_fn", f32(torch.stack([get(f"layers.{L}.hc_{sub}_fn") for L in range(NL)])), "f32", manifest)
        affs = []
        for L in range(NL):
            sc, base = get(f"layers.{L}.hc_{sub}_scale").float(), get(f"layers.{L}.hc_{sub}_base").float()
            affs.append(torch.stack([torch.cat([sc[0].repeat(4), sc[1].repeat(4), sc[2].repeat(16)]), base]))
        save(c, f"hc_{sub}_aff", f32(torch.stack(affs)), "f32", manifest)
    save(c, "eng_qkw", f32(torch.stack([get(f"layers.{L}.engram.q_weight").float() * get(f"layers.{L}.engram.k_weight").float()
                                        for L in ENGRAM])), "f32", manifest)
    save(c, "norm_w", f32(get("norm.weight").view(1, H)), "f32", manifest)
    # ---- head shards
    head = get("head.weight")  # [V, H] bf16
    hd = store / "head"
    for r in range(64):
        save(hd, f"rank{r}", bf16(head[r * V_S:(r + 1) * V_S].t()), "bf16", manifest)
    json.dump(manifest, open(store / "manifest.json", "w"), indent=0)
    os.system(f"rm -rf {store / 'tmp'}")
    print("STORE_ATTN_DONE", store, flush=True)


if __name__ == "__main__":
    main()


def layer_lane_tensors_prefix(pre: str):
    """Window-only attention lanes (w1, wq_b, sinks, wo_a, wo_b) of the attention module at checkpoint prefix ``pre``
    (e.g. 'mtp.0.attn.')."""
    qw, kw = 1280 // LANES, 512 // LANES
    Wqa, Wkv = deq(pre + "wq_a"), deq(pre + "wkv")
    out = {"w1": [lane_pack([(Wqa.t(), qw), (Wkv.t(), kw)], l) for l in range(LANES)]}
    Wqb = deq(pre + "wq_b")
    out["wq_b"] = [kmajor(Wqb[l * 4096:(l + 1) * 4096].t()) for l in range(LANES)]
    sink = get(pre + "attn_sink").float()
    out["sinks"] = [sink[8 * l:8 * l + 8] for l in range(LANES)]
    w, s = get(pre + "wo_a.weight").float(), get(pre + "wo_a.scale").float()
    woa = (w.unflatten(0, (-1, 32)).unflatten(-1, (-1, 32)) * s[:, None, :, None]).flatten(2, 3).flatten(0, 1)
    out["wo_a"] = [kmajor(woa[l * 1024:(l + 1) * 1024].t()) for l in range(LANES)]
    Wob = deq(pre + "wo_b")
    out["wo_b"] = [kmajor(Wob[:, l * 1024:(l + 1) * 1024].t()) for l in range(LANES)]
    return out
