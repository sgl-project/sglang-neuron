"""store_moe.py: per-rank MoE weight arrays of one DeepSeek-V4.1-Flash layer, in the layout dsv41gk/moe.py expects.

EP64: rank r owns routed experts 6r .. 6r+5 (E = 384). Per rank, per layer (numpy, ``.npy`` files):

  gamma                         [1, H]          bf16   ffn_norm.weight
  router_weights                [H, E]          bf16   ffn.gate.weight^T (the checkpoint's bf16, unchanged)
  router_bias                   [1, E]          fp32   ffn.gate.bias (noaux selection bias)
  routed_gate_up_weights        [6, H, 2, I]    uint8  trn2 E4M3 bytes (max 240); [:, :, 0] = w1 (gate), 1 = w3 (up)
  routed_gate_up_weights_scale  [6, 2, I]       fp32   one power-of-two scale per output column
  routed_down_weights           [6, I, H]       uint8  w2^T
  routed_down_weights_scale     [6, H]          fp32
  shared_gate_up_weights        [1, H, 2, Ip]   uint8  this rank's TP slice of the shared expert, zero-padded to Ip
  shared_gate_up_weights_scale  [1, 2, Ip]      fp32
  shared_down_weights           [1, Ip, H]      uint8
  shared_down_weights_scale     [1, H]          fp32

Routed experts (FP4 e2m1, 2 values a byte low nibble first, ue8m0 scale per 1x32 along the contraction) convert
LOSSLESSLY to row-FP8: output row o gets the scale 2^(max_k s[o, k] - 5); every value code * 2^(s - max_s + 5) is
then a 1-mantissa-bit number of magnitude <= 6 * 32 = 192 <= 240, exactly representable in trn2 E4M3 (down to its
subnormals). ``fp4_to_rowfp8`` asserts exactness per tensor (no silent fallback: it raises).

Shared expert (FP8 e4m3fn with ue8m0 32x32 block scales): requantized to row-FP8 with a power-of-two row scale
2^ceil(log2(amax / 240)) (pure exponent shifts; only values underflowing E4M3's subnormals round). Measured
relative weight error ~4e-7 (layers 3 / 20, ana/shared_rowfp8.py), vs 2.5e-2 for the amax/240 scale.
Shared layout: TP over ``shared_tp`` ranks (rank r holds I-slice r % shared_tp), padded to ``shared_ipad``.

CLI: python -m dsv41gk.store_moe <out_dir> <layer> [<layer> ...] [--shared tp:ipad ...] [--workers N]
writes <out_dir>/L<layer>/rank<r>/<name>.npy (+ shared_tp<tp>p<ipad>_<name>.npy for each shared layout).
"""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import ml_dtypes
import numpy as np

from dsv41gk import paths as _paths

MODEL = _paths.model_dir()
H, E, I, TOPK, RANKS = 5120, 384, 2304, 6, 64
E_L = E // RANKS
E4 = ml_dtypes.float8_e4m3  # trn2 (legacy) E4M3, max 240
BF16 = ml_dtypes.bfloat16
FP8_MAX = 240.0
_FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)

_WM = None


def _weight_map(model=MODEL):
    global _WM
    if _WM is None:
        _WM = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    return _WM


def get(name: str, model=MODEL):
    """One checkpoint tensor as torch (safetensors mmap)."""
    from safetensors import safe_open

    with safe_open(os.path.join(model, _weight_map(model)[name]), "pt") as f:
        return f.get_tensor(name)


def _e8m0_exp(s) -> np.ndarray:
    """ue8m0 scale tensor (torch float8_e8m0fnu) -> int32 exponents (value = 2^e)."""
    import torch

    return s.view(torch.uint8).numpy().astype(np.int32) - 127


def fp4_codes(w) -> np.ndarray:
    """int8 [out, in/2] packed e2m1 (low nibble first) -> fp32 code values [out, in]."""
    u = w.numpy().view(np.uint8)
    out = np.empty((u.shape[0], u.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = _FP4[u & 15]
    out[:, 1::2] = _FP4[u >> 4]
    return out


def fp4_dequant(w, s) -> np.ndarray:
    """Exact fp32 value of an FP4 weight [out, in]."""
    return np.ldexp(fp4_codes(w), np.repeat(_e8m0_exp(s), 32, axis=1))


def fp4_to_rowfp8(w, s, name: str = "") -> tuple[np.ndarray, np.ndarray]:
    """FP4 [out, in/2] + ue8m0 [out, in/32] -> (E4M3 bytes [out, in] uint8, fp32 row scales [out]), exactly.

    Raises if any value is not reproduced exactly (q.astype(f32) * scale == the FP4 value, bit for bit)."""
    codes = fp4_codes(w)
    ex = _e8m0_exp(s)  # [out, in/32]
    m = ex.max(axis=1, keepdims=True)  # [out, 1]
    shift = np.repeat(ex - m + 5, 32, axis=1)  # value / 2^(m-5) = code * 2^shift
    v = np.ldexp(codes, shift)
    q = v.astype(E4)
    back = q.astype(np.float32)
    bad = int(np.count_nonzero(back != v))
    if bad or np.abs(v).max() > FP8_MAX:
        raise ValueError(f"{name}: FP4 -> row-FP8 not exact ({bad} values differ, max {np.abs(v).max()}, "
                         f"min shift {shift.min()}); an explicit fallback is required")
    scale = np.ldexp(np.ones(m.shape[0], dtype=np.float32), (m[:, 0] - 5))
    return q.view(np.uint8), scale.astype(np.float32)


def fp8_block_dequant(w, s) -> np.ndarray:
    """e4m3fn [out, in] with ue8m0 32x32 block scales -> exact fp32 [out, in]."""
    import torch

    x = w.to(torch.float32).numpy()
    ex = np.repeat(np.repeat(_e8m0_exp(s), 32, axis=0), 32, axis=1)[: x.shape[0], : x.shape[1]]
    return np.ldexp(x, ex)


def rowfp8_pow2(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """fp32 [out, in] -> (E4M3 bytes, power-of-two fp32 row scales [out], relative Frobenius error)."""
    amax = np.abs(W).max(axis=1)
    e = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-38) / FP8_MAX)), 0).astype(np.int32)
    scale = np.ldexp(np.ones_like(amax, dtype=np.float32), e)
    q = np.clip(W / scale[:, None], -FP8_MAX, FP8_MAX).astype(E4)
    err = float(np.linalg.norm(q.astype(np.float32) * scale[:, None] - W) / max(np.linalg.norm(W), 1e-30))
    return q.view(np.uint8), scale.astype(np.float32), err


# ---- per-rank arrays ---------------------------------------------------------------------------------------


def router_arrays(L: int) -> dict:
    import torch

    p = f"layers.{L}.ffn."
    return {
        "gamma": get(f"layers.{L}.ffn_norm.weight").to(torch.float32).numpy().astype(BF16).reshape(1, H),
        "router_weights": np.ascontiguousarray(get(p + "gate.weight").to(torch.float32).numpy().T).astype(BF16),
        "router_bias": get(p + "gate.bias").to(torch.float32).numpy().reshape(1, E).astype(np.float32),
    }


def routed_arrays(L: int, rank: int) -> dict:
    gu = np.empty((E_L, H, 2, I), dtype=np.uint8)
    gus = np.empty((E_L, 2, I), dtype=np.float32)
    dn = np.empty((E_L, I, H), dtype=np.uint8)
    dns = np.empty((E_L, H), dtype=np.float32)
    for j in range(E_L):
        e = rank * E_L + j
        p = f"layers.{L}.ffn.experts.{e}."
        for k, wn in enumerate(("w1", "w3")):
            q, s = fp4_to_rowfp8(get(p + wn + ".weight"), get(p + wn + ".scale"), p + wn)  # [I, H]
            gu[j, :, k, :] = q.T
            gus[j, k] = s
        q, s = fp4_to_rowfp8(get(p + "w2.weight"), get(p + "w2.scale"), p + "w2")  # [H, I]
        dn[j] = q.T
        dns[j] = s
    return {"routed_gate_up_weights": gu, "routed_gate_up_weights_scale": gus,
            "routed_down_weights": dn, "routed_down_weights_scale": dns}


def shared_dequant(L: int) -> dict:
    p = f"layers.{L}.ffn.shared_experts."
    return {wn: fp8_block_dequant(get(p + wn + ".weight"), get(p + wn + ".scale")) for wn in ("w1", "w2", "w3")}


def shared_arrays(L: int, rank: int, tp: int, ipad: int, deq: dict | None = None) -> tuple[dict, list]:
    """This rank's TP slice (rank % tp) of the shared expert, zero-padded to ipad columns. Returns (arrays, errs)."""
    deq = deq or shared_dequant(L)
    width = I // tp
    assert I % tp == 0 and width <= ipad, (tp, ipad)
    sl = slice((rank % tp) * width, (rank % tp + 1) * width)
    gu = np.zeros((1, H, 2, ipad), dtype=np.uint8)
    gus = np.ones((1, 2, ipad), dtype=np.float32)
    errs = []
    for k, wn in enumerate(("w1", "w3")):
        q, s, err = rowfp8_pow2(deq[wn][sl])  # [width, H]
        gu[0, :, k, :width] = q.T
        gus[0, k, :width] = s
        errs.append(err)
    dn = np.zeros((1, ipad, H), dtype=np.uint8)
    q, s, err = rowfp8_pow2(deq["w2"][:, sl])  # [H, width]
    dn[0, :width] = q.T
    errs.append(err)
    return ({"shared_gate_up_weights": gu, "shared_gate_up_weights_scale": gus,
             "shared_down_weights": dn, "shared_down_weights_scale": s.reshape(1, H)}, errs)


def rank_arrays(L: int, rank: int, shared_tp: int = 64, shared_ipad: int = 128) -> dict:
    """Every MoE kernel weight of one rank and layer (in-memory; the test harness reads the .npy store)."""
    out = router_arrays(L)
    out.update(routed_arrays(L, rank))
    out.update(shared_arrays(L, rank, shared_tp, shared_ipad)[0])
    return out


def shared_tag(tp: int, ipad: int) -> str:
    return f"shared_tp{tp}p{ipad}_"


def load_rank(store: str, L: int, rank: int, shared_tp: int, shared_ipad: int, mmap=True) -> dict:
    d = Path(store) / f"L{L}" / f"rank{rank:02d}"
    mode = "r" if mmap else None
    out = {}
    for n in ("gamma", "router_weights", "router_bias", "routed_gate_up_weights", "routed_gate_up_weights_scale",
              "routed_down_weights", "routed_down_weights_scale"):
        out[n] = np.load(d / f"{n}.npy", mmap_mode=mode)
    tag = shared_tag(shared_tp, shared_ipad)
    for n in ("shared_gate_up_weights", "shared_gate_up_weights_scale", "shared_down_weights",
              "shared_down_weights_scale"):
        out[n] = np.load(d / f"{tag}{n}.npy", mmap_mode=mode)
    # bf16 arrays round-trip through .npy as raw 2-byte void: view them back
    for n in ("gamma", "router_weights"):
        if out[n].dtype != BF16:
            out[n] = out[n].view(BF16)
    return out


# ---- CLI ----------------------------------------------------------------------------------------------------


def _save(d: Path, name: str, a: np.ndarray):
    tmp = d / f".{name}.tmp.npy"
    np.save(tmp, a)
    os.replace(tmp, d / f"{name}.npy")


def _build_rank(job):
    out_dir, L, rank, shared = job
    d = Path(out_dir) / f"L{L}" / f"rank{rank:02d}"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "routed_down_weights_scale.npy").exists():
        for n, a in {**router_arrays(L), **routed_arrays(L, rank)}.items():
            _save(d, n, a)
    deq = shared_dequant(L)
    errs = {}
    for tp, ipad in shared:
        arrs, e = shared_arrays(L, rank, tp, ipad, deq)
        for n, a in arrs.items():
            _save(d, shared_tag(tp, ipad) + n, a)
        errs[f"{tp}:{ipad}"] = e
    return L, rank, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("layers", type=int, nargs="+")
    ap.add_argument("--shared", nargs="+", default=["64:128"], help="shared layouts tp:ipad")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    shared = [tuple(int(x) for x in s.split(":")) for s in a.shared]
    jobs = [(a.out_dir, L, r, shared) for L in a.layers for r in range(RANKS)]
    worst = {}
    with Pool(a.workers) as p:
        for L, r, errs in p.imap_unordered(_build_rank, jobs):
            for k, e in errs.items():
                worst[(L, k)] = max(worst.get((L, k), 0.0), *e)
            print(f"done L{L} rank{r:02d} (routed FP4->row-FP8 exact)", flush=True)
    for (L, k), e in sorted(worst.items()):
        print(f"L{L} shared {k}: max per-slice relative weight error {e:.3e}", flush=True)
    meta = {"H": H, "E": E, "I": I, "top_k": TOPK, "ranks": RANKS, "layers": a.layers, "shared": a.shared,
            "routed": "fp4->rowfp8 exact (scale 2^(max_s-5))", "shared_fmt": "rowfp8 pow2 row scale"}
    Path(a.out_dir, "store_moe.json").write_text(json.dumps(meta, indent=1))
    print("STORE_DONE", flush=True)


if __name__ == "__main__":
    main()
