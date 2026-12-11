"""store_attn_fp8.py: DSV41_ATTN_FP8 store variant: this rank-position's attention projections
w1 / wq_b / wo_a / wo_b as e4m3 (NeuronCore float8_e4m3, max 240) codes with one power-of-two scale per OUTPUT
column (the last axis of the k-major [layers, 2 programs, 128, K/128, N] layout), from the bf16 store (which is the
checkpoint's 32x32-block FP8 dequantized exactly). A column's block exponents fit in e4m3's range except for tiny
values below the column's subnormal floor, which flush to 0 (counted). The kernel computes x @ codes on the PE (fp8
moving, bf16 stationary) and multiplies by the column scale (a power of two: exact) at the PSUM evacuation, i.e. the
same value as today wherever no weight was flushed.
usage: python -m dsv41gk.store_attn_fp8 [--store <dir>, default $DSV41_STORE]   -> <store>/attn_fp8/q{0..3}/{n}.npy, {n}_s.npy"""
import argparse, json, os
import numpy as np
import ml_dtypes

from dsv41gk import paths as _paths

NAMES = ("w1", "wq_b", "wo_a", "wo_b")
E4 = ml_dtypes.float8_e4m3  # IEEE-style e4m3: max 240, subnormals down to 2^-9 (the PE's float8_e4m3)


def convert(w_bf16: np.ndarray):
    """bf16 [..., N] -> (codes uint8 [..., N], scale fp32 [lead..., N] over the k axes, stats)."""
    w = w_bf16.astype(np.float32)
    lead = w.shape[:2]  # [layers, programs]
    amax = np.abs(w).max(axis=(2, 3))  # [L, 2, N]: over the 128 x K/128 contraction
    s = np.exp2(np.ceil(np.log2(np.maximum(amax, 1e-30) / 240.0))).astype(np.float32)
    s[amax == 0] = 1.0
    q = (w / s[:, :, None, None, :]).astype(E4)
    back = q.astype(np.float32) * s[:, :, None, None, :]
    nz = w != 0
    flushed = int(((back == 0) & nz).sum())
    exact = int((back == w).sum())
    return q.view(np.uint8), s, dict(n=int(w.size), exact=exact, flushed=flushed,
                                      rel_fro=float(np.linalg.norm((back - w).ravel()) / max(1e-30, np.linalg.norm(w.ravel()))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=None)
    a = ap.parse_args()
    a.store = a.store or _paths.store()
    man = json.load(open(f"{a.store}/attn/manifest.json"))
    out_man, stats = {}, {}
    for q in range(4):
        d = f"{a.store}/attn_fp8/q{q}"
        os.makedirs(d, exist_ok=True)
        for n in NAMES:
            src = np.load(f"{a.store}/attn/q{q}/{n}.npy", mmap_mode="r")
            assert man[f"q{q}/{n}"]["dtype"] == "bf16", n
            wb = np.asarray(src).view(ml_dtypes.bfloat16)
            codes, s, st = convert(wb)
            np.save(f"{d}/{n}.npy", codes)
            np.save(f"{d}/{n}_s.npy", s)
            out_man[f"q{q}/{n}"] = {"dtype": "fp8_e4m3", "shape": list(codes.shape)}
            out_man[f"q{q}/{n}_s"] = {"dtype": "f32", "shape": list(s.shape)}
            stats[f"q{q}/{n}"] = st
            print(f"q{q} {n}: {st}", flush=True)
    json.dump(out_man, open(f"{a.store}/attn_fp8/manifest.json", "w"), indent=1)
    json.dump(stats, open(f"{a.store}/attn_fp8/stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
