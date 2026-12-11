"""kvfp8_ref.py: CPU reference of the trn2 FP8 KV records and a bitwise round-trip check on real
GK caches. Every DSv4.1 cache row is already the checkpoint's fake-quant output (hf/inference/model.py):
  window KV   act_quant(kv, 32, ue8m0)                -> MXFP8: e4m3fn x 2^e per 32 dims
  compressed  fp4_act_quant(latent, 16, e4m3 scale)    -> NVFP4: e2m1 x e4m3fn scale per 16 dims
  index keys  fp4_act_quant(k, 32, ue8m0)              -> MXFP4: e2m1 x 2^e per 32 dims
so a record that stores those codes is LOSSLESS against today's bf16 caches. trn2's FP8_E4M3 is the IEEE-style e4m3
(max 240, ml_dtypes.float8_e4m3), not e4m3fn (max 448), so the codes are stored with a scale that keeps them <= 240.
Records (bytes a row):
  idx   [128 fp8 codes | fp32 row scale 2^k]                  132 B (bf16 256): one pow2 scale a ROW (exact on 100 % of
        real rows: the 4 block exponents of a row are close), so a consumer can use the codes directly as a matmul
        operand and apply the scale per key AFTER the contraction (pow2: commutes with every fp32 rounding)
  comp  [512 fp8 codes of the e2m1 grid value | 32 bf16 scales]  576 B (bf16 1024): per-16 scales (e4m3fn values,
        exact in bf16); consumers dequantize (codes x scale -> bf16 is exact)
  win   [512 e4m3fn code bytes | 16 ue8m0 exponents]          528 B (bf16 1024): the reference's own MXFP8 bytes
        (FROZEN CONTRACT v1: codes are e4m3fn bit patterns everywhere; trn2 e4m3 shares them
        for |v| < 256, so comp / idx codes are castable as they are)
usage: python kvfp8_ref.py [dump.pt ...]   (DSV41_DUMP_SLOT dumps; default: prefill/runs/gkdump/*.pt)"""
import glob, os, sys

import ml_dtypes
import numpy as np
import torch

E4 = ml_dtypes.float8_e4m3
HI = 224.0  # code magnitude target (<= 240 = trn2 e4m3 max), any value in [128, 240) works for pow2 scales


def _f64(t):
    return (t.float().numpy() if torch.is_tensor(t) else np.asarray(t, np.float32)).astype(np.float64)


def _pow2_scale(amax):
    a = np.where(amax > 0, amax, 1.0)
    return 2.0 ** np.ceil(np.log2(a / HI))


def enc_idx(x):
    """[N, 128] -> codes [N, 128] e4m3, scale [N, 1] fp32 (2^k)."""
    x = _f64(x)
    s = _pow2_scale(np.abs(x).max(-1, keepdims=True))
    return (x / s).astype(np.float32).astype(E4), s.astype(np.float32)


def dec_idx(c, s):
    return c.astype(np.float32) * s


def enc_comp(x):
    """[N, 512] -> codes [N, 512] e4m3 (e2m1 grid values r), scales [N, 32] bf16 (the e4m3fn block scale)."""
    x = _f64(x)
    xb = x.reshape(x.shape[0], 32, 16)
    amax = np.abs(xb).max(-1, keepdims=True)
    # the block scale is the one the checkpoint's quantizer chose: s = e4m3fn(max(amax, 6 * 2^-9) / 6) gives
    # r = x / s on the e2m1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}
    s = np.maximum(amax, 6.0 * 2.0 ** -9) / 6.0
    s = s.astype(np.float32).astype(ml_dtypes.float8_e4m3fn).astype(np.float64)
    r = xb / s
    return r.reshape(x.shape).astype(np.float32).astype(E4), s[..., 0].astype(np.float32).astype(ml_dtypes.bfloat16)


def dec_comp(c, s):
    return (c.astype(np.float32).reshape(c.shape[0], 32, 16) * s.astype(np.float32)[..., None]).reshape(c.shape)


def enc_win(x):
    """FROZEN CONTRACT v1: [N, 512] -> codes [N, 512] uint8 (e4m3fn bit patterns of x / 2^e),
    exponents [N, 16] uint8 (ue8m0: e + 127), e = ceil(log2(max(amax, 1e-4) / 448)) per 32 dims (the reference's
    act_quant scale rule)."""
    x = _f64(x)
    xb = x.reshape(x.shape[0], 16, 32)
    amax = np.maximum(np.abs(xb).max(-1, keepdims=True), 1e-4)
    e = np.ceil(np.log2(amax / 448.0))
    c = (xb / 2.0 ** e).astype(np.float32).astype(ml_dtypes.float8_e4m3fn)
    return c.reshape(x.shape).view(np.uint8), (e[..., 0] + 127).astype(np.uint8)


def dec_win(c, ex):
    v = c.view(ml_dtypes.float8_e4m3fn).astype(np.float32).reshape(c.shape[0], 16, 32)
    return (v * (2.0 ** (ex.astype(np.float32) - 127.0))[..., None]).reshape(c.shape)


def win_record(x):
    """[N, 512] -> uint8 [N, 528] (512 codes + 16 exponents)."""
    c, ex = enc_win(x)
    return np.ascontiguousarray(np.concatenate([c, ex], 1))


def comp_record(x):
    """[N, 512] -> uint8 [N, 576] (512 code bytes: the e2m1-grid values, e4m3fn = trn2 e4m3 for |v| <= 6; then 32
    bf16 per-16 scales)."""
    c, s = enc_comp(x)
    return np.ascontiguousarray(np.concatenate([c.view(np.uint8), s.view(np.uint8).reshape(c.shape[0], 64)], 1))


def count_nonexact(name, x):
    """The writer-side counter (contract v1): rows of x (bf16 [N, D]) that do not round-trip bitwise through the
    record. Gate: 0."""
    enc, dec = KINDS[name]
    c, s = enc(x)
    y = torch.from_numpy(np.asarray(dec(c, s), np.float32)).to(torch.bfloat16)
    return int((y.view(torch.int16) != x.to(torch.bfloat16).reshape(y.shape).view(torch.int16)).any(-1).sum())


KINDS = {"idxk_r1": (enc_idx, dec_idx), "idxk_r2": (enc_idx, dec_idx), "comp_r1": (enc_comp, dec_comp),
         "comp_r2": (enc_comp, dec_comp), "win": (enc_win, dec_win)}


def roundtrip(name, t):
    t = t.reshape(-1, t.shape[-1])
    enc, dec = KINDS[name]
    c, s = enc(t)
    y = dec(c, s)
    ref = t.float().numpy()
    bad = int((torch.from_numpy(y.astype(np.float32)).to(torch.bfloat16).view(torch.int16)
               != t.to(torch.bfloat16).view(torch.int16)).any(-1).sum())
    exact_f32 = bool((y.astype(np.float32) == ref).all())
    return t.shape[0], bad, exact_f32


if __name__ == "__main__":
    if not sys.argv[1:] and not os.environ.get("DSV41_TESTDATA"):
        raise SystemExit("pass slot dump files, or set DSV41_TESTDATA (its gkdump/ directory is read)")
    fs = sys.argv[1:] or sorted(glob.glob(os.path.join(os.environ["DSV41_TESTDATA"], "gkdump", "slot*_r*_*_P*.pt")))
    allok = True
    for f in fs:
        d = torch.load(f)
        P = int(d["P"])
        print(f"== {f.split('/')[-1]} P {P}")
        for n in KINDS:
            t = d[n]
            if n.endswith("_r2"):
                t = t[:, :P // 2]
            elif n.endswith("_r1"):
                t = t[:P]
            rows, bad, ex = roundtrip(n, t)
            allok &= bad == 0
            print(f"  {n:8s} rows {rows:7d}  rows not bitwise equal after encode/decode: {bad}  (fp32-exact {ex})")
    print("ROUNDTRIP_BITWISE_OK" if allok else "ROUNDTRIP_MISMATCH")


def idx_records(keys, kb=32, const_k=None, pair=False):
    """bf16 index keys [N, 128] (N % 32 == 0) -> the GK's FP8 index-key cache, uint8 [N / 32, 4224]: per 32-key
    block the e4m3 codes pre-transposed [128 d][32 keys], then the 32 fp32 row scales (dsv41gk.indexer IDXK_FP8)."""
    if const_k is None:
        c, s = enc_idx(keys)
    else:  # one scale 2^const_k for every key (candidate contract amendment)
        x = _f64(keys)
        s = np.full((x.shape[0], 1), 2.0 ** const_k, np.float32)
        c = (x / s).astype(np.float32).astype(E4)
        assert (c.astype(np.float64) * s == x).all(), "const scale not exact for these keys"
    n = c.shape[0]
    assert n % kb == 0, n
    nb = n // kb
    if pair:  # [kb / 2 pairs][128 d][2] (DSV41_KV_FP8_PAIR)
        codes = c.view(np.uint8).reshape(nb, kb // 2, 2, 128).transpose(0, 1, 3, 2).reshape(nb, 128 * kb)
    else:
        codes = c.view(np.uint8).reshape(nb, kb, 128).transpose(0, 2, 1).reshape(nb, 128 * kb)
    sc = s.astype(np.float32).reshape(nb, kb).view(np.uint8).reshape(nb, 4 * kb)
    return np.ascontiguousarray(np.concatenate([codes, sc], 1))


def idx_from_records(rec):
    """Inverse of idx_records: uint8 [NB, 4224] -> fp32 keys [NB * 32, 128]."""
    nb = rec.shape[0]
    kb = rec.shape[1] // 132
    codes = rec[:, :128 * kb].reshape(nb, 128, kb).transpose(0, 2, 1).reshape(nb * kb, 128).copy().view(E4)
    sc = rec[:, 128 * kb:].copy().view(np.float32).reshape(nb * kb, 1)
    return dec_idx(codes, sc)


SCONST = 2.0 ** -5  # the const-ready writer rule: every index key at S = 2^-5 when exact under it


def enc_idx_const(x):
    """The const-ready index-key WRITER rule (a valid v1.1 record): row scale S = 2^-5 when the row is exact under S
    (|code| <= 240 and code x S == key), otherwise the row's own v1.1 scale. Returns (codes, scales [N, 1], n_own)."""
    xf = _f64(x)
    c, s = enc_idx(x)  # the per-row rule
    cc = (xf / SCONST).astype(np.float32).astype(E4)
    ok = (np.abs(xf / SCONST) <= 240.0).all(-1) & (cc.astype(np.float64) * SCONST == xf).all(-1)
    c = np.where(ok[:, None], cc, c)
    s = np.where(ok[:, None], np.float32(SCONST), s).astype(np.float32)
    return c, s, int((~ok).sum())
