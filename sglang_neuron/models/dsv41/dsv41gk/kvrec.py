"""Host codec of the FP8 KV records (contract v1); bitwise the golden codec
tests/kvfp8_ref.py (the round trip is checked there). Index keys: per KB-key block, [128 d][KB keys] e4m3 codes
pre-transposed, then the KB fp32 row scales 2^ceil(log2(rowmax / 224)) (zero rows: rowmax 1)."""
import ml_dtypes
import os

import numpy as np
import torch

E4 = ml_dtypes.float8_e4m3
HI = 224.0


def _np64(t):
    if torch.is_tensor(t):
        return t.float().numpy().astype(np.float64)
    return np.asarray(t, np.float64)


def idx_encode(keys):
    """[N, 128] -> codes [N, 128] e4m3 (numpy, ml_dtypes view), scales [N] fp32. Raises if not exact (the writer
    counter: must be 0). Vectorized in torch (|code| <= 224 < 256: e4m3fn and IEEE e4m3 share the bits)."""
    x = torch.as_tensor(keys).float()
    m = x.abs().amax(-1)
    ck = os.environ.get("DSV41_KV_FP8_IDX_CONST", "")
    if ck:  # v1.2 candidate: one scale 2^k for every key (raises below when a row is not exact under it)
        sc = torch.full_like(m, 2.0 ** int(ck))
    else:
        sc = torch.exp2(torch.ceil(torch.log2(torch.where(m > 0, m, torch.ones_like(m)) / HI)))
    q = x / sc[:, None]
    c = q.to(torch.float8_e4m3fn)
    bad = int((c.float() != q).any(-1).sum())
    if bad:
        raise ValueError(f"FP8 index-key record: {bad} rows not exact under the per-row rule")
    return c.view(torch.uint8).numpy().view(E4), sc.numpy().astype(np.float32)


def idx_blocks(keys, kb):
    """[n kb, 128] keys -> uint8 [n, 132 kb] record blocks."""
    c, s = idx_encode(keys)
    nb = c.shape[0] // kb
    codes = c.view(np.uint8).reshape(nb, kb, 128).transpose(0, 2, 1).reshape(nb, 128 * kb)
    return np.ascontiguousarray(np.concatenate([codes, s.reshape(nb, kb).view(np.uint8).reshape(nb, 4 * kb)], 1))


def idx_unblocks(rec):
    """uint8 [NB, 132 kb] -> fp32 keys [NB kb, 128]."""
    nb, kb = rec.shape[0], rec.shape[1] // 132
    codes = np.ascontiguousarray(rec[:, :128 * kb].reshape(nb, 128, kb).transpose(0, 2, 1)).reshape(nb * kb, 128)
    sc = np.ascontiguousarray(rec[:, 128 * kb:]).view(np.float32).reshape(nb * kb, 1)
    return codes.view(E4).astype(np.float32) * sc


def idx_pair_untiles(rec):
    """uint8 [NB, 132 kb] contract-v1.1 pair tiles -> fp32 keys [NB kb, 128]."""
    nb, kb = rec.shape[0], rec.shape[1] // 132
    codes = np.ascontiguousarray(rec[:, :128 * kb].reshape(nb, kb // 2, 128, 2).transpose(0, 1, 3, 2)).reshape(nb * kb, 128)
    sc = np.ascontiguousarray(rec[:, 128 * kb:]).view(np.float32).reshape(nb * kb, 1)
    return codes.view(E4).astype(np.float32) * sc


def idx_put(cache, keys, lo, kb):
    """Write bf16 keys [n, 128] at key rows [lo, lo + n) of the device record cache [NB, 132 kb] (host copy path):
    whole blocks encoded on the host; the (at most 2) partial boundary blocks read back, patched and rewritten."""
    keys = torch.as_tensor(keys)
    n = keys.shape[0]
    if n == 0:
        return
    hi = lo + n
    b0, b1 = lo // kb, -(-hi // kb)
    full = np.zeros(((b1 - b0) * kb, 128), np.float32)
    head = lo - b0 * kb
    tail = b1 * kb - hi
    pair = cache.dtype == torch.bfloat16  # contract v1.1 pair tiles in a 2-byte-typed cache
    unb = idx_pair_untiles if pair else idx_unblocks
    rd = (lambda t: t.cpu().view(torch.uint8).numpy()) if pair else (lambda t: t.cpu().numpy())
    if head or tail:  # the existing keys of the boundary blocks
        if head:
            full[:kb] = unb(rd(cache[b0:b0 + 1]))
        if tail:
            full[-kb:] = unb(rd(cache[b1 - 1:b1]))
    full[head:head + n] = keys.float().numpy()
    if pair:
        cache[b0:b1].copy_(torch.from_numpy(idx_pair_tiles(torch.from_numpy(full).to(torch.bfloat16), kb)).view(torch.bfloat16))
    else:
        cache[b0:b1].copy_(torch.from_numpy(idx_blocks(full, kb)))


def _chunked(fn):
    """Apply a row-wise quantizer in 16K-row chunks (the grid search would otherwise hold [rows, D, 8] fp32: at 1M x
    512 rows that is 16 GB a call, and 64 ranks at once exhausted the host)."""
    def w(x, *a, **k):
        t = torch.as_tensor(x)
        if t.numel() <= (1 << 23):
            return fn(t, *a, **k)
        flat = t.reshape(-1, t.shape[-1])
        out = torch.empty(flat.shape, dtype=torch.bfloat16)
        for i in range(0, flat.shape[0], 16384):
            out[i:i + 16384] = fn(flat[i:i + 16384], *a, **k)
        return out.reshape(t.shape)
    w.__doc__ = fn.__doc__
    return w


@_chunked
def fq_mxfp4(x, block=32):
    """The reference fp4_act_quant(x, block, ue8m0) on the host (synthetic test rows on the checkpoint's index-key
    grid): s = 2^ceil(log2(max(amax, 6 2^-126) / 6)) per block, e2m1 RNE of x / s, times s. bf16 in -> bf16 out."""
    t = torch.as_tensor(x).float()
    sh = t.shape
    b = t.reshape(-1, sh[-1] // block, block)
    am = b.abs().amax(-1, keepdim=True).clamp_min(6.0 * 2.0 ** -126)
    sc = torch.exp2(torch.ceil(torch.log2(am / 6.0)))
    r = _e2m1_rne((b / sc).clamp(-6.0, 6.0))
    return (r * sc).reshape(sh).to(torch.bfloat16)


# ---------------- Stage A: FP8 records pushed into a decode staging buffer, converted at admit ----------------
COMP_REC = 576  # 512 e4m3fn code bytes (e2m1-grid values) + 32 bf16 per-16 scales
IDX_KB = {"r1": 32, "r2": 16}  # keys a tile (contract v1.1: IDX1 32, IDX2 16)


def stage_layout(ctx: int) -> dict:
    """The decode staging buffer kv_stage (uint8, one per slot rank; xfer_p3 and the decode share this): region ->
    (byte offset, items, item bytes, item = row or tile). Rows / tiles at ABSOLUTE positions (row p of comp_r1 at
    offset + p COMP_REC), so the push of [R, P) lands where its conversion reads it."""
    out, off = {}, 0

    def put(name, items, nbytes):
        nonlocal off
        out[name] = (off, items, nbytes)
        off += -(-items * nbytes // 4096) * 4096  # 4 KiB aligned regions

    put("comp_r1", ctx, COMP_REC)
    for j in range(3):
        put(f"comp_r2_{j}", ctx // 2, COMP_REC)
    put("idxk_r1", ctx // IDX_KB["r1"], 132 * IDX_KB["r1"])
    for j in range(3):
        put(f"idxk_r2_{j}", (ctx // 2) // IDX_KB["r2"], 132 * IDX_KB["r2"])
    out["_total"] = (off, 0, 0)
    return out


def comp_records(rows):
    """bf16 [n, 512] (NVFP4 fake-quant) -> uint8 [n, 576] (contract v1: e4m3fn codes of the e2m1 value, bf16 per-16
    scales). Raises when not exact. Vectorized in torch."""
    x = torch.as_tensor(rows).float()
    n = x.shape[0]
    xb = x.reshape(n, 32, 16)
    am = xb.abs().amax(-1, keepdim=True).clamp_min(6.0 * 2.0 ** -9)
    sc = (am / 6.0).to(torch.float8_e4m3fn).float()
    r = xb / sc
    c = r.to(torch.float8_e4m3fn)
    sb = sc[..., 0].to(torch.bfloat16)
    bad = int(((c.float() * sb.float()[..., None]) != xb).any(-1).any(-1).sum())
    if bad:
        raise ValueError(f"FP8 comp record: {bad} rows not exact")
    return np.ascontiguousarray(np.concatenate([c.reshape(n, 512).view(torch.uint8).numpy(),
                                                sb.contiguous().view(torch.uint8).numpy().reshape(n, 64)], 1))


def idx_pair_tiles(keys, kb):
    """bf16 [n kb, 128] -> uint8 [n, 132 kb] contract-v1.1 tiles: codes [kb/2 pairs][128 d][2], then kb fp32 scales."""
    c, s = idx_encode(keys)
    nb = c.shape[0] // kb
    codes = c.view(np.uint8).reshape(nb, kb // 2, 2, 128).transpose(0, 1, 3, 2).reshape(nb, 128 * kb)
    return np.ascontiguousarray(np.concatenate([codes, s.reshape(nb, kb).view(np.uint8).reshape(nb, 4 * kb)], 1))


def _e2m1_rne(v):
    """RNE onto {0, .5, 1, 1.5, 2, 3, 4, 6} (|v| <= 6), vectorized: steps .5 below 2, 1 on [2, 4), 2 on [4, 6];
    torch.round is round-half-to-even, which is the e2m1 tie rule at every boundary (1.75 -> 2, 3.5 -> 4, 5 -> 4)."""
    a = v.abs()
    r = torch.where(a < 2.0, torch.round(a * 2.0) * 0.5, torch.where(a < 4.0, torch.round(a), torch.round(a * 0.5) * 2.0))
    return r * torch.sign(v)


@_chunked
def fq_nvfp4(x, block=16):
    """The reference fp4_act_quant(x, 16, scale_dtype=e4m3fn) on the host (synthetic compressed-KV test rows):
    s = e4m3fn(max(amax, 6 2^-9) / 6), e2m1 RNE of x / s, times s. bf16 in -> bf16 out."""
    t = torch.as_tensor(x).float()
    sh = t.shape
    b = t.reshape(-1, sh[-1] // block, block)
    am = b.abs().amax(-1, keepdim=True).clamp_min(6.0 * 2.0 ** -9)
    s = (am / 6.0).to(torch.float8_e4m3fn).float()
    r = _e2m1_rne((b / s).clamp(-6.0, 6.0))
    return (r * s).reshape(sh).to(torch.bfloat16)
