"""FP8 KV records of the prefill stores (FROZEN CONTRACT v1), pure integer bit ops (no fp8
dtype on the device; exact by construction). Golden codec: tools/dsv41/tests/kvfp8_ref.py.

win (WIN_L): 528 B a row = 512 e4m3fn code bytes (x / 2^e, the reference's MXFP8 codes) + 16 ue8m0 bytes (e + 127),
  e = ceil(log2(max(amax, 1e-4) / 448)) per 32 dims (dsv41pf.quant.act_quant_fq's rule). The input is the act_quant_fq
  output (already on the grid), so encode -> decode is the identity; win_bad counts the 32-dim blocks where it is not
  (the writer-side counter; gate 0)."""
from __future__ import annotations

import torch

WIN_W, WIN_B = 512, 32
WIN_REC = WIN_W + WIN_W // WIN_B  # 528


def _bits16(x):
    return x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def _bf16(b):
    b = b & 0xFFFF
    return torch.where(b >= 0x8000, b - 0x10000, b).to(torch.int16).view(torch.bfloat16)


def _block_exp(x):
    """[N, 512] bf16 -> e [N, 16] int32: ceil(log2(max(amax, 1e-4) / 448)) per 32 dims (from the exponent bits)."""
    a = x.float().abs().unflatten(-1, (-1, WIN_B)).amax(-1).clamp_min(1e-4)
    hi, lo = _hi_lo(a)
    Ea = ((hi >> 7) & 0xFF) - 127
    le = ((hi & 0x7F) < 0x60) | (((hi & 0x7F) == 0x60) & (lo == 0))  # mantissa <= 1.75
    return torch.where(le, Ea - 8, Ea - 7)


def win_encode(x):
    """bf16 [N, 512] (on the MXFP8 grid) -> (uint8 [N, 528] records, bad int32 [N, 16] 1 where a block is not exact)."""
    N = x.shape[0]
    b = _bits16(x).reshape(N, WIN_W // WIN_B, WIN_B)
    e = _block_exp(x)  # [N, 16]
    s = (b >> 15) & 1
    E = (b >> 7) & 0xFF
    M = b & 0x7F
    ey = E - 127 - e[..., None]  # unbiased exponent of y = x / 2^e
    zero = (b & 0x7FFF) == 0
    nrm = ey >= -6
    # normal: e4m3fn exponent field ey + 7 (1..15), 3 mantissa bits = M >> 4
    cn = (s << 7) | ((ey + 7).clamp(0, 15) << 3) | (M >> 4)
    okn = ((M & 0xF) == 0) & (ey <= 8) & ~((ey == 8) & ((M >> 4) == 7))  # 0x7F = NaN in e4m3fn: not a value
    # subnormal (-9 <= ey <= -7): k 2^-9 with k = (128 | M) 2^(ey + 2) (shift 5..7)
    sh = (-(ey + 2)).clamp(0, 15)
    mf = 128 | M
    k = mf >> sh
    cs = (s << 7) | k
    oks = (ey >= -9) & ((k << sh) == mf) & (k <= 7)
    code = torch.where(zero, s << 7, torch.where(nrm, cn, cs))
    ok = zero | torch.where(nrm, okn, oks)
    bad = ((~ok).to(torch.int32).sum(-1) > 0).to(torch.int32)  # int reductions (neuronx-cc: no bool reduce)
    rec = torch.cat([code.reshape(N, WIN_W), (e + 127).clamp(0, 255)], 1).to(torch.uint8)
    return rec, bad


def win_decode(rec):
    """uint8 [N, 528] -> bf16 [N, 512] (exact)."""
    N = rec.shape[0]
    r = rec.to(torch.int32)
    c = r[:, :WIN_W].reshape(N, WIN_W // WIN_B, WIN_B)
    e = (r[:, WIN_W:] - 127)[..., None]
    s = (c >> 7) & 1
    ex = (c >> 3) & 0xF
    mm = c & 7
    # normal: value 1.mm 2^(ex - 7) 2^e
    En = ex - 7 + e + 127
    bn = (s << 15) | (En << 7) | (mm << 4)
    # subnormal: mm 2^-9 2^e = 2^(p - 9 + e) (1 + (mm - 2^p) / 2^p), p = msb(mm)
    p = torch.where(mm >= 4, 2, torch.where(mm >= 2, 1, 0))
    Es = p - 9 + e + 127
    bs = (s << 15) | (Es << 7) | ((mm - (1 << p)) << (7 - p))
    bits = torch.where(ex > 0, bn, torch.where(mm > 0, bs, s << 15))
    return _bf16(bits.reshape(N, WIN_W))


def win_bad(x, rec=None):
    """Writer-side counter: 32-dim blocks of x whose record does not decode bitwise to x (encoder flag OR mismatch)."""
    r, bad = win_encode(x)
    rec = r if rec is None else rec
    y = win_decode(rec)
    mis = (_bits16(y) != _bits16(x)).reshape(x.shape[0], -1, WIN_B).any(-1).to(torch.int32)
    return int((bad | mis).sum())


# ---- engine hooks (P1: DSV41CP_KV8=win; same-line call sites in layout / engine / attn / batch) ----------------------
import os as _os

MODE = _os.environ.get("DSV41CP_KV8", "ci")  # "0": bf16 stores; "win": WIN_L records (P1); "ci": CMP / IDX records (P2a); "all"
WIN_ON = MODE in ("win", "all")
CI_ON = MODE in ("ci", "all")


def win_store_w(default_w: int) -> int:
    """layout.store_shapes: the width of a win{L} store row."""
    return WIN_REC if WIN_ON else default_w


def store_dtype(name: str):
    """engine.build_stores: the dtype of store `name`."""
    return torch.uint8 if (WIN_ON and name.startswith("win")) else torch.bfloat16  # comp / idx records: bf16-typed (v3)


def add_counter(st: dict, eng) -> dict:
    """encoder inputs: the engine's persistent device counter of non-exact blocks a layer (int32 [40]), mutated in place
    by the programs (win_put); read by final_check."""
    if WIN_ON or CI_ON:
        c = getattr(eng, "_kv8_bad", None)
        if c is None:
            c = eng._kv8_bad = torch.zeros(4, 40, dtype=torch.int32, device=eng.dev)  # [win, comp, idx, idx own-scale]
            eng._kv8_seen = 0
        st["kv8_bad"] = c
    return st


def win_put(rows: torch.Tensor, st: dict, Li: int) -> torch.Tensor:
    """attn_block's window-store write: the rows to index_put_ (bf16 today; WIN_ON: the 528 B records, and the count of
    non-exact 32-dim blocks added to st['kv8_bad'][Li])."""
    if not WIN_ON:
        return rows
    rec, bad = win_encode(rows)
    if "kv8_bad" in st:
        st["kv8_bad"][0, Li:Li + 1].add_(bad.sum().reshape(1).to(torch.int32))
    return rec


def win_get(rows: torch.Tensor) -> torch.Tensor:
    """attn_block's window-page read (P1b: the prior part only): decode records to bf16 (identity on bf16 stores)."""
    return win_decode(rows) if rows.dtype == torch.uint8 else rows


# DSV41CP_KV8_CHECK_EVERY=N (default 1 = every final): read the device writer counters (2 .item() = a device sync + D2H
# on every rank) only every N-th final; the counters accumulate on the device in between (nothing is lost, only reported later).
CHECK_EVERY = max(1, int(_os.environ.get("DSV41CP_KV8_CHECK_EVERY", "256") or "1"))


def final_check(eng, out: dict, s):
    """The final call's last line (every rank): read the cumulative counter (the device is synced at a final's end),
    log any increase loudly; out['kv8_bad'] = this rank's cumulative count. Returns s (the timing value)."""
    c = getattr(eng, "_kv8_bad", None)
    eng._kv8_calls = getattr(eng, "_kv8_calls", 0) + 1
    if c is not None and CHECK_EVERY > 1 and eng._kv8_calls % CHECK_EVERY:  # no per-call D2H sync (counters stay on device)
        out["kv8_bad"] = getattr(eng, "_kv8_seen", 0)
        return s
    if c is not None:
        g = getattr(eng, "_kv8_grp", None)  # ENC2: the reused group programs' own counters ([4, 6] each, slot = layer - first)
        if g:
            tot = torch.stack([c[:3].sum() + sum(x[:3].sum() for x in g), c[3].sum() + sum(x[3].sum() for x in g)]).cpu()
            n, own = int(tot[0]), int(tot[1])
        else:
            n = int(c[:3].sum().item()) if c.shape[0] > 3 else int(c.sum().item())
            own = int(c[3].sum().item()) if c.shape[0] > 3 else 0
        if own != getattr(eng, "_kv8_own", 0):
            eng.log(f"KV8_IDX_OWN_SCALE rank {eng.rank}: index-key rows with their own scale (not 2^-5): {own}")
            eng._kv8_own = own
        out["kv8_idx_own"] = own
        if n != eng._kv8_seen:
            eng.log(f"KV8_NONEXACT rank {eng.rank}: non-exact blocks / rows {n} (+{n - eng._kv8_seen}); "
                    f"[win, comp, idx] x layer {c.cpu().tolist()}")
            eng._kv8_seen = n
        out["kv8_bad"] = n
    return s


# ---- P2a: comp (CMP1 / CMP2_g) and idx (IDX1 / IDX2_g) records, contract v1 6.1 ------------------------------------------
COMP_REC = 512 + 64   # 576 B: 512 code bytes (e2m1-grid values as e4m3fn) + 32 bf16 per-16 scales
IDX_W = 128


def _f8_bytes(b, e):
    """bf16 bits b (int32, any shape) of x and a per-element power-of-two exponent e (broadcastable) -> (e4m3fn byte of
    x / 2^e, ok) by integer ops (normal / subnormal; |x / 2^e| <= 448; e4m3 IEEE shares the bytes below 256)."""
    s = (b >> 15) & 1
    E = (b >> 7) & 0xFF
    M = b & 0x7F
    ey = E - 127 - e
    zero = (b & 0x7FFF) == 0
    nrm = ey >= -6
    cn = (s << 7) | ((ey + 7).clamp(0, 15) << 3) | (M >> 4)
    okn = ((M & 0xF) == 0) & (ey <= 8) & ~((ey == 8) & ((M >> 4) == 7))
    sh = (-(ey + 2)).clamp(0, 15)
    mf = 128 | M
    k = mf >> sh
    oks = (ey >= -9) & ((k << sh) == mf) & (k <= 7)
    code = torch.where(zero, s << 7, torch.where(nrm, cn, cs := (s << 7) | k))
    return code, zero | torch.where(nrm, okn, oks)


def _hi_lo(t):
    """fp32 t -> (high 16 bits, low 16 bits) as int32 in [0, 0xFFFF] (device int ops stay below 2^24)."""
    b = t.contiguous().view(torch.int16).reshape(*t.shape, 2).to(torch.int32) & 0xFFFF  # little-endian: [lo, hi]
    return b[..., 1], b[..., 0]


def _pow2(k):
    """2^k fp32 for an int32 tensor k (normal range), via bf16 bits (small ints; no pow: inexact on the device)."""
    return _bf16((k + 127) << 7).float()


def _f8_value(c):
    """e4m3fn byte (int32) -> fp32 value (exact) via bf16 bits: normal 1.mm 2^(ex-7); subnormal mm 2^-9."""
    s = (c >> 7) & 1
    ex = (c >> 3) & 0xF
    mm = c & 7
    bn = (s << 15) | ((ex + 120) << 7) | (mm << 4)
    p = torch.where(mm >= 4, 2, torch.where(mm >= 2, 1, 0))
    bs = (s << 15) | ((p + 118) << 7) | ((mm - (1 << p)) << (7 - p))
    return _bf16(torch.where(ex > 0, bn, torch.where(mm > 0, bs, s << 15))).float()


def _e4m3fn_rne(t):
    """fp32 t > 0 -> the nearest e4m3fn value (RNE; normal: 3 mantissa bits; below 2^-6: multiples of 2^-9; clamp
    448): y = t / q (q = the e4m3fn quantum at t's exponent, a power of two: exact), RNE(y) from its integer part
    and exact fraction, times q."""
    hi, _ = _hi_lo(t)
    e = torch.clamp(((hi >> 7) & 0xFF) - 127, min=-6)
    y = t * _pow2(3 - e)  # [0, 16): exact (power-of-two scale)
    # RNE(y) from y's bits (the compiler folds y - float(int(y)) to 0): y = 1.m 2^ey, ey <= 3; integer part = the top
    # ey + 1 significand bits, round bit next, sticky the rest (16-bit halves: small ints; int-valued where only)
    yh, yl = _hi_lo(y)
    ey = ((yh >> 7) & 0xFF) - 127
    m8 = 0x80 | (yh & 0x7F)
    zero, one = torch.zeros_like(ey), torch.ones_like(ey)
    sh = torch.clamp(7 - ey, 0, 7)  # integer part = m8 >> (7 - ey) for 0 <= ey <= 3
    ip = torch.where(ey >= 0, m8 >> sh, zero)
    rsh = torch.clamp(6 - ey, 0, 7)
    rb = torch.where(ey >= 0, (m8 >> rsh) & 1, torch.where(ey == -1, one, zero))
    lowmask = (one << rsh) - 1
    stk = torch.where(ey >= 0, m8 & lowmask, torch.where(ey == -1, yh & 0x7F, zero)) + torch.where(yl != 0, one, zero)
    stk = torch.where(stk > 0, one, zero)
    q = ip + torch.where(rb == 1, torch.where(stk + (ip & 1) > 0, one, zero), zero)
    return torch.clamp(q.to(torch.float32) * _pow2(e - 3), max=448.0)


def _e4m3fn_round(t):
    """As _e4m3fn_rne, plus the e4m3fn code byte (no sign) and the bf16 bits of the value, built from the integer
    significand q and exponent (no bitcast of intermediates: wrong on the device for bf16 intermediates)."""
    hi, _ = _hi_lo(t)
    e = torch.clamp(((hi >> 7) & 0xFF) - 127, min=-6)
    y = t * _pow2(3 - e)
    yh, yl = _hi_lo(y)
    ey = ((yh >> 7) & 0xFF) - 127
    m8 = 0x80 | (yh & 0x7F)
    zero, one = torch.zeros_like(ey), torch.ones_like(ey)
    ip = torch.where(ey >= 0, m8 >> torch.clamp(7 - ey, 0, 7), zero)
    rsh = torch.clamp(6 - ey, 0, 7)
    rb = torch.where(ey >= 0, (m8 >> rsh) & 1, torch.where(ey == -1, one, zero))
    stk = torch.where(ey >= 0, m8 & ((one << rsh) - 1), torch.where(ey == -1, yh & 0x7F, zero)) + torch.where(yl != 0, one, zero)
    q = ip + torch.where(rb == 1, torch.where(torch.where(stk > 0, one, zero) + (ip & 1) > 0, one, zero), zero)
    # q in [0, 16]: 16 -> the next binade; q < 8 only when e == -6 (subnormal)
    e2 = torch.where(q >= 16, e + 1, e)
    q2 = torch.where(q >= 16, q >> 1, q)
    sat = (e2 > 8) | ((e2 == 8) & (q2 > 14))  # > 448 -> 448 (code 0x7E)
    e2 = torch.where(sat, torch.full_like(e2, 8), e2)
    q2 = torch.where(sat, torch.full_like(q2, 14), q2)
    nrm = q2 >= 8
    code = torch.where(nrm, ((e2 + 7) << 3) | (q2 - 8), q2)
    p = torch.where(q2 >= 4, 2, torch.where(q2 >= 2, 1, 0))
    bn = ((e2 + 127) << 7) | ((q2 - 8) << 4)
    bs = ((p + 118) << 7) | ((q2 - (1 << p)) << (7 - p))
    bits = torch.where(nrm, bn, torch.where(q2 > 0, bs, zero))
    return _bf16(bits).float(), code, bits


def comp_encode(x):
    """bf16 [N, 512] (on the NVFP4 grid) -> (uint8 [N, 576], bad int32 [N] rows not exact)."""
    N = x.shape[0]
    xb = _bits16(x).reshape(N, 32, 16)
    xf = x.float().reshape(N, 32, 16)
    amax = xf.abs().amax(-1, keepdim=True)
    s, _, sbits = _e4m3fn_round(torch.clamp(amax, min=6.0 * 2.0 ** -9) / 6.0)  # [N, 32, 1]
    # r = |x| / s as an e4m3 value (the device quotient rounded to the grid = the exact one for on-grid x)
    rv, rc, _ = _e4m3fn_round(xf.abs() / s)
    code = ((xb >> 15) << 7) | rc  # sign bit from x (keeps -0)
    sb = sbits.reshape(N, 32)
    rec = torch.cat([code.reshape(N, 512), torch.stack([sb & 0xFF, sb >> 8], -1).reshape(N, 64)], 1).to(torch.uint8)
    y = comp_decode(rec).float().reshape(N, 32, 16)  # compare values + sign bits (no bitcast of intermediates)
    neq = torch.where((y != xf) | ((code >> 7) != (xb >> 15)), torch.ones_like(xb), torch.zeros_like(xb))
    nb = neq.reshape(N, -1).sum(-1)
    return rec, torch.where(nb > 0, torch.ones_like(nb), torch.zeros_like(nb))


def comp_decode(rec):
    """uint8 [N, 576] -> bf16 [N, 512] (exact)."""
    N = rec.shape[0]
    r = rec.to(torch.int32)
    v = _f8_value(r[:, :512]).reshape(N, 32, 16)
    sb = r[:, 512:].reshape(N, 32, 2)
    s = _bf16((sb[..., 0] | (sb[..., 1] << 8))).float()[..., None]
    return (v * s).to(torch.bfloat16).reshape(N, 512)


def _row_k(x):
    """[N, 128] -> k [N, 1] int32 = ceil(log2(a / 224)), a = row amax (1 for zero rows: the golden codec's rule)."""
    a = x.float().abs().amax(-1, keepdim=True)
    a = torch.where(a > 0, a, torch.ones_like(a))
    hi, lo = _hi_lo(a)
    Ea = ((hi >> 7) & 0xFF) - 127
    le = ((hi & 0x7F) < 0x60) | (((hi & 0x7F) == 0x60) & (lo == 0))
    return torch.where(le, Ea - 7, Ea - 6)


def idx_encode(x):
    """bf16 [N, 128] keys -> (codes uint8 [N, 128], scale bytes uint8 [N, 4] (fp32 2^k little-endian), bad int32 [N])."""
    k = _row_k(x)
    code, ok = _f8_bytes(_bits16(x), k)
    z = torch.zeros_like(k)  # fp32 2^k little-endian bytes: 0, 0, (E & 1) << 7, E >> 1 (E = k + 127)
    sb = torch.stack([z, z, ((k + 127) & 1) << 7, (k + 127) >> 1], -1).reshape(-1, 4)
    y = (_f8_value(code) * _pow2(k)).to(torch.bfloat16).float()
    xb = _bits16(x)
    neq = torch.where((y != x.float()) | ((code >> 7) != (xb >> 15)) | ~ok, torch.ones_like(xb), torch.zeros_like(xb))
    nb = neq.sum(-1)
    return code.to(torch.uint8), sb.to(torch.uint8), torch.where(nb > 0, torch.ones_like(nb), torch.zeros_like(nb))


def idx_tiles(x, kb: int):
    """bf16 keys [T kb, 128] -> tiles uint8 [T, 132 kb]: contract v1.1 KEY PAIRS [kb/2][128 d][2] codes (pair a = keys
    2a, 2a+1), then kb fp32 scales; bad [T kb]."""
    code, sb, bad = idx_encode(x)
    T = x.shape[0] // kb
    codes = code.reshape(T, kb // 2, 2, 128).transpose(2, 3).reshape(T, 128 * kb)
    return torch.cat([codes, sb.reshape(T, 4 * kb)], 1), bad


def idx_untile(tiles, kb: int):
    """uint8 [T, 132 kb] (v1.1 key pairs) -> bf16 keys [T kb, 128] (exact): dequantize in the tile layout, then
    transpose the bf16 values (a uint8 / int32 transpose of large tiles fails neuronx-cc ISA validation, NCC_IINAR001)."""
    T = tiles.shape[0]
    r = tiles.to(torch.int32)
    v = _f8_value(r[:, :128 * kb]).reshape(T, kb // 2, 128, 2)
    sb = r[:, 128 * kb:].reshape(T, kb // 2, 2, 4)
    k = (((sb[..., 3] & 0x7F) << 1) | (sb[..., 2] >> 7)) - 127  # [T, kb/2, 2]
    return (v * _pow2(k)[:, :, None, :]).to(torch.bfloat16).transpose(2, 3).reshape(T * kb, 128)


# ---- P2a engine hooks (DSV41CP_KV8=ci / all) ----------------------------------------------------------------------------
def ci_shapes(d: dict, pages: int) -> dict:
    """layout.store_shapes: CMP rows 576 B; IDX stores one tile a page a rank ([128 d][kb keys] + kb fp32 scales)."""
    if not CI_ON:
        return d
    out = {}
    for k, (r, w) in d.items():
        if k.startswith("cmp"):
            out[k] = (r, COMP_REC // 2)  # bf16-typed records (576 B)
        else:  # idx1: 32 keys a page a rank, idx2_g: 16 -> one bf16-typed tile row (132 kb B)
            kb = r // pages
            out[k] = (pages, 66 * kb)
    return out


def rpp(name: str, default: int) -> int:
    """engine.store_regions: rows a page (IDX tiles: 1)."""
    return 1 if (CI_ON and name.startswith("idx")) else default


def comp_put(rows: torch.Tensor, st: dict, Li: int) -> torch.Tensor:
    if not CI_ON:
        return rows
    rec, bad = comp_words(rows)
    if "kv8_bad" in st:
        st["kv8_bad"][1, Li:Li + 1].add_(bad.sum().reshape(1).to(torch.int32))
    return rec


def comp_get(rows: torch.Tensor) -> torch.Tensor:
    if READ8 or rows.shape[-1] != COMP_REC // 2:  # READ8: the consumer (sparse_attn_fp8) reads the records
        return rows
    from dsv41cp.kernels import kv_convert
    return kv_convert.comp_rows(rows)


def idx_args(idx: tuple, keys: torch.Tensor, kb: int, st: dict, Li: int) -> tuple:
    """(indices, values) for store.index_put_: today's ((slots,), keys); CI_ON: the keys' code / scale bytes into their
    page tiles (tile = slot // kb, column j = slot % kb), 2-D indices (all < 2^24)."""
    if not CI_ON:
        return idx, keys
    # tile-granular: every encoder sub-chunk / batched segment starts at a 512 multiple and the CP rows of a
    # rank are its blocks in order, so the keys fill whole page tiles (slots page * kb + 0 .. kb-1 in order; KEEP_PREFIX
    # redirects whole pages to page 0); one row write a tile
    slots = idx[0].to(torch.int64)
    tile = torch.div(slots.reshape(-1, kb)[:, 0], kb, rounding_mode="trunc")
    rows_, bad, own = idx_tile_words(keys, kb)
    if "kv8_bad" in st:
        st["kv8_bad"][2, Li:Li + 1].add_(bad.sum().reshape(1).to(torch.int32))
        st["kv8_bad"][3, Li:Li + 1].add_(own.reshape(1).to(torch.int32))
    return (tile,), rows_


def idx_get(store: torch.Tensor, ctx_rows: torch.Tensor, kb: int) -> torch.Tensor:
    """The keys of ctx_rows (today's key-row indices: page * kb + arange(kb) per page) from the page tiles."""
    pages = torch.div(ctx_rows.reshape(-1, kb)[:, 0], kb, rounding_mode="trunc")
    from dsv41cp.kernels import kv_convert
    return kv_convert.idx_rows(store.index_select(0, pages), kb)


KV_W_DEC = 512


def view_rows(name: str, store: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """bf16 values of today's store rows `rows` (key rows for idx) from any store format (tests; decoded on the CPU)."""
    rows = rows.to(store.device)
    if rows.numel() == 0:  # (tests) no rows of this store at this P on this rank
        return torch.zeros(0, IDX_W if name.startswith("idx") else KV_W_DEC, dtype=torch.bfloat16)
    if store.dtype == torch.uint8 and name.startswith("win"):
        return win_decode(store.index_select(0, rows).cpu())
    if name.startswith("cmp") and store.shape[1] == COMP_REC // 2:
        r = store.index_select(0, rows).cpu().contiguous().view(torch.uint8).reshape(rows.shape[0], -1)
        return comp_decode(r)
    if name.startswith("idx") and store.shape[1] != IDX_W:
        kb = store.shape[1] // 66
        tile = torch.div(rows, kb, rounding_mode="trunc")
        t = store.index_select(0, tile).cpu().contiguous().view(torch.uint8).reshape(rows.shape[0], -1)
        keys = idx_untile(t, kb).reshape(rows.shape[0], kb, -1)
        j = (rows - tile * kb).cpu()
        return keys[torch.arange(rows.shape[0]), j]
    return store.index_select(0, rows)


# traced code reaches this module as dsv41cp.layout.KV8 (dynamo cannot trace __import__); kv8 is imported on the host
# (layout.store_shapes / engine.build_stores) before any program is traced
from dsv41cp import layout as _layout  # noqa: E402
_layout.KV8 = __import__("sys").modules[__name__]


# ---- fast codec: the hardware fp8 cast for the codes (UNSAFE_FP8FNCAST: e4m3fn == trn2 e4m3 below 240;
# comp codes <= 6, idx codes <= 224), integer ops only on the small per-block scale words; IDX written as whole tiles ----
F8 = torch.float8_e4m3fn


def _e4m3_bf16_bits(c):
    """e4m3fn code bytes (int32, no sign, |v| > 0) -> the bf16 bits of the value (small ints)."""
    ex = (c >> 3) & 0xF
    mm = c & 7
    p = torch.where(mm >= 4, 2, torch.where(mm >= 2, 1, 0))
    return torch.where(ex > 0, ((ex + 120) << 7) | (mm << 4), ((p + 118) << 7) | ((mm - (1 << p)) << (7 - p)))


def comp_encode_f(x):
    """As comp_encode (same 576 B records), fast: codes and the scale by fp8 casts."""
    N = x.shape[0]
    xb = _bits16(x).reshape(N, 32, 16)
    xf = x.float().reshape(N, 32, 16)
    amax = xf.abs().amax(-1, keepdim=True)
    # the scale: exact integer RNE to e4m3fn (per block: cheap; the device's fp8 cast / divide are not exact RNE)
    s, _, sbits = _e4m3fn_round(torch.clamp(amax, min=6.0 * 2.0 ** -9) / 6.0)
    sbits = sbits.reshape(N, 32)
    # the codes: the quotient (inexact divide on the device) nudged up by 2^-10 then cast: = the exact grid code for
    # on-grid x whether the cast rounds to nearest or truncates (grid steps >= 1/8 relative); the check below flags
    # anything else
    c8 = (xf / s * (1.0 + 2.0 ** -10)).to(F8)
    code = c8.view(torch.uint8).to(torch.int32)
    rec = torch.cat([code.reshape(N, 512), torch.stack([sbits & 0xFF, sbits >> 8], -1).reshape(N, 64)], 1).to(torch.uint8)
    y = c8.float() * s
    neq = torch.where((y != xf) | ((code >> 7) != (xb >> 15)), torch.ones_like(xb), torch.zeros_like(xb))
    nb = neq.reshape(N, -1).sum(-1)
    return rec, torch.where(nb > 0, torch.ones_like(nb), torch.zeros_like(nb))


def comp_decode_f(rec):
    """uint8 [N, 576] -> bf16 [N, 512]: one fp8 cast + one multiply."""
    N = rec.shape[0]
    v = rec[:, :512].contiguous().view(F8).float().reshape(N, 32, 16)
    sb = rec[:, 512:].to(torch.int32).reshape(N, 32, 2)
    s = _bf16(sb[..., 0] | (sb[..., 1] << 8)).float()[..., None]
    return (v * s).to(torch.bfloat16).reshape(N, 512)


def idx_tile_rows_f(x, kb: int):
    """bf16 keys [T kb, 128] (whole page tiles, key order) -> (uint8 tile rows [T, 132 kb] in the v1.1 pair layout,
    bad int32 [T kb]): codes by the fp8 cast of x 2^-k, pair words k0 | k1 << 8 as interleaved bytes."""
    n = x.shape[0]
    T = n // kb
    xb = _bits16(x)
    # writer rule (agreed with the decode's converter): the constant scale S = 2^-5 for every row that is exact under it,
    # else the row's own v1.1 scale 2^ceil(log2(rowmax / 224)); still a valid v1.1 record (scale in the row's fp32 field)
    xs = x.float() * 32.0
    cs = xs.to(F8)
    okm = torch.where((cs.float() == xs) & (xs.abs() <= 240.0), torch.ones_like(xb), torch.zeros_like(xb))
    okc = torch.where(okm.sum(-1, keepdim=True) == x.shape[1], torch.ones_like(xb[:, :1]), torch.zeros_like(xb[:, :1]))
    k = torch.where(okc == 1, torch.full_like(okc, -5), _row_k(x))  # [n, 1]
    c8 = (x.float() * _pow2(-k)).to(F8)
    code = c8.view(torch.uint8).to(torch.int32)  # [n, 128]
    cp = code.reshape(T, kb // 2, 2, 128)
    pairs = torch.stack([cp[:, :, 0], cp[:, :, 1]], -1).reshape(T, 128 * kb)  # [kb/2][128 d][2] (no int transpose)
    e = k + 127
    z = torch.zeros_like(e)
    sb = torch.stack([z, z, (e & 1) << 7, e >> 1], -1).reshape(T, 4 * kb)
    y = c8.float() * _pow2(k)
    neq = torch.where((y != x.float()) | ((code >> 7) != (xb >> 15)), torch.ones_like(xb), torch.zeros_like(xb))
    nb = neq.sum(-1)
    own = (1 - okc).sum(0)  # [1]: rows that needed their own scale (expected 0)
    return torch.cat([pairs, sb], 1).to(torch.uint8), torch.where(nb > 0, torch.ones_like(nb), torch.zeros_like(nb)), own


def idx_untile_f(tiles, kb: int):
    """uint8 [T, 132 kb] (v1.1 pairs) -> bf16 keys [T kb, 128]: one fp8 cast, the row scales, a bf16 transpose."""
    T = tiles.shape[0]
    v = tiles[:, :128 * kb].contiguous().view(F8).float().reshape(T, kb // 2, 128, 2)
    sb = tiles[:, 128 * kb:].to(torch.int32).reshape(T, kb // 2, 2, 4)
    k = (((sb[..., 3] & 0x7F) << 1) | (sb[..., 2] >> 7)) - 127
    return (v * _pow2(k)[:, :, None, :]).to(torch.bfloat16).transpose(2, 3).reshape(T * kb, 128)


# ---- v3 (no decoding in XLA): stores as 2-byte-TYPED records (bf16 dtype, same bytes);
# WRITERS = the device-verified integer codec (comp_encode; idx via _f8_bytes) emitting 16-bit words; READERS = the decode
# GK's NKI converter (dsv41cp/kernels/kv_convert.py, device-proven 5/5) on the selected local rows ----------------
def _words(b):
    """int32 bytes [..., 2 m] -> bf16-typed [..., m] (little-endian 16-bit words)."""
    return _bf16(b[..., 0::2] | (b[..., 1::2] << 8))


def idx_tile_words(x, kb: int):
    """bf16 keys [T kb, 128] (whole tiles) -> (bf16-typed tile rows [T, 66 kb] v1.1 pairs, bad [T kb], own [1]): the
    writer rule (2^-5 when the row is exact under it with |code| <= 240, else its own v1.1 scale), integer codec only."""
    n = x.shape[0]
    T = n // kb
    b = _bits16(x)
    e5 = torch.full_like(b[:, :1], -5)
    c5, ok5 = _f8_bytes(b, e5)
    small = (((b >> 7) & 0xFF) - 127 + 5) <= 7  # |x / 2^-5| < 256 -> codes <= 240
    ok5 = torch.where(ok5 & (small | ((b & 0x7FFF) == 0)), torch.ones_like(b), torch.zeros_like(b))
    okr = torch.where(ok5.sum(-1, keepdim=True) == x.shape[1], torch.ones_like(b[:, :1]), torch.zeros_like(b[:, :1]))
    k = torch.where(okr == 1, e5, _row_k(x))
    c, ok = _f8_bytes(b, k)
    cp = c.reshape(T, kb // 2, 2, 128)
    w = (cp[:, :, 0] | (cp[:, :, 1] << 8)).reshape(T, 64 * kb)
    e = (k + 127).reshape(T, kb)
    sw = torch.stack([torch.zeros_like(e), e << 7], -1).reshape(T, 2 * kb)
    badm = torch.where(ok, torch.zeros_like(b), torch.ones_like(b)).sum(-1)
    bad = torch.where(badm > 0, torch.ones_like(badm), torch.zeros_like(badm))
    return _bf16(torch.cat([w, sw], 1)), bad, (1 - okr).sum(0)


def comp_words(x):
    """bf16 [N, 512] -> (bf16-typed records [N, 288], bad [N]) via the integer codec (device-verified)."""
    rec, bad = comp_encode(x)
    return _words(rec.to(torch.int32)), bad


def idx_rows_host(store_rows, kb: int):
    """host decode of bf16-typed tiles (tests): -> bf16 keys."""
    t = store_rows.contiguous().view(torch.uint8).reshape(store_rows.shape[0], -1)
    return idx_untile(t, kb)


# ---- Build 1: records emitted AT the quantization point (dsv41cp/kernels/kv_src_rec.py) ----------------------
REC_ON = CI_ON and _os.environ.get("DSV41CP_KV8_REC", "1") == "1"
READ8 = CI_ON and _os.environ.get("DSV41CP_KV8_READ8", "1") == "1"  # FP8 readers: records over the CP gathers
NATIVE = REC_ON and _os.environ.get("DSV41CP_KV8_NATIVE", "0") == "1"  # quantize + emit in NKI, records over the TP gathers


def kv_src_write(kern, W, x, st, comm, stores, g: int, Li: int, kb: int):
    """The kv-source layer's compressor + index keys written as records into CMP2_g / IDX2_g. With REC_ON (and the
    kv_src_rec kernel registered) the kernel emits the records itself; else today's path. Returns carry."""
    from dsv41cp import layout as _L
    from dsv41pf import layer as LY
    rec = kern.extras.get("kv_src_rec") if REC_ON else None
    cmp2, idx2 = stores[f"cmp2_{g}"], stores[f"idx2_{g}"]
    if not REC_ON:
        ck, ik, carry = LY._kv_src_xla(W, x, st) if kern.extras.get("kv_src") is None else \
            kern.extras["kv_src"](x, W, st["cosG"], st["sinG"])
        ck_cp = comm.tp_gather(ck, 0) if not comm.single else ck
        ik_cp = comm.tp_gather(ik, 0) if not comm.single else ik
        cmp2.index_put_((st["cmp2_slots"],), comp_put(ck_cp.index_select(0, st["cmp2_mine"]), st, Li))
        idx2.index_put_(*idx_args((st["idx2_slots"],), ik_cp, kb, st, Li))
        return carry
    if NATIVE and kern.extras.get("kv_src") is None:  # FP8-native (accuracy, not bitwise, is the gate)
        from dsv41pf import ops as _ops
        from dsv41pf.quant import rb as _rb
        lat, ckv, csc = _ops.compress2(x, W["cmp_wkv"], W["cmp_wgate"], W["cmp_norm"])
        ik_pre = _ops.rope(_ops.rmsnorm(_rb(_ops.barrier(lat) @ W["idx_wk"]), W["idx_knorm"]), st["cosG"], st["sinG"])
        crec, irec, flags = rec_quant_fn()(_ops.rope(lat, st["cosG"], st["sinG"]), ik_pre, kb)  # quantize + emit
        carry = torch.cat([ckv, csc], -1)
        crec_cp = comm.tp_gather(crec, 0) if not comm.single else crec  # records over the TP gather: 288 / 66 words
        irec_cp = comm.tp_gather(irec, 0) if not comm.single else irec
        flags = torch.cat([flags, torch.zeros_like(flags[:, :1])], 1)  # [Q, 3]: no comp non-exact (exact by construction)
    else:
        carry = None
    # the producer graph is kept exactly the bf16 build's (compressor + quantizers -> TP gather of the bf16 rows): a
    # changed consumer changed the fused numerics (rec_c4..c6: L20 elements, the ratio-2 carry); the encoder then runs
    # on the gathered CP rows
    if carry is None:
        ck, ik, carry = LY._kv_src_xla(W, x, st) if kern.extras.get("kv_src") is None else \
            kern.extras["kv_src"](x, W, st["cosG"], st["sinG"])
        ck_cp = comm.tp_gather(ck, 0) if not comm.single else ck
        ik_cp = comm.tp_gather(ik, 0) if not comm.single else ik
        crec_cp, irec_cp, flags = rec_enc_y_fn()(ck_cp, ik_cp, kb)
    cmp2.index_put_((st["cmp2_slots"],), crec_cp.index_select(0, st["cmp2_mine"]))
    slots = st["idx2_slots"].to(torch.int64)
    tile = torch.div(slots.reshape(-1, kb)[:, 0], kb, rounding_mode="trunc")
    idx2.index_put_((tile,), irec_cp)
    if "kv8_bad" in st:  # [1]: comp non-exact rows, [2]: idx non-exact rows, [3]: idx own-scale rows (this rank's)
        fs = flags.sum(0, keepdim=True).to(torch.int32)  # [1, 3]
        st["kv8_bad"][1, Li:Li + 1].add_(fs[0, 2:3])
        st["kv8_bad"][2, Li:Li + 1].add_(fs[0, 1:2])
        st["kv8_bad"][3, Li:Li + 1].add_(fs[0, 0:1])
    return carry


_RQ = {}


def rec_quant_fn():
    """L20's record kernel (wrap_nki, LNC2), or None when not REC_ON."""
    if not REC_ON:
        return None
    if "f" not in _RQ:
        from dsv41cp.kernels.kv_src_rec import rec_quant_kernel
        from dsv41pf.kernels import LNC, _wrap
        k = _wrap("rec_quant", rec_quant_kernel)
        _RQ["f"] = lambda ck, ik, kb: k[LNC](ck.contiguous(), ik.contiguous(), int(kb))
    return _RQ["f"]


def fp4_e4m3_fq_s(x, block=16):
    """dsv41pf.quant.fp4_e4m3_fq(x, 16) -> (the same bf16 rows, their per-16 scales s fp32 [..., K / 16]): the scale is
    the quantizer's own (handed to the record encoder instead of being re-derived)."""
    from dsv41pf import quant as Q
    xf = Q._block(x, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(6 * 2.0 ** -9)
    s = Q._rne_grid(amax * (1.0 / 6.0), 3, -6)
    a = xf.abs()
    grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    q = torch.zeros_like(a)
    for k in range(7):
        m = (grid[k] + grid[k + 1]) * 0.5 * s
        up = (a > m) | ((a == m) & ((k + 1) % 2 == 0))
        q = q + torch.where(up, grid[k + 1] - grid[k], 0.0)
    q = torch.copysign(q, xf)
    y = Q._bf16_mul(q, s.expand_as(q)).flatten(-2) if x.dtype == torch.bfloat16 else (q * s).flatten(-2).to(x.dtype)
    return y, s.flatten(-2)


_RE = {}


def rec_enc_fn():
    """The record encoder kernel (wrap_nki, LNC2) or None when not REC_ON."""
    if not REC_ON:
        return None
    if "f" not in _RE:
        from dsv41cp.kernels.kv_src_rec import rec_enc_kernel
        from dsv41pf.kernels import LNC, _wrap
        k = _wrap("rec_enc", rec_enc_kernel)
        _RE["f"] = lambda yc, sc, yi, kb: k[LNC](yc.contiguous(), sc.float().contiguous(), yi.contiguous(), int(kb))
    return _RE["f"]


def records_of(ck_pre, ik_pre, kb):
    """(comp records, idx tiles, flags [Q, 3]) of the pre-quant rows: the bf16 build's XLA quantizers, then the encoder."""
    from dsv41pf.quant import fp4_fq
    yc, sc = fp4_e4m3_fq_s(ck_pre, 16)
    return rec_enc_fn()(yc, sc, fp4_fq(ik_pre), kb)


def rec_enc_y_fn():
    if not REC_ON:
        return None
    if "y" not in _RE:
        from dsv41cp.kernels.kv_src_rec import rec_enc_y_kernel
        from dsv41pf.kernels import LNC, _wrap
        k = _wrap("rec_enc_y", rec_enc_y_kernel)
        _RE["y"] = lambda yc, yi, kb: k[LNC](yc.contiguous(), yi.contiguous(), int(kb))
    return _RE["y"]
