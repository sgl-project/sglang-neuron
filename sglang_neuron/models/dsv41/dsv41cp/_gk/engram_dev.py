"""Device Engram (decode GK and dsv41cp prefill): bit-exact n-gram hashing + device-resident sharded tables.

Hash (hf/inference/engram.py NgramHashState, text only: look-back stops at position 0, pad = raw id ENGRAM_PAD):
    p_s  = token_map[id(pos - s)] * mult[l, s]               int64 < 2^63, s = 0..3 (shift)
    x_i  = p_0 ^ p_1 ^ .. ^ p_i                              (i+1)-gram, i = 1..3
    hash[l, (i-1)*8 + h] = x_i mod prime[l, i-1, h] + offset[l, (i-1)*8 + h]

Device form, int32 only (every intermediate < 2^31, the GpSimd engine's native int32 arithmetic):
  * a resident limb table LIMB[id, s, l, k] uint8 = 7-bit limb k (k = 0..8) of token_map[id] * mult[l, s] (built
    here from the token map, V x 4 x 2 x 9 B = 9.3 MB); positions < 0 read the pad id's row
  * XOR is bitwise, so limbs XOR independently: X_i[l, k] = XOR_{s <= i} LIMB[id_s, s, l, k] (< 2^7)
  * x mod p = (sum_k X[k] * C[k]) mod p with C[k] = 2^(7k) mod p (< 2^24): each term < 2^31, reduced mod p (< 2^24),
    the 9 reduced terms sum to < 2^28, one final mod p, + offset (< 2^29)

`hash_ref_int32` is the CPU prototype of exactly that op sequence (numpy int32 with range checks); tests/
engram_hash_check.py checks it against host.SlotHash.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from dsv41cp import paths as _paths

CONFIG = _paths.hf_inference() + "/config.json"
TOKEN_MAP = __import__("os").environ.get("DSV41CP_ENGRAM_TOKEN_MAP") or (_paths.store() + "/engram_token_map.npy")  # build: tools/build_token_map.py
NLIMB = 9  # 7-bit limbs of a 63-bit value
LBITS = 7
NS = 4  # shifts (max n-gram size)
NI = NS - 1  # n-gram sizes 2..4
NHEAD = 8
NCOL = NI * NHEAD  # 24 hashes a layer


def layout():
    """(token_map int64 [V], mult int64 [2, 4], primes int64 [2, 3, 8], offsets int64 [2, 24], pad raw id)."""
    sys.path.insert(0, _paths.hf_inference())
    import engram as E

    cfg = json.load(open(CONFIG))
    tm = np.load(TOKEN_MAP).astype(np.int64)  # missing: python tests_cp/build_token_map.py once on the node (tokenizer-derived, ~1 min)
    assert int(tm.max()) + 1 == cfg["engram_compressed_vocab_size"]

    class _A:  # the fields EngramLayout.from_args reads
        engram_layer_ids = cfg["engram_layer_ids"]
        engram_max_ngram_size = cfg["engram_max_ngram_size"]
        engram_n_heads = cfg["engram_n_heads"]
        engram_vocab_size = cfg["engram_vocab_size"]
        engram_num_embeddings = cfg["engram_num_embeddings"]
        engram_head_dim = cfg["engram_head_dim"]

    lay = E.EngramLayout.from_args(_A)
    primes = np.array(lay.primes, dtype=np.int64)  # [2, 3, 8]
    flat = primes.reshape(2, -1)
    offsets = np.concatenate([np.zeros((2, 1), np.int64), np.cumsum(flat, axis=1)[:, :-1]], axis=1)
    mult = E.compute_hash_multipliers(lay.layer_ids, lay.max_ngram_size, cfg["engram_compressed_vocab_size"])
    return tm, mult.numpy().astype(np.int64), primes, offsets, int(cfg["engram_pad_id"])


def limb_table(tm: np.ndarray, mult: np.ndarray) -> np.ndarray:
    """LIMB [V, 4 shifts, 2 layers, 9] uint8: 7-bit limbs of token_map[id] * mult[l, s] (exact int64 products)."""
    prod = tm[:, None, None] * mult.T[None, :, :]  # [V, s, l] < 2^63
    assert (prod >= 0).all()
    k = np.arange(NLIMB, dtype=np.int64) * LBITS
    return ((prod[..., None] >> k) & ((1 << LBITS) - 1)).astype(np.uint8)


def limb_consts(primes: np.ndarray) -> np.ndarray:
    """C [2, 3, 8, 9] int32: 2^(7k) mod p."""
    k = np.arange(NLIMB)
    c = np.array([[[[pow(2, LBITS * int(kk), int(p)) for kk in k] for p in row] for row in lay] for lay in primes])
    return c.astype(np.int32)


def _i32(a: np.ndarray, what: str) -> np.ndarray:
    a = np.asarray(a, dtype=np.int64)
    assert a.min() >= -(1 << 31) and a.max() < (1 << 31), (what, int(a.min()), int(a.max()))
    return a.astype(np.int32)


def hash_ref_int32(win: np.ndarray, LIMB: np.ndarray, C: np.ndarray, primes: np.ndarray, offsets: np.ndarray):
    """win [R, 4] int32 raw ids (win[r, s] = id at pos_r - s, pad id where pos_r - s < 0) -> [R, 2, 24] int32.
    The device op sequence on int32 tiles (R = partitions)."""
    R = win.shape[0]
    G = [LIMB[win[:, s], s].astype(np.int32) for s in range(NS)]  # 4 row gathers: [R, 2, 9] each
    X = G[0]
    out = np.empty((R, 2, NCOL), np.int32)
    P = primes.astype(np.int32)
    for i in range(1, NS):
        X = np.bitwise_xor(X, G[i])  # [R, 2, 9] < 2^7
        for h in range(NHEAD):
            p = P[:, i - 1, h]  # [2]
            t = _i32(X.astype(np.int64) * C[None, :, i - 1, h, :], "term")  # [R, 2, 9] < 2^31
            t = _i32(np.mod(t, p[None, :, None]), "term mod")
            acc = t[..., 0]
            for k in range(1, NLIMB):
                acc = _i32(acc.astype(np.int64) + t[..., k], "sum")
            r = _i32(np.mod(acc, p[None, :]), "mod")
            out[:, :, (i - 1) * NHEAD + h] = _i32(r.astype(np.int64) + offsets[None, :, (i - 1) * NHEAD + h], "off")
    return out


def windows(ids: np.ndarray, pos: np.ndarray, hist: dict | np.ndarray, pad: int) -> np.ndarray:
    """Host helper (tests): win [R, 4] from a token history array (hist[q] = id at position q)."""
    q = pos[:, None] - np.arange(NS)[None, :]
    return np.where(q >= 0, np.asarray(hist)[np.maximum(q, 0)], pad).astype(np.int32)


# ---- torch int32 form (XLA graphs, e.g. the dsv41cp prefill encoder): the same op sequence as hash_ref_int32 ----

class HashConsts:
    """Device-side constants: limb [V, 4 * 2 * 9] int32 (row id: shift-major, layer, limb), C [2, 3, 8, 9] int32,
    primes [2, 3, 8] int32, offsets [2, 24] int32, pad id. Build once at load (``HashConsts.build().to(dev)``)."""

    def __init__(self, limb, C, primes, offsets, pad):
        self.limb, self.C, self.primes, self.offsets, self.pad = limb, C, primes, offsets, pad

    @classmethod
    def build(cls):
        import torch
        tm, mult, primes, offsets, pad = layout()
        L = limb_table(tm, mult).astype(np.int32).reshape(tm.shape[0], -1)
        return cls(torch.from_numpy(L), torch.from_numpy(limb_consts(primes)),
                   torch.from_numpy(primes.astype(np.int32)), torch.from_numpy(offsets.astype(np.int32)), pad)

    def to(self, dev):
        return HashConsts(self.limb.to(dev), self.C.to(dev), self.primes.to(dev), self.offsets.to(dev), self.pad)


def hash_ids(ngrams, hc: HashConsts):
    """ngrams [T, 4] int32/int64 raw ids (col s = the id at pos - s; the pad id (2) where pos - s < 0) ->
    [T, 2, 24] int32 global table rows of the two engram layers (== host.SlotHash.hashes). int32 ops only."""
    import torch
    T = ngrams.shape[0]
    ids = ngrams.to(torch.int64)
    G = [hc.limb.index_select(0, ids[:, s])[:, s * 18:(s + 1) * 18].view(T, 2, 1, NLIMB) for s in range(NS)]
    X = G[0]
    cols = []
    for i in range(1, NS):
        X = torch.bitwise_xor(X, G[i])  # [T, 2, 1, 9] < 2^7
        p = hc.primes[:, i - 1].view(1, 2, NHEAD, 1)
        t = torch.remainder(X * hc.C[:, i - 1].unsqueeze(0), p)  # [T, 2, 8, 9] < 2^24
        cols.append(torch.remainder(t.sum(-1, dtype=torch.int32), p[..., 0]))  # < 2^28 before the mod
    return torch.cat(cols, dim=-1) + hc.offsets.unsqueeze(0)


# ---- table shards: contiguous row ranges of the checkpoint tables (no re-written store) ----

NSHARD = 64


def shard_rows(li: int, n_rows: int, rank: int, nshard: int = NSHARD) -> tuple[int, int, int]:
    """(rows_per_rank, first row, rows held) of shard `rank` of engram layer li's table (n_rows rows):
    rows_per_rank = ceil(n_rows / nshard); shard r holds global rows [r * rpr, min(n_rows, (r + 1) * rpr))."""
    rpr = -(-n_rows // nshard)
    a = rank * rpr
    return rpr, a, max(0, min(n_rows, a + rpr) - a)


def shard_memmaps(li: int, rank: int, nshard: int = NSHARD):
    """(bytes [held, 256] uint8 e4m3fn, scales [held, 8] uint8 e8m0, first row, rows_per_rank): views of the
    checkpoint's engram tables (layer ENGRAM[li]); upload into a [rpr, 256] / [rpr, 8] device buffer (pad rows 0).
    Dequant (exact in bf16): value = e4m3fn(byte) * 2^(scale - 127) per 32 columns (host.Tables.engram_rows)."""
    from . import host
    L = host.ENGRAM[li]
    w = host.st_memmap(f"layers.{L}.engram.embed.weight")
    s = host.st_memmap(f"layers.{L}.engram.embed.scale")
    rpr, a, n = shard_rows(li, w.shape[0], rank, nshard)
    return w[a:a + n], s[a:a + n], a, rpr


# ---- GK resident inputs (engram_kernel.engram_device) ----

ENG_WEIGHTS = ["eng_limb0", "eng_limb1", "eng_cc", "eng_pc", "eng_oc", "eng_ic", "eng_sfirst", "eng_sheld", "eng_wt0",
               "eng_st0", "eng_wt1", "eng_st1"]
PAD_ID = 2


def gk_inputs(rank: int, nshard: int = NSHARD, tables: bool = True) -> dict:
    """Host tensors of engram_device's resident inputs for `rank` (tables=False: everything but the shards; a caller
    that owns the shard tensors, e.g. a shared single-node store, passes its own eng_wt* / eng_st*)."""
    import torch
    tm, mult, primes, offsets, pad = layout()
    assert pad == PAD_ID
    V = tm.shape[0]
    L = limb_table(tm, mult)
    bc = lambda a, shp: torch.from_numpy(np.ascontiguousarray(np.broadcast_to(a, shp)))  # noqa: E731
    t = {f"eng_limb{l}": torch.from_numpy(np.ascontiguousarray(L[:, :, l, :].reshape(V, NS * NLIMB)))
         for l in range(2)}
    t["eng_cc"] = bc(limb_consts(primes).reshape(2, NCOL, NLIMB).astype(np.int32), (128, 2, NCOL, NLIMB))
    t["eng_pc"] = bc(primes.reshape(2, NCOL).astype(np.int32), (128, 2, NCOL))
    t["eng_oc"] = bc(offsets.astype(np.int32), (128, 2, NCOL))
    t["eng_ic"] = bc((1.0 / primes.reshape(2, NCOL)).astype(np.float32), (128, 2, NCOL))
    first = np.zeros((2,), np.int32)
    held = np.zeros((2,), np.int32)
    for li in range(2):
        w, s, a, rpr = shard_memmaps(li, rank, nshard)
        first[li], held[li] = a, w.shape[0]
        if tables:
            wp = np.zeros((rpr, 256), np.uint8)
            sp = np.zeros((rpr, 8), np.uint8)
            wp[:w.shape[0]] = w
            sp[:s.shape[0]] = s
            t[f"eng_wt{li}"], t[f"eng_st{li}"] = torch.from_numpy(wp), torch.from_numpy(sp)
    t["eng_sfirst"] = bc(first.reshape(1, 2, 1), (128, 2, NCOL)).to(torch.int32)
    t["eng_sheld"] = bc(held.reshape(1, 2, 1), (128, 2, NCOL)).to(torch.int32)
    return t


def windows_of_rows(slot_rows: list, tails: list) -> np.ndarray:
    """eng_win [128, 4] int32 from each slot's 8 row tokens (positions pos .. pos + 7) and its tail (the 3 tokens at
    positions pos - 3 .. pos - 1, PAD_ID below position 0); None rows (idle slots) are all pad."""
    win = np.full((len(slot_rows) * 8, NS), PAD_ID, np.int32)
    for si, (rows, tail) in enumerate(zip(slot_rows, tails)):
        if rows is None:
            continue
        seq = list(tail[-3:]) + list(rows)
        for j in range(8):
            for s in range(NS):
                win[8 * si + j, s] = seq[3 + j - s]
    return win
