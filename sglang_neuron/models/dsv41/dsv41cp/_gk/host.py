"""Host-side inputs of the DeepSeek-V4.1 GK: per-step slot metadata, embeddings, engram hashes + table rows.

Tables (embed, engram) are read straight out of the safetensors shards through np.memmap at the tensor's byte
offset, so they live once in the page cache and every rank process shares them.
"""

import json
import math
import struct
import sys

import numpy as np
import torch

from dsv41cp import paths as _paths

MODEL = _paths.model_dir()
H = 5120
ROWS = 8
WIN = 136
OOB = 1 << 30
BIG = 1.0e30
ENGRAM = (1, 14)

_wm = None


def _wmap():
    global _wm
    if _wm is None:
        _wm = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    return _wm


def st_memmap(name: str):
    """np.memmap of one safetensors tensor (raw bytes viewed as its numpy dtype; fp8 as uint8, bf16 as uint16)."""
    fn = f"{MODEL}/{_wmap()[name]}"
    with open(fn, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = hdr[name]
    b0, b1 = meta["data_offsets"]
    dt = {"F8_E4M3": np.uint8, "F8_E8M0": np.uint8, "BF16": np.uint16, "F32": np.float32, "I8": np.int8}[meta["dtype"]]
    return np.memmap(fn, dtype=dt, mode="r", offset=8 + n + b0, shape=tuple(meta["shape"]))


# ---------------- RoPE tables (model.py precompute_freqs_cis, numpy fp64 -> fp32 cos/sin) ----------------
def _freqs(compress: bool):
    cfg = json.load(open(_paths.hf_inference() + "/config.json"))
    dim = 64
    base = cfg["compress_rope_theta"] if compress else cfg["rope_theta"]
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if compress:
        osl, factor, bf, bs = cfg["original_seq_len"], cfg["rope_factor"], cfg["beta_fast"], cfg["beta_slow"]

        def corrected_dim(rot):
            return dim * math.log(osl / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(bf)), 0)
        high = min(math.ceil(corrected_dim(bs)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    return freqs


_FREQS = {}


def rope_rows(pos: np.ndarray, compress: bool):
    """cos, sin [len(pos), 32] fp32 exactly as torch.polar(1, outer(pos, freqs)) in fp32."""
    if compress not in _FREQS:
        _FREQS[compress] = _freqs(compress)
    ang = torch.outer(torch.as_tensor(pos, dtype=torch.float32), _FREQS[compress])
    z = torch.polar(torch.ones_like(ang), ang)
    return z.real.float().numpy(), z.imag.float().numpy()


def slot_step(p0: int):
    """Per-slot step metadata for verify rows at positions p0 .. p0+7 (dict of numpy arrays, kernel layouts)."""
    pos = np.arange(p0, p0 + ROWS)
    d = {}
    d["cos_c"], d["sin_c"] = rope_rows(pos, True)
    d["cos_s"], d["sin_s"] = rope_rows(pos, False)
    d["cos_g2"], d["sin_g2"] = rope_rows(np.maximum(pos - 1, 0), True)
    d["win_slot"] = (pos % WIN).astype(np.int32).reshape(ROWS, 1)
    p_last = int(pos[-1])
    held = np.array([p_last - ((p_last - s) % WIN) for s in range(WIN)])
    vis = (held[None] <= pos[:, None]) & (held[None] >= pos[:, None] - 127) & (held[None] >= 0)
    d["win_mask"] = np.where(vis, 0.0, -BIG).astype(np.float32)
    d["comp_slot_r2"] = np.where(pos % 2 == 1, pos // 2, OOB).astype(np.int32).reshape(ROWS, 1)
    d["comp_slot_r1"] = pos.astype(np.int32).reshape(ROWS, 1)
    d["lens_r2"] = ((pos + 1) // 2).astype(np.float32).reshape(ROWS, 1)
    d["lens_r1"] = (pos + 1).astype(np.float32).reshape(ROWS, 1)
    d["last_blk"] = ((pos + 1 - 1) // 8).astype(np.float32).reshape(ROWS, 1)
    if IDXK_FP8:  # record offsets of each row's index key (contract v1: ratio 1 32-key, ratio 2 16-key tiles)
        d["idxo_r1"] = idx_rec_offsets(d["comp_slot_r1"][:, 0], 32)
        d["idxo_r2"] = idx_rec_offsets(d["comp_slot_r2"][:, 0], 16)
    return d


IDXK_FP8 = "idx" in __import__("os").environ.get("DSV41_KV_FP8", "")


_PAIR = __import__("os").environ.get("DSV41_KV_FP8_PAIR", "1") == "1"
_PAIRS = __import__("os").environ.get("DSV41_IDXW_PAIRS", "1") == "1"  # whole-pair writer plan (attn_front)
IDX_SPARE_TILE = {}  # kb -> spare tile index of the FP8 idx caches (set by the runtime under DSV41_IDXW_DGE=hw)


def idx_rec_offsets(keys: np.ndarray, kb: int) -> np.ndarray:
    """[8] key indices (OOB: skipped) -> [8, 2] int32: the key's code byte offset b REC + col and its fp32 scale
    element offset (b REC + 128 kb) / 4 + col in the record cache [NB, REC = 132 kb] (b = key // kb, col = key % kb).
    OOB keys stay OOB (the scatters skip them)."""
    keys = np.asarray(keys, np.int64)
    rec = 132 * kb
    b, col = keys // kb, keys % kb
    if _PAIR:  # contract v1.1: codes [kb/2 pairs][128 d][2]: key col at pair col // 2, byte col % 2, d stride 2
        code = b * rec + (col // 2) * 256 + col % 2
    else:
        code = b * rec + col
    scale = (b * rec + 128 * kb) // 4 + col
    oob = keys >= OOB
    sp = IDX_SPARE_TILE.get(kb)
    if sp is not None:  # DSV41_IDXW_DGE=hw: no OOB skip in the writer: OOB rows write the spare last tile
        code = np.where(oob, sp * rec, code)
        scale = np.where(oob, (sp * rec + 128 * kb) // 4, scale)
    else:
        code = np.where(oob, OOB, code)
        scale = np.where(oob, OOB, scale)
    assert code.max() < 2 ** 31
    if not _PAIRS:
        return np.stack([code, scale], 1).astype(np.int32)
    out = np.zeros((len(keys), 8), np.int64)
    out[:, 0], out[:, 1] = code, scale
    valid = np.nonzero(~oob)[0]
    sp_row = (sp if sp is not None else 0) * rec  # unused slots: the spare tile's first pair row
    out[:, 2], out[:, 3], out[:, 4:6] = sp_row, -1, 1
    if len(valid):
        kv = keys[valid]
        k0 = int(kv.min())
        stp = 1 if kb == 32 else 2
        t0 = int(valid[0])
        s = k0 % 2
        assert np.array_equal(kv, k0 + np.arange(len(kv))) and np.array_equal(valid, t0 + stp * np.arange(len(kv))), (keys, kb)
        combos = [(0, 1, 0), (0, 1, 1)] if kb == 32 else [(a, 2, b) for a in (0, 1) for b in (0, 1)]
        out[0, 3] = combos.index((t0, stp, s))
        npair = (s + len(kv) + 1) // 2
        for j in range(5):
            if j < npair:
                P = k0 // 2 + j
                key0 = 2 * P
                b_, col_ = key0 // kb, key0 % kb
                out[j, 2] = b_ * rec + (col_ // 2) * 256
                for e in range(2):
                    i = 2 * j + e - s
                    out[j, 4 + e] = 0 if 0 <= i < len(kv) else 1
    return out.astype(np.int32)


# ---------------- embeddings / engram ----------------
class Tables:
    def __init__(self):
        self.embed = st_memmap("embed.weight")  # [V, H] uint16 (bf16 bits)
        self.eng_w = [st_memmap(f"layers.{L}.engram.embed.weight") for L in ENGRAM]  # [N, 256] uint8 (e4m3fn)
        self.eng_s = [st_memmap(f"layers.{L}.engram.embed.scale") for L in ENGRAM]  # [N, 8] uint8 (e8m0)
        # e4m3fn byte -> fp32 lookup, e8m0 byte -> fp32
        self.f8 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
        self.e8 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e8m0fnu).float().numpy()

    def prefetch_engram(self, background: bool = True):
        """perf: read the engram tables (196 GB, randomly row-gathered every step) once sequentially so they sit in
        the page cache (a cold row costs ~0.4-1 ms a table lookup; posix_fadvise WILLNEED did not populate it). One
        reader per node is enough (the page cache is shared by every rank process); runs in a daemon thread."""
        import os
        import threading

        def _read():
            buf = bytearray(64 << 20)
            for m in self.eng_w + self.eng_s:
                fd = os.open(m.filename, os.O_RDONLY)
                try:
                    off, end = m.offset, m.offset + m.size * m.itemsize
                    while off < end:
                        n = os.preadv(fd, [memoryview(buf)[:min(len(buf), end - off)]], off)
                        if n <= 0:
                            break
                        off += n
                finally:
                    os.close(fd)

        if background:
            threading.Thread(target=_read, daemon=True, name="engram-prefetch").start()
        else:
            _read()

    def embed_rows(self, ids) -> np.ndarray:
        """[n, H] uint16 bf16 bits."""
        return np.asarray(self.embed[np.asarray(ids, dtype=np.int64)])

    def engram_rows(self, e: int, hash_ids: np.ndarray) -> np.ndarray:
        """hash_ids [n, 24] -> [n, 6144] uint16 bf16 bits (dequantized fp8 * ue8m0, exact in bf16)."""
        idx = hash_ids.reshape(-1).astype(np.int64)
        w = self.f8[np.asarray(self.eng_w[e][idx])]  # [n*24, 256]
        s = self.e8[np.asarray(self.eng_s[e][idx])]  # [n*24, 8]
        v = (w.reshape(-1, 8, 32) * s[:, :, None]).reshape(hash_ids.shape[0], -1).astype(np.float32)
        return torch.from_numpy(v).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


class SlotHash:
    """Per-slot engram n-gram hashing (model.py NgramHashState, batch 1, CPU)."""

    def __init__(self, max_seq_len: int, tokenizer=None):
        sys.path.insert(0, _paths.hf_inference())
        sys.path.insert(0, _paths.ref_dir())
        import engram as E
        import model as M
        from transformers import AutoTokenizer
        cfg = json.load(open(_paths.hf_inference() + "/config.json"))
        cfg.update(max_batch_size=1, max_seq_len=max_seq_len, vision_n_layers=0)
        args = M.ModelArgs(**cfg)
        cache = _paths.store() + "/engram_token_map.npy"
        import os
        if os.path.exists(cache):  # the compressed token map takes ~1 min to build; build once, share
            tm = np.load(cache)
            E.build_compressed_token_map = lambda _tok: (tm.tolist(), int(tm.max()) + 1)
            tok = None
        else:
            tok = tokenizer or AutoTokenizer.from_pretrained(MODEL)
            tm_list, _ = E.build_compressed_token_map(tok)
            np.save(cache, np.asarray(tm_list, dtype=np.int64))
        layout = E.EngramLayout.from_args(args)
        with torch.device("cpu"):
            self.state = E.NgramHashState(args, layout, tok)

    def hashes(self, ids, start_pos: int) -> np.ndarray:
        """ids [n] tokens at positions start_pos .. -> [n, 2, 24] int64 table rows."""
        x = torch.as_tensor(np.asarray(ids, dtype=np.int64)).view(1, -1)
        return self.state(x, start_pos)[0].numpy()
