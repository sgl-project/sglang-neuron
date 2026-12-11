"""Host-side pieces of the prefill: token embedding rows, Engram n-gram hashing + table rows (both pure lookups,
done per rank for its own rows from the memory-mapped checkpoint), the chunk plan, and the LM head."""
from __future__ import annotations

import json
import os
import sys
import types

import numpy as np
import torch

from dsv41pf import paths as _paths
from dsv41pf.weights import Ckpt

INFERENCE = _paths.hf_inference()
BUCKETS = (2048, 4096, 8192, 16384)
TAIL = 128


def load_cfg():
    return json.load(open(os.path.join(INFERENCE, "config.json")))


def _e4m3fn_lut():
    return torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float().numpy()


ENGRAM_THREADS = int(os.environ.get("DSV41PF_ENGRAM_THREADS", "0"))
_POOLS = {}


def _eg_pool():
    if "g" not in _POOLS:
        from concurrent.futures import ThreadPoolExecutor
        _POOLS["g"] = ThreadPoolExecutor(max_workers=max(1, ENGRAM_THREADS), thread_name_prefix="eg")
    return _POOLS["g"]


def _eg_bg():
    if "b" not in _POOLS:
        from concurrent.futures import ThreadPoolExecutor
        _POOLS["b"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="egbg")
    return _POOLS["b"]


class HostTables:
    def __init__(self, ck: Ckpt, cfg: dict, tokenizer=None, cache_dir=None):
        self.cfg = cfg
        self.embed = ck.memmap("embed.weight")  # [V, 10240] bytes (bf16 rows)
        self.eg_layers = list(cfg["engram_layer_ids"])
        self.eg_w = [ck.memmap(f"layers.{L}.engram.embed.weight") for L in self.eg_layers]  # [rows, 256] e4m3fn
        self.eg_s = [ck.memmap(f"layers.{L}.engram.embed.scale") for L in self.eg_layers]  # [rows, 8] e8m0
        self.lut = _e4m3fn_lut()
        self._hash = None
        self._tok = tokenizer
        self.cache_dir = cache_dir

    # -- embeddings ------------------------------------------------------------------------------------------------
    def embed_rows(self, ids: np.ndarray) -> torch.Tensor:
        """[n] token ids -> [n, 5120] bf16."""
        rows = np.ascontiguousarray(self.embed[ids])  # [n, 10240] uint8
        return torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16).reshape(len(ids), -1)

    # -- engram ----------------------------------------------------------------------------------------------------
    def _hasher(self):
        if self._hash is None:
            sys.path.insert(0, INFERENCE)
            from engram import EngramLayout, NgramHashState  # noqa: E402

            c = self.cfg
            args = types.SimpleNamespace(**c)
            args.max_batch_size, args.max_seq_len = 1, 8
            layout = EngramLayout.from_args(args)
            tok = self._tok
            if tok is None:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(_paths.model_dir())
            st = NgramHashState(args, layout, tok)
            self._hash = (st.multipliers.numpy(), st.primes.numpy(), st.offsets.numpy(), st.token_map.numpy(),
                          int(st.pad_id), layout.max_ngram_size)
        return self._hash

    def engram_hashes(self, ids: np.ndarray, pos: np.ndarray | None = None) -> np.ndarray:
        """NgramHashState.forward(start_pos 0, no mask) -> [len(pos), n_layers, 24] int64 table rows of the
        positions `pos` (default all): each needs only the 3 tokens before it."""
        mult, primes, offsets, tmap, pad, nmax = self._hasher()
        if pos is None:
            pos = np.arange(len(ids))
        pos = np.asarray(pos, dtype=np.int64)
        toks = []
        for shift in range(nmax):
            src_pos = pos - shift
            t = tmap[ids[np.clip(src_pos, 0, len(ids) - 1)]]
            toks.append(np.where(src_pos >= 0, t, pad))
        tokens = np.stack(toks, -1)  # [n, nmax]
        prod = tokens[:, None, :] * mult[None]  # [P, nl, nmax]
        rolling = prod[..., 0]
        hs = []
        for i in range(1, nmax):
            rolling = np.bitwise_xor(rolling, prod[..., i])
            hs.append(rolling[..., None] % primes[None, :, i - 1])
        out = np.concatenate(hs, -1) + offsets[None]
        if ENGRAM_THREADS > 0 and out.ndim == 3 and out.shape[1] > 1:  # start layer 1's rows now (engram_rows(1) joins)
            r1 = out[:, 1]
            self._eg_prefetch = (r1, _eg_bg().submit(self._engram_rows_mt, 1, r1))
        return out

    def engram_rows(self, li: int, rows: np.ndarray) -> torch.Tensor:
        """table rows [n, 24] of engram layer index li -> [n, 6144] bf16 (fp8 x e8m0 per 32, as the reference).
        DSV41PF_ENGRAM_THREADS=N (default 0 = off): the row gathers (latency-bound page-cache reads of the 92 GB tables)
        run on N threads, and engram_hashes starts layer 1's rows in the background (joined here); same bytes out."""
        if ENGRAM_THREADS > 0:
            pf = getattr(self, "_eg_prefetch", None)
            if li == 1 and pf is not None and pf[0] is rows:
                self._eg_prefetch = None
                return pf[1].result()
            return self._engram_rows_mt(li, rows)
        return self._engram_rows_1(li, rows)

    def _engram_rows_mt(self, li: int, rows: np.ndarray) -> torch.Tensor:
        flat = rows.reshape(-1)
        order = np.argsort(flat, kind="stable")
        src = flat[order]
        w = np.empty((flat.size, 256), dtype=np.uint8)
        s = np.empty((flat.size, 8), dtype=np.uint8)
        k = max(1, min(ENGRAM_THREADS, flat.size // 256))
        cuts = np.linspace(0, flat.size, k + 1).astype(np.int64)

        def part(a, b):
            w[order[a:b]] = self.eg_w[li][src[a:b]]
            s[order[a:b]] = self.eg_s[li][src[a:b]]
        list(_eg_pool().map(lambda ab: part(*ab), zip(cuts[:-1], cuts[1:])))
        v = self.lut[w].reshape(flat.size, 8, 32) * np.ldexp(np.float32(1), s.astype(np.int32) - 127)[..., None]
        return torch.from_numpy(v.reshape(rows.shape[0], -1)).to(torch.bfloat16)

    def _engram_rows_1(self, li: int, rows: np.ndarray) -> torch.Tensor:
        flat = rows.reshape(-1)
        order = np.argsort(flat, kind="stable")
        w = np.empty((flat.size, 256), dtype=np.uint8)
        s = np.empty((flat.size, 8), dtype=np.uint8)
        w[order] = self.eg_w[li][flat[order]]
        s[order] = self.eg_s[li][flat[order]]
        v = self.lut[w].reshape(flat.size, 8, 32) * np.ldexp(np.float32(1), s.astype(np.int32) - 127)[..., None]
        return torch.from_numpy(v.reshape(rows.shape[0], -1)).to(torch.bfloat16)


def plan_chunks(P: int, tail: int = TAIL, start: int = 0):
    """[(S, n)]: encoder chunks from `start` (a prefix-cache hit; a multiple of 2048) (n a bucket, S a multiple of
    2048); the last chunk holds positions [P - tail, P)."""
    assert start % 2048 == 0 and start <= max(0, P - tail)
    out, S = [], start
    while P - S > BUCKETS[-1]:
        m = min(BUCKETS[-1], (P - tail - S) // 2048 * 2048)
        b = max(x for x in BUCKETS if x <= m)
        out.append((S, b))
        S += b
    out.append((S, min(x for x in BUCKETS if x >= P - S)))
    return out


HEAD_THREADS = int(os.environ.get("DSV41PF_HEAD_THREADS", "1"))


class Head:
    """Final norm + LM head on the host (fp32, as model.ParallelHead)."""

    def __init__(self, ck: Ckpt):
        self.w = ck.get("head.weight").float()  # [V, 5120] fp32 (the reference's fp32 head)
        self.norm = ck.get("norm.weight").float()

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """x: [5120] (hc_pre output, bf16) -> fp32 [V]."""
        from dsv41pf.ops import rmsnorm

        h = rmsnorm(x.view(1, -1).to(torch.bfloat16), self.norm)
        # the [1, 5120] x [5120, 129280] fp32 GEMV reads 2.6 GB: ~200 ms on the 1 thread torchrun / SGLang leave a rank
        # (profile: 0.20 s of a 0.97 s final). DSV41PF_HEAD_THREADS=N (default 1 = unchanged): N threads, capped
        # at the rank's CPU affinity; the thread count is fixed per process, so the logits stay call-to-call identical.
        nt = min(HEAD_THREADS, len(os.sched_getaffinity(0)))
        if nt <= 1:
            return (h.float() @ self.w.t()).view(-1)
        old = torch.get_num_threads()
        torch.set_num_threads(nt)
        try:
            return (h.float() @ self.w.t()).view(-1)
        finally:
            torch.set_num_threads(old)
