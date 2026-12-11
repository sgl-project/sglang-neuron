"""Cross-request prefix cache of the prefill's per-layer compressed state (HiCache-like host tier).

What a later request needs to continue a context at a 2048 boundary L (everything else is recomputed):
  * compressed KV / index keys of L2, L8, L14 (rows [0, L/2)) and of L20 (rows [0, L)), the replicated device caches;
  * the window KV of positions [L-128, L) of each encoder layer L0..19 (the next chunk's priors);
  * the token ids (engram hashes, prefix matching). No compressor carry: L is even.
The decoder tail is always recomputed (it runs on the last rows of the prompt).

Host tier: the cache rows are cut in blocks of 1024 rows; rank r keeps blocks b with b % 64 == r (so a save copies
1/64 of the new rows per rank, in parallel). Restore: every rank uploads its blocks and one world all-gather per
region rebuilds the replicated device cache. The window tails (2.6 MB) are kept whole on every rank.
A session's state stays resident in the device caches until another session's prefill overwrites them; then the
next hit restores from the host tier. Every rank makes the same decisions (same ids, same store contents).

Token-keyed use (engine.prefill(key=..., upto=...), the SGLang PD runtime): entries are keyed by the request id; every
entry also keeps the window tails at each chunk boundary it passed (``bnds``), indexed by a chain hash of its
2048-token blocks, so a new request reuses the longest cached prefix of any entry at such a boundary (``begin``).
An in-flight entry (a request between chunk calls) is never evicted; abort() drops it.
"""
from __future__ import annotations

import hashlib
import os
import time
from collections import OrderedDict

import numpy as np
import torch

BLK = 1024
HB = 2048  # token block of the prefix hash chain


def chain_hashes(ids, upto):
    """[h(ids[:2048]), h(ids[:4096]), ...] up to `upto` tokens (whole blocks)."""
    ids = np.asarray(ids, dtype=np.int64)
    out, h = [], b""
    for b in range(min(upto, len(ids)) // HB):
        h = hashlib.blake2b(h + ids[b * HB:(b + 1) * HB].tobytes(), digest_size=16).digest()
        out.append(h)
    return out


class _Entry:
    def __init__(self):
        self.ids = None
        self.L = 0
        self.tails = None  # 20 host [128, 512] bf16
        self.blocks = {}  # (region, block) -> host [BLK, W] (this rank's blocks only)
        self.nbytes = 0
        self.bnds = {}  # boundary B (a multiple of 2048, <= L) -> 20 host window tails at B (token-keyed use)
        self.inflight = False
        self.hit = 0  # the prefix reused at the request's first call
        self.src = None  # (key, B) of the entry whose blocks were reused (device residency shortcut)


class PrefixCache:
    def __init__(self, eng, budget_gb=None):
        self.e = eng
        self.store = OrderedDict()  # session -> _Entry (LRU order)
        self.resident = None  # (session, L) whose rows are in the device caches
        self.budget = int(float(budget_gb or os.environ.get("DSV41PF_PC_GB", "6")) * 2 ** 30)  # host bytes a rank
        self.stats = {"hits": 0, "misses": 0, "restores": 0}
        self.index = {}  # chain hash of ids[:B] -> (key, B)

    # ---- regions of the device state ------------------------------------------------------------------------
    def _regions(self):
        e = self.e
        out = []
        for j in range(len(e.comp2)):
            out.append((f"c2_{j}", "comp2", j, 2))
            out.append((f"k2_{j}", "idxk2", j, 2))
        if e.comp1 is not None:
            out += [("c1", "comp1", None, 1), ("k1", "idxk1", None, 1)]
        return out

    def _get(self, attr, j):
        t = getattr(self.e, attr)
        return t[j] if j is not None else t

    def _set(self, attr, j, v):
        if j is not None:
            getattr(self.e, attr)[j] = v
        else:
            setattr(self.e, attr, v)

    # ---- lookup / restore -----------------------------------------------------------------------------------
    def lookup(self, session, ids, P, tail):
        """(start, priors): the reusable prefix length and the encoder layers' window tails at it."""
        ent = self.store.get(session)
        if ent is None or ent.L == 0 or ent.L > max(0, P - tail) or len(ids) < ent.L or \
                not np.array_equal(ent.ids[:ent.L], ids[:ent.L]):
            self.stats["misses"] += 1
            return 0, [None] * 20
        self.store.move_to_end(session)
        src_ok = ent.src is not None and self.resident is not None and self.resident[0] == ent.src[0] and \
            ent.L <= min(ent.src[1], self.resident[1])  # the reused entry's rows [0, L) are on the device
        if self.resident != (session, ent.L) and not src_ok:
            self._restore(ent)
        self.resident = (session, ent.L)
        ent.src = None
        self.stats["hits"] += 1
        dev = self.e.dev
        return ent.L, [t.to(dev) for t in ent.tails]

    def drop(self, session):
        ent = self.store.pop(session, None)
        if ent is not None:
            self._unindex(session, ent)
        if self.resident and self.resident[0] == session:
            self.resident = None

    # ---- token-keyed requests -------------------------------------------------------------------------------
    def find(self, ids, limit):
        """(key, B) of the longest indexed prefix of ids with B <= limit (host only), or (None, 0)."""
        hs = chain_hashes(ids, limit)
        for b in range(len(hs), 0, -1):
            hit = self.index.get(hs[b - 1])
            if hit is None:
                continue
            key, B = hit
            ent = self.store.get(key)
            if ent is not None and ent.L >= B and B in ent.bnds and np.array_equal(ent.ids[:B], np.asarray(ids[:B])):
                return key, B
        return None, 0

    def begin(self, key, ids, P, tail):
        """A request's first call: its in-flight entry, seeded with the longest cached prefix of any entry (the
        reused blocks are shared, not copied). Returns the hit (tokens)."""
        src, B = self.find(ids, max(0, P - tail))  # (may be this key's own finished entry: a re-sent request)
        ent = _Entry()
        ent.inflight = True
        if src is not None:
            s = self.store[src]
            self.store.move_to_end(src)
            for (name, b), blk in s.blocks.items():
                ratio = 2 if name.startswith(("c2", "k2")) else 1
                if b * BLK < B // ratio:  # the blocks holding rows [0, B / ratio) (one may straddle B: harmless,
                    ent.blocks[(name, b)] = blk  # the rows past B are rewritten before they are read)
            ent.nbytes = sum(x.numel() * x.element_size() for x in ent.blocks.values())
            ent.tails = s.bnds[B]
            ent.bnds = {B: s.bnds[B]}
            ent.src = (src, B)
            self.stats["hits"] += 1
        else:
            self.stats["misses"] += 1
        ent.ids = np.array(ids[:B], dtype=np.int64)
        ent.L = ent.hit = B
        resident = self.resident
        self.drop(key)
        if ent.src is not None and ent.src[0] == key and resident and resident[0] == key:
            self.resident = resident  # the device rows are still this request's
        self.store[key] = ent
        self._index(key, ent)
        return B

    def prefix_len(self, ids, tail):
        return self.find(ids, max(0, len(ids) - tail))[1]

    def _index(self, key, ent):
        if not ent.bnds:
            return
        hs = chain_hashes(ent.ids, max(ent.bnds))
        for B in ent.bnds:
            self.index[hs[B // HB - 1]] = (key, B)

    def _unindex(self, key, ent):
        if not ent.bnds:
            return
        hs = chain_hashes(ent.ids, max(ent.bnds))
        for B in ent.bnds:
            if self.index.get(hs[B // HB - 1], (None,))[0] == key:
                del self.index[hs[B // HB - 1]]

    def _restore(self, ent):
        e, D, world, rank = self.e, self.e.D, self.e.world, self.e.rank
        self.stats["restores"] += 1
        for name, attr, j, ratio in self._regions():
            cache = self._get(attr, j)
            rows = ent.L // ratio
            nblk = -(-rows // BLK)
            per = -(-nblk // world)
            nb = 1
            while nb < per:
                nb *= 2
            nb = min(nb, cache.shape[0] // (world * BLK))
            assert nb * world * BLK >= rows, (name, rows, cache.shape)
            W = cache.shape[1]
            local = torch.zeros(nb, BLK, W, dtype=cache.dtype)
            for i in range(nb):
                b = rank + world * i
                blk = ent.blocks.get((name, b))
                if blk is not None:
                    local[i] = blk
            fn = lambda c, x, nb=nb, W=W: _restore_prog(e.comm, c, x, nb, W, world)  # noqa: E731
            e._run(f"pc_restore_{W}_{nb}_{cache.shape[0]}", fn, cache, local.to(e.dev))  # in place

    # ---- save -----------------------------------------------------------------------------------------------
    def save(self, session, ids, L, snap, bnds=None, inflight=False):
        e, world, rank = self.e, self.e.world, self.e.rank
        ent = self.store.get(session)
        if ent is not None and ent.L <= L and np.array_equal(ent.ids[:ent.L], ids[:ent.L]):
            old = ent.L  # extend: the blocks below the old prefix are still valid (a block that straddles it is
        else:           # recopied)
            if ent is not None:
                self._unindex(session, ent)
            ent, old = _Entry(), 0
        for name, attr, j, ratio in self._regions():
            cache = self._get(attr, j)
            r0, r1 = old // ratio, L // ratio
            for b in range(r0 // BLK, -(-r1 // BLK)):
                if b % world != rank:
                    continue
                a = b * BLK
                blk = cache[a:a + BLK].to("cpu", copy=True) if a + BLK <= cache.shape[0] else None
                if blk is not None:
                    if (name, b) not in ent.blocks:
                        ent.nbytes += blk.numel() * blk.element_size()
                    ent.blocks[(name, b)] = blk
        ent.tails = [t.to("cpu", copy=True) for t in snap[:20]]
        ent.ids = np.array(ids[:L], dtype=np.int64)
        ent.L = L
        if bnds is not None:  # token-keyed: the window tails at the chunk boundaries passed, and at L
            ent.bnds.update({B: t for B, t in bnds.items() if B <= L})
            ent.bnds[L] = ent.tails
            ent.inflight = inflight
        self.store[session] = ent
        self._index(session, ent)
        self.store.move_to_end(session)
        self.resident = (session, L)
        self._evict()

    def _evict(self):
        """LRU eviction on a rank-independent size (cached tokens x bytes a token / world), so every rank evicts the
        same sessions (hits must agree: a restore is a collective)."""
        per_tok = sum((512 + 128) * 2 // ratio for _, _, _, ratio in self._regions()[::2]) / max(1, self.e.world)
        tot = sum(x.L * per_tok for x in self.store.values())
        for s in [k for k in self.store]:  # LRU order; in-flight requests stay
            if tot <= self.budget or len(self.store) <= 1:
                break
            x = self.store[s]
            if x.inflight:
                continue
            self.drop(s)
            tot -= x.L * per_tok


def _restore_prog(comm, cache, local, nb, W, world):
    """local [nb, BLK, W] (this rank's blocks b = rank + world i) -> cache rows [0, nb world BLK) in block order."""
    g = comm.world_gather(local.reshape(nb * BLK, W), 0)  # [world * nb * BLK, W], rank-major
    g = g.view(world, nb, BLK, W).permute(1, 0, 2, 3).reshape(nb * world * BLK, W)  # block b = i * world + r
    cache[: nb * world * BLK].copy_(g)  # in place (input mutation)
    return g[:1]
