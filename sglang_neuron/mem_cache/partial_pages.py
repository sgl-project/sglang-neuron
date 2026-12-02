# SPDX-License-Identifier: Apache-2.0
"""Partial-page entries beside the chunk-keyed radix tree (``mem_cache/chunk_keyed_tree``): a prompt's partial last page,
kept at a finer block granularity than the tree's whole pages.

The tree keys whole pages (its page is the prefill chunk). A model whose prefill can resume at any multiple of a
smaller block B inside a page (Ergo: B = 1024, the per-device checkpoint granularity of its tails) keeps, for a
prompt of L tokens, its partial last page as one entry: the page id, owned by the entry, and the prompt's tokens of
that page up to ``floor(L mod page / B) B``, keyed under the prompt's whole pages before it.

- **Key:** the digest of the tokens before the page (``prefix_digest``: the whole pages a tree match covers, with the
  request's extra key), then the page's blocks. A later prompt whose tree match ends at the same page boundary with
  the same tokens looks up its next tokens there and gets the longest entry whose blocks are a prefix of them.
- **Ownership:** an entry owns its page outright (the allocator's page, out of the tree). A hit never shares it: the
  hitting request copies the blocks it reuses into a page of its own (copy-on-write on the device), so an entry is
  never written after insertion and is never locked; it can be dropped (its page freed) at any time.
- **Capacity:** at most ``max_entries``; the least recently used entry goes first, and the tree's eviction frees
  entries before tree pages (a partial page is worth at most one page of prefill).

Pure Python (no SGLang, no torch), so the CPU tests cover it; ``chunk_keyed_tree.ChunkKeyedRadixCache`` wires it
into SGLang's match, release and eviction."""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np


def prefix_digest(tokens: Sequence[int], length: int, extra_key=None) -> bytes:
    """A digest of ``tokens[:length]`` and the request's extra key (the tree's own key parts)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(extra_key).encode())
    h.update(int(length).to_bytes(8, "little"))
    h.update(np.asarray(tokens[:length], dtype=np.int64).tobytes())
    return h.digest()


def block_digests(tokens: Sequence[int], start: int, nblocks: int, block: int) -> tuple:
    """Digests of the ``nblocks`` blocks of ``block`` tokens from ``start``."""
    arr = np.asarray(tokens[start:start + nblocks * block], dtype=np.int64)
    if arr.size != nblocks * block:
        raise ValueError(f"{arr.size} tokens for {nblocks} blocks of {block} from {start}")
    return tuple(hashlib.blake2b(arr[i * block:(i + 1) * block].tobytes(), digest_size=16).digest()
                 for i in range(nblocks))


@dataclass
class PartialEntry:
    prefix: bytes           # prefix_digest of the whole pages before the entry's page
    blocks: tuple           # block_digests of the page's first len(blocks) blocks
    page: int               # the allocator page the entry owns

    @property
    def nblocks(self) -> int:
        return len(self.blocks)


@dataclass(frozen=True)
class PartialHit:
    page: int               # the entry's page (the copy-on-write source)
    nblocks: int            # blocks of it the prompt reuses


class PartialPageCache:
    """The entries (module docstring). ``free_page(page)`` returns an entry's page to the allocator."""

    def __init__(self, block: int, page_tokens: int, max_entries: int, free_page: Callable[[int], None]):
        if block <= 0 or page_tokens % block:
            raise ValueError(f"a {page_tokens}-token page is not whole blocks of {block}")
        self.block, self.page_tokens, self.max_entries = int(block), int(page_tokens), int(max_entries)
        self._free_page = free_page
        self._entries: "OrderedDict[int, PartialEntry]" = OrderedDict()     # by page, LRU order (oldest first)
        self.stats = {"inserted": 0, "hits": 0, "hit_blocks": 0, "evicted": 0, "replaced": 0, "dropped": 0}

    # ---------------------------------------------------------------- queries
    def __len__(self) -> int:
        return len(self._entries)

    def pages(self) -> list:
        return list(self._entries)

    def held_tokens(self) -> int:
        """Tokens of the allocator the entries hold (whole pages)."""
        return len(self._entries) * self.page_tokens

    def lookup(self, prefix: bytes, tokens: Sequence[int], start: int, max_blocks: int) -> Optional[PartialHit]:
        """The longest entry under ``prefix`` whose blocks are a prefix of ``tokens[start:]``, at most ``max_blocks``
        of them (a prompt reuses at most its tokens but the last). Marks the entry used."""
        max_blocks = min(int(max_blocks), self.page_tokens // self.block)
        if max_blocks <= 0 or not self._entries:
            return None
        cands = [e for e in self._entries.values() if e.prefix == prefix]
        if not cands:
            return None
        avail = min(max_blocks, max(e.nblocks for e in cands), (len(tokens) - start) // self.block)
        if avail <= 0:
            return None
        want = block_digests(tokens, start, avail, self.block)
        best, best_n = None, 0
        for e in cands:
            n = 0
            for a, b in zip(e.blocks, want):
                if a != b:
                    break
                n += 1
            if n > best_n:
                best, best_n = e, n
        if best is None:
            return None
        self._entries.move_to_end(best.page)
        self.stats["hits"] += 1
        self.stats["hit_blocks"] += best_n
        return PartialHit(best.page, best_n)

    # ---------------------------------------------------------------- updates
    def insert(self, prefix: bytes, blocks: tuple, page: int) -> bool:
        """Offer ``page`` holding ``blocks`` after ``prefix``. Returns whether the cache took the page (then it owns
        it; else the caller frees it as usual): not when an entry already covers these blocks (the same or a longer
        prompt), and an entry whose blocks are a prefix of these is replaced (its page freed)."""
        if not blocks or self.max_entries <= 0:
            return False
        if int(page) in self._entries:
            raise ValueError(f"page {page} is already a partial entry's")
        for e in [e for e in self._entries.values() if e.prefix == prefix]:
            if e.blocks[:len(blocks)] == blocks:          # covered already
                self._entries.move_to_end(e.page)
                self.stats["dropped"] += 1
                return False
            if blocks[:e.nblocks] == e.blocks:            # this one extends it
                self._drop(e.page)
                self.stats["replaced"] += 1
        while len(self._entries) >= self.max_entries:
            self._drop(next(iter(self._entries)))
            self.stats["evicted"] += 1
        self._entries[int(page)] = PartialEntry(prefix, tuple(blocks), int(page))
        self.stats["inserted"] += 1
        return True

    def evict(self, tokens: int) -> int:
        """Drop least recently used entries until ``tokens`` are freed (whole pages) or none is left; returns the
        tokens freed."""
        freed = 0
        while freed < int(tokens) and self._entries:
            self._drop(next(iter(self._entries)))
            self.stats["evicted"] += 1
            freed += self.page_tokens
        return freed

    def clear(self, free: bool = True) -> None:
        """Drop every entry; ``free=False`` when the allocator is reset with them (a cache flush)."""
        if free:
            for page in list(self._entries):
                self._drop(page)
        self._entries.clear()

    def _drop(self, page: int) -> None:
        self._entries.pop(int(page))
        self._free_page(int(page))


@dataclass(frozen=True)
class PartialResume:
    """A partial hit the tree hands the model runtime for a request's first forward (``PENDING``, by request row):
    the forward [cached, ..) resumes at ``start``, its own page ``own_page`` of chunk cached // page first taking the
    blocks below ``start`` from ``src_page`` (copy-on-write)."""

    cached: int
    start: int
    src_page: int
    own_page: int


# request row -> PartialResume, set at the first forward's allocation (chunk_keyed_tree.maybe_hand_to_session) and
# taken by the runtime's prefill of that forward; the tree drops a row's entry when the row is released
PENDING: dict = {}
