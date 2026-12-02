# SPDX-License-Identifier: Apache-2.0
"""Radix-cache backend ``neuron-chunk``: SGLang's unified radix tree with the prefill chunk as its page
(sglang_patches.chunk_keyed_tree has the launch side and the trade against the default tree).

On the prefill chunk grid (sglang_patches.prefill_chunk_grid) a cold prompt runs the forwards [0, C), [C, 2C), ...
With C as the tree page, ``RadixKey.page_aligned`` floors every match, insert and dedup to whole chunks, so the tree
holds only KV written by whole on-grid forwards and a hit at kC replays the cold prompt's own forwards from kC, over the
same KV bits. The allocator keeps its own KV page. A PD decode keys its own per-rank ``--chunked-prefill-size`` and
pairs only with prefills whose chunk divides it (sglang_patches.decode_radix_prefill_chunks).

A hybrid SSM model (a recurrent state per request beside its KV) is keyed too when its prefill graph writes the state
each forward ends with into the tracking slot SGLang's batch names (``ModelSpec.chunk_state_checkpoints``, upstream's
mamba extra buffer). Every forward then ends on a chunk boundary, so upstream's mamba component donates an exact
checkpoint for every chunk the tree keys, frees it with its node, and copies it into a hitting request's slot; the hit
restarts from it over the shared KV pages as the cold prompt's own next forward did.

Inserts stop at the prompt's last whole chunk (``insert_cap``): upstream's finish insert also takes the outputs, and a
chunk they complete would hold KV from a partial forward and decode steps, not from one cold forward. Every insert
reaches ``checkpoint_into_tree`` (through ``UnifiedRadixCache.checkpoint`` or the streaming session). Upstream sources
are md5-pinned against SGLang 43881a7 (``_SOURCES_MD5``) and checked before the backend registers.

Partial pages (``set_partial_policy``, a model whose prefill resumes inside a page: Ergo's resume program): beside the
tree, a ``partial_pages.PartialPageCache`` keeps each released prompt's partial last page at the model's block
granularity. SGLang never sees them as a prefix: a request's match stays whole pages, and its first forward starts
on the page grid as before. At that forward's allocation (``maybe_hand_to_session``, after the request has its row
and pages) the tree looks up the entry under the matched pages; on a hit the model's policy decides whether the
forward resumes past the entry's blocks, and the hit goes to the model runtime (``partial_pages.PENDING``, by request
row) with the entry's page as the copy-on-write source of the request's own page; ``cached_tokens`` counts it. The
release (``claim_kv_row`` marks it, ``checkpoint_into_tree`` acts) offers the prompt's partial last page to the
entries, which then own it: the request's protected prefix moves past it so the release does not free it. Entries
count as evictable (the idle pool check, admission) and the tree's eviction frees them first.

A decode tail (``set_decode_tail_tokens``, a PD decode whose handoff needs the page of the prompt's last token to
arrive from the prefill: Ergo's ring rides that page's send): every match leaves that many tokens at the key's end
unmatched (through upstream's own SWA reprefill limit, ``swa_reprefill_tail_tokens``), so a hit never covers the
prompt's last page."""

from __future__ import annotations

import dataclasses
import logging

from sglang.srt.mem_cache.registry import create_unified_radix_cache, register_radix_cache_backend
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

from sglang_neuron import serving_policy
from sglang_neuron.mem_cache import partial_pages
from sglang_neuron.sglang_patches import decode_radix_prefill_chunks, prefill_chunk_grid, source_guard
from sglang_neuron.sglang_patches.chunk_keyed_tree import BACKEND

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class PartialPolicy:
    """A model's partial-page rule: ``block`` tokens a resume step, at most ``max_entries`` entries, and
    ``accept(cached, start, end)``: whether a forward of [cached, end) after a whole-page match at ``cached``
    resumes at ``start`` (the end of a partial hit's blocks) instead of computing from ``cached``."""

    block: int
    max_entries: int
    accept: object


_PARTIAL_POLICY = None
_DECODE_TAIL_TOKENS = 0
_DEBUG = __import__("os").environ.get("SGLANG_NEURON_PARTIAL_DEBUG", "0") == "1"   # log offers, lookups, evictions


def set_partial_policy(policy) -> None:
    """Install (or, with None, remove) this process's partial-page rule (the model runtime does, at start)."""
    global _PARTIAL_POLICY
    _PARTIAL_POLICY = policy


def partial_policy():
    return _PARTIAL_POLICY


def set_decode_tail_tokens(tokens: int) -> None:
    """Make every match of this process's tree leave the key's last ``tokens`` tokens unmatched (0: upstream's own
    limit only). The model runtime of a PD decode sets it at start."""
    global _DECODE_TAIL_TOKENS
    _DECODE_TAIL_TOKENS = max(0, int(tokens))


def decode_tail_tokens() -> int:
    return _DECODE_TAIL_TOKENS

# The factory relies on create_unified_radix_cache using params.page_size as the tree page and, off HiCache, host-pool
# retraction and the external linker, attaching nothing else. The subclass relies on checkpoint_into_tree inserting
# [cache_protected_len, up_to), floored to the tree page, and leaving the rest to the release that follows.
_SOURCES_MD5 = {
    ("sglang.srt.mem_cache.registry", "create_unified_radix_cache"): "552f1ddd17921e92404871131f77c5b7",
    ("sglang.srt.mem_cache.unified_radix_cache", "UnifiedRadixCache.checkpoint_into_tree"):
        "4082530bb41b73ce76ed16c2e1531de1",
    # every insert, on release and at chunked checkpoints, reaches checkpoint_into_tree through it
    ("sglang.srt.mem_cache.unified_radix_cache", "UnifiedRadixCache.checkpoint"): "53beecb5431a8eff61c3b55894579d80",
    ("sglang.srt.mem_cache.common", "release_kv_cache"): "288de87ca4a5923c41b5dd0557935694",
    ("sglang.srt.mem_cache.common", "checkpoint_kv_cache"): "5449f01fe3e2e37a7d63c29de1b48623",
    # partial pages: the release asks claim_kv_row first, then checkpoints, then frees [cache_protected_len, owned)
    # (release_kv_cache, above); every new extend's request reaches maybe_hand_to_session after its row is written,
    # before the batch's cached_tokens are counted (prepare_for_extend)
    ("sglang.srt.mem_cache.allocation", "alloc_for_extend"): "4ba2a0e23f9f45312fee5470e6284b9f",
    ("sglang.srt.managers.schedule_batch", "ScheduleBatch.prepare_for_extend"): "ad6020388d228a2e9d48e2f92e7c03cf",
    # the decode tail: every match key's limit is len - swa_reprefill_tail_tokens (then any max_prefix_len)
    ("sglang.srt.mem_cache.common", "_req_radix_key"): "06537cd4b740f3cb416258650acd671f",
    ("sglang.srt.mem_cache.unified_radix_cache", "UnifiedRadixCache.swa_reprefill_tail_tokens"):
        "5e66681f8b38edc63dce0d679c636cd9",
    # every child key of every tree comes from it (bytes_child_keys)
    ("sglang.srt.mem_cache.radix_cache", "RadixKey.child_key_at"): "4d00027e907187a307b16a56b7d722a2",
}
# a child key of a page this long or longer is the page's token bytes (bytes_child_keys)
BYTES_KEY_MIN_PAGE = 1024


def bytes_child_keys() -> None:
    """Key a tree node's children by the page's int64 token bytes, not a tuple of its tokens, for pages of
    BYTES_KEY_MIN_PAGE tokens or more (this tree's: one prefill chunk). Upstream builds and hashes a tuple of the
    chunk's tokens at every node of every insert and match walk; a chunked prompt's every chunk checkpoints its whole
    prefix (Scheduler.stash_chunked_request), so a 1M prompt's late chunks spent ~300 ms of the scheduler's next-batch
    selection in those walks, ahead of the next chunk's launch (the device then idled between chunks). Bytes compare
    equal exactly when the tokens do, so the tree is the same; every child key of every tree in the process comes from
    this one method. Smaller pages (and bigram keys) keep upstream's tuples."""
    from array import array

    from sglang.srt.mem_cache.radix_cache import RadixKey

    orig = RadixKey.child_key_at
    if getattr(orig, "_neuron_bytes_key", False):
        return

    def child_key_at(self, offset: int, page_size: int = 1):
        if page_size < BYTES_KEY_MIN_PAGE or self.is_bigram:
            return orig(self, offset, page_size)
        if offset < 0 or offset + page_size > len(self):
            raise IndexError(
                f"RadixKey child range out of bounds: offset={offset}, "
                f"page_size={page_size}, len={len(self)}"
            )
        seg = self.token_ids[offset: offset + page_size]
        if not (isinstance(seg, array) and seg.typecode == "q"):
            seg = array("q", seg)
        plain = seg.tobytes()
        if self.cache_salt is not None:
            return ((self.extra_key, self.cache_salt), plain)
        return plain if self.extra_key is None else (self.extra_key, plain)

    child_key_at._neuron_bytes_key = True
    child_key_at.__wrapped__ = orig       # the pin check (register_backend, every registration) reads upstream's source
    RadixKey.child_key_at = child_key_at


def insert_cap(tree, req, up_to: int) -> int:
    """Where ``req``'s insert into ``tree`` ends: its prompt's last whole chunk, so no partial chunk or decode KV enters
    the tree. Never below ``cache_protected_len``, which can pass that chunk (a retracted request matching its outputs,
    or a match on another request's longer prompt): upstream asserts an insert covers it and frees only past it."""
    page = int(tree.page_size)
    return min(int(up_to), max(len(req.origin_input_ids) // page * page, int(req.kv.cache_protected_len)))


class ChunkKeyedRadixCache(UnifiedRadixCache):
    """SGLang's unified radix tree with the prefill chunk as its page. Inserts stop at ``insert_cap``; the KV past it
    is released like any KV not inserted. With a partial-page policy, the partial-page entries beside it (module
    docstring)."""

    _partial = None

    def swa_reprefill_tail_tokens(self, req=None) -> int:
        """Upstream's SWA tail, or the decode tail (``set_decode_tail_tokens``) where that is longer."""
        return max(int(super().swa_reprefill_tail_tokens(req) or 0), _DECODE_TAIL_TOKENS)

    def checkpoint_into_tree(self, req, *, up_to: int, **kwargs) -> None:
        super().checkpoint_into_tree(req, up_to=insert_cap(self, req, up_to), **kwargs)
        if getattr(req, "_partial_release", False):
            self._offer_partial(req)

    # ------------------------------------------------------------------ partial pages
    def _partials(self):
        """The partial-page entries, built on first use when the process has a policy (None without one)."""
        policy = _PARTIAL_POLICY
        if policy is None or self.disable or int(policy.max_entries) <= 0:
            return None
        if self._partial is None:
            self._partial = partial_pages.PartialPageCache(int(policy.block), int(self.page_size),
                                                           int(policy.max_entries), self._free_partial_page)
        return self._partial

    def _free_partial_page(self, page: int) -> None:
        import torch

        ps = int(self.page_size)
        self.token_to_kv_pool_allocator.free(torch.arange(page * ps, (page + 1) * ps, dtype=torch.int64))

    def _row_page(self, row: int, position: int) -> int:
        return int(self.req_to_token_pool.req_to_token[row, position]) // int(self.page_size)

    def claim_kv_row(self, req) -> bool:
        # the release's first call: its checkpoint (if any) is the final insert, which offers the partial page
        claimed = super().claim_kv_row(req)
        if not claimed:
            req._partial_release = True
        return claimed

    def _offer_partial(self, req) -> None:
        """The release's insert: offer the prompt's partial last page (its whole blocks) to the entries. If they take
        it, the request's protected prefix moves past that page, so the release frees only what follows it."""
        req._partial_release = False
        cache = self._partials()
        if cache is None or req.kv.req_pool_idx is None:
            return
        ps, block = int(self.page_size), int(cache.block)
        tokens = req.origin_input_ids
        full, rem = divmod(len(tokens), ps)
        nblocks = rem // block
        owned = int(req.owned_kv_len())
        if nblocks == 0 or owned < full * ps + nblocks * block or int(req.kv.cache_protected_len) > full * ps:
            return
        page = self._row_page(req.kv.req_pool_idx, full * ps)
        prefix = partial_pages.prefix_digest(tokens, full * ps, req.extra_key)
        blocks = partial_pages.block_digests(tokens, full * ps, nblocks, block)
        took = cache.insert(prefix, blocks, page)
        if _DEBUG:
            logger.info("[partial] offer len %d full %d blocks %d page %d -> %s (entries %d)", len(tokens), full,
                        nblocks, page, took, len(cache))
        if took:
            req.kv.protect_prefix(min(owned, (full + 1) * ps))

    def maybe_hand_to_session(self, req) -> None:
        super().maybe_hand_to_session(req)
        if getattr(req, "_partial_looked_up", False):
            return          # a later forward of the request (the hit is its first forward's)
        req._partial_looked_up = True
        row = req.kv.req_pool_idx
        partial_pages.PENDING.pop(row, None)
        cache = self._partials()
        if cache is None or row is None:
            return
        ps, block = int(self.page_size), int(cache.block)
        cached, end = int(req.prefix_len), int(req.extend_end)
        tokens = req.full_untruncated_fill_ids
        if cached % ps or end <= cached:
            return
        # at most the prompt's tokens but the last (SGLang's own match rule), inside the forward
        max_blocks = (min(len(tokens) - 1, end - 1) - cached) // block
        prefix = partial_pages.prefix_digest(tokens, cached, req.extra_key)
        hit = cache.lookup(prefix, tokens, cached, max_blocks)
        if _DEBUG:
            logger.info("[partial] lookup cached %d end %d max_blocks %d entries %d -> %s", cached, end, max_blocks,
                        len(cache), None if hit is None else (hit.nblocks, hit.page))
        if hit is None:
            return
        start = cached + hit.nblocks * block
        if not _PARTIAL_POLICY.accept(cached, start, end):
            return
        partial_pages.PENDING[row] = partial_pages.PartialResume(cached=cached, start=start, src_page=hit.page,
                                                                 own_page=self._row_page(row, cached))
        # the forward reuses the hit's blocks: counted as cached once (prepare_for_extend adds the matched pages)
        req.cached_tokens += start - cached

    def on_release(self, req, *, checkpointed: bool) -> None:
        super().on_release(req, checkpointed=checkpointed)
        req._partial_release = False
        row = req.kv.req_pool_idx
        pending = partial_pages.PENDING.get(row)
        if pending is not None:
            partial_pages.PENDING.pop(row, None)

    def evictable_size(self) -> int:
        cache = self._partial
        return super().evictable_size() + (cache.held_tokens() if cache is not None else 0)

    def full_evictable_size(self) -> int:
        cache = self._partial
        return super().full_evictable_size() + (cache.held_tokens() if cache is not None else 0)

    def _evict_partials(self, params):
        """Free partial entries (least recently used first) toward ``params.num_tokens``; returns (tokens freed,
        the params left for the tree)."""
        cache = self._partial
        want = int(getattr(params, "num_tokens", 0) or 0)
        if cache is None or want <= 0 or not len(cache):
            return 0, params
        freed = cache.evict(want)
        if _DEBUG:
            logger.info("[partial] evicted %d tokens for %d (entries left %d)", freed, want, len(cache))
        return freed, dataclasses.replace(params, num_tokens=max(want - freed, 0))

    def _partials_last(self) -> bool:
        """Whether eviction takes the tree's pages before the partial entries: with HiCache a whole page the tree
        evicts stays on the host tier (a later hit loads it back), while an evicted partial entry is lost, and its
        session's next turn then reruns the page's blocks as a whole chunk (at 1M: a 16K chunk at tier 64 instead of
        a resume span). SGLANG_NEURON_PARTIAL_EVICT_LAST=0 / 1 overrides; default on with HiCache attached."""
        import os
        flag = os.environ.get("SGLANG_NEURON_PARTIAL_EVICT_LAST", "").strip()
        if flag in ("0", "1"):
            return flag == "1"
        return getattr(self, "cache_controller", None) is not None

    def evict(self, params):
        if self._partials_last() and self._partial is not None:
            want = int(getattr(params, "num_tokens", 0) or 0)
            result = super().evict(params)
            short = want - int(result.num_tokens_evicted)
            if short > 0:
                freed, _ = self._evict_partials(dataclasses.replace(params, num_tokens=short))
                result.num_tokens_evicted += freed
            return result
        freed, rest = self._evict_partials(params)
        result = super().evict(rest)
        result.num_tokens_evicted += freed
        return result

    def evict_for_alloc(self, params, *, allocation_reclaim_satisfied=None):
        if self._partials_last() and self._partial is not None:
            want = int(getattr(params, "num_tokens", 0) or 0)
            result = super().evict_for_alloc(params, allocation_reclaim_satisfied=allocation_reclaim_satisfied)
            short = want - int(result.num_tokens_evicted)
            if short > 0:
                freed, _ = self._evict_partials(dataclasses.replace(params, num_tokens=short))
                result.num_tokens_evicted += freed
            return result
        freed, rest = self._evict_partials(params)
        result = super().evict_for_alloc(rest, allocation_reclaim_satisfied=allocation_reclaim_satisfied)
        result.num_tokens_evicted += freed
        return result

    def reset(self) -> None:
        super().reset()
        if self._partial is not None:
            # the allocator is reset with the tree: the entries' pages are free already
            self._partial.clear(free=False)
        partial_pages.PENDING.clear()


def build(ctx):
    """The backend factory: SGLang's unified radix tree for ``ctx`` (a TreeCacheBuildContext) keyed on this
    scheduler's prefill chunk, or on a PD decode its own per-rank chunk. Refuses a disabled radix cache, a pool other
    than plain KV (or an SSM pool of a model that keeps chunk state checkpoints), a scheduler off the prefill chunk
    grid, and a chunk that is not whole KV pages."""
    # fail closed: sglang_patches.chunk_keyed_tree.validate_launch and the platform already refuse these launches
    if ctx.disable_radix_cache:
        raise ValueError(f"--radix-cache-backend {BACKEND} with the radix cache disabled: the backend builds a tree, "
                         "and the launch asks for none")
    # a model whose prefill graph writes its recurrent state into SGLang's tracking slot at every forward's end
    # (ModelSpec.chunk_state_checkpoints) has an exact checkpoint at every chunk boundary, so its SSM pool is keyed too
    ssm_unkept = ctx.is_hybrid_ssm and not serving_policy.current().chunk_state_checkpoints
    pools = [name for name, on in (("a hybrid SWA pool", ctx.is_hybrid_swa), ("an SSM pool", ssm_unkept),
                                   ("a DSA pool", ctx.is_dsa)) if on]
    if pools:
        raise ValueError(f"--radix-cache-backend {BACKEND} keys a plain KV pool only, not {' or '.join(pools)}"
                         + (" of a model whose prefill keeps no state checkpoints at chunk boundaries" if ssm_unkept
                            else ""))
    chunk = (decode_radix_prefill_chunks.tree_chunk() if serving_policy.current().decode_radix_prefill_chunks
             else prefill_chunk_grid.grid_unit())
    if chunk is None:
        raise ValueError(f"--radix-cache-backend {BACKEND} on a scheduler that does not keep the prefill chunk grid: "
                         "the tree keys the chunks every prefill forward is cut to, and this scheduler cuts none")
    kv_page = int(ctx.params.token_to_kv_pool_allocator.page_size)
    if chunk % kv_page:
        raise ValueError(f"--radix-cache-backend {BACKEND}: the chunk ({chunk} tokens) is not a whole number of KV "
                         f"pages of {kv_page}; launch with a --chunked-prefill-size that is a multiple of {kv_page}")
    logger.info("[neuron] the radix tree keys whole prefill chunks of %d tokens (KV page %d)", chunk, kv_page)
    # copies, so SGLang's own context and params stay untouched
    params = dataclasses.replace(ctx.params, page_size=chunk)
    return create_unified_radix_cache(dataclasses.replace(ctx, params=params), cache_class=ChunkKeyedRadixCache)


def register_backend() -> None:
    """Check the pins and register ``build`` as backend ``neuron-chunk`` (once per process: SGLang refuses a second
    registration)."""
    source_guard.check_targets(_SOURCES_MD5, __name__)
    bytes_child_keys()
    register_radix_cache_backend(BACKEND, build)
