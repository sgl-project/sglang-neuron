# SPDX-License-Identifier: Apache-2.0
"""Ergo's KV: the model's own caches hold it, paged by SGLang's allocator (the plan in serve/PAGING.md, stage A).

The prefill segments and the decode step write and read the same per-rank caches (serve/layout.CacheGeometry): the
global layers' K / V stores ``kst`` / ``vst`` [16, NPAGE, 1024, 128], indexed by SGLang's page id (page = one
16384-token chunk = one 1024-row block on every rank), the local layers' rings ``kr`` / ``vr`` [48, RPD, 1024, 128],
indexed by the request row (slot = req_pool_idx - 1), bf16, plus the page-attached ``tails`` [48, NPAGE, 2, 512, 128]
(page P: the K / V of the last 512 positions of each rank's block of the chunk page P holds, the carry the next chunk's
device 0 reads as its halo; every prefill segment call writes it in place, 12 MiB a page a rank). A page therefore
holds everything a later chunk resumes from, so a radix prefix hit shares pages by reference: the request's page table
points at the cached pages and its prefill starts at the first chunk past them (docs/model-recipes/ergo.md "Prefix cache /
HiCache").

SGLang's allocator owns the pages: page size 16384 (launch.kv_page_size), --max-total-tokens = NSLOT x MAXC pages
(``CacheGeometry.pool_tokens``), so the allocator hands out pages 1 .. NSLOT MAXC and never page 0, its reserved
padding page, which is the kernels' write sink and every page table's pad entry (NPAGE = the allocator's pages + 1;
``configure_kv_cache`` checks both). The token pool SGLang sees is an accounting pool of one minimal layer on the host
(``ErgoAccountingPool``): the graphs read the page ids from ``req_to_token`` and the KV from the stores, never from
SGLang's buffers. SGLang's request pool has exactly NSLOT = --max-running-requests rows (the rings are per row).

A freed request row goes back to SGLang only once every step launched before its free has retired (GLM's
``GkSlotFence``, reused as it is): its ring is row-indexed. Freed pages follow SGLang's own allocator rules (the
platform's allocator stages a PD decode's freed pages behind the launches that may still write them; an aggregated
server runs its launches in order).

On a PD server the same pool, on either role, registers the model's caches as its NIXL KV regions (``pd_regions``,
one entry per layer of the stores and the rings, in models/ergo/pd/placement's order; every item one 256 KiB block: a
store page or a ring slot; the tails stay on the prefill, and a decode, whose step never reads them, allocates none)
and publishes the Ergo layout with this rank's geometry, so the handoff (models/ergo/pd/handoff) writes a prompt's
pages page to page (store rows, prefill page P -> decode page P') and its ring row to row. A prefill keeps
the request's row and pages until the transfer has finished; a decode takes its row and pages when it preallocates,
before any WRITE into them (--disaggregation-decode-extra-slots 0: every row is a slot).

HiCache: the pool's device info names the Ergo host pool (serve/hicache.py) over the 80 page-first regions of a page
(the stores' 32 layers and the tails' 48), so SGLang's host tier moves whole pages, tails included."""
from __future__ import annotations

import functools
import logging

from sglang_neuron.models.ergo.serve.layout import PAGE, SINK_PAGE, CacheGeometry

logger = logging.getLogger(__name__)

# the accounting pool's head: one layer of one KV head of this width; no graph reads it
_ACCOUNTING_HEAD_DIM = 8
_SLOT_FENCE = {"fence": None}


def slot_fence():
    """This process's slot fence (configure_kv_cache installs it), or None."""
    return _SLOT_FENCE["fence"]


def pool_tokens(geo: CacheGeometry, page_size: int) -> int:
    """Tokens of SGLang's pool (--max-total-tokens): NSLOT x MAXC + HEADROOM_PAGES pages of 16384 tokens."""
    if int(page_size) != PAGE:
        raise ValueError(f"SGLang's page is {page_size} tokens: the Ergo stores are paged by the {PAGE}-token chunk "
                         "(launch.kv_page_size)")
    return geo.pool_tokens


def check_allocator(allocator, geo: CacheGeometry) -> None:
    """SGLang's allocator hands out exactly the stores' pages 1 .. NPAGE - 1: never the sink page 0, nor past NPAGE."""
    pages = int(getattr(allocator, "num_pages", -1))
    if pages != geo.npage - 1:
        raise ValueError(f"SGLang's allocator holds {pages} pages; the Ergo stores hold {geo.npage - 1} past the "
                         "sink page 0")
    free = getattr(allocator, "free_pages", None)
    if free is not None and len(free):
        lo, hi = int(free.min()), int(free.max())
        if lo <= SINK_PAGE or hi >= geo.npage:
            raise ValueError(f"SGLang's allocator hands out pages {lo} .. {hi}; the Ergo stores take 1 .. "
                             f"{geo.npage - 1} (page {SINK_PAGE} is the sink)")


def accounting_kv_spec():
    """The graphs' KV spec: no layer reads SGLang's pool."""
    from sglang_neuron.mem_cache.kv_cache import KVSpec

    return KVSpec(layers=[])


@functools.lru_cache(maxsize=None)
def accounting_pool_cls():
    """The accounting pool class: the platform's MHA pool kind with one host block of its one layer (one class a
    process: SGLang checks the pool's type)."""
    from sglang_neuron.mem_cache.memory_pool import NeuronMHATokenToKVPoolKind

    from sglang_neuron.models.ergo.pd import placement as pd_placement

    class ErgoAccountingPool(NeuronMHATokenToKVPoolKind):
        """SGLang's token accounting over one minimal layer; the KV is the model's caches, which a PD role registers
        as its regions (``pd_regions``) with their layer ids and the Ergo layout tag (models/ergo/pd)."""

        # sglang_patches.pd_kv_layer_ids publishes get_kv_layer_ids; the Ergo KV handoff names pd_kv_layout
        publishes_kv_layer_ids = True
        pd_kv_layout = pd_placement.ERGO_KV_LAYOUT
        # (caches, geo) once bind_caches has run
        _ergo = None

        def _create_buffers(self) -> None:
            """One block of the one layer's K and V, on the host: nothing reads or writes them, and a [tokens, ...]
            buffer pair would hold every slot's context in HBM for nothing."""
            import torch

            k_shape, shape = self.get_kv_buffer_shape()
            self.k_buffer = [torch.zeros((1, *k_shape[1:]), dtype=self.store_dtype, device="cpu")]
            self.v_buffer = [torch.zeros((1, *shape[1:]), dtype=self.store_dtype, device="cpu")]

        def bind_caches(self, caches: dict, geo: CacheGeometry, rank: int) -> None:
            """Register the model's ``caches`` of rank ``rank`` as this pool's PD regions and publish the rank's layout
            for the PD handoff (pd.placement.publish_layout, which models/ergo/pd/handoff carries to the KV
            manager)."""
            self._ergo = (caches, geo)
            pd_placement.publish_layout(self, geo, rank)

        def get_contiguous_buf_infos(self):
            from sglang_neuron.backend.device_io import device_address

            if self._ergo is None:
                raise RuntimeError("the Ergo pool registers the model's caches for its PD KV transfer, and none are "
                                   "bound to it (serve/pools.configure_kv_cache binds them)")
            return pd_regions(self._ergo[0], self._ergo[1], device_address)

        def get_kv_layer_ids(self):
            return pd_placement.entry_layer_ids()

        def get_device_pool_infos(self):
            """HiCache's device info: the Ergo host pool over the caches' page regions (serve/hicache.py), not the
            accounting buffers."""
            from sglang_neuron.models.ergo.serve import hicache

            if self._ergo is None:
                raise RuntimeError("HiCache backs the model's caches, and none are bound to the Ergo pool "
                                   "(serve/pools.configure_kv_cache binds them)")
            return hicache.device_pool_infos(self, self._ergo[0])

    return ErgoAccountingPool


def pd_regions(caches: dict, geo: CacheGeometry, address_of) -> tuple:
    """(ptrs, lens, item_lens) of a rank's PD KV regions over the model's caches, in pd.placement's entry order: each
    layer of kst, vst, kr, vr, every item 256 KiB (pd.placement.BLOCK_BYTES): item P of a store entry is SGLang page
    P, item s of a ring entry ring slot s. ``address_of(tensor)`` is
    a tensor's device address (``device_io.device_address``)."""
    from sglang_neuron.models.ergo.pd import placement as pd_placement

    ptrs, lens = [], []
    for key in pd_placement.ENTRY_CACHES:
        stack = caches[key]
        if not stack.is_contiguous():
            raise ValueError(f"the Ergo cache {key} {tuple(stack.shape)} is not contiguous")
        base, layer_bytes = int(address_of(stack)), stack.stride(0) * stack.element_size()
        for layer in range(stack.shape[0]):
            ptrs.append(base + layer * layer_bytes)
            lens.append(layer_bytes)
    expected = pd_placement.entry_bytes(geo)
    if lens != expected:
        raise ValueError(f"the Ergo caches hold {len(lens)} layer regions of {sorted(set(lens))} bytes; the geometry "
                         f"{geo} registers {len(expected)} of {sorted(set(expected))}")
    return ptrs, lens, [pd_placement.BLOCK_BYTES] * len(ptrs)


def store_page_views(caches: dict) -> list:
    """The 32 per-layer page-first views of the stores (kst's 16 layers, then vst's), each [NPAGE, 1024 x 128]: the
    paged KV buffers a later HiCache / radix stage hands SGLang (one 256 KiB page a layer)."""
    return [caches[key][layer].reshape(caches[key].shape[1], -1) for key in ("kst", "vst")
            for layer in range(caches[key].shape[0])]


def _zeros(shape, dtype, device):
    """A zero tensor filled slice by slice on a Neuron device (models/glm52/layout/decode/gk_kv_cache._zeros: a whole
    zero fill takes several times the tensor's bytes while it runs)."""
    import torch

    if torch.device(device).type == "cpu":
        return torch.zeros(shape, dtype=dtype, device=device)
    tensor = torch.empty(shape, dtype=dtype, device=device)
    for i in range(shape[0]):
        tensor[i].zero_()
    return tensor


ALL_CACHES = ("kst", "vst", "kr", "vr", "tails")


def allocate_caches(geo: CacheGeometry, device, keys=ALL_CACHES) -> dict:
    """The rank's caches ``keys`` (the module docstring), zeroed on ``device``: {kst, vst, kr, vr} and, where a
    prefill graph writes it, the tails pool (a PD decode's step never reads it and the handoff does not send it)."""
    import torch

    shapes = geo.shapes()
    return {k: _zeros(shapes[k], torch.bfloat16, device) for k in ALL_CACHES if k in keys}


def describe(geo: CacheGeometry, keys=ALL_CACHES) -> str:
    """The caches' sizes for the ``[ergo] caches`` log line."""
    b = geo.cache_bytes(keys)
    gib = 1 << 30
    tails = (f"tails {b['tails'] / gib:.2f} GiB ({b['tails'] / geo.npage / (1 << 20):.1f} MiB x NPAGE {geo.npage})"
             if "tails" in b else "no tails")
    page = sum(v for k, v in b.items() if k in ("kst", "vst", "tails")) / geo.npage
    return (f"stores {(b['kst'] + b['vst']) / gib:.2f} GiB, {tails}, rings {(b['kr'] + b['vr']) / gib:.2f} GiB; "
            f"{geo.bytes_per_rank(keys) / gib:.2f} GiB a rank, a page {page / (1 << 20):.0f} MiB a rank")


#: Debug: the cache slot a request takes whenever it is free (a check of slot-dependent decode rounding).
FORCE_SLOT_ENV = "SGLANG_NEURON_ERGO_FORCE_SLOT"


def force_slot(req_pool, geo: CacheGeometry) -> None:
    """With ``SGLANG_NEURON_ERGO_FORCE_SLOT=<g>``, a request takes cache slot g (request row g + 1) whenever that row
    is free: the row is moved to the end of the pool's free rows that its alloc takes from (the head for SGLang's
    decode pool, which takes from the front, the tail for the others) before each alloc of one row."""
    import os

    raw = os.environ.get(FORCE_SLOT_ENV)
    if not raw:
        return
    slot = int(raw)
    if not 0 <= slot < geo.nslot:
        raise ValueError(f"{FORCE_SLOT_ENV}={raw}: the caches hold slots 0 .. {geo.nslot - 1}")
    row = slot + 1
    front = type(req_pool).__name__.startswith("Decode")
    inner = req_pool.alloc

    def alloc(reqs):
        need = sum(1 for r in reqs if not r.kv.holds_kv)
        free = req_pool.free_slots
        if need == 1 and row in free:
            rest = [r for r in free if r != row]
            req_pool.free_slots = [row] + rest if front else rest + [row]
        return inner(reqs)

    req_pool.alloc = alloc
    logger.warning("[ergo] %s=%d: every request takes cache slot %d when it is free (a debug setting)",
                   FORCE_SLOT_ENV, slot, slot)


def configure_kv_cache(configurator, host, *, pre_model_load_memory: int):
    """SGLang's request pool of the NSLOT request rows and its paged token pool (NSLOT x MAXC pages of 16384 tokens),
    over the accounting pool and the platform's allocator; allocates the model's caches on the device (the stores at
    NPAGE = those pages + 1) and binds them into both graphs (``host.bind_caches``)."""
    import torch
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigResult
    from sglang.srt.platforms import current_platform
    from sglang.srt.runtime_context import get_schedule

    from sglang_neuron.model_executor.runtime_init import neuron_device
    from sglang_neuron.models.glm52.decode.pools import GkSlotFence

    schedule = get_schedule()
    running = schedule.max_running_requests
    if running is None:
        raise ValueError("the Ergo caches hold --max-running-requests cache slots; launch with --max-running-requests")
    geo = CacheGeometry(nslot=int(running), context=int(host.hf_config.context_len))
    page = int(schedule.page_size)
    tokens = pool_tokens(geo, page)
    stated = schedule.max_total_tokens
    if stated is not None and int(stated) != tokens:
        raise ValueError(f"--max-total-tokens {stated}: the Ergo pool is its {geo.nslot} request rows at the "
                         f"{geo.context}-token context, {geo.pool_pages} pages of {PAGE}, {tokens} tokens; launch "
                         f"without it or with {tokens}")
    req_pool = configurator._build_req_to_token_pool(max_num_reqs=geo.nslot)
    rows = int(req_pool.size) + int(getattr(req_pool, "pre_alloc_size", 0) or 0)
    if rows != geo.nslot:
        raise ValueError(f"SGLang sized the request pool at {rows} rows for {geo.nslot} cache slots; the cache slots "
                         "are the request rows (a PD decode: launch with --disaggregation-decode-extra-slots 0)")
    # rank=None: GLM's fence logs each request's slot on its rank 0 under a [glm52] tag; the Ergo slot is in the
    # runtime's own log line instead
    _SLOT_FENCE["fence"] = GkSlotFence(req_pool, None)
    device = neuron_device()
    keys = host.cache_keys()
    caches = allocate_caches(geo, device, keys)
    host.bind_caches(caches, geo)
    logger.info("[ergo] caches: %d slots x %d tokens (NPAGE %d of %d tokens, NS %d, RPD %d): %s", geo.nslot,
                geo.context, geo.npage, PAGE, geo.ns, geo.rpd, describe(geo, keys))
    pool = accounting_pool_cls()(
        tokens, page_size=page, dtype=torch.bfloat16, head_num=1, head_dim=_ACCOUNTING_HEAD_DIM, layer_num=1,
        device=configurator.device, enable_memory_saver=False, start_layer=0, end_layer=0)
    # a PD role registers the caches as its KV regions (models/ergo/pd); an aggregated server never reads them
    pool.bind_caches(caches, geo, host.ergo_rank())
    from sglang_neuron.models.ergo.pd import checksum

    if checksum.directory():
        checksum.bind(caches, host.ergo_rank())
    force_slot(req_pool, geo)
    allocator = current_platform.get_paged_allocator_cls()(
        tokens, page_size=page, dtype=torch.bfloat16, device=configurator.device, kvcache=pool, need_sort=True)
    check_allocator(allocator, geo)
    return KVCacheConfigResult(
        max_total_num_tokens=tokens, max_running_requests=geo.nslot, full_max_total_num_tokens=None,
        swa_max_total_num_tokens=None, req_to_token_pool=req_pool, token_to_kv_pool=pool,
        token_to_kv_pool_allocator=allocator, memory_pool_config=None)
