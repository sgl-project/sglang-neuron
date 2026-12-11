# SPDX-License-Identifier: Apache-2.0
"""SGLang HiCache host tier (L2) of the dsv41cp prefill stores, the way Hy4 does it (sglang_neuron models/hy4/kv.py
Hy4HostPool): the platform's NeuronPagedHostPool over a [pages, rows_per_page, width] view of each of this rank's 28
store tensors (PrefillEngineCP.store_regions(): win0-19, cmp2_0-2, idx2_0-2, cmp1, idx1). A host page is this rank's
rows of one SGLang page (512 tokens = layout.GRANULE; 204,800 B a rank); the page id is the pool page on every rank, so
HiCache's indices pass untranslated and every rank moves its own share with the runtime's batch DMA (TransferEngine).
Write-through, eviction, prefix-hit reload: SGLang's HiRadixCache. Nothing in the hand-off is cached: win_tail /
dspark_win / carry_r2 are recomputed by every final call.

Wiring (dsv41serve): bind_engine(engine) once the stores exist (configure_kv_cache),
and the accounting pool's

    def neuron_host_pool(self, *, page_size, host_size, pool_label="kv"):
        from dsv41cp.hicache import host_pool_for
        return host_pool_for(self, page_size=page_size, host_size=host_size, pool_label=pool_label)

which sglang_neuron.mem_cache.mla_host_pool.build_kv_host_pool dispatches to; launch with --enable-hierarchical-cache
--hicache-ratio 4 --hicache-write-policy write_through."""
from __future__ import annotations

import functools

from dsv41cp import layout as L

_ENGINE = [None]


def bind_engine(engine) -> None:
    """The PrefillEngineCP whose stores the host pool mirrors (after build_stores)."""
    if engine.stores is None:
        raise RuntimeError("build_stores() before binding the HiCache host pool")
    _ENGINE[0] = engine


def store_views(engine) -> list:
    """[pages, rows_per_page, width] views of the stores, in store_regions() order (contiguous, page-major)."""
    return [t.view(engine.pages, rpp, t.shape[1]) for t, rpp in engine.store_regions().values()]


def page_bytes(engine) -> int:
    """Bytes one SGLang page of this rank's stores holds (204,800 for bf16 stores)."""
    return sum(v[0].numel() * v.element_size() for v in store_views(engine))


@functools.lru_cache(maxsize=None)
def dsv41_host_pool_cls():
    from sglang_neuron.mem_cache.host_pool import NeuronPagedHostPool

    class DSv41HostPool(NeuronPagedHostPool):
        def __init__(self, kv_pool, engine, *, host_to_device_ratio, host_size, page_size: int, layout: str,
                     allocator_type, pool_label: str = "kv"):
            if page_size != L.GRANULE:
                raise ValueError(f"HiCache's {page_size}-token page is not dsv41cp's {L.GRANULE}-token store page")
            views = store_views(engine)
            super().__init__(views, dtype=views[0].dtype, page_size=page_size, layer_num=1,
                             device_capacity_tokens=kv_pool.size, start_layer=0, end_layer=0,
                             host_to_device_ratio=host_to_device_ratio, host_size=host_size, layout=layout,
                             allocator_type=allocator_type, pool_label=pool_label, device_page_limit=engine.pages,
                             load_layer=0, unit=page_size)

    return DSv41HostPool


def host_pool_for(kv_pool, *, page_size, host_size, pool_label="kv"):
    """The accounting pool's neuron_host_pool body: SGLang's --hicache-ratio / --hicache-size and layout."""
    from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
    from sglang.srt.runtime_context import get_memory

    engine = _ENGINE[0]
    if engine is None:
        raise RuntimeError("dsv41cp HiCache: bind_engine(engine) before the host pool is built")
    memory = get_memory()
    return dsv41_host_pool_cls()(
        kv_pool, engine, host_to_device_ratio=memory.hicache_ratio,
        host_size=memory.hicache_size if host_size is None else host_size, page_size=page_size,
        layout=memory.hicache_mem_layout, allocator_type=hybrid_pool_assembler._get_allocator_type(),
        pool_label=pool_label)
