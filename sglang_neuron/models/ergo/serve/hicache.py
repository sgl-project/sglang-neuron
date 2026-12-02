# SPDX-License-Identifier: Apache-2.0
"""Ergo's HiCache host tier (``--enable-hierarchical-cache`` on the chunk-keyed tree): the platform's Neuron host pool
(mem_cache/host_pool.NeuronPagedHostPool: pinned host regions, whole pages moved by the runtime's batch DMA after
the graphs launched before the copy) over the Ergo caches' page-first views.

An SGLang page P (one 16384-token chunk) is, on every rank, block P of each of these 80 regions, 256 KiB each, 20 MiB
a page:

- ``kst`` / ``vst`` [16, NPAGE, 1024, 128]: the 16 global layers' K and V rows of the chunk (2 x 16 regions);
- ``tails`` [48, NPAGE, 2, 512, 128]: the 48 local layers' tails checkpoint of the chunk (48 regions), which the next
  chunk's device 0 reads as its halo. A page backed up and loaded again therefore resumes a later prefill exactly as
  the page that was evicted would have.

The local rings are per request row and never cached (a hit always runs the prompt's last chunk, which rebuilds the
ring), so they have no host copy. Page 0, the sink, is never moved (the host pool refuses it).

SGLang's assembler picks the host pool class from the device pool's buffer info (hybrid_pool_assembler
.get_mha_host_pool_cls, which the platform's host_pool.host_pool_cls wraps): the Ergo pool's info
(``buffer_info_cls``) is SGLang's MHABufferInfo naming its own class (``neuron_host_pool``) and carrying the 80
regions. Its K / V buffers are the store views, described as 1 head of 8 elements a token (a page row is 16384 tokens
of 8 elements), so upstream code that reads them sees the page geometry it expects.

``page_regions`` and ``page_byte_ranges`` are torch only, so the CPU tests check the byte ranges a page moves."""
from __future__ import annotations

import functools
from typing import List

from sglang_neuron.models.ergo.serve.layout import N_GLOBAL, N_LOCAL, PAGE, STORE_PAGE_BYTES, TAILS_PAGE_BYTES

# the region order: K stores, V stores, tails (pd/placement registers the stores alone, in the same order)
REGION_KEYS = ("kst", "vst", "tails")
REGIONS = 2 * N_GLOBAL + N_LOCAL


def page_regions(caches: dict) -> list:
    """The 80 page-first views [NPAGE, 131072] (bf16) a page moves through: kst's 16 layers, vst's 16, then tails' 48
    (each a view of the cache: block P of every view is SGLang page P)."""
    out = []
    for key in REGION_KEYS:
        stack = caches[key]
        out += [stack[layer].reshape(stack.shape[1], -1) for layer in range(stack.shape[0])]
    if len(out) != REGIONS:
        raise ValueError(f"the Ergo caches give {len(out)} page regions, not {REGIONS}")
    return out


def region_page_bytes() -> List[int]:
    """Bytes of one page of each region, in ``page_regions`` order."""
    return [STORE_PAGE_BYTES] * (2 * N_GLOBAL) + [TAILS_PAGE_BYTES] * N_LOCAL


def page_byte_ranges(regions: list, page: int) -> list:
    """``(region, byte offset in the region's storage, bytes)`` of SGLang page ``page`` in each region: what a host
    tier copies for that page (the platform's host pool addresses a region's page d at storage offset + d x page
    bytes)."""
    out = []
    for r, t in enumerate(regions):
        if not 0 <= int(page) < t.shape[0]:
            raise ValueError(f"page {page} outside the regions' {t.shape[0]} pages")
        nbytes = t[0].numel() * t.element_size()
        out.append((r, (t.storage_offset() + int(page) * t.stride(0)) * t.element_size(), nbytes))
    return out


@functools.lru_cache(maxsize=None)
def host_pool_cls():
    """The Ergo host pool class (one a process): the platform's paged host pool over ``page_regions``."""
    from sglang_neuron.mem_cache.host_pool import NeuronPagedHostPool

    class ErgoHostPool(NeuronPagedHostPool):
        """HiCache's host copy of the Ergo pages: one pinned host region per page region (the module docstring), a
        host page one SGLang page of every region. L2 only (no remote DRAM tier: validated on the MHA pool)."""

        remote_dram_tier = False

        def __init__(self, buffer_info, host_to_device_ratio, host_size, page_size, layout, pin_memory=True,
                     device="cpu", allocator_type="default", *, device_capacity_tokens, start_layer, end_layer,
                     draft_buffer_infos=(), write_back_staging=None, pool_label: str = "kv", **_unused):
            if draft_buffer_infos or write_back_staging is not None:
                raise ValueError("the Ergo host pool keeps no draft KV and no write-back staging")
            if int(page_size) != PAGE:
                raise ValueError(f"a {page_size}-token HiCache page: the Ergo pages are {PAGE} tokens (the "
                                 "chunk-keyed tree's page is the chunk, one Ergo page)")
            regions = list(buffer_info.regions)
            super().__init__(regions, dtype=buffer_info.dtype, page_size=page_size, layer_num=len(regions),
                             device_capacity_tokens=device_capacity_tokens, start_layer=start_layer,
                             end_layer=end_layer, host_to_device_ratio=host_to_device_ratio, host_size=host_size,
                             layout=layout, allocator_type=allocator_type, pool_label=f"ergo {pool_label}")

    return ErgoHostPool


@functools.lru_cache(maxsize=None)
def buffer_info_cls():
    """SGLang's MHABufferInfo that names the Ergo host pool (``neuron_host_pool``, which host_pool.host_pool_cls
    returns) and carries the page regions."""
    from sglang.srt.mem_cache.device_pool_info import MHABufferInfo

    class ErgoBufferInfo(MHABufferInfo, frozen=True, kw_only=True):
        regions: tuple = ()

    # a class attribute, not a struct field (msgspec takes a string-annotated ClassVar for a field)
    ErgoBufferInfo.neuron_host_pool = host_pool_cls()
    return ErgoBufferInfo


def device_pool_infos(pool, caches: dict) -> tuple:
    """The accounting pool's get_device_pool_infos: one KV entry whose buffer info carries the Ergo page regions."""
    import torch
    from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo, KVBufferLayout, KVBuffers
    from sglang.srt.mem_cache.hicache_storage import PoolName

    regions = page_regions(caches)
    buffers = KVBuffers(k=tuple(regions[:N_GLOBAL]), v=tuple(regions[N_GLOBAL:2 * N_GLOBAL]), k_data_ptrs=None,
                        v_data_ptrs=None, layout=KVBufferLayout.HND)
    # a page row of a region as tokens: 16384 tokens of 8 elements, one "head"
    width = int(regions[0].shape[1]) // PAGE
    info = buffer_info_cls()(buffers=buffers, page_size=int(pool.page_size), head_num=1, head_dim=width,
                             v_head_dim=width, dtype=torch.bfloat16, device=regions[0].device,
                             regions=tuple(regions))
    return (DevicePoolInfo(pool_name=PoolName.KV, indices_from_pool=PoolName.KV,
                           layer_ids=tuple(range(pool.start_layer, pool.start_layer + pool.layer_num)),
                           buffer_info=info),)
