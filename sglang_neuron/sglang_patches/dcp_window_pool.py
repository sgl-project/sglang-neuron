# SPDX-License-Identifier: Apache-2.0
"""The hybrid SWA pool under DCP on the full layers alone (decode_context_parallel.full_layers_only): a PD decode whose
full pool is DCP-sharded and whose window pool stays whole on every rank. Upstream never widens a hybrid SWA allocator
under DCP (``KVCacheConfigurator.logical_token_capacity``: "SWA allocators never widen under DCP"), so each hook here
does what the widened paged allocator does for one pool:

* ``SWATokenToKVPoolAllocator.__init__`` (AROUND): both sub-allocators in virtual pages of ``D`` blocks, the full one
  over ``D`` x its pool's tokens. A full page then still pairs with one window page at the same offsets, as
  mem_cache.hybrid_swa relies on: the full pool keeps this rank's block of each virtual page (DcpLayout), the window
  pool all ``D`` blocks of its page (memory_pool.NeuronMHATokenToKVPool.allocator_page_blocks).
* ``KVCacheConfigurator.logical_token_capacity``, ``KVCacheConfigurator.hybrid_swa_token_capacity`` and
  ``TpModelWorker.get_tokens_per_layer_info`` (AROUND): the scheduler's full capacity in the widened full side's
  request tokens, ``D`` x the pool's (the window pool's capacity is SGLang's own, by its request cap).
* ``compute_swa_request_cap`` (AROUND): the window pool's request cap at the allocator's page, the virtual page: its
  sub-allocator hands out (and frees) whole virtual pages of window.
* ``DecodePreallocQueue._send_kv_metadata`` (AROUND): a request's window pages are announced in the window pool's own
  blocks from a block-aligned window start, as the prefill (without DCP, pages of one block) sends them; upstream's
  ``_publish_destination`` cuts them at the allocator's virtual page, and NIXL pairs the two sides' lists entry by
  entry. The full KV keeps its virtual pages (sglang_patches.dcp_page_transfer sends them whole to their owners).

Targets are md5-pinned against upstream SGLang 43881a7."""

from __future__ import annotations

_ALLOCATOR = ("sglang.srt.mem_cache.allocator.swa", "SWATokenToKVPoolAllocator.__init__")
_CAPACITY = ("sglang.srt.mem_cache.kv_cache_configurator", "KVCacheConfigurator.logical_token_capacity")
_HYBRID_CAPACITY = ("sglang.srt.mem_cache.kv_cache_configurator", "KVCacheConfigurator.hybrid_swa_token_capacity")
_PER_LAYER = ("sglang.srt.managers.tp_worker", "TpModelWorker.get_tokens_per_layer_info")
_METADATA = ("sglang.srt.disaggregation.decode", "DecodePreallocQueue._send_kv_metadata")
_REQUEST_CAP = ("sglang.srt.model_executor.pool_configurator", "compute_swa_request_cap")
_TARGETS_MD5 = {
    _REQUEST_CAP: "608f658e2ce49541b33ce2ad66f7bb60",
    _ALLOCATOR: "bbb30254d6876a76a26736bd16ca1117",
    _CAPACITY: "566c8edaab98e3d6777a5b7b7ba873b8",
    _HYBRID_CAPACITY: "550fc93d332843a193bd00ad1bc621ce",
    _PER_LAYER: "fb2249957fd545acff02a9a67e5c440b",
    _METADATA: "a6c51d8e737ad346a762d1c2a1201f39",
    # cuts the SWA component at the allocator's page from max(prefix, seq - window) and passes kv_indices of
    # [total_prefix_len, fill_len) and decode_prefix_len = total_prefix_len to _send_kv_metadata
    ("sglang.srt.disaggregation.decode", "DecodePreallocQueue._publish_destination"):
        "6b1759326bbfe00c33971b416ed22189",
}


def _dcp_size() -> int:
    from sglang.srt.runtime_context import get_server_args

    from sglang_neuron.distributed.decode_context_parallel import dcp_size, full_layers_only

    args = get_server_args()
    return dcp_size(args) if full_layers_only(args) else 1


def allocator_init(original_fn, self, size, size_swa, page_size, *args, **kwargs):
    """AROUND SWATokenToKVPoolAllocator.__init__: under DCP on the full layers alone, both sub-allocators in virtual
    pages of D blocks and the full one over D x its pool."""
    size_d = _dcp_size()
    if size_d > 1:
        # the window pool's blocks, its reserved block 0 included (NeuronMHATokenToKVPool.num_blocks)
        blocks = size_swa // page_size + 1
        size, page_size = size * size_d, page_size * size_d
        # whole virtual pages of window, and only those inside the pool: the sub-allocator hands out pages 1..n and
        # page p is the pool's blocks [p * D, p * D + D), so (n + 1) * D <= blocks (a last page past the pool's end
        # is a NIXL_ERR_NOT_FOUND on its transfer and an out-of-bounds write in the decode kernel). SGLang's idle
        # leak check compares the free tokens against size_swa.
        size_swa = (blocks // size_d - 1) * page_size
    return original_fn(self, size, size_swa, page_size, *args, **kwargs)


def logical_token_capacity(original_fn, self, *, max_total_num_tokens: int) -> int:
    """AROUND KVCacheConfigurator.logical_token_capacity: the widened full side's request tokens."""
    out = original_fn(self, max_total_num_tokens=max_total_num_tokens)
    size_d = _dcp_size()
    if size_d > 1 and self.is_hybrid_swa and not self.is_draft_worker:
        out = max_total_num_tokens * size_d
    return out


def compute_swa_request_cap(original_fn, *args, page_size: int, **kwargs) -> int:
    """AROUND compute_swa_request_cap: at the allocator's (virtual) page."""
    return original_fn(*args, page_size=page_size * _dcp_size(), **kwargs)


def hybrid_swa_token_capacity(original_fn, self, *, allocator, full_capacity, swa_capacity) -> int:
    """AROUND KVCacheConfigurator.hybrid_swa_token_capacity: the widened full side's request tokens."""
    size_d = _dcp_size()
    if size_d > 1 and full_capacity and not self.is_draft_worker:
        full_capacity = full_capacity * size_d
    return original_fn(self, allocator=allocator, full_capacity=full_capacity, swa_capacity=swa_capacity)


def get_tokens_per_layer_info(original_fn, self):
    """AROUND TpModelWorker.get_tokens_per_layer_info: (full, window) tokens, the full side's widened."""
    full, swa = original_fn(self)
    size_d = _dcp_size()
    return (full * size_d if size_d > 1 and full else full), swa


def window_blocks_for_transfer(r2t_row, prefix: int, seq: int, window: int, block: int, translate):
    """A request's window-pool blocks of ``[start, seq)``, start = max(prefix, seq - window) floored to the block: the
    prefill's cut (its page is a block). ``translate`` maps full-pool slots to window-pool slots."""
    import numpy as np

    start = max(prefix, seq - window) // block * block
    slots = translate(r2t_row[start:seq].to(r2t_row.device))
    return (slots[::block] // block).to("cpu").numpy().astype(np.int32)


def send_kv_metadata(original_fn, self, decode_req, kv_indices, page_size, state_indices=None, *args, **kwargs):
    """AROUND DecodePreallocQueue._send_kv_metadata: the SWA component re-cut in window-pool blocks."""
    if state_indices is not None and _dcp_size() > 1:
        from sglang.srt.disaggregation.base.conn import StateType

        types = list(self.kv_manager.kv_args.state_types)
        if StateType.SWA in types:
            prefix = int(kwargs.get("decode_prefix_len", 0))
            seq = prefix + int(len(kv_indices))
            block = int(self.token_to_kv_pool.page_size)
            row = self.req_to_token_pool.req_to_token[decode_req.req.kv.req_pool_idx]
            state_indices = list(state_indices)
            for i, st in enumerate(types):
                if st == StateType.SWA:
                    state_indices[i] = window_blocks_for_transfer(
                        row, prefix, seq, int(self.scheduler.sliding_window_size), block,
                        self.token_to_kv_pool_allocator.translate_swa_indices_for_transfer)
    return original_fn(self, decode_req, kv_indices, page_size, state_indices, *args, **kwargs)


def register(registry, around) -> None:
    from sglang_neuron.sglang_patches import source_guard

    source_guard.check_targets(_TARGETS_MD5, __name__)
    registry.register(".".join(_ALLOCATOR), allocator_init, around)
    registry.register(".".join(_CAPACITY), logical_token_capacity, around)
    registry.register(".".join(_HYBRID_CAPACITY), hybrid_swa_token_capacity, around)
    registry.register(".".join(_PER_LAYER), get_tokens_per_layer_info, around)
    registry.register(".".join(_METADATA), send_kv_metadata, around)
    registry.register(".".join(_REQUEST_CAP), compute_swa_request_cap, around)
