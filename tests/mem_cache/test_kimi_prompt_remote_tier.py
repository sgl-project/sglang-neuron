# SPDX-License-Identifier: Apache-2.0
"""The kimi-prompt remote tier: host entries that the host tier evicts go down to it and come back up on a hit."""

from sglang_neuron.mem_cache.kimi_prompt_cache import HostOp, HostTier, KimiPromptCache, RemoteOp, Resources

PAGE = 4


def _cache(host_slots, remote_slots):
    freed = []
    host = HostTier(host_slots, 1, remote=HostTier(remote_slots, 2) if remote_slots else None)
    cache = KimiPromptCache(page_tokens=PAGE, hash_unit=PAGE, host=host,
                            resources=Resources(free_pages=freed.extend))
    return cache, host


def _keep(cache, rid, tokens, pages):
    return cache.keep(rid, tokens, b"s", len(tokens), pages=pages, slot_owner=None)


def test_host_eviction_goes_down_and_a_hit_comes_back_up():
    cache, host = _cache(host_slots=2, remote_slots=8)
    a, b = list(range(8)), list(range(100, 108))  # two prompts of two pages each
    _keep(cache, "ra", a, [1, 2])
    cache.evict(2)  # a: device -> host
    _keep(cache, "rb", b, [3, 4])
    cache.take_host_ops()
    cache.evict(2)  # b: device -> host evicts a: host -> remote, ahead of b's spills
    ops = cache.take_host_ops()
    assert [type(op) for op in ops] == [RemoteOp, RemoteOp, HostOp, HostOp]
    assert all(op.spill for op in ops)
    assert host.get(cache.key("x", a, b"s", 8)) is None and host.remote.num_entries == 1

    found = cache.lookup_host("rq", a + [9], b"s", longer_than=0)
    assert found is not None and found.num_tokens == 8
    entry = cache.restore("rq", found, cache_new_pages(cache, found), slot=None)
    ops = cache.take_host_ops()
    # b is evicted from the host to make room (its remote spills first), then a's remote reads, then a's restores
    kinds = [(type(op).__name__, op.spill) for op in ops]
    assert kinds == [("RemoteOp", True)] * 2 + [("RemoteOp", False)] * 2 + [("HostOp", False)] * 2
    assert entry.num_tokens == 8 and host.num_promoted == 1 and host.num_demoted == 2
    # the reads land in the host slots that the restores copy to the device
    reads = {op.host_slot for op in ops if isinstance(op, RemoteOp) and not op.spill}
    assert reads == {op.host_slot for op in ops if isinstance(op, HostOp)}


def test_without_a_remote_tier_an_evicted_host_entry_is_gone():
    cache, host = _cache(host_slots=2, remote_slots=0)
    _keep(cache, "ra", list(range(8)), [1, 2])
    cache.evict(2)
    _keep(cache, "rb", list(range(100, 108)), [3, 4])
    cache.evict(2)
    assert not any(isinstance(op, RemoteOp) for op in cache.take_host_ops())
    assert cache.lookup_host("rq", list(range(9)), b"s", longer_than=0) is None


def cache_new_pages(cache, found):
    return list(range(50, 50 + cache.restore_pages(found)))


def test_promote_then_rollback_forgets_the_entry_in_both_tiers():
    from sglang_neuron.mem_cache.kimi_prompt_remote import agree

    cache, host = _cache(host_slots=2, remote_slots=8)
    a = list(range(8))
    _keep(cache, "ra", a, [1, 2])
    cache.evict(2)
    _keep(cache, "rb", list(range(100, 108)), [3, 4])
    cache.evict(2)
    cache.take_host_ops()
    key = cache.key("x", a, b"s", 8)
    entry, ops = cache.promote_remote(key)
    assert entry is not None and host.get(key) is not None
    assert any(isinstance(op, RemoteOp) and not op.spill for op in ops)
    assert agree(False) is False and agree(True) is True  # one process: the rank's own verdict
    cache.rollback_promote(key)
    assert host.get(key) is None and host.remote.get(key) is None
    assert cache.lookup_host("rq", a + [9], b"s", longer_than=0) is None


def test_only_the_newest_chunk_end_of_a_prompt_spills_to_the_host():
    cache, host = _cache(host_slots=8, remote_slots=0)
    tokens = list(range(12))
    cache.keep("ra", tokens, b"s", 4, pages=[1], slot_owner=None, kind="chunk_end")
    cache.keep("ra", tokens, b"s", 8, pages=[1, 2], slot_owner=None, kind="chunk_end")
    cache.evict(2)  # the older (4 tokens) goes first, while the newer is still cached: not spilled
    assert host.num_entries == 1 and host.lengths(cache.boundary("x", tokens, b"s", 8)) == {8: 1}
    found = cache.lookup_host("rb", list(range(8)) + [70, 71], b"s", longer_than=0)  # a sibling prompt
    assert found is not None and found.num_tokens == 8
