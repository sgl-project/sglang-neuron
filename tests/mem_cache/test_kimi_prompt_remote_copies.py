# SPDX-License-Identifier: Apache-2.0
"""The kimi-prompt remote tier's copies over the in-process remote DRAM store."""

import numpy as np

from sglang_neuron.mem_cache.kimi_prompt_cache import HostOp, RemoteOp
from sglang_neuron.mem_cache.kimi_prompt_remote import RemoteCopies, split_ops
from sglang_neuron.mem_cache.remote_dram.transport import HostStore


def _copies(host, remote_slots=8):
    stores = []

    def store_fn(layout, arena):
        stores.append(HostStore(layout, remote_slots, arena))
        return stores[-1]

    return RemoteCopies(RemoteCopies.make_channel(host, store_fn, staging_rows=8)), stores[0]


def _host(slots=4, widths=(64, 32)):
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, size=(slots, w), dtype=np.uint8) for w in widths]


def test_spill_then_read_back_into_other_slots():
    host = _host()
    copies, _ = _copies(host)
    before = [a[[0, 1]].copy() for a in host]
    assert copies.run([RemoteOp(True, "mla", 0, 5), RemoteOp(True, "mla", 1, 6)])
    for a in host:
        a[[0, 1]] = 0
    assert copies.run([RemoteOp(False, "mla", 2, 5), RemoteOp(False, "mla", 3, 6)])
    for a, b in zip(host, before):
        assert (a[[2, 3]] == b).all()


def test_corrupt_read_is_a_miss_and_leaves_host_slots_untouched():
    host = _host()
    copies, store = _copies(host)
    assert copies.run([RemoteOp(True, "mla", 0, 5)])
    host[0][1], host[1][1] = 7, 7
    store.faults.append("corrupt")
    assert not copies.run([RemoteOp(False, "mla", 1, 5)])
    assert (host[0][1] == 7).all() and (host[1][1] == 7).all()
    assert copies.stats["read_failed"] == 1


def test_failed_write_makes_the_slot_unreadable():
    host = _host()
    copies, store = _copies(host)
    store.faults.append("write")
    copies.run([RemoteOp(True, "mla", 0, 5)])
    assert not copies.run([RemoteOp(False, "mla", 1, 5)])


def test_split_ops_keeps_the_order_between_engines():
    ops = [RemoteOp(True, "mla", 0, 5), RemoteOp(True, "mla", 1, 6), HostOp(True, "mla", 3, 0), RemoteOp(False, "mla", 0, 9)]
    assert [len(r) for r in split_ops(ops)] == [2, 1, 1]


def test_file_store_round_trip(tmp_path):
    import os

    import pytest

    from sglang_neuron.mem_cache.kimi_prompt_remote import FileStore

    base = os.environ.get("KP_FILE_TEST_DIR", str(tmp_path))
    host = _host(widths=(4096, 8192))  # page-major rows: 12 KiB, aligned for O_DIRECT

    def store_fn(layout, arena):
        try:
            return FileStore(layout, 8, arena, os.path.join(base, "tier.bin"))
        except OSError as exc:  # a filesystem without O_DIRECT (tmpfs)
            pytest.skip(f"O_DIRECT unsupported here: {exc}")

    copies = RemoteCopies(RemoteCopies.make_channel(host, store_fn, staging_rows=8))
    before = [a[[0, 1]].copy() for a in host]
    assert copies.run([RemoteOp(True, "mla", 0, 3), RemoteOp(True, "mla", 1, 4)])
    for a in host:
        a[[0, 1]] = 0
    assert copies.run([RemoteOp(False, "mla", 2, 3), RemoteOp(False, "mla", 3, 4)])
    for a, b in zip(host, before):
        assert (a[[2, 3]] == b).all()


def test_write_behind_host_slots_are_free_when_spill_returns():
    host = _host()
    copies, store = _copies(host)
    before = [a[[0]].copy() for a in host]
    assert copies.run([RemoteOp(True, "mla", 0, 5)])
    for a in host:  # reused at once: the write must not read them any more
        a[0] = 1
    assert copies.run([RemoteOp(False, "mla", 2, 5)])  # waits for the pending write
    for a, b in zip(host, before):
        assert (a[[2]] == b).all()
