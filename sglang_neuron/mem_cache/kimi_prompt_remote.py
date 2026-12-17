# SPDX-License-Identifier: Apache-2.0
"""The data side of the kimi-prompt remote tier: run ``RemoteOp`` copies between this rank's host-tier slots and a
remote DRAM store (``remote_dram.transport``: ``NixlStore`` over a lease, ``HostStore`` in CPU tests).

Two channels, one for the host page slots and one for the host state slots, each with its own layout, staging arena and
store. A spill copies host slots into staging, digests each row (xxh3-128) and writes the rows to their remote slots.
A read takes the rows back into staging, checks each row's digest against the one its write recorded, and only then
copies them into the host slots. A failed write forgets the slot's digest, so a later read of it fails; a failed read
raises ``RemoteReadFailed`` and leaves the host slots untouched: the caller turns it into a miss on every rank.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import logging

import numpy as np

from sglang_neuron.mem_cache.kimi_prompt_cache import RemoteOp
from sglang_neuron.mem_cache.remote_dram.transport import Arena, Layout, runs


logger = logging.getLogger(__name__)


class RemoteReadFailed(RuntimeError):
    """A remote read that did not bring back verified rows: the entry is a miss."""


def _digest(parts: Sequence[np.ndarray]) -> bytes:
    import xxhash

    h = xxhash.xxh3_128()
    for part in parts:
        h.update(part)
    return h.digest()


class FileStore:
    """The tier on a local file (an NVMe disk), as the transport's stores: ``write``/``read`` of ``(slot, row, count)``
    runs between the staging arena and the file, with O_DIRECT so the page cache does not stand in for the disk.
    Page-major layout only: a run is one contiguous, 4 KiB-aligned span on both sides."""

    def __init__(self, layout: Layout, num_slots: int, arena: Arena, path: str):
        import os

        if not layout.page_major:
            raise ValueError("kimi-prompt file tier: page-major layout only")
        self.layout, self.num_slots, self.arena, self.path = layout, num_slots, arena, path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_DIRECT", 0), 0o600)
        os.ftruncate(self.fd, layout.nbytes(num_slots))
        self._whole = memoryview(arena._whole)

    def _span(self, row: int, count: int) -> memoryview:
        stride = self.layout.stride
        return self._whole[row * stride:(row + count) * stride]

    def write(self, transfer) -> None:
        import os

        for slot, row, count in transfer:
            os.pwrite(self.fd, self._span(row, count), slot * self.layout.stride)

    def read(self, transfer, deadline_s: float) -> None:
        import os

        for slot, row, count in transfer:
            want = count * self.layout.stride
            if os.preadv(self.fd, [self._span(row, count)], slot * self.layout.stride) != want:
                raise RuntimeError("kimi-prompt file tier: short read")

    def close(self) -> None:
        import os

        os.close(self.fd)


class Channel:
    """One pool of host slots (``host``: one ``[slots][bytes]`` uint8 array per tensor) and its remote store.

    Writes are write-behind: ``spill`` copies the host slots into staging and digests them (the host slots are free to
    be reused when it returns), and one background thread writes the staging rows to the store, in order. A slot is
    readable once its write completed; ``read`` waits for a pending write of the slots it reads."""

    def __init__(self, host: Sequence[np.ndarray], store, arena: Arena, read_deadline_s: float = 1.0) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.host, self.store, self.arena, self.read_deadline_s = list(host), store, arena, read_deadline_s
        self.digests: Dict[int, bytes] = {}
        self.write_failed = 0
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="kimi-prompt-tier-write")
        self._pending: Dict[int, object] = {}

    def spill(self, host_slots: Sequence[int], remote_slots: Sequence[int]) -> bool:
        rows = self.arena.take(len(host_slots), 5.0)
        remote_slots = list(remote_slots)
        for slot in remote_slots:
            self.digests.pop(slot, None)  # the slot's old content is gone either way
        if rows is None:
            return False
        for dst, src in zip(self.arena.regions, self.host):
            dst[rows] = src[list(host_slots)]
        digests = [_digest(self.arena.page_parts(r)) for r in rows]

        def write():
            try:
                self.store.write(runs(remote_slots, rows))
                self.digests.update(zip(remote_slots, digests))
            except Exception as exc:  # noqa: BLE001 - a failed write leaves these slots unreadable
                self.write_failed += len(remote_slots)
                logger.warning("kimi-prompt tier: a write of %d slots failed (%s; %d failed so far); a later hit on "
                               "them fails its read check on this rank", len(remote_slots), exc, self.write_failed)
            finally:
                self.arena.give(rows)

        future = self._writer.submit(write)
        for slot in remote_slots:
            self._pending[slot] = future
        return True

    def _wait(self, slots: Sequence[int]) -> None:
        for slot in slots:
            future = self._pending.pop(slot, None)
            if future is not None:
                future.result()

    def read(self, remote_slots: Sequence[int], host_slots: Sequence[int]) -> None:
        self._wait(remote_slots)
        if any(slot not in self.digests for slot in remote_slots):
            raise RemoteReadFailed("a remote slot has no completed write")
        rows = self.arena.take(len(remote_slots), 5.0)
        if rows is None:
            raise RemoteReadFailed("no staging rows")
        try:
            try:
                self.store.read(runs(list(remote_slots), rows), self.read_deadline_s)
            except Exception as exc:  # noqa: BLE001 - a failed read is a miss
                raise RemoteReadFailed(str(exc)) from exc
            if any(_digest(self.arena.page_parts(r)) != self.digests[s] for r, s in zip(rows, remote_slots)):
                raise RemoteReadFailed("a remote row does not match its digest")
            for dst, src in zip(self.host, self.arena.regions):
                dst[list(host_slots)] = src[rows]
        finally:
            self.arena.give(rows)

    def flush(self) -> None:
        """Wait for every pending write (tests, shutdown)."""
        self._wait(list(self._pending))


class RemoteCopies:
    """Run the ``RemoteOp`` copies of a step in order, batched by direction and kind. ``run`` returns False when a
    read failed (no host slot was written by it); spills that fail only make their entries unreadable later."""

    def __init__(self, pages: Channel, states: Optional[Channel] = None) -> None:
        self.channels = {"mla": pages, "state": states}
        self.stats = {"spill_pages": 0, "spill_failed": 0, "read_pages": 0, "read_failed": 0}

    @staticmethod
    def make_channel(host: Sequence[np.ndarray], store_fn, staging_rows: int = 256, **kw) -> Channel:
        """A channel over ``host`` arrays with a fresh arena; ``store_fn(layout, arena)`` builds its store."""
        layout = Layout(tuple(int(a.shape[1]) for a in host))
        arena = Arena(layout, staging_rows)
        return Channel(host, store_fn(layout, arena), arena, **kw)

    def run(self, ops: Sequence[RemoteOp]) -> bool:
        ok = True
        i = 0
        while i < len(ops):
            j = i
            while j < len(ops) and (ops[j].spill, ops[j].kind) == (ops[i].spill, ops[i].kind):
                j += 1
            group, channel = ops[i:j], self.channels[ops[i].kind]
            host, remote = [op.host_slot for op in group], [op.remote_slot for op in group]
            if group[0].spill:
                good = channel.spill(host, remote)
                self.stats["spill_pages" if good else "spill_failed"] += len(group)
                if not good:
                    logger.warning("kimi-prompt tier: no staging rows for a write of %d %s slots", len(group),
                                   group[0].kind)
            else:
                try:
                    channel.read(remote, host)
                    self.stats["read_pages"] += len(group)
                except RemoteReadFailed:
                    self.stats["read_failed"] += len(group)
                    ok = False
            i = j
        return ok


def split_ops(ops: Sequence[object]) -> List[List[object]]:
    """``ops`` cut into consecutive runs of one type (``RemoteOp`` or ``HostOp``), in order: each run goes to its own
    engine, and the order between runs is the order the cache needs."""
    out: List[List[object]] = []
    for op in ops:
        if out and type(out[-1][0]) is type(op):
            out[-1].append(op)
        else:
            out.append([op])
    return out


def agree(ok: bool, tp_group=None, pp_group=None, pp_rank: int = 0, pp_size: int = 1, pending: Optional[list] = None,
          retry=None) -> bool:
    """The verdict on a promote, the same on every rank of the prefill, as SGLang's HiCache PP sync: MIN over the
    stage's TP group on the first stage, then passed down the pipeline (a non-blocking send; each later stage receives
    it when it reaches the same request, as the stages reach a request one after another). A later stage cannot
    overrule the first stage: when the verdict is a hit and its own read failed, it calls ``retry()`` (read again)
    and raises if that fails too, so no rank ever uses a page it did not verify. ``pending`` keeps the send handles."""
    import torch
    import torch.distributed as dist

    flag = torch.tensor([1 if ok else 0], dtype=torch.int64)
    if pp_rank == 0 and tp_group is not None and dist.get_world_size(group=tp_group) > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp_group)
    if pp_group is not None and pp_size > 1:
        from sglang.srt.distributed.communication_tags import P2PTag

        tag = P2PTag.HICACHE_PP_SYNC
        if pp_rank > 0:
            dist.recv(flag, group_src=pp_rank - 1, group=pp_group, tag=tag)
        if pp_rank + 1 < pp_size:
            work = dist.isend(flag.clone(), group_dst=pp_rank + 1, group=pp_group, tag=tag)
            if pending is not None:
                pending.append(work)
    verdict = bool(flag.item())
    if verdict and not ok and not (retry is not None and retry()):
        raise RuntimeError("kimi-prompt remote tier: the first stage verified a remote entry that this rank cannot "
                           "read back; stopping instead of using an unverified page")
    return verdict


DEFAULTS = {"store": "nixl", "path": "", "servers": [], "page_slots": 0, "state_slots": 0, "engine_id": "p0", "auth": "none", "tls_ca": "",
            "sts_region": "us-east-2", "nixl_backend": "LIBFABRIC", "staging_rows": 256, "io_timeout_s": 5.0,
            "read_deadline_s": 1.0, "lease_timeout_s": 10.0, "max_reconnects": 3}


def parse_config(raw: str) -> dict:
    """The remote tier's settings (JSON, ``SGLANG_NEURON_KIMI_PROMPT_REMOTE``), with defaults; refuses unknown keys.

    >>> parse_config('{"servers": ["10.0.0.2:5590"], "page_slots": 8}')["state_slots"]
    0
    """
    import json

    cfg = json.loads(raw)
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"kimi-prompt remote tier: unknown settings {sorted(unknown)}")
    cfg = {**DEFAULTS, **cfg}
    if cfg["store"] not in ("nixl", "file"):
        raise ValueError(f"kimi-prompt remote tier: store {cfg['store']!r} (nixl or file)")
    if int(cfg["page_slots"]) <= 0 or (cfg["store"] == "nixl" and not cfg["servers"]) or (
            cfg["store"] == "file" and not cfg["path"]):
        raise ValueError("kimi-prompt remote tier: give page_slots, and servers (store nixl) or path (store file)")
    return cfg


def nixl_channels(cfg: dict, host_pages: Sequence[np.ndarray], host_states: Sequence[np.ndarray], rank_key: str,
                  rank_index: int) -> RemoteCopies:
    """``RemoteCopies`` over leases on ``cfg["servers"]`` (server ``rank_index % n``): one lease for the page slots and
    one for the state slots, under ``<engine_id>-<rank_key>-{mla,state}``."""
    from sglang_neuron.mem_cache.remote_dram import lease as lease_mod
    from sglang_neuron.mem_cache.remote_dram.transport import NixlStore

    server = cfg["servers"][rank_index % len(cfg["servers"])] if cfg["servers"] else ""

    def channel(host, slots, kind):
        name = f"{cfg['engine_id']}-{rank_key}-{kind}"

        def store_fn(layout, arena):
            if cfg["store"] == "file":
                return FileStore(layout, slots, arena, f"{cfg['path']}/{name}.bin")

            def take_lease():
                return lease_mod.request_lease(server, name, layout.nbytes(slots), cfg["lease_timeout_s"],
                                               cfg["auth"], cfg["tls_ca"], cfg["sts_region"])

            return NixlStore(layout, slots, arena, take_lease, name, cfg["nixl_backend"], cfg["io_timeout_s"],
                             max_reconnects=int(cfg["max_reconnects"]))

        return RemoteCopies.make_channel(host, store_fn, int(cfg["staging_rows"]),
                                         read_deadline_s=float(cfg["read_deadline_s"]))

    states = channel(host_states, int(cfg["state_slots"]), "state") if int(cfg["state_slots"]) else None
    return RemoteCopies(channel(host_pages, int(cfg["page_slots"]), "mla"), states)
