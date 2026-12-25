# SPDX-License-Identifier: Apache-2.0
"""SGLANG_NEURON_DEVICE_GRAMMAR_ROW_SPLIT=1: the TP ranks of one host fill a step's grammar bitmask together.

Every TP rank runs the same batch with the same grammars. Without this, each rank fills every row of the batch's
xgrammar bitmask (about 48 us a row), and so 16 ranks repeat the whole fill. With it, row i is filled by rank i % size
into a bitmask in the host's shared memory, then each rank publishes its step number and spins until every rank has
published it, and reads the whole bitmask (each rank then unpacks only its vocabulary shard, as before). Every rank
still accepts every row's token, so any rank can fill any row at a later step.

The bitmask has two buffers, used on alternate steps. A rank writes a buffer at step s + 2 only after it passed the
barrier of step s + 1, which every rank reaches only after it read step s. The ranks must be processes of one host.
Every rank takes the same decisions (the same rows, grammars and steps), so the step numbers match."""

from __future__ import annotations

import logging
import os
import socket
import sys
import time

import numpy as np
import torch

logger = logging.getLogger(__name__)

SPIN_TIMEOUT_S = 120.0


def enabled() -> bool:
    return os.environ.get("SGLANG_NEURON_DEVICE_GRAMMAR_ROW_SPLIT", "0") == "1"


class SharedGrammarRows:
    """One host's shared bitmask for ``size`` ranks, at most ``max_rows`` rows of ``words`` int32 words."""

    def __init__(self, cpu_group, rank: int, size: int, max_rows: int, words: int):
        import torch.distributed as dist
        from multiprocessing import resource_tracker, shared_memory

        hosts = [None] * size
        dist.all_gather_object(hosts, socket.gethostname(), group=cpu_group)
        if len(set(hosts)) != 1:
            raise ValueError("SGLANG_NEURON_DEVICE_GRAMMAR_ROW_SPLIT=1 needs every TP rank on one host; they run on "
                             f"{sorted(set(hosts))}")
        tag = [None]
        if rank == 0:
            tag = [f"sgln_grammar_{os.getpid()}_{time.time_ns()}"]
        dist.broadcast_object_list(tag, src=dist.get_global_rank(cpu_group, 0), group=cpu_group)
        self.rank, self.size, self.max_rows, self.words = rank, size, max_rows, words
        header = 8 * size
        nbytes = header + 2 * 4 * max_rows * words
        # Every rank maps the segment untracked: the ranks share one resource tracker, so the attach-time
        # register / unregister pairs raced in it (KeyError tracebacks) and dropped the creator's entry, which left the
        # segment in /dev/shm after exit. Rank 0 instead unlinks the name once every rank has mapped it; each mapping
        # outlives the name, and Linux frees the memory with the last mapping.
        track = {"track": False} if sys.version_info >= (3, 13) else {}
        if rank == 0:
            self.shm = shared_memory.SharedMemory(name=tag[0], create=True, size=nbytes, **track)
            np.ndarray((size,), dtype=np.int64, buffer=self.shm.buf)[:] = 0
        dist.barrier(group=cpu_group)
        if rank != 0:
            self.shm = shared_memory.SharedMemory(name=tag[0], **track)
            if not track:  # only the creator unlinks it at exit
                try:
                    resource_tracker.unregister(self.shm._name, "shared_memory")
                except Exception:  # noqa: BLE001
                    pass
        dist.barrier(group=cpu_group)
        if rank == 0 and track:
            self.shm.unlink()
        self.slots = np.ndarray((size,), dtype=np.int64, buffer=self.shm.buf, offset=0)
        flat = torch.frombuffer(self.shm.buf, dtype=torch.int32, offset=header, count=2 * max_rows * words)
        self.buffers = flat.view(2, max_rows, words)
        self.step = 0
        self.spins = 0
        logger.info("[neuron] grammar row split: rank %d of %d fills rows r %% %d into %s (%d rows x %d words, 2 "
                    "buffers)", rank, size, size, tag[0], max_rows, words)

    def fill(self, first, entries, rows: int) -> torch.Tensor:
        """The step's bitmask [rows, words] (a view of shared memory, valid until the step after next): this rank
        fills its rows of ``entries`` (GrammarRow) and allows every token in its rows without one; then the barrier."""
        from sglang.srt.constrained.base_grammar_backend import GrammarRow

        if rows > self.max_rows:
            raise ValueError(f"a grammar step of {rows} rows exceeds the shared bitmask's {self.max_rows}")
        self.step += 1
        s = self.step
        buf = self.buffers[s % 2, :rows]
        mine = [e for e in entries if e.row % self.size == self.rank]
        have = {e.row for e in mine}
        for i in range(self.rank, rows, self.size):
            if i not in have:
                buf[i].fill_(-1)
        if mine:
            # the fill writes each entry's row of the mask it is given
            first.fill_vocab_mask_batched([GrammarRow(row=e.row, grammar=e.grammar) for e in mine], buf)
        self._meet(s)
        return buf

    def fill_groups(self, rows: int, group: int, write) -> torch.Tensor:
        """The step's bitmask [rows, words] for rows in groups of ``group`` (one speculative request's verify rows):
        group j (rows j * group .. j * group + group - 1) is this rank's when j % size == rank. Every row of this
        rank's groups is first set to allow every token, then ``write(j, rows_of_j)`` fills group j's rows (a view);
        then the barrier, as ``fill``. The result is valid until the step after next."""
        if rows > self.max_rows:
            raise ValueError(f"a grammar step of {rows} rows exceeds the shared bitmask's {self.max_rows}")
        self.step += 1
        s = self.step
        buf = self.buffers[s % 2, :rows]
        for j in range(self.rank, -(-rows // group), self.size):
            part = buf[j * group:(j + 1) * group]
            part.fill_(-1)
            write(j, part)
        self._meet(s)
        return buf

    def _meet(self, s: int) -> None:
        """Publish step ``s`` and spin until every rank has published it."""
        self.slots[self.rank] = s
        slots = self.slots
        deadline = None
        n = 0
        while (slots < s).any():
            n += 1
            if n % 4096 == 0:
                now = time.monotonic()
                deadline = deadline or now + SPIN_TIMEOUT_S
                if now > deadline:
                    raise RuntimeError(f"grammar row split: rank {self.rank} waited {SPIN_TIMEOUT_S:.0f} s at step {s} "
                                       f"for ranks {np.nonzero(slots < s)[0].tolist()}")
                time.sleep(0)
        self.spins += n
