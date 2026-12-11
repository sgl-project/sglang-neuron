"""sched_aging.py: bounded waiting for SGLang's --schedule-policy shortest-prefill-first on the PD prefill.

Shortest-prefill-first orders the waiting queue by uncached work, so under a steady stream of follow-ups and shorter
colds the longest cold can wait forever (in one soak two ~190K-token colds of the start burst timed out at 1800 s
without being scheduled). This wraps SchedulePolicy._sort_by_shortest_prefill with aging: a request that has stayed in
the waiting queue for more than DSV41_PF_AGE_PASSES scheduling passes (default 60) moves to the front, oldest first,
ahead of every un-aged request; the others keep shortest-prefill-first order.

The age counts scheduling passes (calls of the sort), not wall time: every TP rank runs the same scheduler over the
same queue in the same order, so a pass count stays identical on all ranks, where a clock would not. A pass is one
prefill forward (at most --chunked-prefill-size tokens, ~0.2-1.3 s here), so the default promotes a request after
about 15-80 s; once promoted it waits at most for the promoted requests ahead of it (each a cold of <= ~45 s at 200K
tokens on the single-bucket engine). shortest_prefill_chunk_limit needs no change: it stops reserving budget at the
first waiting request whose work is not shorter than the running chunked request's remainder, so a promoted long
cold at the head reserves nothing.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_AGE = {}  # rid -> pass number it was first seen waiting
_PASS = [0]
_INSTALLED = [False]
QUEUE = [None]  # the scheduler's waiting queue (list, sorted by the last pass): prefill_host_cp's next-call hint


def install() -> None:
    if _INSTALLED[0]:
        return
    from sglang.srt.managers.schedule_policy import SchedulePolicy

    limit = int(os.environ.get("DSV41_PF_AGE_PASSES", "250"))
    original = SchedulePolicy._sort_by_shortest_prefill

    def _sort_with_aging(waiting_queue, temporary_deprioritized):
        _PASS[0] += 1
        now = _PASS[0]
        live = set()
        for r in waiting_queue:
            live.add(r.rid)
            _AGE.setdefault(r.rid, now)
        for rid in [k for k in _AGE if k not in live]:
            _AGE.pop(rid, None)
        original(waiting_queue, temporary_deprioritized)
        QUEUE[0] = waiting_queue
        if limit <= 0:
            return
        aged = [r for r in waiting_queue if now - _AGE[r.rid] >= limit]
        if aged:
            aged.sort(key=lambda r: (_AGE[r.rid], r.rid))
            rest = [r for r in waiting_queue if now - _AGE[r.rid] < limit]
            waiting_queue[:] = aged + rest

    SchedulePolicy._sort_by_shortest_prefill = staticmethod(_sort_with_aging)
    _INSTALLED[0] = True
    logger.info("DSv41 prefill: shortest-prefill-first with aging (promote after %d passes)", limit)
