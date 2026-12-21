# SPDX-License-Identifier: Apache-2.0
"""SGLANG_NEURON_PD_PREFILL_LOCAL=1 on a PD prefill: serve a short request whole on the prefill, prefill and decode,
with no KV hand-off.

On split serving a short request, a 520-token moderation call with 20 output tokens, pays the hand-off on top of the
normal server's time: the decode's seat and bootstrap before the prefill (~2 ms), the KV transfer and its status
(~4.5 ms), the decode's admission and its first decode step launched cold (~4 ms): 142 against 126 ms end to end.
The PD balancer's ``--local-max-tokens N`` sends a request with at most N output tokens, when no prefill is
outstanding, to the prefill alone with ``bootstrap_host`` set to ``LOCAL_HOST`` (disaggregation/balancer.py). Such a
request skips the bootstrap queue. Once the prefill has nothing in flight (no forward pending, no chunked request and
an empty waiting queue), its scheduler serves it as an aggregated server would: SGLang's overlap loop
(``Scheduler.event_loop_overlap``, its body copied below) runs with the scheduler's role set to NULL, as SGLang's own
runtime role switch sets it (``_sync_disaggregation_mode_to_subcomponents``), until every such request has finished;
then the prefill's loop goes on. A PD request that arrives meanwhile goes to the bootstrap queue as before and waits
for the local requests to finish (at most ~N decode steps).

The prefill builds the decode graphs too (models/host.py), as an aggregated server does, so it needs the decode's
compile and the device memory of an aggregated server. Every TP rank takes the same requests at the same ingest and
reads the same queue state, so all ranks enter and leave the local loop together.

Targets are md5-pinned against the SGLang of the serving image."""

from __future__ import annotations

import logging
from collections import deque

logger = logging.getLogger(__name__)

ENV = "SGLANG_NEURON_PD_PREFILL_LOCAL"
# the bootstrap host the balancer sends a local request with; no decode connects to it
LOCAL_HOST = "pd-local"

_SCHED = "sglang.srt.managers.scheduler"
ADD = (_SCHED, "Scheduler._add_request_to_queue")
INGEST = (_SCHED, "Scheduler.ingest_requests")
# relied on: the loop body copied in _serve_local, and the prefill loop whose ingest calls it
_RELIED_ON = ((_SCHED, "Scheduler.event_loop_overlap"),
              ("sglang.srt.disaggregation.prefill",
               "SchedulerDisaggregationPrefillMixin.event_loop_overlap_disagg_prefill"))
_TARGETS_MD5 = {
    ADD: "5584d4e153ea7613abe41f66e7949280",
    INGEST: "9519de2263bcfd52e322bce6372c0006",
    _RELIED_ON[0]: "d0b4b16465f29a5925820a21a20576e1",
    _RELIED_ON[1]: "686a7f942bdc7fe887f93881bddd8dbf",
}


def enabled() -> bool:
    from sglang_neuron.env_registry import zero_or_one

    return zero_or_one(ENV)


def is_local(req) -> bool:
    return getattr(req, "bootstrap_host", None) == LOCAL_HOST


def _outer_idle(scheduler) -> bool:
    return (not getattr(scheduler, "result_queue", None) and scheduler.last_batch is None
            and scheduler.chunked_req is None and not scheduler.waiting_queue)


def add_request_to_queue(original, scheduler, req, *args, **kwargs):
    """AROUND Scheduler._add_request_to_queue: a local request waits in the scheduler's local list until the prefill
    is idle (outside the local loop) or joins the waiting queue (inside it); a PD request that arrives inside the local
    loop goes to the bootstrap queue under the prefill's role."""
    active = getattr(scheduler, "_pd_local_active", None)
    if is_local(req):
        if active is None:
            scheduler.__dict__.setdefault("_pd_local", []).append(req)
            return None
        return original(scheduler, req, *args, **kwargs)
    if active is None:
        return original(scheduler, req, *args, **kwargs)
    null_mode, scheduler.disaggregation_mode = scheduler.disaggregation_mode, active
    try:
        return original(scheduler, req, *args, **kwargs)
    finally:
        scheduler.disaggregation_mode = null_mode


def ingest_requests(original, scheduler, *args, **kwargs):
    """AROUND Scheduler.ingest_requests: after the intake, serve the local requests if the prefill is idle."""
    out = original(scheduler, *args, **kwargs)
    if (scheduler.__dict__.get("_pd_local") and getattr(scheduler, "_pd_local_active", None) is None
            and _outer_idle(scheduler)):
        _serve_local(scheduler)
    return out


def _serve_local(scheduler) -> None:
    """Run SGLang's overlap loop under the NULL role until the local requests have finished."""
    from sglang.srt.disaggregation.utils import DisaggregationMode

    s = scheduler
    role = s.disaggregation_mode
    outer_queue, outer_last = getattr(s, "result_queue", None), s.last_batch
    s.result_queue, s.last_batch = deque(), None
    s.disaggregation_mode = DisaggregationMode.NULL
    s._sync_disaggregation_mode_to_subcomponents()
    s._pd_local_active = role
    local, s._pd_local = s._pd_local, []
    try:
        for req in local:
            s._add_request_to_queue(req)

        def pop_and_process():
            tmp_batch, tmp_result = s.result_queue.popleft()
            s.process_batch_result(tmp_batch, tmp_result)

        while not s.gracefully_exit:
            s.increment_scheduler_iterations()
            s.ingest_requests()
            plan = s.get_next_batch_to_run(running_batch=s.running_batch, last_batch=s.last_batch)
            s.running_batch = plan.running_batch
            batch = plan.batch_to_run
            s.cur_batch_for_debug = batch
            disable_overlap_for_batch = s.is_disable_overlap_for_batch(batch, last_batch=s.last_batch)
            if disable_overlap_for_batch:
                pop_and_process()
            if batch:
                batch_result = s.run_batch(batch)
                s._apply_war_barrier()
                s.result_queue.append((batch.copy(), batch_result))
            else:
                batch_result = None
            if s.last_batch and not disable_overlap_for_batch:
                pop_and_process()
            if s.is_generation:
                s.launch_batch_sample_if_needed(batch_result, batch)
            s.last_batch = batch
            if (batch is None and not s.result_queue and s.chunked_req is None and not s.waiting_queue
                    and s.running_batch.is_empty()):
                break
    finally:
        s.disaggregation_mode = role
        s._sync_disaggregation_mode_to_subcomponents()
        s.result_queue, s.last_batch = outer_queue, outer_last
        s._pd_local_active = None


def register(registry, around) -> None:
    """On a PD prefill with SGLANG_NEURON_PD_PREFILL_LOCAL=1."""
    from sglang_neuron.sglang_patches import source_guard

    for (module, qualname), md5 in _TARGETS_MD5.items():
        source_guard.check(source_guard.resolve(module, qualname), md5, f"{module}.{qualname}", __name__)
    registry.register(f"{ADD[0]}.{ADD[1]}", add_request_to_queue, around)
    registry.register(f"{INGEST[0]}.{INGEST[1]}", ingest_requests, around)
    logger.info("[neuron] PD prefill serves local requests whole (%s=1)", ENV)
