# SPDX-License-Identifier: Apache-2.0
"""SGLANG_NEURON_PD_PREFILL_FIRST_TOKEN=1 on a PD prefill: stream a request's first token as soon as the prefill has
sampled it, instead of only with the prefill's answer once its KV has landed in the decode.

A PD prefill answers its half of a request only when the KV transfer is done (``process_disagg_prefill_inflight_queue``
finishes the request), and the decode streams the first token only after its poll sees the KV land. For a 1.2k-token
Qwen3-VL prompt on TP16 that transfer and its status are ~7 ms after the prefill's first token. Here, once
``process_batch_result_disagg_prefill`` has appended the first token and queued the last chunk's send, each streamed
request that entered the in-flight queue is streamed to the tokenizer (``stream_output``) while its KV moves. Its
answer at the transfer's end then carries the finish only. The PD balancer's ``--prefill-first-token`` passes that
first token to the client and drops it from the decode's stream (disaggregation/balancer.py). Every TP rank runs the
same call, as it runs the finish's, so each rank's send offsets stay equal.

Upstream: generic; upstream would stream the first token from the prefill's result processing under a server flag."""

from __future__ import annotations

_PREFILL = "sglang.srt.disaggregation.prefill"
_QUALNAME = "SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill"
TARGET = f"{_PREFILL}.{_QUALNAME}"
ENV = "SGLANG_NEURON_PD_PREFILL_FIRST_TOKEN"


def enabled() -> bool:
    from sglang_neuron.env_registry import zero_or_one

    return zero_or_one(ENV)


def _first_token_ready(req, in_flight) -> bool:
    from sglang.srt.managers.schedule_batch import FINISH_ABORT

    return (bool(req.stream) and id(req) in in_flight and len(req.output_ids) == 1 and req.send_token_offset == 0
            and not req.finished() and not isinstance(req.finished_reason, FINISH_ABORT)
            and not req.return_logprob)


def process_batch_result_disagg_prefill(original_fn, scheduler, batch, result, *args, **kwargs):
    """AROUND process_batch_result_disagg_prefill: upstream's, then the first token of each streamed request it put in
    flight goes to the tokenizer."""
    out = original_fn(scheduler, batch, result, *args, **kwargs)
    in_flight = {id(req) for req in scheduler.disagg_prefill_inflight_queue}
    ready = [req for req in batch.reqs if _first_token_ready(req, in_flight)]
    if ready:
        scheduler.output_streamer.stream_output(ready, False)
    return out


def register(registry, around) -> None:
    """On a PD prefill with SGLANG_NEURON_PD_PREFILL_FIRST_TOKEN=1."""
    from sglang_neuron.sglang_patches import source_guard

    source_guard.check(source_guard.resolve(_PREFILL, _QUALNAME), source_guard.pinned(_PREFILL, _QUALNAME), TARGET,
                       __name__)
    registry.register(TARGET, process_batch_result_disagg_prefill, around)
