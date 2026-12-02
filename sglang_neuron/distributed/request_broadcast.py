# SPDX-License-Identifier: Apache-2.0
"""The scheduler's request broadcast to its TP group over SGLang's shared-memory message queue, instead of SGLang's gloo
broadcast_pyobj. general_plugin registers it on a disaggregated decode without DP attention and on a PD prefill of one
replica (serving_policy.request_broadcast_shm). A decode with DP attention runs the DP identity, whose control fence
does the broadcast. The requests and their order are SGLang's. Only the transport changes.

The queue's waits spin on the scheduler thread: the writer (TP rank 0) in ``acquire_write`` until every reader took the
previous block, each reader in ``acquire_read`` until the next is written, every loop iteration, idle or not, each spin
step an ``os.sched_yield()``. That releases the GIL for about a microsecond and takes it straight back, faster than a
waiting thread wakes, so another Python thread of the process gets the GIL only once its wait outlasts the interpreter's
switch interval (5 ms by default) and forces a switch, and again for each of its next acquisitions. A gloo broadcast
waits in C with the GIL released. The PD prefill's NIXL transfer workers are such threads: each sends its room's KV
status to its 16 decode peers over ZMQ, a few GIL acquisitions a send. On TP rank 0, the queue's writer, that took
200 ms in the median and up to 2.7 s, against 4 ms on the other ranks, and the decode, which waits for the status of
every prefill rank, admitted the request that much later (the TTFT of a 300-token prompt went from 0.5 s to 0.6-3.2 s).
So the first queue broadcast of a process lowers its switch interval to ``SWITCH_INTERVAL_S``: a waiting thread then
forces its switch within that time, the KV statuses leave in a few milliseconds, and a thread that holds the GIL alone
(the scheduler thread, mostly) is not interrupted at all."""
import logging
import sys

logger = logging.getLogger(__name__)
_reported_groups = set()
#: The interpreter switch interval of a process whose scheduler waits in the queue (CPython's default is 5 ms).
SWITCH_INTERVAL_S = 2e-4


def _tp_group():
    """SGLang's TP group, from its group registry: the receiver holds no group."""
    from sglang.srt.distributed.parallel_state import get_tp_group

    return get_tp_group()


def broadcast_reqs_with_message_queue(original_fn, receiver, recv_reqs, local_reqs=None):
    """AROUND SchedulerRequestReceiver._broadcast_reqs_across_ranks. The source rank's local aborts (``local_reqs``)
    go along with its requests, as in SGLang. A group of one rank, or one without a message queue, keeps SGLang's
    broadcast."""
    group = _tp_group()
    if group.world_size == 1 or getattr(group, "mq_broadcaster", None) is None:
        return original_fn(receiver, recv_reqs, *(() if local_reqs is None else (local_reqs,)))
    if group.unique_name not in _reported_groups:
        logger.info("[neuron] request broadcast over the message queue of %s", group.unique_name)
        _reported_groups.add(group.unique_name)
        shorten_switch_interval()
    return group.broadcast_object(_with_local(recv_reqs, local_reqs))


def shorten_switch_interval(interval_s: float = SWITCH_INTERVAL_S) -> None:
    """Lower this process's interpreter switch interval to ``interval_s`` (never raise it): the module docstring."""
    if sys.getswitchinterval() > interval_s:
        sys.setswitchinterval(interval_s)
        logger.info("[neuron] interpreter switch interval %.1f ms: the request broadcast's waits spin with the GIL",
                    interval_s * 1e3)


def _with_local(reqs, local_reqs):
    """The source rank's requests followed by its local ones; ``reqs`` itself when it is None or there are no local
    ones."""
    return [*reqs, *local_reqs] if reqs is not None and local_reqs else reqs
