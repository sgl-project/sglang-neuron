# SPDX-License-Identifier: Apache-2.0
"""SGLang speculative decoding for a decode kernel that runs its model's MTP layer itself.

``--speculative-algorithm NEURON_MTP`` is registered through SGLang's plugin API. The worker has no draft model or
draft pool: one device step verifies the previous step's drafts, accepts, drafts the next ones and keeps them on the
device. The worker launches that step and hands SGLang its results:

- ``next_token_ids [bs * (num_steps + 1)]`` (each request's accepted run, padded with -1) and ``accept_lens [bs]``,
  read back on the output thread like any async step;
- ``new_seq_lens`` from the host's own lagged lengths, since the device tracks the true lengths;
- a placeholder ``next_draft_input`` that only keys the next step's FutureMap rows.

A request keeps its kernel slot for life, and the worker tells the step which slots are fresh: a request new to its
slot, whose first step starts from the host's token.

The model supplies the step through its catalog entry (``catalog.ModelSpec.mtp_host``), a module that defines:

- ``NUM_STEPS``: the top-1 drafts its kernel chains a step;
- ``PREFILL_SETTING``: the setting the PD prefill of an MTP decode launches with;
- ``launch_problems(server_args) -> list`` and ``launch_warnings(server_args) -> list``: the model's own reasons the
  launch is not served, and what a served launch should know;
- ``StepHost(target_worker)``, with ``slot(req_pool_idx) -> int`` (a request row's kernel slot) and
  ``step(batch, slots, fresh) -> logits_output``, which launches one step for the batch's requests (their slots, and
  whether each is fresh) without reading it back;
- optionally ``AGGREGATED = True``: the model also serves an aggregated server, whose prefill writes the MTP layer's
  KV in the target's own prefill graph, so an extend batch runs the target alone and the request's first decode step
  is fresh.

Served on a PD decode (or an aggregated server where the host declares it), without logprobs: greedy requests, and
sampled ones under ``SGLANG_NEURON_SAMPLER=topk_topp``.
"""

from __future__ import annotations

import os

import importlib
import logging

import torch

logger = logging.getLogger(__name__)

ALGORITHM = "NEURON_MTP"
TOPK = 1  # the kernels chain top-1 drafts


def is_neuron_mtp(algorithm) -> bool:
    """Whether SGLang's speculative algorithm (a name, enum value or registered algorithm) is this one."""
    name = getattr(algorithm, "name", algorithm)
    return isinstance(name, str) and name.upper() == ALGORITHM


def model_host(server_args):
    """The launch's model's MTP step host (catalog.ModelSpec.mtp_host).

    Raises:
        ValueError: The model has no in-kernel MTP step.
    """
    from sglang_neuron.models import catalog

    architecture, spec = catalog.model_spec(server_args)
    if not spec.mtp_host:
        raise ValueError(f"--speculative-algorithm {ALGORITHM}: {architecture}'s decode runs no MTP step")
    return importlib.import_module(spec.mtp_host)


def chain_shape(host) -> tuple:
    """(speculative_num_steps, speculative_eagle_topk, speculative_num_draft_tokens) of the model's kernel chain."""
    return host.NUM_STEPS, TOPK, host.NUM_STEPS + 1


def server_args_problems(server_args, host=None) -> list:
    """Launch arguments this algorithm does not serve, one message each."""
    host = host or model_host(server_args)
    problems = []
    names = ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")
    for name, value in zip(names, chain_shape(host)):
        given = getattr(server_args, name, None)
        if given is not None and int(given) != value:
            problems.append(f"--{name.replace('_', '-')} {given} (the kernel's draft chain is {value})")
    mode = str(getattr(server_args, "disaggregation_mode", "null"))
    if mode == "prefill":
        problems.append("a --disaggregation-mode prefill (launch the prefill of an MTP decode without a speculative "
                        f"algorithm, with {host.PREFILL_SETTING})")
    elif mode != "decode" and not getattr(host, "AGGREGATED", False):
        problems.append("a server that is not a --disaggregation-mode decode (the step is the decode kernel's)")
    if getattr(server_args, "speculative_draft_model_path", None):
        problems.append("--speculative-draft-model-path (the draft is the checkpoint's own MTP layer)")
    if getattr(server_args, "disable_overlap_schedule", False):
        problems.append("--disable-overlap-schedule (the step is asynchronous: the host never waits for its tokens)")
    return problems + list(host.launch_problems(server_args))


def validate_server_args(server_args) -> None:
    host = model_host(server_args)
    problems = server_args_problems(server_args, host)
    if problems:
        raise ValueError(f"--speculative-algorithm {ALGORITHM} is not served with " + "; ".join(problems))
    for warning in host.launch_warnings(server_args):
        logger.warning("--speculative-algorithm %s: %s", ALGORITHM, warning)


def _spec_algo_class():
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    class NeuronMtpSpecAlgo(CustomSpecAlgo):
        """The registered algorithm: overlap scheduling, no draft hidden states over PD, no top-k relay."""

        def carries_draft_hidden_states(self) -> bool:
            return False

        def need_topk(self) -> bool:
            return False

        def create_future_map(self, device, req_to_token_pool, needs_cpu_seq_lens: bool = True,
                              needs_confidence_relay: bool = False):
            from sglang.srt.managers.overlap_utils import FutureMap

            return FutureMap(device, self, req_to_token_pool, needs_cpu_seq_lens, needs_confidence_relay)

        def handle_server_args(self, server_args) -> None:
            # fill in the kernel's chain shape where the launch left it unset
            names = ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")
            for name, value in zip(names, chain_shape(model_host(server_args))):
                if getattr(server_args, name, None) is None:
                    setattr(server_args, name, value)

        def build_disagg_draft_input(self, batch, last_tokens_tensor, future_map):
            """Publish newly transferred PD requests to the FutureMap so they join the running batch; the device
            takes their first token from the host on their first (fresh) step.
            """
            spec_info = placeholder_draft_input()
            if batch.enable_overlap:
                spec_info.future_indices = batch.req_pool_indices
                future_map.publish(spec_info.future_indices, batch.seq_lens)
            return spec_info

    return NeuronMtpSpecAlgo


def _extend_mode() -> int:
    """SGLANG_NEURON_MTP_EXTEND1_DECODE: 0 off; 1 a 1-token extend runs as a fresh step; 2 also an extend whose tokens
    but its last are a finished request's partial last page kept on the host (``_TailStore``)."""
    value = os.environ.get("SGLANG_NEURON_MTP_EXTEND1_DECODE", "0").strip() or "0"
    if value not in ("0", "1", "2"):
        raise ValueError(f"SGLANG_NEURON_MTP_EXTEND1_DECODE={value!r}: set 0, 1 or 2")
    return int(value)


def _prefix_key(ids, n: int) -> bytes:
    import hashlib
    from array import array

    return hashlib.blake2b(array("q", ids[:n]).tobytes(), digest_size=16).digest()


class _TailStore:
    """Host copies of finished requests' partial last KV pages (the tree keeps whole pages only), so a later request
    whose prompt ends inside such a page need not recompute its tail: keyed by the page-aligned prefix before the page
    (a hash of its token ids), each entry the page's valid tokens and one host copy per page tensor (every layer's K
    and V and the page side buffers: Hy3's sparse summaries) of this rank's block. Copies go through the runtime's
    batch DMA (host_pool.copy_pages_now): no graph of their own. Every rank keeps the same entries (the same requests
    finish everywhere), each its own blocks. LRU, ``capacity`` entries."""

    def __init__(self, capacity: int = 128):
        from collections import OrderedDict

        self.capacity = capacity
        self.entries = OrderedDict()
        self.hits = self.captures = 0
        self._timing = {"total": 0.0, "copy": 0.0}

    @staticmethod
    def _tensors(pool) -> list:
        from sglang_neuron.mem_cache.memory_pool import page_side_buffers

        return list(pool.k_buffer) + list(pool.v_buffer) + [side for _, side in page_side_buffers(pool)]

    def capture(self, tree, req, up_to: int) -> None:
        from sglang_neuron.mem_cache.host_pool import copy_pages_now, pinned_host_like

        page = int(tree.page_size)
        ids = req.full_untruncated_fill_ids
        # the page the prompt ends in: its prompt tokens' KV is written whatever the outputs did after them, and a
        # request re-sending the prompt matches the tree up to this page's start (its outputs filled the rest of it
        # with other tokens), so one entry a prompt serves every later request of it
        kv_end = len(req.origin_input_ids)
        start = kv_end // page * page
        if kv_end - start < 2 or int(up_to) < kv_end:
            return
        key = _prefix_key(ids, start)
        tail = tuple(ids[start:kv_end])
        held = self.entries.get(key)
        if held is not None and held[0] == tail:
            self.entries.move_to_end(key)  # the same prompt again: its page is held already
            return
        row = req.kv.req_pool_idx
        page_id = int(tree.req_to_token_pool.req_to_token[row, start]) // page
        pool = tree.token_to_kv_pool_allocator.get_kvcache()
        tensors = self._tensors(pool)
        on_neuron = tensors[0].device.type == "neuron"
        data = [pinned_host_like(t, 1, on_neuron) for t in tensors]
        copy_pages_now(tensors, [page_id], data, to_host=True)
        self.entries[key] = (tail, data)
        self.entries.move_to_end(key)
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        self.captures += 1

    def restore(self, pool, req_to_token, req, page: int) -> bool:
        """Write the stored page into the request's extend page if the stored tokens cover its extend but the last
        token; True when it did (the caller then scores the last token in a fresh step)."""
        from sglang_neuron.mem_cache.host_pool import copy_pages_now

        start = int(req.prefix_len)
        need = int(req.extend_len) - 1
        if start % page or need < 1 or need >= page:
            return False
        ids = req.full_untruncated_fill_ids
        entry = self.entries.get(_prefix_key(ids, start))
        if entry is None or len(entry[0]) < need or tuple(ids[start:start + need]) != entry[0][:need]:
            return False
        page_id = int(req_to_token[req.kv.req_pool_idx, start]) // page
        import time

        t0 = time.perf_counter()
        _restore_pages(self._tensors(pool), page_id, list(entry[1]), self._timing)
        self._timing["total"] += time.perf_counter() - t0
        self.entries.move_to_end(_prefix_key(ids, start))
        self.hits += 1
        if self.hits in (1, 10, 50) or self.hits % 200 == 0:
            n = self.hits
            logger.info("[neuron] tail store: %d hits, %d captures; restore mean %.1f ms (copy %.1f)",
                        n, self.captures, *(1e3 * self._timing[k] / n for k in ("total", "copy")))
        return True


_HANDLES = {}


def _restore_pages(tensors: list, page_id: int, host: list, timing: dict) -> None:
    """host_pool.copy_pages_now(to_host=False) of one page, timed, with the tensors' runtime handles and op columns
    cached (the pool's tensors live as long as the server), and without its device synchronize: the page is the one
    the scheduler just allocated for this extend, which no launched graph reads or writes (a finished request's pages
    return to the allocator only after its last step's result was processed), and the batch write has landed when it
    returns, before the fresh step that reads it is submitted. So the copy runs while the last decode step does."""
    import time

    from sglang_neuron.mem_cache import host_pool

    if tensors[0].device.type != "neuron":
        host_pool.copy_pages_now(tensors, [page_id], host, to_host=False)
        return
    key = tuple(id(t) for t in tensors)
    cached = _HANDLES.get(key)
    if cached is None:
        cached = _HANDLES[key] = ([host_pool._nrt_handle(t) for t in tensors],
                                  [t.storage_offset() * t.element_size() for t in tensors],
                                  host_pool.page_bytes_of(tensors))
    handles, base_off, page_bytes = cached
    cols = (host_pool._column(base_off), host_pool._column([h.data_ptr() for h in host]),
            host_pool._column(page_bytes))
    t0 = time.perf_counter()
    host_pool.nrt_batch_copy(handles, cols, [(page_id, 0, 1)], to_host=False)
    timing["copy"] += time.perf_counter() - t0


def _install_deferred_fallback() -> None:
    """Wrap Scheduler.process_batch_result (once a process): a deferred extend's result processed before any decode
    step took its rows (no step ran after it) runs them first, on the scheduler thread, instead of waiting forever."""
    if _TAILS.get("fallback"):
        return
    from sglang.srt.managers.scheduler import Scheduler

    original = Scheduler.process_batch_result

    def process_batch_result(self, batch, result, *args, **kwargs):
        logits = getattr(result, "logits_output", None)
        pending = getattr(logits, "neuron_pending_sample", None) if logits is not None else None
        if isinstance(pending, _DeferredFirstToken) and not pending.deferred.event.is_set():
            pending.deferred.worker._flush_deferred()
        return original(self, batch, result, *args, **kwargs)

    Scheduler.process_batch_result = process_batch_result

    # a deferred extend's row commits no token in its decode step (its token is the extend's result), which SGLang
    # counts as -1 correct drafts; that row verified no draft, so its histogram takes no entry
    from sglang.srt.managers.schedule_batch import Req

    histogram = Req.update_spec_correct_drafts_histogram

    def update_spec_correct_drafts_histogram(self, num_correct_drafts: int):
        if num_correct_drafts < 0:
            return
        return histogram(self, num_correct_drafts)

    Req.update_spec_correct_drafts_histogram = update_spec_correct_drafts_histogram
    _TAILS["fallback"] = True


_TAILS = {}


def _install_tail_capture() -> None:
    """Wrap UnifiedRadixCache.checkpoint_into_tree (once a process) so a finished request's partial last page reaches
    the tail store before the tree frees it."""
    if "store" in _TAILS:
        return
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    store = _TAILS["store"] = _TailStore()
    original = UnifiedRadixCache.checkpoint_into_tree

    def checkpoint_into_tree(self, req, *, up_to: int, **kwargs):
        if not getattr(self, "disable", False) and req.finished():
            store.capture(self, req, up_to)
        return original(self, req, up_to=up_to, **kwargs)

    UnifiedRadixCache.checkpoint_into_tree = checkpoint_into_tree
    logger.info("[neuron] NEURON_MTP: finished requests' partial last pages are kept on the host for reuse")


class _Deferred:
    """A 1-token (or tail-restored) extend batch whose first tokens come from the decode step that next runs its
    requests (under the overlap schedule SGLang's next decode batch already holds them, as rows new to their slots),
    or from a step of their own when no such step runs first (``NeuronMtpWorker._flush_deferred``)."""

    def __init__(self, batch, worker):
        import threading

        self.batch = _BatchSnapshot(batch)  # SGLang reuses and filters its batch objects after the forward
        self.n = len(self.batch.reqs)
        self.worker = worker
        self.event = threading.Event()
        self.pending = None
        self.rows = []


class _SamplingSnapshot:
    _FIELDS = ("temperatures", "top_ks", "top_ps", "min_ps", "sampling_seed")

    def __init__(self, info):
        for name in self._FIELDS:
            value = getattr(info, name, None)
            setattr(self, name, None if value is None else value.to("cpu").clone())


class _BatchSnapshot:
    """What a fresh step (run_mtp_step, mtp_step.host_rows) reads of a batch, copied when the extend is deferred."""

    def __init__(self, batch):
        self.reqs = list(batch.reqs)
        self.req_pool_indices = batch.req_pool_indices.to("cpu").clone()
        self.req_to_token_pool = batch.req_to_token_pool
        self.sampling_info = _SamplingSnapshot(batch.sampling_info)
        self.return_logprob = False


class _DeferredFirstToken:
    """The deferred extend's pending sample: its requests' first tokens, the rows ``rows`` of the step that ran them
    (fill_result, called by async_execution.take_pending_sample on the copy thread)."""

    def __init__(self, deferred: _Deferred):
        self.deferred = deferred
        self.top_logprobs_nums = [0] * deferred.n

    def fill_result(self, result) -> None:
        d = self.deferred
        d.event.wait()
        sample = d.pending.materialize(return_logprob=False)
        tokens = sample["tokens"]
        lens = sample["accept_lens"][d.rows]
        if any(int(x) != 1 for x in lens):
            raise RuntimeError(f"a deferred extend's rows committed {lens.tolist()} tokens")
        result.next_token_ids = tokens[d.rows, 0].reshape(-1)


class _RowsPending:
    """A decode step's pending sample with the deferred extends' rows emptied: their one token is the extend's result
    (_DeferredFirstToken), so the decode batch commits none for them."""

    def __init__(self, pending, rows: list):
        self._pending = pending
        self._rows = rows

    def __getattr__(self, name):
        return getattr(self._pending, name)

    def materialize(self, return_logprob=True):
        sample = dict(self._pending.materialize(return_logprob=return_logprob))
        tokens = sample["tokens"].clone()
        lens = sample["accept_lens"].clone()
        tokens[self._rows] = -1
        lens[self._rows] = 0
        sample["tokens"], sample["accept_lens"] = tokens, lens
        return sample


class _FirstTokenPending:
    """A fresh step's pending sample read as a prefill's: each row's first token (a fresh row commits only it) as the
    result's ``next_token_ids [bs]`` (async_execution.take_pending_sample calls ``fill_result``)."""

    def __init__(self, pending, n: int):
        self._pending = pending
        self._n = n
        self.top_logprobs_nums = getattr(pending, "top_logprobs_nums", [0] * n)

    def __getattr__(self, name):
        return getattr(self._pending, name)

    def fill_result(self, result) -> None:
        sample = self._pending.materialize(return_logprob=False)
        tokens = sample["tokens"]
        if getattr(tokens, "ndim", 1) == 2:
            lens = sample["accept_lens"]
            if any(int(x) != 1 for x in lens[: self._n]):
                raise RuntimeError(f"a 1-token extend's fresh step committed {lens[: self._n].tolist()} tokens")
            tokens = tokens[:, 0]
        result.next_token_ids = tokens[: self._n].reshape(-1)
        result.logits_output.neuron_sample = sample


def placeholder_draft_input():
    """The ``next_draft_input`` of a step; it only keys the next step's FutureMap rows."""
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.speculative.eagle_info import EagleDraftInput

    return EagleDraftInput(capture_hidden_mode=CaptureHiddenMode.NULL)


def validate_request(obj, preferred, server_args) -> None:
    """Refuse a sampled request unless the decode samples on the device (``SGLANG_NEURON_SAMPLER=topk_topp``, or
    ``temperature``, whose own admission refuses the top-k / top-p / min-p filters it does not apply), and any logprob
    request: the decode commits its accepted tokens on the device, and no logprobs leave it."""
    if not is_neuron_mtp(getattr(server_args, "speculative_algorithm", None)):
        return
    returns = getattr(obj, "return_logprob", False)
    if any(returns) if isinstance(returns, (list, tuple)) else bool(returns):
        raise ValueError(f"--speculative-algorithm {ALGORITHM} returns no logprobs (return_logprob): send the "
                         "request without them, or serve it from a decode without MTP")
    from sglang_neuron import sampling

    sampled = sampling.sampler_mode() in ("topk_topp", "temperature")
    if not sampled and not sampling.request_is_greedy(obj, preferred):
        raise ValueError(f"--speculative-algorithm {ALGORITHM} verifies greedy requests only (temperature 0 or "
                         "top_k 1): send the request greedy, or serve it from a decode without MTP")


def register() -> None:
    """Register ``NEURON_MTP`` with SGLang (in every process)."""
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    try:
        SpeculativeAlgorithm.from_string(ALGORITHM)
        return  # this process registered it already
    except ValueError:
        pass
    SpeculativeAlgorithm.register(ALGORITHM, supports_overlap=True, validate_server_args=validate_server_args,
                                  spec_class=_spec_algo_class())(lambda server_args: worker_class())


_WORKER = {}


def worker_class():
    """The worker class, a BaseSpecWorker subclass built on first use."""
    if "cls" in _WORKER:
        return _WORKER["cls"]
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker as base

    class NeuronMtpWorker(base):
        def __init__(self, server_args, gpu_id, nccl_port, target_worker):
            base.__init__(self)
            self.server_args = server_args
            self.gpu_id = gpu_id
            self._target_worker = target_worker
            self._draft_worker = None
            host = model_host(server_args)
            self.aggregated = bool(getattr(host, "AGGREGATED", False))
            self.speculative_num_draft_tokens = chain_shape(host)[2]
            self.req_to_token_pool, self.token_to_kv_pool_allocator = target_worker.get_memory_pool()
            self.host = host.StepHost(target_worker)
            # kernel slot -> request generation whose state the device holds
            self._slot_owner = {}
            if self.aggregated and _extend_mode() == 2:
                _install_tail_capture()
            self._deferred = []
            self._running_rows = 0  # rows of the last decode step: a deferred extend rides the next one
            if self.aggregated and _extend_mode() >= 1:
                _install_deferred_fallback()

        def seat(self, batch) -> tuple:
            """Each request's kernel slot, and whether it is new to that slot (a fresh step) or verifies the device's
            carry."""
            indices = batch.req_pool_indices.to("cpu").reshape(-1).tolist()
            generations = self.req_to_token_pool.req_generation[indices].tolist()
            slots, fresh = [], []
            for index, generation in zip(indices, generations):
                slot = self.host.slot(index)
                slots.append(slot)
                fresh.append(self._slot_owner.get(slot) != int(generation))
                self._slot_owner[slot] = int(generation)
            return slots, fresh

        def forward_batch_generation(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None,
                                     **kwargs):
            from sglang.srt.managers.utils import GenerationBatchResult

            mode = batch.forward_mode
            if self.aggregated and (mode.is_extend() or batch.is_extend_in_batch):
                # a one-chunk extend rides the decode step (_extend_one); any other first settles the deferred ones
                if self._extend_one(batch):
                    return self._extend_as_step(batch, on_publish)
                self._flush_deferred()
                self._running_rows = 0
            if mode.is_extend() or batch.is_extend_in_batch:
                if not self.aggregated:
                    raise RuntimeError(f"{ALGORITHM} serves a PD decode, which runs no extend batch ({mode})")
                # an aggregated server's prefill: the target's prefill graph writes the MTP layer's KV too, and the
                # request's first decode step takes its token from the host (fresh). Spec v2: the extend's lengths
                # are the batch's, before this iteration's tokens.
                result = self.target_worker.forward_batch_generation(batch)
                result.new_seq_lens = batch.seq_lens
                if on_publish is not None:
                    on_publish(result.new_seq_lens)
                # the prefill's sampled tokens ride the token relay: under the overlap schedule a request's first
                # step can launch before the host has its token (StepHost reads it from the relay)
                result.next_draft_input = placeholder_draft_input()
                result.next_draft_input.bonus_tokens = result.next_token_ids
                return result
            if pp_proxy_tensors is not None:
                raise RuntimeError(f"{ALGORITHM} runs without pipeline stages")
            reqs = batch.reqs
            if mode.is_idle() or not reqs:
                self._flush_deferred()
                # every rank launches every iteration; an idle step runs the target and emits nothing
                result = self.target_worker.forward_batch_generation(batch, is_verify=True)
                empty = torch.zeros(0, dtype=torch.int64)
                result.next_token_ids, result.accept_lens = empty, empty.to(torch.int32)
                result.speculative_num_draft_tokens = self.speculative_num_draft_tokens
                result.next_draft_input = placeholder_draft_input()
                result.new_seq_lens = empty
                if on_publish is not None:
                    on_publish(empty)
                return result
            logits_output = self._decode_step(batch)
            # the host's lengths lag the device's; publish them without waiting for this step
            new_seq_lens = torch.tensor([len(r.origin_input_ids) + len(r.output_ids) for r in reqs],
                                        dtype=torch.int64)
            if on_publish is not None:
                on_publish(new_seq_lens)
            return GenerationBatchResult(logits_output=logits_output, next_token_ids=None, accept_lens=None,
                                         speculative_num_draft_tokens=self.speculative_num_draft_tokens,
                                         next_draft_input=placeholder_draft_input(), new_seq_lens=new_seq_lens,
                                         can_run_cuda_graph=True)

        def _decode_step(self, batch):
            """A decode step of ``batch``. A deferred extend's request in it (its first step, new to its slot) scores its
            prompt's last token at that token's position, as a fresh row of a request with one output does: for the
            step its record reads as the prompt but its last token, plus that token as an output (mtp_step.host_rows),
            restored right after. The extend's result takes that row's token; the batch commits none for the row."""
            self._running_rows = len(batch.reqs)
            if not self._deferred:
                return self.host.step(batch, *self.seat(batch))
            index = {id(r): i for i, r in enumerate(batch.reqs)}
            riding = [d for d in self._deferred if all(id(r) in index for r in d.batch.reqs)]
            self._deferred = [d for d in self._deferred if d not in riding]
            self._flush_deferred()  # a deferred request this step lacks takes a step of its own first
            if not riding:
                return self.host.step(batch, *self.seat(batch))
            from array import array

            swapped = []
            for d in riding:
                d.rows = [index[id(r)] for r in d.batch.reqs]
                for r in d.batch.reqs:
                    swapped.append((r, r.origin_input_ids, r.output_ids))
                    r.origin_input_ids = r.origin_input_ids[:-1]
                    r.output_ids = array("q", [int(swapped[-1][1][-1])])
            try:
                slots, fresh = self.seat(batch)
                if not all(fresh[i] for d in riding for i in d.rows):
                    raise RuntimeError("a deferred extend's request already holds its carry slot")
                logits_output = self.host.step(batch, slots, fresh)
            finally:
                for r, origin, out in swapped:
                    r.origin_input_ids, r.output_ids = origin, out
            pending = logits_output.neuron_pending_sample
            for d in riding:
                d.pending = pending
                d.event.set()
            logits_output.neuron_pending_sample = _RowsPending(pending, [i for d in riding for i in d.rows])
            return logits_output

        def _flush_deferred(self) -> None:
            """Run the deferred extends' fresh rows in a step of their own (scheduler thread)."""
            deferred, self._deferred = self._deferred, []
            for d in deferred:
                if d.event.is_set():
                    continue
                slots, fresh = self.seat(d.batch)
                logits_output = self.host.step(d.batch, slots, fresh, extend_one=True)
                d.pending, d.rows = logits_output.neuron_pending_sample, list(range(d.n))
                d.event.set()

        def _extend_one(self, batch) -> bool:
            """Whether ``batch`` is a 1-token extend this worker runs as a fresh step instead of a prefill forward
            (SGLANG_NEURON_MTP_EXTEND1_DECODE=1): every request's whole prompt cached but its last token (SGLang
            always extends one), no output yet, no logprobs, and at most the largest decode batch."""
            mode = _extend_mode()
            if mode == 0:
                return False
            reqs = batch.reqs
            if not reqs or getattr(batch, "return_logprob", False):
                return False
            runtime = self.host._runtime()
            if len(reqs) > int(runtime.buckets.num_seqs_buckets[-1]):
                return False
            for req in reqs:
                if (len(req.output_ids) or int(req.extend_end) != len(req.origin_input_ids) or req.return_logprob
                        or int(req.extend_len) < 1):
                    return False
                if int(req.extend_len) > 1 and not (mode == 2 and self._tail_covers(req)):
                    return False
            # every rank decides from the same requests, so the restores below run on all or none
            if mode == 2:
                pool = self.token_to_kv_pool_allocator.get_kvcache()
                page = int(self.token_to_kv_pool_allocator.page_size)
                for req in reqs:
                    if int(req.extend_len) > 1 and not _TAILS["store"].restore(
                            pool, self.req_to_token_pool.req_to_token, req, page):
                        raise RuntimeError(f"the tail store refused request {req.rid} after covering it")
            return True

        def _tail_covers(self, req) -> bool:
            store = _TAILS.get("store")
            if store is None:
                return False
            page = int(self.token_to_kv_pool_allocator.page_size)
            start, need = int(req.prefix_len), int(req.extend_len) - 1
            if start % page or need >= page:
                return False
            ids = req.full_untruncated_fill_ids
            entry = store.entries.get(_prefix_key(ids, start))
            return entry is not None and len(entry[0]) >= need and tuple(ids[start:start + need]) == entry[0][:need]

        def _extend_as_step(self, batch, on_publish):
            """The 1-token extend as one decode step of fresh rows that score their prompts' last tokens (mtp_step
            host_rows ``extend_one``): it writes that position's KV (the slot the extend allocated) and samples each
            request's first output token, which the result carries as the prefill's ``next_token_ids``; the step's
            drafts stay in the rows' carry, so the request's next step verifies them (its slot is seated now)."""
            from sglang.srt.layers.logits_processor import LogitsProcessorOutput
            from sglang.srt.managers.utils import GenerationBatchResult

            n = len(batch.reqs)
            runtime = self.host._runtime()
            if self._running_rows and self._running_rows + n <= int(runtime.buckets.num_seqs_buckets[-1]):
                # the next decode step (which holds these requests, as rows new to their slots) scores their prompts'
                # last tokens: no step of their own
                deferred = _Deferred(batch, self)
                self._deferred.append(deferred)
                logits_output = LogitsProcessorOutput(next_token_logits=None, hidden_states=None)
                logits_output.neuron_pending_sample = _DeferredFirstToken(deferred)
                logits_output.neuron_sample = None
                logits_output.neuron_async = True
            else:
                slots, fresh = self.seat(batch)
                if not all(fresh):
                    raise RuntimeError("a 1-token extend's request already holds its carry slot")
                logits_output = self.host.step(batch, slots, fresh, extend_one=True)
                pending = logits_output.neuron_pending_sample
                logits_output.neuron_pending_sample = _FirstTokenPending(pending, n)
            result = GenerationBatchResult(logits_output=logits_output, next_token_ids=None, accept_lens=None,
                                           can_run_cuda_graph=True)
            result.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(result.new_seq_lens)
            result.next_draft_input = placeholder_draft_input()
            result.next_draft_input.bonus_tokens = torch.zeros(n, dtype=torch.int64)
            return result

    _WORKER["cls"] = NeuronMtpWorker
    return NeuronMtpWorker
