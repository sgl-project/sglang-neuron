# SPDX-License-Identifier: Apache-2.0
"""``--speculative-algorithm NEURON_EAGLE3`` (opt-in): Qwen3-VL's EAGLE-3 chain draft, verified and drafted inside the
decode family's graph (models/qwen3_vl_moe/eagle3.py, ``QWEN3_VL_SPEC_EAGLE3=<draft dir>``, ``QWEN3_VL_SPEC_K``).

It serves an aggregated server under SGLang's overlap schedule (greedy or drawn requests: the verify rows draw as the
plain decode does, keyed by position). A grammar request (SGLANG_NEURON_DEVICE_GRAMMAR=1) verifies no draft: one row a
step, masked as a plain decode's after SGLang's grammar barrier; the batch's other requests keep their drafts. A prefill runs the
target's own prefill (which also writes the prompt's draft K/V and the request's step state) with the chunk's next
tokens. A decode step's lengths, last tokens and drafts stay on the device (eagle3's step state), so the worker
launches each step from the host's committed lengths, which lag the device's by the step in flight, and returns at
once; the step's tokens (the accepted run and the new token, -1 after them, ``k + 1`` a request) reach the host when
SGLang processes the step (async_execution.take_pending_sample, which reads the accepted lengths off them), and
SGLang's spec-v2 result processor commits them.
"""

from __future__ import annotations

import logging
import os
import time

import torch

logger = logging.getLogger(__name__)

ALGORITHM = "NEURON_EAGLE3"


def is_neuron_eagle3(algorithm) -> bool:
    name = getattr(algorithm, "name", algorithm)
    return isinstance(name, str) and name.upper() == ALGORITHM


def chain_shape() -> tuple:
    from sglang_neuron.models.qwen3_vl_moe import eagle3

    k = eagle3.num_drafts()
    return k, 1, k + 1


def server_args_problems(server_args) -> list:
    from sglang_neuron.models.qwen3_vl_moe import eagle3

    problems = []
    if not eagle3.enabled():
        problems.append(f"no {eagle3.DRAFT_ENV} (the draft head's checkpoint directory)")
    names = ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")
    for name, value in zip(names, chain_shape()):
        given = getattr(server_args, name, None)
        if given is not None and int(given) != value:
            problems.append(f"--{name.replace('_', '-')} {given} (the draft chain is {value})")
    if str(getattr(server_args, "disaggregation_mode", "null") or "null") not in ("null", "prefill", "decode"):
        problems.append(f"--disaggregation-mode {server_args.disaggregation_mode}")
    if getattr(server_args, "disable_overlap_schedule", False):
        problems.append("--disable-overlap-schedule (the step's results reach the host through the overlap "
                        "schedule's deferred copy)")
    if getattr(server_args, "speculative_draft_model_path", None):
        problems.append(f"--speculative-draft-model-path (the head is {eagle3.DRAFT_ENV}'s)")
    return problems


def validate_server_args(server_args) -> None:
    problems = server_args_problems(server_args)
    if problems:
        raise ValueError(f"--speculative-algorithm {ALGORITHM} is not served with " + "; ".join(problems))


def _spec_algo_class():
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    class NeuronEagle3SpecAlgo(CustomSpecAlgo):
        def carries_draft_hidden_states(self) -> bool:
            return False

        def need_topk(self) -> bool:
            return False

        def supports_grammar_overlap(self) -> bool:
            # the worker takes SGLang's grammar barrier before it fills a grammar batch's masks
            return True

        def build_disagg_draft_input(self, batch, last_tokens_tensor, future_map):
            # a split-serving decode's prebuilt batch (requests whose KV the prefill sent): the drafts live on the
            # device (the worker seeds them, eagle3.CTRL_SEED), so SGLang's input relays the prefill's token only,
            # under the overlap schedule's future indices, as upstream EAGLE's does (merge_batch needs them)
            from sglang.srt.managers.overlap_utils import RelayPayload

            draft = placeholder_draft_input(len(batch.reqs))
            draft.bonus_tokens = last_tokens_tensor
            if batch.enable_overlap:
                draft.future_indices = batch.req_pool_indices
                future_map.publish(draft.future_indices, batch.seq_lens)
                future_map.stash(draft.future_indices, RelayPayload(bonus_tokens=last_tokens_tensor))
            return draft

        def create_future_map(self, device, req_to_token_pool, needs_cpu_seq_lens: bool = True,
                              needs_confidence_relay: bool = False):
            from sglang.srt.managers.overlap_utils import FutureMap

            return FutureMap(device, self, req_to_token_pool, needs_cpu_seq_lens, needs_confidence_relay)

        def handle_server_args(self, server_args) -> None:
            names = ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")
            for name, value in zip(names, chain_shape()):
                if getattr(server_args, name, None) is None:
                    setattr(server_args, name, value)

    return NeuronEagle3SpecAlgo


def placeholder_draft_input(n: int = 0):
    """The step's draft input for SGLang's bookkeeping: the drafts live on the device. Under the overlap schedule SGLang
    relays its ``bonus_tokens`` to the next step (FutureMap.stash), which reads none of them: n zeros."""
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.speculative.eagle_info import EagleDraftInput

    draft = EagleDraftInput(capture_hidden_mode=CaptureHiddenMode.NULL)
    draft.bonus_tokens = torch.zeros(n, dtype=torch.int64)
    return draft


def register() -> None:
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    try:
        SpeculativeAlgorithm.from_string(ALGORITHM)
        return
    except ValueError:
        pass
    SpeculativeAlgorithm.register(ALGORITHM, supports_overlap=True, validate_server_args=validate_server_args,
                                  spec_class=_spec_algo_class())(lambda server_args: worker_class())


def next_ids_of(req, start: int, n: int, vocab: int) -> list:
    """The next token of each row of the request's prefill chunk (its ``n`` rows from position ``start``): the
    prompt's (or its earlier output's) next token, -1 for the last token so far (its next is the prefill's sample).
    An image token (SGLang's pad hash, past the vocabulary) is the image token's id."""
    from sglang_neuron.models.qwen3_vl_moe import eagle3

    ids = list(req.origin_input_ids) + list(req.output_ids)
    out = []
    for p in range(start, start + n):
        t = int(ids[p + 1]) if p + 1 < len(ids) else -1
        out.append(eagle3.IMAGE_TOKEN if t >= vocab or t < -1 else t)
    return out


def rope_delta(req) -> int:
    """The request's M-RoPE decode shift (its shifted position less its text position; 0 for a text request)."""
    mm = getattr(req, "multimodal_inputs", None)
    delta = getattr(mm, "mrope_position_delta", None) if mm is not None else None
    return 0 if delta is None else int(torch.as_tensor(delta).reshape(-1)[0])


class StepClock:
    """Mean host times of the decode steps (``QWEN3_VL_SPEC_CLOCK=N``: log every N steps)."""

    def __init__(self, every: int):
        self.every, self.n, self.sums, self.last_exit = every, 0, {}, None
        self.accepted = self.rows = 0

    def add(self, name, ms):
        self.sums[name] = self.sums.get(name, 0.0) + ms

    def done(self):
        self.n += 1
        if self.every and self.n % self.every == 0:
            parts = " ".join(f"{k}={v / self.every:.3f}" for k, v in self.sums.items())
            logger.info("[eagle3] %d steps: mean ms %s; requests a step %.2f", self.n, parts, self.rows / self.every)
            self.sums, self.accepted, self.rows = {}, 0, 0


_WORKER = {}


def worker_class():
    if "cls" in _WORKER:
        return _WORKER["cls"]
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker as base

    class NeuronEagle3Worker(base):
        def __init__(self, server_args, gpu_id, nccl_port, target_worker, **kwargs):
            base.__init__(self)
            self.server_args = server_args
            self._target_worker = target_worker
            self._draft_worker = None
            self.k = chain_shape()[0]
            self.speculative_num_steps, self.topk, self.speculative_num_draft_tokens = chain_shape()
            self.req_to_token_pool, self.token_to_kv_pool_allocator = target_worker.get_memory_pool()
            self.vocab = int(target_worker.model_runner.model_config.vocab_size)
            self.clock = StepClock(int(os.environ.get("QWEN3_VL_SPEC_CLOCK", "0")))
            # a split-serving decode seeds each request it did not prefill at its first step (eagle3.CTRL_SEED):
            # request row -> the request whose step state the device holds there
            self.seeds_new = str(getattr(server_args, "disaggregation_mode", "null") or "null") == "decode"
            self.held = {}
            logger.info("%s worker: k = %d, the step state on the device", ALGORITHM, self.k)

        def init_cuda_graphs(self):
            return None

        @property
        def primary_draft_kv_pool(self):
            # split serving: the head's draft K/V and its last-row features, sent with the target's KV pages
            from sglang_neuron.models.qwen3_vl_moe import eagle3

            draft = self.model.spec_draft
            if draft.k_cache is None and eagle3.pd_early_bind() and eagle3.pd_role() in ("prefill", "decode"):
                # a PD prefill registers its KV before the model binds its caches: bind the head's buffers now (the
                # model's later bind keeps them), as the model's bind_kv_cache would
                pool = self._target_worker.model_runner.token_to_kv_pool
                draft.bind(pool.get_kv_buffer(self.model.start_layer)[0])
                logger.info("%s: the draft buffers bound for the PD transfer (%s=1)", ALGORITHM,
                            eagle3.PD_EARLY_BIND_ENV)
            return draft.pd_pool()

        def init_attention_backends(self):
            return None

        def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
            return None

        def block_accept_estimate_log_suffix(self):
            return None

        def dump_info_records(self):
            return None

        def clear_info_records(self) -> None:
            return None

        @property
        def model(self):
            return self._target_worker.model_runner.model

        def forward_batch_generation(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None,
                                     **kwargs):
            if pp_proxy_tensors is not None:
                raise RuntimeError(f"{ALGORITHM} runs without pipeline stages")
            mode = batch.forward_mode
            if mode.is_extend() or batch.is_extend_in_batch:
                result = self._prefill(batch)
            elif mode.is_idle() or not batch.reqs:
                result = self._empty()
            else:
                result = self._decode(batch, grammar_barrier)
            if on_publish is not None:
                on_publish(result.new_seq_lens)
            return result

        def _prefill(self, batch):
            from sglang_neuron.models.qwen3_vl_moe import eagle3

            for req, start, n in zip(batch.reqs, batch.prefix_lens, batch.extend_lens):
                eagle3.PREFILL_NEXT[int(req.kv.req_pool_idx)] = next_ids_of(req, int(start), int(n), self.vocab)
                eagle3.PREFILLED.add(int(req.kv.req_pool_idx))
                self.held[int(req.kv.req_pool_idx)] = req.rid
            result = self._target_worker.forward_batch_generation(batch)
            if os.environ.get("QWEN3_VL_SPEC_PD_DUMP"):
                self._dump_prefill(batch)
            result.next_draft_input = placeholder_draft_input(len(batch.reqs))
            result.new_seq_lens = batch.seq_lens
            return result

        def _empty(self):
            from sglang.srt.managers.utils import GenerationBatchResult

            empty = torch.zeros(0, dtype=torch.int64)
            return GenerationBatchResult(logits_output=None, next_token_ids=empty,
                                         accept_lens=empty.to(torch.int32), next_draft_input=placeholder_draft_input(),
                                         speculative_num_draft_tokens=self.k + 1, new_seq_lens=empty,
                                         can_run_cuda_graph=False)

        def _decode(self, batch, grammar_barrier=None):
            from sglang.srt.managers.utils import GenerationBatchResult

            t0 = time.perf_counter()
            clock = self.clock
            if clock.last_exit is not None:
                clock.add("between", (t0 - clock.last_exit) * 1e3)
            rows, lens, deltas, alloc, grammar = [], [], [], [], []
            if any(req.grammar is not None for req in batch.reqs):
                # a grammar request verifies no draft: one row, masked as a plain decode's, after the grammars have
                # taken the previous step's tokens (SGLang's grammar barrier, which the runtime takes after it builds
                # the step's other inputs); the other requests keep their drafts
                if not getattr(self.model._runtime_for("decode"), "_device_grammar", False):
                    raise RuntimeError(f"{ALGORITHM} masks grammar requests on the device: SGLANG_NEURON_DEVICE_GRAMMAR=1")
                if grammar_barrier is None:
                    raise RuntimeError(f"{ALGORITHM}: a grammar batch without SGLang's grammar barrier")
            else:
                grammar_barrier = None
            seeds = [] if self.seeds_new else None
            for req in batch.reqs:
                grammar.append(req.grammar is not None)
                rows.append(int(req.kv.req_pool_idx))
                lens.append(len(req.origin_input_ids) + len(req.output_ids))
                deltas.append(rope_delta(req))
                alloc.append(int(req.kv.kv_allocated_len))
            runtime = self.model._runtime_for("decode")
            req_to_token = self.req_to_token_pool.req_to_token
            if req_to_token.device.type != "cpu":
                req_to_token = req_to_token.cpu()
            if seeds is not None:
                for req, row, n in zip(batch.reqs, rows, lens):
                    if self.held.get(row) == req.rid:
                        seeds.append(None)
                    else:
                        # its first step here: the prefill's token and the prompt's last slot (position n - 2)
                        seeds.append((int(req.output_ids[-1]), int(req_to_token[row][n - 2])))
                        self.held[row] = req.rid
            if os.environ.get("QWEN3_VL_SPEC_PD_DUMP"):
                self._dump_first_steps(batch, rows, req_to_token, seeds)
            t1 = time.perf_counter()
            si = getattr(batch, "sampling_info", None)
            if si is not None:
                # the batch's grammars on its sampling info, as SGLang's ForwardBatch.init_new sets them (no
                # ForwardBatch is built here), for the plain decode's mask fill
                si.grammars = [req.grammar for req in batch.reqs] if any(grammar) else None
            logits_output = runtime.run_spec_step(rows, lens, deltas, req_to_token, alloc,
                                                  sampling_info=si,
                                                  no_drafts=grammar if any(grammar) else None,
                                                  grammar_barrier=grammar_barrier,
                                                  seeds=seeds if seeds and any(s is not None for s in seeds) else None)
            t2 = time.perf_counter()
            clock.rows += len(rows)
            # the host's lengths lag the device's by the step in flight; publish them without waiting for it
            res = GenerationBatchResult(
                logits_output=logits_output, next_token_ids=None, accept_lens=None,
                next_draft_input=placeholder_draft_input(len(rows)), speculative_num_draft_tokens=self.k + 1,
                new_seq_lens=torch.tensor(lens, dtype=torch.int64), can_run_cuda_graph=True)
            t3 = time.perf_counter()
            clock.add("inputs", (t1 - t0) * 1e3)
            clock.add("launch", (t2 - t1) * 1e3)
            clock.add("outputs", (t3 - t2) * 1e3)
            clock.last_exit = t3
            clock.done()
            return res

        def _dump_prefill(self, batch):
            """(test) QWEN3_VL_SPEC_PD_DUMP on a prefill: rank 0 saves the draft K/V at a finished prompt's slots and
            the feature at its last slot (carry_slots on a split prefill, else none), as prefill_<rid>.pt."""
            import torch.distributed as dist

            from sglang_neuron.backend.device_io import device_address

            if dist.is_initialized() and dist.get_rank() != 0:
                return
            done = self.__dict__.setdefault("_dumped_prefill", set())
            dr = self.model.spec_draft
            req_to_token = self.req_to_token_pool.req_to_token
            for req, start, n in zip(batch.reqs, batch.prefix_lens, batch.extend_lens):
                P = len(req.origin_input_ids)
                if len(done) >= int(os.environ.get("QWEN3_VL_SPEC_PD_DUMP_N", "4")) or int(start) + int(n) < P:
                    continue
                done.add(req.rid)
                slots = req_to_token[int(req.kv.req_pool_idx)][:P].to("cpu", torch.int64)
                d = dr.d
                k = dr.k_cache.to("cpu").reshape(-1, d).index_select(0, slots)
                v = dr.v_cache.to("cpu").reshape(-1, d).index_select(0, slots)
                feat = None
                if dr.carry_slots is not None:
                    C = dr.carry_slots.shape[0]
                    feat = dr.carry_slots.to("cpu").view(C, -1, d)[:, int(slots[-1])].reshape(-1)
                path = os.path.join(os.environ["QWEN3_VL_SPEC_PD_DUMP"], f"prefill_{req.rid}.pt")
                torch.save({"rid": req.rid, "prompt": list(req.origin_input_ids), "out": [], "k": k, "v": v,
                            "feat": feat, "split": True}, path)
                logger.info("[eagle3 dump] prefill %s: prompt %d, K at %#x, carry_slots at %s -> %s", req.rid, P,
                            device_address(dr.k_cache),
                            None if dr.carry_slots is None else hex(device_address(dr.carry_slots)), path)

        def _dump_first_steps(self, batch, rows, req_to_token, seeds):
            """(test) QWEN3_VL_SPEC_PD_DUMP=<dir>: rank 0 saves, before a request's first decode step here, the draft
            state that step reads: the draft K/V at the prompt's P slots and the pending row's feature (a normal
            server's carry row, a split decode's sent feature at the prompt's last slot). Up to
            QWEN3_VL_SPEC_PD_DUMP_N requests (default 4), each as <rid>.pt."""
            import torch.distributed as dist

            from sglang_neuron.models.qwen3_vl_moe import eagle3

            if dist.is_initialized() and dist.get_rank() != 0:
                return
            done = self.__dict__.setdefault("_dumped", set())
            limit = int(os.environ.get("QWEN3_VL_SPEC_PD_DUMP_N", "4"))
            dr = self.model.spec_draft
            for i, (req, row) in enumerate(zip(batch.reqs, rows)):
                if len(done) >= limit or req.rid in done:
                    continue
                first = (seeds[i] is not None) if seeds is not None else (row in eagle3.PREFILLED)
                if not first:
                    continue
                done.add(req.rid)
                P = len(req.origin_input_ids)
                slots = req_to_token[row][:P].to(torch.int64)
                d = dr.d
                k = dr.k_cache.to("cpu").reshape(-1, d).index_select(0, slots)
                v = dr.v_cache.to("cpu").reshape(-1, d).index_select(0, slots)
                if seeds is not None:
                    C = dr.carry_slots.shape[0]
                    feat = dr.carry_slots.to("cpu").view(C, -1, d)[:, int(slots[-1])].reshape(-1)
                else:
                    feat = dr.carry.to("cpu")[row]
                path = os.path.join(os.environ["QWEN3_VL_SPEC_PD_DUMP"], f"{req.rid}.pt")
                torch.save({"rid": req.rid, "prompt": list(req.origin_input_ids), "out": list(req.output_ids),
                            "k": k, "v": v, "feat": feat, "split": seeds is not None}, path)
                from sglang_neuron.backend.device_io import device_address

                logger.info("[eagle3 dump] %s: prompt %d, output so far %s, K at %#x -> %s", req.rid, P,
                            req.output_ids[-1:], device_address(dr.k_cache), path)

    _WORKER["cls"] = NeuronEagle3Worker
    return NeuronEagle3Worker
