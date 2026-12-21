# SPDX-License-Identifier: Apache-2.0
"""``--speculative-algorithm NEURON_EAGLE3`` (opt-in): Qwen3-VL's EAGLE-3 chain draft, verified and drafted inside the
decode family's graph (models/qwen3_vl_moe/eagle3.py, ``QWEN3_VL_SPEC_EAGLE3=<draft dir>``, ``QWEN3_VL_SPEC_K``).

Stage 1 serves an aggregated server, host-synchronous (``--disable-overlap-schedule``), greedy requests without a
grammar: each decode step reads the last step's tokens and drafts on the host and launches the next verify step with
them. A prefill runs the target's own prefill (which also writes the prompt's draft K/V) with the chunk's next tokens.

Each request keeps its drafts on the host, keyed by its request id and the length they were drafted for; a request
whose length moved otherwise (its first step, a retraction) verifies no draft that step.

The worker hands SGLang each step's accepted run padded to ``k + 1`` tokens a request and the accepted lengths, which
SGLang's spec-v2 result processor commits.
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
    if str(getattr(server_args, "disaggregation_mode", "null")) != "null":
        problems.append("a disaggregated server (stage 1 serves an aggregated server)")
    if not getattr(server_args, "disable_overlap_schedule", False):
        problems.append("the overlap schedule (stage 1 is host-synchronous: add --disable-overlap-schedule)")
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


def placeholder_draft_input():
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.speculative.eagle_info import EagleDraftInput

    return EagleDraftInput(capture_hidden_mode=CaptureHiddenMode.NULL)


def register() -> None:
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    try:
        SpeculativeAlgorithm.from_string(ALGORITHM)
        return
    except ValueError:
        pass
    SpeculativeAlgorithm.register(ALGORITHM, supports_overlap=False, validate_server_args=validate_server_args,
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
            logger.info("[eagle3] %d steps: mean ms %s; tokens a request-step %.3f", self.n, parts,
                        (self.accepted + self.rows) / max(1, self.rows))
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
            # rid -> (length the drafts verify at, drafts)
            self.drafts = {}
            self.vocab = int(target_worker.model_runner.model_config.vocab_size)
            self.accept_cap = int(os.environ.get("QWEN3_VL_SPEC_ACCEPT_CAP", "-1"))
            self.clock = StepClock(int(os.environ.get("QWEN3_VL_SPEC_CLOCK", "0")))
            logger.info("%s worker: k = %d, host-synchronous", ALGORITHM, self.k)

        def init_cuda_graphs(self):
            return None

        def init_attention_backends(self):
            return None

        def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
            self.drafts.pop(rid, None)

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
                result = self._decode(batch)
            if on_publish is not None:
                on_publish(result.new_seq_lens)
            return result

        def _prefill(self, batch):
            from sglang_neuron.models.qwen3_vl_moe import eagle3

            for req, start, n in zip(batch.reqs, batch.prefix_lens, batch.extend_lens):
                if req.grammar is not None:
                    raise ValueError(f"{ALGORITHM} stage 1 serves requests without a grammar")
                eagle3.PREFILL_NEXT[int(req.kv.req_pool_idx)] = next_ids_of(req, int(start), int(n), self.vocab)
                self.drafts.pop(req.rid, None)
            result = self._target_worker.forward_batch_generation(batch)
            result.next_draft_input = placeholder_draft_input()
            result.new_seq_lens = batch.seq_lens
            return result

        def _empty(self):
            from sglang.srt.managers.utils import GenerationBatchResult

            empty = torch.zeros(0, dtype=torch.int64)
            return GenerationBatchResult(logits_output=None, next_token_ids=empty,
                                         accept_lens=empty.to(torch.int32), next_draft_input=placeholder_draft_input(),
                                         speculative_num_draft_tokens=self.k + 1, new_seq_lens=empty,
                                         can_run_cuda_graph=False)

        def _decode(self, batch):
            from sglang.srt.layers.logits_processor import LogitsProcessorOutput
            from sglang.srt.managers.utils import GenerationBatchResult

            from sglang_neuron.models.qwen3_vl_moe import eagle3

            t0 = time.perf_counter()
            clock = self.clock
            if clock.last_exit is not None:
                clock.add("between", (t0 - clock.last_exit) * 1e3)
            runtime = self.model._runtime_for("decode")
            # QWEN3_VL_SPEC_K_ROWS: fewer drafts in wide batches; outputs keep the server's width (self.k + 1)
            k = eagle3.drafts_for(runtime.buckets.seqs_bucket(len(batch.reqs)))
            Q, width = k + 1, self.k + 1
            rows, lens, last, drafts, alloc = [], [], [], [], []
            for req in batch.reqs:
                params = req.sampling_params
                if req.grammar is not None or float(params.temperature) > 0 and int(params.top_k) != 1:
                    raise ValueError(f"{ALGORITHM} stage 1 verifies greedy requests without a grammar")
                L = len(req.origin_input_ids) + len(req.output_ids)
                held = self.drafts.get(req.rid)
                rows.append(int(req.kv.req_pool_idx))
                lens.append(L)
                last.append(int(req.output_ids[-1]))
                drafts.append((held[1] + [-1] * k)[:k] if held is not None and held[0] == L else [-1] * k)
                alloc.append(int(req.kv.kv_allocated_len))
            t1 = time.perf_counter()
            out = runtime.run_spec_step(rows, lens, last, drafts, self.req_to_token_pool.req_to_token.cpu()
                                        if self.req_to_token_pool.req_to_token.device.type != "cpu"
                                        else self.req_to_token_pool.req_to_token, alloc)
            t2 = time.perf_counter()
            tokens = out["spec_tokens"].to(torch.int64)          # [n, Q]
            acc = out["spec_accept"].to(torch.int64)             # [n]
            if self.accept_cap >= 0:
                # QWEN3_VL_SPEC_ACCEPT_CAP (gate diagnostic): keep at most this many accepted drafts; with 0 every
                # token is a verify step's first row, so its output tests that row against other rows' contents
                acc = acc.clamp(max=self.accept_cap)
            nxt = out["spec_drafts"].to(torch.int64)             # [n, k]
            n = len(rows)
            col = torch.arange(Q).view(1, Q)
            ids = torch.full((n, width), -1, dtype=torch.int64)
            ids[:, :Q] = torch.where(col <= acc.view(n, 1), tokens, torch.full_like(tokens, -1))
            new_lens = torch.tensor(lens, dtype=torch.int64) + acc + 1
            for i, req in enumerate(batch.reqs):
                self.drafts[req.rid] = (int(new_lens[i]), nxt[i].tolist())
            clock.accepted += int(acc.sum())
            clock.rows += n
            res = GenerationBatchResult(
                logits_output=LogitsProcessorOutput(next_token_logits=None), next_token_ids=ids.reshape(-1),
                accept_lens=(acc + 1).to(torch.int32), next_draft_input=placeholder_draft_input(),
                speculative_num_draft_tokens=width, new_seq_lens=new_lens, can_run_cuda_graph=False)
            t3 = time.perf_counter()
            clock.add("inputs", (t1 - t0) * 1e3)
            clock.add("step", (t2 - t1) * 1e3)
            clock.add("outputs", (t3 - t2) * 1e3)
            clock.last_exit = t3
            clock.done()
            del eagle3
            return res

    _WORKER["cls"] = NeuronEagle3Worker
    return NeuronEagle3Worker
