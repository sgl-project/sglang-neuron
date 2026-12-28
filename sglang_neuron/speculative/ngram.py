# SPDX-License-Identifier: Apache-2.0
"""N-gram (prompt-lookup) speculative decoding of an aggregated server's greedy decode, ``--speculative-algorithm
NGRAM``, for a model that declares it (catalog.ModelSpec.speculative_algorithms).

Each decode step feeds a row S tokens (--speculative-num-draft-tokens): its last token and S - 1 drafts. The decode
graph samples the model's greedy token after each of them, and the row commits the drafts equal to those tokens up to
the first miss, then the model's token there: 1 to S tokens, each the greedy token of what stands before it. A plain
decode follows the same rule, but its one-token graph rounds differently in bf16, so where two tokens nearly tie the
answers can part.

The drafts are what followed the latest earlier occurrence of the request's last tokens in its own prompt and answer,
found by a scan of the host's token ids at every step. No index is kept, so a draft depends on nothing but the
request's own tokens: not on its neighbours, an earlier request of its id, a retraction or a cache flush.

SGLang's NGRAM worker drafts a token tree from a corpus shared by every request and verifies it with a tree mask, which
the decode kernel's static graphs do not take; this one keeps that worker's results (GenerationBatchResult,
NgramVerifyInput), so SGLang's scheduler and output processing run as they are."""

from __future__ import annotations

import numpy as np
import torch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.ngram_info import NgramVerifyInput

LONGEST_MATCH = 8  # tokens of a request's tail that a match compares
MAX_OCCURRENCES = 512  # the latest occurrences of the last token compared, which bounds a scan where it is frequent
RECENT = 4096  # the tokens scanned first; the whole context only when they settle no match


def _latest_match(ids: np.ndarray) -> tuple[int, bool]:
    """Where the longest part of the tail of ``ids`` (at most LONGEST_MATCH tokens) ended before, the latest place if
    several, -1 if the last token never occurred before; and whether tokens before ``ids`` could not change that."""
    last = len(ids) - 1
    hits = np.flatnonzero(ids[:-1] == ids[last])[-MAX_OCCURRENCES:]
    if not hits.size:
        return -1, False
    # no earlier occurrence would be compared, and no comparison below runs past the start of ``ids``
    settled = hits.size == MAX_OCCURRENCES and hits[0] >= LONGEST_MATCH - 1
    length = 1
    while length < LONGEST_MATCH:
        longer = hits[np.searchsorted(hits, length):]  # the token ``length`` places before a hit exists
        longer = longer[ids[longer - length] == ids[last - length]]
        if not longer.size:
            break
        hits, length = longer, length + 1
    return int(hits[-1]), settled or length == LONGEST_MATCH


def draft_tokens(prompt, output, count: int) -> np.ndarray:
    """``count`` draft tokens after ``prompt`` + ``output`` (arrays of token ids, one of them not empty): the tokens
    after the latest earlier match of its tail. A match closer to the end than ``count`` tokens repeats its period, and
    without a match the last token repeats (the graph takes S tokens a row either way)."""
    ids = np.concatenate((prompt[-RECENT:], output[-RECENT:]))[-RECENT:].astype(np.int64, copy=False)
    at, settled = _latest_match(ids)
    if not settled and len(prompt) + len(output) > RECENT:
        ids = np.concatenate((prompt, output)).astype(np.int64, copy=False)
        at, _ = _latest_match(ids)
    if at < 0:
        return np.repeat(ids[-1:], count)
    return ids[at + 1 + np.arange(count) % (len(ids) - 1 - at)]


def draft_batch(reqs, count: int) -> np.ndarray:
    """[requests, count] int64: each request's drafts, from its own tokens."""
    return np.stack([draft_tokens(req.origin_input_ids, req.output_ids, count) for req in reqs])


def _ends_answer(req, token: int) -> bool:
    """Whether ``token`` finishes ``req`` as SGLang's Req._check_token_based_finish decides."""
    tokenizer = req.tokenizer
    return (token in (req.sampling_params.stop_token_ids or ()) or token in (req.eos_token_ids or ())
            or tokenizer is not None and (token == tokenizer.eos_token_id
                                          or token in (tokenizer.additional_stop_token_ids or ())))


def accept_lengths(reqs, drafts: np.ndarray, tokens: np.ndarray, room: np.ndarray) -> np.ndarray:
    """[requests] int32: how many of a row's greedy ``tokens`` [requests, S] it commits, given its ``drafts``
    [requests, S - 1] and that the first ``room`` [requests] of the tokens are real: one past the drafts right up to the
    first miss, cut at max_new_tokens and after a token that ends the answer. SGLang takes the first stop string of the
    request's list that all the tokens of a step complete, before it looks for a stop token or at max_new_tokens. So
    tokens committed past either end could complete a string that hides the stop inside the answer."""
    lengths = np.minimum(1 + np.logical_and.accumulate(tokens[:, :-1] == drafts, axis=1).sum(axis=1), room)
    for i, req in enumerate(reqs):
        lengths[i] = min(lengths[i], max(1, req.sampling_params.max_new_tokens - len(req.output_ids)))
        if not req.sampling_params.ignore_eos:
            run = tokens[i, :lengths[i]].tolist()
            lengths[i] = next((j + 1 for j, token in enumerate(run) if _ends_answer(req, token)), len(run))
    return lengths.astype(np.int32)


class NgramWorker(BaseSpecWorker):
    """SGLang's spec worker of NGRAM on Neuron, on the synchronous schedule (--disable-overlap-schedule): the last
    step's tokens are in ``req.output_ids`` when the next step drafts."""

    def __init__(self, server_args, gpu_id: int, nccl_port: int, target_worker):
        super().__init__()
        self.server_args = server_args
        self._target_worker = target_worker
        self._draft_worker = None
        self.model_runner = target_worker.model_runner
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens

    @property
    def longest_context(self) -> int:
        """The largest context a decode graph takes: --context-length rounded up to whole kernel tiles."""
        return self.model_runner.model._runtime_for("decode").buckets.decode_contexts[-1]

    def clear_cache_pool(self) -> None:
        """A cache flush: there is no draft state to drop."""

    def add_external_corpus(self, corpus_id, token_chunks):
        raise ValueError("--speculative-algorithm NGRAM on Neuron drafts from a request's own tokens only and takes no "
                         "external corpus")

    def remove_external_corpus(self, corpus_id):
        raise ValueError(f"no external corpus {corpus_id!r}: NGRAM on Neuron takes none")

    def list_external_corpora(self) -> dict:
        return {}

    def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None) -> GenerationBatchResult:
        if batch.forward_mode.is_decode():
            return self._verify(batch)
        # a prefill samples its one token as without speculation
        result = self.target_worker.forward_batch_generation(batch)
        tokens = torch.zeros((len(batch.reqs), self.speculative_num_draft_tokens), dtype=torch.int64)
        tokens[:, 0] = result.next_token_ids
        return self._result(result, result.next_token_ids, tokens, torch.ones(len(batch.reqs), dtype=torch.int32),
                            batch.seq_lens.clone())

    def _verify(self, batch) -> GenerationBatchResult:
        """One decode step of S tokens a row, at the positions from the row's committed length on. SGLang restores the
        batch's fields after the forward.

        The S tokens have to lie inside the graph's context: for larger batches the decode kernel puts them in the last S
        places of its window, over any prior keys there. So the step's length, which picks the context, counts all S,
        and a row with less room than that before the end of the longest context starts ``back`` tokens earlier: it
        feeds its last committed tokens again, which writes their K/V again, and fewer drafts. That context is whole
        pages, so those slots are in its last page. The prefix cache shares whole pages only, and a request ends before
        it fills that one. Between --context-length and the end of the context the drafts have slots of the row's own:
        SGLang allocates 2 S past the committed length before each step, in a table that wide."""
        width = self.speculative_num_draft_tokens
        drafts = draft_batch(batch.reqs, width - 1)
        committed = batch.seq_lens
        back = (committed + width - self.longest_context).clamp(min=0).to(torch.int64)
        last = np.array([[req.output_ids[-1]] for req in batch.reqs], dtype=np.int64)
        ids = np.concatenate((last, drafts), axis=1)
        for i in back.nonzero().flatten().tolist():
            req, again = batch.reqs[i], int(back[i])
            tail = np.concatenate((req.origin_input_ids[-width:], req.output_ids[-width:]))[-1 - again:]
            ids[i] = np.concatenate((tail, drafts[i]))[:width]
        first = committed - back
        positions = first[:, None].to(torch.int64) + torch.arange(width)
        batch.input_ids = torch.from_numpy(ids).reshape(-1)
        batch.out_cache_loc = batch.req_to_token_pool.req_to_token[batch.req_pool_indices[:, None].long(),
                                                                   positions].reshape(-1)
        batch.seq_lens = batch.seq_lens_cpu = first + width
        batch.spec_info = NgramVerifyInput(positions=positions.reshape(-1), draft_token_num=width,
                                           new_seq_lens=committed)
        result = self.target_worker.forward_batch_generation(batch, is_verify=True)
        tokens = result.logits_output.neuron_sample["tokens"].view(-1, width)
        # the tokens after a row's last committed one, first in its row
        tokens = tokens.gather(1, (back[:, None] + torch.arange(width)).clamp(max=width - 1))
        lengths = torch.from_numpy(accept_lengths(batch.reqs, drafts, tokens.numpy(), width - back.numpy()))
        return self._result(result, tokens.reshape(-1), tokens, lengths, committed + lengths)

    def _result(self, result, next_token_ids, tokens, lengths, new_seq_lens) -> GenerationBatchResult:
        return GenerationBatchResult(
            logits_output=result.logits_output, next_token_ids=next_token_ids,
            can_run_cuda_graph=result.can_run_cuda_graph, accept_lens=lengths, new_seq_lens=new_seq_lens,
            next_draft_input=NgramVerifyInput(draft_token_num=self.speculative_num_draft_tokens,
                                              new_seq_lens=new_seq_lens, accept_tokens=tokens.reshape(-1),
                                              accept_lens=lengths),
            speculative_num_draft_tokens=self.speculative_num_draft_tokens)
