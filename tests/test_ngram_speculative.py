# SPDX-License-Identifier: Apache-2.0
"""CPU tests of ``--speculative-algorithm NGRAM`` (sglang_neuron/speculative/ngram.py). They run nothing on a device:

    SGLANG_PLATFORM=neuron SGLANG_NEURON_CPU_MODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \\
        python -m unittest discover -s tests

Without SGLang, nki or nkilib they are skipped."""

import importlib.util
import json
import os
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

MISSING = [name for name in ("torch", "sglang", "nki", "nkilib") if importlib.util.find_spec(name) is None]
if MISSING:
    raise unittest.SkipTest(f"not installed: {', '.join(MISSING)}")

import nki  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.fx.experimental.proxy_tensor import make_fx  # noqa: E402

from sglang.srt.arg_groups.overrides import resolution_result  # noqa: E402
from sglang.srt.managers.schedule_batch import Req  # noqa: E402
from sglang.srt.mem_cache.allocation_sizing import page_aligned_decode_alloc_lens  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402

from sglang_neuron.attention.backend import NeuronForwardMetadata  # noqa: E402
from sglang_neuron.mem_cache.memory_pool import _refuse_unsupported_pool_options  # noqa: E402
from sglang_neuron.model_executor.graph_runner import BucketConfig, NeuronModelRuntime  # noqa: E402
from sglang_neuron.model_executor.spec_worker import worker_of  # noqa: E402
from sglang_neuron.models import catalog  # noqa: E402
from sglang_neuron.models.glm4.sglang_model import Glm4ForCausalLM  # noqa: E402
from sglang_neuron.models.qwen3 import launch  # noqa: E402
from sglang_neuron.models.qwen3.sglang_model import Qwen3ForCausalLM  # noqa: E402
from sglang_neuron.models.qwen3_moe.sglang_model import Qwen3MoeForCausalLM  # noqa: E402
from sglang_neuron.models.transformer import model as transformer  # noqa: E402
from sglang_neuron.models.transformer.config import TransformerConfig  # noqa: E402
from sglang_neuron.ops.attention import attention_decode_paged as op  # noqa: E402
from sglang_neuron.speculative import ngram  # noqa: E402

PAGE, D, Q_HEADS, HIDDEN = 128, 16, 4, 32


def request(prompt=(1,), output=(2,), max_new_tokens=100, stop=(), eos=(), ignore_eos=False):
    return SimpleNamespace(
        origin_input_ids=np.array(prompt, dtype=np.int64), output_ids=np.array(output, dtype=np.int64), tokenizer=None,
        eos_token_ids=set(eos), sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens, ignore_eos=ignore_eos,
                                                                stop_token_ids=set(stop)))


def launch_buckets(context_length, rows=1):
    return BucketConfig.build(block_size=PAGE, max_model_len=context_length, attn_tp_size=1, max_running_requests=rows,
                              chunked_prefill_size=512, prefill=False, decode_context_ladder=True)


def dense_runtime(row_tokens, bucket):
    """A decode runtime of one layer that takes ``row_tokens`` tokens a row, with what its graph inputs need."""
    runtime = object.__new__(NeuronModelRuntime)
    runtime.__dict__.update(
        decode_row_tokens=row_tokens, decode_token_width=0, block_size=PAGE, sampler_mode="greedy", dcp=None,
        layer_names=["layers.0.self_attn"], sliding=[None], rank_tensor=torch.zeros(1, dtype=torch.int32),
        buckets=BucketConfig(PAGE, 1024, [], [bucket], [1024]), _decode_sampling_positions={}, _decode_cached_zero=None)
    return runtime


def verify(reqs, committed, *, width, contexts, sample, req_to_token=None):
    """NgramWorker's step for ``reqs``, row i on row i of ``req_to_token``, on a launch with decode graphs of
    ``contexts``: its result and what the forward got; ``sample(batch)`` stands for the graph."""
    table = torch.arange(len(reqs) * 2000).view(len(reqs), -1) if req_to_token is None else req_to_token
    batch = SimpleNamespace(reqs=reqs, seq_lens=torch.tensor(committed), req_pool_indices=torch.arange(len(reqs)),
                            req_to_token_pool=SimpleNamespace(req_to_token=table))
    seen = {}

    def forward(b, is_verify):
        seen.update(ids=b.input_ids.view(-1, width), slots=b.out_cache_loc.view(-1, width), seq_lens=b.seq_lens,
                    positions=b.spec_info.positions.view(-1, width))
        return SimpleNamespace(logits_output=SimpleNamespace(neuron_sample={"tokens": sample(b)}),
                               can_run_cuda_graph=True)

    worker = object.__new__(ngram.NgramWorker)
    worker.speculative_num_draft_tokens = width
    runtime = SimpleNamespace(buckets=SimpleNamespace(decode_contexts=contexts))
    worker.model_runner = SimpleNamespace(model=SimpleNamespace(_runtime_for={"decode": runtime}.__getitem__))
    worker._target_worker = SimpleNamespace(forward_batch_generation=forward)
    return worker._verify(batch), SimpleNamespace(**seen)


class DecodeOp(unittest.TestCase):
    """S tokens a row in one call, on the torch path."""

    def step(self, x, first, table, k, v, kv_heads):
        """One call for the tokens x [B, S, H] at positions ``first`` [B] on."""
        rows, tokens = x.shape[:2]
        positions = first[:, None] + torch.arange(tokens)
        slots = table.long().clamp(min=0).gather(1, positions // PAGE) * PAGE + positions % PAGE
        angle = positions.float()[None] / torch.arange(1, D // 2 + 1)[:, None, None]
        inputs = op.paged_decode_inputs(table, slots, positions, kv_heads=kv_heads, q_heads=Q_HEADS, page=PAGE)
        g = torch.Generator().manual_seed(1)
        w_qkv = torch.randn(HIDDEN, (Q_HEADS + 2 * kv_heads) * D, generator=g)
        w_out = torch.randn(Q_HEADS * D, HIDDEN, generator=g)
        with mock.patch.object(op, "can_run_kernel", lambda x: False):
            out = op.attention_decode_paged(
                x, w_qkv=w_qkv, bias_qkv=None, q_norm=torch.ones(1, D), k_norm=torch.ones(1, D), norm_eps=1e-6,
                cos=angle.cos(), sin=angle.sin(), k_cache=k, v_cache=v, inputs=inputs, softmax_scale=D ** -0.5,
                w_out=w_out)
        return out.reshape(rows, tokens, HIDDEN)

    def test_equals_one_token_steps(self):
        g = torch.Generator().manual_seed(0)
        # an empty prior, a row whose tokens cross a page, and one that starts a page
        first = torch.tensor([0, 126, 128])
        table = torch.tensor([[3, -1, -1, -1], [5, 1, -1, -1], [2, 6, -1, -1]], dtype=torch.int32)
        for kv_heads in (1, 2):
            # what a row must not read is large: its slots from its first new token on, and free pages
            k, v = (torch.full((8, kv_heads, PAGE, D), 1000.0) for _ in range(2))
            for row, prior in enumerate(first.tolist()):
                k[table[row, 0], :, :prior] = torch.randn(kv_heads, prior, D, generator=g)
                v[table[row, 0], :, :prior] = torch.randn(kv_heads, prior, D, generator=g)
            x = torch.randn(3, 4, HIDDEN, generator=g)
            k1, v1, k4, v4 = k.clone(), v.clone(), k.clone(), v.clone()
            want = torch.cat([self.step(x[:, i:i + 1], first + i, table, k1, v1, kv_heads) for i in range(4)], dim=1)
            got = self.step(x, first, table, k4, v4, kv_heads)
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(k4, k1)
            torch.testing.assert_close(v4, v1)

    def test_kernel_inputs(self):
        table = torch.tensor([[3, 4]], dtype=torch.int32)
        one = op.paged_decode_inputs(table, torch.tensor([3 * PAGE + 5]), torch.tensor([5]), kv_heads=2, q_heads=2,
                                     page=PAGE)
        self.assertEqual(one.table.tolist(), [[[6, 6], [7, 7]]])
        self.assertEqual(one.update_idx.tolist(), [[[6 * PAGE + 5], [7 * PAGE + 5]]])
        self.assertEqual((one.pos_ids.tolist(), one.max_context.tolist()), ([[5.0]], [6]))
        self.assertEqual(one.active_mask.tolist(), [[[[1], [1]]]])
        two = op.paged_decode_inputs(table, torch.tensor([[3 * PAGE + 5, 3 * PAGE + 6]]), torch.tensor([[5, 6]]),
                                     kv_heads=1, q_heads=1, page=PAGE)
        self.assertEqual(two.update_idx.tolist(), [[3 * PAGE + 5, 3 * PAGE + 6]])
        self.assertEqual(two.pos_ids.tolist(), [[5.0, 5.0]])  # both read the prior of the first
        self.assertEqual(two.active_mask[:, 0, 0].tolist(), [[1, 1], [0, 1]])  # [key, query]
        self.assertIsNone(two.max_context)

    def test_the_traced_mask(self):
        """A one-token graph takes the mask as a constant; S tokens compute it in fp32 and cast it last."""
        def traced(tokens):
            graph = make_fx(lambda table, slots, positions: tuple(
                t for t in vars(op.paged_decode_inputs(table, slots, positions, kv_heads=2, q_heads=2,
                                                       page=PAGE)).values() if t is not None))(
                torch.tensor([[3, 4]], dtype=torch.int32), torch.arange(tokens)[None], torch.arange(tokens)[None]).graph
            return [(n.target.overloadpacket.__name__, n.meta["tensor_meta"].dtype) for n in graph.nodes
                    if n.op == "call_function"]

        self.assertFalse({"triu", "tril", "repeat"} & set(dict(traced(1))))
        four = traced(4)
        self.assertEqual((dict(four)["triu"], dict(four)["repeat"]), (torch.float32, torch.float32))
        self.assertEqual([name for name, dtype in four if dtype == torch.uint8], ["_to_copy"])


class DecodeGraph(unittest.TestCase):
    def test_equals_one_token_steps(self):
        """The dense models' decode graph on flat [rows * S] inputs, in fp32 on the torch path. As many rows as tokens a
        row, so that swapping the two fails by value."""
        rows = width = 4
        group = SimpleNamespace(world_size=1, rank_in_group=0, device_group=None)
        config = TransformerConfig(vocab_size=50, hidden_size=HIDDEN, intermediate_size=48, num_hidden_layers=2,
                                   num_attention_heads=Q_HEADS, num_key_value_heads=2, head_dim=D, rms_norm_eps=1e-6,
                                   rope_theta=1e4, rotary_dim=D, qk_norm=True)
        g = torch.Generator().manual_seed(0)
        first = torch.tensor([0, 3, 126, 128])
        table = torch.tensor([[1, -1], [2, -1], [3, 4], [5, 6]], dtype=torch.int32)
        ids = torch.randint(0, 50, (rows, width), generator=g)
        with (mock.patch.object(transformer, "DTYPE", torch.float32),
              mock.patch.object(transformer, "get_attn_tp_group", lambda: group),
              mock.patch.object(transformer.groups, "get_neuron_attn_tp_group", lambda: group),
              mock.patch.object(op, "can_run_kernel", lambda x: False)):
            graph = transformer.TransformerForCausalLM(config, "decode")
            for p in graph.parameters():
                p.data = torch.randn(p.shape, generator=g) / HIDDEN ** 0.5
            names = [layer.self_attn.name for layer in graph.layers]
            prior = {name: tuple(torch.randn(7, 2, PAGE, D, generator=g) for _ in "kv") for name in names}

            def steps(size):
                caches = {name: tuple(c.clone() for c in kv) for name, kv in prior.items()}
                graph.bind_kv_cache(caches)
                logits = []
                for at in range(0, width, size):
                    positions = first[:, None] + torch.arange(at, at + size)
                    slots = table.long().gather(1, positions // PAGE) * PAGE + positions % PAGE
                    md = dict(block_table_tensor=table, slot_mapping=slots.flatten(), block_size=PAGE)
                    out = graph(ids[:, at:at + size].flatten(), positions.flatten(), dict.fromkeys(names, md),
                                torch.arange(rows * size), torch.zeros(1, dtype=torch.int32))
                    logits.append(out.view(rows, size, -1))
                return torch.cat(logits, dim=1), caches

            (got, got_kv), (want, want_kv) = steps(width), steps(1)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_kv, want_kv, rtol=1e-4, atol=1e-4)
        self.assertFalse(torch.equal(got_kv[names[0]][0], prior[names[0]][0]))


class Drafts(unittest.TestCase):
    def reference(self, ids, count):
        """The definition of draft_tokens, one position at a time."""
        def matched(at):
            n = 0
            while n < min(ngram.LONGEST_MATCH, at + 1) and ids[at - n] == ids[len(ids) - 1 - n]:
                n += 1
            return n
        at = max(range(len(ids) - 1), key=lambda i: (matched(i), i), default=None)
        if at is None or not matched(at):
            return [ids[-1]] * count
        out = list(ids)
        for i in range(count):
            out.append(out[at + 1 + i])
        return out[len(ids):]

    def test_latest_longest_match(self):
        rng = np.random.default_rng(0)
        for trial in range(300):
            ids = rng.integers(0, int(rng.integers(1, 12)), size=int(rng.integers(1, 60))).tolist()
            cut = int(rng.integers(0, len(ids)))
            got = ngram.draft_tokens(np.array(ids[:cut], np.int64), np.array(ids[cut:], np.int64), 7)
            self.assertEqual(got.tolist(), self.reference(ids, 7), ids)

    def test_match_before_the_recent_tokens(self):
        tail = list(range(1, 9))
        prompt = tail + [77, 78, 79] + [50] * (ngram.RECENT + 10)
        self.assertEqual(ngram.draft_tokens(np.array(prompt), np.array(tail), 3).tolist(), [77, 78, 79])
        # a shorter match among them does not hide it
        self.assertEqual(ngram.draft_tokens(np.array(prompt + [8, 60, 61, 62]), np.array(tail), 3).tolist(),
                         [77, 78, 79])

    def test_a_match_that_starts_before_the_recent_tokens(self):
        # MAX_OCCURRENCES of the last token among the recent tokens, the longest match cut by their first
        ids = [1, 2, 99] + [3, 2, 4] * 511 + [0] * 2559 + [1, 2]
        self.assertEqual(ngram.draft_tokens(np.array(ids[:-1]), np.array(ids[-1:]), 1).tolist(), [99])
        tail = list(range(11, 19))
        for cut in range(1, 8):  # the tokens of the full match before the recent ones; a later match has the rest
            recent = tail[cut:] + [99] + [3, 18, 4] * (ngram.MAX_OCCURRENCES - 2) + tail[cut:] + [77]
            ids = tail[:cut] + recent + [0] * (ngram.RECENT - len(recent) - len(tail)) + tail
            self.assertEqual(ngram.draft_tokens(np.array(ids[:-1]), np.array(ids[-1:]), 1).tolist(), [99], cut)

    def test_only_the_latest_occurrences_are_compared(self):
        """What bounds a scan: the longest match is given up when 512 later places have the last token."""
        for later, draft in ((511, 99), (512, 4)):
            ids = np.array([1, 2, 99] + [3, 2, 4] * later + [1, 2])
            self.assertEqual(ngram.draft_tokens(ids[:-1], ids[-1:], 1).tolist(), [draft])

    def test_a_request_drafts_from_its_own_tokens(self):
        alone = request([5, 6, 7, 5], [6])
        other = request([6, 9, 9, 9], [6])
        self.assertEqual(ngram.draft_batch([other, alone], 1).tolist(), [[9], [7]])


class Accept(unittest.TestCase):
    def length(self, drafts, tokens, room=4, **kwargs):
        got = ngram.accept_lengths([request(**kwargs)], np.array([drafts]), np.array([tokens]), np.array([room]))
        self.assertEqual(got.dtype, np.int32)
        return got.tolist()[0]

    def test_up_to_the_first_miss(self):
        self.assertEqual(self.length([5, 6, 7], [5, 6, 7, 8]), 4)
        self.assertEqual(self.length([5, 0, 7], [5, 6, 7, 8]), 2)  # 7 is right only after a miss
        self.assertEqual(self.length([0, 6, 7], [5, 6, 7, 8]), 1)

    def test_answer_ends(self):
        run = ([5, 6, 7], [5, 6, 7, 8])
        self.assertEqual(self.length(*run, room=2), 2)
        self.assertEqual(self.length(*run, output=[2] * 8, max_new_tokens=10), 2)
        self.assertEqual(self.length(*run, stop=[6]), 2)
        self.assertEqual(self.length(*run, eos=[5]), 1)
        self.assertEqual(self.length(*run, stop=[6], eos=[5], ignore_eos=True), 4)

    def test_the_tokenizers_stop_tokens_end_an_answer(self):
        for eos, additional, length in ((6, None, 2), (None, {5}, 1), (7, {6}, 2), (None, None, 4)):
            req = request()
            req.tokenizer = SimpleNamespace(eos_token_id=eos, additional_stop_token_ids=additional)
            got = ngram.accept_lengths([req], np.array([[5, 6, 7]]), np.array([[5, 6, 7, 8]]), np.array([4]))
            self.assertEqual(got.tolist(), [length], (eos, additional))

    def test_a_stop_string_past_the_budget_hides_none_inside_it(self):
        """SGLang's own finish: X, then a step that accepts A, B, C, D with two tokens left."""
        tokenizer = SimpleNamespace(eos_token_id=None, additional_stop_token_ids=None,
                                    encode=lambda text, add_special_tokens=False: [ord(c) for c in text],
                                    decode=lambda ids: "".join(map(chr, ids)))
        for stops in (dict(stop=["C", "A"]), dict(stop="C", stop_regex="A")):
            params = SamplingParams(max_new_tokens=3, **stops)
            params.normalize(tokenizer)
            req = Req("r", "", array("q", [1]), params, vocab_size=1000)
            req.tokenizer = tokenizer
            req.output_ids.append(ord("X"))
            tokens = np.array([[ord(c) for c in "ABCD"]])
            accepted = int(ngram.accept_lengths([req], tokens[:, :-1], tokens, np.array([4]))[0])
            req.output_ids.extend(tokens[0, :accepted].tolist())
            req.update_finish_state(accepted)
            self.assertEqual(tokenizer.decode(req.output_ids[:req.finished_len]), "XA", stops)
            self.assertEqual(req.finished_reason.to_json()["type"], "stop", stops)


class Worker(unittest.TestCase):
    REQS = [request([5, 6, 7, 5], [6]), request([1, 2, 3], [4])]

    def test_verify_step(self):
        """The S tokens go to the positions and slots from the committed length on, and the accepted count moves it."""
        result, seen = verify(self.REQS, [4, 3], width=3, contexts=[100],
                              sample=lambda batch: torch.tensor([7, 5, 9, 9, 9, 9]))
        self.assertEqual(seen.ids.tolist(), [[6, 7, 5], [4, 4, 4]])
        self.assertEqual(seen.positions.tolist(), [[4, 5, 6], [3, 4, 5]])
        self.assertEqual(seen.slots.tolist(), [[4, 5, 6], [2003, 2004, 2005]])
        self.assertEqual(seen.seq_lens.tolist(), [7, 6])  # the context holds all S tokens
        self.assertEqual(result.accept_lens.tolist(), [3, 1])
        self.assertEqual(result.new_seq_lens.tolist(), [7, 4])
        self.assertEqual(result.next_token_ids.tolist(), [7, 5, 9, 9, 9, 9])

    def test_the_last_steps_stay_inside_the_context(self):
        """One place is left before the end of the context for the first row, two for the second: they feed committed
        tokens again, and commit only what follows their last one."""
        result, seen = verify(self.REQS, [4, 3], width=3, contexts=[5],
                              sample=lambda batch: torch.tensor([8, 8, 7, 8, 4, 9]))
        self.assertEqual(seen.ids.tolist(), [[7, 5, 6], [3, 4, 4]])
        self.assertEqual(seen.positions.tolist(), [[2, 3, 4], [2, 3, 4]])
        self.assertEqual(seen.slots.tolist(), [[2, 3, 4], [2002, 2003, 2004]])
        self.assertEqual(seen.seq_lens.tolist(), [5, 5])
        self.assertEqual(result.accept_lens.tolist(), [1, 2])
        self.assertEqual(result.new_seq_lens.tolist(), [5, 5])
        tokens = result.next_token_ids.view(2, 3)
        self.assertEqual((tokens[0, :1].tolist(), tokens[1, :2].tolist()), ([7], [4, 9]))

    def test_the_context_of_a_step(self):
        buckets = BucketConfig(PAGE, 1024, [], [1], [256, 512, 1024])
        for committed, context in ((252, 256), (253, 512), (508, 512), (509, 1024), (1020, 1024), (1023, 1024)):
            _, seen = verify([request([1] * committed)], [committed], width=4, contexts=buckets.decode_contexts,
                             sample=lambda batch: torch.zeros(4, dtype=torch.int64))
            self.assertEqual(buckets.decode_context(int(seen.seq_lens.max())), context, committed)
            self.assertLess(int(seen.positions.max()), context)

    def test_no_shared_page_is_written_again(self):
        """Whatever --context-length is, a step writes from its row's committed length on, or in the last page of the
        largest context, which no request fills; and to slots SGLang has allocated to the row."""
        width = 8
        for context_length in (512, 1000, 1024, 1025, 1031, 1100, 1279, 1280):
            contexts = launch_buckets(context_length).decode_contexts
            for committed in range(context_length - 20, context_length):
                _, seen = verify([request([1] * committed)], [committed], width=width, contexts=contexts,
                                 sample=lambda batch: torch.zeros(width, dtype=torch.int64))
                first, last = int(seen.positions.min()), int(seen.positions.max())
                self.assertGreaterEqual(first, min(committed, contexts[-1] - PAGE), (context_length, committed))
                self.assertLess(last, contexts[-1])
                kv = SimpleNamespace(kv_committed_len=committed, kv_allocated_len=committed)
                _, allocated, _ = page_aligned_decode_alloc_lens([SimpleNamespace(kv=kv)], reserve=2 * width,
                                                                 page_size=PAGE)
                self.assertLess(last, allocated[0])

    def test_a_shared_prefix_keeps_its_bits(self):
        """Two requests on the same 1,024 cached tokens, at --context-length 1031 and S = 8."""
        committed, width = 1024, 8
        contexts = launch_buckets(1031).decode_contexts
        shared = list(range(1, 9))
        table = torch.tensor([shared + [9], shared + [10]], dtype=torch.int32)
        req_to_token = (table.long()[:, :, None] * PAGE + torch.arange(PAGE)).flatten(1)
        g = torch.Generator().manual_seed(0)
        k, v = torch.randn(11, 1, PAGE, D, generator=g), torch.randn(11, 1, PAGE, D, generator=g)
        before = k.clone(), v.clone()

        def graph(batch):
            inputs = op.paged_decode_inputs(table, batch.out_cache_loc.view(2, width),
                                            batch.spec_info.positions.view(2, width), kv_heads=1, q_heads=Q_HEADS,
                                            page=PAGE)
            flat = torch.zeros(D // 2, 2, width)
            with mock.patch.object(op, "can_run_kernel", lambda x: False):
                op.attention_decode_paged(
                    torch.randn(2, width, HIDDEN, generator=g), w_qkv=torch.randn(HIDDEN, (Q_HEADS + 2) * D),
                    bias_qkv=None, q_norm=None, k_norm=None, norm_eps=1e-6, cos=flat + 1, sin=flat, k_cache=k,
                    v_cache=v, inputs=inputs, softmax_scale=1.0, w_out=torch.randn(Q_HEADS * D, HIDDEN))
            return torch.zeros(2 * width, dtype=torch.int64)

        verify([request([1] * committed) for _ in range(2)], [committed] * 2, width=width, contexts=contexts,
               sample=graph, req_to_token=req_to_token)
        for now, then in zip((k, v), before):
            self.assertTrue(torch.equal(now[shared], then[shared]))
            self.assertFalse(torch.equal(now[9:], then[9:]))


class Kernel(unittest.TestCase):
    """The worker's steps on the real NKI kernel in bf16, in nki's simulator, with Qwen3's QK norm and RoPE."""

    ROWS, WIDTH, KV_HEADS, HEADS, D, HIDDEN = 64, 8, 1, 8, 128, 512
    BOUND = 0.02  # the relative error of a row's output that bf16 rounding is allowed

    def attention(self, tokens, first, context, k, v, kernel=True):
        """The outputs [B, S, H] for the embedded ``tokens`` [B, S, H] at positions ``first`` [B] on; writes k and v."""
        rows, width = tokens.shape[:2]
        positions = first[:, None] + torch.arange(width)
        slots = self.table.gather(1, positions // PAGE) * PAGE + positions % PAGE
        out = self.call(tokens, self.table[:rows, :context // PAGE].to(torch.int32), slots, positions, k, v, kernel)
        return out.reshape(rows, width, -1)

    def call(self, tokens, table, slots, positions, k, v, kernel=True):
        inputs = op.paged_decode_inputs(table, slots, positions, kv_heads=self.KV_HEADS, q_heads=self.HEADS, page=PAGE)
        positions = positions.view(tokens.shape[:2])
        angle = positions.float()[None] / (1e6 ** (torch.arange(0, self.D, 2) / self.D))[:, None, None]
        with (mock.patch.object(op, "can_run_kernel", lambda x: kernel),
              mock.patch.object(op, "get_logical_nc_config", lambda: 2),
              mock.patch.object(op, "wrap_nki", nki.simulate)):
            return op.attention_decode_paged(
                tokens, **self.weights, bias_qkv=None, norm_eps=1e-6, cos=angle.cos().to(torch.bfloat16),
                sin=angle.sin().to(torch.bfloat16), k_cache=k, v_cache=v, inputs=inputs, softmax_scale=self.D ** -0.5)

    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.buckets = BucketConfig(PAGE, 2048, [], [self.ROWS], [1024, 2048])
        pages = 2048 // PAGE + 1  # with room past the context, as SGLang's table has
        self.table = 1 + torch.randperm(self.ROWS * pages, generator=g).view(self.ROWS, pages)
        shape = (self.ROWS * pages + 1, self.KV_HEADS, PAGE, self.D)
        self.k, self.v = torch.randn(shape, generator=g).to(torch.bfloat16), torch.zeros(shape, dtype=torch.bfloat16)
        width = (self.HEADS + 2 * self.KV_HEADS) * self.D
        self.weights = {name: w.to(torch.bfloat16) for name, w in dict(
            w_qkv=torch.randn(self.HIDDEN, width, generator=g) / self.HIDDEN ** 0.5,
            w_out=torch.randn(self.HEADS * self.D, self.HIDDEN, generator=g) / self.HIDDEN ** 0.5,
            q_norm=1 + 0.2 * torch.randn(1, self.D, generator=g),
            k_norm=1 + 0.2 * torch.randn(1, self.D, generator=g)).items()}
        self.embedding = torch.randn(10, self.HIDDEN, generator=g).to(torch.bfloat16)

    def assert_near(self, got, want, what):
        error = (got.float() - want.float()).norm(dim=-1) / want.float().norm(dim=-1)
        self.assertLessEqual(float(error.max()), self.BOUND, what)

    def test_one_token_a_row(self):
        """Flat inputs of a plain decode: the output is [B, H], as the model's all-reduce takes it."""
        positions = torch.tensor([5, 127, 128, 1000])
        slots = self.table.gather(1, positions[:, None] // PAGE)[:, 0] * PAGE + positions % PAGE
        x, table = self.embedding[:4, None], self.table[:4, :8].to(torch.int32)
        got, want = (self.call(x, table, slots, positions, self.k.clone(), self.v.clone(), kernel)
                     for kernel in (True, False))
        self.assertEqual((got.shape, want.shape), ((4, self.HIDDEN),) * 2)

    def test_a_prior_above_8k(self):
        """S tokens a row on the kernel's flash-attention path equal one-token steps of the torch path."""
        context, width, first = 8448, 4, torch.tensor([8190, 8440])
        self.table = self.table.flatten()[:2 * (context // PAGE + 1)].view(2, -1)
        slots = (self.table[:, :, None] * PAGE + torch.arange(PAGE)).flatten(1)
        # the rows' last keys carry the value of their whole prior, and the slots of rejected drafts another
        for row, prior in enumerate(first.tolist()):
            self.v.view(-1, self.D)[slots[row, prior - 8:prior]] = 100.0
            self.v.view(-1, self.D)[slots[row, prior:prior + width]] = -10000.0
        x = self.embedding[torch.arange(2 * width).view(2, width)]
        got = self.attention(x, first, context, self.k.clone(), self.v.clone())
        k, v = self.k.clone(), self.v.clone()
        want = torch.cat([self.attention(x[:, i:i + 1], first + i, context, k, v, kernel=False)
                          for i in range(width)], dim=1)
        self.assert_near(got, want, "one-token steps")

    def test_the_warm_up_step(self):
        """Its rows are all padding, S tokens on slot 0 at position 0. Nothing of the other pages may reach them."""
        md = dense_runtime(4, 4)._synthetic_inputs("decode", 4)
        layer = md["attn_metadata"]["layers.0.self_attn"]
        k, v = (torch.full_like(self.k, float("nan")) for _ in "kv")
        k[0] = v[0] = 1.0
        x = self.embedding[md["input_ids"].view(4, 4)]
        got, want = (self.call(x, layer["block_table_tensor"], layer["slot_mapping"], md["positions"], k.clone(),
                               v.clone(), kernel) for kernel in (True, False))
        self.assertTrue(bool(got.isfinite().all()))
        self.assert_near(got, want, "the torch path")

    def test_the_step_after_rejected_drafts(self):
        """Two steps over one cache. The first crosses a page and has 1 to 3 of its 4 tokens accepted; the second writes
        over the rejected ones, and equals one-token steps that never saw them."""
        rows, width, committed = 8, 4, 126
        req_to_token = (self.table[:rows, :, None] * PAGE + torch.arange(PAGE)).flatten(1)
        k, v = self.k.clone(), torch.randn(self.v.shape, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
        k1, v1 = k.clone(), v.clone()
        ids = [1 + i % 8 for i in range(committed + 1)]
        reqs = [request(ids[:-1], ids[-1:]) for _ in range(rows)]
        accepted = torch.arange(rows) % 3 + 1

        def graph(batch):
            fed = batch.input_ids.view(rows, width)
            first = batch.spec_info.positions.view(rows, width)[:, 0]
            steps.append((fed, first, self.attention(self.embedding[fed], first, 1024, k, v)))
            tokens = torch.cat((fed[:, 1:], fed[:, :1]), dim=1)  # the drafts, right up to a row's last accepted token
            last = accepted[:, None] - 1
            return tokens.scatter(1, last, tokens.gather(1, last) % 8 + 1).flatten()

        steps, lengths = [], torch.full((rows,), committed)
        for _ in range(2):
            result, _ = verify(reqs, lengths.tolist(), width=width, contexts=[1024], sample=graph,
                               req_to_token=req_to_token)
            self.assertEqual(result.accept_lens.tolist(), accepted.tolist())
            lengths = result.new_seq_lens
            for req, tokens, n in zip(reqs, result.next_token_ids.view(rows, width).tolist(), accepted.tolist()):
                req.output_ids = np.append(req.output_ids, tokens[:n])
        (fed, first, _), (fed2, first2, got) = steps
        self.assertEqual(first2.tolist(), (first + accepted).tolist())
        # each row's accepted tokens, then what the second step fed
        true = torch.stack([torch.cat((fed[r, :n], fed2[r], fed2[r, :width - n]))
                            for r, n in enumerate(accepted.tolist())])
        one = torch.cat([self.attention(self.embedding[true[:, i:i + 1]], first + i, 1024, k1, v1)
                         for i in range(width + int(accepted.max()))], dim=1)
        want = torch.stack([one[r, n:n + width] for r, n in enumerate(accepted.tolist())])
        self.assert_near(got, want, "one-token steps over the accepted tokens")

    def test_no_prior_key_is_lost_at_a_context_end(self):
        """A batch whose S tokens the kernel puts in the last places of its window: no prior key may be there."""
        for committed in (1023, 2045):  # the end of a context below the largest, and of the largest
            with self.subTest(committed):
                req_to_token = (self.table[:, :, None] * PAGE + torch.arange(PAGE)).flatten(1)
                # the row's last keys carry the value of its whole prior
                self.v.zero_()
                self.v.view(-1, self.D)[req_to_token[:, committed - self.WIDTH:committed].flatten()] = 100.0
                outs = {}

                def graph(batch):
                    first = batch.spec_info.positions.view(self.ROWS, self.WIDTH)[:, 0]
                    x = self.embedding[batch.input_ids].view(self.ROWS, self.WIDTH, -1)
                    context = self.buckets.decode_context(int(batch.seq_lens.max()))
                    outs["step"] = self.attention(x, first, context, self.k.clone(), self.v.clone())
                    outs["torch"] = self.attention(x, first, 2048, self.k.clone(), self.v.clone(), kernel=False)
                    k, v = self.k.clone(), self.v.clone()
                    outs["one by one"] = torch.cat([self.attention(x[:, i:i + 1], first + i, 2048, k, v)
                                                    for i in range(2)], dim=1)
                    return torch.zeros(self.ROWS * self.WIDTH, dtype=torch.int64)

                verify([request([1 + i % 9] * committed) for i in range(self.ROWS)], [committed] * self.ROWS,
                       width=self.WIDTH, contexts=self.buckets.decode_contexts, sample=graph,
                       req_to_token=req_to_token)
                self.assert_near(outs["step"], outs["torch"], "the torch path")
                self.assert_near(outs["step"][:, :2], outs["one by one"], "one-token steps")


class GraphInputs(unittest.TestCase):
    def test_rows_of_s_tokens_are_padded(self):
        runtime = dense_runtime(2, 4)
        md = NeuronForwardMetadata(
            is_prefill=False, batch_size=3, num_tokens=6, block_table=torch.tensor([[1], [2], [3]], dtype=torch.int32),
            slot_mapping=torch.arange(1, 7), seq_lens=torch.tensor([5, 6, 7]), positions=torch.arange(11, 17))
        out = runtime.build_model_inputs(md, token_ids=torch.arange(21, 27), bucket=4)
        self.assertEqual(out["input_ids"].tolist(), [21, 22, 23, 24, 25, 26, 0, 0])
        self.assertEqual(out["positions"].tolist(), [11, 12, 13, 14, 15, 16, 0, 0])
        self.assertEqual(out["sampling_positions"].tolist(), list(range(8)))
        layer = out["attn_metadata"]["layers.0.self_attn"]
        self.assertEqual(layer["slot_mapping"].tolist(), [1, 2, 3, 4, 5, 6, 0, 0])
        self.assertEqual(layer["block_table_tensor"][:, 0].tolist(), [1, 2, 3, 1])
        warm = runtime._synthetic_inputs("decode", 4)
        self.assertEqual({k: v.shape for k, v in warm.items() if torch.is_tensor(v)},
                         {k: v.shape for k, v in out.items() if torch.is_tensor(v)})

    def test_a_step_reads_back_every_token_of_its_real_rows(self):
        runtime = object.__new__(NeuronModelRuntime)
        runtime.__dict__.update(decode_row_tokens=4, _sampling_kwargs=lambda fb: {},
                                build_model_inputs=lambda md, **kwargs: {}, _run=lambda kwargs, n_real, phase: n_real)
        got = runtime.run_decode(SimpleNamespace(input_ids=torch.arange(12)),
                                 SimpleNamespace(num_tokens=12, batch_size=3), bucket=4)
        self.assertEqual(got, 12)

    def test_the_runner_takes_s_from_the_launch(self):
        """The decode runtime of an NGRAM launch only; NeuronModelRuntime.__init__ is stopped at its next setting."""
        from sglang_neuron import serving_policy
        from sglang_neuron.mem_cache import hybrid_swa, state_pool
        from sglang_neuron.model_executor import graph_runner
        from sglang_neuron.models import contract

        class Stop(Exception):
            pass

        def setting(server_args, name, default):
            if name != "speculative_num_draft_tokens":
                raise Stop
            return 6

        for phase, algorithm, tokens in (("decode", "NGRAM", 6), ("prefill", "NGRAM", 1), ("decode", "", 1),
                                         ("decode", "DSPARK", 1)):
            model = SimpleNamespace(model_graphs={phase: None}, execution_models={phase: None},
                                    hf_config=SimpleNamespace(vocab_size=8))
            runner = SimpleNamespace(model=model, token_to_kv_pool=None, server_args=SimpleNamespace())
            runtime = object.__new__(NeuronModelRuntime)
            policy = SimpleNamespace(speculative_algorithm=algorithm, async_execution=False)
            group = SimpleNamespace(world_size=1, rank_in_group=0)
            with (mock.patch.object(contract, "derive", mock.MagicMock()),
                  mock.patch.object(state_pool, "check_model_state"),
                  mock.patch.object(hybrid_swa, "window_pool", return_value=None),
                  mock.patch.object(NeuronModelRuntime, "_init_stage"),
                  mock.patch.object(graph_runner, "neuron_device", return_value="cpu"),
                  mock.patch.object(serving_policy, "current", return_value=policy),
                  mock.patch("sglang_neuron.sglang_tree.attention_dp_size", return_value=1),
                  mock.patch("sglang.srt.distributed.parallel_state.get_tp_group", return_value=group),
                  mock.patch("sglang.srt.distributed.parallel_state.get_attn_tp_group", return_value=group),
                  mock.patch("sglang.srt.arg_groups.overrides.resolution_result", setting),
                  self.assertRaises(Stop)):
                runtime.__init__(runner, model, phase)
            self.assertEqual(runtime.decode_row_tokens, tokens, (phase, algorithm))

    def test_the_pool_serves_a_speculative_launch(self):
        _refuse_unsupported_pool_options({"enable_kv_cache_copy": True})
        with self.assertRaisesRegex(ValueError, "post_capture_active"):
            _refuse_unsupported_pool_options({"post_capture_active": True})


class Declarations(unittest.TestCase):
    def test_qwen3_alone_serves_ngram(self):
        for cls, algorithms, worker, hooks in ((Qwen3ForCausalLM, ("NGRAM",), ngram.NgramWorker, launch),
                                               (Glm4ForCausalLM, (), None, None),
                                               (Qwen3MoeForCausalLM, (), None, None)):
            with self.subTest(cls.__name__):
                spec = catalog.MODELS[cls.__name__]
                self.assertEqual(tuple(spec.speculative_algorithms), algorithms)
                self.assertIs(catalog.launch_hooks(spec), hooks)
                self.assertIs(worker_of(cls, "NGRAM"), worker)
                self.assertIsNone(worker_of(cls, "EAGLE3"))


class LaunchRules(unittest.TestCase):
    def args(self, **kwargs):
        return SimpleNamespace(**{**dict(speculative_algorithm="NGRAM", speculative_num_draft_tokens=None,
                                         max_running_requests=None, disable_overlap_schedule=True,
                                         disaggregation_mode="null", dp_size=1, attn_dp_size=1),
                                  **launch._tree_defaults(), **kwargs})

    def problems(self, environ=None, **kwargs):
        args = self.args(**kwargs)
        launch.apply_defaults(args)
        return launch.launch_problems(args, {}, environ or {})

    def test_defaults(self):
        args = self.args()
        launch.apply_defaults(args)
        self.assertEqual((args.speculative_num_draft_tokens, args.speculative_ngram_max_bfs_breadth), (4, 1))

    def test_refusals_name_the_setting(self):
        self.assertEqual(self.problems(), [])
        for names, kwargs in (("--disable-overlap-schedule", dict(disable_overlap_schedule=False)),
                              ("--speculative-num-draft-tokens 1", dict(speculative_num_draft_tokens=1)),
                              ("--speculative-num-draft-tokens 9", dict(speculative_num_draft_tokens=9)),
                              ("--disaggregation-mode decode", dict(disaggregation_mode="decode")),
                              ("--enable-dp-attention", dict(attn_dp_size=2)),
                              ("--enable-hierarchical-cache", dict(enable_hierarchical_cache=True)),
                              ("--speculative-ngram-external-corpus-path",
                               dict(speculative_ngram_external_corpus_path="corpus")),
                              ("SGLANG_RUST_SERVER", dict(environ={"SGLANG_RUST_SERVER": "1"}))):
            with self.subTest(names):
                problems = self.problems(**kwargs)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(names, problems[0])
                self.assertIn("--speculative-algorithm NGRAM", problems[0])
        with mock.patch.dict("os.environ", {"SGLANG_NEURON_SAMPLER": "topk_topp"}):
            self.assertIn("SGLANG_NEURON_SAMPLER=topk_topp", self.problems()[0])
        with mock.patch("sglang_neuron.sampling.MAX_TOP_LOGPROBS", 5):
            problems = self.problems()
            self.assertEqual(len(problems), 1, problems)
            self.assertIn("SGLANG_NEURON_MAX_TOP_LOGPROBS=5", problems[0])

    def test_the_decode_graphs_of_a_launch(self):
        """Through SGLang's own resolution, which runs the platform's defaults before its NGRAM ones."""
        config = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", vocab_size=512, hidden_size=64,
                      intermediate_size=128, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=16, max_position_embeddings=4096, rms_norm_eps=1e-6, rope_theta=1e6,
                      tie_word_embeddings=False, torch_dtype="bfloat16")
        for given, batch, sizes in ((None, 48, [1, 2, 4, 8, 16, 32, 48]), (20, 20, [1, 2, 4, 8, 16, 20])):
            with (tempfile.TemporaryDirectory() as path, mock.patch.dict(os.environ),
                  mock.patch("sglang_neuron.serving_policy._CURRENT", None)):
                with open(os.path.join(path, "config.json"), "w") as f:
                    json.dump(config, f)
                args = ServerArgs(model_path=path, skip_tokenizer_init=True, context_length=4096,
                                  chunked_prefill_size=2048, max_total_tokens=65536, mem_fraction_static=0.6,
                                  disable_overlap_schedule=True, speculative_algorithm="NGRAM",
                                  max_running_requests=given)
                args.resolve_once()
                running = resolution_result(args, "max_running_requests", None)
                listed = resolution_result(args, "cuda_graph_config", None).decode.bs
            buckets = BucketConfig.build(block_size=PAGE, max_model_len=4096, attn_tp_size=1,
                                         max_running_requests=running, chunked_prefill_size=2048, prefill=False,
                                         decode_batch_sizes=listed, decode_context_ladder=True)
            self.assertEqual((running, buckets.num_seqs_buckets), (batch, sizes))
            self.assertEqual(buckets.decode_contexts, [1024, 2048, 4096])

    def test_settings_of_the_token_tree(self):
        self.assertEqual(set(launch._tree_defaults()), set(launch.TREE_FIELDS))
        self.assertEqual(self.problems(speculative_ngram_max_bfs_breadth=1), [])
        for name, value in (("min_bfs_breadth", 2), ("max_bfs_breadth", 3), ("match_type", "PROB"),
                            ("max_trie_depth", 1), ("capacity", 1000)):
            with self.subTest(name):
                problems = self.problems(**{f"speculative_ngram_{name}": value})
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(f"--speculative-ngram-{name.replace('_', '-')} {value}", problems[0])
                self.assertIn("--speculative-algorithm NGRAM", problems[0])

    def test_a_launch_without_the_flag_is_untouched(self):
        args = self.args(speculative_algorithm=None, disable_overlap_schedule=False, disaggregation_mode="decode",
                         speculative_ngram_max_bfs_breadth=3, speculative_ngram_match_type="PROB")
        before = dict(vars(args))
        launch.apply_defaults(args)
        self.assertEqual((vars(args), launch.launch_problems(args, {}, {})), (before, []))
        launch.validate_request(SimpleNamespace(return_logprob=True), None, args, 100)

    def test_requests(self):
        for name, value in (("return_logprob", True), ("return_logprob", [False, True]), ("session_params", {"id": 1})):
            with self.assertRaisesRegex(ValueError, name):
                launch.validate_request(SimpleNamespace(**{name: value}), None, self.args(), 100)
        launch.validate_request(SimpleNamespace(return_logprob=[False], session_params=None), None, self.args(), 100)


if __name__ == "__main__":
    unittest.main()
