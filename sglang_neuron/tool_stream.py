# SPDX-License-Identifier: Apache-2.0
"""Streaming of forced tool calls, and a per-request timeline of the first token.

QWEN3_VL_TOOL_NAME_EARLY=1: a streamed chat request whose tool_choice names one function, on a server whose tool-call
parser writes the model's own format (``--tool-call-parser qwen``), gets the call's first chunk (its id and the
function name) with the first output token. The grammar SGLang compiles for a named tool choice forces the output to
open with that call (for the qwen format ``<tool_call>\\n{"name":"<name>", "arguments":``), so the name is known
before the model writes it. Without the flag the parser sends it only once the name's closing quote has been
decoded, about 8 tokens in. The parser runs unchanged: its own name chunk for that call is dropped, every argument
chunk after it is sent as before. Only the timing of that one chunk and the value of its random id change. A request
whose rid starts with ``noearly-`` keeps the parser's timing, so one server can serve both sides of an A/B.

QWEN3_VL_TFT_TRACE=<dir>: each process appends ``rid, event, CLOCK_REALTIME ns, argument`` rows to
<dir>/tft_<pid>.tsv for requests whose rid contains ``tft``. The HTTP process: ``arrive`` (the chat handler),
``convert0``/``convert1`` (chat template and the tool-call grammar's construction), ``tok0``/``tok1``
(tokenization), ``send`` (to the scheduler), ``out`` (each output from the detokenizer; argument: completion tokens),
``sse`` (each chunk the chat stream yields; argument: role, name, args, content, finish, usage or other),
``parser_name`` (the parser's own name chunk; argument: kept or dropped). TP rank 0's scheduler: ``recv``,
``queued`` (argument: grammar none, hit or miss), ``gready`` (the grammar left the grammar queue; argument: its
compile ms), ``launch0``/``launch1`` (run_batch of a batch holding the request; argument: P<tokens> or D<rows>, for
the first 16 output tokens), ``res`` (process_batch_result; argument: output tokens so far). The client's rows
(scripts/sglang_grammar_bench.py trace) join them by rid (scripts/tft_trace_summary.py in the model repo)."""

from __future__ import annotations

import functools
import json
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

EARLY_ENV = "QWEN3_VL_TOOL_NAME_EARLY"
TRACE_ENV = "QWEN3_VL_TFT_TRACE"
NO_EARLY_PREFIX = "noearly-"
TRACE_MARK = "tft"
TRACE_TOKENS = 16

_trace = None


class _Trace:
    def __init__(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, f"tft_{os.getpid()}.tsv")
        self.lock = threading.Lock()
        self.file = open(self.path, "a", buffering=1)

    def row(self, rid, event, arg=""):
        line = f"{rid}\t{event}\t{time.time_ns()}\t{arg}\n"
        with self.lock:
            self.file.write(line)


def _traced(rid) -> bool:
    return _trace is not None and isinstance(rid, str) and TRACE_MARK in rid


def _ev(rid, event, arg=""):
    if _traced(rid):
        _trace.row(rid, event, arg)


def _sse_kind(chunk) -> str:
    if not isinstance(chunk, str) or not chunk.startswith("data:"):
        return "other"
    try:
        data = json.loads(chunk[5:])
    except ValueError:
        return "other"
    choices = data.get("choices") or []
    if not choices:
        return "usage" if data.get("usage") else "other"
    choice = choices[0]
    delta = choice.get("delta") or {}
    if delta.get("tool_calls"):
        calls = delta["tool_calls"]
        return "name" if any((c.get("function") or {}).get("name") for c in calls) else "args"
    if delta.get("content"):
        return "content"
    if delta.get("role"):
        return "role"
    if choice.get("finish_reason"):
        return "finish"
    return "other"


def _http_hooks(early: bool) -> None:
    from sglang.srt.entrypoints.openai import serving_chat as sc
    from sglang.srt.managers import tokenizer_manager as tm

    chat = sc.OpenAIServingChat
    tok = tm.TokenizerManager

    if _trace is not None:
        handle = chat.handle_request

        @functools.wraps(handle)
        async def handle_request(self, request, *args, **kwargs):
            _ev(getattr(request, "rid", None), "arrive")
            return await handle(self, request, *args, **kwargs)

        chat.handle_request = handle_request

        convert = chat._convert_to_internal_request

        @functools.wraps(convert)
        def convert_to_internal_request(self, request, *args, **kwargs):
            rid = getattr(request, "rid", None)
            _ev(rid, "convert0")
            try:
                return convert(self, request, *args, **kwargs)
            finally:
                _ev(rid, "convert1")

        chat._convert_to_internal_request = convert_to_internal_request

        tokenize = tok._tokenize_one_request

        @functools.wraps(tokenize)
        async def tokenize_one_request(self, obj, *args, **kwargs):
            rid = getattr(obj, "rid", None)
            _ev(rid, "tok0")
            try:
                return await tokenize(self, obj, *args, **kwargs)
            finally:
                _ev(rid, "tok1")

        tok._tokenize_one_request = tokenize_one_request

        send = tok._send_one_request

        @functools.wraps(send)
        async def send_one_request(self, tokenized_obj, *args, **kwargs):
            _ev(getattr(tokenized_obj, "rid", None), "send")
            return await send(self, tokenized_obj, *args, **kwargs)

        tok._send_one_request = send_one_request

        generate = tok.generate_request

        @functools.wraps(generate)
        async def generate_request(self, obj, *args, **kwargs):
            rid = getattr(obj, "rid", None)
            async for out in generate(self, obj, *args, **kwargs):
                if _traced(rid) and isinstance(out, dict):
                    _ev(rid, "out", (out.get("meta_info") or {}).get("completion_tokens", ""))
                yield out

        tok.generate_request = generate_request

        stream = chat._generate_chat_stream

        @functools.wraps(stream)
        async def generate_chat_stream(self, adapted_request, request, *args, **kwargs):
            rid = getattr(request, "rid", None)
            async for chunk in stream(self, adapted_request, request, *args, **kwargs):
                if _traced(rid):
                    _ev(rid, "sse", _sse_kind(chunk))
                yield chunk

        chat._generate_chat_stream = generate_chat_stream

    process = chat._process_tool_call_stream

    def early_ok(self, request, parser) -> bool:
        rid = getattr(request, "rid", None)
        return (early and isinstance(parser, sc.FunctionCallParser) and isinstance(request.tool_choice, sc.ToolChoice)
                and self.tool_call_parser is not None
                and not (isinstance(rid, str) and rid.startswith(NO_EARLY_PREFIX)))

    def name_chunk(self, content, request, index, created) -> str:
        item = sc.ToolCallItem(tool_index=0, name=request.tool_choice.function.name, parameters="")
        call = sc.ToolCall(id=self._process_tool_call_id(item, self._get_history_tool_calls_cnt(request)), index=0,
                           function=sc.FunctionResponse(name=item.name, arguments=""))
        chunk = sc.ChatCompletionStreamResponse(
            id=content["meta_info"]["id"], created=created, model=request.model,
            choices=[sc.ChatCompletionResponseStreamChoice(index=index, delta=sc.DeltaMessage(tool_calls=[call]),
                                                           finish_reason=None)])
        return f"data: {chunk.model_dump_json()}\n\n"

    def strip_name(chunk):
        """The chunk without the parser's name entry for the first call (None: nothing left to send), and whether it
        held one."""
        if not isinstance(chunk, str) or '"name"' not in chunk or not chunk.startswith("data:"):
            return chunk, False
        data = json.loads(chunk[5:])
        changed = False
        for choice in data.get("choices") or []:
            calls = (choice.get("delta") or {}).get("tool_calls") or []
            kept = []
            for call in calls:
                function = call.get("function") or {}
                if call.get("index") == 0 and function.get("name"):
                    changed = True
                    if function.get("arguments"):
                        kept.append(dict(call, id=None, function=dict(function, name=None)))
                    continue
                kept.append(call)
            if changed:
                choice["delta"]["tool_calls"] = kept or None
        if not changed:
            return chunk, False
        if all(not (c.get("delta") or {}).get("tool_calls") and not (c.get("delta") or {}).get("content")
               for c in data.get("choices") or []) and not data.get("usage"):
            return None, True
        return f"data: {json.dumps(data, separators=(',', ':'))}\n\n", True

    @functools.wraps(process)
    async def process_tool_call_stream(self, index, delta, parser_dict, content, request, has_tool_calls, *args,
                                       **kwargs):
        first = index not in parser_dict
        chunks = [c async for c in process(self, index, delta, parser_dict, content, request, has_tool_calls, *args,
                                           **kwargs)]
        parser = parser_dict.get(index)
        rid = getattr(request, "rid", None)
        if first and early_ok(self, request, parser) and not any(_sse_kind(c) in ("name", "args", "content")
                                                                 for c in chunks):
            parser._neuron_early_name = True
            has_tool_calls[index] = True
            created = kwargs.get("created", args[0] if args else 0)
            yield name_chunk(self, content, request, index, created)
        # until the parser's own name chunk for the first call has been dropped
        stripping = getattr(parser, "_neuron_early_name", False) and not getattr(parser, "_neuron_name_dropped", False)
        for chunk in chunks:
            if _traced(rid) and _sse_kind(chunk) == "name":
                _ev(rid, "parser_name", "dropped" if stripping else "kept")
            if stripping:
                chunk, dropped = strip_name(chunk)
                if dropped:
                    parser._neuron_name_dropped = True
                    stripping = False
                if chunk is None:
                    continue
            yield chunk

    chat._process_tool_call_stream = process_tool_call_stream


def _scheduler_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def rank0() -> bool:
        try:
            from sglang.srt.runtime_context import get_parallel

            return get_parallel().tp_rank == 0
        except Exception:  # noqa: BLE001 - before the runtime context exists
            return False

    def traced_reqs(batch):
        return [r for r in getattr(batch, "reqs", None) or () if _traced(getattr(r, "rid", None))
                and len(getattr(r, "output_ids", ()) or ()) < TRACE_TOKENS]

    def handle_generate_request(original, scheduler, recv_req, *args, **kwargs):
        rid = getattr(recv_req, "rid", None)
        if not (_traced(rid) and rank0()):
            return original(scheduler, recv_req, *args, **kwargs)
        _ev(rid, "recv")
        out = original(scheduler, recv_req, *args, **kwargs)
        queue = getattr(getattr(scheduler, "grammar_manager", None), "grammar_queue", ()) or ()
        if any(getattr(r, "rid", None) == rid for r in queue):
            state = "miss"
        else:
            sp = getattr(recv_req, "sampling_params", None)
            constrained = any(getattr(sp, k, None) is not None for k in ("json_schema", "regex", "ebnf",
                                                                        "structural_tag"))
            state = "hit" if constrained else "none"
        _ev(rid, "queued", state)
        return out

    def get_ready_grammar_requests(original, manager, *args, **kwargs):
        ready = original(manager, *args, **kwargs)
        for req in ready or ():
            rid = getattr(req, "rid", None)
            if _traced(rid) and rank0():
                stats = getattr(getattr(req, "grammar", None), "grammar_stats", None)
                ms = getattr(stats, "compilation_time", None)
                _ev(rid, "gready", "" if ms is None else f"{1000 * ms:.2f}")
        return ready

    def run_batch(original, scheduler, batch, *args, **kwargs):
        reqs = traced_reqs(batch) if rank0() else ()
        if not reqs:
            return original(scheduler, batch, *args, **kwargs)
        mode = getattr(batch, "forward_mode", None)
        tag = (f"P{getattr(batch, 'extend_num_tokens', '')}" if mode is not None and mode.is_extend()
               else f"D{len(batch.reqs)}")
        for r in reqs:
            _ev(r.rid, "launch0", tag)
        try:
            return original(scheduler, batch, *args, **kwargs)
        finally:
            for r in reqs:
                _ev(r.rid, "launch1", tag)

    def process_batch_result(original, scheduler, batch, *args, **kwargs):
        out = original(scheduler, batch, *args, **kwargs)
        if rank0():
            for r in getattr(batch, "reqs", None) or ():
                n = len(getattr(r, "output_ids", ()) or ())
                if _traced(getattr(r, "rid", None)) and n <= TRACE_TOKENS:
                    _ev(r.rid, "res", n)
        return out

    # PD hand-off rows, on every TP rank (argument: r<rank>), joined by the room the request's recv names: ``kv_send``
    # (the prefill scheduler queues a chunk; argument also last or part), ``st_<status>`` (a KV manager's room status:
    # the prefill's worker picks the chunk up at Transferring, its writes and status message done at Success; the
    # decode's listener takes the status at Success), ``await0``/``await1`` (the prefill worker's wait for its WRITE
    # handles) and ``popped`` (the decode scheduler takes the transferred request)
    rooms: dict = {}
    local = threading.local()

    def rank_tag() -> str:
        try:
            from sglang.srt.runtime_context import get_parallel

            return f"r{get_parallel().tp_rank}"
        except Exception:  # noqa: BLE001
            return "r?"

    def handle_generate_any(original, scheduler, recv_req, *args, **kwargs):
        rid = getattr(recv_req, "rid", None)
        room = getattr(recv_req, "bootstrap_room", None)
        if _traced(rid) and isinstance(room, int):
            rooms[room] = rid
        return handle_generate_request(original, scheduler, recv_req, *args, **kwargs)

    def send_kv_chunk(original, scheduler, req, *args, **kwargs):
        rid = getattr(req, "rid", None)
        if _traced(rid):
            room = getattr(req, "bootstrap_room", None)
            if isinstance(room, int):
                rooms[room] = rid
            last = kwargs.get("last_chunk", args[0] if args else False)
            _ev(rid, "kv_send", f"{rank_tag()} {'last' if last else 'part'}")
        return original(scheduler, req, *args, **kwargs)

    def update_status(original, manager, room, status, *args, **kwargs):
        rid = rooms.get(room)
        if rid is not None:
            name = getattr(status, "name", str(status))
            if name == "Transferring":
                local.room = room
            _ev(rid, f"st_{name}", rank_tag())
        return original(manager, room, status, *args, **kwargs)

    def await_handles(original, manager, *args, **kwargs):
        rid = rooms.get(getattr(local, "room", None))
        if rid is not None:
            _ev(rid, "await0", rank_tag())
        try:
            return original(manager, *args, **kwargs)
        finally:
            if rid is not None:
                _ev(rid, "await1", rank_tag())

    def pop_transferred(original, queue, *args, **kwargs):
        out = original(queue, *args, **kwargs)
        reqs = out[0] if isinstance(out, tuple) else out
        for req in reqs or ():
            if _traced(getattr(req, "rid", None)):
                _ev(req.rid, "popped", rank_tag())
        return out

    s = "sglang.srt.managers.scheduler.Scheduler"
    for target, hook in (("sglang.srt.disaggregation.prefill.SchedulerDisaggregationPrefillMixin.send_kv_chunk",
                          send_kv_chunk),
                         ("sglang.srt.disaggregation.common.conn.CommonKVManager.update_status", update_status),
                         ("sglang.srt.disaggregation.nixl.conn.NixlKVManager._await_handles", await_handles),
                         ("sglang.srt.disaggregation.decode.DecodeTransferQueue.pop_transferred_with_outcomes",
                          pop_transferred)):
        try:
            HookRegistry.register(target, hook, HookType.AROUND)
        except Exception as exc:  # noqa: BLE001 - a trace row set that cannot attach leaves the server as it is
            logger.warning("[neuron] first-token trace: no %s rows (%s)", target, exc)
    for target, hook in ((f"{s}.handle_generate_request", handle_generate_any),
                         ("sglang.srt.constrained.grammar_manager.GrammarManager.get_ready_grammar_requests",
                          get_ready_grammar_requests),
                         (f"{s}.run_batch", run_batch),
                         (f"{s}.process_batch_result", process_batch_result)):
        HookRegistry.register(target, hook, HookType.AROUND)


def register() -> None:
    """SGLang's general-plugin entry (pyproject: sglang.srt.plugins neuron_tool_stream); nothing without the flags."""
    global _trace
    early = os.environ.get(EARLY_ENV, "0") == "1"
    directory = os.environ.get(TRACE_ENV, "")
    if not early and not directory:
        return
    if directory:
        _trace = _Trace(directory)
        _scheduler_hooks()
    _http_hooks(early)
    logger.info("[neuron] tool stream: early name %s, first-token trace %s", "on" if early else "off",
                directory or "off")
