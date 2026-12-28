# SPDX-License-Identifier: Apache-2.0
"""A decode stream that ends before its first event, through the real PD balancer.

From the repository root, with Python 3.11+ and aiohttp, fastapi and uvicorn:
    python -m unittest discover -s tests -p test_pd_balancer_first_event.py -v

Uses loopback HTTP servers for the client's and both halves' connections, with no SGLang, model weights or Neuron
devices.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web
import uvicorn

from sglang_neuron.disaggregation import balancer


TOKEN = b'data: {"text":"hello"}\n\n'
DONE = b"data: [DONE]\n\n"
HEARTBEAT = b": ping\n\n"
WAIT_S = 5
# what a decode may send before a clean end of its 200 stream, none of it a whole data line
NO_EVENT = {
    "empty": b"",
    "heartbeat": HEARTBEAT,
    "partial line": b'data: {"text":"hel',
    "heartbeat and partial line": HEARTBEAT + b'data: {"te',
    "event without its newline": TOKEN.rstrip(),
    "done without its newline": DONE.rstrip(),
}


class Trace:
    """Keeps the trace lines the balancer would write."""

    def __init__(self):
        self.lines = []

    def put(self, item):
        self.lines.append(balancer._trace_line(item))


class FirstEventTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rooms = {"prefill": [], "decode": []}
        self.answers = []  # the decode's stream for each run; the last one repeats
        self.refuse_from = None  # the first run whose prefill answers 400 with a body that breaks off
        self.open_prefill = False  # the first run's prefill answers 200 at once and keeps its stream open
        self.stall = False  # that prefill answers after the decode's end instead, and its body stays open
        self.client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=WAIT_S))
        self.addAsyncCleanup(self.client.close)
        urls = {}
        for role, handler in (("prefill", self.prefill), ("decode", self.decode)):
            app = web.Application()
            app.router.add_get("/server_info", self.server_info)
            app.router.add_post("/generate", handler)
            sock = self.listen()
            runner = web.AppRunner(app, shutdown_timeout=1)
            await runner.setup()
            self.addAsyncCleanup(runner.cleanup)
            await web.SockSite(runner, sock).start()
            urls[role] = f"http://127.0.0.1:{sock.getsockname()[1]}"

        self.trace = Trace()
        self.backends = balancer.Backends([urls["prefill"]], 8998, [urls["decode"]], WAIT_S)
        self.enterContext(patch.object(balancer, "backends", self.backends))
        self.enterContext(patch.object(balancer, "trace", self.trace))
        # Skip the lifespan, which freezes the heap and changes the process's GC thresholds.
        server = uvicorn.Server(uvicorn.Config(
            balancer.app, loop="asyncio", http="h11", ws="none", lifespan="off",
            access_log=False, log_level="critical", timeout_graceful_shutdown=1,
        ))
        sock = self.listen()
        self.url = f"http://127.0.0.1:{sock.getsockname()[1]}/generate"
        serving = asyncio.create_task(server.serve(sockets=[sock]))

        async def stop():
            server.should_exit = True
            await asyncio.wait_for(serving, WAIT_S)

        self.addAsyncCleanup(stop)

        async def started():
            while not server.started:
                if serving.done():
                    serving.result()
                    self.fail("balancer exited before startup")
                await asyncio.sleep(0)

        await asyncio.wait_for(started(), WAIT_S)

    def listen(self):
        sock = socket.socket()
        self.addCleanup(sock.close)
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        sock.setblocking(False)
        return sock

    @staticmethod
    async def server_info(request):
        return web.json_response({"internal_states": [{}]})

    async def prefill(self, request):
        self.rooms["prefill"].append((await request.json())["bootstrap_room"])
        if self.open_prefill and len(self.rooms["prefill"]) == 1:
            stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await stream.prepare(request)
            with contextlib.suppress(ConnectionError):
                for _ in range(100 * WAIT_S):  # until the balancer closes the connection
                    await stream.write(HEARTBEAT)
                    await asyncio.sleep(0.01)
                self.fail("the balancer left the first prefill's stream open")
            self.closed.set()
            return stream
        if self.refuse_from is None or len(self.rooms["prefill"]) < self.refuse_from:
            return web.json_response({"text": ""})
        if self.stall:
            await asyncio.sleep(balancer.PREFILL_FAILURE_WAIT_S / 3)
        response = web.StreamResponse(status=400, headers={"Content-Length": "100"})
        await response.prepare(request)
        await response.write(b"too long")
        if self.stall:
            await asyncio.sleep(WAIT_S)  # the balancer closes the connection first
        request.transport.close()
        return response

    first_decode_waits = second_decode_waits = False

    async def decode(self, request):
        self.rooms["decode"].append((await request.json())["bootstrap_room"])
        if (self.first_decode_waits, self.second_decode_waits, False)[min(len(self.rooms["decode"]), 3) - 1]:
            await asyncio.sleep(WAIT_S)  # the balancer closes the connection first
        answer = self.answers[min(len(self.rooms["decode"]), len(self.answers)) - 1]
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        if answer:
            await stream.write(answer)
        return stream  # a clean end of the chunked body, not a broken connection

    async def ask(self, *answers, **body):
        """The client's bytes for one streamed request whose runs get ``answers``; both load counters end at zero."""
        self.answers = answers
        for seen in (*self.rooms.values(), self.trace.lines):
            seen.clear()
        self.backends.retries = 0
        async with self.client.post(self.url, json={"text": "hi", "stream": True, **body}) as response:
            self.assertEqual(response.status, 200)
            got = await response.read()
        await self.settled()
        return got

    async def settled(self, timeout=WAIT_S):
        """Wait until the balancer counts no request."""
        async def idle():
            while any(self.backends.outstanding.values()) or any(self.backends.in_flight.values()):
                await asyncio.sleep(0)

        await asyncio.wait_for(idle(), timeout)

    def statuses(self):
        return [line["status"] for line in self.trace.lines]

    def assert_decode_error(self, got):
        """The client got one error event that blames the decode, then [DONE], and nothing of the decode's bytes."""
        self.assertTrue(got.startswith(b"data: {") and got.endswith(b"\n\n" + DONE), got)
        answer = json.loads(got.removeprefix(b"data: ").removesuffix(DONE))
        self.assertEqual(answer["source"], "decode")
        self.assertIn("before its first event", answer["error"])
        self.assertEqual(self.trace.lines[-1]["error_source"], "decode")
        self.assertEqual(self.trace.lines[-1]["error_status"], 502)

    async def test_retried_once_as_a_new_pair(self):
        for name, answer in NO_EVENT.items():
            with self.subTest(name):
                self.assertEqual(await self.ask(answer, TOKEN + DONE), TOKEN + DONE)
                self.assertEqual(self.backends.retries, 1)
                self.assertEqual(self.statuses(), ["retried", "ok"])
                self.assertEqual(self.rooms["prefill"], self.rooms["decode"])
                self.assertEqual(len(set(self.rooms["decode"])), 2)

    async def test_second_failure_reaches_the_client(self):
        for name, answer in NO_EVENT.items():
            with self.subTest(name):
                self.assert_decode_error(await self.ask(answer))
                self.assertEqual(self.backends.retries, 1)
                self.assertEqual(self.statuses(), ["retried", "failed"])
                self.assertEqual(len(self.rooms["decode"]), 2)

    async def test_second_run_refused_with_a_broken_body(self):
        self.refuse_from = 2
        # the decode of the second run must not answer before the prefill's refusal is in
        with patch.object(self, "second_decode_waits", True):
            got = await self.ask(HEARTBEAT, TOKEN + DONE)
        self.assertTrue(got.endswith(b"\n\n" + DONE), got)
        self.assertEqual(json.loads(got.removeprefix(b"data: ").removesuffix(DONE))["source"], "prefill")
        self.assertEqual(self.statuses(), ["retried", "failed"])
        self.assertEqual((self.trace.lines[-1]["error_source"], self.trace.lines[-1]["error_status"]), ("prefill", 400))

    async def test_refusal_whose_body_stalls(self):
        """The status is the answer after a bounded wait, not at the request's own timeout."""
        self.refuse_from, self.stall = 1, True
        with patch.object(balancer, "ERROR_BODY_WAIT_S", 0.1):
            got = await asyncio.wait_for(self.ask(HEARTBEAT), WAIT_S / 2)
        self.assertEqual(json.loads(got.removeprefix(b"data: ").removesuffix(DONE))["source"], "prefill")
        self.assertEqual(self.statuses(), ["failed"])
        self.assertEqual((self.trace.lines[-1]["error_source"], self.trace.lines[-1]["error_status"]), ("prefill", 400))

    async def test_open_prefill_stream_does_not_hold_the_retry(self):
        """A streamed prefill may answer 200 long before it ends its stream."""
        self.open_prefill, self.closed = True, asyncio.Event()
        got = await asyncio.wait_for(self.ask(HEARTBEAT, TOKEN + DONE), WAIT_S / 2)
        self.assertEqual(got, TOKEN + DONE)
        self.assertEqual(self.statuses(), ["retried", "ok"])
        await asyncio.wait_for(self.closed.wait(), WAIT_S / 2)
        self.assertFalse([task for task in asyncio.all_tasks() if "_prefill_failure" in repr(task)])

    async def test_client_leaves_during_the_wait(self):
        self.answers, self.refuse_from, self.stall = (HEARTBEAT,), 1, True
        async with self.client.post(self.url, json={"text": "hi", "stream": True}):
            await asyncio.sleep(2 * balancer.PREFILL_FAILURE_WAIT_S)
        await self.settled()
        self.assertEqual(self.statuses(), ["client_left"])
        self.assertEqual(self.backends.retries, 0)

    async def test_client_leaves_the_second_run(self):
        """Its trace line does not repeat the first run's error."""
        self.answers = (HEARTBEAT, TOKEN + DONE)
        with patch.object(self, "second_decode_waits", True):
            async with self.client.post(self.url, json={"text": "hi", "stream": True}):
                async with asyncio.timeout(WAIT_S):
                    while len(self.rooms["decode"]) < 2:
                        await asyncio.sleep(0.01)
            await self.settled(WAIT_S + 2)
        first, second = self.trace.lines
        self.assertEqual((first["status"], first["error_source"], first["error_status"]), ("retried", "decode", 502))
        self.assertEqual((second["status"], second["error_source"], second["error"]), ("client_left", None, None))
        self.assertEqual(second["retry_reason"], first["error"])

    async def test_refusal_with_a_broken_body_of_a_plain_request(self):
        self.refuse_from = 1
        for self.stall in (False, True):
            with self.subTest(stall=self.stall), patch.object(self, "first_decode_waits", True), \
                    patch.object(balancer, "ERROR_BODY_WAIT_S", 0.1):
                self.trace.lines.clear()
                self.rooms["decode"].clear()
                async with self.client.post(self.url, json={"text": "hi"}) as response:
                    self.assertEqual((response.status, (await response.json())["source"]), (400, "prefill"))
                await self.settled()
                self.assertEqual(self.statuses(), ["failed"])

    async def test_retry_limits_hold(self):
        for retry, body in ((False, {}), (True, {"rid": "client-request-id"})):
            with self.subTest(retry=retry, body=body):
                self.backends.retry = retry
                self.assert_decode_error(await self.ask(HEARTBEAT, TOKEN + DONE, **body))
                self.assertEqual(self.backends.retries, 0)
                self.assertEqual(self.statuses(), ["failed"])
                self.assertEqual(len(self.rooms["decode"]), 1)

    async def test_prefill_failure_that_is_in_explains_the_end(self):
        """A prefill failure that arrives together with the decode's end is the answer, so its 4xx is not retried."""

        class Response:
            """One half's answer, whose body is there already, or ``late`` seconds after its headers, or fails with
            the error ``broken``."""

            def __init__(self, status, body, late=0, broken=None):
                self.status, self.body, self.content, self.late, self.broken = status, body, self, late, broken

            async def read(self):
                await asyncio.sleep(self.late)
                if self.broken is not None:
                    raise self.broken
                return self.body

            async def iter_any(self):
                for chunk in filter(None, [self.body]):
                    yield chunk

            async def __aiter__(self):
                await asyncio.sleep(self.late)
                for line in self.body.splitlines(keepends=True):
                    yield line

        refused = b'data: {"error":{"message":"too long","code":400}}\n\n' + DONE
        broke, timeout = aiohttp.ClientPayloadError("the body broke off"), asyncio.TimeoutError()
        long = 3 * balancer.PREFILL_FAILURE_WAIT_S
        # headers: when the prefill's status arrives, in seconds after the decode's end (None: never)
        for name, headers, prefill, source, status, retryable in (
            ("refused in its stream", 0, Response(200, refused), "prefill", 400, False),
            ("refused by its status", 0, Response(400, b"too long"), "prefill", 400, False),
            ("refused, its body still on the way", 0, Response(400, b"too long", late=long), "prefill", 400, False),
            ("refused a moment later, its body slow", 0.01, Response(400, b"too long", late=long), "prefill", 400, False),
            ("refused, its body breaking off", 0, Response(400, b"", broken=broke), "prefill", 400, False),
            ("refused, its body timing out", 0, Response(400, b"", broken=timeout), "prefill", 400, False),
            ("failed, its body breaking off", 0, Response(503, b"", broken=broke), "prefill", 503, True),
            ("failed, its body never coming", 0, Response(503, b"", late=WAIT_S), "prefill", 503, True),
            ("failed, its body timing out", 0, Response(503, b"", broken=timeout), "prefill", 503, False),
            ("refused in its stream a moment later", 0, Response(200, refused, late=0.01), "prefill", 400, False),
            ("no failure", 0, Response(200, TOKEN + DONE), "decode", 502, True),
            ("still running", None, None, "decode", 502, True),
        ):
            with self.subTest(name):
                attempt = balancer._Attempt.__new__(balancer._Attempt)
                attempt.p_task = asyncio.get_running_loop().create_future()
                attempt.d_task = asyncio.get_running_loop().create_future()
                if headers == 0:
                    attempt.p_task.set_result(prefill)
                elif headers is not None:
                    asyncio.get_running_loop().call_later(headers, attempt.p_task.set_result, prefill)
                attempt.d_task.set_result(Response(200, HEARTBEAT))
                held, failure = await asyncio.wait_for(attempt.first_event(), WAIT_S)
                self.assertEqual(held, b"")
                self.assertEqual((failure.source, failure.status, failure.retryable), (source, status, retryable))

    async def test_streams_with_an_event_pass_unchanged(self):
        for name, answer in {
            "done only": DONE,
            "heartbeat and done": HEARTBEAT + DONE,
            "heartbeat and token": HEARTBEAT + TOKEN + DONE,
            "end after the first event": TOKEN,
            "end after the first event's line": TOKEN[:-1],
            "end after done's line": DONE[:-1],
        }.items():
            with self.subTest(name):
                self.assertEqual(await self.ask(answer), answer)
                self.assertEqual(self.backends.retries, 0)
                self.assertEqual(self.statuses(), ["ok"])
                self.assertEqual(len(self.rooms["decode"]), 1)


if __name__ == "__main__":
    unittest.main()
