# SPDX-License-Identifier: Apache-2.0
"""PD balancer regressions using loopback HTTP servers, without SGLang or Neuron."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web
import uvicorn

from sglang_neuron.disaggregation import balancer


TOKEN = b'data: {"text":"hello"}\n\n'
ERROR = b'data: {"error":{"message":"transfer failed","code":500}}\n\n'
DONE = b"data: [DONE]\n\n"
WAIT_S = 5


class PDBalancerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = {role: [] for role in ("prefill", "decode")}
        self.arrived = {role: asyncio.Queue() for role in self.requests}
        self.handlers = {role: self.success for role in self.requests}
        self.client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=WAIT_S))
        self.addAsyncCleanup(self.client.close)
        urls = {}
        for role in self.requests:
            app = web.Application()
            app.router.add_get("/server_info", self.server_info)

            async def generate(request, role=role):
                body = await request.json()
                self.requests[role].append(body)
                self.arrived[role].put_nowait(body)
                return await self.handlers[role](request, body)

            app.router.add_post("/generate", generate)
            sock = self.listen()
            runner = web.AppRunner(app, handler_cancellation=True, shutdown_timeout=1)
            await runner.setup()
            self.addAsyncCleanup(runner.cleanup)
            await web.SockSite(runner, sock).start()
            urls[role] = f"http://127.0.0.1:{sock.getsockname()[1]}"

        self.backends = balancer.Backends([urls["prefill"]], 8998, [urls["decode"]], WAIT_S)
        self.enterContext(patch.object(balancer, "backends", self.backends))
        self.enterContext(patch.object(balancer, "trace", None))
        # Exercise real client disconnects through uvicorn's ASGI receive(), not a buffered ASGI test transport.
        # Skip the production lifespan: it freezes GC and changes process-wide collection thresholds.
        server = uvicorn.Server(uvicorn.Config(
            balancer.app, loop="asyncio", http="h11", ws="none", lifespan="off",
            access_log=False, log_level="critical", timeout_graceful_shutdown=1,
        ))
        sock = self.listen()
        self.url = f"http://127.0.0.1:{sock.getsockname()[1]}/generate"
        task = asyncio.create_task(server.serve(sockets=[sock]))

        async def stop():
            server.should_exit = True
            await asyncio.wait_for(task, WAIT_S)

        self.addAsyncCleanup(stop)

        async def started():
            while not server.started:
                if task.done():
                    task.result()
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

    @staticmethod
    async def success(request, body):
        return web.json_response({"text": "hello"})

    async def arrived_at(self, role):
        return await asyncio.wait_for(self.arrived[role].get(), WAIT_S)

    async def wait_for(self, event):
        await asyncio.wait_for(event.wait(), WAIT_S)

    async def idle(self, expected=0):
        async def settled():
            while (sum(self.backends.outstanding.values()), sum(self.backends.in_flight.values())) != (expected, expected):
                await asyncio.sleep(0)

        await asyncio.wait_for(settled(), WAIT_S)

    async def test_success_releases_both_load_counters(self):
        async with self.client.post(self.url, json={"text": "hi"}) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), {"text": "hello"})
        await self.idle()
        self.assertEqual(len(self.requests["prefill"]), 1)
        self.assertEqual(len(self.requests["decode"]), 1)
        self.assertEqual(self.requests["prefill"][0]["bootstrap_room"],
                         self.requests["decode"][0]["bootstrap_room"])

    async def test_http_5xx_retries_once_with_a_new_room(self):
        async def decode(request, body):
            await self.arrived_at("prefill")
            if len(self.requests["decode"]) == 1:
                return web.Response(status=503, text="decode unavailable")
            return await self.success(request, body)

        self.handlers["decode"] = decode
        async with self.client.post(self.url, json={"text": "hi"}) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), {"text": "hello"})
        await self.idle()
        self.assertEqual(self.backends.retries, 1)
        prefill_rooms = [body["bootstrap_room"] for body in self.requests["prefill"]]
        decode_rooms = [body["bootstrap_room"] for body in self.requests["decode"]]
        self.assertEqual(len(prefill_rooms), 2)
        self.assertEqual(prefill_rooms, decode_rooms)
        self.assertNotEqual(*prefill_rooms)

    async def test_http_failures_obey_retry_limits(self):
        async def decode(request, body):
            return web.Response(status=failure_status, text="request failed")

        self.handlers["decode"] = decode
        for failure_status, retry, extra, attempts in (
            (400, True, {}, 1),
            (503, False, {}, 1),
            (503, True, {"rid": "client-request-id"}, 1),
            (503, True, {}, 2),
        ):
            with self.subTest(status=failure_status, retry=retry, extra=extra):
                self.backends.retry = retry
                before = len(self.requests["decode"])
                async with self.client.post(self.url, json={"text": "hi", **extra}) as response:
                    self.assertEqual(response.status, failure_status)
                    self.assertEqual(await response.json(), {"source": "decode", "error": "request failed"})
                await self.idle()
                self.assertEqual(len(self.requests["decode"]) - before, attempts)
        self.assertEqual(self.backends.retries, 1)

    async def test_first_decode_error_event_is_retried_before_output(self):
        async def decode(request, body):
            stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await stream.prepare(request)
            await stream.write(ERROR if len(self.requests["decode"]) == 1 else TOKEN)
            await stream.write(DONE)
            return stream

        self.handlers["decode"] = decode
        async with self.client.post(self.url, json={"text": "hi", "stream": True}) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.read(), TOKEN + DONE)
        await self.idle()
        self.assertEqual(len(self.requests["decode"]), 2)
        self.assertEqual(self.backends.retries, 1)

    async def test_error_after_first_output_is_not_retried(self):
        first_read = asyncio.Event()

        async def decode(request, body):
            stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await stream.prepare(request)
            await stream.write(TOKEN)
            await self.wait_for(first_read)
            await stream.write(ERROR + DONE)
            return stream

        self.handlers["decode"] = decode
        async with self.client.post(self.url, json={"text": "hi", "stream": True}) as response:
            self.assertEqual(await response.content.readexactly(len(TOKEN)), TOKEN)
            first_read.set()
            self.assertEqual(await response.read(), ERROR + DONE)
        await self.idle()
        self.assertEqual(len(self.requests["decode"]), 1)
        self.assertEqual(self.backends.retries, 0)

    async def test_prefill_error_before_decode_output_retries_both_halves(self):
        decode_ready = asyncio.Event()
        decode_cancelled = asyncio.Event()

        async def prefill(request, body):
            if len(self.requests["prefill"]) != 1:
                return await self.success(request, body)
            await self.wait_for(decode_ready)
            stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await stream.prepare(request)
            await stream.write(ERROR + DONE)
            return stream

        async def decode(request, body):
            stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await stream.prepare(request)
            if len(self.requests["decode"]) == 1:
                decode_ready.set()
                try:
                    await asyncio.Future()
                finally:
                    decode_cancelled.set()
            await stream.write(TOKEN + DONE)
            return stream

        self.handlers.update(prefill=prefill, decode=decode)
        async with self.client.post(self.url, json={"text": "hi", "stream": True}) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.read(), TOKEN + DONE)
        await self.wait_for(decode_cancelled)
        await self.idle()
        self.assertEqual(len(self.requests["prefill"]), 2)
        self.assertEqual(len(self.requests["decode"]), 2)
        self.assertEqual(self.backends.retries, 1)

    async def test_nonstream_disconnect_preserves_other_request_load(self):
        release = asyncio.Event()
        cancelled = {role: asyncio.Event() for role in self.requests}
        for role in self.requests:
            async def hold(request, body, role=role):
                try:
                    await self.wait_for(release)
                    return await self.success(request, body)
                except asyncio.CancelledError:
                    cancelled[role].set()
                    raise

            self.handlers[role] = hold

        first = asyncio.create_task(self.client.post(self.url, json={"text": "first"}))
        self.addAsyncCleanup(self.cancel_request, first)
        for role in self.requests:
            await self.arrived_at(role)
        second = asyncio.create_task(self.client.post(self.url, json={"text": "second"}))
        self.addAsyncCleanup(self.cancel_request, second)
        for role in self.requests:
            await self.arrived_at(role)
        await self.idle(expected=2)
        await self.cancel_request(first)
        for event in cancelled.values():
            await self.wait_for(event)
        await self.idle(expected=1)
        release.set()
        async with await second as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), {"text": "hello"})
        await self.idle()
        self.assertEqual(self.backends.retries, 0)

    @staticmethod
    async def cancel_request(task):
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            response = await task
            response.close()

    async def test_stream_disconnect_closes_both_upstreams(self):
        cancelled = {role: asyncio.Event() for role in self.requests}

        async def prefill(request, body):
            try:
                await asyncio.Future()  # KV can arrive before the prefill returns its HTTP response.
            finally:
                cancelled["prefill"].set()

        async def decode(request, body):
            stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await stream.prepare(request)
            await stream.write(TOKEN)
            try:
                await asyncio.Future()
            finally:
                cancelled["decode"].set()

        self.handlers.update(prefill=prefill, decode=decode)
        async with self.client.post(self.url, json={"text": "hi", "stream": True}) as response:
            self.assertEqual(await response.content.readexactly(len(TOKEN)), TOKEN)
            await self.arrived_at("prefill")
            self.assertEqual(sum(self.backends.outstanding.values()), 0)
            self.assertEqual(sum(self.backends.in_flight.values()), 1)
            response.close()
        for event in cancelled.values():
            await self.wait_for(event)
        await self.idle()
        self.assertEqual(self.backends.retries, 0)


if __name__ == "__main__":
    unittest.main()
