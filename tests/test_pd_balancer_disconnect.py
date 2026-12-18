# SPDX-License-Identifier: Apache-2.0
"""Client disconnects before and after the balancer starts a streamed response.

From the repository root, with Python 3.11+ and aiohttp, fastapi and uvicorn:
    python -m unittest discover -s tests -p test_pd_balancer_disconnect.py -v

Uses real loopback HTTP connections, with no SGLang, model weights or Neuron devices.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
import uvicorn

from sglang_neuron.disaggregation import balancer


WAIT_S = 5


class PDBalancerDisconnectTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.arrived = {role: asyncio.Event() for role in ("prefill", "decode")}
        self.closed = {role: asyncio.Event() for role in self.arrived}
        self.seen = {role: 0 for role in self.arrived}
        self.send_decode_headers = False
        self.client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=WAIT_S * 4))
        self.addAsyncCleanup(self.client.close)
        urls = {}
        for role in self.arrived:
            async def hold(request, role=role):
                await request.json()
                self.seen[role] += 1
                self.arrived[role].set()
                try:
                    if role == "decode" and self.send_decode_headers:
                        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                        await response.prepare(request)
                    await asyncio.Future()  # Keep the upstream pending until its connection closes.
                finally:
                    self.closed[role].set()

            app = web.Application()
            app.router.add_get("/server_info", self.server_info)
            app.router.add_post("/generate", hold)
            server = TestServer(app)
            self.addAsyncCleanup(server.close)
            await server.start_server()
            urls[role] = str(server.make_url("")).rstrip("/")

        # Longer than the cleanup checks, so the upstream timeout cannot make a broken disconnect path pass.
        self.backends = balancer.Backends([urls["prefill"]], 8998, [urls["decode"]], WAIT_S * 4)
        self.enterContext(patch.object(balancer, "backends", self.backends))
        self.enterContext(patch.object(balancer, "trace", None))
        # Use uvicorn so http.disconnect is delivered as in production. Skip the GC-changing lifespan.
        server = uvicorn.Server(uvicorn.Config(
            balancer.app, loop="asyncio", http="h11", ws="none", lifespan="off",
            access_log=False, log_level="critical", timeout_graceful_shutdown=1,
        ))
        sock = socket.socket()
        self.addCleanup(sock.close)
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        sock.setblocking(False)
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

    @staticmethod
    async def server_info(request):
        return web.json_response({"internal_states": [{}]})

    @staticmethod
    async def cancel_client(task):
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            response = await task
            response.close()

    async def check_disconnect(self, streamed, after_headers=False):
        self.send_decode_headers = after_headers
        client = asyncio.create_task(self.client.post(self.url, json={"text": "hello", "stream": streamed}))
        self.addAsyncCleanup(self.cancel_client, client)
        for event in self.arrived.values():
            await asyncio.wait_for(event.wait(), WAIT_S)
        if after_headers:
            response = await asyncio.wait_for(asyncio.shield(client), WAIT_S)
            self.assertEqual(response.status, 200)
        else:
            self.assertFalse(client.done(), "both upstreams must still be waiting to send response headers")
        self.assertEqual(sum(self.backends.outstanding.values()), 1)
        self.assertEqual(sum(self.backends.in_flight.values()), 1)

        await self.cancel_client(client)
        for role, event in self.closed.items():
            try:
                await asyncio.wait_for(event.wait(), WAIT_S)
            except TimeoutError:
                self.fail(f"client disconnected but the {role} connection remained open")
        self.assertEqual(sum(self.backends.outstanding.values()), 0)
        self.assertEqual(sum(self.backends.in_flight.values()), 0)
        self.assertEqual(self.backends.retries, 0)
        self.assertEqual(self.seen, {"prefill": 1, "decode": 1})

    async def test_stream_disconnect_before_response_headers(self):
        await self.check_disconnect(streamed=True)

    async def test_nonstream_disconnect_before_response_headers(self):
        await self.check_disconnect(streamed=False)

    async def test_stream_disconnect_after_headers_before_first_event(self):
        await self.check_disconnect(streamed=True, after_headers=True)


if __name__ == "__main__":
    unittest.main()
