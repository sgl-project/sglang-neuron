# SPDX-License-Identifier: Apache-2.0
"""The PD balancer's session affinity: which prefill replica a request with a session header goes to.

From the repository root, with Python 3.11+ and aiohttp, fastapi and uvicorn:
    python -m unittest discover -s tests -p test_pd_balancer_affinity.py -v

Needs no SGLang, model weights or Neuron devices.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import socket
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
from aiohttp import web
import uvicorn

from sglang_neuron.disaggregation import balancer


WAIT_S = 5
DP = 8
TOKEN = b'data: {"text":"hello"}\n\n'
FAILED = b'data: {"error":{"message":"decode unavailable","code":503}}\n\n'
DONE = b"data: [DONE]\n\n"
URLS = ["http://10.0.0.1:30000", "http://10.0.0.2:30000"]


def pool(prefill=URLS, dp=DP):
    backends = balancer.Backends(list(prefill), 8998, ["http://10.0.1.1:30000"], WAIT_S)
    backends.prefill_dp, backends.decode_dp = [dp] * len(prefill), [dp]
    return backends


def home(backends, session):
    """The replica an idle pool gives the session, as (server URL, replica)."""
    server, _room, target = backends.pick_prefill(session)
    backends.release(target)
    return backends.prefill[server], target[1]


class PickTests(unittest.TestCase):
    def test_idle_pool_keeps_a_session_on_one_replica(self):
        backends = pool()
        for session in ("a", "b", "session-é"):
            self.assertEqual(len({home(backends, session) for _ in range(50)}), 1)

    def test_sessions_spread_over_every_replica(self):
        backends = pool()
        counts = Counter(home(backends, f"session-{i}") for i in range(1600))
        self.assertEqual(len(counts), 2 * DP)
        self.assertLess(max(counts.values()), 200)  # 100 expected

    def test_room_names_the_picked_replica(self):
        backends = pool()
        for i in range(100):
            server, room, target = backends.pick_prefill(f"session-{i}")
            self.assertEqual((server, room % DP), target)
            self.assertTrue(0 <= room < balancer.ROOM_LIMIT)

    def test_home_replica_may_run_one_prefill_more_than_the_least_loaded(self):
        backends = pool()
        _, _, first = backends.pick_prefill("a")
        _, _, second = backends.pick_prefill("a")
        self.assertEqual(second, first)
        spilled = [backends.pick_prefill("a")[2] for _ in range(2)]
        self.assertNotIn(first, spilled)
        self.assertEqual(spilled[0], spilled[1])  # the session's next replica, not a random one
        self.assertEqual(backends.outstanding[first], 2)
        backends.release(first)
        self.assertEqual(backends.pick_prefill("a")[2], first)

    def test_overloaded_home_gives_way_to_the_next_ranked_replica(self):
        def rank(server, replica):
            # spelled out, so that a change that moves every session, or one per process, fails here
            return hashlib.blake2b(f"{URLS[server]} {replica} a".encode(), digest_size=8).digest()

        backends = pool()
        ranked = sorted(((p, r) for p in range(2) for r in range(DP)), key=lambda t: rank(*t), reverse=True)
        for busy in range(len(ranked)):
            backends.outstanding = dict.fromkeys(ranked[:busy], balancer.SESSION_SLACK + 1)
            self.assertEqual(backends.pick_prefill("a")[2], ranked[busy])

    def test_a_busy_server_gives_way_to_an_idle_one(self):
        """The least loaded replica is that of every server, not of the session's own."""
        backends = pool()
        server = backends.prefill.index(home(backends, "a")[0])
        backends.outstanding = {(server, r): balancer.SESSION_SLACK + 1 for r in range(DP)}
        self.assertEqual(backends.pick_prefill("a")[2][0], 1 - server)

    def test_every_request_of_a_session_has_its_own_room(self):
        backends = pool()
        self.assertEqual(len({backends.pick_prefill("a")[1] for _ in range(100)}), 100)

    def test_one_session_cannot_unbalance_the_prefills(self):
        backends = pool()
        for _ in range(200):
            backends.pick_prefill("a")
            load = [backends.outstanding.get((p, r), 0) for p in range(2) for r in range(DP)]
            self.assertLessEqual(max(load) - min(load), balancer.SESSION_SLACK + 1)

    def test_no_session_picks_among_the_least_loaded(self):
        backends = pool()
        for _ in range(5 * 2 * DP):
            before = dict(backends.outstanding)
            _, _, target = backends.pick_prefill()
            low = min(before.get((p, r), 0) for p in range(2) for r in range(DP))
            self.assertEqual(before.get(target, 0), low)
        self.assertGreater(len({home(pool(), None) for _ in range(200)}), DP)

    def test_replica_does_not_depend_on_the_server_order(self):
        forward, backward = pool(), pool(URLS[::-1])
        for i in range(100):
            self.assertEqual(home(forward, f"session-{i}"), home(backward, f"session-{i}"))

    def test_removed_server_moves_only_its_own_sessions(self):
        both, one = pool(), pool(URLS[:1])
        for i in range(100):
            url, replica = home(both, f"session-{i}")
            if url == URLS[0]:
                self.assertEqual(home(one, f"session-{i}"), (url, replica))


class HeaderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fail_decodes = self.fail_prefills = 0
        self.finish_streams = asyncio.Event()  # holds a streamed answer open after its first event
        self.finish_streams.set()
        self.finish_plain = asyncio.Event()  # holds the decode's plain answers
        self.finish_plain.set()
        self.rooms, self.prefill_halves, self.decode_halves = [], [], []
        self.prefill_headers, self.decode_headers = [], []
        self.client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=WAIT_S))
        self.addAsyncCleanup(self.client.close)
        app = web.Application()
        for role, generate in (("prefill", self.prefill), ("decode", self.decode)):
            app.router.add_get(f"/{role}/server_info", self.server_info)
            app.router.add_post(f"/{role}/generate", generate)
        sock = self.listen()
        runner = web.AppRunner(app, shutdown_timeout=1)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        await web.SockSite(runner, sock).start()
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        self.backends = balancer.Backends([f"{url}/prefill"], 8998, [f"{url}/decode"], WAIT_S)
        self.enterContext(patch.object(balancer, "backends", self.backends))
        self.enterContext(patch.object(balancer, "trace", None))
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
        return web.json_response({"internal_states": [{}] * DP})

    async def prefill(self, request):
        body = await request.json()
        self.rooms.append(body["bootstrap_room"])
        self.prefill_halves.append(body)
        self.prefill_headers.append(request.headers)
        if self.fail_prefills:
            self.fail_prefills -= 1
            return web.Response(status=503, text="prefill unavailable")
        return web.json_response({"text": ""})

    async def decode(self, request):
        body = await request.json()
        self.decode_halves.append(body)
        self.decode_headers.append(request.headers)
        failing, self.fail_decodes = self.fail_decodes > 0, max(0, self.fail_decodes - 1)
        if not body.get("stream"):
            if failing:
                return web.Response(status=503, text="decode unavailable")
            await self.finish_plain.wait()
            return web.json_response({"text": "hello"})
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        await stream.write(FAILED if failing else TOKEN)
        await self.finish_streams.wait()
        await stream.write(DONE)
        return stream

    async def ask(self, body=None, **headers):
        headers = {name.replace("_", "-"): value for name, value in headers.items()}
        async with self.client.post(self.url, json={"text": "hi", **(body or {})}, headers=headers) as response:
            self.assertEqual(response.status, 200)
            return await response.read()

    @contextlib.contextmanager
    def picks(self):
        """The sessions the balancer picked a replica for, and the rooms it drew."""
        sessions, rooms, pick = [], [], self.backends.pick_prefill

        def record(session=None):
            picked = pick(session)
            sessions.append(session)
            rooms.append(picked[1])
            return picked

        with patch.object(self.backends, "pick_prefill", record):
            yield sessions, rooms

    async def replicas(self, count=24, body=None, **headers):
        self.rooms.clear()
        self.prefill_halves.clear()
        self.decode_halves.clear()
        for _ in range(count):
            await self.ask(body, **headers)
        return {room % DP for room in self.rooms}

    async def test_session_headers_pin_a_replica(self):
        pinned = await self.replicas(x_session_id="a")
        self.assertEqual(len(pinned), 1)
        self.assertEqual(await self.replicas(x_dynamo_session_id="a"), pinned)
        # the decode gets the same rooms, and no rank: its own --load-balance-method places the request
        self.assertEqual([half["bootstrap_room"] for half in self.decode_halves], self.rooms)
        self.assertFalse([half for half in self.decode_halves if "routed_dp_rank" in half])
        # the ranks in both halves name the replica that the room does
        for prefill, decode in zip(self.prefill_halves, self.decode_halves):
            replica = prefill["bootstrap_room"] % DP
            self.assertEqual((prefill["routed_dp_rank"], prefill["disagg_prefill_dp_rank"],
                              decode["disagg_prefill_dp_rank"]), (replica,) * 3)

    async def test_x_session_id_comes_first(self):
        with self.picks() as (sessions, _):
            await self.ask(x_session_id="a", x_dynamo_session_id="b", x_correlation_id="c")
            await self.ask(x_dynamo_session_id="b", x_correlation_id="c")
            await self.ask(x_correlation_id="c")
        self.assertEqual(sessions, ["a", "b", None])

    async def test_other_requests_are_not_pinned(self):
        self.assertGreater(len(await self.replicas()), 1)
        self.assertGreater(len(await self.replicas(x_correlation_id="a")), 1)

    async def test_answered_prefills_do_not_move_their_session(self):
        """A plain request counts as an outstanding prefill until the prefill answers, not until the decode does."""
        self.finish_plain.clear()
        asks = []
        for _ in range(balancer.SESSION_SLACK + 3):
            asks.append(asyncio.create_task(self.ask(x_session_id="a")))
            async with asyncio.timeout(WAIT_S):
                while len(self.decode_halves) < len(asks) or any(self.backends.outstanding.values()):
                    if asks[-1].done():
                        asks[-1].result()
                    await asyncio.sleep(0.001)
        self.assertEqual(len({room % DP for room in self.rooms}), 1)
        self.finish_plain.set()
        await asyncio.gather(*asks)

    async def test_retry_does_not_name_the_session(self):
        for body in ({}, {"stream": True}):  # a 503, and an error as the stream's first event
            with self.subTest(body=body), self.picks() as (sessions, rooms):
                self.backends.retries, self.fail_decodes = 0, 1
                answer = await self.ask(body, x_session_id="a")
                self.assertIn(b"hello", answer)
                self.assertNotIn(b"decode unavailable", answer)
                self.assertEqual(sessions, ["a", None])
                self.assertEqual(self.backends.retries, 1)
                self.assertEqual(len(set(rooms)), 2)

    async def test_retry_after_a_failed_prefill_does_not_name_the_session(self):
        for body in ({}, {"stream": True}):
            with self.subTest(body=body), self.picks() as (sessions, _):
                self.fail_prefills = 1
                self.finish_plain.clear()  # so that the prefill's failure comes first
                self.finish_streams.clear()
                ask = asyncio.create_task(self.ask(body, x_session_id="a"))
                async with asyncio.timeout(WAIT_S):
                    while len(sessions) < 2 and not ask.done():
                        await asyncio.sleep(0.001)
                self.finish_plain.set()
                self.finish_streams.set()
                self.assertIn(b"hello", await ask)
                self.assertEqual(sessions, ["a", None])

    async def test_both_halves_and_the_trace_get_the_session(self):
        lines = []
        with patch.object(balancer, "trace", SimpleNamespace(put=lambda item: lines.append(balancer._trace_line(item)))):
            await self.ask(x_session_id="a", x_dynamo_session_id="b", x_correlation_id="c")
            await self.ask(x_dynamo_session_id="b", x_correlation_id="c")
            await self.ask(x_correlation_id="c")
            await self.ask()
            async with asyncio.timeout(WAIT_S):
                while len(lines) < 4:
                    await asyncio.sleep(0.001)
        self.assertEqual([line["session"] for line in lines], ["a", "b", "c", None])  # the one that picks comes first
        for headers in (self.prefill_headers, self.decode_headers):
            self.assertEqual([[h.get(name) for name in ("x-session-id", "x-dynamo-session-id", "x-correlation-id")]
                              for h in headers],
                             [["a", "b", "c"], [None, "b", "c"], [None, None, "c"], [None] * 3])

    async def test_open_streams_do_not_move_their_session(self):
        """A stream counts as an outstanding prefill until its first event only."""
        self.finish_streams.clear()
        async with contextlib.AsyncExitStack() as streams:
            for _ in range(balancer.SESSION_SLACK + 3):
                response = await streams.enter_async_context(self.client.post(
                    self.url, json={"text": "hi", "stream": True}, headers={"x-session-id": "a"}))
                self.assertIn(b"hello", await response.content.readline())
            self.assertEqual(len({room % DP for room in self.rooms}), 1)
            self.finish_streams.set()

    async def test_a_named_decode_rank_stays_with_a_session(self):
        for rank in range(DP):
            with self.subTest(rank=rank):
                self.assertEqual(len(await self.replicas(4, body={"routed_dp_rank": rank}, x_session_id="a")), 1)
                self.assertEqual({half["routed_dp_rank"] for half in self.decode_halves}, {rank})
                self.assertTrue(all(half["routed_dp_rank"] == half["bootstrap_room"] % DP for half in self.prefill_halves))


if __name__ == "__main__":
    unittest.main()
