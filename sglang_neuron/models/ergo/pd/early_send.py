# SPDX-License-Identifier: Apache-2.0
"""The Ergo PD prefill's per-segment send of a prompt's last page and ring, while its forward still runs
(``SGLANG_NEURON_ERGO_PD_EARLY_SEND``, on by default on a PD prefill; ``0`` sends them after the forward, upstream's
way).

SGLang sends a chunk's KV once the chunk's forward has returned (``send_kv_chunk`` from the batch result). A
multi-chunk prompt hides the sends of its earlier chunks behind its later forwards, but the last chunk's page and the
ring (all of a single-chunk prompt's KV) go only after the last forward: 45-65 ms a request at 16 EFA interfaces, on
the TTFT path. The prefill runs a forward as 16 segment programs of 4 layers each, and segment s is the only writer of
global layer 4 s + 3's store block and of local layers 4 s .. 4 s + 2's ring rows (``placement.segment_entries``). So
once segment s's launch has retired, those entries of the page and ring are final, and the runtime posts them to the
decode (serve/runtime, between segment launches, from the host: no device wait beyond the launch events the in-flight
bound already waits for). The send after the forward then writes only the entries not yet posted, and waits for the
early WRITEs before the transfer concludes.

* ``ROOMS``: request id -> bootstrap room, noted when the prefill's bootstrap queue pops a request
  (``pop_bootstrapped``): by then every decode peer of the room has published its destination.
* ``poster`` (the runtime, per forward): a ``SegmentPoster`` for a forward that holds the prompt's last page (the
  decode's destination list ends at it), else None. ``launched(s, event)`` after each segment launch, ``poll()`` posts
  every retired segment's entries in order (one WRITE a peer: the store entries to the same rank, the ring entries to
  the ring's decode rank, as ``placement.send_runs`` places them).
* ``final_runs`` (the handoff's ``send_kvcache``): the runs of the send that still need posting, after waiting for the
  room's early WRITEs to that peer.
* ``dropped`` (``conclude_transfer``): forgets a room.

A post that fails turns the room's early send off; the send after the forward then writes everything (an entry posted
twice carries the same final bytes)."""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

import numpy as np

from sglang_neuron.models.ergo.pd import placement as P

logger = logging.getLogger(__name__)

ENV = "SGLANG_NEURON_ERGO_PD_EARLY_SEND"
#: Seconds the send after the forward waits for a room's early WRITEs to finish before it fails the room.
WAIT_S = 60.0

ROOMS: dict = {}
_MANAGER = {"mgr": None}
_STATE: dict = {}
_LOCK = threading.Lock()


def enabled() -> bool:
    return os.environ.get(ENV, "1") != "0"


def note_bootstrapped(mgr, reqs) -> None:
    """The bootstrap queue popped ``reqs``: their rooms have every decode peer's destination."""
    _MANAGER["mgr"] = mgr
    for req in reqs:
        room = getattr(req, "bootstrap_room", None)
        if room is not None:
            ROOMS[req.rid] = room


class _Room:
    """A room's early posts: the entries posted to each peer and their WRITE handles."""

    def __init__(self):
        self.posted = {}   # agent name -> set of entries
        self.handles = {}  # agent name -> [handle]
        self.failed = False
        self.segments = 0  # segments posted


def room_of(mgr, peer_name: str, destination) -> Optional[int]:
    """The room whose destination at peer ``peer_name`` holds ``destination``'s last index (a decode index names the
    decode's slot and page, so one active room a peer; a send is a slice of its room's destination)."""
    last = int(np.asarray(destination).reshape(-1)[-1])
    for room, infos in list(getattr(mgr, "transfer_infos", {}).items()):
        info = infos.get(peer_name) if isinstance(infos, dict) else None
        if info is None or info.is_dummy:
            continue
        dst = np.asarray(info.dst_kv_indices).reshape(-1)
        if len(dst) and (dst == last).any():
            return room
    return None


class SegmentPoster:
    """One forward's per-segment posts (the module docstring). Its peers are the room's decode ranks this rank sends
    to, found from the room's destinations as they arrive (``_discover``: all of them before the forward under the
    bootstrap wait; possibly later under optimistic prefill), each with the runs of the forward's page and ring to
    it. Each poll posts, in one WRITE a peer, the entries of every retired segment the peer has not had yet."""

    def __init__(self, mgr, room, layout, page_index: int, slot: int, src_page: int, on_sent=None):
        self.mgr, self.room, self.layout = mgr, room, layout
        self.page_index, self.slot, self.src_page = int(page_index), int(slot), int(src_page)
        self.on_sent = on_sent
        self.pending = []  # (segment, launch event) in launch order
        self.retired = []  # segments whose launch has retired, in order
        self.peers = {}    # agent name -> (peer, runs); runs [] for a peer this rank sends nothing
        self.sent = {}     # agent name -> number of retired segments posted to it
        self.off = False   # the forward does not hold the prompt's last page
        with _LOCK:
            self.state = _STATE.setdefault(room, _Room())
        mark(room, "start", last=True)

    def launched(self, segment: int, event) -> None:
        self.pending.append((int(segment), event))

    def forward_launched(self) -> None:
        """Every program of the forward is launched (the runtime's last poll follows)."""
        mark(self.room, "launched", last=True)

    def _discover(self) -> None:
        infos = self.mgr.transfer_infos.get(self.room) or {}
        for info in list(infos.values()):
            if info.agent_name in self.peers or info.is_dummy:
                continue
            peer = self.mgr.decode_kv_args_table.get(info.agent_name)
            frame = getattr(peer, "ergo_decode", None)
            dst = np.asarray(info.dst_kv_indices).reshape(-1)
            if frame is None or not len(dst):
                continue
            prefix = int(info.decode_prefix_len or 0) // P.PAGE
            if self.page_index - prefix != len(dst) - 1 or not P.decode_destination(dst[-1])[2]:
                self.off = True  # not the forward of the prompt's last page: upstream sends it after the forward
                return
            runs = P.send_runs(self.layout.rank, self.slot, self.layout.geo, frame.rank, frame.geo, [self.src_page],
                               [int(dst[-1])])
            self.peers[info.agent_name] = (peer, runs)

    def poll(self) -> int:
        """Post the entries of every retired segment to every known peer that has not had them; how many segments
        retired since the last poll."""
        from sglang_neuron.models.ergo.pd.handoff import write_runs

        fresh = 0
        while self.pending and (self.pending[0][1] is None or self.pending[0][1].query()):
            self.retired.append(self.pending.pop(0)[0])
            fresh += 1
        if self.off or self.state.failed or not self.retired:
            return fresh
        try:
            self._discover()
            if self.off:
                return fresh
            for name, (peer, runs) in self.peers.items():
                done = self.sent.get(name, 0)
                if done == len(self.retired):
                    continue
                entries = set()
                for segment in self.retired[done:]:
                    entries.update(P.segment_entries(segment))
                mine = [r for r in runs if r.entry in entries]
                if mine:
                    handle = write_runs(self.mgr, peer, mine)
                    with _LOCK:
                        self.state.posted.setdefault(name, set()).update(entries)
                        self.state.handles.setdefault(name, []).append(handle)
                    if self.on_sent is not None:
                        self.on_sent(self.room, peer, mine)
                    mark(self.room, "last_post", last=True)
                self.sent[name] = len(self.retired)
            self.state.segments = min(self.sent.values()) if self.peers else 0
        except Exception as error:
            logger.warning("[ergo] early send of room %s failed (%s): the send after the forward writes its KV",
                           self.room, error)
            self.state.failed = True
        return fresh


def poster(rid, page_index: int, slot: int, src_page: int, on_sent=None) -> Optional[SegmentPoster]:
    """A ``SegmentPoster`` for request ``rid``'s forward whose last page is its page ``page_index`` (SGLang page
    ``src_page`` on this prefill, its ring in slot ``slot``); it posts nothing once a destination says the forward does
    not hold the prompt's last page. None without the request's room or a published Ergo layout."""
    from sglang_neuron.models.ergo.pd.handoff import published

    if not enabled():
        return None
    room, mgr = ROOMS.get(rid), _MANAGER["mgr"]
    if room is None or mgr is None:
        return None
    layout = published(mgr)
    if layout is None:
        return None
    return SegmentPoster(mgr, room, layout, page_index, slot, src_page, on_sent)


def _wait(mgr, handles, room) -> None:
    deadline = time.time() + WAIT_S
    for handle in handles:
        while True:
            state = mgr.agent.check_xfer_state(handle)
            if state == "DONE":
                break
            if state == "ERR":
                raise RuntimeError(f"an early Ergo KV write of room {room} failed")
            if time.time() > deadline:
                raise RuntimeError(f"an early Ergo KV write of room {room} did not finish in {WAIT_S} s")
            time.sleep(1e-4)


def active(room) -> bool:
    """Whether the room has early posts (its send after the forward then places its last page apart)."""
    with _LOCK:
        return room in _STATE


def final_runs(mgr, room, peer_name: str, runs) -> list:
    """The runs of the prompt's last page and ring (``runs``, placed for one peer) that still need posting to
    ``peer_name`` after the forward: those of entries the room's early posts did not write, once those early WRITEs
    have finished (all of ``runs`` when the room's early send failed)."""
    with _LOCK:
        state = _STATE.get(room)
        posted = set(state.posted.get(peer_name, ())) if state is not None else set()
        handles = list(state.handles.get(peer_name, ())) if state is not None else []
        failed = state is not None and state.failed
    if handles:
        _wait(mgr, handles, room)
        mark(room, "early_done")
    if not posted or failed:
        return list(runs)
    return [r for r in runs if r.entry not in posted]


def split_last_page(pages, destination):
    """(earlier pages, earlier destination, last page, last destination) of a send: the early posts cover only its
    last page (the prompt's last, when marked) and the ring."""
    pages = np.asarray(pages).reshape(-1)
    destination = np.asarray(destination).reshape(-1)
    return pages[:-1], destination[:-1], pages[-1:], destination[-1:]


#: The ranks that log each room's timeline at its conclusion (``timing_line``).
TIMING_RANKS = (0,)
# room -> {step: time.monotonic()} (one clock for every process of the host)
_TIMES: dict = {}


def mark(room, name: str, last: bool = False) -> None:
    """Note the host time of a step of the room's send (the first time it happens, or the latest with ``last``)."""
    now = time.monotonic()
    with _LOCK:
        times = _TIMES.setdefault(room, {})
        if last or name not in times:
            times[name] = now


def timing_line(room) -> str:
    """The room's send timeline on this rank: whether it went early, then ms of each step from the forward's first
    launch (or from the send after the forward, without early posts), and that origin's host time."""
    with _LOCK:
        times = _TIMES.get(room)
        state = _STATE.get(room)
    if not times:
        return ""
    t0 = times.get("start", times.get("send", min(times.values())))
    early = (f"{state.segments} segments posted early{' (failed: rest after the forward)' if state.failed else ''}"
             if state is not None else "no early posts")
    when = {k: round(1e3 * (v - t0), 1) for k, v in sorted(times.items(), key=lambda kv: kv[1]) if k != "start"}
    return f"{early}; ms {when} from monotonic {t0:.4f}"


def rid_of(room) -> Optional[str]:
    """The request id of a bootstrapped room (``ROOMS``), or None."""
    return next((rid for rid, r in list(ROOMS.items()) if r == room), None)


def dropped(room) -> None:
    with _LOCK:
        _STATE.pop(room, None)
        _TIMES.pop(room, None)
    for rid in [rid for rid, r in list(ROOMS.items()) if r == room]:
        ROOMS.pop(rid, None)
        P.PREFILL_PAGE_SLOTS.forget_request(rid)
