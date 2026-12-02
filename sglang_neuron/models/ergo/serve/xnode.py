# SPDX-License-Identifier: Apache-2.0
"""Cross-node prefill: one prompt's prefill split by layers over N prefill nodes (serve/XNODE_PREFILL.md).

A prefill forward runs 16 segment programs of 4 layers (serve/runtime.py). With ``SGLANG_NEURON_ERGO_XNODE`` set, N
prefill servers of the same launch (geometry, packs, programs) run one forward as a pipeline of stages, stage s running
segments ``bounds[s] .. bounds[s + 1] - 1`` (``SPLIT_ENV``: the boundaries, "8" for two stages, "4,8,12" for four):

- the **tail** (the last stage) is the SGLang PD prefill the requests reach. Each forward span (a 16384 chunk, the
  small program's chunk or a resume span) it computes, it first describes to every other stage (``span_message``: the
  span's token ids, cached tokens, cache slot, page table, prior tier, T, start and copy-on-write source page: every
  argument of ``ErgoRuntime._chunk_inputs``), then builds its own inputs, waits for the previous stage's rows and runs
  its segments and the first token on them;
- the **head** (stage 0) and any **middle** stage are prefill servers that take no requests: from the scheduler's idle
  hook (``on_idle``) each runs every span the tail describes into the same page ids and cache slot of its own caches
  (its page table is the tail's): the head on its embedding rows, a middle stage on the previous stage's rows; each
  sends its last segment's rows (``[128, 8192]`` fp32 a rank, 4 MiB) to the same rank of the next stage.

Rank r of each stage pairs with rank r of the others. TCP connections, each opened by the downstream end: the tail's
control connection to every other stage (stage s listens at ``PORT_ENV`` + 256 s + r) carries the span descriptions;
the rows link from stage s + 1 to stage s (``PORT_ENV`` + 256 s + 128 + r) carries the landing notes. The rows go over
NIXL (LIBFABRIC, EFA) from a registered host arena of stage s into one of stage s + 1 (``slots``: N landing slots of 4
MiB for N stages), each WRITE followed, once DONE, by its landing note (the PP seam's commit-after-DONE proof). A stage copies the
landed slot out before it runs the span; no stage runs more than N - 1 spans ahead of the tail, so N slots never hold
an unread step.

The KV handoff to a decode (``MERGE_ENV``, on by default): the tail's PD send moves every layer from its own caches, so
each other stage merges its layers into them. After a span's rows, a stage WRITEs (VRAM to VRAM over NIXL, both nodes'
caches registered with the stages' agents) its global layers' K / V store blocks of the span's page
(``merge_blocks``: 2 blocks of 256 KiB a segment and rank, the same page id on every node) and, at the prompt's last
span, the request slot's ring blocks of its local layers (on the 8 ranks of the slot's device), and only then posts the
landing note. Since stage s + 1 runs a span only after stage s's note, every upstream layer of a span is in the tail's
caches before the tail launches its own segments, so before any send of the span's page (SGLang's after the forward,
or the early per-segment one).

Lookahead: SGLang schedules a request's next chunk only once the previous chunk's result is processed (after its last
program finished), so a description sent at the start of each forward would serialize the nodes. Once the rows of a
chunk that does not end the prompt landed, before it launches its own segments of it (which return only as the
in-flight bound retires them), the tail describes the next forward (``Tail.prefetch``: the prompt's next ids, which
``run_batch`` hook ``REQS`` keeps, the chunk plan the runtime would pick, and the page the allocator hands out next,
``next_pages``: the head of its free list, or on a full pool a page the radix tree evicts now rather than at the
allocation); with N stages it keeps N - 1 forwards described ahead (the next pages are the next entries
of the free list), so stage 0 is never more than one span behind a full pipeline. The other stages compute them while
the tail's device runs the current chunk; the next forward takes the oldest one's rows if its own description is the
same, else it drains every one described ahead and describes itself (the predicted
page was free, so a wrong guess wrote only pages and a ring nothing reads). The other stages mirror every forward the
tail runs (radix hits, partial-page copies and evictions name the same pages on every node), so a later prompt's hit
finds every layer.

Imports at module level are stdlib and numpy only (launch.py calls ``config_problems`` in the launching process)."""
from __future__ import annotations

import logging
import mmap
import os
import pickle
import queue
import socket
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

XNODE_ENV = "SGLANG_NEURON_ERGO_XNODE"         # "head" | "tail" | a stage index | unset (one-node prefill)
PEER_ENV = "SGLANG_NEURON_ERGO_XNODE_PEER"     # the upstream stages' addresses, stage 0 first (all but the head's)
PORT_ENV = "SGLANG_NEURON_ERGO_XNODE_PORT"     # base port (stage s, rank r: base + 256 s + r, rows link + 128)
SPLIT_ENV = "SGLANG_NEURON_ERGO_XNODE_SPLIT"   # the stages' segment boundaries: "8" (two stages), "4,8,12" (four)
CRC_ENV = "SGLANG_NEURON_ERGO_XNODE_CRC"       # 1 (default): every landed slot's crc32 is checked
TIMEOUT_ENV = "SGLANG_NEURON_ERGO_XNODE_TIMEOUT_S"
MERGE_ENV = "SGLANG_NEURON_ERGO_XNODE_MERGE"   # 1 (default): every other stage merges its layers' KV into the tail
EXPERIMENTAL_ENV = "SGLANG_NEURON_ERGO_XNODE_EXPERIMENTAL"   # no-op: accepted so older launch scripts keep working
DEPTH_ENV = "SGLANG_NEURON_ERGO_XNODE_DEPTH"   # a debug knob: lookahead depth, 1..N - 1 (default N - 1)
MISGUESS_ENV = "SGLANG_NEURON_ERGO_XNODE_MISGUESS"   # a test knob: a file holding k makes every k-th lookahead guess wrong
HEAD, TAIL = "head", "tail"
ROLES = (HEAD, TAIL)
# the stages' ports: stage s, rank r at base + 256 s + r (control) and + 128 (rows link), so N stages take
# [base, base + 256 (N - 1)); below Linux's ephemeral range (32768..) and clear of SGLang's usual ports (30000, a PD
# bootstrap's 8998). A base of 29700 put stage 1's rows-link listeners on 30084..30211, over a server's
# --port 30210, and three stages could not start
DEFAULT_PORT = 20000
DEFAULT_SPLIT = 8
STAGE_PORTS = 256                              # ports a stage takes: its control listeners, then its rows-link ones
SEGMENTS = 16                                  # serve/layout.SEGMENTS
WORLD = 128                                    # serve/layout.WORLD
ROWS_SHAPE = (128, 8192)                       # a segment's rows on a rank (layout.CHUNK_ROWS, layout.HIDDEN), fp32
ROWS_BYTES = ROWS_SHAPE[0] * ROWS_SHAPE[1] * 4
SLOTS = 2                                      # landing slots of a two-stage pipeline (``slots``: N for N stages)
# the wait for the peer (the head's first span, the tail's connection to a head still warming up) and for a span
DEFAULT_TIMEOUT_S = 3600.0
PROTOCOL = 3
CHUNK = 16384                                  # serve/layout.CHUNK
DEVICES, POSITIONS = 16, 8                     # serve/layout.DEVICES / POSITIONS: rank = 8 device + position
BLOCK_BYTES = 1024 * 128 * 2                   # one layer's page block of a store, or ring slot of a ring (bf16)
MERGE_KEYS = ("kst", "vst", "kr", "vr")

# the scheduler hook (``register_hooks``): Scheduler.on_idle, md5-pinned against upstream SGLang 43881a7 (as
# sglang_patches.pd_decode_kv_quarantine pins it)
ON_IDLE = ("sglang.srt.managers.scheduler", "Scheduler.on_idle")
RUN_BATCH = ("sglang.srt.managers.scheduler", "Scheduler.run_batch")
_TARGETS_MD5 = {ON_IDLE: "905885a538273f5271e11bf93c08848c"}
_TAIL_TARGETS_MD5 = {RUN_BATCH: "afa792c782bfe5e3914d892209b15982"}
# the tail's requests by rid (the latest REQS_KEPT run_batch saw), for the lookahead's prompt ids, and its scheduler
REQS: dict = {}
SCHEDULER = {"scheduler": None}
REQS_KEPT = 64


@dataclass(frozen=True)
class XnodeConfig:
    stage: int          # this node's stage, 0 (the head) .. stages - 1 (the tail)
    bounds: tuple       # segment boundaries, (0, .., 16): stage s runs segments bounds[s] .. bounds[s + 1] - 1
    peers: tuple        # the upstream stages' addresses (stage 0 first): a stage reads the previous, the tail all
    port: int

    @property
    def stages(self) -> int:
        return len(self.bounds) - 1

    @property
    def is_tail(self) -> bool:
        return self.stage == self.stages - 1

    @property
    def role(self) -> str:
        return TAIL if self.is_tail else (HEAD if self.stage == 0 else f"stage {self.stage}")

    @property
    def segments(self) -> range:
        """The segments this node runs of each span."""
        return range(self.bounds[self.stage], self.bounds[self.stage + 1])

    @property
    def upstream(self) -> range:
        """The segments the stages before this one run."""
        return range(0, self.bounds[self.stage])

    def ctl_port(self, stage: int, rank: int) -> int:
        return self.port + STAGE_PORTS * int(stage) + int(rank)

    def rows_port(self, stage: int, rank: int) -> int:
        """Stage ``stage``'s listener for the rows link of the stage after it."""
        return self.port + STAGE_PORTS * int(stage) + WORLD + int(rank)


def parse_bounds(raw: str) -> tuple:
    """(0, b1, .., 16) from the boundaries ``raw`` ("8", "4,8,12"); ValueError unless strictly increasing in 1..15."""
    try:
        inner = [int(x) for x in raw.split(",")]
    except ValueError:
        inner = []
    if not inner or any(not 0 < b < SEGMENTS for b in inner) or inner != sorted(set(inner)):
        raise ValueError(f"{SPLIT_ENV}={raw!r}: the stages' segment boundaries, increasing in 1..{SEGMENTS - 1} (8: two "
                         "stages of 8 segments; 4,8,12: four of 4)")
    return (0, *inner, SEGMENTS)


def config(environ=os.environ) -> Optional[XnodeConfig]:
    """The launch's cross-node stage (``XNODE_ENV``), None when unset; ValueError naming the variable otherwise."""
    role = environ.get(XNODE_ENV, "").strip().lower()
    if not role:
        return None
    bounds = parse_bounds(environ.get(SPLIT_ENV, "").strip() or str(DEFAULT_SPLIT))
    stages = len(bounds) - 1
    if role == HEAD:
        stage = 0
    elif role == TAIL:
        stage = stages - 1
    elif role.isdigit() and int(role) < stages:
        stage = int(role)
    else:
        raise ValueError(f"{XNODE_ENV}={role!r}: {HEAD} (stage 0), {TAIL} (the last stage, the prefill the requests "
                         f"reach) or a stage index below {stages} ({SPLIT_ENV} makes {stages} stages); unset for a "
                         "one-node prefill")
    peers = tuple(p.strip() for p in environ.get(PEER_ENV, "").split(",") if p.strip())
    if stage > 0 and len(peers) != stages - 1:
        raise ValueError(f"{XNODE_ENV}={role} needs {PEER_ENV}: the {stages - 1} upstream stages' addresses, stage 0 "
                         f"first (got {len(peers)})")
    raw_port = environ.get(PORT_ENV, "").strip() or str(DEFAULT_PORT)
    if not raw_port.isdigit() or not 1024 <= int(raw_port) <= 65535 - STAGE_PORTS * stages:
        raise ValueError(f"{PORT_ENV}={raw_port!r}: a base port in 1024..{65535 - STAGE_PORTS * stages} (stage s, rank r "
                         f"at base + {STAGE_PORTS} s + r)")
    return XnodeConfig(stage=stage, bounds=bounds, peers=peers, port=int(raw_port))


def config_problems(server_args, environ=os.environ) -> list:
    """launch.launch_problems' share: a cross-node stage only on a PD prefill; the stages that take no requests skip
    the server's warm-up; a tail with a decode needs the merge."""
    try:
        cfg = config(environ)
    except ValueError as exc:
        return [str(exc)]
    if cfg is None:
        return []
    problems = []
    mode = str(getattr(server_args, "disaggregation_mode", "null") or "null")
    if mode != "prefill":
        problems.append(f"{XNODE_ENV}={cfg.role} on a {mode} launch: a cross-node stage is a PD prefill "
                        "(--disaggregation-mode prefill)")
    backend = str(getattr(server_args, "disaggregation_transfer_backend", "") or "")
    if cfg.is_tail and backend != "fake" and not merge_on(environ):
        problems.append(f"{XNODE_ENV}={TAIL} with --disaggregation-transfer-backend {backend} and {MERGE_ENV}=0: the "
                        "tail's caches would not hold the other stages' layers, so its KV handoff would send stale "
                        f"pages; merge them ({MERGE_ENV}=1, the default) or serve the tail on the fake backend (no "
                        "decode)")
    lo, hi = cfg.port, cfg.port + STAGE_PORTS * (cfg.stages - 1)
    for name in ("port", "disaggregation_bootstrap_port"):
        value = getattr(server_args, name, None)
        if value is not None and lo <= int(value) < hi:
            problems.append(f"--{name.replace('_', '-')} {value} lies in the cross-node stages' ports {lo}..{hi - 1} "
                            f"({PORT_ENV}={cfg.port}, {cfg.stages} stages); move one of them")
    if not cfg.is_tail and not getattr(server_args, "skip_server_warmup", False):
        problems.append(f"{XNODE_ENV}={cfg.role} without --skip-server-warmup: the stage's scheduler serves the tail's "
                        "spans from its idle loop, so its own warm-up request would never be scheduled")
    return problems


def slots(stages: int) -> int:
    """Landing slots a rank holds: a stage runs at most ``depth`` (N - 1) spans ahead of the tail, so N slots."""
    return max(SLOTS, int(stages))


def timeout_s(environ=os.environ) -> float:
    raw = environ.get(TIMEOUT_ENV, "").strip()
    return float(raw) if raw else DEFAULT_TIMEOUT_S


def crc_on(environ=os.environ) -> bool:
    return environ.get(CRC_ENV, "1").strip() != "0"


def merge_on(environ=os.environ) -> bool:
    return environ.get(MERGE_ENV, "1").strip() != "0"


def span_page(msg: dict) -> int:
    """The SGLang page a span writes: its chunk's entry of the page table (a resume span's start's chunk)."""
    start = msg["cached"] if msg["start"] is None else msg["start"]
    return int(np.asarray(msg["ptab"]).reshape(-1)[int(start) // CHUNK])


def merge_blocks(segments: range, page: int, slot: int, rank: int, prompt_end: bool, npage: int, rpd: int) -> list:
    """The (cache key, byte offset) of each 256 KiB block a stage running ``segments`` merges into the tail's caches
    for a span: its global layers' K / V store blocks of page ``page`` (global layer g of segment g; kst / vst are [16,
    NPAGE, 1024, 128]) and, at the prompt's last span on the ranks of the slot's device (slot g on device g % 16, ring
    slot g // 16), its local layers' ring blocks (local layers 3 s .. 3 s + 2 of segment s; kr / vr are [48, RPD, 1024,
    128])."""
    if not 0 < int(page) < int(npage):
        raise ValueError(f"a span of page {page}: the stores hold pages 1..{npage - 1}")
    out = [(key, (g * int(npage) + int(page)) * BLOCK_BYTES) for key in ("kst", "vst") for g in segments]
    if prompt_end and int(rank) // POSITIONS == int(slot) % DEVICES:
        rs = int(slot) // DEVICES
        if not 0 <= rs < int(rpd):
            raise ValueError(f"slot {slot}: ring slot {rs} past the rings' {rpd}")
        out += [(key, (l * int(rpd) + rs) * BLOCK_BYTES) for key in ("kr", "vr")
                for l in range(3 * segments.start, 3 * segments.stop)]
    return out


# --------------------------------------------------------------------------------------------- span descriptions
def span_message(step: int, ids, *, cached: int, slot: int, ptab, tier: int, T: int, start=None, src: int = 0,
                 prompt_end: bool = False) -> dict:
    """The description of one forward span the tail sends the head: every argument of ErgoRuntime._chunk_inputs, and
    whether it is the prompt's last span (the head then merges the slot's rings)."""
    ptab = np.ascontiguousarray(ptab, np.int32)
    return {"step": int(step), "ids": np.ascontiguousarray(np.asarray(ids).reshape(-1), np.int64),
            "cached": int(cached), "slot": int(slot), "ptab": ptab, "tier": int(tier), "T": int(T),
            "start": None if start is None else int(start), "src": int(src), "prompt_end": bool(prompt_end)}


def span_inputs(msg: dict) -> tuple:
    """(ids, kwargs of ErgoRuntime._chunk_inputs) of a span description."""
    kw = {"cached": msg["cached"], "slot": msg["slot"], "ptab": msg["ptab"], "tier": msg["tier"], "T": msg["T"],
          "start": msg["start"], "src": msg["src"]}
    return msg["ids"], kw


def span_difference(a: dict, b: dict) -> str:
    """What differs between two span descriptions (their steps aside): the keys, and a page table's differing
    entries as (chunk, a's page, b's page)."""
    out = []
    for k in sorted((set(a) | set(b)) - {"step"}):
        x, y = a.get(k), b.get(k)
        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and x.shape == y.shape:
            if not np.array_equal(x, y):
                at = np.flatnonzero(x.reshape(-1) != y.reshape(-1))
                out.append(f"{k}{[(int(i), int(x.reshape(-1)[i]), int(y.reshape(-1)[i])) for i in at[:4]]}"
                           if k == "ptab" else f"{k}({len(at)} differ)")
        elif isinstance(x, np.ndarray) or isinstance(y, np.ndarray) or x != y:
            out.append(f"{k}({x!r} vs {y!r})" if not isinstance(x, np.ndarray) else f"{k}(shape)")
    return ", ".join(out)


def span_chunk(msg: dict) -> int:
    """The chunk (page-table entry) a span writes."""
    start = msg["cached"] if msg["start"] is None else msg["start"]
    return int(start) // CHUNK


def check_description(pending: dict, msg: dict) -> None:
    """A new lookahead description against the ones still pending (``pending``: chunk -> the page it was described
    onto): it must name every pending chunk's page as described (a description is immutable once sent: the stages
    already wrote that chunk's KV there) and must not write a page a pending description owns. 3 stages
    (depth 2): a re-guess shifted the fresh guesses to [Q, P1] while forward A (chunk k + 1) was pending on P1, so forward
    B (chunk k + 2) was described onto P1; the stages wrote chunk k + 2 over chunk k + 1 there (and merged it into the
    tail's page), A still hit, and every later chunk read the overwritten KV. ValueError otherwise."""
    ptab = np.asarray(msg["ptab"]).reshape(-1)
    for chunk, page in pending.items():
        if int(ptab[chunk]) != int(page):
            raise ValueError(f"a lookahead description names page {int(ptab[chunk])} for chunk {chunk}, described "
                             f"onto page {page} while it is pending")
    chunk, page = span_chunk(msg), span_page(msg)
    if chunk in pending:
        raise ValueError(f"chunk {chunk} is described ahead already (onto page {pending[chunk]})")
    if page in set(pending.values()):
        raise ValueError(f"a lookahead description of chunk {chunk} writes page {page}, which a pending description "
                         "owns")


def same_span(a: dict, b: dict) -> bool:
    """Whether two span descriptions describe the same work (their steps aside)."""
    keys = set(a) | set(b)
    keys.discard("step")
    for k in keys:
        x, y = a.get(k), b.get(k)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not (isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and x.shape == y.shape
                    and np.array_equal(x, y)):
                return False
        elif x != y:
            return False
    return True


# ------------------------------------------------------------------------------------------------- the TCP framing
_HDR = struct.Struct("!4sQ")


def send_msg(sock, tag: bytes, obj) -> None:
    data = pickle.dumps(obj, protocol=5)
    sock.sendall(_HDR.pack(tag, len(data)) + data)


def _recv_exact(sock, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("the cross-node peer closed the connection")
        got += k
    return bytes(buf)


def recv_msg(sock) -> tuple:
    tag, n = _HDR.unpack(_recv_exact(sock, _HDR.size))
    return tag, pickle.loads(_recv_exact(sock, n))


def check_hello(mine: dict, theirs: dict) -> list:
    """What differs between two stages' hellos (protocol, rank, cache geometry, bounds, kernel digest, slots, merge)."""
    keys = ("protocol", "rank", "geo", "bounds", "digest", "slot_bytes", "slots", "merge")
    return [f"{k}: here {mine.get(k)!r}, peer {theirs.get(k)!r}" for k in keys if mine.get(k) != theirs.get(k)]


# ------------------------------------------------------------------------------------------- the NIXL host arena
class Arena:
    """A rank's host slots in one anonymous mapping, registered with a NIXL agent of its own (LIBFABRIC, the PD roles'
    backend): ``SLOTS`` landing slots (the previous stage WRITEs into them), then ``SLOTS`` send slots."""

    POLL_S, MAX_POLL_S = 0.00005, 0.001

    def __init__(self, name: str, slots: int = SLOTS, slot_bytes: int = ROWS_BYTES, backend: Optional[str] = None):
        import ctypes

        self.slots, self.slot_bytes = int(slots), int(slot_bytes)
        self._map = mmap.mmap(-1, 2 * self.slots * self.slot_bytes)
        self.buf = np.frombuffer(self._map, dtype=np.uint8)
        self.buf[:] = 0     # touch every page before registration
        self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self._map))
        self.backend = backend or os.environ.get("SGLANG_DISAGGREGATION_NIXL_BACKEND", "LIBFABRIC")
        from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

        self.name = f"ergo-xnode-{name}-{os.getpid()}-{os.urandom(3).hex()}"
        self.agent = nixl_agent(self.name, nixl_agent_config(backends=[self.backend], enable_listen_thread=False,
                                                             sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW))
        self._reg = self.agent.get_reg_descs([(self.addr, 2 * self.slots * self.slot_bytes, 0, "")], "DRAM")
        self.agent.register_memory(self._reg, backends=[self.backend])
        self.peers = {}     # peer agent name -> the remote handle add_remote_agent gave

    def landing(self, step: int) -> np.ndarray:
        k = int(step) % self.slots
        return self.buf[k * self.slot_bytes:(k + 1) * self.slot_bytes]

    def sending(self, step: int) -> np.ndarray:
        k = self.slots + int(step) % self.slots
        return self.buf[k * self.slot_bytes:(k + 1) * self.slot_bytes]

    def metadata(self) -> bytes:
        return self.agent.get_agent_metadata()

    def connect(self, name: str, metadata: bytes) -> str:
        """Add a peer's agent (once per name, a tail that is also the next stage hellos twice); its name."""
        if name not in self.peers:
            self.peers[name] = self.agent.add_remote_agent(metadata)
        return name

    def register_vram(self, regions: dict, dev: int) -> None:
        """Register device regions {key: (address, bytes)} of core ``dev`` with this agent (before ``metadata``)."""
        regs = self.agent.get_reg_descs([(int(a), int(n), int(dev), "") for a, n in regions.values()], "VRAM")
        self.agent.register_memory(regs, backends=[self.backend])

    def write(self, peer: str, step: int, remote_addr: int, deadline_s: float) -> None:
        """WRITE the send slot of ``step`` into the peer's landing slot of ``step`` (its arena at ``remote_addr``);
        returns once NIXL reports it DONE."""
        k = int(step) % self.slots
        self._wait(peer, np.array([(self.addr + (self.slots + k) * self.slot_bytes, self.slot_bytes, 0)], np.int64),
                   np.array([(int(remote_addr) + k * self.slot_bytes, self.slot_bytes, 0)], np.int64), "DRAM",
                   deadline_s, f"rows of step {step}")

    def write_vram(self, peer: str, local: list, remote: list, deadline_s: float) -> None:
        """WRITE device blocks [(address, bytes, core)] into the peer's [(address, bytes, core)]; returns once DONE."""
        self._wait(peer, np.array(local, dtype=np.int64), np.array(remote, dtype=np.int64), "VRAM", deadline_s,
                   f"{len(local)} KV blocks")

    def _wait(self, peer: str, local, far, kind: str, deadline_s: float, what: str) -> None:
        local = self.agent.get_xfer_descs(local, kind)
        far = self.agent.get_xfer_descs(far, kind)
        handle = self.agent.initialize_xfer("WRITE", local, far, self.peers[peer])
        try:
            state = self.agent.transfer(handle)
            t0, poll = time.monotonic(), self.POLL_S
            while state == "PROC":
                if time.monotonic() - t0 > deadline_s:
                    raise TimeoutError(f"cross-node WRITE of {what} not DONE after {deadline_s:.0f} s")
                time.sleep(poll)
                poll = min(2 * poll, self.MAX_POLL_S)
                state = self.agent.check_xfer_state(handle)
            if state != "DONE":
                raise RuntimeError(f"cross-node WRITE of {what} ended {state}")
        finally:
            try:
                self.agent.release_xfer_handle(handle)
            except Exception:  # noqa: BLE001 - a handle still in flight after a timeout
                pass


# ----------------------------------------------------------------------------------------------------- the stages
def _listen(port: int):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", int(port)))
    sock.listen(1)
    return sock


def _dial(host: str, port: int, timeout: float):
    deadline = time.monotonic() + timeout
    while True:
        try:
            sock = socket.create_connection((host, int(port)), timeout=10)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(2)
    sock.settimeout(timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


class _Stage:
    """One rank's end of the pipeline: its NIXL arena, the rows link from the previous stage, the KV regions."""

    def __init__(self, cfg: XnodeConfig, rank: int, hello: dict, arena: Optional[Arena] = None, kv=None):
        self.cfg, self.rank = cfg, int(rank)
        self.timeout = timeout_s()
        self.crc = crc_on()
        self._arena = arena
        # the KV merge: () -> ({key: (device address, bytes)} of this rank's caches, its core), None without it
        self._kv = kv
        self.kv_regions, self.kv_dev = None, 0
        self.up = None      # the rows link from the previous stage (its socket), None on the head
        self.hello = dict(hello, protocol=PROTOCOL, rank=self.rank, bounds=tuple(cfg.bounds), slot_bytes=ROWS_BYTES,
                          slots=slots(cfg.stages), merge=kv is not None)

    @property
    def arena(self) -> Arena:
        if self._arena is None:
            self._arena = Arena(f"s{self.cfg.stage}r{self.rank}", slots=slots(self.cfg.stages))
        return self._arena

    def _register_kv(self) -> None:
        if self._kv is not None and self.kv_regions is None:
            self.kv_regions, self.kv_dev = self._kv()
            self.arena.register_vram(self.kv_regions, self.kv_dev)

    def _check(self, theirs: dict, what: str) -> None:
        problems = check_hello(self.hello, theirs)
        if problems:
            raise RuntimeError(f"the cross-node prefill's {what} differs: " + "; ".join(problems))

    def _hello_out(self, **extra) -> dict:
        return dict(self.hello, agent=self.arena.metadata(), name=self.arena.name, addr=self.arena.addr,
                    stage=self.cfg.stage, **extra)

    def _connect_up(self) -> None:
        """The rows link to the previous stage (whose rows WRITE into this rank's landing slots)."""
        s = self.cfg.stage - 1
        sock = _dial(self.cfg.peers[s], self.cfg.rows_port(s, self.rank), self.timeout)
        send_msg(sock, b"HELO", self._hello_out())
        tag, theirs = recv_msg(sock)
        if tag != b"OKAY":
            raise RuntimeError(f"cross-node {self.cfg.role} rank {self.rank}: stage {s} answered {tag!r}")
        self._check(theirs, f"stage {s}")
        self.up = sock

    def await_rows(self, step: int) -> np.ndarray:
        """The previous stage's rows of span ``step`` ([128, 8192] fp32, a copy of the landed slot)."""
        tag, msg = recv_msg(self.up)
        if tag == b"FAIL":
            raise RuntimeError(f"cross-node stage {self.cfg.stage - 1} rank {self.rank} failed: {msg.get('cause')}")
        if tag != b"LAND" or msg["step"] != step:
            raise RuntimeError(f"cross-node {self.cfg.role} rank {self.rank}: {tag!r} {msg.get('step')} while waiting "
                               f"for span {step}")
        slot = self.arena.landing(step)
        if msg.get("crc") is not None and self.crc and zlib.crc32(slot) != msg["crc"]:
            raise RuntimeError(f"cross-node {self.cfg.role} rank {self.rank}: span {step}'s rows landed with another "
                               "crc32")
        self.landed = msg
        return slot.copy().view(np.float32).reshape(ROWS_SHAPE)


class Upstream(_Stage):
    """The head or a middle stage of rank ``rank`` (the module docstring): ``follow`` runs the next span the tail
    describes, on its embedding rows (the head) or the previous stage's rows."""

    def __init__(self, cfg: XnodeConfig, rank: int, hello: dict, run_span, arena: Optional[Arena] = None, kv=None):
        super().__init__(cfg, rank, hello, arena, kv)
        self._run_span = run_span   # (ids, kwargs, rows or None) -> (rows device tensor, launch event, keep-alive)
        self.ctl_listener = _listen(cfg.ctl_port(cfg.stage, self.rank))
        self.rows_listener = _listen(cfg.rows_port(cfg.stage, self.rank))
        self.ctl = self.down = None
        self.tail_name = self.tail_kv = self.down_name = self.down_addr = None
        self._sends: "queue.Queue" = queue.Queue()
        self._failed: Optional[str] = None
        self.spans = 0

    def _accept(self, listener, what: str) -> tuple:
        listener.settimeout(None)
        sock, addr = listener.accept()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        tag, theirs = recv_msg(sock)
        if tag != b"HELO":
            raise RuntimeError(f"cross-node {self.cfg.role} rank {self.rank}: {tag!r} before the {what}'s hello")
        self._check(theirs, what)
        return sock, addr, theirs

    def _connect(self) -> None:
        # the previous stage's rows link first, then the tail's control connection, then the next stage's rows link:
        # the tail dials the stages in order, each stage dials its predecessor before it answers the tail
        if self.cfg.stage > 0:
            self._connect_up()
        self._register_kv()
        sock, addr, theirs = self._accept(self.ctl_listener, "tail")
        self.tail_name = self.arena.connect(theirs["name"], theirs["agent"])
        self.tail_kv = theirs.get("kv")
        send_msg(sock, b"OKAY", self.hello)
        self.ctl = sock
        sock, _, theirs = self._accept(self.rows_listener, f"stage {self.cfg.stage + 1}")
        self.down_name = self.arena.connect(theirs["name"], theirs["agent"])
        self.down_addr = int(theirs["addr"])
        send_msg(sock, b"OKAY", self.hello)
        self.down = sock
        threading.Thread(target=self._sender, name="ergo-xnode-send", daemon=True).start()
        logger.info("[ergo] xnode %s rank %d: tail %s connected (segments %d..%d)", self.cfg.role, self.rank, addr[0],
                    self.cfg.segments.start, self.cfg.segments.stop - 1)

    def follow(self) -> None:
        """Run the next span the tail describes (blocks until one arrives): one span a call, so every rank of the stage
        runs span k in its k-th call and their host collectives stay in step."""
        if self.ctl is None:
            self._connect()
        if self._failed:
            raise RuntimeError(f"cross-node {self.cfg.role} rank {self.rank}: {self._failed}")
        tag, msg = recv_msg(self.ctl)
        if tag != b"SPAN":
            raise RuntimeError(f"cross-node {self.cfg.role} rank {self.rank}: unexpected {tag!r}")
        t0 = time.monotonic()
        rows = self.await_rows(msg["step"]) if self.up is not None else None
        ids, kw = span_inputs(msg)
        out, event, held = self._run_span(ids, kw, rows)
        self._sends.put((msg, out, event, held, t0, time.monotonic()))
        self.spans += 1

    def _sender(self) -> None:
        from sglang_neuron.backend import device_io

        while True:
            msg, rows, event, held, t0, t1 = self._sends.get()
            step = msg["step"]
            try:
                host = device_io.readback_many([rows], event)[0]
                t2 = time.monotonic()
                arr = np.ascontiguousarray(host.numpy()).reshape(-1).view(np.uint8)
                if arr.nbytes != ROWS_BYTES:
                    raise RuntimeError(f"the stage's rows are {tuple(host.shape)} {host.dtype}, not {ROWS_SHAPE} fp32")
                slot = self.arena.sending(step)
                slot[:] = arr
                crc = zlib.crc32(slot) if self.crc else None
                self.arena.write(self.down_name, step, self.down_addr, self.timeout)
                t3 = time.monotonic()
                blocks = self._merge(msg) if self.kv_regions is not None else 0
                t4 = time.monotonic()
                del held, rows, host
                send_msg(self.down, b"LAND", {"step": step, "crc": crc, "blocks": blocks,
                                              "ms": [round((t - t0) * 1e3, 2) for t in (t1, t2, t3, t4)]})
            except Exception as exc:  # noqa: BLE001 - the next stage fails the forward with the cause
                self._failed = f"span {step}: {type(exc).__name__}: {exc}"
                logger.exception("[ergo] xnode %s rank %d: span %d failed", self.cfg.role, self.rank, step)
                try:
                    send_msg(self.down, b"FAIL", {"step": step, "cause": self._failed})
                except Exception:  # noqa: BLE001
                    pass
                return

    def _merge(self, msg: dict) -> int:
        """WRITE this rank's share of the span's KV blocks (``merge_blocks``) into the tail's caches; their count."""
        geo = self.hello["geo"]
        npage, rpd = int(geo[2]), int(geo[3])
        blocks = merge_blocks(self.cfg.segments, span_page(msg), msg["slot"], self.rank, msg.get("prompt_end", False),
                              npage, rpd)
        far, dev = self.tail_kv["regions"], int(self.tail_kv["dev"])
        local = [(self.kv_regions[key][0] + off, BLOCK_BYTES, self.kv_dev) for key, off in blocks]
        remote = [(int(far[key][0]) + off, BLOCK_BYTES, dev) for key, off in blocks]
        self.arena.write_vram(self.tail_name, local, remote, self.timeout)
        return len(blocks)


# kept for the two-stage names
Head = Upstream


class Tail(_Stage):
    """The tail stage of rank ``rank``: ``send_span`` describes a span to every other stage, ``await_rows`` takes the
    previous stage's rows."""

    def __init__(self, cfg: XnodeConfig, rank: int, hello: dict, arena: Optional[Arena] = None, kv=None):
        super().__init__(cfg, rank, hello, arena, kv)
        self.merges = kv is not None    # the other stages merge their layers' KV into this node's caches
        self.ctls = []
        self.step = 0
        self.last = {}
        self.specs = []                 # [(step, description)] of the forwards described ahead (``prefetch``), oldest first
        self.depth = lookahead_depth(cfg)   # how many forwards are described ahead at most
        self.stats = {"hit": 0, "miss": 0}
        self.prefetches = 0
        self.guess_note = {}            # step -> how its page was guessed (rank 0's miss log)
        self.note = None                # the next prefetch's guess note (the runtime's next_pages call)

    @property
    def sock(self):
        return self.ctls[0] if self.ctls else None

    def _connect(self) -> None:
        self._register_kv()     # before the metadata: the other stages WRITE into these regions
        kv = None if self.kv_regions is None else {"regions": self.kv_regions, "dev": self.kv_dev}
        for s in range(self.cfg.stages - 1):
            sock = _dial(self.cfg.peers[s], self.cfg.ctl_port(s, self.rank), self.timeout)
            send_msg(sock, b"HELO", self._hello_out(kv=kv))
            tag, theirs = recv_msg(sock)
            if tag != b"OKAY":
                raise RuntimeError(f"cross-node tail rank {self.rank}: stage {s} answered {tag!r}")
            self._check(theirs, f"stage {s}")
            self.ctls.append(sock)
        self._connect_up()
        logger.info("[ergo] xnode tail rank %d: stages %s up (bounds %s)", self.rank, list(self.cfg.peers),
                    list(self.cfg.bounds))

    def send_span(self, ids, **kw) -> int:
        """Describe a span to the other stages (or take the one described ahead, if it is this span); its step."""
        msg = span_message(-1, ids, **kw)
        if self.specs:
            step, ahead = self.specs.pop(0)
            if same_span(ahead, msg):
                self.stats["hit"] += 1
                return step
            self.stats["miss"] += 1
            if self.rank == 0:
                logger.info("[ergo] xnode lookahead miss %d: ahead vs this forward: %s; guessed with %s",
                            self.stats["miss"], span_difference(ahead, msg), self.guess_note.get(step))
            self.await_rows(step)       # the stages computed other spans: their rows are dropped
            for later, _ in self.specs:
                self.await_rows(later)
            self.specs = []
        return self._send(msg)

    @property
    def ahead(self) -> int:
        """Forwards described ahead and not taken yet."""
        return len(self.specs)

    def pending(self) -> dict:
        """chunk -> page of every forward described ahead and not taken yet (immutable: ``check_description``)."""
        return {span_chunk(msg): span_page(msg) for _, msg in self.specs}

    def prefetch(self, ids, **kw) -> Optional[int]:
        """Describe a later forward's span ahead (the module docstring's lookahead), after those already described;
        None when ``depth`` are pending. The description must keep every pending one's page and write none of them
        (``check_description``, ValueError)."""
        if len(self.specs) >= self.depth:
            return None
        msg = span_message(-1, ids, **kw)
        check_description(self.pending(), msg)
        step = self._send(msg)
        self.specs.append((step, msg))
        self.prefetches += 1
        if self.note is not None:
            self.guess_note = {k: v for k, v in self.guess_note.items() if k > step - 64}
            self.guess_note[step] = self.note
        return step

    def _send(self, msg: dict) -> int:
        if not self.ctls:
            self._connect()
        step = self.step
        self.step += 1
        msg["step"] = step
        self.last = {"step": step, "t_send": time.monotonic()}
        for sock in self.ctls:
            send_msg(sock, b"SPAN", msg)
        return step

    def await_rows(self, step: int) -> np.ndarray:
        rows = super().await_rows(step)
        if self.last.get("step") == step:
            self.last.update(t_landed=time.monotonic(), head_ms=self.landed.get("ms"))
        return rows


NEXT_PAGES_NOTE = {"note": None}


def next_pages(allocator, n: int, tree_cache=None) -> list:
    """The ``n`` pages SGLang's paged allocator hands out next, one page an allocation (the lookahead's guesses): its
    free list in order, then the staged pages sorted (an allocation merges and sorts free and staged pages only when the
    free list is shorter than its own pages, one: mem_cache.allocator.alloc_extend). When those are fewer than n + 1,
    the radix tree's least recently used pages are evicted now (``tree_cache``: what the allocations would evict anyway,
    a chunk earlier). Fewer than ``n`` when the pool cannot give them."""
    import torch

    free = allocator.free_pages
    staged = list(getattr(allocator, "staged_pages", None) or ())
    have = len(free) + sum(int(p.numel()) for p in staged)
    NEXT_PAGES_NOTE["note"] = f"free {len(free)} staged {have - len(free)}"
    # SGLang's paged extend asks the tree for the chunk's pages plus one page a request (storage.take_extend:
    # conservative_num_tokens = num_tokens + bs * page_size) before it allocates: with fewer than n + 1 pages free and
    # staged it evicts one more least recently used page first, a lower id that the sorted merge hands out before the
    # guess (2 stages, full pool: free 0 staged 1, guessed 128, got 127, every forward)
    if have < n + 1 and tree_cache is not None:
        from sglang.srt.mem_cache.common import evict_from_tree_cache

        # the call evicts until the allocator can serve the tokens asked (allocator.evict_to_free_tokens: shortfall =
        # num_tokens - available_size): ask for every page named plus that headroom page, not the deficit (which
        # evicts nothing when some pages are free; 3 stages: guessed 97, got 96)
        evict_from_tree_cache(tree_cache, (n + 1) * int(getattr(allocator, "page_size", CHUNK)))
        free = allocator.free_pages
        staged = list(getattr(allocator, "staged_pages", None) or ())
        NEXT_PAGES_NOTE["note"] += (f", evicted to free {len(free)} staged "
                                    f"{sum(int(p.numel()) for p in staged)}")
    if len(free) < n and staged and getattr(allocator, "queue_staged", lambda: False)():
        # the guesses past the free list: the staged pages, queued behind it now (allocator.queue_staged) so the
        # allocations hand them out in this order. Left staged, a page the next lookahead evicts (a lower id) would
        # join the merge an allocation makes when the list runs out, sort ahead of a described page and move it: on a
        # full pool the lookahead then stopped extending every third forward (3 stages: 47.6 s vs 37.9 s
        # fresh) or missed
        free = allocator.free_pages
        staged = []
    # one page an allocation: the free list first; the staged pages join it, sorted, at the allocation that finds it
    # short (alloc_extend merges only then)
    head = [int(p) for p in free[:n]]
    if len(head) == n or not staged:
        return head
    return head + [int(p) for p in torch.sort(torch.cat(staged))[0][:n - len(head)]]


def lookahead_depth(cfg: XnodeConfig, environ=os.environ) -> int:
    """N - 1 forwards ahead, or the debug knob ``DEPTH_ENV`` clamped to 1..N - 1."""
    full = cfg.stages - 1
    raw = environ.get(DEPTH_ENV, "").strip()
    return full if not raw else max(1, min(full, int(raw)))


def misguess(tail: Tail, environ=os.environ) -> bool:
    """The test knob ``MISGUESS_ENV``: a file holding k makes every k-th lookahead guess a wrong page."""
    path = environ.get(MISGUESS_ENV, "").strip()
    if not path:
        return False
    try:
        k = int(open(path).read().strip() or 0)
    except (OSError, ValueError):
        return False
    return k > 0 and (tail.prefetches + 1) % k == 0


# --------------------------------------------------------------------------------------------- the runtime's side
HEAD_LINK = {"link": None}


def attach(runtime) -> Optional[_Stage]:
    """The prefill runtime's stage (``runtime`` an ErgoRuntime of a PD prefill), None without a cross-node role."""
    cfg = config()
    if cfg is None:
        return None
    from sglang_neuron.models.ergo.serve import layout as L

    geo = runtime._ergo_geo
    hello = {"geo": (int(geo.nslot), int(geo.context), int(geo.npage), int(geo.rpd)), "digest": L.kernel_digest()}
    rank = runtime._ergo_rank

    def kv():
        from sglang_neuron.backend.device_io import device_address

        caches = runtime.model_graph.caches
        regions = {}
        for key in MERGE_KEYS:
            t = caches[key]
            if not t.is_contiguous():
                raise ValueError(f"the Ergo cache {key} {tuple(t.shape)} is not contiguous")
            regions[key] = (device_address(t), t.numel() * t.element_size())
        return regions, int(getattr(runtime.model_runner, "gpu_id", 0))

    kv = kv if merge_on() else None
    if cfg.is_tail:
        return Tail(cfg, rank, hello, kv=kv)

    def run_span(ids, kw, rows):
        import torch

        from sglang_neuron.backend.device_io import upload_many
        from sglang_neuron.model_executor.runtime_init import neuron_device

        chunk = runtime._chunk_inputs(ids, embed=rows is None, **kw)
        h = chunk["h"] if rows is None else upload_many([torch.from_numpy(rows)], neuron_device())[0]
        held = [chunk, h]
        event = None
        for s in cfg.segments:
            kwargs = runtime._segment_kwargs(s, h, chunk)
            out, event = runtime._submit(kwargs, phase="prefill")
            held.append(kwargs)
            h = out["rows"]
        return h, event, held

    stage = Upstream(cfg, rank, hello, run_span, kv=kv)
    HEAD_LINK["link"] = stage
    return stage


def on_idle(original, scheduler, *args, **kwargs):
    """AROUND Scheduler.on_idle on a stage before the tail: run the tail's next span first (blocks until it arrives)."""
    stage = HEAD_LINK["link"]
    if stage is not None:
        stage.follow()
    return original(scheduler, *args, **kwargs)


def run_batch(original, scheduler, batch, *args, **kwargs):
    """AROUND Scheduler.run_batch on a tail: keep the batch's requests by rid (the lookahead reads their prompts)."""
    SCHEDULER["scheduler"] = scheduler
    for req in getattr(batch, "reqs", None) or ():
        REQS.pop(req.rid, None)
        REQS[req.rid] = req
    while len(REQS) > REQS_KEPT:
        REQS.pop(next(iter(REQS)))
    return original(scheduler, batch, *args, **kwargs)


def register_hooks(registry, around) -> None:
    """The idle hook of a stage before the tail, the tail's request note."""
    cfg = config()
    if cfg is None:
        return
    from sglang_neuron.sglang_patches import source_guard

    if not cfg.is_tail:
        source_guard.check_targets(_TARGETS_MD5, __name__)
        registry.register(".".join(ON_IDLE), on_idle, around)
    else:
        source_guard.check_targets(_TAIL_TARGETS_MD5, __name__)
        registry.register(".".join(RUN_BATCH), run_batch, around)


# ------------------------------------------------------------------------------------------------- a transport probe
def _probe_rank(stage: int, bounds: tuple, peers: tuple, rank: int, port: int, reps: int, out) -> None:
    """One rank of ``probe``: the TCP + NIXL path with random rows and no device (each stage forwards the rows it
    landed, the head its own)."""
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
    if "FI_EFA_IFACE" not in os.environ:   # as a served rank: its device's EFA interface (runtime_init)
        try:
            from sglang_neuron.utils.hardware_config import get_efa_interface

            os.environ["FI_EFA_IFACE"] = get_efa_interface(rank, list(range(WORLD)))
        except Exception:  # noqa: BLE001 - a node without EFA: libfabric picks
            pass
    import torch

    cfg = XnodeConfig(stage=stage, bounds=bounds, peers=peers, port=port)
    hello = {"geo": (0, 0, 0, 0), "digest": "probe"}
    rows = np.random.default_rng(rank).standard_normal(ROWS_SHAPE, dtype=np.float32)
    if not cfg.is_tail:
        node = Upstream(cfg, rank, hello, lambda ids, kw, got: (torch.from_numpy(rows if got is None else got),
                                                                None, None))
        try:
            while True:     # until the tail closes its end
                node.follow()
        except ConnectionError:
            pass
        out.put((rank, []))
        return
    tail = Tail(cfg, rank, hello)
    times = []
    try:
        for i in range(reps):
            t0 = time.monotonic()
            step = tail.send_span(np.arange(16384), cached=0, slot=0, ptab=np.zeros((64, 1), np.int32), tier=1,
                                  T=16384)
            got = tail.await_rows(step)
            times.append(((time.monotonic() - t0) * 1e3, tail.last.get("head_ms")))
            if not np.array_equal(got, rows):
                raise RuntimeError(f"probe rank {rank} step {step}: rows differ")
    except Exception as exc:  # noqa: BLE001 - reported by the parent
        times.append((float("nan"), f"{type(exc).__name__}: {exc}"))
    out.put((rank, times))


def probe(stage: int, bounds: tuple, peers: tuple, port: int, ranks: int, reps: int) -> None:
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=_probe_rank, args=(stage, bounds, peers, r, port, reps, out)) for r in range(ranks)]
    for p in procs:
        p.start()
    res = {}
    while len(res) < len(procs) and (any(p.is_alive() for p in procs) or not out.empty()):
        try:
            rank, times = out.get(timeout=5)
            res[rank] = times
        except queue.Empty:
            pass
    for p in procs:
        p.join()
    died = {r: p.exitcode for r, p in enumerate(procs) if p.exitcode}
    if died:
        print(f"[xnode probe] stage {stage}: {len(died)} ranks exited abnormally, e.g. {sorted(died.items())[:4]}",
              flush=True)
    for r in range(ranks):
        res.setdefault(r, [(float("nan"), "no result")])
    if stage == len(bounds) - 2:
        bad = {r: t[-1][1] for r, t in res.items() if t and t[-1][0] != t[-1][0]}
        if bad:
            print(f"[xnode probe] {len(bad)} ranks failed, e.g. {sorted(bad.items())[:2]}", flush=True)
        for i in range(reps):
            step = [res[r][i] for r in range(ranks) if len(res[r]) > i and res[r][i][0] == res[r][i][0]]
            if not step:
                break
            rt = sorted(t for t, _ in step)
            print(f"[xnode probe] step {i}: {len(step)} ranks x {ROWS_BYTES >> 20} MiB through {len(bounds) - 1} "
                  f"stages, round trip max {rt[-1]:.1f} median {rt[len(rt) // 2]:.1f} ms", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="cross-node rows transport probe (no device)")
    ap.add_argument("stage", help="head, tail or a stage index")
    ap.add_argument("--split", default=str(DEFAULT_SPLIT))
    ap.add_argument("--peers", default="", help="the upstream stages' addresses, stage 0 first")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--ranks", type=int, default=WORLD)
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    c = config({XNODE_ENV: a.stage, SPLIT_ENV: a.split, PEER_ENV: a.peers, PORT_ENV: str(a.port)})
    probe(c.stage, c.bounds, c.peers, c.port, a.ranks, a.reps)
