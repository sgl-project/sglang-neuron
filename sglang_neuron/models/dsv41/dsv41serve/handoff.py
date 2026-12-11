"""DSv4.1 PD KV hand-off over NIXL (LIBFABRIC / EFA), milestone 1: host bounce, DRAM to DRAM.

Registered by sglang_neuron/sglang_patches/kernel_kv_handoff (ModelSpec.kv_handoff = "dsv41serve.handoff"): AROUND
hooks on upstream's NIXL KV manager, DECODE_HOOKS / PREFILL_HOOKS below.

Data path (dsv41serve/stage.py layout, the same on both sides):
  prefill rank 0's host staging file /dev/shm/dsv41_pstage, record s (filled by the prefill runtime at the request's
  last chunk) --one NIXL WRITE of Stage.push_spans (data), then one WRITE of meta--> the decode node's
  /dev/shm/dsv41_dstage, record q = the request's GK slot (registered as NIXL DRAM by decode rank 0, which every decode
  rank maps).

Rank mapping: upstream's (prefill and decode run the same attention TP size, 64): decode rank R <- prefill rank R, one
response each. Only the pair (prefill 0, decode 0) moves data; every other pair concludes with no KV (send_kvcache
returns None), aux (the first token) and status as upstream. Ordering: prefill rank 0's transfer worker awaits every
handle of the room (data, meta, aux) before it concludes, and the decode's transfer poll is all-reduced over its ranks,
so no decode rank sees the room done before the record (meta last) has landed.

Destination encoding (decode -> prefill, in dst_kv_indices): every entry = CODE(slot, rows_from) = slot << 20 |
rows_from >> 1 (int32; slot < 16, rows_from even and <= 2^21 - 2), so any chunk's slice of it carries the slot.

Prefill runtime interface (prefill rank 0):
  dest_of(room) -> (slot, rows_from) or None (the decode's TransferInfo has not arrived yet);
  prefill_host.PREFILL_RECORD[room] = (s, P, rows_from), set (record s and its meta filled: ROOM, P, ROWS_FROM,
  FIRST_TOKEN, SEQ == SEQ_END != 0) before the room's last chunk is handed to the KV sender; the push (synchronous in
  the transfer worker: data, then meta) calls prefill_host.record_done(room) when it is done or failed.
Decode runtime interface: worker.plan_dest(req) -> (gk_slot, rows_from), called in _transfer_page_indices; after
  Success the record dstage[gk_slot] holds the hand-off (meta: ROOM == bootstrap_room, SEQ == SEQ_END, P).
Pool regions (pool_buf_infos): a small dedicated host buffer, so upstream's registration succeeds and its send path
  runs (it skips send_kvcache without KV regions); no data goes through it.

Env: DSV41_PSTAGE / DSV41_DSTAGE (paths), DSV41_STAGE_CTX (stage.CTX), DSV41_XFER_TIMEOUT (s, default 60)."""
from __future__ import annotations

import json
import logging
import os
import threading
import time

import numpy as np

from dsv41serve import stage as ST

logger = logging.getLogger(__name__)

FRAME_TAG = b"DSV41XF="
FRAME_VERSION = 1
SLOTS = 16
PSTAGE = os.environ.get("DSV41_PSTAGE", "/dev/shm/dsv41_pstage")
DSTAGE = os.environ.get("DSV41_DSTAGE", "/dev/shm/dsv41_dstage")
TIMEOUT = float(os.environ.get("DSV41_XFER_TIMEOUT", "60"))
# host: M1 (staging files, rank 0 -> rank 0); device: M2 (every prefill rank's device share -> the slot's 4 decode
# replicas' resident caches; carry_r2 + meta into the decode's staging record), src/dsv41serve/xfer_device.py
LOG_EVERY = int(os.environ.get("DSV41_XFER_LOG_EVERY", "20"))
# prefill engine: pf = dsv41pf (replicated caches, hand-off slot copies: xfer_device), cp = dsv41cp (Hy4 layout, stores
# pushed in place: xfer_p3); DSV41_PF_ENGINE
PF_ENGINE = os.environ.get("DSV41_PF_ENGINE", "cp")
MODE = "device" if os.environ.get("DSV41_XFER_DEVICE", "1") == "1" else os.environ.get("DSV41_XFER_MODE", "host")
assert MODE in ("host", "device"), MODE
_STATE = {"mgr": None, "pstage": None, "preg": None, "dstage": None, "dreg": None}
_LOCK = threading.Lock()


# ---- encoding ------------------------------------------------------------------------------------------------------
def code(slot: int, rows_from: int) -> int:
    slot, rows_from = int(slot), int(rows_from)
    if not 0 <= slot < SLOTS:
        raise ValueError(f"GK slot {slot} outside [0, {SLOTS})")
    if rows_from < 0 or rows_from & 1 or rows_from >= 1 << 21:
        raise ValueError(f"rows_from {rows_from} is not even in [0, 2^21)")
    return slot << 20 | rows_from >> 1


def decode_code(c: int):
    c = int(c)
    return c >> 20, (c & ((1 << 20) - 1)) << 1


# ---- frames --------------------------------------------------------------------------------------------------------
def make_frame(**kw) -> bytes:
    return FRAME_TAG + json.dumps(dict(version=FRAME_VERSION, **kw), sort_keys=True).encode()


def find_frame(msg):
    for f in msg:
        b = bytes(f)
        if b.startswith(FRAME_TAG):
            return json.loads(b[len(FRAME_TAG):])
    return None


def _stage(path, create=False):
    """Open a staging file with stage.py's layout (NS from its size when it exists)."""
    lay, rec = ST.layout()
    if os.path.exists(path):
        ns = os.path.getsize(path) // rec
        if ns * rec != os.path.getsize(path) or ns == 0:
            raise RuntimeError(f"{path}: {os.path.getsize(path)} B is not a whole number of {rec} B records")
        return ST.Stage(path, ns)
    if not create:
        raise RuntimeError(f"{path} does not exist (the runtime creates its staging file at start)")
    return ST.Stage(path, SLOTS, create=True)


def _register(agent, st, name):
    t0 = time.time()
    reg = agent.register_memory([(st.base(), st.ns * st.rec, 0, name)], "DRAM")
    logger.info("DSv4.1 handoff: registered %s (%d records, %.2f GiB) as NIXL DRAM in %.2f s", st.path, st.ns,
                st.ns * st.rec / 2**30, time.time() - t0)
    return reg


# ---- both sides ----------------------------------------------------------------------------------------------------
def get_pd_kv_layout(original_fn, *args, **kwargs):
    """AROUND disaggregation.utils.get_pd_kv_layout: upstream's (the hand-off bypasses the pools' layout)."""
    return original_fn(*args, **kwargs)


_POOLBUF = {}


def pool_buf_infos(pool, role):
    """The accounting pool's NIXL KV regions (model.DSv41AccountingPool.get_contiguous_buf_infos): one region per
    entry the pool reports layer ids for (its MHA k and v of its one layer: 2; upstream's build_transfer_entry_pairs
    requires as many regions as layer ids), each 16 4 KiB items in a dedicated host buffer. Upstream registers and
    prepares them; the hand-off moves nothing through them (its data goes through the staging files)."""
    n = _pool_entries(pool)
    if _POOLBUF.get("n") != n:
        raw = np.zeros((16 * n + 1) * 4096, np.uint8)
        off = (-raw.ctypes.data) % 4096
        _POOLBUF.update(n=n, raw=raw, buf=raw[off:off + 16 * n * 4096])
    base = int(_POOLBUF["buf"].ctypes.data)
    return [base + i * 16 * 4096 for i in range(n)], [16 * 4096] * n, [4096] * n


def _pool_entries(pool) -> int:
    """The entries of the pool's own buffer infos (k + v per layer of an MHA pool)."""
    try:
        return len(pool.k_buffer) + len(pool.v_buffer)
    except AttributeError:
        return 2


# ---- decode --------------------------------------------------------------------------------------------------------
def build_receiver_registration_message(original_fn, self, *args, **kwargs):
    """AROUND NixlKVManager.build_receiver_registration_message: decode rank 0 registers the decode staging file as
    NIXL DRAM before upstream packs its agent metadata (so the prefill can write into it) and every decode rank trails
    a frame naming its rank (rank 0: the staging file's base, record size, records, CTX)."""
    rank = int(self.kv_args.engine_rank)
    fr = dict(rank=rank, ctx=ST.CTX, rec=ST.layout()[1], mode=MODE)
    if rank == 0:
        with _LOCK:
            if _STATE["dstage"] is None:
                st = _stage(DSTAGE, create=True)
                if st.ns < SLOTS:
                    raise RuntimeError(f"{DSTAGE} holds {st.ns} records, the GK has {SLOTS} slots")
                if MODE == "host":
                    _STATE["dreg"] = _register(self.agent, st, "dsv41_dstage")
                else:  # only each record's head (meta .. carry_r2): the device push lands the rest in the caches
                    lay = st.lay
                    head = lay["main_hidden"][0]
                    _STATE["dreg"] = self.agent.register_memory(
                        [(st.base() + q * st.rec, head, 0, f"dsv41_dstage_{q}") for q in range(st.ns)], "DRAM")
                _STATE["dstage"] = st
        st = _STATE["dstage"]
        fr.update(base=st.base(), ns=st.ns)
    if MODE == "device":
        from dsv41serve import xfer_device as XD

        XD.decode_register(self, fr)
    return list(original_fn(self, *args, **kwargs)) + [make_frame(**fr)]


def resolve_rank_mapping(original_fn, self, info, *args, **kwargs):
    """AROUND CommonKVManager._resolve_rank_mapping: upstream's, which pairs decode rank R with prefill rank R when the
    attention TP sizes are equal; refuse any other pairing (the data moves only between rank 0 and rank 0)."""
    if int(self.attn_tp_size) != int(info.attn_tp_size):
        raise RuntimeError(f"DSv4.1 PD hand-off: decode attention TP {self.attn_tp_size} != prefill "
                           f"{info.attn_tp_size}; launch both with the same TP size (64)")
    if MODE == "device":  # every decode rank targets every prefill rank (each holds a share of every slot's rows)
        from dsv41serve import xfer_device as XD

        original_fn(self, info, *args, **kwargs)  # upstream's checks / CP / PP fields
        XD.resolve_rank_mapping_all(self, info)
        return None
    return original_fn(self, info, *args, **kwargs)


def transfer_page_indices(original_fn, self, decode_req, kv_indices, page_size, *args, **kwargs):
    """AROUND DecodePreallocQueue._transfer_page_indices: upstream's list length (one entry a page), every entry
    CODE(gk_slot, rows_from) of dsv41serve.worker.plan_dest(req) (idempotent per rid; it reserves the slot)."""
    out = original_fn(self, decode_req, kv_indices, page_size, *args, **kwargs)
    req = decode_req.req
    plan = _plan_dest(req)
    if plan is None:
        raise RuntimeError(f"DSv4.1 PD hand-off: request {req.rid} has no GK slot (plan_dest returned None) at "
                           "its transfer; the decode must not pre-allocate a request without a free slot")
    c = code(*plan)
    n = max(len(out), 1)  # never empty: an empty list marks a dummy target upstream
    return np.full(n, c, dtype=np.int32)


def _plan_dest(req):
    from dsv41serve import worker

    return worker.plan_dest(req)


# ---- prefill -------------------------------------------------------------------------------------------------------
def from_zmq(original_fn, cls, msg, *args, **kwargs):
    """AROUND KVArgsRegisterInfo.from_zmq: the decode rank's frame onto the peer."""
    info = original_fn(cls, msg, *args, **kwargs)
    info.dsv41_frame = find_frame(msg)
    return info


def add_remote_peer(original_fn, self, info, *args, **kwargs):
    """AROUND NixlKVManager._add_remote_peer: refuse a decode without a DSv4.1 frame, or with another staging layout;
    prefill rank 0 keeps the manager for dest_of and checks decode rank 0's staging file."""
    if info.agent_name not in self.decode_kv_args_table:
        fr = getattr(info, "dsv41_frame", None)
        why = []
        if fr is None:
            why.append("its registration has no DSv4.1 hand-off frame (not a DSv4.1 GK decode)")
        else:
            if fr.get("version") != FRAME_VERSION:
                why.append(f"frame version {fr.get('version')}, this prefill reads {FRAME_VERSION}")
            if (fr.get("ctx"), fr.get("rec")) != (ST.CTX, ST.layout()[1]):
                why.append(f"its staging records are CTX {fr.get('ctx')} / {fr.get('rec')} B, this prefill's CTX "
                           f"{ST.CTX} / {ST.layout()[1]} B (same DSV41_STAGE_CTX on both)")
            if int(fr.get("rank", -1)) != int(info.decode_tp_rank):
                why.append(f"frame rank {fr.get('rank')} != its NIXL rank {info.decode_tp_rank}")
            if int(fr.get("rank", -1)) == 0 and int(fr.get("ns", 0)) < SLOTS:
                why.append(f"its staging file holds {fr.get('ns')} records < {SLOTS} slots")
            if fr.get("mode", "host") != MODE:
                why.append(f"it runs hand-off mode {fr.get('mode', 'host')}, this prefill {MODE} (DSV41_XFER_DEVICE)")
            if MODE == "device":
                from dsv41serve import xfer_device as XD

                miss = [n for n in XD.RESIDENT + ("slot", "dev") if n not in fr]
                if miss:
                    why.append(f"its frame lacks the resident caches {miss}")
                elif int(fr["slot"]) != int(info.decode_tp_rank) // 4:
                    why.append(f"rank {info.decode_tp_rank} says slot {fr['slot']}, the GK's is rank // 4")
                if PF_ENGINE == "cp":  # FP8-KV Stage A: both sides on the same DSV41_XFER_FP8, a big-enough kv_stage
                    from dsv41serve import xfer_p3 as XP3

                    dfmt = int(fr.get("kv_fmt", 0))
                    if dfmt != XP3.KV_FMT:
                        why.append(f"its KV format is {dfmt} (DSV41_XFER_FP8), this prefill's {XP3.KV_FMT}")
                    elif XP3.XFER_FP8:
                        try:  # the decode's published layout (else dsv41gk.kvstage) vs this prefill's FP8 items
                            rc = int(fr.get("rctx", fr.get("ctx", 0)))
                            lay = XP3.stage_check(rc, lay=fr.get("kv_stage_layout"),
                                                  stage_bytes=fr.get("kv_stage_bytes") if "kv_stage_layout" in fr
                                                  else None)
                            need = lay["_total"][0]
                            if "kv_stage" not in fr or int(fr.get("kv_stage_bytes", 0)) < need:
                                why.append(f"its kv_stage is {fr.get('kv_stage_bytes')} B, the layout needs {need}")
                            elif XP3._LAY.setdefault(rc, lay) != lay:
                                why.append(f"its kv_stage layout differs from another decode rank's at ctx {rc}")
                        except RuntimeError as e:
                            why.append(str(e))
        if why:
            raise RuntimeError(f"DSv4.1 PD hand-off to decode peer {info.agent_name}: " + "; ".join(why))
        _STATE["mgr"] = self
        if MODE == "device" and PF_ENGINE == "cp":
            from dsv41serve import xfer_p3 as XP3

            XP3.prefill_register(self)
        elif MODE == "device":
            from dsv41serve import xfer_device as XD

            XD.prefill_register(self)
        elif int(self.kv_args.engine_rank) == 0:
            _ensure_pstage(self)  # register now (~0.5 s / 3 GiB record), not at the first push
    return original_fn(self, info, *args, **kwargs)


def _ensure_pstage(mgr, must=False):
    with _LOCK:
        if _STATE["pstage"] is None and (must or os.path.exists(PSTAGE)):
            _STATE["pstage"] = _stage(PSTAGE)
            _STATE["preg"] = _register(mgr.agent, _STATE["pstage"], "dsv41_pstage")
    return _STATE["pstage"]


def dest_of(room):
    """(slot, rows_from) the decode published for ``room`` (host mode: on prefill rank 0; device mode: on every rank);
    None before its TransferInfo arrived."""
    mgr = _STATE["mgr"]
    if mgr is None:
        return None
    infos = mgr.transfer_infos.get(int(room)) or mgr.transfer_infos.get(room)
    if not infos:
        return None
    for t in infos.values():
        if not getattr(t, "is_dummy", False) and len(t.dst_kv_indices):
            return decode_code(t.dst_kv_indices[0])
    return None


def _wait(agent, h, what):
    t0 = time.time()
    s = agent.transfer(h)
    while s != "DONE":
        if s == "ERR":
            raise RuntimeError(f"DSv4.1 PD hand-off: NIXL {what} failed")
        if time.time() - t0 > TIMEOUT:
            raise RuntimeError(f"DSv4.1 PD hand-off: NIXL {what} still running after {TIMEOUT:.0f} s")
        s = agent.check_xfer_state(h)


def _host():
    if PF_ENGINE == "cp":
        from dsv41serve import prefill_host_cp

        return prefill_host_cp
    from dsv41serve import prefill_host

    return prefill_host


def _pending_room(mgr, slot):
    """The room in prefill_host.PREFILL_RECORD whose decode destination is ``slot``."""
    rec = _host().PREFILL_RECORD
    for room in list(rec):
        d = dest_of(room)
        if d is not None and d[0] == slot:
            return room
    return None


def push(mgr, peer_name, room, slot):
    """One hand-off: record s of prefill rank 0's staging file -> record ``slot`` of decode rank 0's, data in one
    WRITE, then meta, both waited for; prefill_host.record_done(room) after it (also on failure). Returns None (no
    handle left for upstream's worker, which then sends aux and concludes)."""
    try:
        return _push(mgr, peer_name, room, slot)
    finally:
        _host().record_done(room)


def _push(mgr, peer_name, room, slot):
    s, P, rows_from = _host().PREFILL_RECORD[room]
    st = _ensure_pstage(mgr, must=True)
    m = st.view(s, "meta")
    M = ST.META
    if not (m[M["SEQ"]] == m[M["SEQ_END"]] != 0 and int(m[M["ROOM"]]) == int(room) and int(m[M["P"]]) == int(P)
            and int(m[M["ROWS_FROM"]]) == int(rows_from)):
        raise RuntimeError(f"DSv4.1 PD hand-off room {room}: prefill record {s} is not complete for it (meta "
                           f"{m[:7].tolist()}, expected room {room} P {P} rows_from {rows_from})")
    fr = mgr.decode_kv_args_table[peer_name].dsv41_frame
    dbase, drec = int(fr["base"]), int(fr["rec"])
    spans = st.push_spans(s, int(P), int(rows_from))
    data, meta = spans[:-1], spans[-1]
    off = lambda o: o - s * st.rec  # noqa: E731  (offset inside the record)
    t0 = time.perf_counter()
    if data:
        h = mgr.agent.initialize_xfer(
            "WRITE", mgr.agent.get_xfer_descs([(st.base() + o, n, 0) for o, n in data], "DRAM"),
            mgr.agent.get_xfer_descs([(dbase + slot * drec + off(o), n, 0) for o, n in data], "DRAM"), peer_name)
        if not h:
            raise RuntimeError("DSv4.1 PD hand-off: NIXL refused the data transfer")
        _wait(mgr.agent, h, f"data write of room {room}")
        mgr.agent.release_xfer_handle(h)
    nb = sum(n for _, n in data)
    hm = mgr.agent.initialize_xfer(
        "WRITE", mgr.agent.get_xfer_descs([(st.base() + meta[0], meta[1], 0)], "DRAM"),
        mgr.agent.get_xfer_descs([(dbase + slot * drec + off(meta[0]), meta[1], 0)], "DRAM"), peer_name)
    if not hm:
        raise RuntimeError("DSv4.1 PD hand-off: NIXL refused the meta transfer")
    _wait(mgr.agent, hm, f"meta write of room {room}")
    mgr.agent.release_xfer_handle(hm)
    dt = time.perf_counter() - t0
    logger.info("DSv4.1 handoff: room %s P %d rows_from %d: record %d -> decode slot %d, %.1f MiB in %.1f ms "
                "(%.1f GB/s)", room, P, rows_from, s, slot, nb / 2**20, dt * 1e3, nb / max(dt, 1e-9) / 1e9)
    return None


def send_kvcache(original_fn, self, peer_name, prefill_kv_indices, dst_kv_ptrs, dst_kv_indices, *args, **kwargs):
    """AROUND NixlKVManager.send_kvcache: no pool KV moves. On prefill rank 0 to decode rank 0, the chunk whose room
    has its staging record ready (stage.PREFILL_RECORD, set before the last chunk) pushes the record; every other
    call sends nothing (None)."""
    if MODE == "device":
        return _send_device(self, peer_name, dst_kv_indices)
    if int(self.kv_args.engine_rank) != 0 or len(dst_kv_indices) == 0:
        return None
    fr = getattr(self.decode_kv_args_table.get(peer_name), "dsv41_frame", None)
    if fr is None or int(fr.get("rank", -1)) != 0:
        return None
    slot, _ = decode_code(dst_kv_indices[0])
    room = _pending_room(self, slot)
    if room is None:
        return None  # a non-last chunk
    return push(self, peer_name, room, slot)


# NIXL keeps each transfer handle's native request + descriptor lists until release_xfer_handle (a loopback test on the
# PD node: 200 unreleased 20,000-descriptor handles = +354 MiB RssAnon, released = +0), and neither upstream's worker
# nor this hand-off released them: the per-request native growth of the PD prefill. A room's handles are
# queued when every write of the room is DONE (XD.wait_handles) and released once upstream has CONCLUDED the room
# (its transfer_infos[room] popped by the worker after it awaited the room's handles) and >= 1 s passed: a state-based
# guard, so a handle is never released while upstream may still poll it. Fallback: a room upstream never pops (a
# failed room) is released after DSV41_XFER_RELEASE_MAX s (300; its writes are DONE or settled). DSV41_XFER_RELEASE=0:
# never release (the old behaviour; kill switch).
RELEASE_ON = os.environ.get("DSV41_XFER_RELEASE", "1") == "1"
RELEASE_MIN, RELEASE_MAX = 1.0, float(os.environ.get("DSV41_XFER_RELEASE_MAX", "300"))


def _defer_release(room, handles) -> None:
    hs = [h for h in handles if h is not None]
    if hs and RELEASE_ON:
        with _LOCK:
            _STATE.setdefault("to_release", []).append((time.monotonic(), room, hs))


def _room_open(mgr, room) -> bool:
    infos = getattr(mgr, "transfer_infos", {})
    return int(room) in infos or room in infos


def _release_old(mgr) -> None:
    if not RELEASE_ON:
        return
    now = time.monotonic()
    with _LOCK:
        q = _STATE.setdefault("to_release", [])
        due, keep = [], []
        for t, room, hs in q:
            age = now - t
            if age >= RELEASE_MAX or (age >= RELEASE_MIN and not _room_open(mgr, room)):
                due.append((age, room, hs))
            else:
                keep.append((t, room, hs))
        _STATE["to_release"] = keep
    for age, room, hs in due:
        if age >= RELEASE_MAX and _room_open(mgr, room):
            _STATE["release_fallback"] = _STATE.get("release_fallback", 0) + 1
            logger.warning("DSv4.1 hand-off: room %s still open %.0f s after its writes were DONE: releasing its %d "
                           "NIXL handles (fallback)", room, age, len(hs))
        for h in hs:
            try:
                mgr.agent.release_xfer_handle(h)
                _STATE["released"] = _STATE.get("released", 0) + 1
            except Exception as e:  # noqa: BLE001
                _STATE["release_errors"] = _STATE.get("release_errors", 0) + 1
                logger.warning("DSv4.1 hand-off: releasing a NIXL transfer handle of room %s failed: %r", room, e)


def _send_device(mgr, peer_name, dst_kv_indices):
    """Device mode: this rank's part of the room whose PREFILL_DEVICE entry is ready and whose slot is the peer's
    destination, to this peer: the cache write is posted and its handle returned (upstream's worker awaits the room's
    handles before it concludes); at the last peer that takes a part from this rank (the slot's 4 ranks; on rank 0 also
    decode rank 0, the host record, written synchronously) every posted write is waited for, then
    prefill_host.record_done(room)."""
    from dsv41serve import xfer_device as XD

    _release_old(mgr)
    if len(dst_kv_indices) == 0:
        return None
    fr = getattr(mgr.decode_kv_args_table.get(peer_name), "dsv41_frame", None)
    if fr is None:
        raise RuntimeError(f"DSv4.1 PD hand-off to decode peer {peer_name}: not a registered DSv4.1 GK decode rank")
    slot, _ = decode_code(dst_kv_indices[0])
    host = _host()
    room = next((r for r in list(host.PREFILL_DEVICE) if (dest_of(r) or (None,))[0] == slot), None)
    if room is None:
        return None  # a non-last chunk
    rank = int(mgr.kv_args.engine_rank)
    takers = set(XD.decode_ranks(slot)) | ({0} if rank == 0 else set())
    r = int(fr["rank"])
    if r not in takers:
        return None
    done = _STATE.setdefault("dev_done", {}).setdefault(room, set())
    if r in done:
        return None
    acc = _STATE.setdefault("dev_acc", {}).setdefault(room, [0, None, []])  # bytes, first post time, handles
    try:
        if acc[1] is None:
            acc[1] = time.perf_counter()
        if PF_ENGINE == "cp":
            from dsv41serve import xfer_p3 as XP3

            nb, h = XP3.push_room(mgr, peer_name, fr, room, host.PREFILL_DEVICE[room], slot)
        else:
            nb, h = XD.push_room(mgr, peer_name, fr, room, host.PREFILL_DEVICE[room], slot, None)
        done.add(r)
        acc[0] += nb
        if h is not None:
            acc[2].append(h)
        if done >= takers:  # every peer's writes are posted: wait for all, then the record is free
            XD.wait_handles(mgr, acc[2], f"cache writes of room {room}")
            _defer_release(room, acc[2])
    except Exception:
        _STATE["dev_done"].pop(room, None)
        posted = _STATE.get("dev_acc", {}).pop(room, [0, None, []])[2]
        try:  # the buffers stay in use until the posted writes settle
            XD.wait_handles(mgr, posted, f"posted writes of failed room {room}", timeout=10.0)
        except Exception:  # noqa: BLE001
            pass
        _defer_release(room, posted)
        _release_room(mgr, room)
        host.record_done(room)
        raise
    if done < takers:
        return h  # posted; upstream's worker awaits it with the room's other handles
    if done >= takers:
        _STATE["dev_done"].pop(room, None)
        nb, t0, _ = _STATE["dev_acc"].pop(room)
        dt = time.perf_counter() - t0
        _release_room(mgr, room)
        if rank == 0:  # 1 in DSV41_XFER_LOG_EVERY rooms, and every hand-off of >= 64K positions
            _STATE["dev_n"] = _STATE.get("dev_n", 0) + 1
            entry = host.PREFILL_DEVICE.get(room, (None, 0, 0))
            P, R = int(entry[1]), int(entry[2])
            if _STATE["dev_n"] % LOG_EVERY == 1 or P - R >= 65536:
                logger.info("DSv4.1 device handoff: room %s P %d rows_from %d -> slot %d: rank 0 wrote %.1f MiB to "
                            "%d decode ranks in %.1f ms (%.1f GB/s; every rank writes ~1/64 of the rows x 4); NIXL "
                            "handles released %d (errors %d, fallback %d, pending %d)", room,
                            P, R, slot, nb / 2**20, len(takers), dt * 1e3, nb / max(dt, 1e-9) / 1e9,
                            _STATE.get("released", 0), _STATE.get("release_errors", 0),
                            _STATE.get("release_fallback", 0), sum(len(e[2]) for e in _STATE.get("to_release", [])))
        host.record_done(room)
    return h


def _release_room(mgr, room):
    if MODE == "device" and PF_ENGINE == "cp":
        from dsv41serve import xfer_p3 as XP3

        XP3.release_room(mgr, room)


def do_release(original_fn, self, decode_req, *args, **kwargs):
    """AROUND DecodeTransferQueue._do_release: SGLang releases a HELD failed / aborted transfer (its prefill acks
    drained, or its deadline; the readiness is all-reduced, so every decode rank gets here at the same point). The
    GK slot that rid's dropped plan quarantined may be planned again (worker.Engine.rid_released)."""
    rid = getattr(getattr(decode_req, "req", None), "rid", None)
    out = original_fn(self, decode_req, *args, **kwargs)
    from dsv41serve import worker

    eng = worker._ENGINE
    if eng is not None and rid is not None:
        eng.rid_released(rid)
    return out


def pop_transferred_with_outcomes(original_fn, self, *args, **kwargs):
    """AROUND DecodeTransferQueue.pop_transferred_with_outcomes: the concluded transfers ({rid: failed}, agreed on
    every decode rank) to the GK slot bookkeeping (worker.Engine.transfers_concluded: the slot quarantine)."""
    out = original_fn(self, *args, **kwargs)
    from dsv41serve import worker

    eng = worker._ENGINE
    if eng is not None and isinstance(out, tuple) and len(out) == 2 and out[1]:
        held = {getattr(getattr(e[0], "req", None), "rid", None) for e in getattr(self, "_deferred_releases", ())}
        eng.transfers_concluded(dict(out[1]), held=frozenset(held))
    return out


DECODE_HOOKS = {
    "get_pd_kv_layout": get_pd_kv_layout,
    "NixlKVManager.build_receiver_registration_message": build_receiver_registration_message,
    "CommonKVManager._resolve_rank_mapping": resolve_rank_mapping,
    "DecodePreallocQueue._transfer_page_indices": transfer_page_indices,
    "DecodeTransferQueue._do_release": do_release,
    "DecodeTransferQueue.pop_transferred_with_outcomes": pop_transferred_with_outcomes,
}
PREFILL_HOOKS = {
    "get_pd_kv_layout": get_pd_kv_layout,
    "KVArgsRegisterInfo.from_zmq": from_zmq,
    "NixlKVManager._add_remote_peer": add_remote_peer,
    "NixlKVManager.send_kvcache": send_kvcache,
}
