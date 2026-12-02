# SPDX-License-Identifier: Apache-2.0
"""A debug proof that the Ergo PD handoff moves every byte exactly (``SGLANG_NEURON_ERGO_PD_CHECKSUM=<directory>``, off
when unset).

Once a request's transfer has finished, both sides checksum every 256 KiB item it moved, by the item's place on the
decode: ``"<decode rank>:<entry>:<decode item>"`` (entry in pd/placement's order; the item is the decode's SGLang page
of a store entry, its ring slot g_d // 16 of a ring entry).

* The prefill (source), at ``conclude_transfer`` of a room's Success: each rank reads back the source bytes of every
  run it wrote for the room (the early per-segment posts and the sends), from the model's caches.
* The decode (destination), at ``_commit_transfer_to_req`` (the transfer is done, no step has run on the request):
  each rank reads back its store items of the request's pages and, on the device holding the request's ring, its ring
  items.

Each rank appends one JSON line a request to ``<directory>/<role>_r<rank>.jsonl`` ({side, room, rid, rank, slot,
items: {key: crc32}}), and its rank 0 logs a summary line by request id. Merging the two
sides' files by room names every item that differs or is missing. The read is a host copy (``nrt_tensor_read``)
of up to 32 MiB a rank a request, so this is for checks, not for a served launch."""
from __future__ import annotations

import json
import logging
import os
import threading
import zlib
from typing import Optional

import numpy as np

from sglang_neuron.models.ergo.pd import placement as P
from sglang_neuron.models.ergo.serve.layout import DEVICES, rank_coords

logger = logging.getLogger(__name__)

ENV = "SGLANG_NEURON_ERGO_PD_CHECKSUM"

_STATE = {"caches": None, "rank": None}
_LOCK = threading.Lock()
# prefill: room -> [(decode rank, Run)] this rank wrote; decode: rid -> (slot, decode pages) it published
_SENT: dict = {}
_DEST: dict = {}


def directory() -> Optional[str]:
    """Where the checksums go, or None when the check is off."""
    return os.environ.get(ENV) or None


def bind(caches: dict, rank: int) -> None:
    """This rank's caches (serve/pools.configure_kv_cache), read back at each check."""
    _STATE["caches"], _STATE["rank"] = caches, int(rank)


def bound_rank() -> Optional[int]:
    return _STATE["rank"]


def entry_cache(entry: int) -> tuple:
    """(cache key, layer) of registered entry ``entry`` (pd/placement's order: kst, vst, kr, vr)."""
    e = int(entry)
    n_global = len(P.GLOBAL_LAYERS)
    if e < n_global:
        return "kst", e
    if e < 2 * n_global:
        return "vst", e - n_global
    e -= 2 * n_global
    n_local = len(P.LOCAL_LAYERS)
    if e < n_local:
        return "kr", e
    if e < 2 * n_local:
        return "vr", e - n_local
    raise ValueError(f"entry {entry}: the Ergo registration holds {P.ENTRIES} entries")


def read_bytes(tensor, offset: int, nbytes: int) -> bytes:
    """``nbytes`` from byte ``offset`` of ``tensor``'s storage (a cache, storage offset 0): a runtime read of a Neuron
    tensor (any thread; the device may keep running), the bytes of a CPU one."""
    if tensor.device.type == "cpu":
        import torch

        flat = tensor.reshape(-1).view(dtype=torch.uint8)
        return flat[offset:offset + nbytes].numpy().tobytes()
    import ctypes

    import torch_neuronx

    from sglang_neuron.backend.device_io import _libnrt

    lib, get = _libnrt()
    out = np.empty(nbytes, np.uint8)
    handle = get(torch_neuronx._C._get_nrt_tensor_capsule(tensor), b"nrt_tensor_t")
    status = lib.nrt_tensor_read(handle, ctypes.c_void_p(out.ctypes.data), int(offset), int(nbytes))
    if status != 0:
        raise RuntimeError(f"nrt_tensor_read of {nbytes} bytes at {offset} of a cache failed: NRT status {status}")
    return out.tobytes()


def item_crc(caches: dict, entry: int, item: int) -> int:
    """crc32 of item ``item`` (one 256 KiB block) of entry ``entry`` of ``caches``."""
    key, layer = entry_cache(entry)
    stack = caches[key]
    layer_bytes = stack.stride(0) * stack.element_size()
    return zlib.crc32(read_bytes(stack, layer * layer_bytes + int(item) * P.BLOCK_BYTES, P.BLOCK_BYTES))


def run_items(run: P.Run) -> list:
    """(source item, decode item) of each 256 KiB block of a WRITE run."""
    if run.src % P.BLOCK_BYTES or run.dst % P.BLOCK_BYTES or run.nbytes % P.BLOCK_BYTES:
        raise ValueError(f"{run}: the Ergo runs move whole {P.BLOCK_BYTES}-byte items")
    s, d = run.src // P.BLOCK_BYTES, run.dst // P.BLOCK_BYTES
    return [(s + i, d + i) for i in range(run.nbytes // P.BLOCK_BYTES)]


def key(decode_rank: int, entry: int, item: int) -> str:
    return f"{int(decode_rank)}:{int(entry)}:{int(item)}"


def note_sent(room, decode_rank: int, runs) -> None:
    """The prefill wrote ``runs`` to decode rank ``decode_rank`` for ``room``."""
    with _LOCK:
        _SENT.setdefault(room, []).extend((int(decode_rank), r) for r in runs)


def note_destination(rid, slot: int, pages) -> None:
    """The decode published its slot ``slot`` and pages ``pages`` for request ``rid``."""
    with _LOCK:
        _DEST[rid] = (int(slot), [int(p) for p in pages])


def source_items(caches: dict, sent) -> dict:
    """{key: crc} of the source bytes of every (decode rank, Run) in ``sent``."""
    out = {}
    for decode_rank, run in sent:
        for src_item, dst_item in run_items(run):
            out[key(decode_rank, run.entry, dst_item)] = item_crc(caches, run.entry, src_item)
    return out


def destination_items(caches: dict, rank: int, slot: int, pages) -> dict:
    """{key: crc} of what decode rank ``rank`` holds of a request in slot ``slot`` with pages ``pages``: its store
    items of each page and, on the ring's device, its ring items."""
    out = {}
    for page in pages:
        for entry in P.PAGE_ENTRIES:
            out[key(rank, entry, page)] = item_crc(caches, entry, page)
    if rank_coords(rank)[0] == int(slot) % DEVICES:
        ring = int(slot) // DEVICES
        for entry in P.RING_ENTRIES:
            out[key(rank, entry, ring)] = item_crc(caches, entry, ring)
    return out


def _write(side: str, rank: int, record: dict) -> None:
    path = os.path.join(directory(), f"{side}_r{int(rank)}.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _summary(items: dict) -> str:
    acc = 0
    for k in sorted(items):
        acc = zlib.crc32(f"{k}={items[k]}".encode(), acc)
    return f"{len(items)} items, digest {acc:08x}"


def prefill_source(room) -> Optional[dict]:
    """{key: crc} of the source bytes this rank sent for ``room`` (``note_sent``), read now: before the Success is
    published, while the request still holds its pages (handoff.conclude_transfer). None when the check is off."""
    caches = _STATE["caches"]
    if caches is None or directory() is None:
        return None
    with _LOCK:
        sent = list(_SENT.get(room, []))
    try:
        return source_items(caches, sent)
    except Exception:  # a debug read must not fail the transfer
        logger.exception("[ergo] pd checksum read of room %s failed", room)
        return None


def prefill_concluded(room, rank: int, items: Optional[dict] = None) -> None:
    """A prefill rank's room finished with Success: write the checksums of what it sent (``items`` from
    ``prefill_source``, read before the Success was published; read here when not given)."""
    with _LOCK:
        sent = _SENT.pop(room, [])
    caches = _STATE["caches"]
    if caches is None or directory() is None:
        return
    try:
        if items is None:
            items = source_items(caches, sent)
        _write("prefill", rank, {"side": "prefill", "room": str(room), "rank": int(rank), "items": items})
        if rank == 0:
            logger.info("[ergo] pd checksum prefill room %s rank 0: %s", room, _summary(items))
    except Exception:  # a debug read must not fail the transfer
        logger.exception("[ergo] pd checksum of room %s failed on prefill rank %d", room, rank)


def prefill_dropped(room) -> None:
    with _LOCK:
        _SENT.pop(room, None)


def decode_committed(rid, room, rank: int) -> None:
    """A decode rank's request ``rid`` (room ``room``) finished its transfer: checksum what landed."""
    with _LOCK:
        dest = _DEST.pop(rid, None)
    caches = _STATE["caches"]
    if dest is None or caches is None or directory() is None:
        return
    slot, pages = dest
    try:
        items = destination_items(caches, rank, slot, pages)
        _write("decode", rank, {"side": "decode", "room": str(room), "rid": str(rid), "rank": int(rank),
                                "slot": slot, "pages": pages, "items": items})
        if rank == 0:
            logger.info("[ergo] pd checksum decode request %s room %s slot %d rank 0: %s", rid, room, slot,
                        _summary(items))
    except Exception:
        logger.exception("[ergo] pd checksum of request %s failed on decode rank %d", rid, rank)


def compare(prefill_records, decode_records) -> dict:
    """{room: {rid, slot, items, mismatched: [keys], missing_on_decode: [keys], missing_on_prefill: [keys]}} from both
    sides' records (every rank's lines merged by room)."""
    src, dst, meta = {}, {}, {}
    for r in prefill_records:
        src.setdefault(r["room"], {}).update(r["items"])
    for r in decode_records:
        dst.setdefault(r["room"], {}).update(r["items"])
        meta.setdefault(r["room"], {"rid": r.get("rid"), "slot": r.get("slot"), "pages": r.get("pages")})
    out = {}
    for room in sorted(set(src) | set(dst), key=str):
        a, b = src.get(room, {}), dst.get(room, {})
        out[room] = dict(meta.get(room, {}), items=len(a),
                         mismatched=sorted(k for k in set(a) & set(b) if a[k] != b[k]),
                         missing_on_decode=sorted(set(a) - set(b)), missing_on_prefill=sorted(set(b) - set(a)))
    return out
