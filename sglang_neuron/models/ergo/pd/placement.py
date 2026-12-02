# SPDX-License-Identifier: Apache-2.0
"""Where an Ergo prompt's KV goes when a prefill node hands it to a decode node over NIXL.

Both nodes run the same 128-rank geometry (serve/layout: rank r = 8 d + j, device d, KV head j), with caches of their
own size (``CacheGeometry``: the decode's slots and context need not be the prefill's). The request holds request row
g_p + 1 and SGLang pages P_0, P_1, .. on the prefill, row g_d + 1 and pages P'_0, P'_1, .. on the decode; the two are
unrelated.

What moves, per request and rank:

* The global stores ``kst`` / ``vst`` [16, NPAGE, 1024, 128], paged by SGLang's page (one 16384-token chunk): chunk k
  of the request is block P_k of every rank's stores on the prefill (rank (d, j) holds positions 16384 k + 1024 d +
  (0..1023) of head j there) and block P'_k on the decode. So prefill rank r sends to decode rank r (the identity),
  page to page: for each of the 32 store entries (16 layers x K / V), item P_k -> item P'_k, one 256 KiB block
  (consecutive pages on both sides coalesce into one descriptor).
* The page-attached tails ``tails`` [48, NPAGE, 2, 512, 128] stay on the prefill: the decode never reads them, so
  neither role registers them and the decode holds no tails pool (sent with each page, they would be 12 of a page's
  20 MiB a rank, 56% of the bytes a page moves).
* The local rings ``kr`` / ``vr`` [48, RPD, 1024, 128]: request row g + 1's ring lives only on device g % 16, at ring
  slot g // 16 (on either node, positions [L - 512, L) at index p % 1024 once the prompt's last chunk has run). The
  ring's source, prefill rank (g_p % 16, j), and its destination, decode rank (g_d % 16, j), are on different devices
  in general. The ring goes as a cross-rank WRITE between those two ranks (one 256 KiB ring slot of each of the 96 ring
  entries), with the prompt's last page: only then is the ring whole.

So decode rank (d, j) takes KV from every prefill rank (d', j) of its head (``prefill_sources``): its store pages from
(d, j), and the ring of each request it holds on device d from the prefill device holding the request's ring. The
NIXL rank mapping registers it with those 16 prefill ranks (each prefill rank then serves the 16 decode ranks of its
head, every one a real destination that gets the room's aux and status), and each send goes only where this module
places it (``send_runs``; every other peer of the room gets nothing).

SGLang names a decode's destination by one index per page that the decode publishes for each request. The Ergo decode
publishes ``encode_destination(g_d, P'_k, last)`` for its page of chunk k (its row, the page, and whether it is the
prompt's last page, which says when the ring is whole). SGLang's send passes the prefill's own pages P_k beside them;
the prefill's request row g_p (for the ring alone, so only on the send of the prompt's last page) comes from the
prefill runtime's notes of each forward's pages (``PrefillPageSlots``), read at the send's last page: the prompt's last
chunk always runs, into a page of the request's own. The send's other pages may be radix-cache pages another request
computed (a prefix hit, or a chunk the tree deduplicated after this request computed it), which are shared and whose
note names that other request.

Pure Python and numpy over serve/layout: no torch, NIXL or SGLang, so the hooks, the pools and the CPU tests share it.
"""
from __future__ import annotations

import dataclasses
import threading
from typing import NamedTuple, Optional, Sequence

from sglang_neuron.models.ergo.serve import layout as _layout
from sglang_neuron.models.ergo.serve.layout import (BLOCK, DEVICES, HEAD_DIM, N_GLOBAL, N_LOCAL, POSITIONS, RING,
                                                    SINK_PAGE, WORLD, CacheGeometry, rank_coords)

#: The KV layout tag both Ergo PD pools publish (in place of the plugin's head-major tag): SGLang's layout check pairs
#: an Ergo decode with an Ergo prefill only.
ERGO_KV_LAYOUT = "sglang-neuron:ergo"
#: Where an Ergo pool publishes its ``ErgoPdLayout`` for the handoff (pd/handoff reads it when SGLang asks the pool
#: for its layout).
LAYOUT_ATTR = "ergo_pd_layout"

#: SGLang's page on both roles (serve/layout.PAGE, launch.PAGE): one 16384-token chunk, one block of every rank.
PAGE = _layout.PAGE
#: Bytes of one cache row (one position of one head, bf16).
ROW_BYTES = HEAD_DIM * 2
#: Bytes of one registered item: one 1024-row block of one layer (a store page, or one ring slot).
BLOCK_BYTES = BLOCK * ROW_BYTES
#: Page ids a destination index holds: past the largest NPAGE (128 rows x 64 chunks of a 1M context, + 1).
PAGE_STRIDE = 1 << 14

GLOBAL_LAYERS = tuple(4 * i + 3 for i in range(N_GLOBAL))
LOCAL_LAYERS = tuple(layer for layer in range(N_GLOBAL + N_LOCAL) if layer not in GLOBAL_LAYERS)
#: The caches registered, in entry order (one entry a layer of each). The tails pool is not one: the decode never
#: reads it (the prefill keeps it for its own resumes and its prefix cache).
ENTRY_CACHES = ("kst", "vst", "kr", "vr")
#: The registered entries, in order: kst's 16 layers, vst's, kr's 48 (local layer i at its ordinal i, model layer
#: LOCAL_LAYERS[i]), vr's.
STORE_ENTRIES = tuple(range(2 * N_GLOBAL))
#: The entries indexed by SGLang page id: they go page to page.
PAGE_ENTRIES = STORE_ENTRIES
RING_ENTRIES = tuple(range(len(PAGE_ENTRIES), len(PAGE_ENTRIES) + 2 * N_LOCAL))
ENTRIES = len(PAGE_ENTRIES) + len(RING_ENTRIES)


def entry_layer_ids() -> list:
    """The model layer of each registered entry (``STORE_ENTRIES``, then ``RING_ENTRIES``): the entries of one layer
    share its id, and SGLang pairs the two sides' entries by id occurrence."""
    return list(GLOBAL_LAYERS) * 2 + list(LOCAL_LAYERS) * 2


def segment_entries(segment: int) -> tuple:
    """The registered entries prefill segment ``segment`` (layers 4 s .. 4 s + 3, serve/layout.SEGMENT_LAYERS) writes
    and no later segment touches: global layer 4 s + 3's store entries (kst s, vst 16 + s) and the ring entries of
    local layers 4 s .. 4 s + 2 (local ordinals 3 s .. 3 s + 2, of kr and of vr). Once the segment's launch has retired,
    those entries of the forward's page and ring are final (pd/early_send)."""
    s = int(segment)
    if not 0 <= s < _layout.SEGMENTS:
        raise ValueError(f"segment {s}: a prefill forward runs segments 0 .. {_layout.SEGMENTS - 1}")
    per = _layout.SEGMENT_LAYERS - 1  # local layers a segment holds
    local = [per * s + k for k in range(per)]
    return (s, N_GLOBAL + s, *(RING_ENTRIES[0] + i for i in local), *(RING_ENTRIES[0] + N_LOCAL + i for i in local))


def entry_bytes(geo: CacheGeometry) -> list:
    """Bytes of each registered entry (one layer of one cache) of a rank's caches ``geo``: a store layer's NPAGE pages,
    a ring layer's RPD ring slots, each one 256 KiB item."""
    page = geo.npage * BLOCK_BYTES
    ring = geo.rpd * RING * ROW_BYTES
    return [page] * len(PAGE_ENTRIES) + [ring] * len(RING_ENTRIES)


# ------------------------------------------------------------------------------------------------- layout published
@dataclasses.dataclass(frozen=True)
class ErgoPdLayout:
    """What an Ergo PD pool publishes for the handoff: its caches' geometry and its rank (r = 8 d + j)."""

    geo: CacheGeometry
    rank: int


class ErgoKvLayout(str):
    """SGLang's ``kv_layout`` of an Ergo PD pool: the string ``ERGO_KV_LAYOUT``, as both roles' layout check and the
    bootstrap server read it, carrying the pool's ``ErgoPdLayout`` (``pd_layout``) on to the KV manager."""

    def __new__(cls, pd_layout: ErgoPdLayout):
        value = super().__new__(cls, ERGO_KV_LAYOUT)
        value.pd_layout = pd_layout
        return value

    def __reduce__(self):
        return type(self), (self.pd_layout,)


def publish_layout(pool, geo: CacheGeometry, rank: int) -> None:
    """For an Ergo pool of either role: its KV registration is caches ``geo`` of rank ``rank``."""
    setattr(pool, LAYOUT_ATTR, ErgoPdLayout(geo, int(rank)))


# --------------------------------------------------------------------------------------------- the decode's frame
FRAME_TAG = ERGO_KV_LAYOUT.encode("ascii") + b"="
# 3: no tails entries (128 entries: stores and rings); 2: destinations name the decode's SGLang page ids (paged
# stores) and the tails went with each page; 1 named a slot's page index k
FRAME_VERSION = 3


@dataclasses.dataclass(frozen=True)
class ErgoFrame:
    """A decode rank's registration frame: its rank and its caches' geometry (slots, context), which the prefill
    places its sends by."""

    version: int
    rank: int
    nslot: int
    context: int

    @property
    def geo(self) -> CacheGeometry:
        return CacheGeometry(nslot=self.nslot, context=self.context)

    def to_bytes(self) -> bytes:
        return FRAME_TAG + ",".join(str(int(v)) for v in dataclasses.astuple(self)).encode("ascii")

    @classmethod
    def parse(cls, payload: bytes) -> "ErgoFrame":
        """The frame from the bytes after its tag; the version comes first, so another version is named, not misread."""
        values = payload.decode("ascii").split(",")
        if int(values[0]) != FRAME_VERSION:
            raise ValueError(f"its Ergo frame is version {values[0]}; this prefill reads version {FRAME_VERSION}")
        names = [f.name for f in dataclasses.fields(cls)]
        if len(values) != len(names):
            raise ValueError(f"its Ergo frame has {len(values)} fields, not version {FRAME_VERSION}'s {len(names)}")
        return cls(*(int(v) for v in values))


# ------------------------------------------------------------------------------------------------- rank mapping
def prefill_sources(decode_rank: int) -> list:
    """The prefill ranks decode rank (d, j) takes KV from: (d', j) for every device d' (its store rows from (d, j),
    the rings of its requests from wherever the prefill held them)."""
    _, j = rank_coords(decode_rank)
    return [POSITIONS * d + j for d in range(DEVICES)]


def ring_rank(slot: int, j: int) -> int:
    """The rank of head ``j`` that holds slot ``slot``'s ring (device slot % 16), on either node."""
    return POSITIONS * (int(slot) % DEVICES) + int(j)


# ------------------------------------------------------------------------------------------------- destinations
def encode_destination(slot: int, page: int, last: bool) -> int:
    """The index a decode publishes for its page ``page`` (an SGLang page id) of the request in its row ``slot`` + 1
    (``last``: the prompt's last page)."""
    if not SINK_PAGE < int(page) < PAGE_STRIDE:
        raise ValueError(f"page {page}: a request's pages are SGLang page ids 1 .. {PAGE_STRIDE - 1} (page {SINK_PAGE} "
                         "is the reserved sink)")
    if not 0 <= int(slot) < WORLD:
        raise ValueError(f"slot {slot}: an Ergo server holds at most {WORLD} slots")
    return (int(slot) * PAGE_STRIDE + int(page)) * 2 + int(bool(last))


def decode_destination(index: int) -> tuple:
    """``(slot, page, last)`` of one published index."""
    rest, last = divmod(int(index), 2)
    slot, page = divmod(rest, PAGE_STRIDE)
    return slot, page, bool(last)


def destination_pages(geo: CacheGeometry, slot: int, pages: Sequence[int]) -> list:
    """The destination a decode of caches ``geo`` publishes for a prompt in its row ``slot`` + 1 whose chunks it holds
    in its SGLang pages ``pages`` (chunk k's at k): one index a page, the last one marked."""
    pages = [int(p) for p in pages]
    if not 0 <= int(slot) < geo.nslot:
        raise ValueError(f"slot {slot} is not one of the decode's {geo.nslot} cache slots")
    if not 0 < len(pages) <= geo.chunks:
        raise ValueError(f"a prompt of {len(pages)} pages: the decode's caches hold {geo.chunks} pages a request "
                         f"(--context-length {geo.context})")
    bad = [p for p in pages if not SINK_PAGE < p < geo.npage]
    if bad or len(set(pages)) != len(pages):
        raise ValueError(f"the decode's pages {pages[:8]}: distinct pages 1 .. {geo.npage - 1} expected")
    return [encode_destination(slot, p, k == len(pages) - 1) for k, p in enumerate(pages)]


def split_destination(destination: Sequence[int]) -> tuple:
    """``(slot, pages, last)`` of one send's destination slice: one slot, its pages in chunk order, and whether it
    holds the prompt's last page (which must then be its last)."""
    split = [decode_destination(i) for i in destination]
    if not split:
        raise ValueError("an empty destination")
    slots = {s for s, _, _ in split}
    if len(slots) != 1:
        raise ValueError(f"an Ergo destination names one slot; this one names {sorted(slots)}")
    pages = [k for _, k, _ in split]
    lasts = [i for i, (_, _, last) in enumerate(split) if last]
    if lasts and lasts != [len(split) - 1]:
        raise ValueError(f"an Ergo destination marks page {pages[lasts[0]]} last, before its page {pages[-1]}")
    return slots.pop(), pages, bool(lasts)


# ---------------------------------------------------------------------------------------------------- the send
class Run(NamedTuple):
    """One WRITE descriptor: ``nbytes`` from byte ``src`` of the prefill's entry ``entry`` to byte ``dst`` of the
    decode's same entry."""

    entry: int
    src: int
    dst: int
    nbytes: int


def page_runs(src_pages: Sequence[int], dst_pages: Sequence[int]) -> list:
    """``(src page, dst page, pages)`` of each run of pages consecutive on both sides (page k of ``src_pages`` goes to
    page k of ``dst_pages``)."""
    runs = []
    for p, q in zip(src_pages, dst_pages):
        p, q = int(p), int(q)
        if runs and runs[-1][0] + runs[-1][2] == p and runs[-1][1] + runs[-1][2] == q:
            runs[-1][2] += 1
        else:
            runs.append([p, q, 1])
    return [tuple(r) for r in runs]


def needs_slot(destination: Sequence[int]) -> bool:
    """Whether a send to ``destination`` needs the prefill's slot: only the send of the prompt's last page carries the
    ring."""
    return split_destination(destination)[2]


def send_runs(prefill_rank: int, prefill_slot, prefill_geo: CacheGeometry, peer_rank: int,
              decode_geo: CacheGeometry, prefill_pages: Sequence[int], destination: Sequence[int]) -> list:
    """What prefill rank ``prefill_rank`` (caches ``prefill_geo``, the request in its row ``prefill_slot`` + 1) writes
    to decode rank ``peer_rank`` (caches ``decode_geo``) for one send of the request's prefill pages
    ``prefill_pages`` to the decode's published indices ``destination`` (one each, in order): the pages (store rows),
    page to page, when the peer is its own rank; the ring when this is the prompt's last send and the two
    ranks hold the request's ring on their nodes; else nothing ([]). ``prefill_slot`` may be None on a send without
    the prompt's last page (``needs_slot``)."""
    d_p, j = rank_coords(prefill_rank)
    d_q, j_q = rank_coords(peer_rank)
    if j_q != j:
        raise ValueError(f"decode rank {peer_rank} holds head {j_q}, and prefill rank {prefill_rank} head {j}")
    g_d, pages, last = split_destination(destination)
    if prefill_slot is None:
        if last:
            raise ValueError("the send of a prompt's last page carries its ring and needs the prefill's slot")
        g_p = None
    else:
        g_p = int(prefill_slot)
        if not 0 <= g_p < prefill_geo.nslot:
            raise ValueError(f"prefill slot {g_p} is not one of the prefill's {prefill_geo.nslot} cache slots")
    if not g_d < decode_geo.nslot:
        raise ValueError(f"decode slot {g_d} is not one of the decode's {decode_geo.nslot} cache slots")
    src = [int(p) for p in prefill_pages]
    if len(src) != len(pages):
        raise ValueError(f"a send of {len(src)} prefill pages to {len(pages)} decode pages")
    for side, have, geo in (("prefill", src, prefill_geo), ("decode", pages, decode_geo)):
        bad = [p for p in have if not SINK_PAGE < p < geo.npage]
        if bad:
            raise ValueError(f"{side} pages {bad[:4]}: the {side}'s stores hold pages 1 .. {geo.npage - 1}")
    runs = []
    if int(peer_rank) == int(prefill_rank):
        for p, q, n in page_runs(src, pages):
            runs += [Run(e, p * BLOCK_BYTES, q * BLOCK_BYTES, n * BLOCK_BYTES) for e in PAGE_ENTRIES]
    if last and d_p == g_p % DEVICES and d_q == g_d % DEVICES:
        rsrc, rdst = (g_p // DEVICES) * BLOCK_BYTES, (g_d // DEVICES) * BLOCK_BYTES
        runs += [Run(e, rsrc, rdst, BLOCK_BYTES) for e in RING_ENTRIES]
    return runs


# ------------------------------------------------------------------------------------- the prefill's page -> slot
class PrefillPageSlots:
    """The prefill's cache slot (request row - 1) of each of its SGLang pages, and of each request, as its runtime
    notes them at each forward (the pages the forward allocated and writes, the forward's request id): SGLang's send
    names a request's pages on the prefill by allocator page, and its ring is the row's. A page keeps its slot until a
    later forward takes it, which SGLang allows only after the request's transfer has finished. A radix-cache page
    keeps the note of the request that computed it.

    The ring's slot is the request's (``slot_of_request``), not its last page's: a prompt whose last chunk fills its
    page exactly may find that page already in the chunk-keyed tree (an earlier identical prompt filled it). The tree
    then keeps its own copy and frees the one the forward wrote, so SGLang's send names the tree's page, noted under
    the earlier request's slot, which a later request may hold by now (hardware: such a request got that
    request's ring). ``slot_of_page`` stays the fallback for a send whose request this rank never noted."""

    def __init__(self):
        self._slot = {}
        self._rids = {}
        self._lock = threading.Lock()

    def note(self, pages, slot: int, rid=None) -> None:
        with self._lock:
            for page in pages:
                self._slot[int(page)] = int(slot)
            if rid is not None:
                self._rids[rid] = int(slot)

    def slot_of_request(self, rid) -> Optional[int]:
        """The slot of request ``rid``'s forwards, or None when this rank noted none (or forgot it)."""
        with self._lock:
            return self._rids.get(rid)

    def forget_request(self, rid) -> None:
        """Drop request ``rid``'s note (its transfer concluded: its row may go to another request)."""
        with self._lock:
            self._rids.pop(rid, None)

    def slot_of_page(self, page) -> int:
        """The slot of the forward that last wrote ``page``."""
        with self._lock:
            slot = self._slot.get(int(page))
        if slot is None:
            raise RuntimeError(f"an Ergo prefill send names page {int(page)}, which no prefill forward of this rank "
                               "noted (the Ergo runtime notes each forward's pages under its slot)")
        return slot

    def slot_of(self, pages) -> int:
        """The one slot of a send's ``pages``."""
        with self._lock:
            slots = {self._slot.get(int(page)) for page in pages}
        if None in slots:
            raise RuntimeError(f"an Ergo prefill send names pages {list(pages)[:4]}.. that no prefill forward of this "
                               "rank noted (the Ergo runtime notes each forward's pages under its slot)")
        if len(slots) != 1:
            raise RuntimeError(f"an Ergo prefill send's pages are noted under slots {sorted(slots)}, not one request's")
        return slots.pop()


#: This process's table (the prefill runtime notes, the handoff's send reads).
PREFILL_PAGE_SLOTS = PrefillPageSlots()
