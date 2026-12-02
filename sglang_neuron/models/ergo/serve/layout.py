# SPDX-License-Identifier: Apache-2.0
"""The serving layout of Ergo on one trn3.48xlarge (128 ranks at LNC1) and the per-step host inputs of its kernels.

Pure numpy (no torch, no NKI), so the CPU tests cover every value a step hands the kernels:

- the rank grid: rank r = 8 d + j, device d in 0..15, position j in 0..7; the meshes the kernels' collectives run over
  (``meshes``): dev (the 8 ranks of a device), head (rank j of every device), world;
- the model-owned caches' geometry (``CacheGeometry``), paged: SGLang's page is one 16384-token chunk (``PAGE``),
  which is exactly one 1024-row block on every rank (positions 16384 k + 1024 d + (0..1023) of head j on rank (d, j)),
  so SGLang page id P is block P of every rank's global stores ``[16, NPAGE, 1024, 128]``. NPAGE = the allocator's
  pages (NSLOT x MAXC, MAXC = the context's chunks) + 1: page 0 is SGLang's reserved padding page, never handed out,
  and the kernels' write sink and the pad entry of every page table. NS = MAXC x 1024 context rows a device. The local
  rings stay per request row: RPD = ceil(NSLOT / 16) + 1 ring slots a device (slot g = request row - 1 on device
  g % 16, ring slot g // 16; the last ring slot is the scratch). The local layers' tails are page-attached:
  ``tails`` [48, NPAGE, 2, 512, 128], page P holding the K / V of the last 512 positions of each rank's block of the
  chunk that page holds (the next chunk's device-0 halo), so a page carries everything a later chunk resumes from;
- the prefix cache (``cacheable_tokens``, ``radix_hit_tokens``): a prompt's pages the radix tree may key (the ones
  its prompt fills, written by its prefill, store rows and tails checkpoint complete) and the hit a later prompt gets
  (whole pages, at most len - 1 tokens, so the prompt's last chunk always runs);
- a request's page table (``page_table``): ``req_to_token[row, 16384 k] // 16384`` for its chunks, padded with 0;
- the prefill chunk grid: one 16384-token chunk a forward (``chunk_index``), its prior tier (``tier_of``: the smallest
  compiled tier >= the chunk index), the 16 segments' rinfo rows (``prefill_rinfo``) and this rank's RoPE rows
  (``prefill_rope``);
- the decode step's per-request tables (``decode_slot_tables``, ``decode_step_meta``, ``decode_rope``,
  ``decode_ring_positions``, ``decode_consts``, ``bones``), at S tokens a request (1
  when serving), the page tables of the step (``decode_page_tables``), and the batch bucket's padding rows writing only
  the sink page 0.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WORLD, DEVICES, POSITIONS = 128, 16, 8
HIDDEN, HEAD_DIM = 8192, 128
CHUNK = 16384                     # tokens a prefill forward (one kernel chunk T)
CHUNK_ROWS = CHUNK // WORLD       # a rank's rows of a chunk (128)
BLOCK = CHUNK // DEVICES          # a device's block of a chunk (1024)
HALO = 512                        # the local layers' window halo
RING = 1024                       # a local ring's positions
PAGE = CHUNK                      # SGLang's KV page: one chunk, one 1024-row block on every rank
SINK_PAGE = 0                     # SGLang's reserved padding page: the kernels' write sink and page-table pad
STORE_PAGE_BYTES = BLOCK * HEAD_DIM * 2           # one layer's page of kst or vst on a rank (256 KiB)
TAILS_PAGE_BYTES = 2 * HALO * HEAD_DIM * 2        # one local layer's tails checkpoint of a page on a rank (256 KiB)
STEP_ROWS = 128                   # rows of the largest decode step block (Bp)
STEP_RANK_ROWS = STEP_ROWS // POSITIONS   # a rank's rows of that block (16)
# the decode step's routed experts: "ep" (EP16 x TP8, the pack_model.py pack) or "tp" (expert-TP, every expert split
# over the 128 ranks: decode/moe_tp.py, the pack_dec.py pack at SGLANG_NEURON_ERGO_DECODE_PACK); tp runs step blocks
# of at most DECODE_MOE_TP_ROWS rows (8 routes a row: up to 16 rows one 128-pair partition tile, up to 32 two)
DECODE_MOE_ENV = "SGLANG_NEURON_ERGO_DECODE_MOE"
DECODE_PACK_ENV = "SGLANG_NEURON_ERGO_DECODE_PACK"
DECODE_MOE_TP_ROWS = 32
STEP_TRS = (1, 2, 4, 8, 16)       # a rank's rows Tr of the compiled step blocks Bp = 8 Tr (decode/layer.py TRS)
SEGMENTS, SEGMENT_LAYERS = 16, 4  # a prefill forward: 16 calls of 4 layers
N_GLOBAL, N_LOCAL = 16, 48        # layers in the global store pools / the local ring pools
PREFILL_MOE_CAPACITY = int(os.environ.get("ERGO_DBG_PREFILL_MOE_CAPACITY", "32768"))  # the segment kernel's C at T = 16384
# route-sparse MoE dispatch (kernels/moe_dispatch.py): rows a rank sends to one device; a device pair carries up to
# 8 Cap of its 1024 block rows (0: the dense world all_gather)
PREFILL_DISPATCH_CAP = 0
# the prior-chunk tiers the prefill compiles (a chunk c runs the smallest tier >= c); a launch compiles the tiers its
# context reaches (served_tiers)
# prior tiers of the prefill programs (a chunk runs on the smallest tier >= its index; the prior loop is run-time
# bounded, so chunk 0 runs on tier 1). Few tiers: every loaded program's code takes ~0.11 GiB of a rank's HBM
# (launch.hbm_budget; an earlier "9th program fails" was the 3.5 GiB scratchpad page leaving no HBM).
TIERS = (1, 4, 16, 64)
# the small prefill program: chunk 0 of a prompt of at most SMALL_T tokens with nothing cached runs a T = 8192 chunk
# (512 positions a device, 64 rows a rank; its global layers write the 16384 layout's store rows, its ring export the
# same ring) at about half the 16384 chunk's cost. Its two programs (segment 0 and segment n at prior tier 0; the
# first-token program is shared: the small segments return 128 rows, rows 64.. zero, and the first token reads them
# through first_token_end) take HBM (their code, ~0.11 GiB each), so a launch turns it on only where it fits with room
# (launch.apply_defaults by launch.hbm_budget; launch_problems refuses a stated 1 that leaves too little)
SMALL_T = 8192
SMALL_ENV = "SGLANG_NEURON_ERGO_SMALL_PREFILL"
# the resume program (kernels/layer.py, resume=True): a T_r-token span starting at any position o with
# o % RESUME_BLOCK == 0, over the prior pages at the launch's resume tier (resume_tier: every page of the context, so
# one program serves any o). Three spans are served (RESUME_TS): 2048 (128 positions a device, 16 rows a rank; one MoE
# head block an expert; MXFP4 300 tokens: 216 ms of device vs 280 ms on the 4096 span, the same bytes),
# 4096 (256 positions a device, 32 rows a rank; a span costs ~0.51 s of device) and 8192 (~0.6 s; at o = 0 it is the small program's, bit for bit, and replaces it). A
# forward whose work from its start fits one span runs it instead of a 16384 chunk (~0.9 s) (prefill_plan); the start
# is a whole-page radix hit (or 0), or the end of a partial-page hit inside the next page (mem_cache.partial_pages:
# the request's page of that chunk starts as a copy of the entry's blocks, copy-on-write in the kernel). Each span
# size is 2 programs (segment 0 / n), which take HBM like the small program's (launch.hbm_budget)
RESUME_TS = (2048, 4096, 8192)
RESUME_T = 4096                   # the default span of the helpers below (resume_spans, resume_rinfo)
RESUME_BLOCK = BLOCK              # a resume starts on a device block: the tails checkpoint granularity
# The safe span program (runtime.ErgoRuntime._late_check): a forward whose MoE left out routes (a device's routes past its
# capacity, kernels/moe_device.py; a long run of one repeated token does it) runs again as SAFE_T-token resume spans at
# the top resume tier with a capacity no routing can pass (safe_moe_capacity), so no route is ever dropped. Its two
# programs load with the resume program; its tier marker is the tier + SAFE_TIER_BIAS (tier_parts)
SAFE_T = 2048
SAFE_TIER_BIAS = 4096
MOE_TOPK, MOE_EXPERTS_PER_DEVICE, MOE_UB = 8, 16, 128
# the low resume tier (resume_tiers): a 128K context's pages. A launch whose context has more pages also compiles the
# resume program at this tier, for the spans that end within its pages (2 * len(RESUME_TS) more programs)
RESUME_LOW_TIER = 8
RESUME_ENV = "SGLANG_NEURON_ERGO_RESUME"
PARTIAL_PAGES_ENV = "SGLANG_NEURON_ERGO_PARTIAL_PAGES"
# SGLang admits a request if capacity - round_up(prompt, page) - page - 1 > 0 (allocator max_new_tokens_for_memory):
# two spare pages let a prompt reaching into its last context page still decode
HEADROOM_PAGES = 2


def rank_coords(rank: int) -> tuple:
    """(device d, position j) of rank r = 8 d + j."""
    if not 0 <= int(rank) < WORLD:
        raise ValueError(f"rank {rank} is not one of the {WORLD} ranks")
    return divmod(int(rank), POSITIONS)


def meshes() -> dict:
    """The kernels' replica meshes as tuples of rank tuples (rebuilt as ReplicaGroups inside the NKI trace)."""
    return {
        "dev": tuple(tuple(range(POSITIONS * k, POSITIONS * k + POSITIONS)) for k in range(DEVICES)),
        "head": tuple(tuple(range(j, WORLD, POSITIONS)) for j in range(POSITIONS)),
        "world": (tuple(range(WORLD)),),
    }


def chunks_of(context: int) -> int:
    """16384-token chunks of a ``context``-token prompt."""
    return -(-int(context) // CHUNK)


def store_rows(context: int) -> int:
    """NS: context rows a device for positions below ``context`` (one 1024-row page block of each chunk)."""
    return chunks_of(context) * BLOCK


@dataclass(frozen=True)
class CacheGeometry:
    """The model-owned caches of a launch: ``nslot`` requests (SGLang request rows) of ``context`` positions, the global
    stores paged by SGLang's 16384-token page (the module docstring)."""

    nslot: int
    context: int

    def __post_init__(self):
        if not 0 < int(self.nslot) <= STEP_ROWS:
            raise ValueError(f"{self.nslot} cache slots: the decode step's block holds at most {STEP_ROWS} requests")
        if int(self.context) <= 0:
            raise ValueError(f"context {self.context}")

    @property
    def chunks(self) -> int:
        return chunks_of(self.context)

    @property
    def maxc(self) -> int:
        """Page-table entries of a request in the decode step (its chunks at the context)."""
        return self.chunks

    @property
    def ns(self) -> int:
        """Context rows a device (the decode step's static NS = MAXC x 1024)."""
        return store_rows(self.context)

    @property
    def pool_pages(self) -> int:
        """SGLang's allocator pages: every request row at the context, plus HEADROOM_PAGES (pages 1 .. pool_pages;
        page 0 is reserved). SGLang admits a request only if round_up(prompt, page) + one page of decode headroom fits
        (allocator max_new_tokens_for_memory): without the headroom page a 1-slot pool clips a prompt of all but one
        page to 0 new tokens."""
        return int(self.nslot) * self.chunks + HEADROOM_PAGES

    @property
    def pool_tokens(self) -> int:
        """SGLang's token pool (--max-total-tokens): the allocator's pages in tokens."""
        return self.pool_pages * PAGE

    @property
    def npage(self) -> int:
        """Pages of the global stores: the allocator's pages and the reserved page 0 (the sink)."""
        return self.pool_pages + 1

    @property
    def prefill_ptab_rows(self) -> int:
        """Entries of the prefill's page table: the request's chunks, and at least the largest prior tier compiled
        (the segment stages ptab[0 .. CT - 1] with static reads; entries past the request's chunks are page 0)."""
        return max(self.chunks, max(served_tiers(self.context)))

    @property
    def nrs(self) -> int:
        """Ring slots a device holding requests (slot g on device g % 16, ring slot g // 16)."""
        return -(-int(self.nslot) // DEVICES)

    @property
    def rpd(self) -> int:
        """Ring slots a device with the scratch."""
        return self.nrs + 1

    def shapes(self) -> dict:
        """Each cache's shape on a rank (bf16): the global stores' pages and the local rings every step of either phase
        writes in place, and the page-attached tails pool every prefill segment writes in place (page P: the
        checkpoint of the chunk page P holds, the carry a later chunk resumes from)."""
        return {"kst": (N_GLOBAL, self.npage, BLOCK, HEAD_DIM), "vst": (N_GLOBAL, self.npage, BLOCK, HEAD_DIM),
                "kr": (N_LOCAL, self.rpd, RING, HEAD_DIM), "vr": (N_LOCAL, self.rpd, RING, HEAD_DIM),
                "tails": (N_LOCAL, self.npage, 2, HALO, HEAD_DIM)}

    def cache_bytes(self, keys=None) -> dict:
        """Bytes of each cache on a rank (of ``keys``, every cache by default)."""
        return {k: 2 * int(np.prod(s)) for k, s in self.shapes().items() if keys is None or k in keys}

    def bytes_per_rank(self, keys=None) -> int:
        return sum(self.cache_bytes(keys).values())


def tier_of(chunk: int, tiers=TIERS) -> int:
    """The prior tier chunk ``chunk`` runs on: the smallest compiled tier >= it."""
    for tier in tiers:
        if tier >= int(chunk):
            return tier
    raise ValueError(f"chunk {chunk} exceeds the largest compiled prior tier {tiers[-1]}")


def served_tiers(context: int, tiers=TIERS) -> tuple:
    """The tiers a launch whose prompts reach ``context`` tokens compiles: every tier up to the last chunk's."""
    last = tier_of(chunks_of(context) - 1, tiers)
    return tuple(t for t in tiers if t <= last)


def prefill_programs(context: int, small: bool, resume: bool = False) -> int:
    """The collective programs a prefill loads: segment 0 and segment n of each served tier, the first token, the
    small program's two segments, the resume program's two a span size and resume tier and the safe span's two."""
    return (2 * len(served_tiers(context)) + 1 + (2 if small else 0)
            + (2 * len(RESUME_TS) * len(resume_tiers(context)) + 2 if resume else 0))


def _flag(env: str) -> bool:
    value = os.environ.get(env, "").strip().lower()
    if value not in ("", "0", "1"):
        raise ValueError(f"{env}={value!r}: 1 (on) or 0 (off)")
    return value == "1"


def resume_prefill() -> bool:
    """Whether this launch serves the resume program (``RESUME_ENV`` = 1, which launch.apply_defaults sets where the
    HBM budget leaves room)."""
    return _flag(RESUME_ENV)


def partial_pages() -> int:
    """The partial-page entries a prefill with the radix cache keeps (``PARTIAL_PAGES_ENV``; launch.apply_defaults
    sets it with the resume program, 0 without)."""
    value = os.environ.get(PARTIAL_PAGES_ENV, "").strip()
    if not value:
        return 0
    if not value.isdigit():
        raise ValueError(f"{PARTIAL_PAGES_ENV}={value!r}: the number of partial-page entries (0: none)")
    return int(value)


def is_resume(T: int, ct: int) -> bool:
    """Whether a segment call of chunk size T at prior tier ``ct`` is the resume program's (its tier is >= 1; the
    small program's is 0, so they part at T = 8192)."""
    return int(T) in RESUME_TS and (int(T) != SMALL_T or int(ct) > 0)


def resume_tier(context: int) -> int:
    """The resume program's top prior tier: every page of the context (a span at o reads ceil(o / 16384) pages)."""
    return max(1, chunks_of(context))


def resume_tiers(context: int) -> tuple:
    """The prior tiers a launch compiles the resume program at: the context's pages (resume_tier) and, past
    RESUME_LOW_TIER pages, RESUME_LOW_TIER too. A span stages every page of its tier, masked at its start, so a short
    span at the top tier of a long context pays for pages it never reads (1M context, tier 64: a 300-token prompt
    425 ms against 285 ms at 128K, tier 8); at the low tier it costs what it costs on a 128K server."""
    top = resume_tier(context)
    return (top,) if top <= RESUME_LOW_TIER else (RESUME_LOW_TIER, top)


def resume_tier_of(end: int, tiers) -> int:
    """The smallest of ``tiers`` that holds the pages a span ending at ``end`` reads (its page and every one before)."""
    pages = -(-int(end) // CHUNK)
    for tier in sorted(tiers):
        if tier >= pages:
            return int(tier)
    raise ValueError(f"a resume span ending at {end} reads {pages} pages, past the resume tiers {tuple(tiers)}")


def resume_spans(start: int, end: int, T: int = RESUME_T) -> list:
    """The resume calls [(s, e)] of a forward computing positions [start, end): T-token spans from ``start`` (the last
    one partial)."""
    start, end = int(start), int(end)
    if start % RESUME_BLOCK or not 0 <= start < end:
        raise ValueError(f"a resume over [{start}, {end}): it starts on a {RESUME_BLOCK}-token block, before its end")
    return [(s, min(s + int(T), end)) for s in range(start, end, int(T))]


def prefill_plan(cached: int, tokens: int, *, resume: bool, partial: int = 0, spans=RESUME_TS):
    """(start, T_r) of the resume span a forward of ``tokens`` new tokens after ``cached`` ones runs, or None for the
    chunk programs (the 16384 chunk, or the small program). ``partial``: a partial-page hit's tokens past ``cached``
    (its blocks are copied, not computed). The forward resumes when the launch serves the resume program and its work
    from the start fits one span: the smallest served span that holds it (a span's cost is mostly fixed: 4096 ~0.51 s,
    8192 ~0.6 s, a 16384 chunk ~0.9 s)."""
    cached, tokens, partial = int(cached), int(tokens), int(partial)
    if not resume:
        return None
    start = cached + partial
    end = cached + tokens
    if start % RESUME_BLOCK or not cached <= start < end:
        raise ValueError(f"a resume from {start} in a forward of [{cached}, {end})")
    for T in sorted(spans):
        if end - start <= T:
            return start, int(T)
    return None


def partial_page_blocks(prompt_len: int) -> tuple:
    """(page, blocks): the partial last page of a ``prompt_len``-token prompt and its whole RESUME_BLOCK blocks, the
    partial-page entry its release offers (0 blocks: none)."""
    full, rem = divmod(int(prompt_len), PAGE)
    return full, rem // RESUME_BLOCK


def resume_rinfo(rank: int, start: int, slot: int, end: int, src: int = 0, T: int = RESUME_T) -> np.ndarray:
    """[16, 8] int32: the resume span's segment rows (d, j, start // 16384, g, end, L0 = 4 s, start, src): the span
    [start, end) of at most T tokens, ``src`` a copy-on-write source page of chunk start // 16384 (0: none)."""
    d, j = rank_coords(rank)
    start, end = int(start), int(end)
    if start % RESUME_BLOCK or not start < end <= start + int(T):
        raise ValueError(f"a resume span [{start}, {end}): {RESUME_BLOCK}-aligned start, 1..{T} tokens")
    rows = np.zeros((SEGMENTS, 8), np.int32)
    rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4] = d, j, start // CHUNK, int(slot), end
    rows[:, 5] = np.arange(SEGMENTS) * SEGMENT_LAYERS
    rows[:, 6], rows[:, 7] = start, int(src)
    return rows


def small_prefill() -> bool:
    """Whether this launch serves the small prefill program (``SMALL_ENV`` = 1, which launch.apply_defaults sets where
    it fits the HBM budget)."""
    return _flag(SMALL_ENV)


def prefill_T(cached: int, tokens: int, small: bool) -> int:
    """The chunk size a prefill forward runs: SMALL_T for chunk 0 of a prompt of at most SMALL_T tokens with nothing
    cached (a prompt's only chunk), when the launch serves the small program; else CHUNK."""
    if small and int(cached) == 0 and 0 < int(tokens) <= SMALL_T:
        return SMALL_T
    return CHUNK


def prefill_moe_capacity(T: int) -> int:
    """The segment kernel's MoE slot capacity C for a T-token chunk (PREFILL_MOE_CAPACITY at 16384)."""
    return PREFILL_MOE_CAPACITY * int(T) // CHUNK


def safe_moe_capacity(T: int) -> int:
    """A capacity no routing can pass: every row's 8 routes on one device's 16 experts (T * 8 routes), each expert's
    region rounded up to 128 slots, and the one block more the kernel keeps (kernels/moe_device.py), in 1024s."""
    need = int(T) * MOE_TOPK + MOE_EXPERTS_PER_DEVICE * MOE_UB + MOE_UB
    return -(-need // 1024) * 1024


def safe_tier(context: int) -> int:
    """The tier marker of the safe span program (SAFE_T at the top resume tier, capacity safe_moe_capacity)."""
    return SAFE_TIER_BIAS + resume_tier(context)


def tier_parts(marker_tier: int) -> tuple:
    """(prior tier, safe) of a segment's tier marker (``safe_tier`` adds SAFE_TIER_BIAS)."""
    t = int(marker_tier)
    return (t - SAFE_TIER_BIAS, True) if t >= SAFE_TIER_BIAS else (t, False)


def first_token_end(end: int, T: int, start: int = 0) -> int:
    """The rinfo L the first-token program (compiled at T = 16384, 128 rows a rank) reads, with chunk 0, for a T-token
    chunk (or resume span) from ``start`` ending at ``end``: position q = end - 1 - start is row q % Tr of rank q // Tr
    (Tr = T / 128), which a 16384 chunk names as q' = 128 (q // Tr) + q % Tr (the small and resume segments return 128
    rows, theirs at 0 .. Tr - 1)."""
    tr = int(T) // WORLD
    if int(T) == CHUNK:
        return int(end)
    if not 0 < int(end) - int(start) <= int(T):
        raise ValueError(f"a {T}-token span from {start} ending at token {end}")
    r, row = divmod(int(end) - int(start) - 1, tr)
    return CHUNK_ROWS * r + row + 1


def chunk_index(cached: int, tokens: int) -> int:
    """The chunk a prefill forward of ``tokens`` new tokens after ``cached`` ones computes: forwards start on the chunk
    grid (chunked prefill at --chunked-prefill-size 16384; a radix hit is whole pages, so it starts the first chunk
    past them) and hold at most one chunk."""
    cached, tokens = int(cached), int(tokens)
    if cached % CHUNK:
        raise ValueError(f"a prefill forward starts at token {cached}, off the {CHUNK}-token chunk grid (launch with "
                         f"--chunked-prefill-size {CHUNK}, and either --disable-radix-cache or --radix-cache-backend "
                         "neuron-chunk, whose hits are whole chunks)")
    if not 0 < tokens <= CHUNK:
        raise ValueError(f"a prefill forward of {tokens} tokens: the segments run one chunk of 1..{CHUNK}")
    return cached // CHUNK


def page_bytes_per_rank() -> int:
    """Bytes of one SGLang page on a rank that a host tier or a later prefill needs: 16 global layers' K and V store
    pages and 48 local layers' tails checkpoints (20 MiB; the rings are per request row and never cached)."""
    return 2 * N_GLOBAL * STORE_PAGE_BYTES + N_LOCAL * TAILS_PAGE_BYTES


# --------------------------------------------------------------------------------------------------- prefix cache
def cacheable_tokens(prompt_len: int) -> int:
    """The tokens of a prompt the radix tree may key: its whole pages, the ones the prompt fills (every one written
    by the prompt's prefill, its store rows and its tails checkpoint complete). The prompt's partial last page, which
    the decode later fills, and every page a decode writes hold no checkpoint and are never keyed (the chunk-keyed
    tree's insert cap, mem_cache.chunk_keyed_tree.insert_cap)."""
    return int(prompt_len) // PAGE * PAGE


def radix_hit_tokens(prompt_len: int, cached_pages: int) -> int:
    """The prefix a prompt of ``prompt_len`` tokens reuses when the tree holds its first ``cached_pages`` pages:
    whole pages, at most prompt_len - 1 tokens (SGLang matches at most len - 1, floored to the page). So the prompt's
    last chunk always runs, and the ring and the first token come from it."""
    if int(prompt_len) <= 0:
        raise ValueError(f"a prompt of {prompt_len} tokens")
    return min(int(cached_pages), (int(prompt_len) - 1) // PAGE) * PAGE


def slot_of_request_row(req_pool_idx: int, nslot: int) -> int:
    """The cache slot of SGLang request row ``req_pool_idx`` (row 0 is SGLang's padding row)."""
    slot = int(req_pool_idx) - 1
    if not 0 <= slot < int(nslot):
        raise ValueError(f"request row {req_pool_idx} has no cache slot among {nslot}")
    return slot


# --------------------------------------------------------------------------------------------------- page tables
def request_pages(req_to_token_row, length: int) -> np.ndarray:
    """[ceil(length / 16384)] int64: the SGLang page of each chunk of a request's first ``length`` positions,
    ``req_to_token[row, 16384 k] // 16384``. Each chunk must start an allocator page past the reserved page 0 (the
    paged allocator hands out whole pages, so a page's slots are ``16384 P + offset``; only the starts are read)."""
    pages = chunks_of(length) if int(length) > 0 else 0
    if not pages:
        return np.zeros(0, np.int64)
    starts = np.asarray(req_to_token_row[np.arange(pages) * PAGE], np.int64)
    out = starts // PAGE
    if (starts % PAGE).any() or (out <= SINK_PAGE).any():
        raise ValueError(f"the request's chunks start at slots {starts.tolist()[:8]}: each must start a {PAGE}-token "
                         f"page past the reserved page {SINK_PAGE} (launch with page {PAGE}: launch.kv_page_size)")
    return out


def page_table(pages, width: int) -> np.ndarray:
    """[width] int32: a request's pages (chunk k's at entry k), padded with the sink page 0."""
    pages = np.asarray(pages, np.int64).reshape(-1)
    if pages.size > int(width):
        raise ValueError(f"{pages.size} pages: the page table holds {width} (the caches' context)")
    out = np.full(int(width), SINK_PAGE, np.int32)
    out[:pages.size] = pages
    return out


def prefill_page_table(req_to_token_row, end: int, geo: "CacheGeometry") -> np.ndarray:
    """[prefill_ptab_rows, 1] int32: the prefill's table for a chunk whose prompt ends at token ``end`` (its pages,
    the chunk's own included)."""
    return page_table(request_pages(req_to_token_row, end), geo.prefill_ptab_rows).reshape(-1, 1)


def decode_page_tables(req_to_token, req_rows, p0s, rows: int, maxc: int, S: int = 1) -> np.ndarray:
    """[rows, MAXC] int32: the step's table of each real request (SGLang request row ``req_rows[i]``, whose new tokens
    are at positions p0_i .. p0_i + S - 1, so its pages cover positions 0 .. p0_i + S - 1), padding rows all page 0.
    The kernel takes it flat, [rows MAXC, 1] (request i's entries at rows i MAXC ..)."""
    if len(req_rows) != len(p0s) or len(p0s) > rows:
        raise ValueError(f"{len(req_rows)} request rows for {len(p0s)} positions in a step of {rows} rows")
    out = np.full((rows, int(maxc)), SINK_PAGE, np.int32)
    for i, (row, p0) in enumerate(zip(req_rows, p0s)):
        out[i] = page_table(request_pages(req_to_token[int(row)], int(p0) + S), maxc)
    return out


# ------------------------------------------------------------------------------------------------------- prefill
def prefill_rinfo(rank: int, chunk: int, slot: int, end: int) -> np.ndarray:
    """[16, 8] int32: segment s's rinfo (d, j, c, g, L_c, L0 = 4 s, 0, 0); ``end`` L_c = the prompt's tokens after this
    chunk (min(prompt, (c + 1) T)). The first-token kernel reads the last row (columns d, j, c, L_c)."""
    d, j = rank_coords(rank)
    if not int(chunk) * CHUNK < int(end) <= (int(chunk) + 1) * CHUNK:
        lo = int(chunk) * CHUNK
        raise ValueError(f"chunk {chunk} ends at token {end}, outside ({lo}, {lo + CHUNK}]")
    rows = np.zeros((SEGMENTS, 8), np.int32)
    rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4] = d, j, int(chunk), int(slot), int(end)
    rows[:, 5] = np.arange(SEGMENTS) * SEGMENT_LAYERS
    return rows


def prefill_inv_freq(theta: float) -> np.ndarray:
    """The prefill's RoPE inverse frequencies, (float32)."""
    return 1.0 / (theta ** (np.arange(0, HEAD_DIM, 2, dtype=np.float32) / HEAD_DIM))


def prefill_rope(rank: int, chunk: int, theta: float, T: int = CHUNK, start: int = None) -> tuple:
    """(cos, sin) [T / 16, 64] float32 of this rank's device block of chunk ``chunk`` of a T-token chunk: positions
    c T + d T / 16 + (0 .. T / 16 - 1) a resume span from ``start``: start + d T / 16
    + (0 ..)."""
    d, _ = rank_coords(rank)
    block = int(T) // DEVICES
    start = (int(chunk) * int(T) if start is None else int(start)) + d * block
    ang = np.outer(np.arange(start, start + block, dtype=np.float32), prefill_inv_freq(theta)).astype(np.float32)
    return np.cos(ang), np.sin(ang)


class EmbeddingShards:
    """The checkpoint's embedding table as the pack's per-rank vocabulary shards (``<pack>/emb/e_r<rank>.npy``, fp32
    [V / 128, H]: rank r holds token rows r V/128 .. (r + 1) V/128 - 1), memory-mapped: a prefill rank gathers the rows
    of its own 128 tokens on the host (the page cache holds the table once for every rank's process)."""

    def __init__(self, pack: str):
        root = Path(pack) / "emb"
        self.shards = [np.load(root / f"e_r{r:03d}.npy", mmap_mode="r") for r in range(WORLD)]
        rows = {s.shape for s in self.shards}
        if len(rows) != 1:
            raise ValueError(f"{root}: the embedding shards differ in shape ({sorted(rows)})")
        self.rows_per_shard, self.hidden = self.shards[0].shape
        self.vocab = WORLD * self.rows_per_shard
        self._fds = None    # shard -> its file descriptor (_read_rows), False where the shards are not files

    def rows(self, ids) -> np.ndarray:
        """[len(ids), H] float32 rows of token ``ids`` (each below the shards' vocabulary)."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        if ids.size and (ids.min() < 0 or ids.max() >= self.vocab):
            raise ValueError(f"token ids outside the embedding table's {self.vocab} rows")
        out = np.empty((ids.size, self.hidden), np.float32)
        shard, row = np.divmod(ids, self.rows_per_shard)
        if self._read_rows(out, shard, row):
            return out
        for s in np.unique(shard):
            at = np.flatnonzero(shard == s)
            out[at] = self.shards[int(s)][row[at]]
        return out

    def _read_rows(self, out, shard, row) -> bool:
        """Each row read from its shard file into ``out`` (one preadv a row, from the page cache): a first touch of a
        mapped page faults it into this process's page table, which cost a prefill rank 2-8 ms a chunk (and its peers
        waited at the first collective), a read pays a copy. False (nothing read) where the shards are not files
        (np.memmap's filename and offset)."""
        stride = self.hidden * 4
        if self._fds is None:
            if not all(isinstance(s, np.memmap) and s.filename and s.dtype == np.float32 for s in self.shards):
                self._fds = False
                return False
            self._fds = {}
        elif self._fds is False:
            return False
        for i, (s, r) in enumerate(zip(shard.tolist(), row.tolist())):
            fd = self._fds.get(s)
            if fd is None:
                fd = self._fds[s] = os.open(self.shards[s].filename, os.O_RDONLY)
            if os.preadv(fd, [memoryview(out[i]).cast("B")], self.shards[s].offset + r * stride) != stride:
                raise OSError(f"a short read of embedding row {r} from {self.shards[s].filename}")
        return True


def prefill_rank_rows(table, ids, rank: int, T: int = CHUNK) -> np.ndarray:
    """[128, H] float32: rank ``rank``'s rows of a T-token chunk whose tokens are ``ids`` (at most T): chunk rows
    Tr r .. Tr r + Tr - 1 (Tr = T / 128) at rows 0 .. Tr - 1, zero past the chunk's tokens (the last chunk's padding)
    and past Tr (the small program's 64 rows a rank). ``table.rows(ids)`` gives embedding rows."""
    ids = np.asarray(ids).reshape(-1)
    if ids.size > int(T):
        raise ValueError(f"{ids.size} tokens: a chunk holds {T}")
    tr = int(T) // WORLD
    lo = int(rank) * tr
    mine = ids[lo:lo + tr]
    out = np.zeros((CHUNK_ROWS, table.hidden), np.float32)
    if mine.size:
        out[:mine.size] = table.rows(mine)
    return out


# -------------------------------------------------------------------------------------------------------- decode
def decode_slot_tables(slots, rows: int, nslot: int) -> tuple:
    """(gslot [rows, 1], own [16 NRS, 1], lsrc [rows, 1]) int32 of a step of ``rows`` request rows (the batch bucket R)
    whose real rows hold cache slots ``slots`` (a padding row reads slot 0 and owns no
    ring: own[g] = R for every slot no real row holds). The paged global path no longer reads gslot; the step still
    takes it."""
    slots = [int(g) for g in slots]
    if len(slots) > rows:
        raise ValueError(f"{len(slots)} requests in a step of {rows} rows")
    if len(set(slots)) != len(slots) or any(not 0 <= g < nslot for g in slots):
        raise ValueError(f"cache slots {slots}: distinct slots among {nslot} expected")
    nrs = -(-int(nslot) // DEVICES)
    gslot = np.zeros((rows, 1), np.int32)
    own = np.full((DEVICES * nrs, 1), rows, np.int32)
    lsrc = np.zeros((rows, 1), np.int32)
    for i, g in enumerate(slots):
        gslot[i, 0] = g
        own[g, 0] = i
        lsrc[i, 0] = (g % DEVICES) * nrs + g // DEVICES
    return gslot, own, lsrc


def store_row(p: int) -> tuple:
    """(device, chunk k, row) of position p in the global stores: row ``p % 1024`` of the request's page of chunk k
    (``ptab[k]``) on device ``(p // 1024) % 16``."""
    return (p // BLOCK) % DEVICES, p // CHUNK, p % BLOCK


def step_tr(rows: int, S: int = 1) -> int:
    """A rank's rows Tr of the step block of a ``rows`` x ``S`` step: the smallest Bp = 8 Tr holding its rows and the
    even pad row of an odd count (decode/layer.py step_tr). Rank (d, j) owns block rows Tr j .. Tr j + Tr - 1."""
    b = int(rows) * int(S)
    for tr in STEP_TRS:
        if POSITIONS * tr >= b + b % 2:
            return tr
    raise ValueError(f"a step of {rows} x {S} rows: a step block holds at most {STEP_ROWS}")


def step_block(rows: int, S: int = 1) -> int:
    """Rows Bp = 8 Tr of the step block of a ``rows`` x ``S`` step."""
    return POSITIONS * step_tr(rows, S)


def decode_step_meta(p0s, ptab, rows: int, device: int, S: int = 1) -> tuple:
    """Device ``device``'s per-step metadata (paged) for real rows at positions ``p0s`` with
    page tables ``ptab`` [>= len(p0s), MAXC] (``decode_page_tables``), padded to ``rows`` requests: am [rows, 8]
    float32 (n_d, p0), kdst [Bp, 1] int32 (each new token's absolute row in a layer's [NPAGE 1024, d] store: row
    p % 1024 of its chunk's page on the owner device, of the sink page 0 elsewhere), ridx [Bp, 1] int32 (its ring
    index). A padding row is at position 0 and writes row 0 of the sink page (its ring is written by no device: own[]
    names no padding row)."""
    p0s = [int(p) for p in p0s]
    ptab = np.asarray(ptab)
    if len(p0s) > rows or rows * S > STEP_ROWS or ptab.ndim != 2 or ptab.shape[0] < len(p0s):
        raise ValueError(f"{len(p0s)} positions, page tables {ptab.shape}, in a step of {rows} x {S} rows")
    maxc = ptab.shape[1]
    bp = step_block(rows, S)
    am = np.zeros((rows, 8), np.float32)
    kdst = np.zeros((bp, 1), np.int32)
    ridx = np.zeros((bp, 1), np.int32)
    for i, p0 in enumerate(p0s):
        full, rem = divmod(p0, CHUNK)
        am[i, 0] = full * BLOCK + min(max(rem - device * BLOCK, 0), BLOCK)
        am[i, 1] = p0
        for t in range(S):
            p = p0 + t
            dv, k, row = store_row(p)
            if k >= maxc:
                raise ValueError(f"position {p} is in chunk {k}: the page tables hold {maxc} (past the served context)")
            page = int(ptab[i, k])
            if page == SINK_PAGE:
                raise ValueError(f"position {p} of step row {i}: its chunk {k} has no page (the sink page 0)")
            kdst[i * S + t, 0] = (page if dv == device else SINK_PAGE) * BLOCK + row
            ridx[i * S + t, 0] = p % RING
    return am, kdst, ridx


def decode_inv_freq(theta: float) -> np.ndarray:
    """The decode's RoPE inverse frequencies, (float64 -> f32)."""
    return (1.0 / (theta ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM))).astype(np.float32)


def decode_rope(p0s, theta: float, rows: int, S: int = 1) -> tuple:
    """(cos, sin) [Bp, 64] float32 of the step block's rows (a ``rows`` x ``S`` step): row S i + t at position
    p0_i + t, padding rows at 0."""
    if len(p0s) > rows:
        raise ValueError(f"{len(p0s)} positions in a step of {rows} rows")
    pos = np.zeros(step_block(rows, S), np.float64)
    for i, p0 in enumerate(p0s):
        pos[i * S:(i + 1) * S] = np.arange(int(p0), int(p0) + S)
    ang = np.outer(pos.astype(np.float32), decode_inv_freq(theta)).astype(np.float32)
    return np.cos(ang), np.sin(ang)


def decode_ring_positions(p0s, rows: int) -> np.ndarray:
    """rpos [rows, 1024] float32: each real row's ring positions max(0, p0 - 1024) .. p0 - 1 at index p % 1024, -1e9
    elsewhere (empty) and on padding rows."""
    rpos = np.full((rows, RING), -1e9, np.float32)
    for i, p0 in enumerate(p0s):
        ps = np.arange(max(0, int(p0) - RING), int(p0))
        rpos[i, ps % RING] = ps
    return rpos


def decode_consts(S: int = 1) -> tuple:
    """(tcol [8 S, 1], cbias [8 S, S]) float32 (at S tokens a request)."""
    tcol = np.array([[t] for _ in range(8) for t in range(S)], np.float32)
    cbias = np.array([[0.0 if tt <= t else -1e30 for tt in range(S)] for _ in range(8) for t in range(S)], np.float32)
    return tcol, cbias


def bones() -> np.ndarray:
    """[128, 128] float32 block-diagonal ones, 8 x 8 blocks (decode/layer.py _rms128 at Tr = 16; smaller blocks build
    their own on the device)."""
    i = np.arange(128) // 8
    return (i[:, None] == i[None, :]).astype(np.float32)


def kernel_digest() -> str:
    """A digest of the Ergo kernel sources the serving graphs trace (kernels/*.py, decode/*.py but the runner): the NKI
    compile cache keys on the wrapper's source and arguments, not on the kernels it calls, so the wrappers take this
    digest and an edit compiles again (the GLM-5.2 _VENDOR_DIGEST pattern). Also the model's fleet digest."""
    root = Path(__file__).resolve().parent.parent
    files = sorted(p for d in ("kernels", "decode") for p in (root / d).glob("*.py"))
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def decode_moe() -> str:
    """The decode step's routed-expert layout (``SGLANG_NEURON_ERGO_DECODE_MOE``: ``ep``, the default, or ``tp``)."""
    value = os.environ.get(DECODE_MOE_ENV, "").strip().lower() or "ep"
    if value not in ("ep", "tp"):
        raise ValueError(f"{DECODE_MOE_ENV}={value!r}: ep (EP16 x TP8, the default) or tp (expert-TP, pack_dec.py)")
    return value
