# SPDX-License-Identifier: Apache-2.0
"""The Ergo runtime: the platform's NeuronModelRuntime (buckets, compile, warm-up with its SPMD NEFF check and in-place
proof, async execution, the decode token I/O) with the Ergo graphs' own step inputs. An aggregated server builds one
per phase.

Prefill (serve/graph.ErgoPrefillGraph): one request's chunk a forward (the platform admits one request per prefill),
launched as 17 programs (``run_prefill``): segment 0 (the dense-first program of the chunk's prior tier), segments
1..15 (one shared program of that tier, its layer base the run-time rinfo row's L0, its operands and dense stand-ins
inputs of each call; the caches and the page-attached tails pool are buffers every call shares), then the
first-token program on the last segment's rows. Each call goes through the
platform's ``_submit`` (one model execution each, the program-switch fence between programs) and the step's one result
is ``step_output``'s: the first-token call's id, pending under async execution. The chunk's inputs are built once:
the chunk index c = cached tokens / 16384 (forwards start on the chunk grid: --chunked-prefill-size 16384, and a radix
hit of the chunk-keyed tree is whole pages, so a hit's first forward is the chunk past them), the cache slot g =
request row - 1 (its ring), the chunk's end L_c = cached + new tokens, the request's page table (``req_to_token[row,
16384 k] // 16384`` for its chunks so far, the current one included, padded with the sink page 0: the segments write
chunk c into page ptab[c], its tails checkpoint too, and stage the prior chunks and the previous chunk's tails from
theirs, which on a hit are the cached pages another request computed: no copy); this rank's 128
embedding rows, gathered on the host from the pack's memory-mapped vocabulary shards (serve/layout.EmbeddingShards: a
prefill rank needs the rows of its own 128 tokens, which any shard may hold, and a device lookup would all-reduce the
chunk's 512 MB of rows), the 16 segments' rinfo rows, this rank's RoPE rows, and the prior tier's marker (the smallest
compiled tier >= c). Chunk 0 of a prompt of at most 8192 tokens with nothing cached runs the small program instead
(layout.prefill_T, when the launch serves it: layout.small_prefill): a T = 8192 chunk at prior tier 0, 64 embedding
rows a rank (padded to 128), RoPE rows of 512 positions a device, and the first-token call's own rinfo row
(layout.first_token_end) so the 16384 first-token program reads it. With the resume program (layout.resume_prefill), a
forward whose work fits one resume span (layout.RESUME_TS: 4096 or 8192) runs it instead (layout.prefill_plan): from
its start on the page grid, or past a partial-page hit's blocks (mem_cache.partial_pages: the tree hands the hit over
by request row, ``PENDING``, and the span copies the hit's blocks into the request's own page, copy-on-write in the
kernel): 16 segment launches at the resume tier, then the first token. ``_warm_shapes`` names
every program (segment 0 and segment n of each tier the context reaches, the small and resume programs', and the
first token), each compiled and proven in place at start (``_warm_each``), so a step never compiles.

Decode (serve/graph.ErgoDecodeGraph): the platform's decode inputs (the batch's tokens on the device, positions)
plus the step's tables, built on the host from the positions SGLang holds there and the batch's request rows (the
GLM-5.2 GK runtime's arrangement): slot tables (gslot / own / lsrc), the page tables ([R MAXC, 1], request i's at rows
i MAXC .., padding rows all page 0), this device's store and ring rows of the new tokens (am / kdst from the page
tables / ridx), the RoPE rows and the ring positions. Nothing is read back; the graph returns each row's greedy id.

A PD role builds one of the two (models/host.py builds the role's phase alone): a prefill node warms only the prefill
programs, a decode node only the decode graphs. A PD prefill also notes each forward's SGLang pages under the request's
slot, which the KV handoff's send looks up for the ring (models/ergo/pd)."""
from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import torch

from sglang_neuron.backend.device_io import upload_many, wait_launches
from sglang_neuron.model_executor import program_fence
from sglang_neuron.model_executor.graph_runner import NeuronModelRuntime
from sglang_neuron.model_executor.runtime_init import neuron_device
from sglang_neuron.models.ergo.serve import layout as L

logger = logging.getLogger(__name__)
# the background reader of the segments' MoE capacity flags (ErgoRuntime._watch_drops)
_drop_reader = None
RECOVER_ENV = "SGLANG_NEURON_ERGO_MOE_RECOVER"
FORCE_SAFE_ENV = "ERGO_DBG_FORCE_SAFE"     # debug: every prefill forward on the safe spans


def recovery_tier(context: int, resume: bool, xnode: bool, rank: int = 0) -> int:
    """The safe span program's tier marker (layout.safe_tier) where a forward whose MoE left out routes runs again on
    it, else 0 (the drops are only logged): it needs the resume program, RECOVER_ENV not 0 and a one-node prefill. A
    cross-node stage runs only part of the segments, and the other stage's flags do not reach it."""
    if not resume or os.environ.get(RECOVER_ENV, "1") == "0":
        return 0
    if xnode:
        if rank == 0:
            logger.warning("[ergo] %s: a cross-node prefill stage does not re-run forwards whose MoE left out routes "
                           "(the other stage's flags do not reach it); they are logged only", RECOVER_ENV)
        return 0
    return L.safe_tier(context)


class _Inline:
    """A drop count read on the calling thread at result() (ErgoRuntime._watch_drops inline)."""

    def __init__(self, read):
        self._read, self._value = read, None

    def result(self):
        if self._read is not None:
            self._value, self._read = self._read(), None
        return self._value


def _group_max_list(values) -> list:
    """The elementwise max of ``values`` (the same length on every rank) over this rank's TP group (a collective: every
    rank calls it together): one shared-memory round on one node, else gloo."""
    import torch.distributed as dist
    from sglang.srt.distributed.parallel_state import get_tp_group

    group = get_tp_group().cpu_group
    try:
        from sglang_neuron.disaggregation import poll_reduce as PR

        ranks = dist.get_process_group_ranks(group)
        from sglang_neuron.distributed.node_shm_min import shm_supported

        if shm_supported() and PR._on_one_node(ranks):
            seg = PR._local_shm(group, ranks, "moedrop", op="max", dtype=np.int32)
            return [int(v) for v in seg.reduce([int(v) for v in values])]
    except ImportError:
        pass
    t = torch.tensor([int(v) for v in values], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return [int(v) for v in t]

# the prefill's programs (ErgoRuntime._warm_shapes kinds): segment 0 (dense first), a later segment, the first token
SEG0, SEGN, FIRST = "ergo_seg0", "ergo_segn", "ergo_first"
PROGRAMS = (SEG0, SEGN, FIRST)
# a diagnostic (not an SGLANG_NEURON_* knob: off the launch registry): after each prefill forward every rank reads back
# its 16 segments' rows and logs those with non-finite words (by segment, real rows / pad rows), rank 0 the first token
# too. "async": on a background thread, the serving path's timing kept (the token-0 NaN, below, showed under it);
# "1": the scheduler waits for each read (that wait alone hid the NaN)
NANDIAG_ENV = "ERGO_SERVE_NANDIAG"
# a diagnostic (off the launch registry, like NANDIAG_ENV): after each forward that launches the first token every rank
# reads back the request's store blocks of every page and its ring and logs an md5 a page (global layers 0..7 and
# 8..15 apart) and of the ring's layer halves, so a cross-node tail's caches (the other stages' merge included) compare
# with a one-node prefill's, rank by rank and page by page. "1": on; a path: on while that file exists
KVSUM_ENV = "ERGO_SERVE_KVSUM"


def _kvsum_on() -> bool:
    value = os.environ.get(KVSUM_ENV, "").strip()
    return value == "1" or (value not in ("", "0") and os.path.exists(value))


class ErgoRuntime(NeuronModelRuntime):
    """One phase's runtime of the Ergo graphs (the module docstring)."""

    def __init__(self, model_runner, sgl_model, phase=None):
        super().__init__(model_runner, sgl_model, phase=phase)
        graph = self.model_graph
        self._ergo_rank = int(graph.rank)
        self._ergo_device = L.rank_coords(self._ergo_rank)[0]
        self._ergo_geo = graph.geo
        self._ergo_theta = float(graph.dims.rope_theta)
        # the batch's request rows, set around each step (run_prefill / run_decode); None at warm-up
        self._ergo_rows = None
        self._ergo_embedding = None
        self._ergo_markers = {}
        self._check_served()
        self._ergo_tiers = L.served_tiers(self._ergo_geo.context) if self.graphs == "prefill" else ()
        # the small prefill program (T = 8192, chunk 0 of a short prompt), when the launch serves it
        self._ergo_small = self.graphs == "prefill" and L.small_prefill()
        # the resume program (RESUME_TS spans from any 1024-aligned start) and the partial-page entries it reads
        self._ergo_resume = self.graphs == "prefill" and L.resume_prefill()
        # its prior tiers (layout.resume_tiers): a span runs at the smallest that holds its pages
        self._ergo_rtiers = L.resume_tiers(self._ergo_geo.context) if self._ergo_resume else ()
        if self._ergo_resume and L.partial_pages() > 0:
            from sglang_neuron.mem_cache import chunk_keyed_tree

            chunk_keyed_tree.set_partial_policy(chunk_keyed_tree.PartialPolicy(
                block=L.RESUME_BLOCK, max_entries=L.partial_pages(), accept=_accept_partial))
        # a PD prefill notes each forward's SGLang pages under the request's cache slot: the KV handoff's send names
        # the pages, and the ring is the slot's (models/ergo/pd/placement.PrefillPageSlots)
        from sglang_neuron.models.phase import model_phase

        self._ergo_notes_pages = self.graphs == "prefill" and model_phase() == "prefill"
        # a cross-node prefill stage (serve/xnode.py): the tail runs the last segments of each span on the head's rows,
        # the head the first segments of every span the tail describes
        self._xnode = None
        if self.graphs == "prefill" and model_phase() == "prefill":
            from sglang_neuron.models.ergo.serve import xnode

            self._xnode = xnode.attach(self)
        # the safe span program, loaded with the resume program: a forward whose MoE left out routes runs again on it
        # (_late_check); SGLANG_NEURON_ERGO_MOE_RECOVER=0 only logs them (_watch_drops), as a cross-node stage does
        self._ergo_safe = recovery_tier(self._ergo_geo.context, self._ergo_resume, self._xnode is not None,
                                        self._ergo_rank)
        # slot -> (request id, its prefill forwards for the late check: start, cached, ids, drop count future)
        self._ergo_checks = {}
        if model_phase() == "decode":
            # a PD decode's radix hit never covers the page of the prompt's last token: that page's send carries the
            # request's ring (models/ergo/pd/handoff.transfer_page_indices)
            from sglang_neuron.mem_cache import chunk_keyed_tree

            chunk_keyed_tree.set_decode_tail_tokens(1)

    def _check_served(self) -> None:
        problems = []
        if self._ergo_geo is None:
            problems.append("no caches bound: the host builds them with SGLang's pools (configure_kv_cache)")
        elif int(self.buckets.max_model_len) > L.store_rows(self._ergo_geo.context) * L.DEVICES:
            problems.append(f"a context of {self.buckets.max_model_len} past the caches' "
                            f"{L.store_rows(self._ergo_geo.context) * L.DEVICES} positions")
        if self.graphs == "prefill" and list(self.buckets.prefill_token_buckets) != [L.CHUNK]:
            problems.append(f"the prefill buckets {self.buckets.prefill_token_buckets}: the segments run one "
                            f"{L.CHUNK}-token chunk (--chunked-prefill-size {L.CHUNK})")
        if self.graphs == "decode" and max(self.buckets.num_seqs_buckets) > L.STEP_ROWS:
            problems.append(f"decode batches up to {max(self.buckets.num_seqs_buckets)}: a step block holds "
                            f"{L.STEP_ROWS} requests")
        if (self.graphs == "decode" and L.decode_moe() == "tp"
                and max(self.buckets.num_seqs_buckets) > L.DECODE_MOE_TP_ROWS):
            problems.append(f"decode batches up to {max(self.buckets.num_seqs_buckets)} with {L.DECODE_MOE_ENV}=tp: "
                            f"the expert-TP step runs at most {L.DECODE_MOE_TP_ROWS} requests (--max-running-requests)")
        if self.sampler_mode != "greedy":
            problems.append(f"SGLANG_NEURON_SAMPLER={self.sampler_mode}: the kernels' heads select greedily")
        if problems:
            raise ValueError("the Ergo runtime cannot serve:\n  - " + "\n  - ".join(problems))

    def _warm_shapes(self) -> list:
        """The prefill's programs: segment 0 and segment n of every prior tier the context reaches, and the first
        token (kinds PROGRAMS); the decode's are the platform's (one graph per batch bucket)."""
        if self.graphs == "prefill":
            small = [(kind, L.SMALL_T, 0) for kind in (SEG0, SEGN)] if self._ergo_small else []
            resume = ([(kind, T, tier) for tier in self._ergo_rtiers for T in L.RESUME_TS for kind in (SEG0, SEGN)]
                      if self._ergo_resume else [])
            resume += [(kind, L.SAFE_T, self._ergo_safe) for kind in (SEG0, SEGN) if self._ergo_safe]
            return ([(kind, L.CHUNK, tier) for tier in self._ergo_tiers for kind in (SEG0, SEGN)] + small + resume
                    + [(FIRST, L.CHUNK, None)])
        return super()._warm_shapes()

    def _synthetic_inputs(self, kind: str, bucket: int, context: Optional[int] = None) -> dict:
        """One prefill program's warm-up call: a chunk 0 of slot 0 (no request holds a slot at warm-up) whose page
        table is all the sink page 0, segment 0 or 1 of a ``bucket``-token chunk (CHUNK, or SMALL_T: the small
        program) at tier ``context``, or the first token."""
        if kind not in PROGRAMS:
            return super()._synthetic_inputs(kind, bucket, context)
        ptab = np.zeros((self._ergo_geo.prefill_ptab_rows, 1), np.int32)
        chunk = self._chunk_inputs(np.ones(int(bucket), np.int64), cached=0, slot=0, ptab=ptab,
                                   tier=0 if context is None else int(context), T=int(bucket),
                                   start=0 if context is not None and L.is_resume(bucket, context) else None)
        if kind == FIRST:
            return self._first_kwargs(chunk["h"], chunk)
        return self._segment_kwargs(0 if kind == SEG0 else 1, chunk["h"], chunk)

    def _program_targets(self, kind: str, kwargs: dict) -> dict:
        """The tensors a prefill program writes in place: a segment the caches and the tails pool, the first token
        none."""
        if kind == FIRST:
            return {}
        return self.model_graph.in_place_targets()

    def _warm_each(self, shapes, group) -> None:
        """The platform's warm call of each shape, with each prefill program's own in-place proof (a graph's
        in_place_targets covers every program of the family, and the first-token program writes none of them)."""
        if self.graphs != "prefill":
            return super()._warm_each(shapes, group)
        from sglang_neuron.backend import envs as backend_envs
        from sglang_neuron.backend import executor_cache, spmd_check
        from sglang_neuron.model_executor.graph_runner import _output_tensor, check_in_place

        for kind, bucket, context in shapes:
            logger.info("[ergo] warm %s tier=%s", kind, context)
            kwargs = self._synthetic_inputs(kind, bucket, context)
            targets = self._program_targets(kind, kwargs)
            armed = bool(targets) and not backend_envs.SGLANG_NEURON_CPU_MODE
            with spmd_check.warming(f"{self.graphs}:{kind}:{bucket}:{context}", group, self.tp_size):
                if armed:
                    executor_cache.arm_writeback()
                out = self.compiled(**kwargs)
                _ = _output_tensor(out).cpu()
            written = executor_cache.take_writeback() if armed else None
            if armed:
                check_in_place(written, targets, kind)
        # the non-final chunk's step row, made here so its upload is ordered before every served launch (_no_token)
        self._no_token()

    # step entry points: the batch's request rows for build_model_inputs (which reads the metadata only)
    def run_prefill(self, fb, md, bucket: Optional[int] = None, pp_proxy=None):
        """One request's chunk as 16 segment launches and the first-token launch (the module docstring); chunk 0 of a
        short prompt on the small program."""
        if pp_proxy is not None:
            raise RuntimeError("a pipeline boundary reached the Ergo runtime, which runs no pipeline stage")
        if md.batch_size != 1:
            raise RuntimeError(f"the Ergo prefill runs one request's chunk per forward, not {md.batch_size}")
        n, cached = int(md.num_tokens), int(md.cached_seq_len)
        chunk_index = L.chunk_index(cached, n)
        rows = fb.req_pool_indices.to("cpu").reshape(-1)[:1].numpy()
        slot = L.slot_of_request_row(int(rows[0]), self._ergo_geo.nslot)
        if chunk_index == 0 and self._ergo_rank == 0:
            logger.info("[ergo] a prompt takes cache slot %d", slot)
        if self._ergo_notes_pages:
            from sglang_neuron.models.ergo.pd.placement import PAGE, PREFILL_PAGE_SLOTS

            locs = fb.out_cache_loc.to("cpu")[:n].to(torch.int64).numpy()
            rids = getattr(fb, "rids", None)
            PREFILL_PAGE_SLOTS.note(np.unique(locs // PAGE), slot, rid=rids[0] if rids else None)
        ids = fb.input_ids.to("cpu")[:n].to(torch.int64).numpy()
        ptab = L.prefill_page_table(self._req_to_token()[int(rows[0])], cached + n, self._ergo_geo)
        plan = self._resume_start(int(rows[0]), cached, n, ptab)
        if self._ergo_safe and os.environ.get(FORCE_SAFE_ENV) == "1":
            # debug: every forward on the safe spans (the reference of a recovered forward)
            return self._run_resume(ids, cached, (plan[0] if plan else cached, L.SAFE_T), slot, ptab, fb,
                                    tier=self._ergo_safe)
        if plan is not None:
            return self._run_resume(ids, cached, plan, slot, ptab, fb)
        T = L.prefill_T(cached, n, self._ergo_small)
        tier = 0 if T != L.CHUNK else L.tier_of(chunk_index, self._ergo_tiers)
        prompt_end = _is_prompt_end(fb, cached + n)
        # the step row of a chunk that does not end the prompt: its constant exists before the segments launch, so its
        # first upload is ordered before them and the step's launch event covers it (_no_token)
        no_token = None if prompt_end else self._no_token()
        tail = self._xnode_tail()
        span = dict(cached=cached, slot=slot, ptab=ptab, tier=tier, T=T)
        # the head starts on the span before this node's upload fence waits for its previous forward
        step = tail.send_span(ids, prompt_end=prompt_end, **span) if tail is not None else None
        chunk = self._chunk_inputs(ids, embed=tail is None, **span)
        poster = self._early_poster(fb, cached, n, slot, ptab) if tail is None or tail.merges else None
        held, h = [], chunk["h"] if tail is None else self._xnode_rows(tail, step, poster)
        if tail is not None and not prompt_end:
            # the next forward goes to the head now, while this node runs this chunk: the launches below return only
            # as the in-flight bound retires them (device_io.before_launch), most of the chunk later
            self._xnode_prefetch(tail, fb, cached + n, slot, ptab)
        diag = [] if os.environ.get(NANDIAG_ENV) in ("1", "async") else None
        flags = []
        for s in self._segments():
            kwargs = self._segment_kwargs(s, h, chunk)
            out, seg_event = self._submit(kwargs, phase="prefill")
            held.append(kwargs)
            h = out["rows"]
            flags.append(out["flag"])
            if diag is not None:
                diag.append(h)
            if poster is not None:
                poster.launched(s, seg_event)
                poster.poll()
        if diag is not None:
            self._nandiag([(cached, cached + n, T, diag)], seg_event, fb, slot, ptab, None)
        drops = self._watch_drops(flags, seg_event, cached, cached + n, T,
                                  inline=prompt_end and bool(self._ergo_safe) and tail is None)
        self._note_forward(fb, slot, cached, cached, ids, drops)
        if not prompt_end:
            # SGLang drops the token of a chunk that does not end the prompt: no first-token launch (nor its two
            # program switches), the step's one row is a constant read after the last segment
            if poster is not None:
                poster.forward_launched()
                poster.poll()
            return self.step_output([no_token], torch.zeros(1, dtype=torch.int64), seg_event, phase="prefill",
                                    keep_alive=held)
        kwargs = self._first_kwargs(h, chunk)
        out, event = self._submit(kwargs, phase="prefill")
        held.append(kwargs)
        if diag is not None:
            self._nandiag([], event, fb, slot, ptab, out["token_ids"])
        if poster is not None:
            poster.forward_launched()
            poster.poll()
        if _kvsum_on():
            self._kvsum(event, slot, ptab, cached + n)
        again = self._late_check(fb, slot, ptab, poster)
        if again is not None:
            return again
        # the step's one row is the first-token call's id; the calls' inputs live until it is read
        return self.step_output([out["token_ids"]], torch.zeros(1, dtype=torch.int64), event, phase="prefill",
                                keep_alive=held)

    def _kvsum(self, event, slot: int, ptab, end: int) -> None:
        """KVSUM_ENV: md5 of this rank's store blocks of each of the request's pages (global layers 0..7 | 8..15) and of
        its slot's ring blocks (local 0..23 | 24..47, on the slot's device), logged with the read time."""
        import hashlib
        import time

        from sglang_neuron.backend import device_io

        t0 = time.monotonic()
        caches = self.model_graph.caches
        pages = [int(p) for p in np.asarray(ptab).reshape(-1)[:L.chunks_of(end)]]
        names, views = [], []
        for i, p in enumerate(pages):
            for key in ("kst", "vst"):
                for g in range(L.N_GLOBAL):
                    names.append(f"p{i}{'a' if g < 8 else 'b'}")
                    views.append(caches[key][g, p])
        if self._ergo_device == slot % L.DEVICES:
            rs = slot // L.DEVICES
            for key in ("kr", "vr"):
                for li in range(L.N_LOCAL):
                    names.append(f"r{'a' if li < 24 else 'b'}")
                    views.append(caches[key][li, rs])
        sums = {}
        for at in range(0, len(views), 256):      # bounded host memory: 64 MiB a read
            host = device_io.readback_many(views[at:at + 256], event)
            for name, h in zip(names[at:at + 256], host):
                sums.setdefault(name, hashlib.md5()).update(h.contiguous().view(torch.uint8).numpy().tobytes())
        logger.info("[ergo] kvsum rank %d slot %d end %d pages %s (%.1f s): %s", self._ergo_rank, slot, end, pages,
                    time.monotonic() - t0, " ".join(f"{k}={v.hexdigest()[:10]}" for k, v in sums.items()))

    def _note_forward(self, fb, slot: int, cached: int, start: int, ids, drops) -> None:
        """Note a prefill forward of the slot's request for its late check (_late_check): [start, cached + len(ids)),
        its tokens and the future of its MoE drop count (_watch_drops). A new request in the slot starts a new list."""
        if not self._ergo_safe or self._xnode_tail() is not None:
            return
        rids = getattr(fb, "rids", None)
        rid = rids[0] if rids else None
        notes = self._ergo_checks.get(slot)
        if notes is None or notes[0] != rid or cached == 0:
            notes = self._ergo_checks[slot] = (rid, [])
        # a copy: ``ids`` views the batch's host input_ids, a buffer the next forward of the request overwrites (a
        # rerun from this forward read the later forward's tokens in its place)
        notes[1].append((int(start), int(cached), np.array(ids, dtype=np.int64, copy=True), drops))

    def _late_check(self, fb, slot: int, ptab, poster):
        """At the forward that ends a prompt (after its first-token launch): whether any forward of the request left out
        MoE routes on any rank (their drop counts, read in the background, this forward's once it has run; the TP
        group's max). None when none did (the forward's own output stands, the usual case: no wait but this forward's
        own completion and one group round). Else the request's positions from the first such forward to the end run
        again as safe spans (layout.SAFE_T at the safe tier: a capacity no routing passes), which rewrite its pages and
        ring and give the first token. A PD prefill whose earlier forward's pages already went to the decode keeps its
        result (logged): only the last forward's pages are still the prefill's to rewrite."""
        if not self._ergo_safe or self._xnode_tail() is not None:
            return None
        notes = self._ergo_checks.pop(slot, (None, []))[1]
        if not notes:
            return None
        local = [max(0, int(d.result())) if d is not None else 0 for _, _, _, d in notes]
        over = _group_max_list(local)
        k = next((i for i, v in enumerate(over) if v > 0), None)
        if k is None:
            return None
        start, end = notes[k][0], notes[-1][1] + len(notes[-1][2])
        if k < len(notes) - 1 and self._ergo_notes_pages:
            # a PD prefill already sent that forward's pages to the decode: the request keeps its result (the drops are
            # logged, here and by _watch_drops) rather than being aborted
            if self._ergo_rank == 0:
                rids = getattr(fb, "rids", None)
                logger.warning("[ergo] request %s: MoE capacity exceeded in [%d, %d), a forward whose pages went to the "
                               "decode already: the result is kept with those routes left out", rids[0] if rids else None,
                               start, notes[k][1] + len(notes[k][2]))
            return None
        if poster is not None:
            poster.state.failed = True     # the send after the forward writes every entry again
        ids = np.concatenate([notes[k][2][start - notes[k][1]:]] + [n_[2] for n_ in notes[k + 1:]])
        if self._ergo_rank == 0:
            logger.warning("[ergo] MoE capacity exceeded in a forward of [%d, %d): those positions run again as %d-token "
                           "safe spans", start, end, L.SAFE_T)
        self._ergo_src = 0
        return self._run_resume(ids, start, (start, L.SAFE_T), slot, ptab, fb, tier=self._ergo_safe)

    def _watch_drops(self, flags, event, start: int, end: int, T: int, inline: bool = False):
        """Read a forward's segment flags (the routes each segment's MoE capacity clamp left out, kernels/moe_device.py)
        on a background thread once ``event`` (its last segment) has run, and log a warning with the counts when any is
        not zero (``self.moe_drops``: the routes left out since launch, this rank). Off the forward's path: the flags
        are [1, 1] reads of finished launches. Returns the future of the forward's largest count on this rank;
        ``inline``: an object whose result() reads them on the calling thread (the late check of a prompt's last
        forward, which waits for them anyway: no thread handoff)."""
        global _drop_reader
        if _drop_reader is None and not inline:
            from concurrent.futures import ThreadPoolExecutor

            _drop_reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ergo-moe-drops")

        def read():
            from sglang_neuron.backend import device_io

            try:
                vals = [int(np.asarray(v).reshape(-1)[0]) for v in device_io.readback_many(flags, event)]
            except Exception:  # the watch never fails a forward
                logger.exception("[ergo] could not read the MoE capacity flags of [%d, %d)", start, end)
                return 0
            if any(vals):
                self.moe_drops = getattr(self, "moe_drops", 0) + sum(vals)
                logger.warning("[ergo] MoE capacity exceeded on rank %d: positions [%d, %d) (T %d) left out routes in "
                               "%d of %d segments (most of a segment's layers: %s); %d routes since launch",
                               self._ergo_rank, start, end, T, sum(1 for v in vals if v), len(vals), vals,
                               self.moe_drops)
            return max(vals) if vals else 0

        if inline:
            return _Inline(read)
        return _drop_reader.submit(read)

    def _nandiag(self, spans, event, fb, slot: int, ptab, token) -> None:
        """NANDIAG_ENV: read back the segments' rows of each span (start, end, T, [16 rows tensors]) and the first token
        after ``event``; log every segment with non-finite words (rows of real positions, pad rows) on this rank, and on
        every rank the forward's slot, pages and spans (ranks must agree). ``async``: a background thread reads, holding
        the tensors until then; ``1``: read here."""
        rids = getattr(fb, "rids", None)
        job = (list(spans), event, rids[0] if rids else None, int(slot),
               [int(p) for p in np.asarray(ptab).reshape(-1)[:8]], token)
        if spans:   # every rank: what this forward runs (ranks must agree: compare the lines across ranks)
            logger.info("[ergo] nandiag meta rank %d rid %s slot %d pages %s spans %s", self._ergo_rank, job[2],
                        job[3], job[4], [(a, b, T) for a, b, T, _ in spans])
        if os.environ.get(NANDIAG_ENV) != "async":
            self._nandiag_read(*job)
            return
        q = getattr(self, "_ergo_diag_q", None)
        if q is None:
            import queue
            import threading

            q = self._ergo_diag_q = queue.Queue()

            def worker():
                while True:
                    item = q.get()
                    try:
                        self._nandiag_read(*item)
                    except Exception:  # a diagnostic: never take the server down
                        logger.exception("[ergo] nandiag read failed")

            threading.Thread(target=worker, name="ergo-nandiag", daemon=True).start()
        q.put(job)

    def _nandiag_read(self, spans, event, rid, slot: int, pages, token) -> None:
        from sglang_neuron.backend import device_io

        tensors = [h for _s, _e, _T, hs in spans for h in hs] + ([token] if token is not None else [])
        host = device_io.readback_many(tensors, event)
        k = 0
        for start, end, T, hs in spans:
            tr = int(T) // L.WORLD
            real = max(0, min(tr, int(end) - int(start) - self._ergo_rank * tr))
            bad = []
            for s in range(len(hs)):
                x = host[k]
                k += 1
                rows = (~torch.isfinite(x.float())).reshape(x.shape[0], -1).any(dim=1)
                nr, npad = int(rows[:real].sum()), int(rows[real:].sum())
                if nr or npad:
                    bad.append((s, nr, npad))
            if bad:
                logger.warning("[ergo] nandiag rank %d rid %s slot %d pages %s span [%d, %d) T %d real rows %d: "
                               "non-finite rows (segment, real, pad) %s", self._ergo_rank, rid, slot, pages, start,
                               end, T, real, bad)
            elif self._ergo_rank == 0:
                logger.info("[ergo] nandiag rid %s slot %d pages %s span [%d, %d) T %d finite", rid, slot, pages,
                            start, end, T)
        if token is not None and self._ergo_rank == 0:
            logger.info("[ergo] nandiag rid %s first token %s", rid, host[-1].reshape(-1)[:1].tolist())

    def _resume_start(self, row: int, cached: int, n: int, ptab):
        """(start, T_r) of this forward's resume span (layout.prefill_plan), or None for the chunk programs; takes the
        request's partial-page hit (the tree's, by row) when it is this forward's."""
        from sglang_neuron.mem_cache.partial_pages import PENDING

        hit = PENDING.pop(row, None)
        partial, src = 0, 0
        if hit is not None:
            if hit.cached == cached and int(ptab[cached // L.CHUNK, 0]) == hit.own_page and hit.start < cached + n:
                partial, src = hit.start - cached, hit.src_page
            else:
                logger.warning("[ergo] a partial-page hit for row %d (cached %d, own page %d) does not match its "
                               "forward (cached %d, page %d): ignored", row, hit.cached, hit.own_page, cached,
                               int(ptab[cached // L.CHUNK, 0]))
        plan = L.prefill_plan(cached, n, resume=self._ergo_resume, partial=partial)
        if plan is None and partial:
            logger.warning("[ergo] a partial-page hit past the resume rule (cached %d + %d of %d): recomputed",
                           cached, partial, n)
            plan = L.prefill_plan(cached, n, resume=self._ergo_resume)
            src = 0
        self._ergo_src = src if plan is not None and plan[0] > cached else 0
        return plan

    def _early_poster(self, fb, cached: int, n: int, slot: int, ptab):
        """A PD prefill's per-segment sender of this forward's page and ring (models/ergo/pd/early_send), when the
        forward holds the prompt's last page; else None."""
        if not self._ergo_notes_pages:
            return None
        from sglang_neuron.models.ergo.pd import checksum, early_send

        rids = getattr(fb, "rids", None)
        if not rids or not early_send.enabled():
            return None
        page_index = (cached + n - 1) // L.CHUNK
        on_sent = None
        if checksum.directory():
            def on_sent(room, peer, runs):
                checksum.note_sent(room, peer.ergo_decode.rank, runs)
        try:
            return early_send.poster(rids[0], page_index, slot, int(ptab[page_index, 0]), on_sent)
        except Exception:  # the send after the forward still places everything
            logger.exception("[ergo] no early send for request %s", rids[0])
            return None

    def _run_resume(self, ids, cached: int, plan, slot: int, ptab, fb=None, tier=None):
        """The forward [cached, cached + n) as resume spans of T_r from ``start`` (``plan``; 16 segment launches each,
        one span as layout.prefill_plan picks them; the first copies the partial hit's blocks into the request's page
        when ``start`` is past ``cached``), then the first token after the last."""
        start, T = plan
        end = cached + len(ids)
        spans = L.resume_spans(start, end, T)
        safe = tier is not None
        tier = L.resume_tier_of(end, self._ergo_rtiers) if tier is None else tier
        if self._ergo_rank == 0:
            logger.info("[ergo] resume [%d, %d) after %d cached (+%d partial%s) in %d spans of %d at tier %d", start,
                        end, cached, start - cached, f", copy of page {self._ergo_src}" if self._ergo_src else "",
                        len(spans), T, tier)
        # the page and ring are final segment by segment in the last span only
        tail = self._xnode_tail()
        poster = (self._early_poster(fb, cached, len(ids), slot, ptab)
                  if fb is not None and (tail is None or tail.merges) else None)
        prompt_end = fb is None or _is_prompt_end(fb, end)
        held, h, chunk, flags = [], None, None, []
        diag = [] if os.environ.get(NANDIAG_ENV) in ("1", "async") else None
        for k, (s_, e_) in enumerate(spans):
            span = dict(cached=cached, slot=slot, ptab=ptab, tier=tier, T=T, start=s_,
                        src=self._ergo_src if k == 0 else 0)
            last_span = k == len(spans) - 1
            step = (tail.send_span(ids[s_ - cached:e_ - cached], prompt_end=prompt_end and last_span, **span)
                    if tail is not None else None)
            chunk = self._chunk_inputs(ids[s_ - cached:e_ - cached], embed=tail is None, **span)
            h = (chunk["h"] if tail is None
                 else self._xnode_rows(tail, step, poster if last_span else None))
            for s in self._segments():
                kwargs = self._segment_kwargs(s, h, chunk)
                out, seg_event = self._submit(kwargs, phase="prefill")
                held.append(kwargs)
                h = out["rows"]
                flags.append(out["flag"])
                if diag is not None:
                    if s == 0:
                        diag.append((s_, e_, T, []))
                    diag[-1][3].append(h)
                if poster is not None and last_span:
                    poster.launched(s, seg_event)
                    poster.poll()
        drops = self._watch_drops(flags, seg_event, start, end, T,
                                  inline=prompt_end and not safe and bool(self._ergo_safe) and tail is None)
        if not safe:
            self._note_forward(fb, slot, cached, start, ids, drops)
        kwargs = self._first_kwargs(h, chunk)
        out, event = self._submit(kwargs, phase="prefill")
        held.append(kwargs)
        if diag is not None:
            self._nandiag(diag, event, fb, slot, ptab, out["token_ids"])
        if poster is not None:
            poster.forward_launched()
            poster.poll()
        if _kvsum_on():
            self._kvsum(event, slot, ptab, end)
        if not safe and prompt_end:
            again = self._late_check(fb, slot, ptab, poster)
            if again is not None:
                return again
        return self.step_output([out["token_ids"]], torch.zeros(1, dtype=torch.int64), event, phase="prefill",
                                keep_alive=held)

    def run_decode(self, fb, md, bucket: int, context: Optional[int] = None, pp_proxy=None):
        self._ergo_rows = fb.req_pool_indices.to("cpu").reshape(-1)[: md.batch_size].numpy()
        try:
            return super().run_decode(fb, md, bucket, context, pp_proxy)
        finally:
            self._ergo_rows = None

    def _req_to_token(self) -> np.ndarray:
        """SGLang's req_to_token as a numpy view of its (host) storage, so its in-place writes stay visible (the
        platform attention backend's _req_to_token_np)."""
        r2t = self.model_runner.req_to_token_pool.req_to_token
        view = getattr(self, "_ergo_r2t", None)
        if view is None or view[0] is not r2t or view[1] != r2t.data_ptr():
            view = self._ergo_r2t = (r2t, r2t.data_ptr(), r2t.numpy())
        return view[2]

    def _slots(self, count: int) -> list:
        if self._ergo_rows is None:  # warm-up: no request
            return []
        return [L.slot_of_request_row(int(row), self._ergo_geo.nslot) for row in self._ergo_rows[:count]]

    def _embedding(self):
        if self._ergo_embedding is None:
            from sglang_neuron.models.ergo.serve.weights import pack_dir

            self._ergo_embedding = L.EmbeddingShards(pack_dir())
            if self._ergo_embedding.vocab < self.vocab_size:
                raise ValueError(f"the pack's embedding shards hold {self._ergo_embedding.vocab} rows, the checkpoint "
                                 f"{self.vocab_size} tokens")
        return self._ergo_embedding

    def _no_token(self):
        """A device [1] int32 zero: the step row of a chunk that does not end its prompt (never written).

        Its step's pending sample reads it after that step's last launch event (the copy thread's direct runtime
        read), and an upload is ordered only before the launches submitted after it (backend.device_io.upload_many):
        an upload queued after the segments may not have landed, or its tensor not even been bound, when the read
        runs (served: a garbage row refused as an id past the vocabulary, or "NeuronAllocator: tensor not bound in
        context", on a fresh server's first chunk that does not end its prompt). So it is made at the end of warm-up
        (``_warm_each``: every served launch comes after its upload), and run_prefill takes it before its first launch
        (a runtime built without that warm-up). A host read of it there fails with an NRT execution error on some ranks
        (hardware), so nothing reads it before a served step does."""
        token = getattr(self, "_ergo_no_token", None)
        if token is None:
            token = self._ergo_no_token = upload_many([torch.zeros(1, dtype=torch.int32)], neuron_device())[0]
        return token

    def _tier_marker(self, tier: int):
        marker = self._ergo_markers.get(tier)
        if marker is None:
            marker = self._ergo_markers[tier] = upload_many([torch.zeros(tier + 1, dtype=torch.int32)],
                                                            neuron_device())[0]
        return marker

    def build_model_inputs(self, md, token_ids: torch.Tensor, bucket: int, temperatures=None, token_plan=None,
                           seeds=None, filters=None, *, context: Optional[int] = None) -> dict:
        if md.is_prefill:
            raise RuntimeError("the Ergo prefill launches its segment programs from run_prefill; no single prefill "
                               "graph takes the platform's prefill inputs")
        out = super().build_model_inputs(md, token_ids, bucket, temperatures, token_plan, seeds, filters,
                                         context=context)
        out.update(self._decode_inputs(md, int(bucket)))
        return out

    def _xnode_tail(self):
        """This prefill's cross-node tail link (serve/xnode.py), None on a one-node prefill (or another stage)."""
        link = getattr(self, "_xnode", None)
        return link if link is not None and link.cfg.is_tail else None

    def _segments(self) -> range:
        """The segments this prefill runs of each span: all 16, or a cross-node tail's last ones."""
        link = getattr(self, "_xnode", None)
        return range(L.SEGMENTS) if link is None else link.cfg.segments

    def _xnode_prefetch(self, tail, fb, cached: int, slot: int, ptab) -> None:
        """Describe the request's next forwards to the other stages ahead (xnode.Tail.prefetch), up to the tail's
        depth: their ids, the plan run_prefill would pick for them, and the pages SGLang's allocator hands out next
        (xnode.next_pages: the free list's head, or the sorted free and staged pages; on a full pool the radix tree's
        LRU pages evicted now rather than at the allocation), after those of the forwards already described."""
        from sglang_neuron.models.ergo.serve import xnode

        rids = getattr(fb, "rids", None)
        req = xnode.REQS.get(rids[0]) if rids else None
        if req is None:
            return
        prompt = req.origin_input_ids
        allocator = self.model_runner.token_to_kv_pool_allocator
        if getattr(allocator, "free_pages", None) is None or cached % L.CHUNK:
            return
        wanted = min(tail.depth, -(-(len(prompt) - cached) // L.CHUNK))
        if wanted <= tail.ahead:
            return
        # the forwards described ahead are immutable (xnode.check_description): they must be this request's next
        # chunks, and the allocator must still be about to hand out their pages in their order; else no new one until
        # they are drained (a new guess on top of a stale one could name its page)
        pending = tail.pending()
        chunks = sorted(pending)
        if chunks and chunks != list(range(cached // L.CHUNK, cached // L.CHUNK + len(chunks))):
            return
        # the test knob xnode.MISGUESS_ENV: one more (free) page, the wrong guess
        wrong = xnode.misguess(tail)
        sched = xnode.SCHEDULER["scheduler"]
        pages = xnode.next_pages(allocator, wanted + (1 if wrong else 0), getattr(sched, "tree_cache", None))
        tail.note = f"{xnode.NEXT_PAGES_NOTE['note']}: {pages}"
        if [pending[c] for c in chunks] != pages[:len(chunks)]:
            return
        wrong = wrong and len(pages) > wanted
        ptab = np.array(ptab, np.int32, copy=True)
        for c in chunks:
            ptab[c, 0] = pending[c]
        while tail.ahead < wanted:
            k = tail.ahead
            at = cached + L.CHUNK * k
            n = min(L.CHUNK, len(prompt) - at)
            if n <= 0 or k >= len(pages):
                return
            ptab[at // L.CHUNK, 0] = pages[wanted if wrong else k]
            wrong = False
            ids = np.asarray(prompt[at:at + n], np.int64)
            plan = L.prefill_plan(at, n, resume=self._ergo_resume)
            if plan is not None:
                start, T = plan
                span = dict(cached=at, slot=slot, ptab=ptab.copy(), tier=L.resume_tier_of(at + n, self._ergo_rtiers),
                            T=T, start=start, src=0)
            else:
                T = L.prefill_T(at, n, self._ergo_small)
                tier = 0 if T != L.CHUNK else L.tier_of(L.chunk_index(at, n), self._ergo_tiers)
                span = dict(cached=at, slot=slot, ptab=ptab.copy(), tier=tier, T=T)
            # a page table names the request's chunks up to its own: a later chunk's entries stay the sink page
            span["ptab"][at // L.CHUNK + 1:, 0] = 0
            if tail.prefetch(ids, prompt_end=at + n >= len(prompt), **span) is None:
                return

    def _xnode_rows(self, tail, step: int, poster=None):
        """The head's rows of span ``step`` on this rank's device: the tail's first segment's input. The head merged
        its layers' KV of the span before it posted the rows (xnode.merge_blocks), so an early poster takes the head's
        segments as retired."""
        import time

        t0 = time.monotonic()
        rows = tail.await_rows(step)
        if poster is not None:
            for s in tail.cfg.upstream:
                poster.launched(s, None)
        h = upload_many([torch.from_numpy(rows)], neuron_device())[0]
        if self._ergo_rank == 0:
            last = tail.last
            logger.info("[ergo] xnode span %d: rows landed %.1f ms after the span was sent (waited %.1f ms here; head "
                        "ms launched / read / written %s; lookahead %s)", step,
                        (last.get("t_landed", t0) - last.get("t_send", t0)) * 1e3, (time.monotonic() - t0) * 1e3,
                        last.get("head_ms"), tail.stats)
        return h

    def _chunk_inputs(self, ids, *, cached: int, slot: int, ptab, tier: int, T: int = L.CHUNK, start=None,
                      src: int = 0, embed: bool = True) -> dict:
        """The device inputs every program of a T-token chunk shares, uploaded once: this rank's embedding rows h
        ([128, H]; the small program's 64 and zero rows), the 16 segments' rinfo rows (one [1, 8] tensor each), the
        RoPE rows ([T / 16, 64]: the segment graph reads T from their shape), the request's page table ``ptab``
        [prefill_ptab_rows, 1] int32, the tier marker, and the first-token call's rinfo row (the last segment's,
        its L read through layout.first_token_end on the small program). A resume span (``start`` given): ``ids`` are its
        tokens from position ``start``, ``src`` its copy-on-write source page (layout.resume_rinfo)."""
        n = int(len(ids))
        rank = self._ergo_rank
        # a cross-node tail takes its first segment's rows from the head (embed False): no embedding rows
        h = L.prefill_rank_rows(self._embedding(), ids, rank, T=T) if embed else None
        if start is not None:
            rinfo = L.resume_rinfo(rank, start, slot, start + n, src, T=T)
            cos, sin = L.prefill_rope(rank, 0, self._ergo_theta, T=T, start=start)
            first = rinfo[L.SEGMENTS - 1:L.SEGMENTS].copy()
            first[0, 2], first[0, 4] = 0, L.first_token_end(start + n, T, start)
            return self._upload_chunk(h, cos, sin, ptab, first, rinfo, tier)
        chunk = L.chunk_index(cached, n)
        if T != L.CHUNK and (chunk != 0 or n > T):
            raise ValueError(f"the {T}-token program runs a chunk 0 of at most {T} tokens, not chunk {chunk} of {n}")
        rinfo = L.prefill_rinfo(rank, chunk, slot, cached + n)
        cos, sin = L.prefill_rope(rank, chunk, self._ergo_theta, T=T)
        first = rinfo[L.SEGMENTS - 1:L.SEGMENTS].copy()
        first[0, 4] = L.first_token_end(cached + n, T)
        return self._upload_chunk(h, cos, sin, ptab, first, rinfo, tier)

    def _upload_chunk(self, h, cos, sin, ptab, first, rinfo, tier: int) -> dict:
        ptab = np.ascontiguousarray(ptab, np.int32)
        if ptab.shape != (self._ergo_geo.prefill_ptab_rows, 1):
            raise ValueError(f"a prefill page table of shape {ptab.shape}, not ({self._ergo_geo.prefill_ptab_rows}, 1)")
        hosts = ([] if h is None else [h]) + [cos, sin, ptab, first] + [np.ascontiguousarray(rinfo[s:s + 1])
                                                                          for s in range(L.SEGMENTS)]
        # The uploads wait until no rank still runs the previous forward's programs (program-switch drain + rank
        # meeting). Without this wait, a forward's uploads (side stream) can overlap the previous forward's last
        # segments, which happens when a request's 16384 chunk that does not end its prompt returns right after its
        # launches and its next span or chunk follows at once. Served with the MoE staging fences in place:
        # the resume span after such a chunk came out non-finite from segment 0 on every rank in ~3 % of those spans,
        # and, more rarely, the chunk itself at segment 15. In-kernel fences around every head-group gather did not
        # change that (4 / ~170 test requests failed); this wait did (0 / 450, 0 / 902 forwards non-finite). It
        # costs a few ms of TTFT a forward . On by
        # default; ERGO_SERVE_UPLOAD_FENCE=0 turns it off.
        if os.environ.get("ERGO_SERVE_UPLOAD_FENCE", "1") != "0":
            if not program_fence.drain_and_meet("ergo-prefill-upload"):
                wait_launches(spin_s=2e-3)
        dev = upload_many([torch.from_numpy(a) for a in hosts], neuron_device())
        if h is None:
            dev = [None] + dev
        return {"h": dev[0], "cos": dev[1], "sin": dev[2], "ptab": dev[3], "first_rinfo": dev[4], "rinfo": dev[5:],
                "tier": self._tier_marker(tier)}

    def _segment_kwargs(self, s: int, h, chunk: dict) -> dict:
        graph = self.model_graph
        kwargs = {"ergo_h": h, "ergo_rinfo": chunk["rinfo"][s], "ergo_cos": chunk["cos"], "ergo_sin": chunk["sin"],
                  "ergo_ptab": chunk["ptab"], "ergo_tier": chunk["tier"]}
        kwargs.update(graph.segment_inputs(s))
        return kwargs

    @staticmethod
    def _first_kwargs(h, chunk: dict) -> dict:
        return {"ergo_h": h, "ergo_rinfo": chunk["first_rinfo"]}

    def _decode_inputs(self, md, rows: int) -> dict:
        """The step's tables (the module docstring) for a step of ``rows`` request rows (the batch bucket)."""
        from sglang_neuron.models.ergo.serve.pools import slot_fence

        geo = self._ergo_geo
        slots = self._slots(int(md.batch_size))
        p0s = [int(p) for p in md.positions[: len(slots)]]
        fence = slot_fence()
        if fence is not None:
            # the slots this step writes, which a freed slot's fence waits out
            fence.note_step(slots)
        gslot, own, lsrc = L.decode_slot_tables(slots, rows, geo.nslot)
        if slots:
            ptab = L.decode_page_tables(self._req_to_token(), self._ergo_rows[:len(slots)], p0s, rows, geo.maxc)
        else:  # warm-up: every row a padding row, every entry the sink page
            ptab = np.zeros((rows, geo.maxc), np.int32)
        am, kdst, ridx = L.decode_step_meta(p0s, ptab, rows, self._ergo_device)
        cos, sin = L.decode_rope(p0s, self._ergo_theta, rows)
        rpos = L.decode_ring_positions(p0s, rows)
        dev = neuron_device()
        out = {f"ergo_{name}": self._staged(("ergo", name), torch.from_numpy(value), dev)
               for name, value in (("gslot", gslot), ("own", own), ("lsrc", lsrc),
                                   ("ptab", np.ascontiguousarray(ptab.reshape(-1, 1))))}
        names = ("am", "kdst", "ridx", "cos", "sin", "rpos")
        hosts = [torch.from_numpy(np.ascontiguousarray(a)) for a in (am, kdst, ridx, cos, sin, rpos)]
        out.update(zip((f"ergo_{name}" for name in names), upload_many(hosts, dev)))
        return out


def _is_prompt_end(fb, end: int) -> bool:
    """Whether a forward ending at token ``end`` ends its request's prompt (SGLang's ``orig_seq_lens``: the prompt's
    length); True when the batch does not say (a forward of unknown kind keeps its first token)."""
    prompt = getattr(fb, "orig_seq_lens", None)
    if prompt is None:
        return True
    prompt = prompt.reshape(-1)[:1].tolist() if hasattr(prompt, "reshape") else list(prompt)[:1]
    return not prompt or int(end) >= int(prompt[0])


def _accept_partial(cached: int, start: int, end: int) -> bool:
    """The partial-page rule (chunk_keyed_tree.PartialPolicy.accept): a forward [cached, end) resumes at a partial
    hit's end ``start`` when its work from there fits the resume spans (layout.prefill_plan)."""
    plan = L.prefill_plan(cached, end - cached, resume=True, partial=start - cached)
    return plan is not None and plan[0] == start
