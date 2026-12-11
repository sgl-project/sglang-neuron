"""The PD prefill role on the dsv41cp engine (Hy4's TP4 x CP16 prefill_cp layout; the S0 store contract).

Selected by DSV41_PF_ENGINE=cp (model.py). SGLang owns the KV: the pool's pages are the engine's per-CP-index stores
(built by configure_kv_cache through eng.build_stores, page 512 = one 32-position block on each CP index), the radix
tree is the prefix cache, and SGLang's chunked prefill (--chunked-prefill-size 16384) drives one engine call per
request per forward:

    eng.prefill_step(ids_chunk, positions, block_table, prefix_len, is_last, key=rid, sampling=...)

with block_table = the request's pool pages (SGLang's req_to_token at page granularity, the same on every rank),
prefix_len = the tokens SGLang already holds (a radix hit or the earlier chunks; a multiple of 512) and is_last = the
chunk ends the prompt. The last call samples the first token on rank 0 (broadcast to every rank).

The hand-off (S5, dsv41serve.handoff / xfer_device): PREFILL_DEVICE[room] = (key, P, rows_from, first_token,
block_table) on every rank once the last call returned; every rank pushes the rows its stores hold for [rows_from, P)
and rank 0 the small regions (eng.small_regions(key)); record_done(room) then frees them (eng.release(key)). SGLang
frees the request's pages only after its transfer concluded.

Every rank makes the same calls in the same order (same batches; rows_from and the first token broadcast from rank 0);
a started key missing from a later batch was aborted by SGLang: eng.abort(key) on every rank.
"""
from __future__ import annotations

import logging
import os
import threading
import time

from dsv41serve import paths as _paths

import numpy as np
_PF_TIMERS = os.environ.get("DSV41_PF_TIMERS", "0") == "1"  # floor attribution: host hint / block-table seconds in the timing line
_PF_REQ_TIMES = os.environ.get("DSV41_PF_REQ_TIMES", "0") == "1"  # TTFT item: SGLang per-request stamps at the first call
import torch

logger = logging.getLogger(__name__)

PREFILL_DEVICE: dict = {}  # room -> (key, P, rows_from, first_token, block_table [pages] int32)
ENGINE = None
DEVICE_PUSH = True
_LOCK = threading.Lock()
_HOST = None


def record_done(room) -> None:
    """The transfer layer's completion call (every rank, after its pushes of ``room`` or their failure)."""
    with _LOCK:
        ent = PREFILL_DEVICE.pop(int(room), None)
    if ent is not None and _HOST is not None:
        _HOST.eng.release(ent[0])


class PrefillHostCP:
    def __init__(self, rank: int):
        global _HOST, ENGINE
        from dsv41cp.engine import PrefillEngineCP
        from dsv41pf.dist import Dist

        from dsv41serve.prefill_host import _tp_group

        self.rank = rank
        self.D = Dist(external=True)
        t0 = time.time()
        self.eng = ENGINE = PrefillEngineCP(dist=self.D, n_layers=40, log=self.D.log)
        self.group = _tp_group()
        self.inflight = set()
        self._takes_ids_full = None
        self._ids = {}  # rid -> the prompt ids as one int64 array (built once; calls pass views of it)
        self._hint = os.environ.get("DSV41_PF_HINT", "1") == "1" and hasattr(self.eng, "prefetch_hint")
        self._hinted = None
        self.rows_from = {}
        if _PF_TIMERS:  # floor attribution: the timer-only wrappers (dsv41serve/pf_timers.py)
            self._ids_full([], 0)  # decide _takes_ids_full on the REAL prefill_step signature before the wrapper hides it
            # (the wrapper's *a / **k signature made _ids_full drop ids_full -> ValueError, exit)
            from dsv41serve import pf_timers

            if not hasattr(self.eng, "rank"):  # pf_timers picks its ranks by eng.rank
                self.eng.rank = rank
            pf_timers.install(self.eng)
        self.stats = {"requests": 0, "calls": 0, "rows": 0, "s": 0.0}
        from dsv41serve.prefill_host import Watchdog

        self.wd = Watchdog(rank)
        _HOST = self
        if rank == 0:
            logger.info("DSv41 prefill (cp): engine built in %.0fs (stub %s)", time.time() - t0,
                        getattr(self.eng, "stub", None))

    def build_stores(self, max_total_tokens: int, page: int):
        st = self.eng.build_stores(max_total_tokens, page)
        if self.rank == 0:
            nb = sum(t.numel() * t.element_size() for t in st.values())
            logger.info("DSv41 prefill (cp): stores for %d tokens (page %d): %d tensors, %.2f GiB a rank",
                        max_total_tokens, page, len(st), nb / 2**30)
        return st

    def warm(self, lengths=None):
        # DSV41CP_WARM: prompt lengths to warm; unset = the engine's own set (every sub-chunk and context bucket)
        if os.environ.get("DSV41CP_DEFER_WARM", "1") == "1" and not getattr(self, "_in_deferred_warm", False):
            # HiCache + NIXL: run the warm-up at the first engine call (SGLang's PD start-up warm-up request, on every
            # rank), i.e. after the KV manager created the NIXL LIBFABRIC backend. A full warm-up before the backend
            # creation plus the ~430 GB pinned host tier (ratio 4) made fi_cq_open fail on one rank (2 of 2 starts);
            # either alone was fine (ratio 4 without warm-up, warm-up without HiCache).
            self._deferred_warm = (lengths,)
            if self.rank == 0:
                logger.info("DSv41 prefill (cp): warm-up deferred to the first engine call (DSV41CP_DEFER_WARM=1)")
            return
        if os.environ.get("DSV41CP_SKIP_WARM", "0") == "1":  # diagnosis only: reach the KV manager init fast
            if self.rank == 0:
                logger.warning("DSv41 prefill (cp): DSV41CP_SKIP_WARM=1: no warm-up (first requests compile / load)")
            return
        raw = lengths if lengths is not None else os.environ.get("DSV41CP_WARM")
        ls = [int(x) for x in str(raw).split(",") if x] if raw else None
        t0 = time.time()
        got = self.eng.warm_serving(ls)
        if self.rank == 0:
            logger.info("DSv41 prefill (cp): warm_serving %s in %.0fs: %s", ls, time.time() - t0, got)
        self.D.barrier()

    def release_rid(self, rid) -> None:
        """SGLang finished a request: its hand-off state goes with record_done."""

    def _ids_full(self, ids, end: int) -> dict:
        """ids_full = the request's tokens [0, end) (the engine's Engram look-back and the tail re-run over a radix-cached
        prefix); passed only to an engine whose prefill_step takes it."""
        if self._takes_ids_full is None:
            import inspect

            self._takes_ids_full = "ids_full" in inspect.signature(self.eng.prefill_step).parameters
        return {"ids_full": ids[:end]} if self._takes_ids_full else {}

    def _arr(self, rid, ids):
        """The request's prompt ids as a cached int64 array: np.asarray of SGLang's list once (~46 ms at 1M), not every
        call; calls pass views (the engine takes an ndarray as-is and does not write it)."""
        a = self._ids.get(rid)
        if a is None or len(a) != len(ids):
            a = self._ids[rid] = np.asarray(ids, dtype=np.int64)
            while len(self._ids) > 32:  # bound: finished / aborted requests drop theirs below; this is the backstop
                self._ids.pop(next(iter(self._ids)))
        return a

    def _next_hint(self, batch, i, c, page):
        """The call most likely to run after batch call i (request c): the next request of this forward, else c's next
        chunk, else the head of SGLang's waiting queue -> eng.prefetch_hint (the engine prepares its embed rows / Engram
        lookups in the current call's gap; a missed or stale hint is recomputed at the call, bitwise the same)."""
        if not self._hint:
            return
        CH = int(os.environ.get("DSV41CP_RECOMPUTE_CHUNK", "16384"))
        nxt = None
        for j in range(i + 1, len(batch.reqs)):
            r = batch.reqs[j]
            if not r.finished():
                pre = int(r.prefix_len); end = int(getattr(r, "extend_end", 0) or len(r.fill_ids))
                nxt = (r, pre, end)
                break
        if nxt is None and not c["is_last"]:
            nxt = (c["req"], c["end"], min(c["P"], c["end"] + CH))
        if nxt is None:
            from dsv41serve import sched_aging

            q = sched_aging.QUEUE[0] or []
            present = {id(r) for r in batch.reqs}
            for r in q:
                if id(r) in present:
                    continue
                P = len(r.origin_input_ids)
                pre = (len(getattr(r, "prefix_indices", ()) or ()) + int(getattr(r, "host_hit_length", 0) or 0))
                pre = min(pre, max(0, P - 1)) // page * page
                nxt = (r, pre, min(P, pre + CH))
                break
        if nxt is None:
            return
        r, pre, end = nxt
        rid = str(r.rid)
        key = (rid, pre, end)
        if key == self._hinted:
            return
        self._hinted = key
        a = self._arr(rid, r.origin_input_ids)
        try:
            self.eng.prefetch_hint(rid, a[:end], pre, end, end >= len(a))
        except Exception as e:  # noqa: BLE001  (a hint is an optimisation: never fail a call for it)
            self._hint = False
            logger.error("DSv41 prefill (cp): prefetch_hint failed, hints off: %r", e)

    def _replay_log(self, req, rid, ids, prefix, end, is_last, i, n):
        """Rank 0 (DSV41_PF_REPLAY_DIR, required): one JSON line per engine call (forward
        number, position in the batch, rid, prefix_len, n, is_last, P) in calls.jsonl, and each request's prompt ids as
        <rid>.npy at its first call (the last DSV41_PF_REPLAY_KEEP = 64 kept), so a device hang is replayable."""
        if self.rank != 0:
            return
        d = _paths.env_path("DSV41_PF_REPLAY_DIR")
        if not d:
            return
        try:
            if not hasattr(self, "_replay"):
                os.makedirs(d, exist_ok=True)
                self._replay = {"f": open(os.path.join(d, "calls.jsonl"), "a"), "fwd": 0, "last_batch": None,
                                "saved": []}
            rp = self._replay
            if i == 0:
                rp["fwd"] += 1
            import json

            rp["f"].write(json.dumps({"t": round(time.time(), 3), "fwd": rp["fwd"], "i": i, "n_in_batch": n,
                                      "rid": rid, "prefix_len": int(prefix), "n": int(end - prefix),
                                      "is_last": bool(is_last), "P": len(ids),
                                      # HiCache: the prefix tokens this request matched in the host tier (reloaded)
                                      "host_hit": int(getattr(req, "host_hit_length", 0) or 0)}) + "\n")
            rp["f"].flush()
            if rid not in rp["saved"]:
                np.save(os.path.join(d, f"{rid}.npy"), np.asarray(ids, dtype=np.int32))
                rp["saved"].append(rid)
                keep = int(os.environ.get("DSV41_PF_REPLAY_KEEP", "64"))
                while len(rp["saved"]) > keep:
                    old = rp["saved"].pop(0)
                    try:
                        os.remove(os.path.join(d, f"{old}.npy"))
                    except OSError:
                        pass
        except Exception as e:  # noqa: BLE001
            logger.warning("DSv41 prefill (cp): replay log failed: %r", e)

    def _block_table(self, batch, req, end: int, page: int) -> np.ndarray:
        """The request's pool pages covering positions [0, end) (SGLang's req_to_token, token slot // page)."""
        slots = batch.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :end:page]
        return (slots.to("cpu").to(torch.int64) // page).to(torch.int32).numpy()

    def extend(self, batch, host_load_failed: bool = False) -> list:
        dw = getattr(self, "_deferred_warm", None)
        if dw is not None:  # DSV41CP_DEFER_WARM: the warm-up, now that the KV manager (NIXL backend) is up
            self._deferred_warm = None
            self._in_deferred_warm = True
            try:
                self.warm(dw[0])
            finally:
                self._in_deferred_warm = False
        from dsv41serve.prefill_host import _bcast_ints, sampling_of
        from dsv41serve.worker import finish_failed, unserved_reasons

        from sglang.srt.runtime_context import get_schedule

        page = int(get_schedule().page_size)
        first = [0] * len(batch.reqs)
        present = {str(r.rid) for r in batch.reqs}
        for key in sorted(self.inflight - present):
            self.eng.abort(key)
            self.rows_from.pop(key, None)
            self._ids.pop(key, None)
            self.inflight.discard(key)
        pairs, partner_of = self._plan_pairs(batch, host_load_failed, unserved_reasons)
        done = set()  # batch indices already served as a pair's partner
        for i, req in enumerate(batch.reqs):
            if req.finished() or i in done:
                continue
            rid = str(req.rid)
            t_entry = time.time()
            reasons = unserved_reasons(req, batch)
            if reasons:
                finish_failed(req, "the DeepSeek-V4.1 server does not serve " + ", ".join(reasons), 400,
                              "BadRequestError")
                continue
            c = self._prep(batch, req, i, page, t_entry)
            ids, P, prefix, end, is_last, R, bt, loaded = (c[k] for k in ("ids", "P", "prefix", "end", "is_last", "R",
                                                                           "bt", "loaded"))
            if i in pairs:  # batched finals (DSV41CP_BATCH_FINALS): this final and its partner in ONE engine call
                j = pairs[i]
                c2 = self._prep(batch, batch.reqs[j], j, page, time.time())
                done.add(j)
                cs = [c, c2]
                rq = [dict(ids_chunk=x["ids"][x["prefix"]:x["end"]], block_table=x["bt"],
                           prefix_len=x["prefix"], key=x["rid"], ids_full=x["ids"][:x["end"]])
                      for x in cs]
                _th = time.time(); self._next_hint(batch, max(i, j), c2, page); c["hint_s"] = c2["hint_s"] = time.time() - _th
                t0 = time.time()
                self.wd.start(f"prefill_finals {c['rid']} + {c2['rid']}", sum(x["end"] - x["prefix"] for x in cs))
                outs = self._BA.prefill_finals(self.eng, rq)
                self.wd.stop()
                dt = time.time() - t0
                self.stats["calls"] += 1
                self.stats["pairs"] = self.stats.get("pairs", 0) + 1
                toks = []
                for x, o in zip(cs, outs):  # rank 0: each request's first token from its own logits and sampling,
                    # exactly as prefill_step's final does (_sample(logits, sampling)); the engine call ran with none
                    toks.append(self._first_token(o, x["req"]) if self.rank == 0 else 0)
                toks = [int(t) for t in _bcast_ints(toks, self.group)]
                if self.rank == 0:
                    tm = [o.get("timing", {}) for o in outs]
                    logger.info("DSv41 prefill (cp) batched finals: pair %s + %s P %d/%d n %d/%d call_s %s s %s/%s "
                                "batched %s", c["rid"], c2["rid"], c["P"], c2["P"], c["end"] - c["prefix"],
                                c2["end"] - c2["prefix"], tm[0].get("call_s"), tm[0].get("s"), tm[1].get("s"),
                                tm[0].get("batched"))
                for k_, (x, o, tok) in enumerate(zip(cs, outs, toks)):
                    o.setdefault("timing", {})["partner"] = cs[1 - k_]["rid"]
                    first[x["i"]] = self._final_done(x, o, tok, dt, t0, finish_failed)
                continue
            if host_load_failed and loaded > 0 and rid not in self.inflight:
                # a HiCache load of this batch failed on some rank (worker._hicache_consume): this request's first call
                # read [prefix - loaded, prefix) from the host tier, so recompute it (the pages are SGLang's and stay;
                # the tree's host copy is intact: the failed DMA only read it)
                from dsv41cp import layout as L

                start = max(0, prefix - loaded) // L.GRANULE * L.GRANULE
                self.stats["host_load_recomputes"] = self.stats.get("host_load_recomputes", 0) + 1
                self.stats["host_load_recompute_tokens"] = self.stats.get("host_load_recompute_tokens", 0) + prefix - start
                if self.rank == 0:
                    logger.error("DSv41 prefill (cp): HICACHE_LOAD_RECOMPUTE %s: a host load failed; recomputing "
                                 "[%d, %d) (prefix %d, loaded %d) %s", rid, start, prefix, prefix, loaded, self.stats)
                # as non-final calls on the absolute chunk boundaries (SGLang's --chunked-prefill-size, 16384) that a
                # cold prefill from 0 uses, then the normal call [prefix, end): one call over [start, end) has its own
                # sub-chunks / buckets, whose KV is not bitwise the chunked one's under FEW_BUCKETS (seen: a
                # greedy near-tie flipped)
                CH = int(os.environ.get("DSV41CP_RECOMPUTE_CHUNK", "16384"))
                # the non-final calls stop at the last chunk boundary <= prefix and the normal call starts there, as
                # in a cold prefill, whose final call holds the rows past that boundary (recomputing them
                # in a non-final call left a different KV under FEW_BUCKETS)
                stop = max(start, prefix // CH * CH)
                s0 = start
                while s0 < stop:
                    e0 = min(stop, (s0 // CH + 1) * CH)
                    self.wd.start(f"recompute {rid} [{s0}, {e0}) of {P}", e0 - s0)
                    self.eng.prefill_step(ids[s0:e0], np.arange(s0, e0, dtype=np.int64),
                                          self._block_table(batch, req, e0, page), s0, False, key=rid,
                                          sampling=sampling_of(req), **self._ids_full(ids, e0))
                    self.wd.stop()
                    self.stats["calls"] += 1
                    s0 = e0
                prefix = stop
                c["prefix"] = prefix
            _th = time.time(); self._next_hint(batch, i, c, page); c["hint_s"] = time.time() - _th
            t0 = time.time()
            self.wd.start(f"prefill_step {rid} [{prefix}, {end}) of {P}", end - prefix)
            out = self.eng.prefill_step(ids[prefix:end],
                                        np.arange(prefix, end, dtype=np.int64), bt, prefix, is_last, key=rid,
                                        sampling=sampling_of(req), **self._ids_full(ids, end))
            self.wd.stop()
            dt = time.time() - t0
            self.stats["calls"] += 1
            if not is_last:
                self.inflight.add(rid)
                continue
            tok = int(out.get("first_token", 0)) if self.rank == 0 else 0
            tok = int(_bcast_ints([tok], self.group)[0])
            first[i] = self._final_done(c, out, tok, dt, t0, finish_failed)
        return first

    # -- batched finals (design: plain pairing inside the forward SGLang formed; no queue, no waiting) --------
    def _plan_pairs(self, batch, host_load_failed, unserved_reasons):
        """{head index: partner index} for this forward. Candidates: unfinished, served, final-call requests (end >= P)
        that are not a recompute-after-load-failure; walking SGLang's batch order (its spf priority), a candidate takes
        the next unused candidate that dsv41cp.batch.fallback_reason accepts as its partner. The decision depends only on
        the batch's contents, so every rank takes the same one. Off unless the engine's DSV41CP_BATCH_FINALS is on and
        DSV41_PF_PAIR != 0. Also counts the forward's eligible finals (1 / 2 / 3 / 4+) for the pairing summary line."""
        if not hasattr(self, "_BA"):
            try:
                from dsv41cp import batch as BA
                self._BA = BA if (BA.ON and os.environ.get("DSV41_PF_PAIR", "1") != "0") else None
            except ImportError:
                self._BA = None
        if self._BA is None:
            return {}, {}
        cand = []
        for i, req in enumerate(batch.reqs):
            if req.finished() or unserved_reasons(req, batch):
                continue
            ids = self._arr(str(req.rid), req.origin_input_ids)
            P, prefix = len(ids), int(req.prefix_len)
            end = int(getattr(req, "extend_end", 0) or len(req.fill_ids))
            loaded = int(getattr(req, "host_loaded_length", 0) or 0)
            if end < P or (host_load_failed and loaded > 0 and str(req.rid) not in self.inflight):
                continue
            if self._BA.eligible(self.eng, prefix, P):
                cand.append((i, dict(ids_full=ids[:end], prefix_len=prefix, key=str(req.rid))))
        pairs, used = {}, set()
        for a in range(len(cand)):
            if cand[a][0] in used:
                continue
            for b in range(a + 1, len(cand)):
                if cand[b][0] in used:
                    continue
                if self._BA.fallback_reason(self.eng, [cand[a][1], cand[b][1]]) is None:
                    pairs[cand[a][0]] = cand[b][0]
                    used.update((cand[a][0], cand[b][0]))
                    break
        if cand:
            pd = self.__dict__.setdefault("_pair_dist", {1: 0, 2: 0, 3: 0, 4: 0})
            pd[min(len(cand), 4)] += 1
            self._pair_fw = getattr(self, "_pair_fw", 0) + 1
            if self.rank == 0 and self._pair_fw % 64 == 0:
                logger.info("DSv41 prefill (cp) pairing: forwards by eligible finals (1/2/3/4+) %s; pairs %d; "
                            "forwards %d", [pd[k] for k in (1, 2, 3, 4)], self.stats.get("pairs", 0), self._pair_fw)
        return pairs, {v: k for k, v in pairs.items()}

    def _prep(self, batch, req, i, page, t_entry) -> dict:
        """The per-request state of one engine call (rows_from destination, block table, replay log line)."""
        rid = str(req.rid)
        ids = self._arr(rid, req.origin_input_ids)
        P = len(ids)
        prefix = int(req.prefix_len)
        end = int(getattr(req, "extend_end", 0) or len(req.fill_ids))
        if rid not in self.rows_from:
            from dsv41serve.prefill_host import PrefillHost

            self.rows_from[rid] = PrefillHost._dest(self, req)
            self.stats["requests"] += 1
            if _PF_REQ_TIMES and self.rank == 0:
                self._req_times(req, rid)
        R = min(self.rows_from[rid], P) & ~1
        _tb = time.time()
        bt = self._block_table(batch, req, end, page)
        _bt_s = time.time() - _tb
        self._replay_log(req, rid, ids, prefix, end, end >= P, i, len(batch.reqs))
        return dict(req=req, rid=rid, i=i, ids=ids, P=P, prefix=prefix, end=end, is_last=end >= P, R=R, bt=bt, bt_s=_bt_s,
                    loaded=int(getattr(req, "host_loaded_length", 0) or 0), t_entry=t_entry)

    _REQ_TIME_FIELDS = ("created_time", "api_server_dispatch_time", "scheduler_recv_time",
                        "prefill_bootstrap_queue_entry_time", "bootstrap_done_time", "wait_queue_entry_time",
                        "forward_entry_time", "last_forward_entry_time")

    def _req_times(self, req, rid) -> None:
        """DSV41_PF_REQ_TIMES=1: one line per request at its first engine call (rank 0) with SGLang's own
        per-request perf_counter stamps (ReqTimeStats; CLOCK_MONOTONIC, comparable across the tokenizer / scheduler
        processes) converted to wall seconds, so tools/req_split.py can join them with the balancer trace."""
        import json
        now_pc, now_w = time.perf_counter(), time.time()
        ts = getattr(req, "time_stats", None)
        w = {}
        for k in self._REQ_TIME_FIELDS:
            v = getattr(ts, k, 0.0) if ts is not None else 0.0
            if v:
                w[k] = round(now_w - (now_pc - float(v)), 4)
        logger.info("DSv41 prefill (cp) req_times: %s %s", rid, json.dumps(
            {"P": len(req.origin_input_ids), "prefix": int(req.prefix_len), "room": getattr(req, "bootstrap_room", None),
             "call_w": round(now_w, 4), "t": w}))

    def _first_token(self, out, req) -> int:
        """Rank 0: the request's first token from the call's logits with its own sampling (dsv41pf.engine._sample, as
        prefill_step's final); the engine's own first_token when the out carries no logits."""
        from dsv41serve.prefill_host import sampling_of

        lg = out.get("logits")
        if lg is None:
            return int(out.get("first_token", 0))
        from dsv41pf.engine import _sample

        return int(_sample(lg, sampling_of(req)))

    def _p0_dump(self, P: int, bt) -> None:
        """DSV41CP_P0_DUMP=<dir> (diagnostic, the FP8-KV P0 check): on every rank, after the final call of
        each of the first DSV41CP_P0_DUMP_N (2) requests with P >= DSV41CP_P0_DUMP_MINP (200000), save this rank's store
        rows of the request's pages (dsv41cp.p0hook.dump_stores; host-only, before the pages can be reused). The
        decision depends only on P, so every rank dumps the same requests."""
        d = os.environ.get("DSV41CP_P0_DUMP", "")
        if not d or P < int(os.environ.get("DSV41CP_P0_DUMP_MINP", "200000")):
            return
        n = self.__dict__.setdefault("_p0_n", [0])
        if n[0] >= int(os.environ.get("DSV41CP_P0_DUMP_N", "2")):
            return
        n[0] += 1
        from dsv41cp.p0hook import dump_stores

        f = dump_stores(self.eng, bt, P, d, tag=f"P{P}")
        if self.rank == 0:
            logger.info("DSv41 prefill (cp): P0 store dump %s", f)

    def _final_done(self, c, out, tok, dt, t0, finish_failed) -> int:
        """After a request's final call: hand-off registration (PREFILL_DEVICE), the 'last call' / timing lines and
        the per-rank final-s summary; returns the first token (0 for a failed request)."""
        req, rid, P, R, bt = c["req"], c["rid"], c["P"], c["R"], c["bt"]
        prefix, end, loaded = c["prefix"], c["end"], c["loaded"]
        self.inflight.discard(rid)
        self.rows_from.pop(rid, None)
        self._ids.pop(rid, None)
        if tok < 0:
            finish_failed(req, "the prefill failed")
            return 0
        fake = str(getattr(req, "bootstrap_host", "")) == "2.2.2.2"  # SGLang's warm-up: nothing pushes it
        if fake:
            self.eng.release(rid)
        else:
            with _LOCK:
                PREFILL_DEVICE[int(req.bootstrap_room)] = (rid, P, R, tok, bt)
        self._p0_dump(P, bt)
        self.stats["rows"] += P
        self.stats["s"] += dt
        if self.rank == 0:
            logger.info("DSv41 prefill (cp): %s P %d prefix %d rows_from %d first %d last call %.2fs %s", rid, P,
                        prefix, R, tok, dt, self.stats)
            # the per-final timing: S = prefix_len, n = new tokens, host_hit = tokens loaded from the host
            # tier, the engine's timing (chunks, s = call start -> this request's logits; batched calls add batched /
            # batch_index / call_s / partner), pre = this request's host wall from its turn in extend() to the final
            # engine call, post = from the engine's return to here (token broadcast, hand-off registration)
            import json
            logger.info("DSv41 prefill (cp) timing: %s P %d S %d n %d host_hit %d pre %.3f call %.3f post %.3f %s",
                        rid, P, prefix, end - prefix, loaded, t0 - c["t_entry"], dt, time.time() - t0 - dt,
                        json.dumps(dict(out.get("timing", {}), **({"host": {"hint_s": round(c.get("hint_s", 0.0), 4), "bt_s": round(c.get("bt_s", 0.0), 4)}} if _PF_TIMERS else {})), default=str))
        # every rank: its own final-call engine s, summarized every 64 finals (no collective: each rank logs its line)
        ts_ = self.__dict__.setdefault("_final_s", [])
        ts_.append(float(out.get("timing", {}).get("s", dt)))
        if len(ts_) >= 64:
            v = sorted(ts_)
            self._finals_n = getattr(self, "_finals_n", 0) + len(v)  # not in self.stats (the 'last call' line prints it)
            logger.info("DSv41 prefill (cp) rank final s: n %d min %.3f p50 %.3f max %.3f (finals %d)", len(v),
                        v[0], v[len(v) // 2], v[-1], self._finals_n)
            ts_.clear()
        return tok
