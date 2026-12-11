"""The DSPARK speculative worker of the DeepSeek-V4.1 GK server: every batch SGLang schedules runs on this rank's
DSv41GKCore (one per rank; every rank sees the same batches, so all 64 ranks call core.step() the same number of times
and keep identical slot bookkeeping).

Slots: a request takes a free core slot (0..15) when its EXTEND batch arrives and keeps it until it finishes; a slot
is freed when its request has finished (SGLang's note_request_finished, or req.finished() seen at the next batch) or
is missing from a DECODE batch (aborted / retracted; a retracted request comes back as a new extend and is admitted
again from its full sequence).

EXTEND (one-node server, no --disaggregation-mode): the batch's requests are admitted with their whole sequence; the
core steps until each new slot has run its prompt (8 rows a step) and sampled its first token. The decoding slots keep
decoding in those steps: their committed tokens go to the slot's queue (at most DSV41_QUEUE_CAP = 96 tokens; a slot
whose queue is full, or which has finished its prompt, is HELD: it runs its rows and commits nothing,
runtime_core.step(hold=)). The result is one token a request, as a prefill's.

PD DECODE (--disaggregation-mode decode): SGLang pre-allocates a request (plan_dest: a session-affine GK slot and the
rows its caches already hold, published to the prefill through dsv41serve.handoff), the prefill pushes the hand-off over
NIXL (staging record, or straight into the slot's caches with DSV41_XFER_DEVICE=1), and the request arrives in a decode
batch with its first token: admit_staged admits it from the landed record (no prompt steps).

DECODE: one core step (target verify of [last, 5 drafts] + accept + drafter) for every slot whose queue is not full;
request i gets the head of its slot's queue, at most 6 tokens (SGLang's verify width): next_token_ids [n, 6]
(tokens, then -1), accept_lens = their count, new_seq_lens = committed length + accept_lens. Checked every step:
the core slot's position == SGLang's committed length + the queue length.

Sampling is the GK's greedy argmax (temperature / top-p / top-k are not applied); logprobs, hidden states, grammars,
penalties are refused (the request finishes with a 400). Golden-AL synthetic acceptance: DSV41_SYNTHETIC_AL (model.py).
Logs: rank 0 every DSV41_LOG_EVERY (64) decode steps: step time, active slots, tokens a step, tokens/s, AL.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

Q = 6  # verify rows a request: the bonus token + 5 drafts (--speculative-dspark-block-size 5)
PAD = -1
MARGIN = 16  # positions a slot keeps free past its last row (a step writes 8 rows)
_ENGINE = None  # this rank's Engine (the PD transfer hooks call plan_dest through it)


def resident_caches() -> dict:
    """This rank's GK caches (device tensors; rank r serves GK slot r // 4), for the PD device push's one-time NIXL
    registration: win_cache [40, 136, 512], comp_r2 [3, CTX/2 + 1, 512], comp_r1 [CTX + 1, 512] (last rows: null
    keys, never written), idxk_r2 [3, CTX/2, 128], idxk_r1 [CTX, 128], dwin_cache [3, 136, 512] (p % 128 rows), all
    bf16. Available once the model has loaded (before SGLang's KV manager starts)."""
    from dsv41serve import model as _m

    core = _m.CORE
    if core is None:
        raise RuntimeError("the DSv41 GK core is not loaded yet")
    names = ("win_cache", "comp_r2", "comp_r1", "idxk_r2", "idxk_r1", "dwin_cache")
    if os.environ.get("DSV41_XFER_FP8", "1") == "1":  # FP8-KV Stage A: the uint8 staging buffer (dsv41gk loaders)
        names += ("kv_stage",)
    return {n: core.resident[n] for n in names}


_DUMP_SAMPLE = os.environ.get("DSV41_DUMP_SAMPLE", "")  # a directory (rank 0): filter_sampler row-0 dumps (audit test b)
_DUMP_MAX = int(os.environ.get("DSV41_DUMP_SAMPLE_MAX", "2000"))
if _DUMP_SAMPLE:
    os.makedirs(_DUMP_SAMPLE, exist_ok=True)


def plan_dest(req):
    """The PD decode destination (GK slot, rows_from) of a request at prealloc (Engine.plan_dest), None before the
    engine exists or with no free slot."""
    return None if _ENGINE is None else _ENGINE.plan_dest(req)
MIN_REUSE = int(os.environ.get("DSV41_MIN_REUSE", "1024"))  # shared tokens below which a slot is no session's
QUEUE_CAP = int(os.environ.get("DSV41_QUEUE_CAP", "96"))  # tokens a slot may run ahead of what SGLang has taken
DSTAGE = os.environ.get("DSV41_DSTAGE", "/dev/shm/dsv41_dstage")
DEVICE_PUSH = os.environ.get("DSV41_XFER_DEVICE", "1") == "1"  # PD hand-off pushed into the GK caches (xfer_device)
STAGE_WAIT = float(os.environ.get("DSV41_STAGE_WAIT", "0"))  # debugging only: s a landed request may wait for its record
CTX_RESERVE = 256  # context positions the server leaves the slots (serve.sh: --context-length = DSV41_CTX - 256)


def unserved_reasons(req, batch) -> list:
    reasons = []
    if getattr(req, "grammar", None) is not None:
        reasons.append("structured output (grammar)")
    if getattr(batch, "return_logprob", False) and getattr(req, "return_logprob", False):
        reasons.append("logprobs")
    if getattr(batch, "return_hidden_states", False) and getattr(req, "return_hidden_states", False):
        reasons.append("hidden states")
    p = getattr(req, "sampling_params", None)
    if p is not None:
        for name, off in (("frequency_penalty", 0.0), ("presence_penalty", 0.0), ("repetition_penalty", 1.0),
                          ("min_new_tokens", 0)):
            v = getattr(p, name, off)
            if v is not None and v != off:
                reasons.append(f"{name}={v}")
        if getattr(p, "logit_bias", None):
            reasons.append("logit_bias")
    return reasons


def prefix_match(a: np.ndarray, b: np.ndarray) -> int:
    """Leading tokens two id arrays share."""
    L = min(a.size, b.size)
    ne = np.flatnonzero(a[:L] != b[:L])
    return int(ne[0]) if ne.size else int(L)


def _hicache_consume(target_worker, ci: int, eng) -> bool:
    """Wait for this extend's HiCache loads (LayerDoneCounter.set_consumer -> host_pool.set_consumer_waits) and return
    whether a load failed on ANY rank: a failed load (host_pool.HiCacheLoadError, after run_nrt_batch's retries) leaves
    garbage in the loaded device pages of that rank only, and every rank must make the same engine calls, so the ranks
    agree with a MAX all-reduce (only for a batch with loads: hicache_consumer_index is the same on every rank) and the
    CP prefill then recomputes the loaded spans (PrefillHostCP.extend) instead of the server failing."""
    import torch.distributed as dist

    failed = 0
    try:
        target_worker.set_hicache_consumer(ci)
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ != "HiCacheLoadError":
            raise
        failed = 1
        logger.error("DSv41: HICACHE_LOAD_FAILED on this rank (consumer %d): %r; recomputing the loaded span", ci, exc)
    group = getattr(eng, "group", None)
    if group is None:
        if failed:
            raise RuntimeError("a HiCache load failed and this engine has no group to agree on a recompute")
        return False
    t = torch.tensor([failed], dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return bool(t.item())


def finish_failed(req, error: str, code: int = 500, kind: str = "InternalServerError") -> None:
    """Finish a request with an error, without the step's tokens (as the Kimi-K3 decode worker does)."""
    from sglang.srt.managers.schedule_batch import FINISH_ABORT

    if req.finished():
        return
    req.finished_len = len(req.output_ids)
    req.request_finish(FINISH_ABORT(error, code, kind))


class Engine:
    """The server's per-rank slot table over the core."""

    def __init__(self, core, rank: int, role: str = "null"):
        self.core, self.rank, self.role = core, rank, role
        # the slots that serve requests: the GK's build parameter (DSV41_ACTIVE_SLOTS / active_slots), not 16
        self.nslots = int(getattr(core, "active_slots", len(core.slots)))
        if getattr(core, "emit_logits", False):
            core.filter_sampler = self._filter_sample  # rank 0: top-k / top-p / min-p rows (platform-sampled slots)
        self.dstage = None
        if role == "decode":  # SGLang PD decode: the prefill's hand-offs land in the staging records (stage.py)
            from dsv41serve.stage import Stage

            if rank == 0:
                self.dstage = Stage(DSTAGE, 16, create=True)
            self._barrier()
            if rank != 0:
                self.dstage = Stage(DSTAGE, 16)
        self.reqs = {}  # slot -> Req
        self.slot_of = {}  # rid -> slot
        self.queue = {}  # slot -> committed tokens SGLang has not taken yet
        self.seq = {}  # slot -> the request's tokens so far (prompt + every committed token)
        self.retained = {}  # free slot -> the tokens whose KV its caches still hold (its last request's)
        self.last_used = {}  # slot -> logical release time (free slots are reused least recently used first)
        # logical clock: advanced by plan_dest / release / every decode forward, calls every rank makes identically,
        # so slot ages and plan TTLs agree exactly on all ranks (no per-rank wall clock; Hy4 keys slots by req_pool_idx)
        self.clock = 0
        self._dumped = 0
        self.pool_owner = {}  # SGLang req_pool_idx -> rid of its latest owner (plan_dest)
        self.pd_stats = {"admits": 0, "reused_rows": 0, "rows": 0}
        self.pd_admits_now = 0
        self.log_every = int(os.environ.get("DSV41_LOG_EVERY", "64"))
        self.decode_steps = self.prompt_steps = 0
        self.win = {"t0": time.time(), "steps": 0, "tokens": 0, "slots": 0, "ms": 0.0, "acc": 0, "rows": 0}
        self.verbose = os.environ.get("DSV41_STEP_LOG", "0") == "1"
        self.reserved = {}  # rid -> (slot, rows_from): PD decode destinations planned at prealloc (plan_dest)
        self.reserved_t = {}
        # slot -> (rid, why, wall time): slots whose dropped plan's device push may still be landing; not plannable
        # until SGLang concludes that rid's transfer (Success, or a failed one released: not held, or its held
        # release DecodeTransferQueue._do_release; all agreed on every rank: handoff.py hooks ->
        # transfers_concluded / rid_released) or DSV41_QUARANTINE_S passes (decode(): rows_from forced 0, ERROR).
        # Keyed by rid: SGLang's bootstrap_room is not set yet at plan time (room None in every drop line)
        self.quarantine = {}
        self.concluded = {}  # rid -> (clock, how): transfers SGLang concluded with no write left to land (bounded)
        global _ENGINE
        _ENGINE = self

    # -- slots --------------------------------------------------------------------------------------------------------
    def _log_release(self, why: str, rid, slot, planned=None) -> None:
        """DSV41_LOG_RELEASES=1 (rank 0): one line per slot release / dropped plan, with the core's step count (the
        fz_marks step numbers) and the logical clock, to line up aborts with device events."""
        if self.rank == 0 and os.environ.get("DSV41_LOG_RELEASES", "0") == "1":
            logger.info("DSV41_RELEASE %s rid %s slot %s planned %s step %s clock %d active %d", why, rid, slot, planned,
                        getattr(self.core, "_syn_calls", 0), self.clock, len(self.reqs))

    def _log_drop(self, why: str, rid, plan, held: bool) -> None:
        """One line per dropped PD plan (default on, rank 0): a plan that ends without an admission may have written
        its slot (the device push lands before the request ends), so these are the events behind slot-reuse faults."""
        if self.rank == 0:
            logger.warning("DSV41_PLAN_DROP %s rid %s slot %s rows_from %s transfer %s quarantined %d clock %d "
                           "quarantine %s", why, rid, plan[0], plan[1], self.concluded.get(rid, (0, "open"))[1],
                           int(held), self.clock, sorted(self.quarantine))

    def _drop_plan(self, rid, why: str, in_flight: bool) -> None:
        """A plan that ends without an admission. Its slot's retained prefix was cut to [0, R) at plan time (the
        push writes [R, P) and the rings); unless SGLang has concluded the rid's transfer with nothing left to land,
        the slot is quarantined until it does (_end_quarantine) or the timeout."""
        plan = self.reserved.pop(rid, None)
        self.reserved_t.pop(rid, None)
        if plan is None:
            return
        held = in_flight and rid not in self.concluded
        if held:
            self.quarantine[plan[0]] = (rid, why, time.time())
        self._log_drop(why, rid, plan, held)

    def _conclude(self, rid, how: str) -> None:
        self.concluded[rid] = (self.clock, how)
        if len(self.concluded) > 8192:
            for r in sorted(self.concluded, key=lambda k: self.concluded[k][0])[:4096]:
                self.concluded.pop(r, None)
        for slot, (qrid, why, t0) in list(self.quarantine.items()):
            if qrid == rid:
                self.quarantine.pop(slot)
                if self.rank == 0:
                    logger.warning("DSV41_PLAN_DROP quarantine end slot %d rid %s (%s; transfer %s) after %.2fs", slot,
                                   rid, why, how, time.time() - t0)

    def transfers_concluded(self, outcomes: dict, held=frozenset()) -> None:
        """SGLang concluded these transfers ({rid: failed}, handoff hook on
        DecodeTransferQueue.pop_transferred_with_outcomes; the poll is all-reduced): Success (every write landed),
        or failed and NOT held for draining (SGLang releases it at once: nothing left to land). A failed transfer
        SGLang holds waits for rid_released."""
        for rid, failed in outcomes.items():
            if not failed:
                self._conclude(rid, "success")
            elif rid not in held:
                self._conclude(rid, "failed_released")

    def rid_released(self, rid) -> None:
        """SGLang released a held failed / aborted transfer (handoff hook on DecodeTransferQueue._do_release; the
        readiness is all-reduced): its prefill acks drained or its deadline passed."""
        self._conclude(rid, "failed_drained")

    def _quarantine_timeouts(self) -> None:
        """Called in every decode(): slots held longer than DSV41_QUARANTINE_S on EVERY rank (all-reduced MIN) are
        freed with their retained prefix dropped (rows_from 0 for the next request), logged as an error."""
        if not self.quarantine:
            return
        import torch.distributed as dist
        from sglang.srt.distributed import parallel_state as sgl_ps

        lim = float(os.environ.get("DSV41_QUARANTINE_S", "120"))
        slots = sorted(self.quarantine)
        now = time.time()
        f = torch.tensor([int(now - self.quarantine[s][2] >= lim) for s in slots], dtype=torch.int64)
        dist.all_reduce(f, op=dist.ReduceOp.MIN, group=sgl_ps.get_tp_group().cpu_group)
        for s, x in zip(slots, f.tolist()):
            if x:
                rid, why, t0 = self.quarantine.pop(s)
                self.retained.pop(s, None)
                logger.error("DSv41 GK (rank %d): QUARANTINE TIMEOUT slot %d: the dropped plan of %s (%s) was not "
                             "concluded by SGLang within %.0fs; the slot is free again with rows_from 0 (a late write "
                             "of that transfer would still corrupt it)", self.rank, s, rid, why, now - t0)

    def release(self, slot: int, why: str = "release") -> None:
        req = self.reqs.pop(slot, None)
        if req is not None:
            self._log_release(why, req.rid, slot)
        if req is not None:
            self.slot_of.pop(req.rid, None)
        self.queue.pop(slot, None)
        seq = self.seq.pop(slot, None)
        if seq is not None:  # an idle slot writes nothing: its caches keep these rows for the session's next turn
            self.retained[slot] = np.asarray(seq[:self.core.slots[slot].pos], dtype=np.int32)
        self.clock += 1
        self.last_used[slot] = self.clock
        self.core.release(slot)

    @staticmethod
    def _barrier():
        import torch.distributed as dist
        from sglang.srt.distributed import parallel_state as sgl_ps

        dist.barrier(group=sgl_ps.get_tp_group().cpu_group)

    def choose_slot(self, ids: np.ndarray, avoid=frozenset()):
        """(free slot, leading tokens of ``ids`` whose KV it still holds): the longest such prefix, else the least
        recently used slot (whose caches the fewest later turns could want); slots in ``avoid`` only if no other is
        free."""
        free = [s for s in range(self.nslots) if s not in self.reqs]
        if any(s not in avoid for s in free):
            free = [s for s in free if s not in avoid]
        best, best_m, best_t = None, -1, None
        for s in free:
            r = self.retained.get(s)
            m = 0
            if r is not None and r.size:
                L = min(r.size, ids.size)
                ne = np.flatnonzero(r[:L] != ids[:L])
                m = int(ne[0]) if ne.size else L
                if m < MIN_REUSE:  # a common head only (the chat template's): not this request's session
                    m = 0
            t = self.last_used.get(s, 0)
            if m > best_m or (m == best_m and t < best_t):
                best, best_m, best_t = s, m, t
        return best, max(best_m, 0)

    def full(self, slot: int) -> bool:
        """A slot that must not commit more now: its queue is at the cap, or its caches are near their end."""
        return (len(self.queue.get(slot, ())) >= QUEUE_CAP
                or self.core.slots[slot].pos + 8 + MARGIN >= self.core.ctx)

    def step(self, hold: set) -> dict:
        """One core step; the committed tokens of every decoding (not held, not new) slot are queued."""
        hold = set(hold) | {s for s in self.queue if self.full(s)}
        committed = self.core.step(hold)
        for slot, toks in committed.items():
            if slot in self.queue:
                self.queue[slot].extend(toks)
            if slot in self.seq:
                self.seq[slot].extend(toks)
        return committed

    def release_rid(self, rid, natural_stop=None) -> None:
        # a PD request that ends before its admission frees its planned slot: natural_stop (it finished at SGLang's
        # prebuilt step, e.g. max_tokens=1: its transfer concluded Success, every write landed) or aborted in
        # pre-alloc / transfer (writes possibly in flight: quarantine)
        slot = self.slot_of.get(rid)
        if rid in self.reserved and slot is None:
            plan = self.reserved[rid]
            self._log_release("abort_before_admit", rid, plan[0], planned=plan)
            self._drop_plan(rid, "finished_before_admit" if natural_stop else "abort_before_admit",
                            in_flight=not natural_stop)
        else:
            self.reserved.pop(rid, None)
            self.reserved_t.pop(rid, None)
        if slot is not None:
            self.release(slot, why="release_rid")

    def sweep(self, present=None) -> None:
        """Free the slots of finished requests and, at a decode batch (``present``: its rids), of requests not in it."""
        for slot, req in list(self.reqs.items()):
            if req.finished() or (present is not None and req.rid not in present):
                self.release(slot, why=("finished:" + type(getattr(req, "finished_reason", None)).__name__) if req.finished() else "gone")

    # -- extend -------------------------------------------------------------------------------------------------------
    def extend(self, batch) -> list:
        self.sweep()
        reqs = batch.reqs
        first = [0] * len(reqs)
        new = {}  # slot -> index in batch
        for i, req in enumerate(reqs):
            if req.finished():
                continue
            reasons = unserved_reasons(req, batch)
            if reasons:
                finish_failed(req, "the DeepSeek-V4.1 GK server serves greedy text generation only, not "
                              + ", ".join(reasons), 400, "BadRequestError")
                continue
            ids = list(req.get_fill_ids())
            if int(req.prefix_len) != 0 or int(req.extend_end) != len(req.full_untruncated_fill_ids):
                finish_failed(req, f"the GK server runs whole prompts (prefix {req.prefix_len}, extend end "
                              f"{req.extend_end} of {len(req.full_untruncated_fill_ids)}): launch with "
                              "--disable-radix-cache and no chunked prefill")
                continue
            if len(ids) + 8 + MARGIN >= self.core.ctx:
                finish_failed(req, f"a prompt of {len(ids)} tokens does not fit a GK slot of {self.core.ctx} "
                              "positions", 400, "BadRequestError")
                continue
            self.release_rid(req.rid)  # a retracted request comes back with its whole sequence
            arr = np.asarray(ids, dtype=np.int32)
            slot, match = self.choose_slot(arr)
            if slot is None:
                raise RuntimeError(f"DSv41 GK: no free slot for request {req.rid} (slots {sorted(self.reqs)}); the "
                                   "server runs at most 16 requests (--max-running-requests 16)")
            smp_kw = self._sampling(req)
            self.core.admit(slot, ids, None, **smp_kw)
            self.reqs[slot], self.slot_of[req.rid] = req, slot
            self.seq[slot] = list(ids)
            new[slot] = i
        hold = set()  # the step holds only the slots whose queue is full
        decoding = len([s for s in self.reqs if s not in new])
        todo = set(new)
        t0, n = time.time(), 0
        while todo:
            committed = self.step(hold)
            n += 1
            for slot in list(todo):
                if slot in committed:  # the prompt's last rows ran: its first sampled token; it decodes from now on
                    first[new[slot]] = int(committed[slot][-1])
                    todo.discard(slot)
                    self.queue[slot] = []
        self.prompt_steps += n
        if new and self.rank == 0:
            logger.info("DSv41 GK: admitted %d request(s) (slots %s, prompts %s tokens) in %d steps, %.2fs; %d "
                        "decoding slot(s) queued %s tokens", len(new), sorted(new),
                        [len(reqs[i].get_fill_ids()) for i in new.values()], n, time.time() - t0, decoding,
                        sorted(len(q) for q in self.queue.values() if q))
        return first

    def _sampling(self, req) -> dict:
        """The core's sampling arguments of a request (every rank computes the same): temperature (greedy below
        sampling.GREEDY_TEMPERATURE or at top_k == 1), its seed (sglang_neuron.sampling.request_seed: sampling_seed,
        else a hash of the rid), top_p / top_k only with the filter kernel (DSV41_SAMPLE_FILTER=1; the server's
        SGLANG_NEURON_SAMPLER=temperature already refuses them at the tokenizer), min_p never (ignored, logged)."""
        from dsv41gk import sampling as smp
        from sglang_neuron.sampling import request_seed

        p = req.sampling_params
        T = float(p.temperature or 0.0)
        top_k = int(p.top_k) if p.top_k is not None else -1
        top_p = float(p.top_p) if p.top_p is not None else 1.0
        if smp.is_greedy(T, top_k):
            return dict(temperature=0.0, top_p=1.0, top_k=-1, min_p=0.0, seed=request_seed(req))
        min_p = float(getattr(p, "min_p", 0.0) or 0.0)
        if getattr(self.core, "emit_logits", False):
            # every filter is exact: those slots' rows are sampled on rank 0 from the GK's logits (_filter_sample)
            return dict(temperature=T, top_p=top_p, top_k=top_k, min_p=min_p, seed=request_seed(req))
        filt = getattr(self.core, "sample_filter", False)
        if not filt and (top_p < 1.0 or 0 < top_k < smp.TOP_K_ALL):
            if self.rank == 0:
                logger.warning("DSv41 GK: %s asks top_p %s top_k %s; this GK samples the full vocabulary "
                               "(DSV41_SAMPLE_FILTER=0): applied without them", req.rid, top_p, top_k)
            top_p, top_k = 1.0, -1
        if getattr(p, "min_p", 0.0) and self.rank == 0:
            logger.warning("DSv41 GK: %s asks min_p %s, which the GK does not apply", req.rid, p.min_p)
        return dict(temperature=T, top_p=top_p, top_k=top_k, min_p=0.0, seed=request_seed(req))

    def _filter_sample(self, rows: dict) -> dict:
        """Rank 0, the core's platform sampler: {slot: logits [rows, V] fp32} -> {slot: tokens [rows]}, each row an
        independent draw from softmax(logits / T) after top-k, top-p and min-p (SGLang's order), keyed by the
        request's seed and the row's position, so a request's draws do not depend on its batch."""
        from sglang_neuron.sampling import request_seed

        out = {}
        for slot, lg in rows.items():
            req = self.reqs.get(slot)
            p = req.sampling_params
            T = max(float(p.temperature or 0.0), 1e-5)
            top_k = int(p.top_k) if p.top_k is not None else -1
            top_p = float(p.top_p) if p.top_p is not None else 1.0
            min_p = float(getattr(p, "min_p", 0.0) or 0.0)
            x = torch.as_tensor(lg, dtype=torch.float32) / T
            if 0 < top_k < x.shape[-1]:
                kth = torch.topk(x, top_k, dim=-1).values[..., -1:]
                x = x.masked_fill(x < kth, float("-inf"))
            pr = torch.softmax(x, dim=-1)
            if min_p > 0.0:
                pr = pr.masked_fill(pr < min_p * pr.max(dim=-1, keepdim=True).values, 0.0)
            if top_p < 1.0:
                sp, si = torch.sort(pr, dim=-1, descending=True)
                drop = (torch.cumsum(sp, dim=-1) - sp) > top_p
                sp = sp.masked_fill(drop, 0.0)
                pr = torch.zeros_like(pr).scatter(-1, si, sp)
            pos0 = int(self.core.slots[slot].pos)
            seed = int(request_seed(req))
            toks = []
            for j in range(pr.shape[0]):
                g = torch.Generator().manual_seed((seed * 1000003 + pos0 + j) & ((1 << 63) - 1))
                toks.append(int(torch.multinomial(pr[j] / pr[j].sum(), 1, generator=g)))
            out[slot] = toks
            if _DUMP_SAMPLE and self._dumped < _DUMP_MAX:
                # audit test (b): the raw logits of row 0 + the request's filters + the token drawn for it, so
                # tests/filter_dist.py can check the draws against an independent implementation of the filters
                import numpy as np
                np.savez(os.path.join(_DUMP_SAMPLE, f"s{self._dumped:05d}.npz"), logits=np.asarray(lg[0], np.float32),
                         T=T, top_k=top_k, top_p=top_p, min_p=min_p, tok=toks[0], seed=seed, pos=pos0)
                self._dumped += 1
        return out

    def plan_dest(self, req):
        """(GK slot, rows_from) of a PD request SGLang is pre-allocating on the decode (before it publishes the
        request's destination to the prefill): a free slot not planned for another request, preferring the one whose
        caches hold the longest prefix of the prompt (its session's last turn; at least MIN_REUSE tokens), and the even
        number of leading rows the prefill need not send. Every rank computes the same (same calls, same tables)."""
        rid = req.rid
        if str(getattr(req, "bootstrap_host", "")) == "2.2.2.2":
            # SGLang's warm-up / health check (FAKE_BOOTSTRAP_HOST): no prefill pushes it and admit_staged finishes it
            # without a slot, so it gets a nominal destination and reserves nothing (it used to hold a plan until the
            # TTL: 16 health checks planned every free slot and each new plan then dropped the oldest)
            return 0, 0
        if rid in self.reserved:
            return self.reserved[rid]
        # slot ownership follows SGLang's request-pool row (Hy4: slot = req_pool_idx - 1): the decode pool has exactly
        # max_running_requests rows (--disaggregation-decode-extra-slots 0), every pre-allocated / transferring /
        # running request holds one, so at most nslots requests are alive. When a row is handed to a new request its
        # previous owner is dead (aborted or failed in pre-allocation / transfer, or finished): its plan and slot are
        # freed here, so a free slot always exists and no live request's plan is ever taken.
        p = getattr(getattr(req, "kv", None), "req_pool_idx", None)
        if p is None:
            p = getattr(req, "req_pool_idx", None)
        if p is not None:
            old = self.pool_owner.get(int(p))
            if old is not None and old != rid:
                self._evict_rid(old)
            self.pool_owner[int(p)] = rid
            if int(p) > self.nslots and not getattr(self, "_warned_pool", False):
                self._warned_pool = True  # the decode's request pool has more rows than GK slots
                logger.error("DSv41 GK (rank %d): SLOT INVARIANT: request-pool row %d > %d GK slots (%d rows owned)",
                             self.rank, int(p), self.nslots, len(self.pool_owner))
        self.clock += 1
        # free the slots of requests that finished since the last decode batch first: SGLang pre-allocates a finished
        # request's successor before this engine's next decode call (where the sweep would otherwise run), and without
        # this the successor found no free slot and dropped the OLDEST plan, i.e. another request whose transfer was in
        # flight to that slot (dk18: 206, dk27: 21 drops on rank 0 under AIME x8 at 16 slots)
        self.sweep()
        self._expire_reserved()
        ids = np.asarray(req.origin_input_ids, dtype=np.int32)
        taken = {sl for sl, _ in self.reserved.values()}
        free = [sl for sl in range(self.nslots) if sl not in self.reqs and sl not in taken and sl not in self.quarantine]
        if not free and self.reserved:
            # must not happen any more (pool-row ownership above); kept as a last resort, logged as an invariant breach
            old = min(self.reserved_t, key=self.reserved_t.get)
            logger.error("DSv41 GK (rank %d): SLOT INVARIANT: %d active + %d planned, pool owners %d", self.rank,
                         len(self.reqs), len(self.reserved), len(self.pool_owner))
            logger.warning("DSv41 GK (rank %d): no unplanned free slot for %s: dropping the plan of %s (slot %d)",
                           self.rank, rid, old, self.reserved[old][0])
            self._drop_plan(old, "dropped_oldest", in_flight=True)
            taken = {sl for sl, _ in self.reserved.values()}
            free = [sl for sl in range(self.nslots) if sl not in self.reqs and sl not in taken
                    and sl not in self.quarantine]
        if not free and self.quarantine and self.rank == 0:
            logger.warning("DSV41_PLAN_DROP no plannable slot for %s: %d active, %d planned, quarantined %s", rid,
                           len(self.reqs), len(self.reserved), sorted(self.quarantine))
        slot, match = self.choose_slot(ids, avoid=set(range(self.nslots)) - set(free))
        if slot is None or slot not in free:
            return None
        # whole 512-position pages (the cp prefill's push granularity, S0 contract; costs < 512 rows on the pf path)
        R = (min(match, int(ids.size) - 1) // 512 * 512) if match >= MIN_REUSE else 0
        # From here on the slot holds only rows [0, R) of its previous session: this plan's hand-off rewrites rows
        # [R, P) and the window / drafter rings (device push: straight into the slot's caches) whether or not the
        # request is ever admitted - a request that finishes at the prefill (max_tokens=1: SGLang's decode finishes
        # it at the prebuilt step, no decode batch, no admit_staged), one aborted or evicted after its transfer
        # started, or a push that fails midway still leaves its writes in the slot. retained[slot] becomes the new
        # request's tokens only at a successful admission (release() records seq[:pos]).
        prev = self.retained.get(slot)
        if prev is not None:
            self.retained[slot] = prev[:R]
        self.reserved[rid] = (slot, R)
        self.reserved_t[rid] = self.clock
        if self.rank == 0 and os.environ.get("DSV41_LOG_PLANS", "0") == "1":  # tests: one line a plan
            logger.info("DSV41_PLAN rid %s slot %d rows_from %d P %d clock %d quarantine %s", rid, slot, R,
                        int(ids.size), self.clock, sorted(self.quarantine))
        return slot, R

    def _evict_rid(self, rid) -> None:
        """A request SGLang no longer holds (its pool row went to another request): drop its plan, free its slot."""
        plan = self.reserved.get(rid)
        slot = self.slot_of.get(rid)
        if slot is not None:
            self.reserved.pop(rid, None)
            self.reserved_t.pop(rid, None)
            self.release(slot, why="pool_row_reused")
        elif plan is not None:
            self._log_release("plan_of_dead_request", rid, plan[0], planned=plan)
            self._drop_plan(rid, "plan_of_dead_request", in_flight=True)

    def _expire_reserved(self):
        """Drop plans older than DSV41_RESERVE_TTL ticks of the logical clock (50000, ~1 h of decode forwards: requests
        aborted before their transfer finished); every rank drops exactly the same plans."""
        ttl = int(os.environ.get("DSV41_RESERVE_TTL", "50000"))
        for rid in [r for r, t in self.reserved_t.items() if self.clock - t > ttl]:
            self._drop_plan(rid, "ttl", in_flight=True)

    def _find_staged(self, room: int, P: int) -> int:
        """The decode staging record holding the hand-off of ``room`` (meta complete), or -1."""
        from dsv41serve.stage import MAGIC, META

        st = self.dstage
        for r in range(st.ns):
            m = st.view(r, "meta")
            if (int(m[META["MAGIC"]]) == MAGIC and int(m[META["ROOM"]]) == room and int(m[META["P"]]) == P
                    and int(m[META["SEQ"]]) > 0 and int(m[META["SEQ"]]) == int(m[META["SEQ_END"]])):
                return r
        return -1

    def admit_staged(self, reqs) -> None:
        """SGLang PD decode: admit the requests SGLang just moved in (prebuilt: their KV transfer succeeded, the first
        token is req.output_ids[-1]) from their staging records. Every rank reads the same records; the record index
        is agreed (all-reduce) so that every rank admits the same requests."""
        import torch.distributed as dist
        from sglang.srt.distributed import parallel_state as sgl_ps

        from dsv41serve.stage import META

        warm = [r for r in reqs if str(getattr(r, "bootstrap_host", "")) == "2.2.2.2"]
        for req in warm:
            self.reserved.pop(req.rid, None)
            self.reserved_t.pop(req.rid, None)
            # SGLang's PD warm-up request (FAKE_BOOTSTRAP_HOST: no prefill, no hand-off): it ends with its one token
            from sglang.srt.managers.schedule_batch import FINISH_LENGTH

            req.finished_len = len(req.output_ids)
            req.request_finish(FINISH_LENGTH(length=len(req.output_ids)))
        reqs = [r for r in reqs if r not in warm]
        if not reqs:
            return
        # SGLang marks a PD request's transfer Success only after every prefill rank's writes (meta last) and the
        # all-reduced decode poll, so its record has landed by now: one look, no wait inside the decode step (a rank that
        # does not see it fails the request below; the balancer runs it again)
        recs = []
        t0 = time.time()
        for req in reqs:
            room, P = int(req.bootstrap_room), len(req.origin_input_ids)
            r = self._find_staged(room, P)
            if r < 0 and STAGE_WAIT > 0:  # DSV41_STAGE_WAIT (s, default 0): a bounded grace for debugging only
                while r < 0 and time.time() - t0 < STAGE_WAIT:
                    time.sleep(0.002)
                    r = self._find_staged(room, P)
            recs.append(r)
        lo = torch.tensor(recs, dtype=torch.int64)
        hi = lo.clone()
        g = sgl_ps.get_tp_group().cpu_group
        dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=g)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=g)
        wait = time.time() - t0
        for req, a, b in zip(reqs, lo.tolist(), hi.tolist()):
            if a < 0 or a != b:
                logger.error("DSv41 GK (rank %d): no staged hand-off for %s (room %s; records %d..%d after %.1fs)",
                             self.rank, req.rid, req.bootstrap_room, a, b, wait)
                finish_failed(req, "the prefill hand-off did not arrive", 503, "ServiceUnavailableError")
                continue
            st = self.dstage
            ids = np.asarray(req.origin_input_ids, dtype=np.int32)
            P = int(ids.size)
            m = st.view(a, "meta")
            R = int(m[META["ROWS_FROM"]])
            first = int(req.output_ids[-1]) if req.output_ids else int(m[META["FIRST_TOKEN"]])
            if first != int(m[META["FIRST_TOKEN"]]) and self.rank == 0:
                logger.warning("DSv41 GK: %s first token %d from SGLang, %d in the record", req.rid, first,
                               int(m[META["FIRST_TOKEN"]]))
            if P + 8 + MARGIN >= self.core.ctx:
                finish_failed(req, f"a prompt of {P} tokens does not fit a GK slot of {self.core.ctx} positions", 400,
                              "BadRequestError")
                continue
            plan = self.reserved.pop(req.rid, None)
            self.reserved_t.pop(req.rid, None)
            if DEVICE_PUSH:
                occ = self.reqs.get(a)
                if occ is not None and occ.rid != req.rid:
                    # the push of `req` wrote slot a's caches while another request decodes in it (a dropped or
                    # reassigned plan): the occupant's KV is corrupted, so both fail (the balancer reruns them)
                    logger.error("DSv41 GK (rank %d): PUSH INTO LIVE SLOT: room %s (%s) landed in slot %d, occupied by %s; "
                                 "plan %s; failing both", self.rank, req.bootstrap_room, req.rid, a, occ.rid, plan)
                    finish_failed(occ, f"slot {a} overwritten by another request's hand-off", 500)
                    self.release(a, why="push_into_live")
                    self.retained.pop(a, None)  # the occupant's rows were overwritten: nothing in the slot is valid
                    finish_failed(req, f"hand-off landed in live slot {a}", 500)
                    continue
            if plan is not None and plan[0] not in self.reqs:
                slot = plan[0]
                r = self.retained.get(slot)
                match = prefix_match(r, ids) if r is not None else 0
            else:
                taken = {sl for sl, _ in self.reserved.values()}
                slot, match = self.choose_slot(ids, avoid=taken)
            if slot is None:
                finish_failed(req, "no free GK slot", 503, "ServiceUnavailableError")
                continue
            if match < R:
                logger.error("DSv41 GK (rank %d): the hand-off of %s starts at row %d, slot %d holds %d", self.rank,
                             req.rid, R, slot, match)
                finish_failed(req, f"slot {slot} no longer holds rows [0, {R})", 503, "ServiceUnavailableError")
                continue
            tt = time.time()
            if DEVICE_PUSH:
                # the device push wrote the slot ranks' caches; the record holds meta + carry_r2 (host state only)
                if plan is None or a != slot:
                    finish_failed(req, f"device hand-off landed in slot {a}, planned {plan}", 500)
                    continue
                handoff = {"landed": True, "carry_r2": torch.from_numpy(st.view(a, "carry_r2")), "rows_from": 0,
                           "fp8": int(m[META["KV_FMT"]]) == 1}  # FP8-KV Stage A: convert kv_stage [R, P) at admit
            else:
                handoff = st.handoff(a, P, R)
            handoff["first_token"] = first
            try:
                self.core.admit(slot, ids.tolist(), handoff, rows_from=R, **self._sampling(req))
            except ValueError as e:  # the hand-off's KV format != this decode's DSV41_XFER_FP8 (every rank: same meta)
                if "kv_fmt" not in str(e):
                    raise
                logger.error("DSv41 GK (rank %d): %s (room %s): %s", self.rank, req.rid, req.bootstrap_room, e)
                finish_failed(req, str(e), 500)
                continue
            self.reqs[slot], self.slot_of[req.rid] = req, slot
            self.seq[slot] = ids.tolist() + [first]
            self.queue[slot] = []
            self.pd_stats["admits"] += 1
            self.pd_admits_now += 1
            self.pd_stats["reused_rows"] += R
            self.pd_stats["rows"] += P
            if self.rank == self.core.slot_id * 4 or self.rank == 0:
                logger.info("DSv41 GK (rank %d): admitted %s (room %s) into slot %d from staging record %d: P %d, "
                            "rows from %d, waited %.2fs, admit %.2fs %s%s; first token %d; totals %s", self.rank,
                            req.rid, req.bootstrap_room, slot, a, P, R, wait, time.time() - tt,
                            getattr(self.core, "admit_timing", None) if slot == self.core.slot_id else "",
                            (" stage %.1f ms" % self.core.stage_ms) if handoff.get("fp8") and slot == self.core.slot_id
                            and getattr(self.core, "stage_ms", None) is not None else "", first,
                            self.pd_stats)
        if self.pd_admits_now:
            self.pd_admits_now = 0
            self._barrier()

    def decode(self, batch):
        self.clock += 1
        reqs = batch.reqs
        present = {r.rid for r in reqs}
        self.sweep(present)
        self._quarantine_timeouts()
        if self.role == "decode":
            self.admit_staged([r for r in reqs if r.rid not in self.slot_of and not r.finished()])
        n = len(reqs)
        lens = np.zeros(n, np.int64)
        bad = {}
        for i, req in enumerate(reqs):
            slot = self.slot_of.get(req.rid)
            lens[i] = int(req.kv.kv_committed_len)
            if slot is None:
                if getattr(req, "to_finish", None) is not None:  # finishing this step (a PD warm-up): no token
                    bad[i] = None
                    continue
                bad[i] = f"request {req.rid} has no GK slot (it never ran an extend here)"
                continue
            s = self.core.slots[slot]
            if s.pos != lens[i] + len(self.queue[slot]):
                bad[i] = (f"slot {slot} is at position {s.pos}, SGLang's committed length is {lens[i]} with "
                          f"{len(self.queue[slot])} tokens queued")
            elif not self.queue[slot] and self.full(slot):
                bad[i] = f"slot {slot} is full ({s.pos} of {self.core.ctx} positions)"
        t0 = time.time()
        self.step(set())
        dt = time.time() - t0
        self.decode_steps += 1
        tokens = torch.full((n, Q), PAD, dtype=torch.int64)
        accept = torch.ones(n, dtype=torch.int32)
        new_lens = torch.from_numpy(lens + 1)
        bonus = torch.zeros(n, dtype=torch.int64)
        total = 0
        for i, req in enumerate(reqs):
            if i in bad:
                if bad[i] is not None:
                    logger.error("DSv41 GK (rank %d): %s; the request fails", self.rank, bad[i])
                    finish_failed(req, bad[i])
                tokens[i, 0] = 0
                continue
            q = self.queue[self.slot_of[req.rid]]
            c, q[:] = q[:Q], q[Q:]
            if not c:
                finish_failed(req, "the GK committed no token for the request's slot")
                tokens[i, 0] = 0
                continue
            tokens[i, :len(c)] = torch.tensor(c, dtype=torch.int64)
            accept[i] = len(c)
            new_lens[i] = int(lens[i]) + len(c)
            bonus[i] = c[-1]
            total += len(c)
        self._log(n, total, dt, len([b for b in bad.values() if b is not None]))
        return tokens.reshape(-1), accept, new_lens, bonus

    def _log(self, n: int, total: int, dt: float, nbad: int) -> None:
        w = self.win
        w["steps"] += 1
        w["tokens"] += total
        w["slots"] += n
        w["ms"] += dt * 1e3
        if self.verbose and self.rank == 0:
            logger.info("DSv41 GK step %d: %d slots, %d tokens, %.1f ms %s", self.decode_steps, n, total, dt * 1e3,
                        self.core.timing)
        if self.rank == 0 and w["steps"] >= self.log_every:
            el = time.time() - w["t0"]
            logger.info("DSv41 GK: %d decode steps, mean %.1f ms a step (last %s), %.1f slots, AL %.2f tokens a "
                        "request-step, %.1f tokens a step, %.0f tokens/s; total %d decode + %d prompt steps",
                        w["steps"], w["ms"] / w["steps"], self.core.timing, w["slots"] / w["steps"],
                        w["tokens"] / max(1, w["slots"]), w["tokens"] / w["steps"], w["tokens"] / max(el, 1e-9),
                        self.decode_steps, self.prompt_steps)
            self.win = {"t0": time.time(), "steps": 0, "tokens": 0, "slots": 0, "ms": 0.0, "acc": 0, "rows": 0}


def _worker_class():
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
    from sglang.srt.speculative.dspark_components.dspark_draft import make_next_draft_input

    class DSv41GKDsparkWorker(BaseSpecWorker):
        """SGLang's spec-v2 worker of the DeepSeek-V4.1 GK server (the module docstring)."""

        def __init__(self, server_args, gpu_id: int, nccl_port: int, target_worker, **kwargs):
            super().__init__()
            self._target_worker = target_worker
            self._draft_worker = None  # the drafter runs inside the core
            self.server_args = server_args
            self.model = target_worker.model_runner.model
            if not hasattr(self.model, "core"):
                raise ValueError(f"the DSv41 GK worker serves dsv41serve's host, not {type(self.model).__name__}")
            from sglang.srt.runtime_context import get_server_args

            resolved = get_server_args().resolved_dict()  # the launch's values after SGLang's resolution
            q = int(resolved.get("speculative_num_draft_tokens") or 0)
            if q != Q:
                raise ValueError(f"--speculative-num-draft-tokens {q}: the GK verifies {Q} rows a request "
                                 "(--speculative-dspark-block-size 5)")
            if not resolved.get("disable_overlap_schedule", False):
                raise ValueError("the DSv41 GK worker runs synchronously: launch with --disable-overlap-schedule")
            self.speculative_num_steps, self.speculative_num_draft_tokens, self.topk = 1, Q, 1
            logger.info("DSv41 GK DSPARK worker: %d verify rows a request, synchronous schedule", Q)

        @property
        def target_worker(self):
            return self._target_worker

        @property
        def draft_worker(self):
            return None

        def init_cuda_graphs(self):
            return None

        def init_attention_backends(self):
            return None

        @property
        def primary_draft_kv_pool(self):
            return None

        def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
            engine = self.model.engine
            if engine is not None:
                engine.release_rid(rid, natural_stop=natural_stop)

        def block_accept_estimate_log_suffix(self) -> Optional[str]:
            return None

        def dump_info_records(self) -> Optional[dict]:
            return None

        def clear_info_records(self) -> None:
            return None

        def _engine(self):
            if self.model.engine is None:
                self.model._ensure_runtime()
            return self.model.engine

        def forward_batch_generation(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None,
                                     **kwargs):
            if pp_proxy_tensors is not None:
                raise ValueError("the DSv41 GK worker runs no pipeline stage")
            mode = batch.forward_mode
            if mode.is_idle() or (mode.is_decode() and batch.batch_size() == 0):
                empty = torch.zeros(0, dtype=torch.int64)
                result = GenerationBatchResult(
                    logits_output=LogitsProcessorOutput(next_token_logits=None), next_token_ids=empty,
                    accept_lens=torch.zeros(0, dtype=torch.int32),
                    next_draft_input=make_next_draft_input(bonus_tokens=empty, new_seq_lens=empty),
                    speculative_num_draft_tokens=Q, new_seq_lens=empty, can_run_cuda_graph=False)
            elif mode.is_decode():
                tokens, accept, new_lens, bonus = self._engine().decode(batch)
                result = GenerationBatchResult(
                    logits_output=LogitsProcessorOutput(next_token_logits=None), next_token_ids=tokens,
                    accept_lens=accept, next_draft_input=make_next_draft_input(bonus_tokens=bonus,
                                                                               new_seq_lens=new_lens),
                    speculative_num_draft_tokens=Q, new_seq_lens=new_lens, can_run_cuda_graph=False)
            elif mode.is_extend():
                # HiCache: the forward that reads a host-tier load waits for it (TpModelWorker.forward_batch_generation
                # does this, and the platform's LayerDoneCounter.set_consumer patch waits on the load's device event:
                # host_pool.set_consumer_waits); this worker does not go through the target worker's forward, so it
                # sets the consumer itself. No-op without HiCache (no counter registered).
                ci = getattr(batch, "hicache_consumer_index", -1)
                kw = {}
                if ci is not None and ci >= 0:
                    kw["host_load_failed"] = _hicache_consume(self._target_worker, ci, self._engine())
                first = torch.tensor(self._engine().extend(batch, **kw), dtype=torch.int64)
                seq_lens = batch.seq_lens.to("cpu").to(torch.int64)
                result = GenerationBatchResult(
                    logits_output=LogitsProcessorOutput(next_token_logits=None), next_token_ids=first,
                    next_draft_input=make_next_draft_input(bonus_tokens=first, new_seq_lens=seq_lens),
                    new_seq_lens=seq_lens, can_run_cuda_graph=False)
            else:
                raise RuntimeError(f"the DSv41 GK worker runs extend, decode and idle batches, not {mode}")
            if on_publish is not None:
                on_publish(result.new_seq_lens)
            return result

    return DSv41GKDsparkWorker


_WORKER = None


def worker_class() -> type:
    global _WORKER
    if _WORKER is None:
        _WORKER = _worker_class()
    return _WORKER
