"""The prefill role of the DeepSeek-V4.1 1P1D server under SGLang (--disaggregation-mode prefill).

The SGLang prefill scheduler runs its chunked prefill (--chunked-prefill-size 16384, --disable-radix-cache) through
the DSPARK worker (worker.py), whose extend batches come here. Every request's chunk forward is one call of the
dsv41pf PrefillEngine on every rank: eng.prefill(prompt, key=rid, upto=extend_end, rows_from=R, sampling=...). The
engine plans its own chunks from its token-chain prefix cache, so calls inside the cached prefix do no device work. The
final call (upto == P) returns the hand-off on rank 0's host and the first token, which the
engine samples (temperature / top-k / top-p / seed, the decode GK's noise at position P - 1).

The hand-off goes into a staging record (stage.py, /dev/shm/dsv41_pstage) that the transfer layer pushes to the
decode: SGLang's NIXL KV manager (LIBFABRIC / EFA) with dsv41serve.handoff's hooks. rows_from: the rows the decode
slot already holds (handoff.dest_of(room); 0 without one).

Every rank makes the same engine calls in the same order. The batch is the same on all TP ranks, rows_from and the
first token are broadcast from rank 0, and an abandoned request (a started key missing from a later batch: SGLang keeps
its chunked request in every prefill batch until the last chunk) is aborted on every rank. A batch may hold several
requests (a follow-up's short extend beside a long prompt's chunk): one engine call each, in batch order.

Environment: DSV41PF_MAXP (1114112), DSV41PF_WARM (prompt lengths compiled at load, "2048,16384"),
DSV41_PSTAGE_RECORDS (4), DSV41_XFER_DEVICE (1: the device push, xfer_device.py).
"""
from __future__ import annotations

import logging
import os
import threading
import time

import numpy as np
import torch

from dsv41serve import paths as _paths

logger = logging.getLogger(__name__)

PSTAGE = os.environ.get("DSV41_PSTAGE", "/dev/shm/dsv41_pstage")
NREC = int(os.environ.get("DSV41_PSTAGE_RECORDS", "4"))

# bootstrap room -> (record, P, rows_from) of the hand-offs staged and not yet pushed (transfer layer reads it)
PREFILL_RECORD: dict = {}
# PD device push (DSV41_XFER_DEVICE=1, dsv41serve.xfer_device): room -> (key, P, rows_from, first_token) of the hand-offs held in
# the engine's device hand-off slots (eng.handoff_regions(key)), on every rank; ENGINE: this rank's PrefillEngine
PREFILL_DEVICE: dict = {}
ENGINE = None
DEVICE_PUSH = os.environ.get("DSV41_XFER_DEVICE", "1") == "1"
_LOCK = threading.Lock()
_HOST = None


def record_done(room) -> None:
    """The transfer layer's completion call: the record of ``room`` has been pushed (or the push failed for good)
    and may be reused."""
    h = _HOST
    with _LOCK:
        ent = PREFILL_RECORD.pop(int(room), None)
        if ent is not None and h is not None:
            h.free.append(ent[0])
        dev = PREFILL_DEVICE.pop(int(room), None)
    if dev is not None and h is not None:
        h.eng.release(dev[0])  # the key's device hand-off slot


def _tp_group():
    from sglang.srt.distributed import parallel_state as sgl_ps

    return sgl_ps.get_tp_group().cpu_group


def _bcast_ints(vals, group):
    import torch.distributed as dist

    t = torch.tensor(vals, dtype=torch.int64)
    dist.broadcast(t, src=0, group=group)  # the TP group is the whole world (global rank 0 is its rank 0)
    return t.tolist()


class Watchdog:
    """Rank 0: end the process when an engine call runs past its deadline (DSV41_PF_WATCHDOG s + 0.5 s / 1K tokens;
    0: off). A device collective that never completes hangs every rank with no runtime error (seen under
    DSV41PF_SYNC_PROGRAMS=1); the SGLang server then exits and serve_pd's restart loop starts it again."""

    def __init__(self, rank: int):
        self.base = float(os.environ.get("DSV41_PF_WATCHDOG", "300")) if rank == 0 else 0.0
        self.t = None

    def start(self, what: str, n_tokens: int):
        if self.base <= 0:
            return
        lim = self.base + 0.5 * n_tokens / 1000.0

        def fire():
            logger.error("DSv41 prefill: PREFILL_WATCHDOG: %s still running after %.0fs: exiting", what, lim)
            cap = os.environ.get("DSV41_PF_HANG_CAPTURE", "")  # evidence while the ranks still hang, before the restart
            if cap:
                import subprocess
                import time
                out = os.path.join(_paths.env_path("DSV41_PF_HANG_DIR"),
                                   "hang_" + time.strftime("%H%M%S"))
                try:
                    r = subprocess.run(["bash", cap, out], capture_output=True, text=True, timeout=240)
                    logger.error("DSv41 prefill: PREFILL_WATCHDOG: captured %s: %s", out, r.stdout.strip()[-200:])
                except Exception as e:  # noqa: BLE001
                    logger.error("DSv41 prefill: PREFILL_WATCHDOG: capture %s failed: %s", out, e)
            for h in logging.getLogger().handlers:
                try:
                    h.flush()
                except Exception:  # noqa: BLE001
                    pass
            os._exit(4)

        self.t = threading.Timer(lim, fire)
        self.t.daemon = True
        self.t.start()

    def stop(self):
        if self.t is not None:
            self.t.cancel()
            self.t = None


def sampling_of(req) -> dict:
    """The engine's sampling dict of a request (the decode computes the same seed: sglang_neuron.sampling)."""
    from sglang_neuron.sampling import request_seed

    p = req.sampling_params
    T = float(p.temperature or 0.0)
    return {"temperature": T, "top_k": int(p.top_k) if p.top_k is not None else -1,
            "top_p": float(p.top_p) if p.top_p is not None else 1.0, "min_p": float(getattr(p, "min_p", 0.0) or 0.0),
            "seed": int(request_seed(req))}


class PrefillHost:
    """The rank's PrefillEngine and staging (rank 0)."""

    def __init__(self, rank: int):
        global _HOST
        from dsv41pf.dist import Dist
        from dsv41pf.engine import PrefillEngine
        from dsv41pf.kernels import make_kern

        self.rank = rank
        self.D = Dist(external=True)
        self.maxp = int(os.environ.get("DSV41PF_MAXP", "1114112"))
        t0 = time.time()
        self.eng = PrefillEngine("dev", n_layers=40, dist=self.D, kern=make_kern(), maxp=self.maxp, log=self.D.log)
        if rank == 0:
            logger.info("DSv41 prefill: engine built in %.0fs (maxp %d)", time.time() - t0, self.maxp)
        global ENGINE
        ENGINE = self.eng
        if DEVICE_PUSH:
            # one device hand-off slot per request whose push may be pending: at most --max-running-requests
            self.eng.enable_handoff_slots(nslot=int(os.environ.get("DSV41_HANDOFF_SLOTS", "16")))
        self.group = _tp_group()
        import inspect

        # the device push sends from the engine's device slots: no host copy of the big regions
        self._extra = ({"host_out": False} if DEVICE_PUSH and "host_out" in inspect.signature(self.eng.prefill).parameters
                       else {})
        self.stage = None
        self.free = list(range(NREC))
        if rank == 0 and not DEVICE_PUSH:
            from dsv41serve.stage import Stage

            self.stage = Stage(PSTAGE, NREC, create=True)
        self.inflight = set()  # keys whose chunks are running (their final call not made yet)
        self.rows_from = {}  # key -> rows_from, agreed at its first chunk
        self.seq = 0
        self.stats = {"requests": 0, "calls": 0, "noop_calls": 0, "prefix_hit": 0, "rows": 0, "s": 0.0}
        self.wd = Watchdog(rank)
        _HOST = self

    def warm(self, lengths=None):
        lengths = lengths if lengths is not None else os.environ.get("DSV41PF_WARM", "2048,16384")
        ls = [int(x) for x in str(lengths).split(",") if x]
        if hasattr(self.eng, "warm_serving"):
            # every program serving uses (keyed chunk calls, tail buckets, restores, follow-ups, hand-off slot copies)
            t0 = time.time()
            got = self.eng.warm_serving(ls)
            if self.rank == 0:
                logger.info("DSv41 prefill: warm_serving %s in %.0fs: %s", ls, time.time() - t0, got)
            self.D.barrier()
            return
        for n in ls:
            t0 = time.time()
            self.eng.prefill([1000 + (i * 7919) % 120000 for i in range(n)])  # in-vocabulary ids
            if self.rank == 0:
                logger.info("DSv41 prefill: warm %d in %.1fs", n, time.time() - t0)
        self.D.barrier()

    def release_rid(self, rid) -> None:
        """SGLang finished a request: nothing to free (the engine's prefix cache keeps what it keeps)."""

    def _dest(self, req) -> int:
        """rows_from of a request's hand-off: the rows its decode slot already holds (the transfer layer's
        dest_of(room) on rank 0), the same on every rank."""
        R = 0
        if self.rank == 0:
            try:
                from dsv41serve import handoff

                d = getattr(handoff, "dest_of", None)
                if d is not None:
                    got = d(int(req.bootstrap_room))
                    R = int(got[1]) if got is not None else 0
            except ImportError:
                R = 0
        return int(_bcast_ints([R & ~1], self.group)[0])

    def _record(self) -> int:
        """A free staging record (rank 0); waits for the transfer layer to free one."""
        t0 = time.time()
        while True:
            with _LOCK:
                if self.free:
                    return self.free.pop(0)
            if time.time() - t0 > 600:
                raise RuntimeError(f"no free prefill staging record in 600 s ({NREC} records, all pushing)")
            time.sleep(0.005)

    def _stage(self, req, out, P: int, R: int) -> int:
        """Rank 0: the final call's hand-off into a staging record (absolute rows), meta last."""
        from dsv41serve.stage import MAGIC, META

        st = self.stage
        s = self._record()
        h0 = int(out.get("rows_from", 0) or 0)  # the engine's first row of comp / idxk (it copied only rows >= h0)
        if h0 and h0 != R:
            raise RuntimeError(f"the engine returned rows from {h0}, asked {R}")

        def put(name, t, lo=None):
            t = t.detach().contiguous().cpu() if torch.is_tensor(t) else torch.as_tensor(t)
            v = st.view(s, name)
            src = t.view(torch.uint16).numpy() if t.dtype == torch.bfloat16 else t.numpy()
            if lo is None:
                v[...] = src.reshape(v.shape)
            elif v.ndim == 3:
                v[:, lo:lo + src.shape[1]] = src
            else:
                v[lo:lo + src.shape[0]] = src

        put("win", out["win"])
        put("dspark_win", out["dspark_win"])
        put("carry_r2", out["carry_r2"].float())
        put("main_hidden", out["main_hidden"].float())
        for name, k in (("comp_r2", 2), ("idxk_r2", 2), ("comp_r1", 1), ("idxk_r1", 1)):
            t = out[name]
            n_rows = t.shape[1] if t.dim() == 3 else t.shape[0]
            lo = h0 // k
            if not h0 and R:  # an engine output of every row: only rows from R are pushed, all are staged
                lo = 0
            if lo + n_rows > (st.view(s, name).shape[1] if t.dim() == 3 else st.view(s, name).shape[0]):
                raise RuntimeError(f"{name}: rows {lo}+{n_rows} past the staging record")
            put(name, t, lo)
        self.seq += 1
        m = st.view(s, "meta")
        m[:] = 0
        m[META["MAGIC"]], m[META["ROOM"]], m[META["P"]] = MAGIC, int(req.bootstrap_room), P
        m[META["ROWS_FROM"]], m[META["FIRST_TOKEN"]] = R, int(out["first_token"])
        m[META["SEQ"]] = m[META["SEQ_END"]] = self.seq
        with _LOCK:
            PREFILL_RECORD[int(req.bootstrap_room)] = (s, P, R)
        return s

    def extend(self, batch, host_load_failed: bool = False) -> list:
        """One SGLang prefill forward: one engine call a request (in batch order); the first token of each request
        whose prompt this forward finished, else 0 (SGLang keeps no token of a non-final chunk)."""
        if host_load_failed:
            raise RuntimeError("a HiCache load failed: only the CP prefill (PrefillHostCP) recomputes the span")
        from dsv41serve.worker import finish_failed, unserved_reasons

        first = [0] * len(batch.reqs)
        present = {str(r.rid) for r in batch.reqs}
        for key in sorted(self.inflight - present):
            # SGLang keeps a chunked request in every prefill batch until its last chunk: a key that started and is
            # missing now was aborted / retracted; drop its state on every rank (same batches -> same order)
            self.eng.abort(key)
            self.rows_from.pop(key, None)
            self.inflight.discard(key)
        for i, req in enumerate(batch.reqs):
            if req.finished():
                continue
            rid = str(req.rid)
            ids = list(req.origin_input_ids)
            P = len(ids)
            upto = int(getattr(req, "extend_end", 0) or len(req.fill_ids))
            reasons = unserved_reasons(req, batch)
            if reasons:
                finish_failed(req, "the DeepSeek-V4.1 server does not serve " + ", ".join(reasons), 400,
                              "BadRequestError")
                continue
            if rid not in self.rows_from:
                self.rows_from[rid] = self._dest(req)
                self.stats["requests"] += 1
            R = min(self.rows_from[rid], P) & ~1
            t0 = time.time()
            self.wd.start(f"prefill {rid} upto {upto} of {P}", upto)
            out = self.eng.prefill(ids, key=rid, upto=upto, rows_from=R, sampling=sampling_of(req), **self._extra)
            self.wd.stop()
            dt = time.time() - t0
            self.stats["calls"] += 1
            if "partial" in out:
                self.inflight.add(rid)
                if dt < 0.05:
                    self.stats["noop_calls"] += 1
                continue
            self.inflight.discard(rid)
            self.rows_from.pop(rid, None)
            tok = 0
            fake = str(getattr(req, "bootstrap_host", "")) == "2.2.2.2"  # SGLang's warm-up (FAKE_BOOTSTRAP_HOST)
            if self.rank == 0 and fake:
                tok = int(out["first_token"])
            elif self.rank == 0 and DEVICE_PUSH:
                # the device push sends from the engine's hand-off slot (PREFILL_DEVICE below): nothing to stage
                tok = int(out["first_token"])
                self.stats["prefix_hit"] += int(out.get("prefix_hit", 0) or 0)
                self.stats["rows"] += P
                self.stats["s"] += dt
                logger.info("DSv41 prefill: %s P %d rows_from %d hit %s first %d final call %.2fs (device) %s",
                            rid, P, R, out.get("prefix_hit"), tok, dt, self.stats)
            elif self.rank == 0:
                try:
                    s = self._stage(req, out, P, R)
                    tok = int(out["first_token"])
                    self.stats["prefix_hit"] += int(out.get("prefix_hit", 0) or 0)
                    self.stats["rows"] += P
                    self.stats["s"] += dt
                    logger.info("DSv41 prefill: %s P %d rows_from %d hit %s first %d final call %.2fs (record %d) %s",
                                rid, P, R, out.get("prefix_hit"), tok, dt, s, self.stats)
                except Exception:  # noqa: BLE001  (every rank fails the request: tok -1 is broadcast)
                    logger.exception("DSv41 prefill: staging the hand-off of %s failed", rid)
                    record_done(req.bootstrap_room)
                    tok = -1
            tok = int(_bcast_ints([tok], self.group)[0])
            if tok < 0:
                finish_failed(req, "the prefill could not stage its hand-off")
                continue
            if DEVICE_PUSH and fake:
                self.eng.release(rid)  # nothing pushes a warm-up's hand-off: free its device slot
            elif DEVICE_PUSH:
                with _LOCK:
                    PREFILL_DEVICE[int(req.bootstrap_room)] = (rid, P, R, tok)
            first[i] = tok
        return first
