"""pf_timers.py: per-call host section timers for the dsv41cp prefill engine (cp_split8 and cp_split9 trees), timer-only,
no engine edits. install(eng) wraps (on the instance / module attributes the engine looks up at call time):
  eng.prefill_step (the whole call), eng.base._run (each program launch, by name), dsv41cp.step.encoder_inputs,
  dsv41cp.tail.tail_inputs, base.tables.{embed_rows, engram_hashes, engram_rows}, eng._carry, and when present
  (cp_split9+): eng._work_hints, eng._host_rows, eng._ids_win (the eg_cache compare's copy), eng._tail_st,
  dsv41cp.kv8.{add_counter, final_check}, eng.small_regions.
Per call, ranks in PF_TIMERS_RANKS (default "0,63") append one JSON line to PF_TIMERS_OUT (default
/tmp/pf_timers_r<rank>.jsonl): {t, P, S, n, last, call_ms, launch_ms (sum of _run), n_launch, sec: {name: [count, ms]},
runs: [[name, start_ms, dur_ms], ...] (only with PF_TIMERS_RUNS=1), gap_end_ms (call end - last _run end)}.
Usage (serving): after the engine is built, `import pf_timers; pf_timers.install(eng)` when DSV41_PF_TIMERS=1."""
import json
import os
import time

_P = time.perf_counter


def install(eng):
    ranks = {int(r) for r in os.environ.get("PF_TIMERS_RANKS", "0,63").split(",") if r}
    rank = int(getattr(eng, "rank", 0))
    if rank not in ranks or getattr(eng, "_pf_timers", False):
        return False
    eng._pf_timers = True
    out = os.environ.get("PF_TIMERS_OUT", f"/tmp/pf_timers_r{rank}.jsonl")
    want_runs = os.environ.get("PF_TIMERS_RUNS", "0") == "1"
    cur = {"on": False}

    def rec(name, t0, t1):
        if cur["on"]:
            s = cur["sec"].setdefault(name, [0, 0.0])
            s[0] += 1
            s[1] += 1e3 * (t1 - t0)

    def wrap_attr(obj, attr, label):
        f = getattr(obj, attr, None)
        if f is None or getattr(f, "_pf_wrapped", False):
            return

        def g(*a, _f=f, **k):
            t0 = _P()
            try:
                return _f(*a, **k)
            finally:
                rec(label, t0, _P())
        g._pf_wrapped = True
        setattr(obj, attr, g)

    b = eng.base
    run0 = b._run

    def run_t(name, fn, *a):
        t0 = _P()
        try:
            return run0(name, fn, *a)
        finally:
            t1 = _P()
            if cur["on"]:
                cur["launch"] += 1e3 * (t1 - t0)
                cur["n"] += 1
                cur["last_run_end"] = t1
                if want_runs:
                    cur["runs"].append([name, round(1e3 * (t0 - cur["t0"]), 2), round(1e3 * (t1 - t0), 2)])
    b._run = run_t
    from dsv41cp import step as STP
    from dsv41cp import tail as T
    wrap_attr(STP, "encoder_inputs", "encoder_inputs")
    wrap_attr(T, "tail_inputs", "tail_inputs")
    for a_ in ("embed_rows", "engram_hashes", "engram_rows"):
        wrap_attr(b.tables, a_, a_)
    for a_ in ("_carry", "_work_hints", "_host_rows", "_ids_win", "_tail_st", "small_regions"):
        wrap_attr(eng, a_, a_)
    try:
        from dsv41cp import kv8
        wrap_attr(kv8, "add_counter", "kv8.add_counter")
        wrap_attr(kv8, "final_check", "kv8.final_check")
    except ImportError:
        pass
    step0 = eng.prefill_step

    def step_t(ids_chunk, positions, block_table, prefix_len, is_last, *a, **k):
        cur.update(on=True, sec={}, launch=0.0, n=0, runs=[], t0=_P(), last_run_end=None)
        try:
            return step0(ids_chunk, positions, block_table, prefix_len, is_last, *a, **k)
        finally:
            t1 = _P()
            cur["on"] = False
            try:
                n = len(ids_chunk)
                line = {"t": round(time.time(), 3), "P": int(prefix_len) + n, "S": int(prefix_len), "n": n,
                        "last": bool(is_last), "call_ms": round(1e3 * (t1 - cur["t0"]), 2),
                        "launch_ms": round(cur["launch"], 2), "n_launch": cur["n"],
                        "gap_end_ms": round(1e3 * (t1 - cur["last_run_end"]), 2) if cur["last_run_end"] else None,
                        "sec": {k_: [v[0], round(v[1], 2)] for k_, v in cur["sec"].items()}}
                if want_runs:
                    line["runs"] = cur["runs"]
                with open(out, "a") as fh:
                    fh.write(json.dumps(line) + "\n")
            except Exception:  # noqa: BLE001  (timers never fail a call)
                pass
    eng.prefill_step = step_t
    return True
