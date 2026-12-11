"""64-rank time breakdown of the dsv41cp prefill (serving build): each program launch through eng.base._run is timed
with a device sync after it (so the time is that program's execution + its launch), plus the host time between
programs (input prep, uploads, sampling) -- per program name, per scenario. The same scenarios also run unprofiled
(async, as serving) for the real wall time.
Scenarios:
  cold:   one cold request of P tokens in 16384-token calls (SGLang chunked prefill), final call included
  replay: forwards F0..F1 of a captured PD call log (calls.jsonl + ids; cached prefixes rebuilt first, not timed)
  torchrun --nproc-per-node 64 tests_cp/prof_prefill.py   (env: PS=131072, DIR=..., F0=, F1=)"""
import collections
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.environ.get("BS_TREE", __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))))
os.environ["DSV41CP_STUB"] = "0"
if os.environ.get("INSPECT_RANK0") == "1" and os.environ.get("RANK") == "0":  # device profile of rank 0's executions
    os.environ.update(NEURON_RT_INSPECT_ENABLE="1", NEURON_RT_INSPECT_DEVICE_PROFILE="1", NEURON_RT_INSPECT_SYSTEM_PROFILE="0",
                      NEURON_RT_INSPECT_OUTPUT_DIR=os.environ.get("INSPECT_DIR") or os.path.join(os.environ["DEVPF"], "runs", "inspect0"))
if os.environ.get("EMUL_PD") == "1":  # the PD prefill's placement: NUMA-node CPU set per rank, 2 torch intra-op threads
    _r = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    os.sched_setaffinity(0, set(list(range(0, 48)) + list(range(96, 144))) if _r < 32 else
                         set(list(range(48, 96)) + list(range(144, 192))))
    import torch as _t
    _t.set_num_threads(2); _t.set_num_interop_threads(2)  # noqa: E702
from dsv41pf.dist import Dist  # noqa: E402

D = Dist()
torch = D.torch
try:
    import numpy as np
    from transformers import AutoTokenizer

    from dsv41cp import layout as L
    from dsv41cp.engine import PrefillEngineCP

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"])
    base = tok.encode(open(os.path.join(os.environ["DSV41_TESTDATA"], "long.txt")).read(), add_special_tokens=False)
    if os.environ.get("PROF_TAIL_N"):  # TIMING ONLY: a different tail step size (new tail program shapes)
        import dsv41cp.tail as _T
        L.TAIL_N = _T.TAIL_N = int(os.environ["PROF_TAIL_N"])
    eng = PrefillEngineCP(dist=D, n_layers=40, log=D.log)
    eng.build_stores(1 << 22)
    G, b = L.GRANULE, eng.base
    orig_run = b._run
    PROF = {"on": False, "t": collections.defaultdict(float), "n": collections.Counter(), "last_end": None,
            "host": 0.0}

    def prof_run(name, fn, *args):
        if not PROF["on"]:
            return orig_run(name, fn, *args)
        t0 = time.time()
        if PROF["last_end"] is not None:
            PROF["host"] += t0 - PROF["last_end"]
        out = orig_run(name, fn, *args)
        b._sync(out)
        t1 = time.time()
        parts = name.split("_")
        if name.startswith("tail_cp") and "_L" in name:
            key = "_".join(parts[:2]) + "(per layer)"
        elif name.startswith(("cp_kvsrc", "cp_gatB", "cp_grpS")):
            key = "_".join(["cp", "".join(ch for ch in parts[1] if not ch.isdigit())] + parts[2:3])
        else:
            key = name
        PROF["t"][key] += t1 - t0
        PROF["n"][key] += 1
        PROF["last_end"] = t1
        return out
    b._run = prof_run

    def report(tag, wall, ntok):
        tot = sum(PROF["t"].values())
        D.log(f"PROF {tag}: profiled {tot + PROF['host']:.3f} s = programs {tot:.3f} + host gaps {PROF['host']:.3f}; "
              f"async wall {wall:.3f} s; {ntok} tokens -> {ntok / wall:.0f} tok/s async")
        for k, v in sorted(PROF["t"].items(), key=lambda kv: -kv[1]):
            D.log(f"PROF {tag}:   {k:34s} {v:8.3f} s  x{PROF['n'][k]:4d}  ({1000 * v / PROF['n'][k]:7.1f} ms each, "
                  f"{100 * v / max(tot, 1e-9):4.1f}%)")

    def reset():
        PROF.update(t=collections.defaultdict(float), n=collections.Counter(), last_end=None, host=0.0)

    def cold(P, key, pages):
        ids = (base * (P // len(base) + 1))[:P]
        S = 0
        while S < P:
            n = min(16384, P - S)
            o = eng.prefill_step(ids[S:S + n], None, pages, S, S + n >= P, key=key, ids_full=ids[:S + n])
            S += n
        eng.release(key)
        return o

    # host sections (wall time inside each, rank 0's view; programs are synced in PROF mode so these are pure host)
    import dsv41cp.step as STP_
    import dsv41cp.tail as T_
    import dsv41pf.engine as PFE
    HOST = collections.defaultdict(float)

    def wrap(obj, attr, key):
        f = getattr(obj, attr)

        def g(*a, **k):
            if not PROF["on"]:
                return f(*a, **k)
            t0 = time.time()
            r = f(*a, **k)
            HOST[key] += time.time() - t0
            return r
        setattr(obj, attr, g)
    wrap(STP_, "encoder_inputs", "encoder_inputs (st build)")
    wrap(T_, "tail_inputs", "tail_inputs (st build)")
    wrap(b.tables, "embed_rows", "embed_rows")
    wrap(b.tables, "engram_hashes", "engram_hashes")
    wrap(b.tables, "engram_rows", "engram_rows")
    if b.head is not None:
        wrap(b.head, "logits", "head (fp32, rank 0)")
    wrap(PFE, "_sample", "sample (rank 0)")
    wrap(eng, "_carry", "carry_r2 (gloo bcast)")
    free = list(range(1, eng.pages))
    for case in os.environ.get("CASES", "104960:106760,104960:104961").split(","):
        S0, P = (int(x) for x in case.split(":"))
        ids = (base * (P // len(base) + 1))[:P]
        pages = np.asarray(free[:-(-P // G)], np.int32)
        for s_ in range(0, S0, 16384):
            n = min(16384, S0 - s_)
            eng.prefill_step(ids[s_:s_ + n], None, pages, s_, False, key="fp", ids_full=ids[:s_ + n])
        eng.abort("fp")
        walls = []
        for rep in range(5):
            if os.environ.get("HINT", "0") == "1" and hasattr(eng, "prefetch_hint"):  # next rep's host rows, prepared in this call
                eng.prefetch_hint(f"f{rep + 1}", ids[:P], S0, P, True)
            b._sync(next(iter(eng.stores.values()))); t0 = time.time()  # noqa: E702
            o = eng.prefill_step(ids[S0:P], None, pages, S0, True, key=f"f{rep}", ids_full=ids[:P]); eng.release(f"f{rep}")  # noqa: E702
            b._sync(next(iter(eng.stores.values()))); walls.append(time.time() - t0)  # noqa: E702
            if eng.rank == 0 and "logits" in o:  # hinted reps (HINT=1: reps >= 1) must equal the unhinted rep 0 bitwise
                if rep == 0:
                    lg0, mh0 = o["logits"].clone(), o["main_hidden"].clone()
                else:
                    D.log(f"HINT_CMP P={P} rep {rep} hinted={os.environ.get('HINT', '0')} cache_left={len(getattr(eng, '_eg_cache', {}))} "
                          f"logits_equal={bool(torch.equal(o['logits'], lg0))} hidden_equal={bool(torch.equal(o['main_hidden'], mh0))}")
        if os.environ.get("PROF_NRT_DIR"):  # in-process device profile (libnrt inspect C API, model mode) of ONE async final
            from dsv41cp import nrt_prof
            d_ = os.path.join(os.environ["PROF_NRT_DIR"], f"P{P}", f"rank{eng.rank:02d}")
            on_ = eng.rank in {int(r) for r in os.environ.get("PROF_NRT_RANKS", "0").split(",")}
            b._sync(next(iter(eng.stores.values())))
            if on_:
                os.makedirs(d_, exist_ok=True)
                try:
                    nrt_prof.begin(d_)
                except RuntimeError as e_:  # NRT_RESOURCE: no HBM for the profile buffers (one session a process)
                    D.log(f"PROF_NRT begin failed: {e_}"); on_ = False  # noqa: E702
            o = eng.prefill_step(ids[S0:P], None, pages, S0, True, key="fnrt", ids_full=ids[:P]); eng.release("fnrt")  # noqa: E702
            b._sync(next(iter(eng.stores.values())))
            if on_:
                nrt_prof.stop(); D.log(f"PROF_NRT rank {eng.rank} P {P} -> {d_}: {len(os.listdir(d_))} files")  # noqa: E702
            D.barrier()
        WB, NPI = [], [0]
        if os.environ.get("WBLOG", "0") == "1":  # mutation copy-backs the NEFF did not do in place (torch-neuronx executor)
            from torch_neuronx.neuron_dynamo_backend import executor as _EX
            _wb0 = _EX.Executor._writeback_shadowed_aliases

            def _wb(self_, inputs, tensors, _wb0=_wb0):
                for oi, ci in self_.copy_back_map.items():
                    o_, r_ = inputs[ci], tensors[oi]
                    if not (r_.device == o_.device and r_.data_ptr() == o_.data_ptr() and r_.shape == o_.shape):
                        WB.append(("copyback", tuple(o_.shape), str(o_.dtype), o_.numel() * o_.element_size()))
                return _wb0(self_, inputs, tensors)
            _EX.Executor._writeback_shadowed_aliases = _wb
            _pi0 = _EX.Executor._prepare_inputs

            def _pi(self_, inputs, device_id, _pi0=_pi0):
                inputs = list(inputs)
                NPI[0] += 1
                for i_, t_ in enumerate(inputs):
                    if not isinstance(t_, torch.Tensor):
                        WB.append(("scalar", i_, type(t_).__name__, 0))
                    elif t_.device.type == "cpu":
                        WB.append(("cpu", tuple(t_.shape), str(t_.dtype), t_.numel() * t_.element_size()))
                    elif not t_.is_contiguous():
                        WB.append(("noncontig", tuple(t_.shape), str(t_.dtype), t_.numel() * t_.element_size()))
                    elif t_.dtype == torch.float64:
                        WB.append(("f64", tuple(t_.shape), str(t_.dtype), t_.numel() * t_.element_size()))
                if self_.wlo_transforms:
                    WB.append(("wlo", len(self_.wlo_transforms), "", 0))
                return _pi0(self_, inputs, device_id)
            _EX.Executor._prepare_inputs = _pi
        if os.environ.get("LAUNCHT", "0") == "1":  # host launch timeline of ONE async final (no syncs, no profiler)
            TL, run0 = [], b._run

            def run_t(name, fn, *a):
                t_ = time.perf_counter(); r_ = run0(name, fn, *a); TL.append((name, t_, time.perf_counter()))  # noqa: E702
                return r_
            HT = []
            for o_, at_ in ((STP_, "encoder_inputs"), (T_, "tail_inputs"), (b.tables, "engram_rows"), (b.tables, "embed_rows"),
                            (b.tables, "engram_hashes"), (eng, "_carry")):
                f_ = getattr(o_, at_)

                def g_(*a, f_=f_, at_=at_, **k):
                    t_ = time.perf_counter(); r_ = f_(*a, **k); HT.append((at_, t_, time.perf_counter()))  # noqa: E702
                    return r_
                setattr(o_, at_, g_)
            b._run = run_t
            for rep in range(3):
                TL.clear(); HT.clear()
                if os.environ.get("HINT", "0") == "1" and hasattr(eng, "prefetch_hint"):
                    eng.prefetch_hint(f"lt{rep + 1}", ids[:P], S0, P, True)
                b._sync(next(iter(eng.stores.values()))); tz = time.perf_counter()  # noqa: E702
                o = eng.prefill_step(ids[S0:P], None, pages, S0, True, key=f"lt{rep}", ids_full=ids[:P]); eng.release(f"lt{rep}")  # noqa: E702
                tr = time.perf_counter()
                if eng.rank == 0:
                    D.log(f"WBLOG_N P={P} rep {rep}: prepare_inputs calls {NPI[0]} {_EX.Executor.__module__ if os.environ.get('WBLOG') == '1' else ''}"); NPI[0] = 0  # noqa: E702
                if WB and eng.rank == 0:
                    D.log(f"WBLOG P={P} rep {rep}: {len(WB)} copy-backs, {sum(w[3] for w in WB) / 1e6:.1f} MB: " + "; ".join(f"{w[0]} {w[1]} {w[2]} {w[3] / 1e6:.1f}MB" for w in WB[:60]))
                WB.clear()
                b._sync(next(iter(eng.stores.values()))); te = time.perf_counter()  # noqa: E702
                if eng.rank in (0, 63):
                    ev = sorted([("RUN " + n_, a_, z_) for n_, a_, z_ in TL] + [("HOST " + n_, a_, z_) for n_, a_, z_ in HT],
                                key=lambda x: x[1])
                    D.log(f"LAUNCHT P={P} rep {rep} rank {eng.rank}: call returned {1e3 * (tr - tz):.1f} ms, device done {1e3 * (te - tz):.1f} ms; "
                          f"run sum {1e3 * sum(z_ - a_ for _, a_, z_ in TL):.1f} ms ({len(TL)} launches), host sum {1e3 * sum(z_ - a_ for _, a_, z_ in HT):.1f} ms")
                    D.log(f"LAUNCHT_EV P={P} rep {rep} rank {eng.rank} " + " | ".join(f"{n_} {1e3 * (a_ - tz):.1f}+{1e3 * (z_ - a_):.1f}" for n_, a_, z_ in ev))
            b._run = run0
            for o_, at_ in ((STP_, "encoder_inputs"), (T_, "tail_inputs"), (b.tables, "engram_rows"), (b.tables, "embed_rows"),
                            (b.tables, "engram_hashes"), (eng, "_carry")):
                setattr(o_, at_, getattr(o_, at_).__kwdefaults__["f_"])
            D.barrier()
        reset(); HOST.clear(); PROF["on"] = True
        t0 = time.time()
        o = eng.prefill_step(ids[S0:P], None, pages, S0, True, key="fprof", ids_full=ids[:P]); eng.release("fprof")  # noqa: E702
        tw = time.time() - t0
        PROF["on"] = False
        nl = sum(PROF["n"].values())
        report(f"final S={S0} P={P} new={P - S0} chunks={o['timing']['chunks']} (async walls {[round(w, 3) for w in walls]}; "
               f"profiled-call wall {tw:.3f}; {nl} program launches)", min(walls[1:]), P - S0)
        D.log(f"PROF final new={P - S0}: host sections (s): " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(HOST.items(), key=lambda kv: -kv[1]))
              + f"; sum {sum(HOST.values()):.4f}")
    NLOOP = int(os.environ.get("LOOP", "0"))  # back-to-back finals for the hardware-counter sampler (tools/hw_sample.sh)
    if NLOOP:
        D.barrier()
        D.log(f"LOOP_START {time.time():.3f}")
        for i in range(NLOOP):
            eng.prefill_step(ids[S0:P], None, pages, S0, True, key=f"l{i}", ids_full=ids[:P]); eng.release(f"l{i}")  # noqa: E702
        b._sync(next(iter(eng.stores.values())))
        D.log(f"LOOP_END {time.time():.3f} ({NLOOP} finals)")
        time.sleep(15)
        D.log(f"IDLE_END {time.time():.3f}")
    eng.base._sync(next(iter(eng.stores.values()))); D.barrier()
    D.log("PROF_DONE")
except Exception:
    traceback.print_exc(); sys.stdout.flush(); os._exit(1)
if os.environ.get("INSPECT_RANK0") == "1":  # let rank 0's runtime close normally so the inspect profiles are flushed
    sys.stdout.flush()
    if os.environ.get("RANK") == "0":
        time.sleep(int(os.environ.get("INSPECT_FLUSH_WAIT", "5")))
        sys.exit(0)
    time.sleep(int(os.environ.get("INSPECT_PEER_WAIT", "120")))  # peers stay up while rank 0 tears down
os._exit(0)
