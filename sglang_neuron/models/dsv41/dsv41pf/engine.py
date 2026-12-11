"""PrefillEngine: DeepSeek-V4.1-Flash prefill on one trn2.48xlarge (64 ranks) or, for checks, world 1 on the host.

prefill(ids) -> the handoff (host torch tensors, on rank 0):
  win [40, 136, 512] bf16, comp_r2 [3, P//2, 512], comp_r1 [P, 512], idxk_r2 [3, P//2, 128], idxk_r1 [P, 128],
  carry_r2 [3, 1, 1024] fp32, dspark_win [3, 136, 512], main_hidden [3, 5120] fp32, first_token int (+ logits).
  prefill(ids, session=key, rows_from=N): comp_r1 / idxk_r1 hold positions [N, P) only, comp_r2 / idxk_r2 groups
  [N // 2, P // 2) (out["rows_from"] = N, clamped to [0, P]); everything else whole.

Encoder (L0..19 + L20's compressor / index keys) over all prompt tokens in chunks (host.plan_chunks); decoder L20..39
+ DSpark window seeding over the last 128 positions only (decoder SWA bounded replay: the tail's window starts at
P - 128)."""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from dsv41pf import layer as LY
from dsv41pf import layout as LO
from dsv41pf import ops
from dsv41pf import paths as _paths
from dsv41pf import programs as PG
from dsv41pf.host import BUCKETS, TAIL, Head, HostTables, load_cfg, plan_chunks
from dsv41pf.weights import E_LOCAL, Ckpt, layer_weights, mtp_weights

MAXP = int(os.environ.get("DSV41PF_MAXP", "262144"))
W136 = 136
ENC_GROUPS = ((2, 8), (8, 14), (14, 20))
TAIL_GROUPS = ((20, 24), (24, 28), (28, 32), (32, 36), (36, 40))


def _unique_code(fn, name):
    """fn behind a wrapper with its own code object: dynamo caches compiled graphs per code object and the programs
    compile with tensor-only guards, so two programs from one lambda (e.g. the a2a and "ag" MoE variants, which differ
    only by a module global) would otherwise share (and swap) graphs."""
    def program(*a):
        return fn(*a)

    program.__code__ = program.__code__.replace(co_name="pf_" + "".join(c if c.isalnum() else "_" for c in name))
    return program


def _rows(tab, pos):
    return tab[0][pos].contiguous(), tab[1][pos].contiguous()


class PrefillEngine:
    def __init__(self, mode="cpu1", n_layers=40, dist=None, kern=None, log=print, maxp=MAXP, tail_buckets=None):
        self.mode, self.nL, self.D, self.log = mode, n_layers, dist, log
        self.cfg = load_cfg()
        self.ck = Ckpt()
        self.rank = 0 if dist is None else dist.rank
        self.world = 1 if dist is None else dist.world
        self.cp, self.tp = (1, 1) if self.world == 1 else (LO.CP, LO.TP)
        self.t = self.rank % self.tp
        self.dev = torch.device("cpu") if dist is None else dist.dev
        self.comm = LY.Comm() if dist is None else _make_comm(dist, self.world)
        self.kern = kern or LY.Kern()
        self.maxp = maxp
        # decoder tail rows: 128 = decoder SWA bounded replay (upstream SGLang); >= 2688 makes the handoff exact
        # (the dependency cone of positions P-128.. through L20..39 windows starts after the tail's window floor)
        self.tail_len = int(os.environ.get("DSV41PF_TAIL", "2688"))  # exact handoff by default
        assert self.tail_len % 64 == 0 and self.tail_len >= 128
        self.tail_buckets = tail_buckets or sorted({16384 << i for i in range(6) if (16384 << i) < maxp} | {maxp})
        self.tables = HostTables(self.ck, self.cfg)
        self.rope = ops.rope_tables(self.cfg, maxp + 256)
        t0 = time.time()
        lazy = mode == "cpu1"
        # routed-expert layout: EP64 (rank r: experts [6r, 6r+6), whole) or EP16 x TP4-on-I (chip c: experts
        # [24c, 24c+24), its rank t: the intermediate slice [576t, 576t+576) of each; a hot expert's rows are shared
        # by the chip's 4 ranks; the world reduce-scatter already sums the slices' partials)
        self.ep = int(os.environ.get("DSV41PF_EP", "64")) if self.world > 1 else 64
        assert self.ep in (64, 16)
        self.W = []
        for L in range(n_layers):
            if lazy:
                W = layer_weights(self.ck, L, self.rank, self.cfg, tp=self.tp, lazy_experts=True)
            else:
                W = self._cached(f"L{L}", lambda L=L: layer_weights(self.ck, L, self.rank, self.cfg, tp=self.tp))
                if self.ep == 16:
                    W = dict(W, **self._cached(f"L{L}_ep16moe", lambda L=L: self._ep16_moe(L)))
            self.W.append(self._dev(W))
        # replicated hot experts (DSV41PF_MOE_HOT = k per layer, the most-routed ones of hot_experts.json)
        self.hot_k = int(os.environ.get("DSV41PF_MOE_HOT", "0")) if mode != "cpu1" else 0
        if self.hot_k:
            import json

            from dsv41pf.weights import hot_expert_weights

            tab = json.load(open(os.environ.get("DSV41PF_HOT_FILE", os.path.join(os.path.dirname(__file__),
                                                                                  "hot_experts.json"))))
            for L in range(n_layers):
                ids = [int(e) for e in tab[str(L)][:self.hot_k]]
                Wh = self._cached(f"hot{L}_" + "-".join(map(str, ids)),
                                  lambda L=L, ids=ids: hot_expert_weights(self.ck, L, ids, self.rank, tp=self.tp))
                self.W[L].update(self._dev(Wh))
            self.log(f"hot experts k={self.hot_k}; {self.hot_k * n_layers * 3 * 5120 * 576 * 2 / 2**30:.2f} GiB a rank")
        self.Wm = None
        if n_layers == 40:
            self.Wm = self._dev(self._cached("mtp", lambda: mtp_weights(self.ck, self.rank, tp=self.tp)) if not lazy
                                else mtp_weights(self.ck, self.rank, tp=self.tp))
        self.head = Head(self.ck) if self.rank == 0 else None
        self.log(f"weights ready in {time.time() - t0:.0f}s; {self.hbm()}")
        C2, C1 = maxp // 2, maxp
        z = lambda r, w: torch.zeros(r, w, dtype=torch.bfloat16, device=self.dev)  # noqa: E731
        ns = sum(1 for L in (2, 8, 14) if L < n_layers)
        self.comp2 = [z(C2, 512) for _ in range(ns)]
        self.idxk2 = [z(C2, 128) for _ in range(ns)]
        self.comp1, self.idxk1 = (z(C1, 512), z(C1, 128)) if n_layers > 20 else (None, None)
        self.compiled = {}
        if self.rank == 0 and dist is not None and os.environ.get("DSV41PF_LOG_RECOMPILES", "1") == "1":
            torch._logging.set_logs(recompiles=True)  # why a cached program recompiled (guard misses)
        from dsv41pf.prefix_cache import PrefixCache

        self.pc = PrefixCache(self)
        self.prof = None  # DSV41PF_TIMING=1: per-program device time (a sync after each program)

    def _ep16_moe(self, L):
        """EP16 x TP4 routed experts of this rank from its chip's 4 EP64 weight-cache files (ranks 4c..4c+3)."""
        root = _paths.env_path("DSV41PF_WCACHE")
        c, t = self.rank // self.tp, self.rank % self.tp
        I = 2304
        iq = I // self.tp
        sl = slice(t * iq, (t + 1) * iq)
        gu, gus, dn, dns = [], [], [], []
        for r in range(c * self.tp, (c + 1) * self.tp):
            fn = os.path.join(root, f"tp{self.tp}", f"r{r:02d}", f"L{L}.pt")
            if not os.path.exists(fn):  # build the EP64 file of that rank first
                torch.save(layer_weights(self.ck, L, r, self.cfg, tp=self.tp), fn)
            W = torch.load(fn, mmap=True)
            gu.append(W["moe_gu"][..., sl])  # [6, 5120, 2, 576]
            gus.append(W["moe_gu_s"].view(-1, 1, 2, I)[..., sl].reshape(-1, 1, 2 * iq))
            dn.append(W["moe_dn"][:, sl])  # [6, 576, 5120]
            dns.append(W["moe_dn_s"])
        return {"moe_gu": torch.cat(gu).contiguous(), "moe_gu_s": torch.cat(gus).contiguous(),
                "moe_dn": torch.cat(dn).contiguous(), "moe_dn_s": torch.cat(dns).contiguous()}

    def hbm(self):
        try:
            st = torch.neuron.memory_stats()
            return (f"HBM allocated {st.get('allocated_bytes.all.current', 0) / 2**30:.2f} GiB, peak "
                    f"{st.get('allocated_bytes.all.peak', 0) / 2**30:.2f} GiB")
        except Exception as err:  # noqa: BLE001
            return f"HBM stats n/a ({type(err).__name__})"

    def _cached(self, name, build):
        """Per-rank prepared host weights, cached on local NVMe (DSV41PF_WCACHE; the FP4 -> row-FP8 and FP8 -> bf16
        conversions run once)."""
        root = _paths.env_path("DSV41PF_WCACHE")
        fn = os.path.join(root, f"tp{self.tp}", f"r{self.rank:02d}", name + ".pt")
        if os.path.exists(fn):
            return torch.load(fn, mmap=True)
        W = build()
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        torch.save(W, fn + ".tmp")
        os.replace(fn + ".tmp", fn)
        return W

    def _dev(self, W):
        if self.dev.type == "cpu":
            return W
        return {k: (v.to(self.dev) if isinstance(v, torch.Tensor) else v) for k, v in W.items()}

    # ---- host inputs ---------------------------------------------------------------------------------------------
    def layout(self, n, tail=False):
        if self.world == 1:
            return LO.StepLayout(n, n, 1, 1)
        return LO.StepLayout(n, LO.tail_block(n) if tail else 32)

    def step_inputs(self, lay, S, P, *, tail=False, end=None, snap=None):
        """This rank's st dict for a step of lay.n rows at positions [S, S + n); real rows < P."""
        r = self.rank
        c = r // self.tp
        pos = S + lay.res_off[r]
        posQ = S + lay.cp_off[c]
        st = {}
        st["cos_b"], st["sin_b"] = _rows(self.rope["base"], pos)
        st["cos_c"], st["sin_c"] = _rows(self.rope["comp"], pos)
        st["cosQ_b"], st["sinQ_b"] = _rows(self.rope["base"], posQ)
        st["cosQ_c"], st["sinQ_c"] = _rows(self.rope["comp"], posQ)
        st["real"] = (pos < P).float()
        # a2a MoE per layer: max pair load, its excess over C, rows received by this rank's experts
        st["moe_ovf"] = torch.tensor([[0, -(1 << 20), 0]] * 40, dtype=torch.int32)
        if LY.MOE_STATS:
            st["moe_hot"] = torch.zeros(40, 16, dtype=torch.int32)
        st["ident"] = torch.arange(max(lay.n, 256), dtype=torch.int64)  # ops.barrier gathers
        st["expert0"] = torch.tensor([r * E_LOCAL if self.ep == 64 else (r // self.tp) * E_LOCAL * self.tp])
        st["cp_row0"] = torch.tensor([c * self.tp * lay.R])
        st["win_rows"] = lay.window_rows(r, prior=(S > 0 and not tail))
        if PG.DEBUG:
            off = torch.tensor([min(max(P - 1 - S, 0), lay.n - 1)])  # the last real row (clamped: earlier chunks)
            g = lay.row_of_off[off]
            mine = (g // lay.R) == r
            st["dbg_take"] = torch.where(mine, g % lay.R, torch.zeros_like(g))
            st["dbg_own"] = mine.float()
        if tail:
            st["qbound1"] = pos.to(torch.int32)
            want = (torch.arange(P - LO.WIN, P) - S).clamp(min=0)  # the handoff's last 128 positions (T0 = S)
            st["tail_rows"] = (LO.WIN + lay.row_of_off[want]).to(torch.int64)
        else:
            st["cosG"], st["sinG"] = _rows(self.rope["comp"], pos[0::2])
            st["qbound2"] = ((pos + 1) // 2 - 1).to(torch.int32)
            st["slots2"] = (S + lay.world_off[0::2]) // 2
            st["slots1"] = S + lay.world_off
            st["kvalid2"] = torch.tensor([(S + lay.n) // 2], dtype=torch.int32)
            e = min(S + lay.n, P) if end is None else end
            # window rows of the last 128 real positions, then of the 128 positions before the prefix-cache snapshot
            # boundary `snap` (a multiple of 2048 inside this chunk; else unused)
            sb = e if snap is None or not (S < snap <= S + lay.n) else snap
            want = torch.cat([torch.arange(e - LO.WIN, e), torch.arange(sb - LO.WIN, sb)]) - S  # may be < 0
            st["tail_rows"] = torch.where(want >= 0, LO.WIN + lay.row_of_off[want.clamp(min=0, max=lay.n - 1)],
                                          (want + LO.WIN).clamp(min=0)).to(torch.int64)
        return st

    def _owner(self, lay, offs):
        """(take [k] i64, own [k] fp32) of chunk offsets for this rank (one-hot world gathers)."""
        g = lay.row_of_off[offs]
        owner, local = g // lay.R, g % lay.R
        mine = owner == self.rank
        return torch.where(mine, local, torch.zeros_like(local)), mine.float()

    def _up(self, st):
        if self.dev.type == "cpu":
            return st
        return {k: v.to(self.dev) for k, v in st.items()}

    def _run(self, name, fn, *args):
        """Run program `name` (eager on the host). On the device the first call compiles: ranks 0..tp-1 (one per TP
        variant of the graph) compile-only into the shared NEFF cache, every rank waits, then all ranks trace and
        load the cached NEFFs (no 64-way neuronx-cc) and run together (collectives)."""
        if self.dev.type == "cpu":
            return fn(*args)
        if LY.MOE_MODE != "ag":
            name += "_" + LY.MOE_MODE
        if self.ep != 64:
            name += f"_ep{self.ep}"
        f = self.compiled.get(name); _trace(self.rank, name)
        if f is None:
            fn = _unique_code(fn, name)
            from sglang_neuron.backend import stack
            from torch_neuronx.compiler import compile_only

            t0 = time.time()
            failed = torch.zeros(1)
            if self.rank < self.tp and os.environ.get("DSV41PF_DEDUP_COMPILE", "1") == "1":
                try:
                    once = torch.compile(fn, backend=lambda gm, ex: torch._dynamo.lookup_backend(
                        stack.compile_backend_name())(gm, ex), fullgraph=True, dynamic=False,
                        options={"guard_filter_fn": torch.compiler.keep_tensor_guards_unsafe})
                    with compile_only(), self.D.scope():
                        once(*args)
                except Exception:
                    import traceback

                    traceback.print_exc()
                    failed += 1
            self.D.dist.all_reduce(failed)
            if int(failed):
                raise RuntimeError(f"{name}: compile failed on a rank")
            f = self.compiled[name] = self.D.compile(fn, tensor_guards_only=True)
            with self.D.scope():
                out = f(*args)
            self._sync(out)
            self.D.barrier()
            self.log(f"compiled+ran {name} in {time.time() - t0:.0f}s")
            return out
        # inside the compile scope: a dynamo recompile of a cached program (a guard miss) must also get the engine's
        # compiler args (outside it neuronx-cc runs without the FP8 option and fails: F8E4M3FN not supported)
        if self.prof is None:
            with self.D.scope():
                return _maybe_sync(self, f(*args))
        t0 = time.perf_counter()
        with self.D.scope():
            out = f(*args)
        self._sync(out)
        k = name.rstrip("0123456789_")
        self.prof[k] = self.prof.get(k, 0.0) + time.perf_counter() - t0
        return out

    # ---- the prefill -----------------------------------------------------------------------------------------------
    def prefill(self, ids, debug=False, session=None, rows_from=0, max_chunks=None, key=None, upto=None, sampling=None,
                host_out=True):
        """The prefill; key / upto: per-request chunk calls (_stop_at); host_out=False: no host big cache regions."""
        self._ovf, self._hot, self._stop, self._host_out = [], [], _stop_at(self, ids, session, max_chunks, key, upto), host_out
        out = _post(self, self._prefill(ids, debug, session if key is None else key, rows_from), sampling) if self._stop != -1 else self._noop
        if self._hot and self.rank == 0:  # per layer: [[8 expert ids, 8 counts] for each chunk / tail]
            hot = {}
            for L0, role0, t in self._hot:
                for r, row in enumerate(t.cpu().tolist()):
                    if any(row):
                        hot.setdefault(L0 + r - role0, []).append(row)
            out["timing"]["moe_hot"] = hot
        return out

    def _prefill(self, ids, debug=False, session=None, rows_from=0):
        """ids: the prompt. session: a key of the cross-request prefix cache (e.g. an AgentX session id): the
        longest cached prefix (a multiple of 2048, at most P - tail) is reused and only the rest is prefilled; the
        state up to the last 2048 boundary <= P is saved for the session's next turn."""
        ids = np.asarray(ids, dtype=np.int64)
        P = len(ids)
        self.prof = {} if os.environ.get("DSV41PF_TIMING") == "1" else None
        t_host = 0.0
        assert 0 < P <= self.maxp
        cfg, comm, kern, t = self.cfg, self.comm, self.kern, self.t
        nL = self.nL
        t_pc = time.perf_counter()
        start, priors = (0, [None] * 20) if session is None else self.pc.lookup(session, ids, P, self.tail_len)
        # snapshot boundary: the next turn (P2 >= P) must be able to start there and still run its decoder tail on
        # rows it computes (start <= P2 - tail), so keep the last tail_len positions out of the snapshot
        Lb = (max(0, P - self.tail_len) // 2048) * 2048 if self._stop is None else self._stop
        chunks = [c for c in plan_chunks(P, self.tail_len, start) if self._stop is None or c[0] < self._stop]
        t_pc = time.perf_counter() - t_pc
        hid = []
        T = {"chunks": []}
        t_all = time.time()
        for ci, (S, n) in enumerate(chunks):
            tc = time.time()
            last = ci == len(chunks) - 1 and self._stop is None
            lay = self.layout(n)
            st_h = self.step_inputs(lay, S, P, snap=Lb if session is not None else None)
            pos = (S + lay.res_off[self.rank]).numpy()
            real = pos < P
            th0 = time.perf_counter()
            tok = np.where(real, ids[np.minimum(pos, P - 1)], 0)
            h0 = self.tables.embed_rows(tok)
            hr = self.tables.engram_hashes(ids, np.minimum(pos, P - 1))  # this rank's rows only
            emb = {li: self.tables.engram_rows(li, hr[:, li]) for li in range(2)}
            st = self._up(st_h)
            self._ovf.append(st["moe_ovf"])
            t_host += time.perf_counter() - th0
            dv = lambda x: x if self.dev.type == "cpu" else x.to(self.dev)  # noqa: E731
            if priors[0] is None:
                zp = torch.zeros(LO.WIN, 512, dtype=torch.bfloat16, device=self.dev)
                priors = [zp] + [torch.zeros_like(zp) for _ in range(19)]  # distinct (aliased inputs: guard miss)
            self._hot_slot(st, 0, 0)
            h, pre, tails = self._run(f"pre{n}", lambda Ws, *a: PG.enc_pre(Ws, cfg, comm, kern, t, *a),
                                      self.W[:2], dv(h0), dv(emb[0]), st, priors[0], priors[1])
            if PG.DEBUG:
                tails, d = tails[:2], tails[2:]
                if last:
                    hid += d
            new_priors = list(tails)
            carry = []
            for gi, (a, b) in enumerate(ENC_GROUPS):
                Ws = self.W[a:min(b, nL)]
                if not Ws:
                    break
                if a == 14:
                    h = self._run(f"eg{n}", PG.enc_engram, self.W[14], h, dv(emb[1]), st)
                self._hot_slot(st, a, 2)
                out = self._run(f"grp{n}_{len(Ws)}", lambda Ws, *x: PG.enc_group(Ws, cfg, comm, kern, t, *x),
                                Ws, h, pre, st, self.comp2[gi], self.idxk2[gi], priors[a:a + len(Ws)])
                h, pre, c2, k2, tl, cr = out
                if c2 is not None:
                    self.comp2[gi], self.idxk2[gi] = c2, k2
                if PG.DEBUG:
                    tl, d = tl[:len(Ws)], tl[len(Ws):]
                    if last:
                        hid += d
                new_priors += list(tl)
                carry.append(cr)
            if nL > 20:
                r20 = self._run(f"l20_{n}", lambda W, *x: PG.enc_l20(W, cfg, comm, *x),
                                self.W[20], h, pre, st, self.comp1, self.idxk1)
                if isinstance(r20, tuple):
                    self.comp1, self.idxk1 = r20
            if session is not None and S < Lb <= S + n:
                snap = [x[LO.WIN:] for x in new_priors] + priors[len(new_priors):]
            new_priors = _bnd(self, S, n, P, [x[:LO.WIN] for x in new_priors])
            priors = new_priors + priors[len(new_priors):]
            if last:
                T0 = max(0, P - self.tail_len)
                take, own = self._owner(lay, torch.arange(T0, T0 + self.tail_len).clamp(max=S + n - 1) - S)
                tk, ow = dv(take), dv(own)
                th = self._run(f"take_h{n}", lambda *x: PG.take_rows(comm, *x), h, tk, ow)
                tpre = self._run(f"take_p{n}", lambda *x: PG.take_rows(comm, *x), pre, tk, ow)
                lt, lo = self._owner(lay, torch.tensor([P - 1 - S]))
                lt, lo = dv(lt), dv(lo)
                carry_rows = [self._run(f"take_c{n}", lambda *x: PG.take_rows(comm, *x), c, lt, lo) for c in carry]
            self._sync(h)
            T["chunks"].append((S, n, round(time.time() - tc, 3)))
        out = {"P": P, "prefix_hit": _fin(self)}
        T["prefix_hit"] = start
        T["prefix_lookup"] = round(t_pc, 3)
        if session is not None and Lb > start:
            tsv = time.perf_counter()
            self.pc.save(session, ids[:Lb], Lb, snap, *((self._bnds, self._stop is not None) if self._key else ()))
            T["prefix_save"] = round(time.perf_counter() - tsv, 3)
        r0 = self.rank == 0  # the handoff is assembled on rank 0 (every rank holds the replicated caches)
        if self._stop is not None:  # suspended (max_chunks): the state up to Lb is in the session's prefix cache
            return {"P": P, "partial": Lb, "prefix_hit": self._hit, "timing": T}
        r0_ = max(0, min(int(rows_from), P))  # the caller holds the rows < rows_from: comp_r1 / idxk_r1 from r0_, *_r2 from r0_ // 2
        g0 = r0_ // 2
        out["rows_from"] = r0_
        # ---- encoder handoff: windows (last chunk tails), compressed caches
        win = torch.zeros(nL, W136, 512, dtype=torch.bfloat16)
        T0 = max(0, P - self.tail_len)  # decoder tail start
        nreal = min(P, LO.WIN)  # handoff window positions [P - nreal, P)
        slots = torch.arange(P - nreal, P) % W136
        for L in range(min(nL, 20) if r0 else 0):
            win[L, slots] = priors[L][-nreal:].cpu() if nreal < LO.WIN else priors[L].cpu()
        ns = len(self.comp2)
        td = time.perf_counter()
        if ns and self._host_out:
            out["comp_r2"] = torch.stack([self._d2h_rows(f"c2_{j}", c[g0:], P // 2 - g0) for j, c in enumerate(self.comp2)]) \
                if r0 else None
            out["idxk_r2"] = torch.stack([self._d2h_rows(f"k2_{j}", c[g0:], P // 2 - g0) for j, c in enumerate(self.idxk2)]) \
                if r0 else None
            if not r0:
                for j, c in enumerate(self.comp2):
                    self._d2h_rows(f"c2_{j}", c[g0:], P // 2 - g0)
                for j, c in enumerate(self.idxk2):
                    self._d2h_rows(f"k2_{j}", c[g0:], P // 2 - g0)
        if ns and r0:
            cr = torch.zeros(ns, 1, 1024)
            if P % 2:
                for j in range(ns):
                    cr[j, 0] = carry_rows[j][0].cpu()
            out["carry_r2"] = cr
        if nL <= 20:
            # truncated check model: head right after the last layer
            xf = self._run("take_x", lambda *x: PG.take_rows(comm, ops.hc_pre(x[0], x[1]), x[2], x[3]), h, pre,
                           lt, lo)
            xlast = xf[0].cpu().to(torch.bfloat16) if r0 else None
        else:
            a1, b1 = (self._d2h_rows("c1", self.comp1[r0_:], P - r0_), self._d2h_rows("k1", self.idxk1[r0_:], P - r0_)) if self._host_out else (None, None)
            if r0:
                out["comp_r1"], out["idxk_r1"] = a1, b1
            T["handoff_d2h"] = round(time.perf_counter() - td, 3)
            tt = time.time()
            xlast, dwin, mh = self._tail(th, tpre, P, T0, nreal, win, out)
            T["tail"] = time.time() - tt
        T["total_device"] = time.time() - t_all
        if self.rank == 0:
            logits = self.head.logits(xlast)
            out["logits"] = logits
            out["first_token"] = int(logits.argmax())
        out["win"] = win
        if PG.DEBUG and self.rank == 0:
            out["hidden_last"] = torch.stack([x.cpu() for x in hid + getattr(self, "_hid_tail", [])])
        T["host_inputs"] = round(t_host, 3)
        if self.prof is not None:
            T["programs"] = {k: round(v, 4) for k, v in self.prof.items()}
        out["timing"] = T
        return out

    def _tail(self, th, tpre, P, T0, nreal, win, out):
        cfg, comm, kern, t = self.cfg, self.comm, self.kern, self.t
        lay = self.layout(self.tail_len, tail=True)
        st_h = self.step_inputs(lay, T0, P, tail=True)
        if os.environ.get("DSV41PF_TAIL_CHECK") == "1":
            st_h["tail_chk"] = torch.zeros(4, dtype=torch.int32)
        st = self._up(st_h)
        self._ovf.append(st["moe_ovf"])
        res = lay.res_off[self.rank]
        dv = lambda x: x if self.dev.type == "cpu" else x.to(self.dev)  # noqa: E731
        rr = dv(res)
        h = th.index_select(0, rr).to(torch.bfloat16)
        pre = tpre.index_select(0, rr)
        Cb = next(b for b in self.tail_buckets if b >= P)
        comp1 = self.comp1
        idxk1 = self.idxk1[:Cb]
        sel = torch.full((lay.R, 512), -1, dtype=torch.int32, device=self.dev)
        cand = torch.full((lay.R, self.cfg["candidate_topk_blocks"]), -1, dtype=torch.int32, device=self.dev)
        mh = None
        self._hid_tail = []
        for gi, (a, b) in enumerate(TAIL_GROUPS):
            Ws = self.W[a:min(b, self.nL)]
            if not Ws:
                break
            role = 20 if gi == 0 else 24
            cap = a == 36
            self._hot_slot(st, a, role)
            h, pre, sel, cand, wins, m = self._run(
                f"tail{gi == 0}{cap}{len(Ws)}_{Cb}",
                lambda Ws, *x, role=role, cap=cap: PG.tail_group(Ws, role, cfg, comm, kern, t, *x, capture=cap),
                Ws, h, pre, st, comp1, idxk1, sel, cand)
            if cap:
                mh = m
            if "tail_chk" in st and gi == 0:  # the dumped L20 indexer tensors (last 5 extra outputs)
                wins, dump = wins[:-5], wins[-5:]
                if self.rank == 0:
                    torch.save({"iq": dump[0].cpu(), "w": dump[1].cpu(), "bound": dump[2].cpu(), "sel": dump[3].cpu(),
                                "ts": dump[4].cpu(), "keys": idxk1.cpu(), "P": P},
                               _paths.env_path("DSV41PF_TAIL_DUMP"))
            if PG.DEBUG or PG.DET_DUMP:
                wins, d = wins[:len(Ws)], wins[len(Ws):]
                self._hid_tail += d
            for j, wb in enumerate(wins if self.rank == 0 else []):
                win[a + j, torch.arange(P - nreal, P) % W136] = wb[-nreal:].cpu()
        if "tail_chk" in st:
            c = st["tail_chk"].cpu().clone()
            self.D.dist.all_reduce(c)
            self.log(f"TAIL_CHECK rows with sel != torch {int(c[0])}, cand != torch {int(c[1])}, max |n sel diff| (sum "
                     f"over ranks) {int(c[2])}, real rows {int(c[3])}")
        if self.nL < 40:
            raise NotImplementedError("tail checks need all 40 layers")
        xf, dkv, mh_all = self._run("tail_head", lambda Wm, *x: PG.tail_head(Wm, cfg, comm, t, *x), self.Wm, h, pre,
                                    st, mh)
        if self.rank != 0:
            self._sync(xf)
            return None, None, None
        # world order -> tail position order
        inv = lay.row_of_off
        xf, dkv, mh_all = xf.cpu()[inv], dkv.cpu()[:, inv], mh_all.cpu()[inv]
        dwin = torch.zeros(3, W136, 512, dtype=torch.bfloat16)
        last = P - 1 - T0  # tail offset of position P - 1
        dwin[:, torch.arange(P - nreal, P) % W136] = dkv[:, last + 1 - nreal:last + 1]
        out["dspark_win"] = dwin
        out["main_hidden"] = mh_all[last].float().view(3, 5120)
        return xf[last].to(torch.bfloat16), dwin, mh_all

    def _hot_slot(self, st, L0, role0):
        """DSV41PF_MOE_STATS: a fresh hot-expert buffer for the next program (rows = roles; layer = L0 + role - role0)."""
        if LY.MOE_STATS:
            st["moe_hot"] = torch.zeros(40, 16, dtype=torch.int32, device=self.dev)
            self._hot.append((L0, role0, st["moe_hot"]))

    def _d2h_rows(self, key, t, n):
        """Rows [0, n) of a replicated device tensor on rank 0's host: every rank copies 1/world of the rows
        (parallel D2H) into a shared-memory file that rank 0 then reads (one D2H stream is ~0.5 GB/s)."""
        if self.world == 1 or self.dev.type == "cpu" or n * t.shape[1] * t.element_size() < (8 << 20):
            return t[:n].cpu() if self.rank == 0 else None
        import numpy as np

        per = -(-n // self.world)
        a, b = min(n, self.rank * per), min(n, (self.rank + 1) * per)
        row_bytes = t.shape[1] * t.element_size()
        fn = f"/dev/shm/dsv41pf_{self._shm_tag()}_{key}"
        if self.rank == 0:
            with open(fn, "wb") as f:
                f.truncate(n * row_bytes)
        self.D.barrier()
        if b > a:
            piece = t[a:b].cpu().contiguous()
            mm = np.memmap(fn, dtype=np.uint8, mode="r+", offset=a * row_bytes, shape=((b - a) * row_bytes,))
            mm[:] = piece.view(torch.uint8).reshape(-1).numpy()
            mm.flush()
            del mm
        self.D.barrier()
        if self.rank != 0:
            return None
        raw = torch.from_numpy(np.fromfile(fn, dtype=np.uint8))
        os.unlink(fn)
        return raw.view(t.dtype).view(n, t.shape[1])

    def _shm_tag(self):
        if not hasattr(self, "_tag"):
            tag = torch.tensor([os.getpid() if self.rank == 0 else 0])
            self.D.dist.broadcast(tag, 0)
            self._tag = int(tag)
        return self._tag

    def _sync(self, x):
        if self.dev.type != "cpu":
            leaves = [t for t in torch.utils._pytree.tree_leaves(x) if isinstance(t, torch.Tensor)]
            if leaves:
                leaves[0].reshape(-1)[:1].cpu()

    def _dbg_hidden(self, *a):
        return {}


_TRACE = os.environ.get("DSV41PF_TRACE") == "1"
_TRACE_BUF = []


def _trace(rank, name):
    """DSV41PF_TRACE=1: the rank's last 64 program launches (wall time, name) in /dev/shm/dsv41pf_trace_r<rank>.txt
    (to see where each rank was when the device hangs; launches are async, so the hang is at or before the last)."""
    if not _TRACE:
        return
    _TRACE_BUF.append(f"{time.time():.3f} {name}")
    del _TRACE_BUF[:-64]
    with open(f"/dev/shm/dsv41pf_trace_r{rank:02d}.txt", "w") as f:
        f.write("\n".join(_TRACE_BUF) + "\n")


_SYNC_PROGRAMS = os.environ.get("DSV41PF_SYNC_PROGRAMS", "0") == "1"


def _maybe_sync(eng, out):
    """DSV41PF_SYNC_PROGRAMS=1: wait for each program before launching the next (a 1-element D2H). Under study: with
    back-to-back async launches the device hung after ~75-600 short prefills; with a sync per program it did not."""
    if _SYNC_PROGRAMS:
        eng._sync(out)
    return out


def _make_comm(dist, world):
    if os.environ.get("DSV41PF_NKI_COLL", "0") == "1":  # NKI_HOOK: NKI collectives (kernels/coll_comm.py)
        from dsv41pf.kernels.coll_comm import NkiComm
        return NkiComm(dist.tp_pg, dist.cp_pg, dist.world_pg, world=world)
    return LY.Comm(dist.tp_pg, dist.cp_pg, dist.world_pg)


def _stop_at(eng, ids, session, max_chunks, key=None, upto=None):
    """The chunk boundary where this call stops (None: run to the end, incl. the tail and the handoff; -1: nothing to
    run, eng._noop is the reply). Sets eng._key / _hit / _bnds.
    * max_chunks (with a session): stop at the start of the plan's chunk number max_chunks, if that is not the last.
    * key / upto (SGLang's per-request chunk calls; upto = the request's extend end): the first call of a key starts
      an in-flight entry on the longest cached prefix of ids (PrefixCache.begin); each call runs the plan's chunks
      that start below upto, except the last one (it holds [P - tail, P)), which runs when upto >= P; then the
      request's state is a prefix entry like any other. Every rank decides the same."""
    P = len(ids)
    eng._key, eng._bnds = key, {}
    if key is not None:
        assert session is None and max_chunks is None
        upto = P if upto is None else int(upto)
        ent = eng.pc.store.get(key)
        if ent is None or not ent.inflight or len(ids) < ent.L or not np.array_equal(ent.ids, np.asarray(ids[:ent.L])):
            eng.pc.begin(key, ids, P, eng.tail_len)
            ent = eng.pc.store[key]
        eng._hit = ent.hit
        if upto >= P:
            return None
        chunks = plan_chunks(P, eng.tail_len, ent.L)[:-1]  # the last chunk waits for upto >= P
        run = [c for c in chunks if c[0] < upto]
        if not run:
            eng._noop = {"P": P, "partial": ent.L, "prefix_hit": ent.hit, "timing": {"chunks": []}}
            return -1
        return run[-1][0] + run[-1][1]
    eng._hit = None
    if max_chunks is None or session is None:
        return None
    assert max_chunks >= 1
    ent = eng.pc.store.get(session)
    start = 0
    if ent is not None and 0 < ent.L <= max(0, P - eng.tail_len) and len(ids) >= ent.L and \
            np.array_equal(ent.ids[:ent.L], np.asarray(ids[:ent.L], dtype=np.int64)):
        start = ent.L
    chunks = plan_chunks(P, eng.tail_len, start)
    return chunks[max_chunks][0] if len(chunks) - 1 > max_chunks else None


def _bnd(eng, S, n, P, priors):
    """Token-keyed calls: keep the encoder window tails at the end of each non-final chunk (host) for the prefix
    index (a later request can start there)."""
    if eng._key is not None and S + n < P and len(priors) >= 20:
        eng._bnds[S + n] = [x.to("cpu", copy=True) for x in priors[:20]]
    return priors


def _fin(eng):
    """A key's final call: its entry becomes a prefix entry (evictable). Returns the prefix hit."""
    ent = eng.pc.store.get(eng._key) if eng._key is not None else None
    if ent is not None:
        ent.inflight = False
    return eng._hit


def _abort(eng, key):
    """Drop a request's in-flight state (client abort). Every rank."""
    ent = eng.pc.store.get(key)
    if ent is not None and ent.inflight:
        eng.pc.drop(key)
    _release(eng, key)


PrefillEngine.abort = _abort
PrefillEngine.prefix_len = lambda eng, ids: eng.pc.prefix_len(ids, eng.tail_len)


# ---- the SGLang PD runtime's hooks: first-token sampling, device-resident handoff slots ----------------------------
def _sample(logits, sampling):
    """First token from the fp32 logits [V] (rank 0's host): greedy unless sampling = {"temperature" > 0, "top_k",
    "top_p", "min_p", "seed"} (SGLang's semantics: temperature, then top-k / top-p / min-p filtering)."""
    t = float((sampling or {}).get("temperature", 0.0) or 0.0)
    if t <= 0.0:
        return int(logits.argmax())
    p = torch.softmax(logits.float() / t, -1)
    k = int(sampling.get("top_k", -1) or -1)
    if 0 < k < p.numel():
        p = torch.where(p >= torch.topk(p, k).values[-1], p, torch.zeros_like(p))
    tp = float(sampling.get("top_p", 1.0) or 1.0)
    if tp < 1.0:
        ps, ix = torch.sort(p, descending=True)
        cut = (ps.cumsum(0) - ps) > tp * ps.sum()
        ps[cut] = 0
        p = torch.zeros_like(p).scatter(0, ix, ps)
    mp = float(sampling.get("min_p", 0.0) or 0.0)
    if mp > 0.0:
        p = torch.where(p >= mp * p.max(), p, torch.zeros_like(p))
    g = torch.Generator().manual_seed(int(sampling["seed"])) if sampling.get("seed") is not None else None
    return int(torch.multinomial(p / p.sum(), 1, generator=g))


def _post(eng, out, sampling):
    """After a call: the sampled first token (rank 0) and, for a key's final call with handoff slots enabled, the
    handoff copied into a free slot (every rank)."""
    if "partial" in out:
        return out
    if sampling and eng.rank == 0 and "logits" in out:
        out["first_token"] = _sample(out["logits"], sampling)
    if eng._key is not None and getattr(eng, "_hslots", None) is not None:
        _fill_slot(eng, eng._key, out)
    return out


class _Slot:
    def __init__(self, eng, cap1, cap2):
        z = lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt, device=eng.dev)  # noqa: E731
        ns = len(eng.comp2)
        self.big = {"comp_r2": [z(cap2, 512) for _ in range(ns)], "idxk_r2": [z(cap2, 128) for _ in range(ns)]}
        if eng.comp1 is not None:
            self.big.update({"comp_r1": [z(cap1, 512)], "idxk_r1": [z(cap1, 128)]})
        self.small = {} if eng.rank != 0 else {
            "win": z(eng.nL, W136, 512), "dspark_win": z(3, W136, 512), "carry_r2": z(ns, 1, 1024, dt=torch.float32),
            "main_hidden": z(3, 5120, dt=torch.float32)}
        self.key, self.rows = None, {}


def _enable_handoff_slots(eng, nslot=4):
    """Fixed device buffers (register them once with NIXL: handoff_buffers()) that hold the handoff of up to nslot
    finished requests until release(key). Every rank keeps its 1/world contiguous share of each replicated cache
    region [rows_from, P) (comp / idxk r1) and [rows_from // 2, P // 2) (r2); rank 0 also the small regions."""
    cap1 = -(-eng.maxp // eng.world) + 1
    cap2 = -(-(eng.maxp // 2) // eng.world) + 1
    eng._hslots = [_Slot(eng, cap1, cap2) for _ in range(nslot)]
    eng._hcap = (cap1, cap2)


def _share(eng, a, b):
    """This rank's contiguous share [s, e) of the rows [a, b)."""
    per = -(-(b - a) // eng.world)
    s = min(b, a + eng.rank * per)
    return s, min(b, s + per)


def _fill_slot(eng, key, out):
    slot = next((x for x in eng._hslots if x.key == key), None) or next((x for x in eng._hslots if x.key is None), None)
    if slot is None:
        raise RuntimeError("no free handoff slot: release(key) the sent requests first")
    P, r0_ = out["P"], out["rows_from"]
    srcs = {"comp_r2": eng.comp2, "idxk_r2": eng.idxk2}
    if eng.comp1 is not None:
        srcs.update({"comp_r1": [eng.comp1], "idxk_r1": [eng.idxk1]})
    slot.rows = {}
    for name, caches in srcs.items():
        r2 = name.endswith("r2")
        s, e = _share(eng, r0_ // 2 if r2 else r0_, P // 2 if r2 else P)
        cap = eng._hcap[1 if r2 else 0]
        for j, (c, buf) in enumerate(zip(caches, slot.big[name])):
            idx = torch.arange(s, s + cap).clamp(max=c.shape[0] - 1)
            eng._run(f"hslot_{c.shape[0]}_{c.shape[1]}_{cap}", lambda c, i, b: b.copy_(c.index_select(0, i))[:1],
                     c, idx if eng.dev.type == "cpu" else idx.to(eng.dev), buf)
        slot.rows[name] = (s, e - s)  # global first row, valid rows (of every j)
    if eng.rank == 0:
        for name, buf in slot.small.items():
            v = out.get(name)
            if v is None:  # (truncated check models: no tail regions)
                continue
            buf.copy_(v.to(buf.dtype).view(buf.shape) if eng.dev.type == "cpu" else v.to(buf.dtype).view(buf.shape).to(eng.dev))
    slot.key = key


def _handoff_buffers(eng):
    """[(slot index, name, j, device tensor)] of every slot buffer on this rank (for one-time NIXL registration)."""
    out = []
    for i, sl in enumerate(eng._hslots):
        for name, bufs in sl.big.items():
            out += [(i, name, j, b) for j, b in enumerate(bufs)]
        out += [(i, name, 0, b) for name, b in sl.small.items()]
    return out


def _handoff_regions(eng, key):
    """{name: (slot index, [device tensors], global first row, valid rows)} of key's handoff on this rank; the small
    regions (rank 0) with first row 0 and their full size."""
    i, sl = next((i, x) for i, x in enumerate(eng._hslots) if x.key == key)
    reg = {name: (i, bufs, *sl.rows[name]) for name, bufs in sl.big.items()}
    reg.update({name: (i, [b], 0, b.shape[0]) for name, b in sl.small.items()})
    return reg


def _release(eng, key):
    for sl in getattr(eng, "_hslots", None) or []:
        if sl.key == key:
            sl.key, sl.rows = None, {}


PrefillEngine.enable_handoff_slots = _enable_handoff_slots
PrefillEngine.handoff_buffers = _handoff_buffers
PrefillEngine.handoff_regions = _handoff_regions
PrefillEngine.release = _release


def _warm_serving(eng, lengths, delta=1500, step=16384, seed=0):
    """Load every program the SGLang PD runtime can hit before serving (every rank, same call): for each length a
    cold keyed request in SGLang-like chunk calls (upto += step) with sampling on and a handoff slot (when enabled),
    then for each length a follow-up (+delta tokens) after another request evicted it (a host-tier restore of that
    size, the follow-up's chunk bucket and tail bucket), one abort; then the store, the index and the slots are left
    empty. Returns {length: seconds}."""
    rng = np.random.default_rng(seed)
    lengths = sorted({int(x) for x in lengths if 0 < int(x) <= eng.maxp - delta})
    out, keys = {}, []
    samp = {"temperature": 0.7, "top_p": 0.95, "seed": 1}

    def req(key, ids):
        for upto in list(range(step, len(ids), step)) + [len(ids)]:
            o = eng.prefill(ids, key=key, upto=upto, sampling=samp)
        _release(eng, key)
        return o

    base = {L: rng.integers(1000, 100000, size=L).tolist() for L in lengths}
    for L in lengths:
        t0 = time.time()
        req(f"warm_c{L}", base[L])
        out[L] = round(time.time() - t0, 2)
        keys.append(f"warm_c{L}")
        eng.log(f"warm_serving: cold {L} {out[L]} s")
    other = rng.integers(1000, 100000, size=min(lengths[0], 4096)).tolist()
    for L in lengths:
        t0 = time.time()
        req("warm_o", other)  # the next hit restores from the host tier
        ids = base[L] + rng.integers(1000, 100000, size=delta).tolist()
        req(f"warm_f{L}", ids)
        keys.append(f"warm_f{L}")
        eng.log(f"warm_serving: follow-up {L}+{delta} {round(time.time() - t0, 2)} s")
    if lengths and lengths[-1] > step:
        eng.prefill(base[lengths[-1]], key="warm_a", upto=step)
        _abort(eng, "warm_a")
    for k in keys + ["warm_o"]:
        eng.pc.drop(k)
    eng.pc.store.clear()
    eng.pc.index.clear()
    eng.pc.resident = None
    for sl in getattr(eng, "_hslots", None) or []:
        sl.key, sl.rows = None, {}
    return out


PrefillEngine.warm_serving = _warm_serving
