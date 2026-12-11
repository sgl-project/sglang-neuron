"""dsv41cp engine: DSv4.1-Flash prefill on Hy4's TP4 x CP16 prefill_cp layout.

The SGLang PD prefill runtime (dsv41serve) owns the pool, the radix prefix and the scheduling; it calls,
on every rank in the same order, once per request per forward:

    out = eng.prefill_step(ids_chunk, positions, block_table, prefix_len, is_last, key=rid, sampling=None)

* ids_chunk [n] int64: the request's tokens of this step (positions [prefix_len, prefix_len + n)), n and prefix_len
  multiples of layout.GRANULE (512) except the last chunk's n (padded inside);
* block_table [pages] int32: the request's pool pages (SGLang req_to_token at page granularity), the same on every rank;
* is_last: the request's last chunk; then the decoder tail (L20..39, S3) runs on [layout.tail_start(P), P) and the
  first token is sampled on rank 0 (out["first_token"]); the stores hold the request's KV for the P3 push (S5) and the
  rank-0 small buffer (small_regions(key)) the decoder windows / DSpark windows / compressor carry.
* returns {"P", "first_token" (last chunk, rank 0), "timing"}.

Stateless across requests except the stores (SGLang's pages) and the tail-input state of a request between its chunk
calls (abort(key) forgets it).

STATUS: S1/S4 skeleton. The store allocation, the regions and the call contract are final; the step itself (S2 encoder
layers, S3 tail) is not implemented yet: CPU stub mode returns a placeholder first token so the runtime can be wired.
"""
from __future__ import annotations

import copy
import os
import time

HEAD_DEV = os.environ.get("DSV41PF_HEAD_DEV", "1") == "1"  # the LM head on device (cp_split6: on)


def _head_dev(comm, w, n, x):
    """host.Head.logits on device: rmsnorm (bf16 in, fp32 math) then fp32 [1, 5120] x [5120, V/64] on this rank's vocab
    rows, world all-gather (rank-major = vocab order) -> [64, V/64] fp32 on every rank."""
    from dsv41pf.ops import rmsnorm
    h = rmsnorm(x.to(torch.bfloat16), n)
    return comm.world_gather(h.float() @ w.t(), 0)


ONE_BUCKET = os.environ.get("DSV41CP_ONE_BUCKET", "1") == "1"
# The call-start host rows (embed, Engram hashes + the two Engram row lookups, 25-30 ms of
# host before the first launch) prepared AHEAD: prefetch_hint(key, ids, S, P, is_last) queues a request (the host layer
# calls it at arrival); the queue is worked off single-threaded inside the CURRENT call, after its last launch, while the
# device runs (host-only CPU tensors, no host->device copy there, which would wait for the device queue). The call of a
# hinted request takes the rows from the cache; same functions on the same positions -> same bytes.
EG_PREFETCH = os.environ.get("DSV41CP_EG_PREFETCH", "1") == "1"
# fusion experiment: encoder groups whose context gather runs INSIDE their grpS program ("1" = group 1, "0,1,2")
FUSE_GG = {int(g) for g in os.environ.get("DSV41CP_FUSE_GG", "").split(",") if g.strip()}
# (ONE_BUCKET above) cp_split5 default: bitwise call-plan invariance
# A1: DSV41CP_SMALL_FINAL=1 -> the final sub-chunk [T0, P) runs the smallest bucket in SMALL_BUCKETS holding its
# P - T0 rows and the tail step's rows (final_need; else today's); chunk calls / earlier sub-chunks unchanged. Not bitwise vs the 16384 build (accuracy gate).
SMALL_FINAL = os.environ.get("DSV41CP_SMALL_FINAL", "0") == "1" or (os.environ.get("DSV41CP_ENC2", "1") == "1" and os.environ.get("DSV41CP_ENC2_SMALL", "1") == "1")  # ENC2 implies A1 (DSV41CP_ENC2_SMALL=0: not)
# 2048 is blocked by the NATIVE record kernels (rec_quant half % kb at R = 32 rows a rank): smallest bucket 4096 then
SMALL_BUCKETS = tuple(int(x) for x in os.environ.get("DSV41CP_SMALL_FINAL_BUCKETS", "2048,4096").split(",") if x)


def small_nb(rows: int, default: int) -> int:
    """SMALL_FINAL: the smallest bucket in SMALL_BUCKETS (>= 4096 when KV8 NATIVE) holding `rows`, else `default`."""
    from dsv41cp import kv8 as _K8
    for nb in sorted(SMALL_BUCKETS):
        if rows <= nb and nb < default and not (_K8.NATIVE and nb < 4096):
            return nb
    return default


def final_need(P: int, T0: int) -> int:
    """SMALL_FINAL: the rows a final sub-chunk from T0 must hold: its real rows [T0, P) and the tail step's rows
    (btail on: [ceil32(P) - 512, ceil32(P)), implied; exact tail: [tail_start(P), +3584) reaches ceil512(P))."""
    Tt, nt = __import__("dsv41cp.btail", fromlist=["plan"]).plan(P, L.tail_start(P), L.TAIL_N)
    return max(P, Tt + nt) - T0


def nb_run(run, nb: int):
    """SMALL_FINAL: the tail's entry program (its input h is the final sub-chunk's [nb / 64] rows) named by nb when nb
    is not 16384, so each final bucket is its own compiled program (no dynamo guard-miss recompile)."""
    if not SMALL_FINAL or nb == 16384:
        return run
    return lambda name, fn, *a: run(name + f"_n{nb}" if name.startswith("tail_enter_") else name, fn, *a)

import numpy as np
import torch

from dsv41cp import layout as L


ENC2_OVERRIDE = [None]  # tests (enc2_eq.py): True / False per call (no os.environ writes while the runtime thread reads it)


def _enc2_on() -> bool:
    if ENC2_OVERRIDE[0] is not None:
        return ENC2_OVERRIDE[0]
    return os.environ.get("DSV41CP_ENC2", "1") == "1"


class PrefillEngineCP:
    def __init__(self, dist=None, n_layers: int = 40, device=None, stub: bool | None = None, log=print,
                 shared=None):
        """shared: tensors the model host owns and hands to both engines (single-node serving), e.g.
        {"moe": {L: (gu, gu_s, dn, dn_s)} (the decode GK's EP64 row-FP8 store: rank r's experts [6r, 6r+6)),
        "engram": {li: (bytes, scales, first, rpr)} (dsv41gk.engram_dev shards), "embed": vocab shard, "head": vocab
        shard}; the engine then loads none of them itself."""
        self.D, self.nL, self.log = dist, n_layers, log
        self.shared = shared or {}
        self.rank = 0 if dist is None else dist.rank
        self.world = 1 if dist is None else dist.world
        self.c, self.t = L.coords(self.rank) if self.world == L.WORLD else (0, 0)
        self.dev = device or (torch.device("cpu") if dist is None else dist.dev)
        self.stub = (os.environ.get("DSV41CP_STUB", "0") == "1") if stub is None else stub
        self.stores = None
        self.pages = 0
        self._inflight = {}  # key -> per-request state between chunk calls (tail inputs)
        self._small = {}  # key -> rank-0 small regions of a finished request
        self._eg_hints, self._eg_cache = [], {}  # prefetch_hint queue / prepared host rows (EG_PREFETCH)
        self.base = None
        self._fence = None
        if not self.stub:
            self._init_device()
            from dsv41cp import enc2 as _E2
            if _E2.ON:
                _E2.init(self)
            if os.environ.get("DSV41CP_FENCE", "enc") != "0" and self.D is not None:  # platform program-switch fence
                self._install_fence(os.environ.get("DSV41CP_FENCE", "enc"))

    def _init_device(self):
        """The real engine: dsv41pf's weight loading / program runner (its replicated caches sized minimal), the
        kernels plus the CP piece gathers, RoPE tables to maxp."""
        from dsv41cp import attn as A
        from dsv41cp.tail import CPComm
        from dsv41pf import ops
        from dsv41pf.engine import PrefillEngine
        from dsv41pf.kernels import make_kern

        kern = make_kern()
        if self.D is not None:
            kern.extras.update(A.make_cp_gathers(2))
            from dsv41cp import kv8 as _K8
            if _K8.REC_ON:  # Build 1: the kv-source kernel emits the CMP2 / IDX2 records itself
                from dsv41cp.kernels.kv_src_rec import kv_src_rec_kernel
                from dsv41pf.kernels import _wrap as _kw
                from dsv41pf.kernels import LNC as _LNC
                from dsv41pf.ops import EPS as _EPS
                _kr = _kw("kv_src_rec", kv_src_rec_kernel)
                kern.extras["kv_src_rec"] = lambda x, W, c, s: _kr[_LNC](
                    x.contiguous(), W["cmp_wkv"], W["cmp_wgate"], W["cmp_norm"].reshape(1, -1).float(), W["idx_wk"],
                    W["idx_knorm"].reshape(1, -1).float(), c.float().contiguous(), s.float().contiguous(), _EPS)
                _K8.rec_quant_fn(); _K8.rec_enc_fn(); _K8.rec_enc_y_fn()  # noqa: E702 the record kernels, wrapped on the host (traced code only looks it up)
                if getattr(self, "rank", 0) == 0:
                    print(f"KV8_REC on: native={_K8.NATIVE} (native: rec_quant_kernel quantize + emit, records over the TP "
                          "gathers; else rec_enc_y_kernel on the gathered bf16 rows)", flush=True)
            if os.environ.get("DSV41CP_TAIL_RT", "1") == "1":  # runtime-bounded tail key scans
                from dsv41cp.kernels.tail_index_cp import make_tail_index_rt
                kern.extras.update(make_tail_index_rt())
        self.base = PrefillEngine("dev" if self.D is not None else "cpu1", n_layers=self.nL, dist=self.D, kern=kern,
                                  log=self.log, maxp=16384)
        self.cfg, self.kern = self.base.cfg, kern
        self.comm = CPComm(self.D.tp_pg, self.D.cp_pg, self.D.world_pg) if self.D is not None else self.base.comm
        self.maxp = int(os.environ.get("DSV41CP_MAXP", str(1 << 20)))
        self.rope = ops.rope_tables(self.cfg, self.maxp + 4096)
        # Hy4's scheme (DSV41CP_SINGLE=1): ONE context bucket (maxp) with live 16K pieces; programs keyed by chunk only
        self.single = os.environ.get("DSV41CP_SINGLE", "1") == "1"
        self.ctx_pages = max(16, -(-self.maxp // L.GRANULE))
        self.pieces = max(1, self.ctx_pages * L.GRANULE // 16384)
        # persistent gathered-context buffers (one set, sized for the bucket; written in place by every program)
        self.cbuf = None
        if self.single and self.D is not None and os.environ.get("DSV41CP_CTXBUF", "1") == "1":
            from dsv41cp.kernels.ctx_into import make_into

            z = lambda r, w: torch.zeros(r, w, dtype=torch.bfloat16, device=self.dev)  # noqa: E731
            g2, g1 = self.ctx_pages * L.GRANULE // 2, self.ctx_pages * L.GRANULE
            self.cbuf = {"comp2": z(g2, L.KV_W), "keys2": z(g2, L.IDX_W), "comp1": z(g1, L.KV_W), "keys1": z(g1, L.IDX_W)}
            ctx_into, key_into = make_into(2)
            kern.extras["ctx_into"], kern.extras["key_into"] = ctx_into, key_into
            from dsv41cp import kv8 as _K8r
            if _K8r.READ8:  # FP8 readers: record context buffers, fp8 keys, the record attention, folded weights
                from dsv41cp.kernels.idx_read8 import fold_w, make_idx_reader
                from dsv41cp.kernels.sparse_attn_fp8 import attention_rec_fn
                self.cbuf.update({"comp2": z(g2, 288), "comp1": z(g1, 288), "tiles2": z(g2 // L.GROUPS, 66 * L.GROUPS),
                                  "keys2": torch.zeros(g2, L.IDX_W, dtype=torch.float8_e4m3fn, device=self.dev),
                                  "tiles1": z(g1 // L.BLOCK, 66 * L.BLOCK),
                                  "keys1": torch.zeros(g1, L.IDX_W, dtype=torch.float8_e4m3fn, device=self.dev)})
                from dsv41cp.kernels import tail_index_cp as _TIC
                _TIC.FP8_KEYS[0] = True
                kern.extras["idx_read8"] = make_idx_reader(2)
                _att8 = attention_rec_fn(2)
                # window-only layers pass comp = win_buf[:1] (bf16 [1, 512]) with every comp slot -1: a dummy record row
                kern.attention = (lambda q, win, comp, sel, *a, _f=_att8: _f(q, win, comp if comp.shape[-1] == 288 else
                                  torch.zeros(1, 288, dtype=torch.bfloat16, device=comp.device), sel, *a))
                _ind = kern.indexer
                kern.indexer = (lambda q, keys, w, *a, _i=_ind: _i(q, keys, fold_w(w) if keys.dtype == torch.float8_e4m3fn
                                                                  else w, *a))
                if self.rank == 0:
                    print("KV8_READ8 on: comp records + IDX2 tiles over the CP gathers, idx_read8 fp8 keys (w * 2^-5), "
                          "sparse_attn_fp8 (encoder + tail)", flush=True)
            cb = self.cbuf  # the tail's gathers (tail.gather_context) write into the tail buffers
            self.kern_tail = copy.copy(kern)
            self.kern_tail.extras = dict(kern.extras)
            self.kern_tail.extras["tail_ctx_gather"] = lambda loc, live, pieces, tag="t": ctx_into(
                loc, live, pieces, cb["comp1"], tag)
            self.kern_tail.extras["tail_key_gather"] = lambda loc, live, pieces, tag="t": key_into(
                loc, live, pieces, L.BLOCK, cb["keys1"], tag)

    # ---- the pool (SGLang configure_kv_cache) ------------------------------------------------------------------
    @staticmethod
    def store_bytes_per_token() -> float:
        """Bytes a token a rank of all stores (the radix capacity budget: --max-total-tokens)."""
        per_page = sum(r * w * 2 for r, w in L.store_shapes(1).values())
        return per_page / L.GRANULE

    def build_stores(self, max_total_tokens: int, page: int = L.GRANULE) -> dict:
        """Allocate this rank's stores for a pool of max_total_tokens (page = 512 positions = one 32-block a CP index):
        {name: tensor [pages * rows_per_page, width] bf16}. Call once (configure_kv_cache)."""
        if page != L.GRANULE:
            raise ValueError(f"dsv41cp needs --page-size {L.GRANULE}, got {page}")
        self.pages = -(-int(max_total_tokens) // page) + 1  # (+1: page 0 is SGLang's reserved / padding page)
        self.stores = {k: torch.zeros(r, w, dtype=__import__("dsv41cp.kv8", fromlist=["kv8"]).store_dtype(k), device=self.dev)  # KV8: uint8 win records
                       for k, (r, w) in L.store_shapes(self.pages).items()}
        return self.stores

    def store_regions(self) -> dict:
        """{name: (tensor, rows_per_page)} of every store (register once with NIXL; S5)."""
        rpp = {**{f"win{i}": L.WIN_SUB for i in range(20)}, **{f"cmp2_{g}": L.CMP2_SUB for g in range(3)},
               **{f"idx2_{g}": L.GROUPS for g in range(3)}, "cmp1": L.WIN_SUB, "idx1": L.BLOCK}
        return {k: (v, __import__("dsv41cp.kv8", fromlist=["kv8"]).rpp(k, rpp[k])) for k, v in self.stores.items()}

    def small_regions(self, key):
        """Rank 0: {"win_tail" [20, 128, 512] bf16, "dspark_win" [3, 128, 512] bf16, "carry_r2" [3, 1, 1024] f32} of a
        finished request (positions P-128..P-1 in order; P < 128: rows [0, P)); None on other ranks."""
        return __import__("dsv41cp.winhead", fromlist=["run"]).merge(self, key, self._small.get(key))

    def release(self, key):
        self._small.pop(key, None); getattr(self, "_winhead", {}).pop(key, None)  # noqa: E702

    def abort(self, key):
        self._inflight.pop(key, None)
        self._small.pop(key, None); getattr(self, "_winhead", {}).pop(key, None)  # noqa: E702

    # ---- the step ---------------------------------------------------------------------------------------------
    def prefill_step(self, ids_chunk, positions, block_table, prefix_len: int, is_last: bool, key=None,
                     sampling=None, ids_full=None):
        t0 = time.time()
        n = len(ids_chunk)
        P = int(prefix_len) + n
        if int(prefix_len) % L.GRANULE:
            raise ValueError(f"prefix_len {prefix_len} is not a multiple of {L.GRANULE}")
        if self.stores is None:
            raise RuntimeError("build_stores() first")
        if not self.stub:
            return self._step(ids_chunk, block_table, int(prefix_len), bool(is_last), key, sampling, ids_full, t0)
        out = {"P": P, "timing": {"s": 0.0}}
        if is_last:
            self._inflight.pop(key, None)
            if self.rank == 0:
                z = lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt, device=self.dev)  # noqa: E731
                self._small[key] = {"win_tail": z(20, L.WIN, L.KV_W), "dspark_win": z(3, L.WIN, L.KV_W),
                                    "carry_r2": z(3, 1, 1024, dt=torch.float32)}
                out["first_token"] = int(torch.as_tensor(ids_chunk)[-1]) if n else 0  # STUB
        else:
            self._inflight[key] = {"P_done": P}
        out["timing"]["s"] = round(time.time() - t0, 4)
        return out

    def warm_serving(self, lengths=None, chunk: int = 16384):
        """Run every chunk / tail / context bucket once before serving (all ranks; S4): see _warm_serving."""
        if self.stub:
            return {}
        return self._warm_serving(lengths, chunk)

    # ---- the real step (S2 encoder + S3 tail) ------------------------------------------------------------------
    def _tail_st(self, P, table, s0, nb, dv):
        """The decoder tail's step inputs on the device (from the last encoder sub-chunk (s0, nb))."""
        from dsv41cp import tail as T
        cpt = self.ctx_pages if self.single else T.ctx_bucket(P)
        pct = self.pieces if self.single else 1
        stt = T.tail_inputs(self.rank, P, self.rope, table, chunk_start=s0, chunk_n=nb, ctx_pages=cpt, pieces=pct)
        Rt = T.tail_plan(P)[1] // L.WORLD  # the tail step's residual rows a rank
        stt.update({"expert0": torch.tensor([self.rank * 6], dtype=torch.int64),
                    "moe_ovf": torch.zeros(40, 3, dtype=torch.int32),
                    "cp_row0": torch.tensor([self.c * L.TP * Rt], dtype=torch.int64)})  # the tail layout's (not the chunk's)
        return {k: dv(v) for k, v in stt.items()}

    def _host_rows(self, ids, pos, P):
        """(pos, embed rows, [Engram rows layer 0, 1]) of a sub-chunk's positions, CPU tensors."""
        b = self.base
        real = pos < P
        tok = np.where(real, ids[np.minimum(pos, P - 1)], 0)
        h0 = b.tables.embed_rows(tok)
        hr = b.tables.engram_hashes(ids, np.minimum(pos, P - 1))
        return pos, h0, [b.tables.engram_rows(li, hr[:, li]) for li in range(2)], self._ids_win(ids, pos, P)

    @staticmethod
    def _ids_win(ids, pos, P):
        """the tokens the rows depend on: [min(pos) - 8, P) (Engram looks back <= 3)."""
        return ids[max(0, int(pos.min()) - 8):P].copy()

    def prefetch_hint(self, key, ids_full, prefix_len: int, end: int, is_last: bool):
        """Queue the host rows of a coming call (key, [prefix_len, end), is_last); worked off in the next call's idle
        point. Safe to call any time (a missed / stale entry is recomputed at the call)."""
        if not EG_PREFETCH or self.stub or _enc2_on():  # ENC2: embedding / Engram on device, nothing to prefetch
            return
        self._eg_hints.append((key, np.asarray(ids_full, dtype=np.int64), int(prefix_len), int(end), bool(is_last)))
        del self._eg_hints[:-4]

    def _work_hints(self):
        if not self._eg_hints:
            return
        from dsv41pf.layout import StepLayout as _SL
        while self._eg_hints:
            key, ids, S, P, last = self._eg_hints.pop(0)
            for s0, nb in self._chunks(S, P, last):
                pos = (s0 + _SL(nb, L.BLOCK, L.CP, L.TP).res_off[self.rank]).numpy()
                self._eg_cache[(key, S, P, last, s0, nb)] = self._host_rows(ids, pos, P)
            while len(self._eg_cache) > 8:
                self._eg_cache.pop(next(iter(self._eg_cache)))

    def _chunks(self, S: int, P: int, is_last: bool, _small: bool = True):
        """Encoder sub-chunks [(start, bucket)] of [S, P), <= 16384 rows each; on the last call the final one is
        [tail_start(P), P) (earlier rows re-run if S is past it), so it holds the tail window."""
        segs = []
        if is_last:
            T0 = __import__("dsv41cp.btail", fromlist=["plan"]).final_start(S, P)  # L.tail_start(P); S1: btail.final_start
            nbf = 16384 if ONE_BUCKET else 4096  # the final sub-chunk's bucket
            if SMALL_FINAL and _small and os.environ.get("DSV41CP_FEW_BUCKETS", "1") == "1":  # A1: the smallest small bucket holding the final's real rows [T0, P)
                nbf = small_nb(final_need(P, T0), nbf)
            if self.single and T0 + nbf > self.ctx_pages * L.GRANULE and os.environ.get("DSV41CP_CTX_CLAMP", "1") == "1":
                T0 = self.ctx_pages * L.GRANULE - nbf  # noqa: E501 P > ctx - 512: [tail_start, +4096) would pad past the context bucket -> start the final sub-chunk earlier (still holds [tail_start, P); as FINAL_WIN)
            s = min(S, T0)
            while s < T0:
                e = min(s + 16384, T0)
                segs.append((s, e))
                s = e
            segs.append((T0, P))
        else:
            s = S
            while s < P:
                e = min(s + 16384, P)
                segs.append((s, e))
                s = e
        out = []
        for i, (a, e) in enumerate(segs):
            if is_last and i == len(segs) - 1 and os.environ.get("DSV41CP_FEW_BUCKETS", "1") == "1":
                nb = 16384 if ONE_BUCKET else 4096  # the tail window's sub-chunk: one shape (<= 3584 rows)
                if SMALL_FINAL:  # A1: the final's bucket chosen above (it holds [T0, P) after the ctx clamp)
                    nb = nbf
            elif os.environ.get("DSV41CP_FEW_BUCKETS", "1") == "1":
                nb = 16384 if ONE_BUCKET else (2048 if e - a <= 2048 else (4096 if e - a <= 4096 else 16384))  # noqa: E501 buckets {2048, 4096, 16384}; ONE_BUCKET: every sub-chunk the 16384 program (start-independent -> any call plan gives bitwise the same KV)
            else:
                nb = L.GRANULE
                while nb < e - a:
                    nb *= 2
            out.append((a, nb))
        end = self.ctx_pages * L.GRANULE
        if self.single and out and out[-1][0] + out[-1][1] > end and os.environ.get("DSV41CP_CTX_CLAMP", "1") == "1":
            out[-1] = (end - out[-1][1], out[-1][1])  # a non-final call's last sub-chunk padding past the context: start it earlier (re-runs rows of this call / the prefix, KEEP_PREFIX)
        if SMALL_FINAL and _small and is_last and self.single and any(a + n > end for a, n in out[:-1]):
            return self._chunks(S, P, is_last, False)  # A1: a small final clamped early left a 16384 sub-chunk padding past the context (exact tail near maxp): today's plan
        return out

    def _ctx_pages(self, end: int) -> int:
        need = max(16, -(-end // L.GRANULE))
        b = 16
        while b < need:
            b *= 2
        return b

    def _step(self, ids_chunk, block_table, S, is_last, key, sampling, ids_full, t_start):
        import numpy as np

        from dsv41cp import programs as PR
        from dsv41cp import step as STP
        from dsv41cp import tail as T
        from dsv41cp.mlp import mlp_block
        from dsv41pf import ops

        b, D = self.base, self.D
        ids_chunk = np.asarray(ids_chunk, dtype=np.int64)
        P = S + len(ids_chunk)
        ids = np.asarray(ids_full, dtype=np.int64) if ids_full is not None else None
        if ids is None:  # the request's tokens so far (in-flight state; a radix-cached prefix needs ids_full)
            prev = self._inflight.get(key, {}).get("ids")
            if S and (prev is None or len(prev) != S):
                raise ValueError("ids_full is needed (a cached prefix or a missing earlier chunk call)")
            ids = np.concatenate([prev, ids_chunk]) if S else ids_chunk
        table = torch.as_tensor(np.asarray(block_table), dtype=torch.int64)
        if is_last:  # DSV41CP_WINHEAD_EARLY: the win_head inputs' H2D before the encoder launches
            __import__("dsv41cp.winhead", fromlist=["prep"]).prep(self, key, table, P)
        dv = lambda x: x.to(self.dev) if isinstance(x, torch.Tensor) else x  # noqa: E731
        sv = list(self.stores.values())
        names = list(self.stores.keys())
        T_ = {"chunks": []}
        h = pre = st_last = None
        if PR.DBG:  # (DSV41CP_DBG) only this call's sub-chunks are kept (device memory)
            self._dbg_out = {}
        for s0, nb in self._chunks(S, P, is_last):
            tc = time.time(); carries = []  # noqa: E702
            cp = self.ctx_pages if self.single else self._ctx_pages(s0 + nb)
            pc = self.pieces if self.single else 1
            st = __import__("dsv41cp.kv8", fromlist=["kv8"]).add_counter(STP.encoder_inputs(self.rank, s0, nb, P, self.rope, table, ctx_pages=cp, pieces=pc, write_from=S), self)  # noqa: E501
            ints = {k: v for k, v in st.items() if not isinstance(v, torch.Tensor)}
            std = {k: dv(v) for k, v in st.items() if isinstance(v, torch.Tensor)}
            if _enc2_on():  # ENC2: 3 NEFFs / 4 executions, embedding + Engram on device (dsv41cp/enc2.py)
                from dsv41cp import enc2 as E2
                st.update(E2.host_rows(nb, self.rank, [(0, s0, nb, P, ids)]))
                st.update(E2.carry_sel(nb, self.rank, [(s0, P)] if is_last else []))
                ints = {k: v for k, v in st.items() if not isinstance(v, torch.Tensor)}
                std = {k: dv(v) for k, v in st.items() if isinstance(v, torch.Tensor)}
                h, pre, carry_own, carry_r2e = E2.subchunk(self, nb, cp, pc, st, ints, std)
                if E2.egcheck_on():
                    E2.egcheck(self, ids, st["pos"].numpy(), P, s0, nb)
                st_last, carry_last = (s0, nb), None
                T_["chunks"].append((s0, nb, round(time.time() - tc, 3)))
                continue
            pos = st["pos"].numpy()
            rows = self._eg_cache.pop((key, S, P, bool(is_last), s0, nb), None) if EG_PREFETCH else None
            hit = rows is not None and np.array_equal(rows[0], pos) and np.array_equal(rows[3], self._ids_win(ids, pos, P))
            if not hit:
                rows = self._host_rows(ids, pos, P)
            T_["eg_hit"] = T_.get("eg_hit", 0) + int(hit)  # sub-chunks whose host rows came from a prefetch_hint
            h0, emb = dv(rows[1]), [dv(e) for e in rows[2]]

            def stores_of(svals):
                return dict(zip(names, svals))
            h, pre, *dbg = b._run(f"cp_pre{nb}_{cp}" + ("_dbg" if PR.DBG else ""), lambda W0, W1, h0_, e1, st_, *svals, ints=ints: PR.enc_pre(
                [W0, W1], self.cfg, self.comm, self.kern, self.t, h0_, e1, dict(st_, **ints), stores_of(svals),
                tag=f"p{nb}"), b.W[0], b.W[1], h0, emb[0], std, *sv)
            if PR.DBG:  # (DSV41CP_DBG) per-sublayer outputs of the sub-chunk, by (s0, nb, program)
                self._dbg_out = getattr(self, "_dbg_out", {}); self._dbg_out[(s0, nb, "pre")] = (pos, dbg)  # noqa: E702
            for gi, (a_, z_) in enumerate(PR.GROUPS):
                Ws = b.W[a_:z_]
                if self.single:  # Hy4 way: write, gather the live pieces (program outputs), then the 6 layers
                    carry = b._run(f"cp_kvsrc{a_}_{nb}", lambda W_, h_, pre_, e_, st_, *svals, a_=a_, ints=ints:
                                   PR.enc_kvsrc(W_, a_, self.cfg, self.comm, self.kern, self.t, h_, pre_,
                                                dict(st_, **ints), stores_of(svals), emb=e_ if a_ == 14 else None),
                                   b.W[a_], h, pre, emb[1], std, *sv)
                    if gi in FUSE_GG and self.cbuf is not None and "tiles2" not in self.cbuf:  # fusion test
                        cb = self.cbuf

                        def fused(Ws_, h_, pre_, e_, st_, c2, k2, *svals, a_=a_, gi=gi, ints=ints):
                            stx, svx = dict(st_, **ints), stores_of(svals)
                            from dsv41cp import attn as A
                            from dsv41pf import ops as _ops
                            _ops.set_ident(stx.get("ident"))
                            comp_, keys_ = A.gather_comp2(gi, stx, self.comm, self.kern, svx, tag=f"q{gi}",
                                                          bufs={"comp2": c2, "keys2": k2})
                            return PR.enc_group(Ws_, a_, self.cfg, self.comm, self.kern, self.t, h_, pre_, stx, svx,
                                                emb=e_ if a_ == 14 else None, tag=f"g{a_}_{nb}", comp=comp_, keys=keys_)
                        h, pre, _ = b._run(f"cp_gS{a_}_{nb}_{cp}_{pc}", fused, Ws, h, pre, emb[1], std, cb["comp2"],
                                           cb["keys2"], *sv)
                        carries.append(carry)
                        continue
                    if self.cbuf is not None:
                        cb = self.cbuf
                        sg = {k: std[k] for k in ("cmp2_ctx", "idx2_ctx", "live_pieces", "kvalid2")}  # chunk-shape free
                        if "tiles2" in cb:  # READ8: the IDX2 tile buffer is a program input too
                            b._run(f"cp_gatB{gi}_{cp}_{pc}", lambda st_, c2, k2, t2, *svals, gi=gi, ints=ints: PR.enc_gather(
                                gi, self.comm, self.kern, dict(st_, **ints), stores_of(svals), tag=f"q{gi}",
                                bufs={"comp2": c2, "keys2": k2, "tiles2": t2}), sg, cb["comp2"], cb["keys2"], cb["tiles2"], *sv)
                        else:
                            b._run(f"cp_gatB{gi}_{cp}_{pc}", lambda st_, c2, k2, *svals, gi=gi, ints=ints: PR.enc_gather(
                                gi, self.comm, self.kern, dict(st_, **ints), stores_of(svals), tag=f"q{gi}",
                                bufs={"comp2": c2, "keys2": k2}), sg, cb["comp2"], cb["keys2"], *sv)
                        comp, keys = cb["comp2"], cb["keys2"]
                    else:
                        comp, keys = b._run(f"cp_gat{gi}_{cp}_{pc}", lambda st_, *svals, gi=gi, ints=ints: PR.enc_gather(
                            gi, self.comm, self.kern, dict(st_, **ints), stores_of(svals), tag=f"q{gi}"), std, *sv)
                    h, pre, _, *dbg = b._run(
                        f"cp_grpS{a_}_{nb}_{cp}" + ("_dbg" if PR.DBG else ""),
                        lambda Ws_, h_, pre_, e_, st_, comp_, keys_, *svals, a_=a_, ints=ints: PR.enc_group(
                            Ws_, a_, self.cfg, self.comm, self.kern, self.t, h_, pre_, dict(st_, **ints),
                            stores_of(svals), emb=e_ if a_ == 14 else None, tag=f"g{a_}_{nb}",
                            comp=comp_, keys=keys_), Ws, h, pre, emb[1], std, comp, keys, *sv)
                    carries.append(carry)
                    if PR.DBG:
                        self._dbg_out[(s0, nb, f"g{a_}")] = (pos, dbg)
                    continue
                h, pre, carry = b._run(
                    f"cp_grp{a_}_{nb}_{cp}",
                    lambda Ws_, h_, pre_, e_, st_, *svals, a_=a_, ints=ints: PR.enc_group(
                        Ws_, a_, self.cfg, self.comm, self.kern, self.t, h_, pre_, dict(st_, **ints),
                        stores_of(svals), emb=e_ if a_ == 14 else None, tag=f"g{a_}_{nb}"),
                    Ws, h, pre, emb[1], std, *sv); carries.append(carry)  # noqa: E702
            if self.nL > 20:
                b._run(f"cp_l20_{nb}", lambda W, h_, pre_, st_, *svals, ints=ints: PR.enc_l20(
                    W, self.cfg, self.comm, h_, pre_, dict(st_, **ints), stores_of(svals)), b.W[20], h, pre, std, *sv)
            st_last, carry_last = (s0, nb), carries
            T_["chunks"].append((s0, nb, round(time.time() - tc, 3)))
        out = {"P": P, "timing": T_}
        if not is_last:
            self._inflight[key] = {"ids": ids}
            th = time.time(); self._work_hints(); T_["hint_s"] = round(time.time() - th, 3)  # noqa: E702 the chunk's programs are queued: host prep of hinted requests overlaps them
            return out
        self._inflight.pop(key, None)
        # the decoder tail (S3) on [tail_start(P), ceil512(P)) from the last sub-chunk's streams
        s0, nb = st_last
        cpt = self.ctx_pages if self.single else T.ctx_bucket(P)
        pct = self.pieces if self.single else 1
        stt = self._tail_st(P, table, s0, nb, dv)
        W = {i: b.W[i] for i in range(20, 40)}
        kt = getattr(self, "kern_tail", None) or self.kern
        gathered = self.cbuf is not None
        if gathered:  # the tail's CMP1 / IDX1 gather as its own context-keyed program, into the persistent buffers
            sgt = {k: stt[k] for k in ("lat_ctx", "idx_ctx", "live_pieces", "vcs")}
            if "tiles1" in self.cbuf:  # READ8: the IDX1 tile buffer is a program input too
                b._run(f"cp_tgat_{cpt}_{pct}", lambda st_, c1, i1, ob, kb, tb: T.gather_context(
                    self.comm, self._kern_into(ob, kb, tb), c1, i1, st_, cpt, pct, tag="tg")[0][:1],
                    sgt, self.stores["cmp1"], self.stores["idx1"], self.cbuf["comp1"], self.cbuf["keys1"],
                    self.cbuf["tiles1"])
            else:
                b._run(f"cp_tgat_{cpt}_{pct}", lambda st_, c1, i1, ob, kb: T.gather_context(
                    self.comm, self._kern_into(ob, kb), c1, i1, st_, cpt, pct, tag="tg")[0][:1],
                    sgt, self.stores["cmp1"], self.stores["idx1"], self.cbuf["comp1"], self.cbuf["keys1"])
        cmp1_in, idx1_in = (self.cbuf["comp1"], self.cbuf["keys1"]) if gathered else (self.stores["cmp1"],
                                                                                       self.stores["idx1"])
        res = T.run_tail(W, b.Wm, self.cfg, self.comm, kt, self.t, h, pre,
                         stt, cmp1_in,
                         idx1_in, ctx_pages=cpt, pieces=pct, ffn=mlp_block, run=nb_run(b._run, nb), gathered=gathered)
        carry_r2 = __import__("dsv41cp.winhead", fromlist=["run"]).run(self, key, table, P, carry_r2e[0] if _enc2_on() else self._carry(carry_last, st_last, P))  # contract v2 win_head (ENC2: picked in-graph)
        if HEAD_DEV:  # DSV41PF_HEAD_DEV=1: final norm + fp32 LM head on device, vocab-sharded (2020 rows a rank) + gather
            if getattr(self, "_head_w", None) is None:
                V = b.cfg["vocab_size"]
                per = V // L.WORLD
                w = b.ck.get("head.weight")[self.rank * per:(self.rank + 1) * per].float().contiguous()
                self._head_w = w.to(self.dev)
                self._head_n = b.ck.get("norm.weight").float().to(self.dev)
            lg = b._run("cp_head_dev", lambda w_, n_, x_: _head_dev(self.comm, w_, n_, x_), self._head_w, self._head_n,
                        res["x_last"].reshape(1, -1))
        th = time.time(); self._work_hints(); out["timing"]["hint_s"] = round(time.time() - th, 3)  # noqa: E702 host prep of queued requests while the device runs this call (before the first sync)
        if self.rank == 0:
            logits = (lg.reshape(-1).float().cpu() if HEAD_DEV else
                      b.head.logits(res["x_last"].reshape(-1).cpu().to(torch.bfloat16)))
            out["logits"] = logits
            from dsv41pf.engine import _sample
            out["first_token"] = _sample(logits, sampling)
            self._small[key] = {"win_tail": res["win_tail"], "dspark_win": res["dspark_win"],
                                "carry_r2": carry_r2.to(self.dev)}
            out["main_hidden"] = res["main_hidden"].cpu()
        if self._fence is not None:
            out["timing"]["fences"] = self._fence.fences
        out["timing"]["s"] = __import__("dsv41cp.kv8", fromlist=["kv8"]).final_check(self, out, round(time.time() - t_start, 3))
        return out

    def _install_fence(self, mode="1"):
        """DSV41CP_FENCE=1: sglang_neuron's program-switch fence (program_fence.wrap_compiled: device drain + host
        meeting of all 64 ranks before every execution whose NEFF differs from the last) around prefill_step and the
        batched finals (batch.prefill_finals checks eng._fence)."""
        from sglang_neuron.model_executor import program_fence as PF
        g = self.D.dist.group.WORLD  # the gloo world group (dsv41pf.dist: init_process_group("gloo"))
        self._fence_enc = mode == "enc"
        if mode in ("stock", "enc"):  # the stock fence (NEFF-keyed meeting); "enc": only the encoder's executions
            fence = PF.ensure_installed(group_fn=lambda: g, programs=2)
            if fence is None:
                raise RuntimeError("DSV41CP_FENCE: program_fence did not install")
            self._fence = fence
            if mode == "stock":
                self.prefill_step = fence.model_call(self.prefill_step)
            if self.rank == 0:
                self.log(f"DSV41CP_FENCE={mode}: stock program_fence (NEFF-keyed) around "
                         f"{'the encoder sub-chunks' if mode == 'enc' else 'prefill_step / batched finals'}")
            return
        meet, how = PF.rank_meeting(g)
        # The platform's meeting key is the NEFF cache key, and our programs are 4 NEFFs a program (the TP
        # coordinate is a Python int: engine.t) -> keys differ across TP ranks by construction and the stock fence
        # raises "out of step" at the first switch. Same drain + meeting, keyed by the switch's sequence number
        # (every rank must switch the same number of times). The stock key needs one NEFF for all 64 ranks (t as a tensor).
        seq = [0]

        def meet_seq(key, _m=meet):
            seq[0] += 1
            _m(seq[0])
        fence = PF.ProgramSwitchFence(None, meet_seq)
        PF.install_hook(fence)
        self._fence = fence
        self.prefill_step = fence.model_call(self.prefill_step)
        if self.rank == 0:
            self.log(f"DSV41CP_FENCE on: program_fence (drain + meeting {how}, keyed by switch sequence) around prefill_step / batched finals")

    def _carry(self, carries, st_last, P: int):
        """carry_r2 [3, 1, 1024] fp32 (every rank; rank 0 keeps it): the kv-source compressors' (kv, score) row of
        position P - 1 when P is odd (its pair is incomplete), zeros when P is even (dsv41pf: take_rows of ctx carry).
        The rank holding P - 1 among the last sub-chunk's residual rows broadcasts its rows (a CPU gloo broadcast)."""
        out = torch.zeros(3, 1, 1024, dtype=torch.float32)
        if P % 2 == 0 or not carries:
            return out
        from dsv41pf.layout import StepLayout

        s0, nb = st_last
        lay = StepLayout(nb, L.BLOCK, L.CP, L.TP)
        g = int(lay.row_of_off[P - 1 - s0])
        owner, local = g // lay.R, g % lay.R
        if self.rank == owner:
            out = torch.stack([c[local:local + 1].float().cpu() for c in carries])
        if self.D is not None:
            self.D.dist.broadcast(out, src=owner)
        return out

    def _warm_serving(self, lengths=None, chunk: int = 16384):
        """Load every program before serving (all ranks, same call): one cold request a length, as SGLang-like chunk
        calls of `chunk` tokens into scratch pool pages, so every encoder sub-chunk bucket (512 .. 16384), every
        context bucket (16 .. maxp pages) and every tail bucket is compiled / loaded; the scratch pages are then
        zeroed (no state kept). Default lengths: the sub-chunk buckets' short requests plus one request a context
        bucket up to the pool / maxp."""
        if self.stub:
            return {}
        import numpy as np

        if lengths is None and self.single:  # one context bucket: every encoder sub-chunk bucket (512 .. 16384) and
            lengths = [300, 1000, 1400, 2000, 2400, 3000, 3100, 6000, 10000, 20000, 40000]  # every tail size (512 .. 3584)
            if os.environ.get("DSV41CP_FEW_BUCKETS", "1") == "1":  # buckets {2048, 16384} + the 4096 tail chunk
                lengths = [300, 3000, 20000, 40000]
                if SMALL_FINAL:  # A1: 300 -> 2048 (S = 0), 3000 -> 4096 (S = 0), 17384 -> 2048 (S > 0), 20000 -> 4096 (S > 0)
                    lengths = lengths + [17384]
        if lengths is None:
            cap = min(self.maxp, (self.pages - 1) * L.GRANULE)
            lengths = [300, 1000, 2000, 4000, 8000, 16000, 20000]
            b = 16
            while b * L.GRANULE * 2 <= cap:
                b *= 2
                lengths.append(b * L.GRANULE - 1000)
        rng = np.random.default_rng(0)
        out = {}
        for P in sorted({int(x) for x in lengths if 0 < int(x) <= min(self.maxp, (self.pages - 1) * L.GRANULE)}):
            ids = rng.integers(1000, 100000, size=P).tolist()
            table = (np.arange(-(-P // L.GRANULE)) + 1).astype(np.int32)
            t0 = time.time()
            S = 0
            while True:
                n = min(chunk, P - S)
                last = S + n >= P
                self.prefill_step(ids[S:S + n], None, table, S, last, key="__warm", ids_full=ids[:S + n])
                if last:
                    break
                S += n
            self.release("__warm")
            out[P] = round(time.time() - t0, 1)
            self.log(f"warm_serving: P={P} {out[P]} s")
        for v in (__import__("dsv41cp.batch", fromlist=["warm"]).warm(self, out) or self.stores.values()):  # noqa: E501 DSV41CP_BATCH_FINALS: also trace / load the batched variants (dsv41cp/batch.py)
            v.zero_()
        return out

    def _kern_into(self, ob, kb, tb=None):
        """kern whose tail gathers write into the given (persistent, explicitly passed) buffers."""
        ex = self.kern.extras
        k = copy.copy(self.kern)
        k.extras = dict(ex)
        if tb is not None:  # READ8: IDX1 tiles gathered into tb (logical tile order), then the fp8 keys into kb
            k.extras["tail_key_gather8"] = lambda loc, live, pieces, vcs, tag="t": ex["idx_read8"](
                ex["key_into"](loc, live, pieces, 1, tb, tag), vcs, kb, L.BLOCK)
        k.extras["tail_ctx_gather"] = lambda loc, live, pieces, tag="t": ex["ctx_into"](loc, live, pieces, ob, tag)
        k.extras["tail_key_gather"] = lambda loc, live, pieces, tag="t": ex["key_into"](loc, live, pieces, L.BLOCK,
                                                                                        kb, tag)
        return k
