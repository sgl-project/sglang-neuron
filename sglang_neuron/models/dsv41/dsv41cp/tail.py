# SPDX-License-Identifier: Apache-2.0
"""S3: the DSv4.1 decoder tail (L20..39, exact) and the DSpark capture on the dsv41cp (Hy4 TP4 x CP16) layout.

THE TAIL STEP. After the last chunk's encoder (L0..19 and L20's ratio-1 compressor, which writes CMP1 / IDX1 of every
position, S2), the decoder layers run on positions [T0, T0 + n) only: n = 3584 always (one program shape),
T0 = max(0, ceil512(P) - 3584) (a 512 multiple at or below P - 3073; see tail_plan). The step is dealt like a chunk (32-token blocks round-robin over the
CP indices, residual rows over the TP group); since T0 and the chunk start S are 512 multiples, a position keeps its
CP index: the tail's CP rows are the chunk's CP rows [off, off + n / 16), off = (T0 - S) / 16, so the tail streams are
a TP all-gather of the chunk's residual streams and a row pick (tail_streams). The window has no prior (the first rows
are approximate; 20 x 127 + 128 <= 2688 rows make the last 128 positions exact through L39).

THE CONTEXT (once a tail, reused by the 20 layers):
  * CMP1 rows: the request's pages of this rank's store ([ctx_pages * 8, 512]) gathered over CP then TP, in pieces
    (kernels/tail_gather.tail_ctx_gather; without it one piece: tp_gather(cp_gather(local))): [pieces, TP, CP,
    ctx_pages / pieces, 8] rows. The indexers select logical positions; TailKern remaps the 512 compressed slots of
    sel to context rows (context_row) before the unchanged sparse_attn kernel, which reads any row order.
  * IDX1 keys: CP-gathered in logical order (tail_key_gather; else the XLA reorder), zero at positions >= P: the
    dsv41pf tail_index / tail_cand kernels read them unchanged (Kp = ctx_pages * 512 >= 8192, ctx_pages >= 16).
The window KV of each layer is its world-order gather (ops.kv_gather: Hy4's CP-then-TP piece gather, or XLA
cp_gather(tp_gather)), a per-step buffer. No all-to-all, no world all-reduce.

OUTPUTS (rank-replicated small tensors, every rank computes the same): the final hc_pre row of P - 1 (the head's
input), the decoder windows win_tail [20, 128, 512] and the DSpark windows dspark_win [3, 128, 512] of positions
P - 128 .. P - 1, main_hidden [3, 5120] (mean over hc of the inputs of L37 / 38 / 39 at P - 1).

The layer math is dsv41pf's (layer.attn_block with tail=True, programs.tail_group / tail_head), so the tail is the
validated one; only the addressing changes. The FFN is a callable (S2's mlp_block; default dsv41pf ffn_block)."""
from __future__ import annotations

import copy

import torch

from dsv41cp import layout as L
from dsv41cp.ctxmap import context_row, sel_to_context  # noqa: F401
from dsv41pf import layer as LY
from dsv41pf import ops
from dsv41pf.layout import StepLayout

TAIL_GROUPS = ((20, 24), (24, 28), (28, 32), (32, 36), (36, 40))
_SPLIT_MODE = __import__("os").environ.get("DSV41CP_TAIL_SPLIT", "1")  # hang study: 1 = one program a layer (named),
_SPLIT, _OWN = _SPLIT_MODE == "1", _SPLIT_MODE in ("1", "2")  # 2 = the 4-layer groups, each its own traced program
# split: hand the residual h between the per-layer programs in fp32 (= what XLA keeps inside one multi-layer program,
# where hc_post's bf16 round + the next hc_front's .float() fold away), not re-rounded to bf16 at every boundary
_F32 = __import__("os").environ.get("DSV41CP_TAIL_SPLIT_F32", "0") == "1"
if _SPLIT:
    TAIL_GROUPS = ((20, 24),) + tuple((i, i + 1) for i in range(24, 40))
MIN_CTX_PAGES = 16  # the tail kernels' key scan: >= 2 segments of >= 4096 keys


# ---- host: the plan and a rank's step inputs -------------------------------------------------------------------------
TAIL_N = 3584  # the ONE tail step size (every tail program compiles once): 7 x 512


def tail_plan(P: int) -> tuple:
    """(T0, n) of the tail step of a request of P tokens: n = TAIL_N always, T0 = max(0, ceil512(P) - TAIL_N) (a 512
    multiple). P >= TAIL_N: P - T0 >= TAIL_N - 511 = 3073 >= layout.TAIL (2688) rows, so the last 128 positions are
    exact through L39; P < TAIL_N: T0 = 0 and the rows >= P are padding (real 0, never selected: bound = p < P)."""
    T0 = max(0, -(-P // L.GRANULE) * L.GRANULE - TAIL_N)
    return __import__("dsv41cp.btail", fromlist=["plan"]).plan(P, T0, TAIL_N)  # S1 (dsv41cp/btail.py, DSV41CP_BOUNDED_TAIL); same line


def ctx_bucket(P: int, buckets=None) -> int:
    """Context pages of the tail's gathers: the smallest bucket (pages) holding P, >= MIN_CTX_PAGES."""
    need = max(MIN_CTX_PAGES, -(-P // L.GRANULE))
    if buckets is None:
        b = MIN_CTX_PAGES
        while b < need:
            b *= 2
        return b
    return next(b for b in sorted(buckets) if b >= need)


def _rows(tab, pos):
    return tab[0][pos].contiguous(), tab[1][pos].contiguous()


def tail_inputs(rank: int, P: int, rope: dict, table, *, chunk_start: int, chunk_n: int, ctx_pages: int,
                pieces: int = 1, block: int = L.BLOCK) -> dict:
    """This rank's st of the tail step (host tensors). rope: {"base", "comp": (cos, sin) [maxp, 32]} (dsv41pf
    engine.rope); table [>= ctx_pages] int: the request's pool pages; the last chunk covers [chunk_start, + chunk_n).
    Keys (beyond dsv41pf's attention st): from_chunk [R] i64 (the tail residual rows among the chunk's TP-gathered
    CP rows), lat_ctx [ctx_pages 8] / idx_ctx [ctx_pages 32] i64 (store rows of the request's pages), vcs [1] i32 (=
    P), live_pieces [1] i32, tail_rows [128] i64 (window-buffer rows of P-128 .. P-1), last_owner [1] i64 / last_take
    [1] i64 (the rank holding P - 1 and its residual row there; 0 elsewhere). The FFN's st keys are the caller's."""
    T0, n = tail_plan(P)
    if chunk_start % L.GRANULE or not (chunk_start <= T0 and T0 + n <= chunk_start + chunk_n):
        raise ValueError(f"the last chunk [{chunk_start}, +{chunk_n}) does not hold the tail [{T0}, +{n}) (P {P}): "
                         "rerun the tail rows' encoder first")
    if pieces < 1 or ctx_pages % pieces or ctx_pages * L.GRANULE < P:
        raise ValueError(f"context bucket {ctx_pages} pages / {pieces} pieces for P {P}")
    lay = __import__("dsv41cp.btail", fromlist=["plan"]).layout(n, block, T0)  # StepLayout(n, block, CP, TP); S1: the rotated dealing (btail.RotLayout)
    c, t = L.coords(rank)
    res = lay.res_off[rank]
    pos = T0 + res
    posQ = T0 + lay.cp_off[c]
    st = {}
    st["cos_b"], st["sin_b"] = _rows(rope["base"], pos)
    st["cos_c"], st["sin_c"] = _rows(rope["comp"], pos)
    st["cosQ_b"], st["sinQ_b"] = _rows(rope["base"], posQ)
    st["cosQ_c"], st["sinQ_c"] = _rows(rope["comp"], posQ)
    st["real"] = (pos < P).float()
    st["ident"] = torch.arange(max(n, 256), dtype=torch.int64)
    st["win_rows"] = __import__("dsv41cp.bounded", fromlist=["bound"]).bound(lay.window_rows(rank, prior=False), pos, P)  # noqa: E501 DSV41CP_BOUNDED_REPLAY (dsv41cp/bounded.py); same line (source lines are in the HLO)
    st["qbound1"] = pos.to(torch.int32)
    st["from_chunk"] = __import__("dsv41cp.btail", fromlist=["plan"]).from_chunk(lay, rank, T0, chunk_start, t)  # off: (T0 - chunk_start) // CP + t R + arange(R)
    pages = torch.as_tensor(table, dtype=torch.int64).reshape(-1)[:ctx_pages].clamp(min=0)
    if pages.numel() < ctx_pages:
        pages = torch.cat([pages, torch.zeros(ctx_pages - pages.numel(), dtype=torch.int64)])
    st["lat_ctx"] = (pages[:, None] * L.WIN_SUB + torch.arange(L.WIN_SUB)[None]).reshape(-1)
    st["idx_ctx"] = (pages[:, None] * L.BLOCK + torch.arange(L.BLOCK)[None]).reshape(-1)
    st["vcs"] = torch.tensor([P], dtype=torch.int32)
    ptok = ctx_pages * L.GRANULE // pieces
    st["live_pieces"] = torch.tensor([max(1, -(-P // ptok))], dtype=torch.int32)
    want = ((torch.arange(P - L.WIN, P) if P >= L.WIN else torch.arange(L.WIN) % P) - T0).clamp(min=0)  # P < 128: rows [0, P) = positions 0..P-1 (the push convention; fix)
    st["tail_rows"] = (L.WIN + lay.row_of_off[want]).to(torch.int64)
    g = lay.row_of_off[P - 1 - T0]
    st["last_owner"] = torch.tensor([int(g) // lay.R], dtype=torch.int64)
    st["last_take"] = torch.tensor([int(g) % lay.R if int(g) // lay.R == rank else 0], dtype=torch.int64)
    return st


# ---- graph: collectives and kernels as dsv41pf's layer code wants them ---------------------------------------------
class TailComm:
    """dsv41pf.layer.attn_block's comm on the TP x CP groups: tp_gather / tp_scatter as given, world_gather = CP
    all-gather of the TP all-gather (rank-major = world order); `base` needs tp_gather(x, dim), tp_scatter(x),
    cp_gather(x, dim) and single."""

    def __init__(self, base):
        self.base = base
        self.tp = getattr(base, "tp", L.TP)
        self.cp = getattr(base, "cp", L.CP)

    @property
    def single(self):
        return self.base.single

    def tp_gather(self, x, dim=0):
        return self.base.tp_gather(x, dim)

    def tp_scatter(self, x):
        return self.base.tp_scatter(x)

    def cp_gather(self, x, dim=0):
        return self.base.cp_gather(x, dim)

    def world_gather(self, x, dim=0):
        """World order (rank-major): the base's world all-gather (the MoE's, as Hy4) if it has one, else the CP
        all-gather of the TP all-gather."""
        if self.single:
            return x
        if hasattr(self.base, "world_gather"):
            return self.base.world_gather(x, dim)
        return self.base.cp_gather(self.base.tp_gather(x, dim), dim)

    def world_sum(self, x):
        raise RuntimeError("dsv41cp tail: no world all-reduce")

    def __getattr__(self, name):  # world_scatter (the MoE's reduce-scatter), cp_pg, ...
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)


class CPComm(LY.Comm):
    """dsv41pf's functional collectives plus the CP group's all-gather (the TP x CP process groups)."""

    def cp_gather(self, x, dim=0):
        return self._gather(self.cp_pg, x, dim)


class TailKern:
    """kern with attention reading the gathered context (the compressed slots of sel remapped: sel_to_context) and,
    when extras has the runtime-bounded indexers (kernels/tail_index_cp: "tail_index_rt" / "tail_cand_rt"), those
    as "tail_index" / "tail_cand" with the live context vcs and a per-call buffer tag bound."""

    def __new__(cls, kern, ctx_pages: int, pieces: int, vcs=None, tag: str = "tail"):
        k = copy.copy(kern)
        k.extras = dict(kern.extras)
        att = kern.attention or LY.attention_torch

        def attention(q, win, comp, sel, *a):
            return att(q, win, comp, sel_to_context(sel, ctx_pages, pieces), *a)

        k.attention = attention
        n = [0]
        if "tail_index_rt" in k.extras:
            ti = k.extras["tail_index_rt"]

            def tail_index(q, keys, w, bound):
                n[0] += 1
                return ti(q, keys, w, bound, vcs=vcs, tag=f"{tag}_ti{n[0]}")

            k.extras["tail_index"] = tail_index
        if "tail_cand_rt" in k.extras:
            tc = k.extras["tail_cand_rt"]

            def tail_cand(q, keys, w, bound, cand):
                n[0] += 1
                return tc(q, keys, w, bound, cand, vcs=vcs, tag=f"{tag}_tc{n[0]}")

            k.extras["tail_cand"] = tail_cand
        return k


def gather_context(comm, kern, cmp1, idx1, st, ctx_pages: int, pieces: int, tag: str = "tail"):
    """(context [ctx_pages 512, 512] in context_row order, keys [ctx_pages 512, 128] logical, zero >= P) from this
    rank's CMP1 / IDX1 stores. pieces > 1 needs the NKI gathers (kernels/tail_gather) on the device."""
    loc = L.KV8.comp_get(cmp1.index_select(0, st["lat_ctx"]))  # READ8: the records themselves (sparse_attn_fp8)
    ex = getattr(kern, "extras", {}) or {}
    if L.KV8.READ8 and "tail_key_gather8" in ex and not comm.single:  # FP8 readers: IDX1 tiles -> fp8 keys
        pages = torch.div(st["idx_ctx"].reshape(-1, L.BLOCK)[:, 0], L.BLOCK, rounding_mode="trunc")
        comp = ex["tail_ctx_gather"](loc, st["live_pieces"], pieces, tag=f"{tag}_ctx")
        keys = ex["tail_key_gather8"](idx1.index_select(0, pages), st["live_pieces"], pieces, st["vcs"],
                                      tag=f"{tag}_key")  # zero from vcs (the reader's zero-fill)
        return comp, keys
    kl = idx1.index_select(0, st["idx_ctx"]) if idx1.shape[1] == 128 else L.KV8.idx_get(idx1, st["idx_ctx"], L.BLOCK)
    if comm.single:
        comp, keys = loc, kl
    elif pieces > 1 or (loc.device.type != "cpu" and "tail_ctx_gather" in ex):
        comp = ex["tail_ctx_gather"](loc, st["live_pieces"], pieces, tag=f"{tag}_ctx")
        keys = ex["tail_key_gather"](kl, st["live_pieces"], pieces, tag=f"{tag}_key")
    else:
        comp = comm.tp_gather(comm.cp_gather(loc, 0), 0)
        keys = comm.cp_gather(kl, 0).view(L.CP, ctx_pages, L.BLOCK, -1).transpose(0, 1).reshape(-1, kl.shape[1])
    # zero the keys at >= P IN PLACE (keys may be the engine's persistent gather buffer: no fresh [Kp, 128] tensor;
    # masked_fill, not a multiply: stale rows may hold anything)
    kidx = torch.arange(keys.shape[0], device=keys.device)
    keys.masked_fill_((kidx >= st["vcs"].to(torch.int64).reshape(1))[:, None], 0)
    return comp, keys


def tail_streams(comm, h, pre, st):
    """The tail's residual streams (h [R, 4, D], pre [R, 4]) from the last chunk's (TP gather + row pick)."""
    if comm.single:
        return h.index_select(0, st["from_chunk"]), pre.index_select(0, st["from_chunk"])
    return (comm.tp_gather(h, 0).index_select(0, st["from_chunk"]),
            comm.tp_gather(pre, 0).index_select(0, st["from_chunk"]))


# ---- graph: the programs ---------------------------------------------------------------------------------------------
def tail_enter(comm, kern, h, pre, st, cmp1, idx1, ctx_pages: int, pieces: int, streams: bool = True,
               gathered: bool = False):
    """Program 1: tail streams (h / pre: the last chunk's residual rows; streams=False: already the tail's) + the
    context gathers. -> h, pre, context, keys, sel [R, 512], cand [R, 2048].
    gathered=True: cmp1 / idx1 ARE the gathered context / keys already (the engine's own gather program into its
    persistent buffers, keys zero at >= P): no gather here (no gather scratch in this program); returned as given."""
    comm = TailComm(comm) if not isinstance(comm, TailComm) else comm
    ops.set_ident(st.get("ident"))
    if streams:
        h, pre = tail_streams(comm, h, pre, st)
    if gathered:
        comp, keys = cmp1, idx1
    else:
        comp, keys = gather_context(comm, kern, cmp1, idx1, st, ctx_pages, pieces)
    R = h.shape[0]
    sel = torch.full((R, 512), -1, dtype=torch.int32, device=h.device)
    cand = torch.full((R, 2048), -1, dtype=torch.int32, device=h.device)
    return h, pre, comp, keys, sel, cand


def tail_group(Ws, role0, cfg, comm, kern, t, h, pre, st, comp, keys, sel, cand, *, ctx_pages: int, pieces: int,
               ffn=None, capture=False):
    """Decoder layers role0 .. role0 + len(Ws) - 1 on the tail rows (role0 20: the candidate source). Returns h, pre,
    sel, cand, wins [len(Ws)] ([128, 512] of P-128 .. P-1), captured mean-hc inputs [R, 15360] fp32 (capture: the
    group 36..39) or None."""
    comm = TailComm(comm) if not isinstance(comm, TailComm) else comm
    kern = TailKern(kern, ctx_pages, pieces, vcs=st.get("vcs"), tag=f"tail{role0}")
    ffn = ffn or LY.ffn_block
    ops.set_ident(st.get("ident"))
    ctx = {"comp1": comp, "idxk1": keys, "sel": sel, "cand": cand}
    wins, cap = [], []
    for j, W in enumerate(Ws):
        L_ = role0 + j
        if capture and (j >= 1 or len(Ws) == 1):
            cap.append(LY.rb(h.float().mean(1)))
        h, pre, wb = LY.attn_block(W, L_, cfg, h, pre, st, comm, kern, ctx, t, tail=True); _cmask_after(L_, cfg, ctx)  # noqa: E702 (CMASK_ONCE: the L24-36 candidate mask, built once after L20)
        wins.append(wb.index_select(0, st["tail_rows"]))
        LY._BL_TAIL[0] = True  # DSV41PF_BL_ORDER=tail: the block list after the dispatch all-gather (dsv41pf.layer)
        try:
            h, pre = ffn(W, L_, cfg, h, pre, st, comm, kern, t)
        finally:
            LY._BL_TAIL[0] = False
    return h, pre, ctx["sel"], ctx["cand"], wins, (torch.cat(cap, -1) if capture else None)


def tail_head(Wm, cfg, comm, t, h, pre, st, mh):
    """After L39: (x_last [1, D] the hc_pre row of P - 1, dwin [3, 128, 512] the DSpark window KV of P-128 .. P-1,
    mh_last [1, 15360] fp32 main_hidden of P - 1); the same on every rank. mh [R, 15360] fp32 from tail_group."""
    comm = TailComm(comm) if not isinstance(comm, TailComm) else comm
    ops.set_ident(st.get("ident"))
    R = h.shape[0]
    x = ops.hc_pre(h, pre).index_select(0, st["last_take"])
    m = mh.index_select(0, st["last_take"])
    if not comm.single:
        x = comm.world_gather(x, 0).index_select(0, st["last_owner"])
        m = comm.world_gather(m, 0).index_select(0, st["last_owner"])
        mhQ = comm.tp_gather(mh.to(torch.bfloat16), 0)  # [Q, 15360]; reference: main_proj(bf16 main_hidden)
    else:
        mhQ = mh.to(torch.bfloat16)
    mx = ops.linear_q(mhQ, Wm["main_proj"])  # [Q, 5120 / tp]
    if not comm.single:
        mx = comm.tp_gather(mx, 1)
    mx = ops.rmsnorm(mx, Wm["main_norm"])
    if not comm.single:
        mx = mx[t * R:(t + 1) * R] if isinstance(t, int) else mx.index_select(0, t * R + torch.arange(R, device=mx.device))
    rows = st["tail_rows"] - L.WIN
    kvs = []
    for j in range(3):
        kv = ops.rmsnorm(ops.linear_q(mx, Wm[f"wkv{j}"]), Wm[f"kv_norm{j}"])
        kv = LY.act_quant_fq(ops.rope(kv, st["cos_b"], st["sin_b"]))
        kvs.append(ops.kv_gather(comm, kv).index_select(0, rows))
    return x, torch.stack(kvs), m


def _f32_h(out, f32):
    return (out[0].float(),) + tuple(out[1:]) if f32 else out


def run_tail(W, Wm, cfg, comm, kern, t, h, pre, st, cmp1, idx1, *, ctx_pages: int, pieces: int = 1, ffn=None,
             run=None, streams=True, gathered=False):
    """The whole tail on one rank (eager, or each program through run(name, fn, *args) -> fn(*args)). W: the layer
    weights by layer index (20..39). Returns {"x_last", "win_tail" [20, 128, 512], "dspark_win" [3, 128, 512],
    "main_hidden" [3, 5120] fp32}."""
    run = run or (lambda name, fn, *a: fn(*a))
    h, pre, comp, keys, sel, cand = run(f"tail_enter_{ctx_pages}_{pieces}",
                                        lambda *a: tail_enter(comm, kern, *a, ctx_pages, pieces, streams, gathered),
                                        h, pre, st, cmp1, idx1)
    wins, mh = [], None
    for gi, (a, b) in enumerate(TAIL_GROUPS):
        Ws = [W[i] for i in range(a, b)]
        cap = a == 36 if not _SPLIT else a >= 37
        # fp32 out of every layer program inside a former 4-layer group; bf16 where a 4-layer program ended (L23, 27,
        # 31, 35, 39 -> as before), so the split computes what the 4-layer programs computed
        f32 = _SPLIT and _F32 and a >= 24 and b not in (28, 32, 36, 40)
        h, pre, sel, cand, wb, m = run(
            f"tail_cp{gi == 0}{cap}{len(Ws)}_{ctx_pages}_{pieces}" + (f"_L{a}" if _OWN else "") + ("f" if f32 else ""),
            lambda Ws, *x, role=a, cap=cap, f32=f32: _f32_h(tail_group(Ws, role, cfg, comm, kern, t, *x,
                                                                         ctx_pages=ctx_pages, pieces=pieces, ffn=ffn,
                                                                         capture=cap), f32),
            Ws, h, pre, st, comp, keys, sel, cand)
        wins += list(wb)
        if cap:
            mh = m if mh is None or not _SPLIT else torch.cat([mh, m], -1)
    x, dwin, m = run("tail_cp_head", lambda Wm_, *x: tail_head(Wm_, cfg, comm, t, *x), Wm, h, pre, st, mh)
    return {"x_last": x, "win_tail": torch.stack(wins), "dspark_win": dwin,
            "main_hidden": m.float().reshape(3, -1)}



def _cmask_after(L_, cfg, ctx):
    """DSV41CP_CMASK_ONCE (4.16 item 1): after the candidate source layer (L20) replace ctx["cand"] (block ids) by the
    prebuilt candidate mask (kernels/tail_index_cp.cand_mask), which the L24 / 28 / 32 / 36 scans take instead of
    building it each (the mask travels between the split tail programs in the cand slot)."""
    from dsv41cp.kernels import tail_index_cp as TIC
    c = ctx["cand"]
    if TIC.CMASK_ONCE and L_ == cfg["candidate_source_layer"] and c.dtype == torch.int32 and c.device.type != "cpu":
        ctx["cand"] = TIC.cand_mask(c, ctx["idxk1"].shape[0])
