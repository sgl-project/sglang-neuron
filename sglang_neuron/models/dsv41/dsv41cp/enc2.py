"""ENC2 (DSV41CP_ENC2=1): the encoder sub-chunk as 3 NEFFs / 4 executions (Hy4 _CPStep
pattern, hy4pf/serve/runtime.py:376-452):

  cp_e2pre{nb}_{cp}         window ids + embedding (vocab shard, world reduce-scatter) + Engram L1 / L14 rows on device
                            (kernels/engram_pf.py + world reduce-scatter) + L0 + L1           -> h, pre, emb14
  cp_e2grp{nb}_{cp}_{pc}    run for G2 AND G8 (one NEFF: weights, the group's 8 stores and its KV8 counter are inputs):
                            kv-source records + CMP2 / IDX2 live-piece gather into cbuf + the group's 6 layers
  cp_e2g14{nb}_{cp}_{pc}    Engram L14 + the same group body (L14-19) + L20 compressor records (cmp1 / idx1) +
                            carry_own / carry_r2 (owner row picked in-graph: no .cpu() / gloo broadcast)

Hand-over to the decoder: h, pre (StepLayout(nb) rows), st_last on the host, carry_own
[K, 3, 1, 1024] fp32 (this rank's row or zeros) and, for today's tail in this tree, carry_r2 [K, 3, 1, 1024] (the
owner's row, world-gathered in g14). K = 2 slots (batched finals: 2 members; a single final uses slot 0).

The host per sub-chunk uploads only token ids (idsx) and the row -> id index (erow / ereal / emask, O(nb) int math, also
covers batched segments); no embedding / Engram host work. Switches: DSV41CP_ENC2_NOREUSE=1 (G8 its own program, the
reuse check), DSV41CP_ENC2_GCHECK=1 (rank 0: FX graphs of G2 and G8 captured before the first compile and compared)."""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from dsv41cp import layout as L

ON = os.environ.get("DSV41CP_ENC2", "1") == "1"
NOREUSE = os.environ.get("DSV41CP_ENC2_NOREUSE", "0") == "1"
# the TP coordinate as tensors (Hy4 runtime.py:261, 423): one NEFF a program for all 64 ranks (the stock fence's key,
# compile 4 -> 1 variant). e2_trows [R] = t R + arange(R) (LY._my_rows_of_heads), e2_theads [16] = 16 t + arange(16)
# (LY._heads_of_rows): index_select of the same rows / heads the static narrow takes. DSV41CP_ENC2_TINT=1: Python int t.
TTENSOR = os.environ.get("DSV41CP_ENC2_TINT", "0") != "1"
# With L20's compressor folded into cp_e2g14 the L20 records (cmp1 / idx1) were the ONLY stores
# not bitwise vs today at 16384 (L0-19 all bitwise). With the A1 NKI L20 pre (programs._l20_pre_nki: both GEMMs in
# linear_kernel, norms in rmsnorm_rows_kernel; active whenever layer.FIX_ROWS) the folded L20 is bitwise (over
# 7 prompts, every store, logits and small regions bitwise vs today) -> default folded (4 executions / 3 NEFFs).
# DSV41CP_ENC2_L20IN=0: the records in today's own program cp_l20_{nb} (+1 launch; needed when FIX_ROWS is 0).
L20IN = os.environ.get("DSV41CP_ENC2_L20IN", "1") == "1"
GCHECK = os.environ.get("DSV41CP_ENC2_GCHECK", "0") == "1"
# DSV41CP_ENC2_EGCHECK=1 (debug): the prologue also returns h0 / the two Engram row sets; the engine compares them with
# today's host rows (engine._host_rows) bitwise on every rank (log ENC2_EGCHECK)
EGCHECK_OVERRIDE = [None]  # tests: per call (setenv while the Neuron runtime thread calls getenv segfaults)


def egcheck_on() -> bool:
    if EGCHECK_OVERRIDE[0] is not None:
        return EGCHECK_OVERRIDE[0]
    return os.environ.get("DSV41CP_ENC2_EGCHECK", "0") == "1"


EGCHECK = egcheck_on()  # (read per call: egcheck_on(); tests may toggle it)
PAD_ID = 2  # engram pad (raw id; engram_dev.PAD_ID)
NX = 64  # idsx slack past nb (3 look-back ids per segment)
K = 2  # carry slots


# ---------------------------------------------------------------- host side ----------------------------------------
_WOFF = {}


def world_off(nb: int) -> np.ndarray:
    if nb not in _WOFF:
        from dsv41pf.layout import StepLayout
        _WOFF[nb] = StepLayout(nb, L.BLOCK, L.CP, L.TP).world_off.numpy().astype(np.int64)
    return _WOFF[nb]


def host_rows(nb: int, rank: int, segs):
    """segs: [(base, S, n, P, ids)] chunk offsets [base, base + n) hold true positions [S, S + n) of a request of P
    tokens (ids: its full token ids, len >= min(P, S + n)). -> idsx [nb + NX] i32, erow [nb] i64 (world order: the
    index into idsx of the row's position clamped to P - 1, as host engram_hashes(ids, min(pos, P - 1))), ereal [nb]
    i32 (pos < P: embedding token, else token 0), emask [R, 1] bf16 (this rank's rows that have Engram rows)."""
    off = world_off(nb)
    idsx = np.zeros(nb + NX, dtype=np.int32)
    erow = np.full(nb, 3, dtype=np.int64)
    ereal = np.zeros(nb, dtype=np.int32)
    has = np.zeros(nb, dtype=bool)
    k0 = 0
    for base, S, n, P, ids in segs:
        assert S < P, (S, P)
        q = S - 3 + np.arange(n + 3)
        blk = np.zeros(n + 3, dtype=np.int64)
        ok = (q >= 0) & (q < P)
        blk[ok] = np.asarray(ids, dtype=np.int64)[q[ok]]
        blk[q < 0] = PAD_ID
        idsx[k0:k0 + n + 3] = blk
        m = (off >= base) & (off < base + n)
        rel = off[m] - base
        erow[m] = k0 + 3 + np.minimum(rel, P - 1 - S)
        ereal[m] = (S + rel < P).astype(np.int32)
        has[m] = True
        k0 += n + 3
    assert k0 <= nb + NX, (k0, nb)
    R = nb // L.WORLD
    t = rank % L.TP
    tv = {"e2_trows": torch.arange(t * R, (t + 1) * R, dtype=torch.int64),
          "e2_theads": torch.arange(t * 16, (t + 1) * 16, dtype=torch.int64)} if TTENSOR else {}
    emask = torch.from_numpy(has[rank * R:(rank + 1) * R].astype(np.float32)).to(torch.bfloat16).reshape(R, 1)
    return {"e2_idsx": torch.from_numpy(idsx), "e2_erow": torch.from_numpy(erow), "e2_ereal": torch.from_numpy(ereal),
            "e2_emask": emask, **tv}


def carry_sel(nb: int, rank: int, members):
    """members: [(s0, P)] (<= K; s0 = the chunk start the request's rows are addressed from) -> csel [K] i64 (local
    row of P - 1 on its owner), cmine [K, 1, 1] fp32 (1 on the owner when P is odd), cown [K] i64 (owner rank)."""
    from dsv41pf.layout import StepLayout
    lay = StepLayout(nb, L.BLOCK, L.CP, L.TP)
    csel = np.zeros(K, dtype=np.int64)
    cmine = np.zeros((K, 1, 1), dtype=np.float32)
    cown = np.zeros(K, dtype=np.int64)
    for j, (s0, P) in enumerate(members):
        if P % 2 == 0 or not 0 <= P - 1 - s0 < nb:
            continue
        g = int(lay.row_of_off[P - 1 - s0])
        owner, local = g // lay.R, g % lay.R
        csel[j], cown[j] = local, owner
        cmine[j] = float(rank == owner)
    return {"e2_csel": torch.from_numpy(csel), "e2_cmine": torch.from_numpy(cmine), "e2_cown": torch.from_numpy(cown)}


# ---------------------------------------------------------------- device state --------------------------------------
def init(eng):
    """Device-resident prologue inputs (once): this rank's embed vocab rows, the Engram hash constants (dsv41gk
    engram_dev.gk_inputs) and table shards (64-way contiguous rows, +2.95 GiB), the per-group KV8 counters."""
    import dsv41cp._gk.engram_dev as ED  # vendored: no dsv41gk needed on the node

    from dsv41pf.kernels import _wrap
    from dsv41cp.kernels.engram_pf import engram_decode_kernel, engram_rows_kernel
    t0 = time.time()
    dev, rank = eng.dev, eng.rank
    V = eng.cfg["vocab_size"]
    per = V // L.WORLD
    assert per * L.WORLD == V
    em = eng.base.tables.embed  # [V, 10240] uint8 (bf16 rows), as host embed_rows
    rows = np.ascontiguousarray(em[rank * per:(rank + 1) * per])
    eng._e2_embed = torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16).reshape(per, -1).to(dev)
    eng._e2_eshift = torch.tensor([rank * per], dtype=torch.int64, device=dev)
    c = ED.gk_inputs(rank, tables=False)
    eg = {k: c[k].to(dev) for k in ("eng_limb0", "eng_limb1", "eng_cc", "eng_pc", "eng_oc", "eng_ic", "eng_sfirst",
                                    "eng_sheld")}
    for li in range(2):
        w, s, a, rpr = ED.shard_memmaps(li, rank)
        for nm, src, wd in (("wt", w, 256), ("st", s, 8)):
            buf = np.zeros((rpr, wd), np.uint8)
            buf[:src.shape[0]] = src
            eg[f"eng_{nm}{li}"] = torch.from_numpy(buf).to(dev)
            del buf
    eng._e2_eg = eg
    eng._e2_krows = _wrap("eg_rows", engram_rows_kernel)
    eng._e2_kdec = _wrap("eg_dec", engram_decode_kernel)
    from dsv41cp import kv8 as K8
    if K8.WIN_ON or K8.CI_ON:
        eng._kv8_grp = [torch.zeros(4, 6, dtype=torch.int32, device=dev) for _ in range(3)]
    eng._e2_dev = {}
    if rank == 0:
        eng.log(f"ENC2 on: device embedding + Engram shards loaded in {time.time() - t0:.0f} s; programs cp_e2pre / "
                f"cp_e2grp (G2 + G8{', NOREUSE' if NOREUSE else ''}) / cp_e2g14 a sub-chunk")


EG_KEYS = ("eng_limb0", "eng_limb1", "eng_cc", "eng_pc", "eng_oc", "eng_ic", "eng_sfirst", "eng_sheld", "eng_wt0",
           "eng_st0", "eng_wt1", "eng_st1")


# ---------------------------------------------------------------- programs (pure functions of tensors) --------------
def tcoord(eng, st):
    """The TP coordinate the layer functions get: (rows, heads) index tensors (TTENSOR) or the Python int."""
    return (st["e2_trows"], st["e2_theads"]) if "e2_trows" in st else eng.t


def windows(st):
    """(win [nb, 4] i32: col s = the id at the row's (clamped) position - s, pad id below 0; tok [nb] i64: the
    embedding token, 0 past P), world order, from the uploaded ids (graph ops; tests_cp/enc2_host_check.py)."""
    idsx, erow = st["e2_idsx"].to(torch.int64), st["e2_erow"]
    win = torch.stack([idsx.index_select(0, erow - s) for s in range(4)], 1).to(torch.int32)
    tok = torch.where(st["e2_ereal"] > 0, idsx.index_select(0, erow), torch.zeros_like(erow))
    return win, tok


def prologue(eng, Ws, embed, eshift, eg, st, stores, tag):
    """cp_e2pre: (h, pre, emb14 [R, 6144]). st: the sub-chunk's st (+ e2_* keys); eg: EG_KEYS tensors."""
    from dsv41cp import programs as PR
    from dsv41pf import ops
    comm, kern = eng.comm, eng.kern
    ops.set_ident(st.get("ident"))
    win, tok = windows(st)
    # embedding (Hy4 embed_world): this rank's vocab rows, one world reduce-scatter (one non-zero summand a row)
    per = embed.shape[0]
    start = eshift.reshape(())
    mine = (tok >= start) & (tok < start + per)
    rows = embed.index_select(0, torch.where(mine, tok - start, torch.zeros_like(tok)))
    h0 = comm.world_scatter(torch.where(mine[:, None], rows, torch.zeros_like(rows)))  # [R, 5120] bf16
    # Engram: hash + shard gather (NKI), world reduce-scatter (exact), decode (NKI)
    V = eng._e2_krows[2](win.contiguous(), *[eg[k] for k in EG_KEYS])  # [nb, 12672] bf16 small integers
    red = comm.world_scatter(V)  # [R, 12672]
    R = red.shape[0]
    dec = eng._e2_kdec[2](red.reshape(R * 48, 264).contiguous()).reshape(R, 2, 6144) * st["e2_emask"].unsqueeze(1)
    h, pre = PR.enc_pre(Ws, eng.cfg, comm, kern, tcoord(eng, st), h0, dec[:, 0], st, stores, tag=tag)
    if egcheck_on():
        return h, pre, dec[:, 1].contiguous(), h0, dec[:, 0].contiguous()
    return h, pre, dec[:, 1].contiguous()


def group_body(eng, Ws, first, h, pre, st, gst, bufs, cnt, tag, emb=None, ffn=True):
    """kv-source write + live-piece gather + the 6 layers of a group, with no group-dependent constant in the graph:
    stores by slot (gst = [win_0..win_5, cmp2, idx2] of the group), counter by slot (cnt [4, 6]), tags by slot.
    first: the group's first layer (Python logic only: L2 / L8 / L14 have the same structure; Engram only via emb)."""
    from dsv41cp import attn as A
    from dsv41cp import mlp as M
    from dsv41pf import layer as LY
    from dsv41pf import ops
    comm, kern, cfg = eng.comm, eng.kern, eng.cfg
    ops.set_ident(st.get("ident"))
    sg = dict(st)
    if cnt is not None:
        sg["kv8_bad"] = cnt
    if emb is not None:
        h = LY.engram(Ws[0], h, emb)
    src = {"cmp2_0": gst[6], "idx2_0": gst[7]}
    W0 = Ws[0]
    x = ops.hc_front(h, pre, W0["hc_attn_fn"], W0["hc_attn_scale"], W0["hc_attn_base"], W0["attn_norm"])[0]
    carry = L.KV8.kv_src_write(kern, W0, x, sg, comm, src, 0, 0, L.GROUPS)  # (A.kv_source with g / counter slot 0)
    comp, keys = A.gather_comp2(0, sg, comm, kern, src, tag=f"{tag}q", bufs=bufs)
    ctx = {"comp2": comp, "idxk2": keys, "carry": None}
    tc = tcoord(eng, st)
    for j, W in enumerate(Ws):
        Li = first + j
        h, pre = A.attn_block(W, Li, cfg, h, pre, sg, comm, kern, ctx, tc, {f"win{Li}": gst[j]}, tag=f"{tag}{j}",
                              tl=j)
        if ffn:  # (ffn=False: tests_cp/enc2_cpu_group.py, attention only)
            h, pre = M.mlp_block(W, Li, cfg, h, pre, sg, comm, kern, tc)
    return h, pre, carry


def g14_tail(eng, W20, h, pre, st, cmp1, idx1, carries):
    """(L20IN: L20 records, programs.enc_l20, written into cmp1 / idx1) + carry_own / carry_r2 [K, 3, 1, 1024] fp32."""
    from dsv41cp import programs as PR
    tok = PR.enc_l20(W20, eng.cfg, eng.comm, h, pre, st, {"cmp1": cmp1, "idx1": idx1}) if L20IN else carries[0][:1]
    c = torch.stack([x.float() for x in carries])  # [3, R, 1024]
    own = c.index_select(1, st["e2_csel"]).transpose(0, 1).unsqueeze(2) * st["e2_cmine"].unsqueeze(1)  # [K, 3, 1, 1024]
    g = eng.comm.world_gather(own.reshape(1, -1), 0) if not eng.comm.single else own.reshape(1, -1)  # [64, K 3072]
    pick = g.index_select(0, st["e2_cown"]).reshape(K, K, 3, 1, 1024)  # [owner of slot k][slot j]
    r2 = torch.stack([pick[k, k] for k in range(K)])
    return tok, own, r2


# ---------------------------------------------------------------- the sub-chunk ------------------------------------
def _gstores(eng, a_, g):
    s = eng.stores
    return [s[f"win{a_ + j}"] for j in range(6)] + [s[f"cmp2_{g}"], s[f"idx2_{g}"]]


def _bufs(eng):
    cb = eng.cbuf
    return [cb["comp2"], cb["keys2"]] + ([cb["tiles2"]] if "tiles2" in cb else [])


def _bufd(bl):
    return dict(zip(("comp2", "keys2", "tiles2"), bl))


def subchunk(eng, nb: int, cp: int, pc: int, st: dict, ints: dict, std: dict):
    """The 4 executions of one encoder sub-chunk. std: device tensors of st incl. the e2_* keys. Returns (h, pre,
    carry_own, carry_r2). DSV41CP_FENCE=enc: inside the stock fence's model_call (only these executions fence)."""
    if getattr(eng, "_fence_enc", False):
        return eng._fence.model_call(_subchunk)(eng, nb, cp, pc, st, ints, std)
    return _subchunk(eng, nb, cp, pc, st, ints, std)


def _subchunk(eng, nb: int, cp: int, pc: int, st: dict, ints: dict, std: dict):
    from dsv41cp import programs as PR
    b = eng.base
    assert eng.cbuf is not None, "ENC2 needs the persistent context buffers (DSV41CP_CTXBUF=1, single bucket)"
    eg = eng._e2_eg
    sv = [eng.stores["win0"], eng.stores["win1"]]
    h, pre, emb14, *egd = b._run(
        f"cp_e2pre{nb}_{cp}" + ("_egchk" if egcheck_on() else ""),
        lambda W0, W1, em_, es_, eg_, st_, w0, w1, ints=ints: prologue(
            eng, [W0, W1], em_, es_, eg_, dict(st_, **ints), {"win0": w0, "win1": w1}, f"p{nb}"),
        b.W[0], b.W[1], eng._e2_embed, eng._e2_eshift, eg, std, *sv)
    if egcheck_on():
        eng._e2_egd = (egd[0], egd[1], emb14)
    bl = _bufs(eng)
    grp = getattr(eng, "_kv8_grp", None)
    carries = []
    for gi, (a_, z_) in enumerate(PR.GROUPS[:2]):
        name = f"cp_e2grp{nb}_{cp}_{pc}" + (f"_g{a_}" if NOREUSE else "")
        fn = (lambda Ws_, h_, pre_, st_, bl_, cnt_, *gs, a_=a_, ints=ints: group_body(
            eng, Ws_, a_, h_, pre_, dict(st_, **ints), gs, _bufd(bl_), cnt_, f"g{nb}"))
        args = (b.W[a_:z_], h, pre, std, bl, None if grp is None else grp[gi], *_gstores(eng, a_, gi))
        if GCHECK and eng.rank == 0:
            _gcheck(eng, (nb, gi), fn, args)
        h, pre, carry = b._run(name, fn, *args)
        carries.append(carry)
    a_, z_ = PR.GROUPS[2]

    def g14(Ws_, W20, h_, pre_, e_, st_, bl_, cnt_, c1, i1, cA, cB, *gs, ints=ints):
        stx = dict(st_, **ints)
        h2, p2, c14 = group_body(eng, Ws_, 14, h_, pre_, stx, gs, _bufd(bl_), cnt_, f"g{nb}", emb=e_)
        tok, own, r2 = g14_tail(eng, W20, h2, p2, stx, c1, i1, [cA, cB, c14])
        return h2, p2, tok, own, r2
    h, pre, _tok, own, r2 = b._run(f"cp_e2g14{nb}_{cp}_{pc}" + ("" if L20IN else "_x20"), g14, b.W[a_:z_],
                                   b.W[20] if L20IN else None, h, pre, emb14, std, bl, None if grp is None else grp[2],
                                   eng.stores["cmp1"] if L20IN else None, eng.stores["idx1"] if L20IN else None,
                                   *carries, *_gstores(eng, a_, 2))
    if not L20IN and eng.nL > 20:  # today's L20 program (engine._step's cp_l20 call: same name, function and inputs)
        sv, names = list(eng.stores.values()), list(eng.stores.keys())
        b._run(f"cp_l20_{nb}", lambda W, h_, pre_, st_, *svals, ints=ints: PR.enc_l20(
            W, eng.cfg, eng.comm, h_, pre_, dict(st_, **ints), dict(zip(names, svals))), b.W[20], h, pre,
               {k: v for k, v in std.items() if not k.startswith("e2_")}, *sv)  # today's st keys / order
    return h, pre, own, r2


def _gcheck(eng, gi, fn, args):
    """DSV41CP_ENC2_GCHECK (rank 0, no execution): the FX graph dynamo traces for group gi; after G8, compare with G2."""
    cap = {}

    class _Stop(Exception):
        pass

    def backend(gm, ex):
        cap["code"] = gm.code
        raise _Stop()
    try:
        with eng.D.scope():
            torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)(*args)
    except Exception as e:  # noqa: BLE001 (the backend's _Stop arrives wrapped)
        if "code" not in cap:
            eng.log(f"ENC2_GCHECK g{gi}: trace failed: {e!r}"[:2000])
            return
    g = getattr(eng, "_e2_gcheck", {})
    g[gi] = cap["code"]  # gi = (nb, group): compare G2 / G8 of the same bucket
    eng._e2_gcheck = g
    k0, k1 = (gi[0], 0), (gi[0], 1)
    if gi[1] == 1 and k0 in g:
        same = g[k0] == g[k1]
        eng.log(f"ENC2_GCHECK nb {gi[0]} G2 vs G8 graph code: {'equal' if same else 'DIFF'} ({len(g[k0])} / {len(g[k1])} chars)")
        if not same:
            import difflib
            d = list(difflib.unified_diff(g[k0].splitlines(), g[k1].splitlines(), lineterm="", n=0))
            eng.log("ENC2_GCHECK diff (first 60 lines):\n" + "\n".join(d[:60]))


def egcheck(eng, ids, pos, P, s0, nb):
    """DSV41CP_ENC2_EGCHECK: this rank's device h0 / Engram rows of the last prologue vs engine._host_rows (bitwise)."""
    h0d, e1d, e14d = (x.cpu() for x in eng._e2_egd)
    _p, h0, eh, _w = eng._host_rows(ids, pos, P)
    eq = lambda a, b: int((a.view(torch.int16) != b.view(torch.int16)).any(-1).sum())  # noqa: E731 differing rows
    d = (eq(h0d, h0), eq(e1d, eh[0]), eq(e14d, eh[1]))
    if any(d) or eng.rank == 0:
        eng.log(f"ENC2_EGCHECK rank {eng.rank} s0 {s0} nb {nb} P {P}: differing rows h0 {d[0]} eg_L1 {d[1]} eg_L14 {d[2]} "
                f"of {h0.shape[0]}")
    return d
