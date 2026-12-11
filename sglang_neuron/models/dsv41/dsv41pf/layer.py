"""DSv4.1 layers on the dsv41pf TP4 x CP16 prefill layout (layout.py), over a rank's residual rows.

Per attention sublayer (rank: R residual rows; its CP index: Q = 4R CP rows; all 64 ranks: n step rows):
  mixes / hc_pre / attn_norm on the R rows; row-local projections (q_a, kv, compressor, indexer q / weights, index
  keys); world all-gather of the window KV (and new compressed KV / index keys into the replicated caches); TP
  all-gather of qr -> this rank's 16 heads of q on the Q CP rows -> TP all-gather -> all 64 heads of the R rows;
  indexer (index sources) over the replicated index keys; sparse attention (window 128 + top-512, sink) of the R rows;
  inverse RoPE + act_quant; TP all-gather of o -> 2 groups of wo_a on the Q rows -> wo_b partial -> TP
  reduce-scatter -> R rows; hc_post.
FFN sublayer: mixes / hc_pre / ffn_norm; routing; world all-gather of act_quant(x) and the routes; the rank's 6
experts over every row they got + the TP shard of the shared expert on the CP rows; world reduce-scatter; hc_post.

Kernels (Kern) are injected; without them torch fallbacks run (CPU, world 1 checks)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from dsv41pf import ops
from dsv41pf.quant import act_quant_fp8, act_quant_fq, dequant_fp8, fp4_e4m3_fq, fp4_fq, rb

NEG = float("-inf")
import os as _os

# profiling only (wrong results): DSV41PF_ABLATE=moe,attn,index,shared skips those parts of every layer
ABLATE = set(filter(None, _os.environ.get("DSV41PF_ABLATE", "").split(",")))
# TP head<->row reshards of q and o: TP all_gather + local slice. The XLA all_to_all (hangs async launches on
# trn2, slower) was deleted: no all-to-all on trn2 (user).
#
# cache writes in place (input mutation) instead of out-of-place copies
INPLACE = _os.environ.get("DSV41PF_INPLACE", "1") == "1"
# reduce-scatter dtype of the MoE partials (fp32: the reference's fp32 sum; bf16: half the traffic)
MOE_RS_BF16 = _os.environ.get("DSV41PF_MOE_RS", "fp32") == "bf16"
# MoE dispatch: world all-gather + fp32 reduce-scatter only (the all_to_all dispatch was deleted)
MOE_MODE = _os.environ.get("DSV41PF_MOE", "ag")
assert MOE_MODE == "ag", "the MoE all-to-all dispatch is disabled (no all-to-all on trn2: slow; and it overflows)"
MOE_STATS = _os.environ.get("DSV41PF_MOE_STATS") == "1"
MOE_FP8 = _os.environ.get("DSV41PF_MOE_FP8", "0") == "1"  # FP8 codes + scales for the MoE all-gather (rejected)
FFN_ACTQ_NKI = _os.environ.get("DSV41PF_FFN_ACTQ_NKI", "1") == "1"  # the ffn front's act_quant as the NKI kernel
# DSV41PF_BL_ORDER: order the MoE block-list kernel (kernels/moe.py block_list_split_kernel: indirect scatter DMAs and
# LNC core barriers) AFTER the dispatch world all-gather has completed, instead of leaving the compiler free to run it
# while that collective is in flight. On SDK 2.34 (neuronx-cc 2.29) the prefill stalled, rarely, in exactly that
# all-gather with the kernel's last scatters / core barriers in flight (tools/dsv41/README.md, "SDK 2.34: collectives
# stall and the ordering fix"). The edge is one element of the gathered tensor compared with +inf (always False, also
# for NaN / inf, and not foldable) added to aff: aff's values are unchanged (x + 0.0), and the block list now reads a
# value that exists only once the all-gather is complete. No copy, no host wait.
#   "all" (default): every program with the MoE dispatch, encoder groups and decoder tail (the validated setting);
#   "tail": only the decoder tail programs (dsv41cp.tail sets the scope);
#   "0": off (the programs of the releases before this switch).
BL_ORDER = _os.environ.get("DSV41PF_BL_ORDER", "all")
if BL_ORDER not in ("0", "tail", "all"):
    raise ValueError(f"DSV41PF_BL_ORDER={BL_ORDER!r}: set it to 0, tail or all")
_BL_TAIL = [False]  # set by dsv41cp.tail around its FFN calls (trace time)


def bl_order_on() -> bool:
    return BL_ORDER == "all" or (BL_ORDER == "tail" and _BL_TAIL[0])


def after_gather(aff, xa):
    """aff [n, E] fp32 with an ordering edge on the gathered xa (see DSV41PF_BL_ORDER); values unchanged."""
    never = torch.gt(xa[:1, :1].float(), float("inf"))  # [1, 1] bool, always False
    return aff + never.to(aff.dtype)


def moe_cap(R, world=64):
    """a2a capacity (rows a rank pair) for R rows a rank: ~2.7x the mean pair load, <= R (R: never overflows)."""
    c = int(_os.environ.get("DSV41PF_MOE_CAP", "0")) or max(32, -(-int(2.7 * R * 6 / world) // 8) * 8)
    return min(R, c)


# ---- collectives ---------------------------------------------------------------------------------------------------
class Comm:
    """Functional collectives over the step's three groups (None: one rank -> identity, world 1 runs)."""

    def __init__(self, tp_pg=None, cp_pg=None, world_pg=None, tp=4):
        self.tp_pg, self.cp_pg, self.world_pg, self.tp = tp_pg, cp_pg, world_pg, tp

    @staticmethod
    def _gather(pg, x, dim=0):
        if pg is None:
            return x
        import torch.distributed._functional_collectives as funcol

        dim = dim % x.dim()
        return ops.coll_out(funcol.all_gather_tensor(ops.fence(x.movedim(dim, 0).contiguous()), 0, pg), x.movedim(dim, 0), pg).movedim(0, dim)

    @staticmethod
    def _scatter(pg, x):
        if pg is None:
            return x
        import torch.distributed._functional_collectives as funcol

        return ops.fence_out(funcol.reduce_scatter_tensor(ops.fence(x.contiguous()), "sum", 0, pg))

    @staticmethod
    def _reduce(pg, x):
        if pg is None:
            return x
        import torch.distributed._functional_collectives as funcol

        return ops.fence_out(funcol.all_reduce(ops.fence(x.contiguous()), "sum", pg))

    def tp_gather(self, x, dim=0):
        return self._gather(self.tp_pg, x, dim)

    def tp_scatter(self, x):
        return self._scatter(self.tp_pg, x)

    def world_gather(self, x, dim=0):
        return self._gather(self.world_pg, x, dim)

    def world_scatter(self, x):
        return self._scatter(self.world_pg, x)

    def world_sum(self, x):
        return self._reduce(self.world_pg, x)

    # (no all_to_all collectives: they hang async launches on trn2 and are slower than all_gather:
    # they are not used. The q / o reshards are TP all-gathers, the MoE dispatch a world all-gather.)
    #
    #
    #

    @property
    def single(self):
        return self.tp_pg is None


@dataclass
class Kern:
    # indexer(q [Ri, 32, 128] bf16, keys [Kpad, 128] bf16, w [Ri, 32] fp32, qpos [Ri] i32, qvalid [Ri] i32,
    #         kvalid [1] i32) -> [Ri, 512] int32 key positions (rows with < 512 eligible: anything; caller masks)
    indexer: Optional[Callable] = None
    # attention(q [R, 64, 512] bf16, win [W, 512] bf16, comp [C, 512] bf16, sel [R, 640] i32 (cols 0..127 window
    #           rows, 128..639 comp rows, -1 none), sinks [64] fp32, scale) -> [R, 64, 512] bf16
    attention: Optional[Callable] = None
    # moe(x [n, 5120] bf16, aff [n, E] fp32, gu, gu_s, dn, dn_s) -> [n, 5120] bf16 partial
    moe: Optional[Callable] = None
    extras: dict = field(default_factory=dict)


# ---- torch fallbacks -------------------------------------------------------------------------------------------------
def attention_torch(q, win, comp, sel, sinks, scale):
    """model/kernel.sparse_attn over two KV sources (window rows, compressed rows)."""
    R, H, D = q.shape
    nw = 128
    sw, sc = sel[:, :nw].long(), sel[:, nw:].long()
    kw = win[sw.clamp(min=0)]  # [R, 128, D]
    kc = comp[sc.clamp(min=0)]  # [R, 512, D]
    kv = torch.cat([kw, kc], 1).float()
    valid = torch.cat([sw >= 0, sc >= 0], 1)
    kv = kv * valid.unsqueeze(-1)
    s = torch.einsum("rhd,rkd->rhk", q.float(), kv) * scale
    s = s.masked_fill(~valid.unsqueeze(1), NEG)
    mx = s.amax(-1, keepdim=True).clamp_min(-1e30)
    p = torch.exp(s - mx)
    den = p.sum(-1, keepdim=True) + torch.exp(sinks.float().view(1, H, 1) - mx)
    o = torch.einsum("rhk,rkd->rhd", p.to(torch.bfloat16).float(), kv) / den
    return o.to(q.dtype)


def indexer_scores_torch(q, keys, w, bound):
    """Reference index scores (model.Indexer: bf16 einsum, relu, x weights, sum over heads) [R, K] with keys > bound
    masked to -inf. q [R, 32, 128] bf16, keys [K, 128] bf16, w [R, 32] bf16 (scaled), bound [R] int."""
    K = keys.shape[0]
    KC = 65536  # key chunks: the per-head [R, 32, K] intermediate stays bounded at long contexts (1M keys)
    parts = []
    for k0 in range(0, K, KC):
        sc = torch.einsum("rhd,td->rht", q, keys[k0:k0 + KC])
        parts.append((sc.relu() * w.unsqueeze(-1)).sum(1).float())
    sc = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
    kidx = torch.arange(K, device=q.device)
    return sc.masked_fill(kidx[None, :] > bound[:, None], NEG)


def topk_idx(scores, k, seg=65536):
    """indices of the top-k of scores [R, K] (unsorted). Long rows go in two stages (exact: the top-k of a row is
    inside the union of the top-k of its segments): XLA's top-k cost grows with the row length, not the row count."""
    R, K = scores.shape
    if K <= seg or K % seg or k >= seg:
        return scores.topk(k, dim=-1, sorted=False).indices
    ns = K // seg
    v, i = scores.view(R, ns, seg).topk(k, dim=-1, sorted=False)  # [R, ns, k]
    i = i + (torch.arange(ns, device=scores.device) * seg).view(1, ns, 1)
    j = v.reshape(R, ns * k).topk(k, dim=-1, sorted=False).indices
    return i.reshape(R, ns * k).gather(1, j)


def topk_sel(scores, bound, k=512):
    """top-k positions of scores [R, K] (unsorted), -1 where beyond the row's bound (fewer eligible than k)."""
    k = min(k, scores.shape[1])
    idx = topk_idx(scores, k)
    out = torch.where(idx <= bound[:, None].to(idx.dtype), idx, torch.full_like(idx, -1)).to(torch.int32)
    if k < 512:
        out = torch.cat([out, torch.full((out.shape[0], 512 - k), -1, dtype=torch.int32, device=out.device)], 1)
    return out


def moe_torch(x, aff, gu, gu_s, dn, dn_s, limit=10.0):
    """Reference experts over row-FP8 weights (rows with aff 0 skipped), POST-scaled like the device kernel;
    act_quant of the intermediate as the reference."""
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    I = dn.shape[1]
    for e in range(aff.shape[1]):
        rows = (aff[:, e] != 0).nonzero().flatten()
        if rows.numel() == 0:
            continue
        xe = x[rows]
        w13 = gu[e].float() * gu_s[e].view(1, 2, I)  # [H, 2, I]
        g = (xe @ w13[:, 0].to(torch.bfloat16)).float()
        u = (xe @ w13[:, 1].to(torch.bfloat16)).float()
        h = ops.swiglu(g, u, limit) * aff[rows, e:e + 1]
        h = act_quant_fq(h.to(torch.bfloat16))
        w2 = (dn[e].float() * dn_s[e].view(1, -1)).to(torch.bfloat16)  # [I, H]
        out[rows] += (h @ w2).float()
    return out


_LAZY = {}


def _fp4_deq(w, s):
    from dsv41pf.weights import FP4_TABLE

    u = w.view(torch.uint8)
    v = torch.stack([FP4_TABLE[(u & 0x0F).long()], FP4_TABLE[(u >> 4).long()]], -1).flatten(-2)
    return (v * s.float().repeat_interleave(32, -1)).to(torch.bfloat16)


def moe_lazy_torch(x, w, idx, lazy, limit=10.0):
    """World-1 CPU: the reference experts straight from the checkpoint FP4 tensors (dequantized on use)."""
    ck, pfx, _ = lazy
    out = torch.zeros(x.shape, dtype=torch.float32)
    for e in torch.unique(idx).tolist():
        rows, k = (idx == e).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        ex = pfx + f"experts.{e}."
        w1 = _fp4_deq(ck.get(ex + "w1.weight"), ck.get(ex + "w1.scale"))
        w3 = _fp4_deq(ck.get(ex + "w3.weight"), ck.get(ex + "w3.scale"))
        w2 = _fp4_deq(ck.get(ex + "w2.weight"), ck.get(ex + "w2.scale"))
        xe = x[rows]
        g, u = (xe @ w1.t()).float(), (xe @ w3.t()).float()
        h = ops.swiglu(g, u, limit) * w[rows, k].unsqueeze(-1)
        h = act_quant_fq(h.to(torch.bfloat16))
        out.index_add_(0, rows, (h @ w2.t()).float())
    return out


# ---- step state ------------------------------------------------------------------------------------------------------
# st (dict of tensors for this rank, built on the host per step, see engine.step_inputs):
#   cos_b, sin_b / cos_c, sin_c   [R, 32]  RoPE of the residual rows (base / compressing layers)
#   cosQ_b, sinQ_b / cosQ_c, sinQ_c [Q, 32]  of the CP rows
#   cosG, sinG [R/2, 32]           comp family at the ratio-2 group positions (2j)  (encoder)
#   win_rows [R, 128] i32          window rows (layout.window_rows)
#   qbound2 [R] i32                last visible ratio-2 group: (p + 1) // 2 - 1
#   qbound1 [R] i32                last visible ratio-1 position: p (tail)
#   slots2 [n/2] i64               comp-cache rows of the world-gathered new groups (encoder)
#   slots1 [n] i64                 L20 cache rows of the world-gathered rows (encoder)
#   real [R] fp32                  1 for real rows (padding 0)
#   kvalid2 [1] i32                valid ratio-2 groups after this step
#   tail_take [128] i64 / tail_own [128] fp32 (last chunk): residual row of each tail position / 1 if this rank owns it


def _my_rows_of_heads(qh, comm, t):
    """[Q, 16, D] (this TP rank's heads of the CP rows) -> [R, 64, D] (all heads of this rank's residual rows)."""
    if comm.single:
        return qh
    if "qo" in ABLATE:
        R = qh.shape[0] // comm.tp
        return qh[:R].repeat(1, comm.tp, 1)
    # all heads of all TP ranks' query rows, then my rows
    #
    #
    #
    g = comm.tp_gather(qh.unsqueeze(0), 0)  # [4, Q, 16, D]
    R = qh.shape[0] // comm.tp
    mine = g.narrow(1, t * R, R) if isinstance(t, int) else g.index_select(1, t[0] if isinstance(t, tuple) else t)  # ENC2: (rows, heads) index tensors
    return mine.permute(1, 0, 2, 3).reshape(R, -1, qh.shape[-1])


def _heads_of_rows(o, comm, t):
    """[R, 64, D] -> [Q, 16, D] (this TP rank's heads of the CP rows)."""
    if comm.single:
        return o
    if "qo" in ABLATE:
        hl = o.shape[1] // comm.tp
        return o[:, :hl].repeat(comm.tp, 1, 1)
    # all rows of all TP ranks, then my heads
    #
    #
    #
    g = comm.tp_gather(o, 0)  # [Q, 64, D]
    hl = o.shape[1] // comm.tp
    return g.narrow(1, t * hl, hl) if isinstance(t, int) else g.index_select(1, t[1] if isinstance(t, tuple) else t)


# A1 (DSV41CP_SMALL_FINAL=1, root cause): neuronx-cc lowers some residual-row XLA ops with a row-count-dependent
# accumulation / reduction order, so their row results at R = 32 / 64 rows a rank (the 2048 / 4096 final programs)
# differ from R = 256 (the 16384 program) on bitwise-equal inputs (device probe tests_cp/a1_mm_inv.py, a1_mminv.log):
#   Engram (linear_q(emb, eg_wkv) 1.2e-4 of the elements at M <= 64; the whole Engram 2.5e-1 at M <= 64, 5e-4 at 128)
#   and the MoE gate ops.route (fp32 scores, 1.9e-1 at M <= 128); M = 256 / 1024 and zero-padded 64 -> 256 agree.
# In a small final this is the first bucket-dependent value (tests_cp/a1_dump.py: L0 bitwise for all 3136 rows of the
# P=40000 S=36864 cell, L1's Engram output not), amplified through L1..L39 (logits cos 0.84 on that cell).
# DSV41CP_SMALL_EG256=1 (with SMALL_FINAL): these ops always run on FIX_ROWS rows (zero rows appended, sliced off):
# the gate, the Engram / kv-source / L20 projections (their padded BIR matches the 16384 program's). Where the padded
# program still lowers differently (the BIR of the padded 4096 programs: the Engram means / dot-sums, the rerank einsum,
# L20's hc_pre) the op runs as a row-count-independent NKI kernel in every bucket (kernels/a1_fix.py, hc_front's x).
FIX_ROWS = int(_os.environ.get("DSV41CP_FIX_ROWS", "256")) if ((_os.environ.get("DSV41CP_SMALL_FINAL", "0") == "1" and
                                                              _os.environ.get("DSV41CP_SMALL_EG256", "0") == "1") or
                                                             (_os.environ.get("DSV41CP_ENC2", "1") == "1" and _os.environ.get("DSV41CP_ENC2_SMALL", "1") == "1") or
                                                             _os.environ.get("DSV41CP_FIXROWS_FORCE", "0") == "1") else 0  # ENC2 implies both; FORCE: the A1 kernels without small buckets (tests)
EG_ROWS = FIX_ROWS  # (name of the first version)


def fixed_rows(fn, *xs):
    """fn(*xs) with every x's dim 0 zero-padded to FIX_ROWS when shorter (A1), outputs sliced back to the real rows."""
    R = xs[0].shape[0]
    if not FIX_ROWS or R >= FIX_ROWS:
        return fn(*xs)
    pad = [torch.cat([x, torch.zeros(FIX_ROWS - R, *x.shape[1:], dtype=x.dtype, device=x.device)]) for x in xs]
    out = fn(*pad)
    return tuple(o[:R] for o in out) if isinstance(out, tuple) else out[:R]


_EGK = []


def engram(W, h, emb):
    """model.Engram: h [R,4,D] bf16, emb [R, 6144] bf16 (host-gathered rows, dequantized)."""
    if FIX_ROWS and h.device.type != "cpu":  # A1 (every bucket): the projection and the gate in row-count-free NKI
        # (kernels/a1_fix.engram_gate_kernel: the means / dot-sums lowered by XLA depend on the program, even padded)
        if not _EGK:
            from dsv41pf.kernels import LNC, _wrap, linear_fns
            from dsv41pf.kernels.a1_fix import engram_gate_kernel
            _EGK.append(_wrap("a1_engram_gate", engram_gate_kernel)[LNC])
            _EGK.append(linear_fns()[0])  # kernels/linear.linear_kernel: act_quant + GEMM, row-tiled (row-count free)
        R = h.shape[0]
        kv = _EGK[1](emb, W["eg_wkv"], True)  # [R, 25600] bf16 = linear_q(emb, eg_wkv)
        return _EGK[0](h.reshape(R, -1).contiguous(), kv.contiguous(), W["eg_qk"].float().contiguous(),
                       float(ops.EPS)).view(h.shape)
    if FIX_ROWS and h.shape[0] < FIX_ROWS:  # (CPU) on the 16384 program's row count (see FIX_ROWS)
        return fixed_rows(lambda h_, e_: _engram(W, h_, e_), h, emb)
    return _engram(W, h, emb)


def _engram(W, h, emb):
    kv = ops.linear_q(emb, W["eg_wkv"])  # [R, 25600] bf16 (rounded in linear_q)
    key = kv[:, :4 * ops.DIM].float().unflatten(-1, (4, ops.DIM))
    value = kv[:, 4 * ops.DIM:]
    hf = h.float()
    rstd = torch.rsqrt(hf.square().mean(-1) + ops.EPS) * torch.rsqrt(key.square().mean(-1) + ops.EPS)
    dot = (hf * W["eg_qk"] * key).sum(-1) * rstd * ops.DIM ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    return rb(hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2))


def attn_block(W, L, cfg, h, pre, st, comm, kern, ctx, t, *, tail=False, prior=None):
    """Attention sublayer of layer L. h [R,4,D] bf16, pre [R,4] fp32 (the previous sublayer's mix).
    ctx: dict with the replicated caches / selection state:
       'comp2' [C2, 512], 'idxk2' [C2, 128] (encoder, source group), 'comp1' [C1, 512], 'idxk1' [C1, 128] (tail),
       'sel' [R, 512] i32 (the latest index source's selection), 'cand' (tail: [R, 2048] i32 candidate block ids, -1 none)
    prior: [128, 512] bf16 window KV of the step's previous 128 positions (None: no prior / tail).
    Returns (h, pre_ffn, win_buf [128 + n, 512]) and updates ctx in place (functional values)."""
    ratio = cfg["compress_ratios"][L]
    fam = "c" if ratio else "b"
    cos, sin = st["cos_" + fam], st["sin_" + fam]
    cosQ, sinQ = st["cosQ_" + fam], st["sinQ_" + fam]
    x, pre_ffn, post, comb = ops.hc_front(h, pre, W["hc_attn_fn"], W["hc_attn_scale"], W["hc_attn_base"],
                                          W["attn_norm"]); ctx["x_local"] = x  # noqa: E702 x [R, D] bf16
    af = kern.extras.get("attn_front") if not comm.single else None
    if af is not None:  # NKI: both GEMMs + norms + kv rope + act_quant (kernels/attn_front.py)
        qr, kv = af(x, W["wq_a"], W["wkv"], W["q_norm"], W["kv_norm"], cos, sin)
    else:
        qr = ops.rmsnorm(ops.linear_q(x, W["wq_a"]), W["q_norm"])  # [R, 1280]
        kv = ops.rmsnorm(ops.linear_q(x, W["wkv"]), W["kv_norm"])
        kv = act_quant_fq(ops.rope(kv, cos, sin))  # window KV [R, 512]
    kv_all = ops.kv_gather(comm, kv); ctx["kv_local"] = kv; ctx["kv_all"] = kv_all  # noqa: E702 [n, 512] world order
    if prior is None:
        prior = torch.zeros(128, kv.shape[1], dtype=kv.dtype, device=kv.device)
    win_buf = torch.cat([prior, kv_all], 0)
    # q: this rank's 16 heads of the CP rows -> all heads of the residual rows
    qrQ = comm.tp_gather(qr, 0)  # [Q, 1280]
    lin = kern.extras.get("linear") if not comm.single else None
    qh = (lin(qrQ, W["wq_b"], True) if lin is not None else ops.linear_q(qrQ, W["wq_b"])).unflatten(-1, (-1, 512))
    epi = kern.attention is not None and kern.extras.get("attn_epi", False) and "attn" not in ABLATE
    if not epi:  # else the attention kernel's prologue rotates q (per query; identical after the reshard)
        qh = ops.rope(qh, cosQ, sinQ)
    q = _my_rows_of_heads(qh, comm, t)  # [R, 64, 512]

    comp = None
    if ratio == 2:
        if L in cfg["kv_source_layers"]:
            if kern.extras.get("kv_src") is not None:  # NKI: compressor + index keys (kernels/kv_src.py)
                ck, ik, carry = kern.extras["kv_src"](x, W, st["cosG"], st["sinG"])
            else:
                ck, ik, carry = _kv_src_xla(W, x, st)
            slots = st["slots2"]
            if INPLACE:  # in-place into the program's input caches (no second copy of a 0.5-1 GB cache at 1M)
                ctx["comp2"].index_put_((slots,), ops.kv_gather(comm, ck))
                ctx["idxk2"].index_put_((slots,), ops.kv_gather(comm, ik))
            else:
                ctx["comp2"] = ctx["comp2"].index_put((slots,), comm.world_gather(ck, 0))
                ctx["idxk2"] = ctx["idxk2"].index_put((slots,), comm.world_gather(ik, 0))
            ctx["carry"] = carry  # [R, 1024] fp32 (the engine takes an odd P's last row)
        comp = ctx["comp2"]
        if L in cfg["index_source_layers"]:
            ctx["sel"] = _index_encoder(W, x, qr, st, ctx, kern, cfg)
        csel = ctx["sel"]
    elif ratio == 1:
        assert tail
        comp = ctx["comp1"]
        if L in cfg["index_source_layers"]:
            ctx["sel"] = _index_tail(W, L, x, qr, st, ctx, cfg, kern)
        csel = ctx["sel"]
    if comp is None:
        comp = win_buf[:1]
        csel = torch.full((x.shape[0], 512), -1, dtype=torch.int32, device=x.device)
    sel = torch.cat([st["win_rows"], csel], 1)  # [R, 640]
    att = kern.attention or attention_torch
    if "attn" in ABLATE:
        o = rb(q.float() * 0.01)
    elif epi:  # the kernel's epilogue does the inverse RoPE + act_quant
        o = att(q, win_buf, comp, sel, W["attn_sink"], 512 ** -0.5, cos, sin)
    else:
        o = att(q, win_buf, comp, sel, W["attn_sink"], 512 ** -0.5)  # [R, 64, 512]
    if not epi:
        o = ops.rope(o, cos, sin, inverse=True, row_dim=1 if o.dim() == 4 else 0)
        o = act_quant_fq(o)
    oQ = _heads_of_rows(o, comm, t)  # [Q, 16, 512]
    oQ = ops.barrier(oQ.reshape(oQ.shape[0], 2 if not comm.single else 8, 4096))
    op = kern.extras.get("o_path") if not comm.single else None
    if op is not None:  # NKI: wo_a groups + act_quant + wo_b (kernels/o_path.py)
        y = op(oQ.reshape(oQ.shape[0], -1), W["wo_a"], W["wo_b"])
    else:
        og = rb(torch.einsum("qgd,gdr->qgr", oQ, W["wo_a"])).flatten(1)  # [Q, 2048] bf16
        y = ops.linear_q(og, W["wo_b"])  # [Q, 5120] partial over TP
    y = rb(comm.tp_scatter(y.float())) if not comm.single else y
    return ops.hc_post(y, h, post, comb), pre_ffn, win_buf


def _index_front(W, x, qr, st, kern):
    """(iq [R, 32, 128] bf16, w [R, 32] bf16) of an index source (NKI with DSV41PF_IFRONT_NKI)."""
    fr = kern.extras.get("index_front") if kern is not None else None
    if fr is not None and x.device.type != "cpu":
        iq, w = fr(qr, x, W["idx_wq_b"], W["idx_wproj"], st["cos_c"], st["sin_c"], 128 ** -0.5 * 32 ** -0.5)
        return iq.view(-1, 32, 128), w
    iq = ops.linear_q(qr, W["idx_wq_b"]).unflatten(-1, (32, 128))
    iq = fp4_fq(ops.rope(iq, st["cos_c"], st["sin_c"]))
    w = rb(rb(ops.barrier(x) @ W["idx_wproj"]) * (128 ** -0.5 * 32 ** -0.5))
    return iq, w


def _index_encoder(W, x, qr, st, ctx, kern, cfg):
    """Ratio-2 index source: top-512 visible groups of the R rows (-1 beyond)."""
    iq, w = _index_front(W, x, qr, st, kern)  # bf16 [R, 32]
    bound = st["qbound2"]
    if "index" in ABLATE:
        sel = torch.arange(512, dtype=torch.int32, device=x.device)[None].expand(x.shape[0], -1)
        return torch.where(sel <= bound[:, None], sel, torch.full_like(sel, -1))
    if kern.indexer is not None:
        sel = kern.indexer(iq, ctx["idxk2"], w, bound, st["kvalid2"]) if "qlower2" not in st else kern.indexer(iq, ctx["idxk2"], w, bound, st["kvalid2"], st["qlower2"])  # noqa: E501
        return torch.where(sel <= bound[:, None], sel, torch.full_like(sel, -1))
    sc = indexer_scores_torch(iq, ctx["idxk2"], w, bound)
    return topk_sel(sc, bound)


def _index_tail(W, L, x, qr, st, ctx, cfg, kern=None):
    """Ratio-1 index sources of the decoder tail. L20 (candidate source): top-512 over all keys + the candidate blocks
    ctx["cand"] [R, 2048] i32 block ids (-1: none); L24..36: top-512 inside the candidate blocks (16384 keys a row,
    independent of the context length)."""
    iq, w = _index_front(W, x, qr, st, kern)
    bound = st["qbound1"]
    src = cfg["candidate_source_layer"]
    if L == src:
        ti = (kern.extras.get("tail_index") if kern is not None else None)
        if ti is not None:
            sel, ctx["cand"] = ti(iq, ctx["idxk1"], w, bound)
            if "tail_chk" in st:  # DSV41PF_TAIL_CHECK: the torch path in the same program, mismatch counts
                sc = indexer_scores_torch(iq, ctx["idxk1"], w, bound)
                cb = candidate_blocks(sc, bound, cfg["candidate_topk_blocks"], cfg["candidate_block_size"])
                ts = topk_sel(sc, bound)
                big = 1 << 30
                srt = lambda v: torch.where(v >= 0, v, big).sort(-1).values  # noqa: E731
                real = st["real"] > 0
                d_sel = ((srt(sel) != srt(ts)).any(-1) & real).sum()
                d_cand = ((srt(ctx["cand"]) != srt(cb)).any(-1) & real).sum()
                n_sel = ((sel >= 0).sum(-1) - (ts >= 0).sum(-1)).abs().max()
                chk = st["tail_chk"]
                chk.copy_(chk + torch.stack([d_sel, d_cand, n_sel, real.sum()]).to(torch.int32))
                ctx["dump"] = (iq, w, bound, sel, ts)
            return sel
        sc = indexer_scores_torch(iq, ctx["idxk1"], w, bound)  # [R, C1]
        ctx["cand"] = candidate_blocks(sc, bound, cfg["candidate_topk_blocks"], cfg["candidate_block_size"])
        return topk_sel(sc, bound)
    if L > src:
        if _os.environ.get("DSV41PF_CAND_OLD") == "1":  # check path: masked full-row scores (as before _cand_sel)
            bs, cand = cfg["candidate_block_size"], ctx["cand"]
            nb = ctx["idxk1"].shape[0] // bs
            keep = torch.zeros(cand.shape[0], nb + 1, dtype=torch.float32, device=cand.device)
            keep = keep.scatter(1, torch.where(cand >= 0, cand, nb).long(), 1.0)[:, :nb] > 0
            sc = indexer_scores_torch(iq, ctx["idxk1"], w, bound)
            sc = sc.masked_fill(~keep.repeat_interleave(bs, 1), NEG)
            return topk_sel(sc, bound)
        tc = kern.extras.get("tail_cand") if kern is not None else None
        if tc is not None:
            return tc(iq, ctx["idxk1"], w, bound, ctx["cand"])
        return _cand_sel(iq, ctx["idxk1"], w, ctx["cand"], bound, cfg["candidate_block_size"])
    sc = indexer_scores_torch(iq, ctx["idxk1"], w, bound)
    return topk_sel(sc, bound)


def _cand_sel(q, keys, w, cand, bound, bs, k=512):
    """top-k of the scores over the keys of the candidate blocks cand [R, nb] (-1: none) -> [R, k] i32 (-1: none);
    = the masked full-row top-k (the candidates hold every eligible key when there are <= nb blocks)."""
    R, nb = cand.shape
    pos = (cand.clamp(min=0).long()[:, :, None] * bs + torch.arange(bs, device=q.device)).reshape(R, nb * bs)
    kc = keys.index_select(0, pos.reshape(-1)).view(R, nb * bs, keys.shape[1])
    sc = (torch.einsum("rhd,rtd->rht", q, kc).relu() * w.unsqueeze(-1)).sum(1).float()
    ok = (cand >= 0).repeat_interleave(bs, 1) & (pos <= bound[:, None].long())
    sc = sc.masked_fill(~ok, NEG)
    j = sc.topk(k, dim=-1).indices
    # validity from the mask, not from the score: on the device the -inf fill compares as a finite value (v > -inf
    # was True for masked entries -> duplicated positions)
    return torch.where(ok.gather(1, j), pos.gather(1, j), torch.full_like(j, -1)).to(torch.int32)


def candidate_blocks(sc, bound, topk_blocks, bs):
    """model.select_candidate_blocks (prefill form): [R, C] -> [R, topk_blocks] i32 candidate block ids (-1: none)."""
    R, C = sc.shape
    nb = (C + bs - 1) // bs
    pad = nb * bs - C
    s = F.pad(sc, (0, pad), value=NEG) if pad else sc
    s = s.unflatten(-1, (nb, bs)).amax(-1)
    last = bound // bs  # (compress_lens - 1) // bs with compress_lens = bound + 1
    s = s.masked_fill(torch.arange(nb, device=sc.device)[None, :] == last[:, None], float("inf"))
    k = min(topk_blocks, nb)
    ti = topk_idx(s, k, seg=16384)
    tv = s.gather(1, ti)
    out = torch.where(tv > -1e38, ti, torch.full_like(ti, -1)).to(torch.int32)  # finite threshold (device -inf)
    if k < topk_blocks:
        out = torch.cat([out, torch.full((R, topk_blocks - k), -1, dtype=torch.int32, device=sc.device)], 1)
    return out


def ffn_block(W, L, cfg, h, pre, st, comm, kern, t, dbg=None):
    """FFN sublayer (MoE) of layer L -> (h, pre_next)."""
    x, pre_next, post, comb = ops.hc_front(h, pre, W["hc_ffn_fn"], W["hc_ffn_scale"], W["hc_ffn_base"],
                                           W["ffn_norm"])
    rt = kern.extras.get("route") if not comm.single else None
    if rt is not None:  # NKI gate (kernels/route.py)
        w, idx = rt(x, W["gate_w"], W["gate_b"], cfg["route_scale"])
    else:
        if FIX_ROWS and x.shape[0] < FIX_ROWS:  # A1 (CPU; on the device FIX_ROWS selects the NKI gate above)
            w, idx = fixed_rows(lambda x_: ops.route(x_, W["gate_w"], W["gate_b"], cfg["n_activated_experts"],
                                                     cfg["route_scale"]), x)
        else:
            w, idx = ops.route(x, W["gate_w"], W["gate_b"], cfg["n_activated_experts"], cfg["route_scale"])
    w = w * st["real"][:, None]
    whot = None
    if "hot_ids" in W and not comm.single:  # replicated hot experts: out of the EP dispatch, dense on the CP rows
        oh = idx[:, :, None] == W["hot_ids"][None, None, :]  # [R, 6, k]
        whot = (w[:, :, None] * oh).sum(1)  # [R, k] fp32
        w = w * (~oh.any(-1))
    xq = ops.actq(x) if FFN_ACTQ_NKI else act_quant_fq(x)  # NKI act_quant (exact) behind DSV41PF_FFN_ACTQ_NKI
    if "moe_all" in ABLATE:
        return ops.hc_post(rb(xq.float() * 0.01), h, post, comb), pre_next
    if "moe_lazy" in W:  # world-1 CPU check
        y = moe_lazy_torch(xq, w, idx, W["moe_lazy"], cfg["swiglu_limit"])
        g = xq @ W["sh_w1"]
        u = xq @ W["sh_w3"]
        hs = act_quant_fq(ops.swiglu(g, u, cfg["swiglu_limit"]).to(torch.bfloat16))
        out = (y + (hs @ W["sh_w2"]).float()).to(torch.bfloat16)
        return ops.hc_post(out, h, post, comb), pre_next
    if MOE_FP8 and not comm.single:  # dispatch the act_quant codes + block scales (exact, ~half the bytes)
        q8, sc = act_quant_fp8(x)
        xa = dequant_fp8(comm.world_gather(q8.view(torch.uint8), 0).view(torch.float8_e4m3fn),
                         comm.world_gather(sc, 0))
    else:
        xa = comm.world_gather(xq, 0)  # [n, D]
    wa = comm.world_gather(w, 0)
    ia = comm.world_gather(idx.to(torch.int32), 0)
    if MOE_STATS and "moe_hot" in st:  # the layer's 8 most-routed experts (ids, counts over the chunk's real rows)
        ra = comm.world_gather(st["real"], 0)
        cnt = ((ia.long()[:, :, None] == torch.arange(384, device=ia.device)).float().sum(1) * ra[:, None]).sum(0)
        v, i = cnt.topk(8)
        hot = st["moe_hot"][L]
        hot.copy_(torch.cat([i, v.long()]).to(torch.int32))
    E = W["moe_gu"].shape[0]
    first = st["expert0"]  # [1] i64: this rank's first expert
    loc = ia.long() - first  # [n, 6]
    aff = torch.stack([(wa * (loc == e)).sum(-1) for e in range(E)], 1)  # [n, E] fp32
    if not comm.single and bl_order_on():
        aff = after_gather(aff, xa)
    moe = kern.moe or moe_torch
    if "moe" in ABLATE:
        y = xa.float() * 0.01
    else:
        y = moe(xa, aff, W["moe_gu"], W["moe_gu_s"], W["moe_dn"], W["moe_dn_s"]).float()  # [n, D] partial
    # shared expert: this TP rank's intermediate shard over the CP rows (rows [4c R, 4c R + Q) of the world order)
    Q = x.shape[0] * (comm.tp if not comm.single else 1)
    c0 = st["cp_row0"]  # [1] i64: first world row of this CP index
    xQ = xa.narrow(0, 0, Q) if comm.single else xa.index_select(0, c0 + torch.arange(Q, device=x.device))
    shm = kern.extras.get("shared_mlp") if not comm.single else None
    if shm is not None:  # NKI: w1 / w3 + swiglu + act_quant + w2 (kernels/linear.py)
        ys = shm(xQ, W["sh_w1"], W["sh_w3"], W["sh_w2"], cfg["swiglu_limit"]).float()
    else:
        g = rb(xQ @ W["sh_w1"])
        u = rb(xQ @ W["sh_w3"])
        hs = ops.actq(rb(ops.swiglu(g, u, cfg["swiglu_limit"])))
        ys = rb(hs @ W["sh_w2"]).float()  # [Q, D] partial over TP
    if whot is not None:
        ys = ys + _hot_experts(W, xQ, comm.tp_gather(whot, 0), cfg["swiglu_limit"])
    if comm.single:
        y = y + ys
        out = rb(y)
    else:
        # routed partials: world reduce-scatter; shared expert TP partials of the CP rows: TP reduce-scatter
        if MOE_RS_BF16:
            y = rb(y)
        if dbg is not None:  # (DSV41CP_DBG, dsv41cp) the same sum, its parts kept
            yw, yt = comm.world_scatter(y), comm.tp_scatter(ys)
            dbg += [x, xq, w, idx.to(torch.int32), ys, yw, yt]  # (not xa / y: [n, D], device memory)
            out = rb(yw + yt)
            return ops.hc_post(out, h, post, comb), pre_next
        out = rb(comm.world_scatter(y) + comm.tp_scatter(ys))  # [R, D]
    return ops.hc_post(out, h, post, comb), pre_next


def _hot_experts(W, xQ, whQ, limit):
    """The replicated hot experts' TP partials on the CP rows xQ [Q, D] (whQ [Q, k] routing weights, 0: not routed):
    the reference expert math (silu(g) u w, act_quant, w2) densely, one 576-wide TP shard each."""
    y = None
    for j in range(whQ.shape[1]):
        g = rb(xQ @ W["hot_w1"][j])
        u = rb(xQ @ W["hot_w3"][j])
        hs = ops.actq(rb(ops.swiglu(g, u, limit) * whQ[:, j:j + 1]))
        yj = rb(hs @ W["hot_w2"][j]).float()
        y = yj if y is None else y + yj
    return y


def _kv_src_xla(W, x, st):
    """The kv-source compressor (ratio 2) + index keys in XLA: (ck [R/2, 512], ik [R/2, 128] bf16, carry [R, 1024])."""
    R = x.shape[0]
    if FIX_ROWS and R < FIX_ROWS:  # A1: on the 16384 program's row count (rmsnorm reductions, layer.FIX_ROWS)
        z = lambda t, n: torch.cat([t, torch.zeros(n - t.shape[0], *t.shape[1:], dtype=t.dtype, device=t.device)])  # noqa: E731
        ck, ik, carry = _kv_src_xla(W, z(x, FIX_ROWS), dict(st, cosG=z(st["cosG"], FIX_ROWS // 2),
                                                             sinG=z(st["sinG"], FIX_ROWS // 2)))
        return ck[:R // 2], ik[:R // 2], carry[:R]
    lat, ckv, csc = ops.compress2(x, W["cmp_wkv"], W["cmp_wgate"], W["cmp_norm"])  # [R/2, 512]
    ik = ops.rmsnorm(rb(ops.barrier(lat) @ W["idx_wk"]), W["idx_knorm"])
    ik = fp4_fq(ops.rope(ik, st["cosG"], st["sinG"]))
    ck = fp4_e4m3_fq(ops.rope(lat, st["cosG"], st["sinG"]), 16)
    return ck, ik, torch.cat([ckv, csc], -1)
