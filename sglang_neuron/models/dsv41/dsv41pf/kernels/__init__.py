"""Device kernels of dsv41pf and their torch-side wrappers (Kern hooks of layer.py)."""
import torch

LNC = 2
_WRAPPED = {}


def _wrap(name, k):
    if name not in _WRAPPED:
        from torch_neuronx.nki_hop import wrap_nki

        _WRAPPED[name] = wrap_nki(k)
    return _WRAPPED[name]


def attention_fn():
    from dsv41pf.kernels.sparse_attn import gather_offsets, sparse_attn_prefill, sparse_attn_prefill_epi

    k = _wrap("attn", sparse_attn_prefill)
    ke = _wrap("attn_epi", sparse_attn_prefill_epi)

    def run(q, win, comp, sel, sinks, scale, cos=None, sin=None):
        """q [R, 64, 512] or [4, R, 16, 512] (split4) -> o in q's layout; with cos / sin [R, 32]: o already inverse
        RoPE'd and act-quantized by the kernel's epilogue."""
        split4 = q.dim() == 4
        R = q.shape[1] if split4 else q.shape[0]
        pad = (-R) % 4
        if pad:
            if split4:
                q = torch.cat([q, torch.zeros(q.shape[0], pad, *q.shape[2:], dtype=q.dtype, device=q.device)], 1)
            else:
                q = torch.cat([q, torch.zeros(pad, *q.shape[1:], dtype=q.dtype, device=q.device)])
            sel = torch.cat([sel, torch.full((pad, sel.shape[1]), -1, dtype=sel.dtype, device=sel.device)])
            if cos is not None:
                cos = torch.cat([cos, torch.zeros(pad, cos.shape[1], dtype=cos.dtype, device=cos.device)])
                sin = torch.cat([sin, torch.zeros(pad, sin.shape[1], dtype=sin.dtype, device=sin.device)])
        sel = sel.to(torch.int32).contiguous()
        goff = gather_offsets(sel).contiguous()
        s2 = sinks.float().repeat(2).contiguous()
        if cos is not None:
            o = ke[LNC](q.contiguous(), win.contiguous(), comp.contiguous(), sel, goff, s2, cos.float().contiguous(),
                        sin.float().contiguous(), float(scale))
        else:
            o = k[LNC](q.contiguous(), win.contiguous(), comp.contiguous(), sel, goff, s2, float(scale))
        if pad:
            o = o[:, :R] if split4 else o[:R]
        return o

    return run


def kv_gather_fn(tp=4, cp=16):
    """The world gather of KV-like rows as a CP all-gather then a TP all-gather in one kernel
    (coll_kernels.cp_tp_gather_kernel): x [r, W] (rank c * tp + t) -> [cp * tp * r, W] in rank-major order (the
    kernel's [TP, CP, r] blocks, transposed to [CP, TP, r])."""
    from dsv41pf.kernels.coll_kernels import cp_tp_gather_kernel

    k = _wrap("kv_cp_tp_gather", cp_tp_gather_kernel)
    cp_cells = tuple(tuple(c * tp + t for c in range(cp)) for t in range(tp))
    tp_cells = tuple(tuple(c * tp + t for t in range(tp)) for c in range(cp))

    def run(x):
        r, W = x.shape
        g = k[LNC](x.contiguous(), cp_cells=cp_cells, tp_cells=tp_cells)
        return g.view(tp, cp, r, W).transpose(0, 1).reshape(cp * tp * r, W)
    return run


def fence_fn():
    """The LNC2 fence before collectives (kernels/fence.py): x (any shape, even numel) -> a copy of x."""
    from dsv41pf.kernels.fence import fence_kernel

    k = _wrap("fence", fence_kernel)

    def run(x):
        n = x.numel()
        if n % 2 or n < 2:
            return x
        return k[LNC](x.contiguous().view(2, n // 2)).view(x.shape)
    return run


def actq_fn():
    """act_quant as an NKI custom call (a fusion barrier before GEMMs): x [M, K] bf16 -> bf16."""
    from dsv41pf.kernels.actq import act_quant_kernel

    k = _wrap("actq", act_quant_kernel)

    def run(x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        M = x2.shape[0]
        pad = (-M) % 256
        if pad:
            x2 = torch.cat([x2, torch.zeros(pad, x2.shape[1], dtype=x2.dtype, device=x2.device)])
        y = k[LNC](x2.contiguous())
        return (y[:M] if pad else y).reshape(shp)

    return run


def hc_fns():
    """(hc_front(h, pre_prev, fn, scale, base, normw) -> x, pre_next, post, comb; hc_post(y, h, post, comb) -> h)
    as NKI kernels (kernels/hc.py)."""
    from dsv41pf import ops
    from dsv41pf.kernels.hc import hc_front_kernel, hc_post_kernel

    kf = _wrap("hc_front", hc_front_kernel)
    kp = _wrap("hc_post", hc_post_kernel)

    def front(h, pre_prev, fn, scale, base, normw):
        R = h.shape[0]
        x, mix = kf[LNC](h.reshape(R, -1).contiguous(), pre_prev.float().contiguous(), fn.contiguous(), scale.float().reshape(1, -1),
                         base.float().reshape(1, -1), normw.float().reshape(1, -1), float(ops.EPS),
                         float(ops.HC_EPS), 20)
        return x, mix[:, :4], mix[:, 4:8], mix[:, 8:].reshape(R, 4, 4)

    def post(y, h, post_, comb):
        mix = torch.cat([torch.zeros_like(post_), post_, comb.reshape(comb.shape[0], 16)], 1).float().contiguous()
        return kp[LNC](y.to(torch.bfloat16).contiguous(), h.reshape(h.shape[0], -1).contiguous(), mix).view(h.shape)

    return front, post


def attn_front_fn():
    from dsv41pf import ops
    from dsv41pf.kernels.attn_front import attn_front_kernel

    k = _wrap("attn_front", attn_front_kernel)

    def run(x, wq_a, wkv, q_norm, kv_norm, cos, sin):
        return k[LNC](x.contiguous(), wq_a, wkv, q_norm.float().reshape(1, -1), kv_norm.float().reshape(1, -1),
                      cos.float().contiguous(), sin.float().contiguous(), float(ops.EPS))

    return run


def o_path_fn():
    from dsv41pf.kernels.o_path import o_path_kernel

    k = _wrap("o_path", o_path_kernel)
    return lambda o, wo_a, wo_b: k[LNC](o.contiguous(), wo_a, wo_b)


def route_fn():
    from dsv41pf.kernels.route import route_kernel

    k = _wrap("route", route_kernel)

    def run(x, gate_w, gate_b, route_scale):
        w, idx = k[LNC](x.contiguous(), gate_w, gate_b.float().reshape(1, -1), float(route_scale))
        return w, idx.long()

    return run


def linear_fns():
    from dsv41pf.kernels.linear import linear_kernel, shared_mlp_kernel

    kl = _wrap("linear", linear_kernel)
    km = _wrap("shared_mlp", shared_mlp_kernel)

    def lin(x, w, quant=True):
        shp = x.shape
        return kl[LNC](x.reshape(-1, shp[-1]).contiguous(), w, bool(quant)).view(*shp[:-1], w.shape[1])

    def mlp(x, w1, w3, w2, limit):
        return km[LNC](x.contiguous(), w1, w3, w2, float(limit))

    return lin, mlp


def make_kern(attention=True, indexer=True, moe=True):
    import os

    from dsv41pf.layer import Kern

    kern = Kern()
    if attention:
        kern.attention = attention_fn()
        kern.extras["attn_epi"] = os.environ.get("DSV41PF_ATTN_EPI", "1") == "1"
    if indexer:
        kern.indexer = indexer_fn()
    if moe:
        kern.moe = moe_fn()
    if os.environ.get("DSV41PF_TAIL_NKI", "1") == "1":
        kern.extras["tail_index"] = tail_index_fn()
        kern.extras["tail_cand"] = tail_cand_fn()
    import os

    if os.environ.get("DSV41PF_IFRONT_NKI", "1") == "1":
        from dsv41pf.kernels.index_front import index_front_kernel

        _kif = _wrap("index_front", index_front_kernel)
        kern.extras["index_front"] = lambda qr, x, wq, wp, c, s, sc: _kif[LNC](
            qr.contiguous(), x.contiguous(), wq, wp, c.float().contiguous(), s.float().contiguous(), float(sc))
    from dsv41pf import layer as _LY0
    if os.environ.get("DSV41PF_KVSRC_NKI", "0") == "1" or _LY0.FIX_ROWS:  # compressor + index keys of the kv-source layers (A1: row-count free)
        from dsv41pf.kernels.kv_src import kv_src_kernel
        from dsv41pf.ops import EPS as _EPS

        _kvs = _wrap("kv_src", kv_src_kernel)
        kern.extras["kv_src"] = lambda x, W, c, s: _kvs[LNC](
            x.contiguous(), W["cmp_wkv"], W["cmp_wgate"], W["cmp_norm"].reshape(1, -1).float(), W["idx_wk"],
            W["idx_knorm"].reshape(1, -1).float(), c.float().contiguous(), s.float().contiguous(), _EPS)
    if os.environ.get("DSV41PF_QB_NKI", "1") == "1":
        kern.extras["linear"] = linear_fns()[0]
    if os.environ.get("DSV41PF_SHARED_NKI", "1") == "1":
        kern.extras["shared_mlp"] = linear_fns()[1]
    from dsv41pf import layer as _LY
    if os.environ.get("DSV41PF_ROUTE_NKI", "1") == "1" or _LY.FIX_ROWS:  # A1 (FIX_ROWS): the row-count-free NKI gate
        kern.extras["route"] = route_fn()
    if os.environ.get("DSV41PF_OPATH_NKI", "1") == "1":
        kern.extras["o_path"] = o_path_fn()
    if os.environ.get("DSV41PF_FRONT_NKI", "1") == "1":
        kern.extras["attn_front"] = attn_front_fn()
    if os.environ.get("DSV41PF_HC_NKI", "1") == "1":
        from dsv41pf import ops as _ops

        _ops.set_hc(hc_fns())
    if os.environ.get("DSV41PF_KV_GATHER_NKI", "1") == "1":  # the two-stage NKI gather for the KV-like world gathers
        from dsv41pf import ops

        ops.set_kv_gather(kv_gather_fn())
    if os.environ.get("DSV41PF_COLL_FENCE", "0") == "1":  # LNC2 fence before every collective (Comm; unproven, off)
        from dsv41pf import ops

        ops.set_fence(fence_fn())
    if os.environ.get("DSV41PF_COLL_FENCE_OUT", "0") == "1":  # LNC2 fence after every collective (Comm; did not fix the tail race, off)
        from dsv41pf import ops

        ops.set_fence_out(fence_fn())
    if os.environ.get("DSV41PF_ACTQ_NKI", "1") == "1":
        from dsv41pf import ops

        ops.set_actq(actq_fn())
    return kern


def indexer_fn():
    from dsv41pf.kernels.indexer import indexer_prefill_topk

    k = _wrap("indexer", indexer_prefill_topk)

    def run(q, keys, w, bound, kvalid, lower_in=None):  # lower_in: per-row first eligible key (batched finals; None = 0)
        """q [R, 32, 128] bf16, keys [Kpad, 128] bf16, w [R, 32] (the reference's scaled weights), bound [R] i32 (last
        visible key), kvalid [1] i32 -> [R, 512] int32 (rows with < 512 eligible keys: canonical 0..511)."""
        R = q.shape[0]
        pad = (-R) % 128
        valid = torch.ones(R, dtype=torch.int32, device=q.device)
        wk = w.float() * (128 ** 0.5)  # the kernel scales relu(q.k) by 1/sqrt(128)
        if pad:
            q = torch.cat([q, torch.zeros(pad, *q.shape[1:], dtype=q.dtype, device=q.device)])
            wk = torch.cat([wk, torch.zeros(pad, wk.shape[1], dtype=wk.dtype, device=wk.device)])
            bound = torch.cat([bound, torch.zeros(pad, dtype=bound.dtype, device=bound.device)])
            valid = torch.cat([valid, torch.zeros(pad, dtype=torch.int32, device=q.device)])
        lower = torch.zeros_like(valid) if lower_in is None else torch.cat([lower_in.to(torch.int32), torch.zeros(pad, dtype=torch.int32, device=q.device)])  # noqa: E501
        out = k[LNC](q.contiguous(), keys.contiguous(), wk.contiguous(), bound.to(torch.int32).contiguous(), valid,
                     kvalid.to(torch.int32).reshape(1), lower)
        out = out[:R] if pad else out
        if out.shape[1] > 512:
            from dsv41pf import layer as _LY
            if _LY.FIX_ROWS:  # A1 (every bucket): the fp32 scores in NKI (a1_fix.rerank_score_kernel, row-count free)
                return rerank_fp32(out, q[:R], keys, w, bound[:R], lower=lower_in, score=_rr_score)
        return (rerank_fp32(out, q[:R], keys, w, bound[:R]) if lower_in is None else rerank_fp32(out, q[:R], keys, w, bound[:R], lower=lower_in)) if out.shape[1] > 512 else out  # noqa: E501

    return run


_RANK_BF16 = __import__("os").environ.get("DSV41PF_INDEXER_RANK", "f32") == "bf16"  # read at import (not in a trace)


def _rr_score(q, kc, w):
    """A1: s [R, C] = sum_h w relu(q_h . kc_c) in NKI (kernels/a1_fix.rerank_score_kernel)."""
    from dsv41pf.kernels.a1_fix import rerank_score_kernel
    return _wrap("a1_rerank_score", rerank_score_kernel)[LNC](q.contiguous(), kc.contiguous(), w.float().contiguous())


def rerank_fp32(cand, q, keys, w, bound, k=512, lower=None, score=None):
    """The exact FP32 top-k of the indexer score among BF16 candidates [R, C] (C >= k), ties by the lowest key
    position: score = sum_h w[h] * relu(q[h] . key) with q / keys / w as given (bf16 values), every product and sum in
    FP32 (the rule agreed with the decode GK's indexer). Positions > bound (canonical early-row candidates) are
    ineligible; a row with fewer than k eligible keys gets -1 in the rest. Returns int32 [R, k] in ascending position."""
    # the sorts run on fp32 copies (positions < 2**24 and 1 << 30 are exact in fp32; only the values are used):
    # torch-neuronx 2.14.3.1 (SDK 2.34) lowers every int32 / int64 device sort to an NKI bitonic radix sort over the
    # flattened [R, C] (2-3 passes of 2**19 elements, each followed by a gather), where 2.14.3.0 used the compiler
    # TopK; an fp32 sort takes the compiler TopK on both
    pos = torch.sort(cand.to(torch.float32), dim=-1).values.to(torch.int32)  # ascending
    ok = ((pos >= 0) if lower is None else (pos >= lower.to(torch.int32)[:, None])) & (pos <= bound.to(torch.int32)[:, None])
    kc = keys.index_select(0, pos.clamp(min=0).reshape(-1).to(torch.int64)).reshape(pos.shape[0], pos.shape[1], -1)
    if score is not None:  # (A1) the same scores from a row-count-independent kernel
        s = score(q.to(torch.bfloat16), kc.to(torch.bfloat16), w)
    else:
        d = torch.einsum("rhd,rcd->rhc", q.float(), kc.float())  # [R, 32, C] fp32
        s = (d.relu() * w.float()[:, :, None]).sum(1)  # [R, C]
    if _RANK_BF16:  # variant D: rank the BF16-rounded scores (ties: lowest position). Rounded with integer ops
        b = s.view(torch.int32)  # (round to nearest even on the bit pattern): XLA folds .to(bf16).float() away
        b = (b + 0x7FFF + ((b >> 16) & 1)) & -65536
        s = b.view(torch.float32)
    s = torch.where(ok, s, torch.full_like(s, float("-inf")))
    v, j = s.topk(k, dim=-1)
    sel = torch.where(v > float("-inf"), pos.gather(1, j), torch.full_like(j, -1, dtype=torch.int32))
    srt = torch.sort(torch.where(sel >= 0, sel, torch.full_like(sel, 1 << 30)).to(torch.float32), dim=-1).values.to(torch.int32)
    return torch.where(srt >= (1 << 30), torch.full_like(srt, -1), srt).to(torch.int32)


def tail_index_fn():
    """Candidate-source (L20) tail indexer: kernels/tail_index.py + the small final merges."""
    from dsv41pf.kernels.tail_index import TOPB, TOPK, geometry, tail_l20_kernel

    k = _wrap("tail_l20", tail_l20_kernel)

    def run(q, keys, w, bound):
        """q [R, 32, 128] bf16 (R <= 128), keys [Kp, 128] bf16, w [R, 32] (the reference's scaled weights), bound [R]
        i32 -> sel [R, 512] i32 key positions (-1: none), cand [R, 2048] i32 candidate block ids (-1: none)."""
        R = q.shape[0]
        assert R <= 128
        dev = q.device
        SEG, NS, SB, n0, BSEG, NBS = geometry(keys.shape[0])
        pad = 128 - R
        qp = torch.cat([q, torch.zeros(pad, *q.shape[1:], dtype=q.dtype, device=dev)]) if pad else q
        wp = w.float() * (128 ** 0.5)
        wp = torch.cat([wp, torch.zeros(pad, wp.shape[1], dtype=wp.dtype, device=dev)]) if pad else wp
        bp = bound.float()
        bp = torch.cat([bp, torch.full((pad,), -1.0, device=dev)]) if pad else bp
        kv, ki, bv, bi = k[LNC](qp.contiguous(), keys.contiguous(), wp.contiguous(), bp.reshape(128, 1).contiguous(),
                                -(-R // 8))
        kv, ki, bv, bi = kv[:R], ki[:R].long(), bv[:R], bi[:R].long()
        # snake index e of a winner inside its n-group -> column (e % 16) n / 16 + e // 16
        col = torch.arange(NS * TOPK, device=dev) // TOPK
        pos = (ki % 16) * (SEG // 16) + ki // 16 + (col * SEG)[None]
        v, j = kv.float().topk(TOPK, dim=-1)
        sel = torch.where(v > -1e38, pos.gather(1, j), torch.full_like(j, -1))
        c = torch.arange(2 * NBS * TOPB, device=dev)
        p, b = c // (NBS * TOPB), (c // TOPB) % NBS
        lb = (bi % 16) * (BSEG // 16) + bi // 16 + (b * BSEG)[None]  # block in the program's segment order
        gb = (p[None] + 2 * (lb // SB)) * SB + lb % SB
        v, j = bv.float().topk(TOPB, dim=-1)
        cand = torch.where(v > -1e38, gb.gather(1, j), torch.full_like(j, -1))
        return sel.to(torch.int32), cand.to(torch.int32)

    return run


def tail_cand_fn():
    """Candidate users (L24..36): kernels/tail_index.tail_cand_kernel + the top-512 merge."""
    from dsv41pf.kernels.tail_index import TOPK, geometry, tail_cand_kernel

    k = _wrap("tail_cand", tail_cand_kernel)

    def run(q, keys, w, bound, cand):
        """as tail_index_fn's sel, inside the candidate blocks cand [R, 2048] i32 (-1: none)."""
        R = q.shape[0]
        dev = q.device
        SEG, NS = geometry(keys.shape[0])[:2]
        pad = 128 - R
        qp = torch.cat([q, torch.zeros(pad, *q.shape[1:], dtype=q.dtype, device=dev)]) if pad else q
        wp = w.float() * (128 ** 0.5)
        wp = torch.cat([wp, torch.zeros(pad, wp.shape[1], dtype=wp.dtype, device=dev)]) if pad else wp
        bp = bound.float()
        bp = torch.cat([bp, torch.full((pad,), -1.0, device=dev)]) if pad else bp
        cp = torch.cat([cand, torch.full((pad, cand.shape[1]), -1, dtype=cand.dtype, device=dev)]) if pad else cand
        kv, ki = k[LNC](qp.contiguous(), keys.contiguous(), wp.contiguous(), bp.reshape(128, 1).contiguous(),
                        cp.to(torch.int32).contiguous(), -(-R // 8))
        kv, ki = kv[:R], ki[:R].long()
        col = torch.arange(NS * TOPK, device=dev) // TOPK
        pos = (ki % 16) * (SEG // 16) + ki // 16 + (col * SEG)[None]
        v, j = kv.float().topk(TOPK, dim=-1)
        return torch.where(v > -1e38, pos.gather(1, j), torch.full_like(j, -1)).to(torch.int32)

    return run


def moe_fn(limit=10.0, quant_inter=None):
    import os

    if quant_inter is None:
        quant_inter = os.environ.get("DSV41PF_MOE_QUANT", "1") == "1"
    from dsv41pf.kernels.moe import BLOCK, block_list, block_list_nki, dsv41_moe_kernel

    k = _wrap("moe", dsv41_moe_kernel) if not _moe_w8_mode(quant_inter) else _moe_w8_kernel(_moe_w8_mode(quant_inter))
    NOPAD = os.environ.get("DSV41PF_MOE_NOPAD", "1") == "1"

    def run(x, aff, gu, gu_s, dn, dn_s):
        """x [T, H] bf16 (act-quantized), aff [T, E] fp32 routing weights of the local experts -> [T, H] bf16."""
        T, H = x.shape
        E = aff.shape[1]
        if "blocklist" in os.environ.get("DSV41PF_ABLATE", ""):
            N = (T * min(6, E) + BLOCK - 1) // BLOCK + E
            tpti = torch.full((N * BLOCK,), -1, dtype=torch.int32, device=x.device)
            b2e = torch.zeros(N, 1, dtype=torch.int32, device=x.device)
            cond = torch.zeros(N + 1, dtype=torch.int32, device=x.device)
        else:
            tpti, b2e, cond = (block_list_nki if os.environ.get("DSV41PF_BL_NKI", "1") == "1" else block_list)(aff, BLOCK)
        if NOPAD:  # no zero pad row: empty slots (-1) are skipped by the kernel's DMAs (no 168 MB copy at 16K)
            return k[LNC](cond, x.contiguous(), aff.to(torch.bfloat16).reshape(-1, 1).contiguous(), gu, dn, tpti, b2e,
                          gu_s, dn_s, BLOCK, 0, float(limit), bool(quant_inter))
        xh = torch.cat([x, torch.zeros(1, H, dtype=x.dtype, device=x.device)]).contiguous()
        am = torch.cat([aff, torch.zeros(1, E, dtype=aff.dtype, device=aff.device)]).to(torch.bfloat16).reshape(-1, 1)
        out = k[LNC](cond, xh, am.contiguous(), gu, dn, tpti, b2e, gu_s, dn_s, BLOCK, 0, float(limit),
                     bool(quant_inter))
        return out[:T]

    return run


def _moe_w8_mode(quant_inter=True):
    """B4 routed-expert weight path (DSV41PF_MOE_W8A8=1 -> 2: gate/up W8A8 double_row + down W8A16; DSV41PF_MOE_W8MIX=1 ->
    1: fp8 weights straight to the PE, lossless W8A16; else 0: the shipped kernel). Only with quant_inter."""
    from dsv41pf.kernels.moe import W8_ENV

    return W8_ENV if quant_inter else 0


def _moe_w8_kernel(mode):
    from dsv41pf.kernels.moe import moe_kernel_variant

    return _wrap(f"moe_w8m{mode}", moe_kernel_variant(mode))
