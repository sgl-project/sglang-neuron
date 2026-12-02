# SPDX-License-Identifier: Apache-2.0
"""One Ergo decoder layer on the 128 ranks of a trn3.48xlarge (NKI, LNC1), prefill of one T-token chunk.

Rank r = 8 d + j (device d of 16, position j of 8) holds the residual rows of tokens r * Tr .. r * Tr + Tr - 1
(Tr = T / 128; device d's 8 ranks hold the CP block of Tb = T / 16 tokens), fp32.

attention:  xn = bf16(rms(h, attention_norm))                     own rows
            x_blk = all_gather[device](xn)                        the block, [Tb, H]
            q, k, v = attn_proj(x_blk) on KV head j (8 q heads)   attn_block.attn_proj_body
            prior:  local  = the block before's last 512 K/V      collective_permute (d-1, j) -> (d, j)
                    global = every earlier block's K/V            all_gather[head j: ranks j, 8 + j, ..], prior_len = d Tb
            o = o_proj partial (fp32)                             attn_block.attn_core_oproj_body
            a = reduce_scatter[device](o) -> own rows; h1 = gres(rms(bf16(a), post_attention_norm), h)
ffn:        x2 = bf16(rms(h1, ffn_norm))
  MoE       meta = router(x2); xg, mg = all_gather[world](x2, meta)
            shared: all_gather[device](x2) -> TP8 partial -> reduce_scatter[device] -> bf16 -> rms(shared scale)
            routed: moe_device_body (EP16 x TP8) -> e [T, H-slice j] fp32
                    all_to_all[head j](bf16 e) + fp32 sum -> block rows of slice j; all_to_all[device] -> own rows
            Cap > 0 (compile time): route-sparse dispatch / combine instead (moe_dispatch.py): each device pair
                    carries at most 8 Cap of a block's rows. Off by default: measured device-pair counts reach
                    900-1014 of 1024 rows, so only Cap = 128 is safe, and that is slower than the dense path.
            f = bf16(routed + shared)
  dense     all_gather[device](x2) -> TP8 ReLU^2 partial -> reduce_scatter[device] -> f = bf16(sum)
            h2 = gres(rms(f, post_ffn_norm), h1)
gres(b, r) = cb * b + cr * r with the reference's coefficients (host-computed, fp32).

Collectives that only move bytes use uint8 views (a 4-byte all_gather is not byte-exact on trn3); the reduce-scatters
are fp32 sums in a fixed rank order (fixed_order.rs_fixed: all_to_all + a rank-order sum), so a token's sums do not
depend on which rank holds its row (its offset in the chunk / span).
"""
import os as _os

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from .attn_block import attn_core_oproj_body, attn_global_loop_oproj_body, attn_proj_body
from . import cc_keep
from . import page_attn as _pa
from .fixed_order import rs_fixed
from .moe_device import _fence, _instr, SMALL as _MOE_SMALL, SMALL_T as _MOE_SMALL_T, XQ_SMALL, XQ_SRC, moe_device_body, moe_device_lists, xq_row_words, xq_rows_pack
from .moe_dispatch import moe_combine, moe_dispatch
from .moe_lists import _zero_hbm
from .mx_common import XQ_DMA, xperm_cols
from .router import NMETA, TOPK, router_meta
from .shared_tp import shared_partial_body

P = 128
COMBINE_BF16 = True    # MoE combine partials sent as bf16 (summed in fp32)
# local layers of the chunk program: the halo exchange (the tail K / V over the head group) is issued from inside the
# projections, right after the last token block's K / V (attn_proj_body after_tail), so it overlaps the remaining
# projections instead of following them (the attention waited ~0.16-0.18 ms for it on a 16K chunk). Same values
# 16K chunk: 693 -> ~687 ms (MXFP4), bit-identical (hardware)
HALO_EARLY = _os.environ.get("ERGO_HALO_EARLY", "1") == "1"
# chunk program (not resume): the attention o_proj partial in OPROJ_SPLIT column ranges, each reduce-scattered
# (rs_fixed: device all_to_all + rank-order sum) as soon as it is written, under the next range's matmuls; the rows
# reassembled by two copies. Same matmuls, same sums (bit-identical)
OPROJ_SPLIT = int(_os.environ.get("ERGO_OPROJ_SPLIT", "0"))
# chunk program (not resume, Tr = 128): each rank transposes its own normed rows for the QKV operand (64 PE transposes;
# the projections transposed every 128-row tile of the gathered block: 512) and the device all_gather carries the
# transposed tiles (the same bytes the projections built)
# HALO_EARLY + XT_SRC: 16K chunk 693 -> ~686 ms (MXFP4, 11 repeats 685-691, no NaN), 703 -> 694 ms (MXFP8),
# bit-identical (hardware)
XT_SRC = _os.environ.get("ERGO_XT_SRC", "1") == "1"
# HALO_EARLY / XT_SRC in the T = 8192 small program too (Tr 64, Tb = HALO): 300 / 3000 tokens ~-4 ms (MXFP4 and
# MXFP8), bit-identical to the flags-off program, no NaN (6 runs each, hardware). Not in the resume spans:
# with them on there (ERGO_ATT_RESUME, off), the 4096 span at N = 300 gave NaN / differing rows (MXFP4 2 / 6, MXFP8 5 / 6
# runs) where the flags-off span was clean, i.e. a race around the early halo send (its checkpoint read) is exposed
ATT_SMALL = _os.environ.get("ERGO_ATT_SMALL", "1") == "1"
ATT_RESUME = _os.environ.get("ERGO_ATT_RESUME", "0") == "1"
# resume spans: the copy-on-write of the tails entry (_cow_block, run-time-offset reads and writes of the tails pool)
# waits (run-time dependency) for the halo send's checkpoint reads of that pool (_tails_page_rw, run-time offset): the
# two were unordered (an experiment, off; alone it does not compile: neuronx-cc walrus dep_reduction assertion
# "Num descendents already zero"; with RESUME_DEP it compiles). Repro (MXFP8, N = 300, 3 processes x 10 runs,
# NaN or differing runs): flags-off base 1-3 / 30; ATT_RESUME 29-30 / 30; + RESUME_DEP 1 / 30; + both 4 / 30;
# HALO_EARLY alone in the span 4 / 30, XT_SRC alone 0 / 30
COW_FENCE = _os.environ.get("ERGO_COW_FENCE", "0") == "1"
# resume spans: one-trip loop fences before and after the halo / checkpoint head-group gather (off by default, for the
# repro)
RESUME_DEP = _os.environ.get("ERGO_RESUME_DEP", "0") == "1"
# resume-span repro: one-trip loop fences around further candidates (comma list): stg (the global layers' prior-page
# staging + gather), kgvg (the global kg / vg gathers and the span's store write), tailw (the local layers' tails
# checkpoint write), ring (the local layers' ring export). Counts (MXFP8, N = 300, ATT_RESUME + RESUME_DEP, 3 x 20
# runs, bad / 60): none 3, stg 21, kgvg 14, tailw 25, ring 31, all 20: every extra one-trip loop fence made it worse
RFENCE = set(x for x in _os.environ.get("ERGO_RFENCE", "").split(",") if x)
# T > SMALL_T dense path: the combine's sum of the 16 received partials as one 16-source dma_compute a 128-row block
# (HBM -> HBM, fp32 inside: bit-identical to the fixed-order Vector sum)
# instead of 16 loads + 15 Vector adds a block. 16K chunk 701/707/701 -> 698/703/698 ms (~-3 ms, MXFP4,
# bit-identical): off
COMBINE_DMA = _os.environ.get("ERGO_COMBINE_DMA", "0") == "1"
HALO = 512


def _rows_rms(src, w_bc, eps, dst, H, n, out_dtype, pre_round=False):
    """dst[n, H] = rms(src[n, H] (fp32 or bf16 HBM), w) -> out_dtype; pre_round: round src to bf16 first."""
    for r0 in range(0, n, P):
        m = min(P, n - r0)
        xs = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)[:m]
        if pre_round:
            xb = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf)[:m]
            xr = nl.ndarray((P, H), dtype=src.dtype, buffer=nl.sbuf)[:m]
            nisa.dma_copy(dst=xr, src=src[r0: r0 + m])
            nisa.tensor_copy(dst=xb, src=xr)
            nisa.tensor_copy(dst=xs, src=xb)
        else:
            xr = nl.ndarray((P, H), dtype=src.dtype, buffer=nl.sbuf)[:m]
            nisa.dma_copy(dst=xr, src=src[r0: r0 + m])
            nisa.tensor_copy(dst=xs, src=xr)
        sq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:m]
        junk = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)[:m]
        nisa.activation(dst=junk, op=nl.square, data=xs, reduce_op=nl.add, reduce_res=sq,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
        rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[:m]
        nisa.activation(dst=rs, op=nl.rsqrt, data=sq, scale=1.0 / H, bias=eps)
        o = nl.ndarray((P, H), dtype=out_dtype, buffer=nl.sbuf)[:m]
        nisa.scalar_tensor_tensor(dst=o, data=xs, op0=nl.multiply, operand0=rs, op1=nl.multiply, operand1=w_bc[:m])
        nisa.dma_copy(dst=dst[r0: r0 + m], src=o)


def _gres(branch, resid, coef, dst, H, n):
    """dst = cb * branch + cr * resid (fp32 HBM rows); coef SBUF fp32 [128, 2, H] (cb | cr on every partition)."""
    for r0 in range(0, n, P):
        m = min(P, n - r0)
        b = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)[:m]
        nisa.dma_copy(dst=b, src=branch[r0: r0 + m])
        r = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)[:m]
        nisa.dma_copy(dst=r, src=resid[r0: r0 + m])
        t = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)[:m]
        nisa.tensor_tensor(dst=t, data1=b, data2=coef[:m, 0, :], op=nl.multiply)
        u = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)[:m]
        nisa.tensor_tensor(dst=u, data1=r, data2=coef[:m, 1, :], op=nl.multiply)
        nisa.tensor_tensor(dst=t, data1=t, data2=u, op=nl.add)
        nisa.dma_copy(dst=dst[r0: r0 + m], src=t)


def _bc_row(src_1h, H, dtype=nl.float32):
    t = nl.ndarray((P, H), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=src_1h.ap(pattern=[[0, P], [1, H]], offset=0))
    return t


def _u8(t):
    """uint8 view of a 2-D HBM tensor [R, W] -> [R, W * itemsize]."""
    R, W = t.shape
    sz = {nl.bfloat16: 2, nl.float32: 4, nl.uint8: 1, nl.int32: 4, nl.uint32: 4}[t.dtype]
    return t.view(nl.uint8).reshape((R, W * sz))


def _copy_hbm(dst, src, n, W, dtype):
    for r0 in range(0, n, P):
        m = min(P, n - r0)
        t = nl.ndarray((P, W), dtype=dtype, buffer=nl.sbuf)[:m]
        nisa.dma_copy(dst=t, src=src[r0: r0 + m])
        nisa.dma_copy(dst=dst[r0: r0 + m], src=t)


def _dyn(dst, src_ap):
    return nisa.dma_copy(dst=dst, src=src_ap, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


def _sc_i(f):
    """[1, 1] f32 (an exact integer) -> [1, 1] int32."""
    t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=t, src=f)
    return t


def _floor_div(xf, k):
    """floor(x / k) of a [1, 1] f32 integer >= 0 (k a power of two)."""
    x = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=x, data=xf, op0=nl.multiply, operand0=1.0 / k)
    qi = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qi, src=x)                    # rounds; fixed to floor below
    qf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qf, src=qi)
    fx = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=fx, data1=qf, data2=x, op=nl.greater)
    nisa.tensor_tensor(dst=qf, data1=qf, data2=fx, op=nl.subtract)
    return qf


def _pool_slot_f(G, nslot, stat, per4):
    """[1, 1] f32 (layer index in the pool) nslot + slot value: the layer index is the segment's run-time base
    (rinfo[5] = first model layer L0, a multiple of 4; per4 = pool layers per 4 model layers) plus the static stat."""
    f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=f, src=G["l0_i"])
    nisa.tensor_scalar(dst=f, data=f, op0=nl.multiply, operand0=per4 / 4.0, op1=nl.add, operand1=float(stat))
    return f



def _page_of(G, c_i):
    """[1, 1] f32 page id of the request's chunk c_i ([1, 1] int32 SBUF): ptab [MAXC, 1] int32 HBM."""
    pid = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(pid, 0)
    _dyn(pid, G["ptab"].ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=c_i, indirect_dim=0))
    pf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pf, src=pid)
    return pf


def _prev_chunk_i(G):
    """[1, 1] int32 max(chunk_i - 1, 0)."""
    f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=f, src=G["chunk_i"])
    nisa.tensor_scalar(dst=f, data=f, op0=nl.add, operand0=-1.0, op1=nl.maximum, operand1=0.0)
    return _sc_i(f)


def _tails_rw(pool, lstat, G, c_i, buf, d, read):
    """Page-attached local tails: pool [48 local layers, NPAGE, 2, 512, d] (K then V of the last 512 positions of the
    chunk held by that page, as each rank computed them; device 15's are the next chunk's device-0 halo). Layer index
    3 L0 / 4 + lstat, page ptab[c_i]. read: buf [1024, d] <- entry; else entry <- buf."""
    NPG = pool.shape[1]
    rows = pool.shape[2] * pool.shape[3]
    v3 = pool.reshape((pool.shape[0] * NPG, rows, d))
    f = _pool_slot_f(G, NPG, lstat, 3)
    nisa.scalar_tensor_tensor(dst=f, data=f, op0=nl.multiply, operand0=float(NPG), op1=nl.add,
                              operand1=_page_of(G, c_i))
    bi = _sc_i(f)
    for r0 in range(0, rows, P):
        t = nl.ndarray((P, d), dtype=nl.bfloat16, buffer=nl.sbuf)
        if read:
            _dyn(t, v3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=bi, indirect_dim=0))
            nisa.dma_copy(dst=buf[r0:r0 + P], src=t)
        else:
            nisa.dma_copy(dst=t, src=buf[r0:r0 + P])
            nisa.dma_copy(dst=v3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=bi, indirect_dim=0),
                          src=t, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)


def _pad_limit(G, Tr, tag):
    """[P, 1] f32 SBUF, every partition: L - c T - r Tr, the number of this rank's rows (chunk rows r Tr ..) that are
    real tokens (rows at or past it are the padding of the last chunk); r = 8 d + j."""
    rf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rf, src=G["dev_i"])
    jf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=jf, src=G["pos_i"])
    nisa.scalar_tensor_tensor(dst=rf, data=rf, op0=nl.multiply, operand0=8.0, op1=nl.add, operand1=jf)
    cf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cf, src=G["chunk_i"])
    nisa.scalar_tensor_tensor(dst=rf, data=rf, op0=nl.multiply, operand0=float(Tr) / G["T"], op1=nl.add,
                              operand1=cf)                                   # c + r Tr / T
    lf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lf, src=G["len_i"])
    nisa.scalar_tensor_tensor(dst=lf, data=rf, op0=nl.multiply, operand0=-float(G["T"]), op1=nl.add, operand1=lf)
    lh = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.private_hbm, name=tag + "_h")
    nisa.dma_copy(dst=lh, src=lf)
    lb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lb, src=lh.ap(pattern=[[0, P], [1, 1]], offset=0))
    return lb


def _store_chunk_index(G, st, Tb, gstat):
    """Serving, paged: global store pool [n_global, NPAGE, 1024, d] viewed [n_global NPAGE, 1024, d]; chunk c of the
    request (SGLang page ptab[c], one 1024-row block on every rank: positions 16 Tb c + Tb d ..) of global layer gl
    is block gl NPAGE + ptab[c]."""
    f = _pool_slot_f(G, st.shape[1], gstat, 1)
    nisa.scalar_tensor_tensor(dst=f, data=f, op0=nl.multiply, operand0=float(st.shape[1]), op1=nl.add,
                              operand1=_page_of(G, G["chunk_i"]))
    return _sc_i(f)


def _store_write_small(kg, vg, W, G, d):
    """The small program's (T = 8192, Tb = 512) global store write, in the 16384 layout the decode reads: position p
    on device (p // 1024) % 16, row p % 1024 of the chunk's page. The chunk's 8192 positions are every row of the
    head-group gathers kg / vg [16 Tb, d] (device-major = position order), so device k < 8 writes kg rows
    [1024 k, 1024 k + 1024) into page ptab[c]; device k >= 8 holds none of them and writes the same rows of k - 8 into
    the sink page 0 (finite K / V, never read unmasked)."""
    st0 = W["kst"]
    NPG, RB = st0.shape[1], st0.shape[2]
    f32, bf16 = nl.float32, nl.bfloat16
    nsrc = kg.shape[0] // RB                                     # 8 source blocks of 1024 rows
    df = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=df, src=G["dev_i"])
    hi = _floor_div(df, nsrc)                                    # 0 (d < 8) or 1
    sf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)           # source block d % 8
    nisa.scalar_tensor_tensor(dst=sf, data=hi, op0=nl.multiply, operand0=-float(nsrc), op1=nl.add, operand1=df)
    lo = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)           # d < 8
    nisa.tensor_scalar(dst=lo, data=hi, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    pg = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)           # ptab[c] on d < 8, the sink page 0 else
    nisa.tensor_tensor(dst=pg, data1=_page_of(G, G["chunk_i"]), data2=lo, op=nl.multiply)
    f = _pool_slot_f(G, NPG, W["gstat"], 1)
    nisa.scalar_tensor_tensor(dst=f, data=f, op0=nl.multiply, operand0=float(NPG), op1=nl.add, operand1=pg)
    bi, si = _sc_i(f), _sc_i(sf)
    for st, src in ((W["kst"], kg), (W["vst"], vg)):
        s3 = st.reshape((st.shape[0] * NPG, RB, d))
        g3 = src.reshape((nsrc, RB, d))
        for r0 in range(0, RB, P):
            t = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
            _dyn(t, g3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=si, indirect_dim=0))
            nisa.dma_copy(dst=s3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=bi, indirect_dim=0),
                          src=t)


def _copy_page_rows(dst, st, G, gstat, CT, Tb, d):
    """dst [CT Tb, d] <- the request's chunks 0 .. CT - 1 of global layer gl (their pages ptab[c]; entries past the
    request's chunks are page 0, never read unmasked by the chunk loop)."""
    s3 = st.reshape((st.shape[0] * st.shape[1], Tb, d))
    base = _pool_slot_f(G, st.shape[1], gstat, 1)
    nisa.tensor_scalar(dst=base, data=base, op0=nl.multiply, operand0=float(st.shape[1]))
    for c in range(CT):
        ci = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(ci, c)
        f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=f, data1=base, data2=_page_of(G, ci), op=nl.add)
        bi = _sc_i(f)
        for r0 in range(0, Tb, P):
            t = nl.ndarray((P, d), dtype=nl.bfloat16, buffer=nl.sbuf)
            _dyn(t, s3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=bi, indirect_dim=0))
            nisa.dma_copy(dst=dst[c * Tb + r0: c * Tb + r0 + P], src=t)



def _ring_image_small(kb2, vb2, kh, vh, img, G, Tb, d, tag):
    """The ring image [2 RING, d] (K then V, index p % 1024) of a Tb = 512 block (the small prefill program, T = 8192):
    the block (positions 512 d ..) and its halo (the 512 before) fill the 1024 ring indices exactly, the block at
    [0, 512) and the halo at [512, 1024) on an even device, swapped on an odd one. No mask: block rows past L - 1 are
    future / pad positions the decode's ring positions put a RING below their own, outside every window. The parity
    picks the source by a dynamic offset (no arithmetic on the rows): cat = [block; halo; block] per K / V, ring half
    q of the image = cat block (d % 2) + q."""
    bf16, f32 = nl.bfloat16, nl.float32
    assert Tb == HALO
    cat = nl.ndarray((6 * Tb, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_cat")
    for w, (src, hal) in enumerate(((kb2, kh), (vb2, vh))):
        for k, s in enumerate((src, hal, src)):
            _copy_hbm(cat[(3 * w + k) * Tb:(3 * w + k + 1) * Tb], s, Tb, d, bf16)
    df = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=df, src=G["dev_i"])
    half = _floor_div(df, 2)
    odd = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                  # d % 2
    nisa.scalar_tensor_tensor(dst=odd, data=half, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=df)
    c3 = cat.reshape((6, Tb, d))
    for w in range(2):
        for q in range(2):
            bf_ = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=bf_, data=odd, op0=nl.add, operand0=float(3 * w + q))
            bi = _sc_i(bf_)
            for r0 in range(0, Tb, P):
                t = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
                _dyn(t, c3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=bi, indirect_dim=0))
                nisa.dma_copy(dst=img[w * 2 * Tb + q * Tb + r0: w * 2 * Tb + q * Tb + r0 + P], src=t)


def _ring_export(kb2, vb2, kh, vh, kr, vr, lstat, G, Tb, d, tag):
    """Serving, local layers: write the decode ring of cache slot g (positions [L - 512, L) at index p % 1024; L =
    the prompt end of this chunk, rinfo[4]) on device g % 16, ring slot g // 16 (kr / vr pools [n_local, NRS + 1,
    1024, d], the last slot the scratch; this layer's pool index 3 L0 / 4 + lstat). The device dl holding position L - 1 has all of them: its block (index i <= e = (L - 1) % 1024) and
    its halo (the 512 positions before the block, index 512 + r). It builds the 1024-row ring image; a head-group
    all_gather brings every device's image, and device g % 16 copies image dl (the others write the scratch).
    Tb = 512 (the small program, T = 8192): the image is _ring_image_small's, the rest as at Tb = 1024."""
    bf16, f32 = nl.bfloat16, nl.float32
    assert Tb in (1024, HALO)
    RG = 1024                                                    # ring positions (index p % RG)
    NRS = kr.shape[1] - 1
    lf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lf, src=G["len_i"])
    cf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cf, src=G["chunk_i"])
    le = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)       # L - 1 - c T: the end within this chunk
    nisa.scalar_tensor_tensor(dst=le, data=cf, op0=nl.multiply, operand0=-float(16 * Tb), op1=nl.add, operand1=lf)
    nisa.tensor_scalar(dst=le, data=le, op0=nl.add, operand0=-1.0)
    dl = _floor_div(le, Tb)
    img = nl.ndarray((2 * RG, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_img")
    if Tb == HALO:
        _ring_image_small(kb2, vb2, kh, vh, img, G, Tb, d, tag)
    else:
        _ring_image(kb2, vb2, kh, vh, img, le, dl, Tb, d, tag)
    nd = G["ndev"]
    ig = nl.ndarray((nd * 2 * RG, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_ig")
    ncc.all_gather(dsts=[_u8(ig)], srcs=[_u8(img)], replica_group=G["head"], collective_dim=0)
    cc_keep.after(tag + "_ig")
    # target ring slot: g // 16 on device g % 16, else the scratch NRS
    gf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gf, src=G["slot_i"])
    gq = _floor_div(gf, nd)
    gm = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=gm, data=gq, op0=nl.multiply, operand0=-float(nd), op1=nl.add, operand1=gf)
    df = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=df, src=G["dev_i"])
    mine = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mine, data1=gm, data2=df, op=nl.equal)
    rs = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                  # NRS + mine (g // 16 - NRS)
    nisa.tensor_scalar(dst=rs, data=gq, op0=nl.add, operand0=-float(NRS))
    nisa.tensor_tensor(dst=rs, data1=rs, data2=mine, op=nl.multiply)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.add, operand0=float(NRS))
    lb = _pool_slot_f(G, NRS + 1, lstat, 3)
    nisa.scalar_tensor_tensor(dst=rs, data=lb, op0=nl.multiply, operand0=float(NRS + 1), op1=nl.add, operand1=rs)
    rsi, dli = _sc_i(rs), _sc_i(dl)
    ig3 = ig.reshape((nd, 2 * RG, d))
    for w, ring in enumerate((kr.reshape((kr.shape[0] * (NRS + 1), RG, d)), vr.reshape((kr.shape[0] * (NRS + 1), RG, d)))):
        for r0 in range(0, RG, P):
            t = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
            _dyn(t, ig3.ap(pattern=[[d, P], [1, d]], offset=(w * RG + r0) * d, scalar_offset=dli, indirect_dim=0))
            nisa.dma_copy(dst=ring.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=rsi, indirect_dim=0),
                          src=t, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)


def _ring_image(kb2, vb2, kh, vh, img, le, dl, Tb, d, tag):
    """The ring image of a Tb = 1024 block (_ring_export): index i <= e = (L - 1) % 1024 the block's row i, i > e the
    halo row i - 512 (i >= 512) or the block's (a future / pad position)."""
    bf16, f32 = nl.bfloat16, nl.float32
    e = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=e, data=dl, op0=nl.multiply, operand0=-float(Tb), op1=nl.add, operand1=le)
    eh = nl.ndarray((1, 1), dtype=f32, buffer=nl.private_hbm, name=tag + "_eh")
    nisa.dma_copy(dst=eh, src=e)
    eb = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=eb, src=eh.ap(pattern=[[0, P], [1, 1]], offset=0))
    for w, (src, hal) in enumerate(((kb2, kh), (vb2, vh))):
        for r0 in range(0, Tb, P):
            a = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=a, src=src[r0: r0 + P])
            if r0 >= Tb // 2:
                # index i > e: the halo row i - 512 (the previous 1024-cycle); m = (i <= e)
                b = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=b, src=hal[r0 - Tb // 2: r0 - Tb // 2 + P])
                io = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                nisa.iota(io, pattern=[[0, 1]], offset=r0, channel_multiplier=1)
                m = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=m, data1=io, data2=eb, op=nl.less_equal)
                mi = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=mi, data=m, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
                af = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=af, data=a, op0=nl.multiply, operand0=m)
                bfm = nl.ndarray((P, d), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=bfm, data=b, op0=nl.multiply, operand0=mi)
                nisa.tensor_tensor(dst=a, data1=af, data2=bfm, op=nl.add)       # exact: one term is 0
            nisa.dma_copy(dst=img[w * Tb + r0: w * Tb + r0 + P], src=a)


# ------------------------------------------------------------------------------------------- the resume program
# A T_r-token span (RESUME_TS) starting at any position o with o % 1024 == 0 (rinfo[6] = o): device d holds positions
# o + Tb d .. (Tb = T_r / 16, Tr = T_r / 128 rows a rank), and the caches keep the 16384 layout (position p: store row p % 1024 of
# page ptab[p // 16384] on device (p // 1024) % 16; the tails entry of device k of page P the 512 positions before
# 16384 c + 1024 (k + 1)). rinfo[7] = a copy-on-write source page (0: none): the request's page of chunk o // 16384
# (ptab[c_o], its own) starts as a copy of that page's blocks below o (devices k < (o / 1024) % 16, store rows and
# tails), and everything the span reads of chunk c_o comes from the source.
# the resume span T_r a program compiles at (Tb = 128: a halo over four devices; 256: two; 512: one)
RESUME_TS = (2048, 4096, 8192)
RB = 1024                  # a page's rows on a device (the 16384 layout's block)
CHUNK_POS = 16 * RB        # positions of a page


def _f(G, key):
    """[1, 1] f32 copy of an int32 rinfo field."""
    f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=f, src=G[key])
    return f


def _mod16(xf):
    """x mod 16 of a [1, 1] f32 integer >= 0."""
    q = _floor_div(xf, 16)
    m = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=m, data=q, op0=nl.multiply, operand0=-16.0, op1=nl.add, operand1=xf)
    return m


def _ptab_f(G, idx_f, rows):
    """[1, 1] f32 ptab[idx] (an f32 integer index), 0 (the sink page) when idx >= rows (no static read past the
    table: a run-time index out of the table would read outside the tensor)."""
    ci = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ci, data=idx_f, op0=nl.minimum, operand0=float(rows - 1), op1=nl.maximum, operand1=0.0)
    pf = _page_of(G, _sc_i(ci))
    inside = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=inside, data=idx_f, op0=nl.less, operand0=float(rows))
    nisa.tensor_tensor(dst=pf, data1=pf, data2=inside, op=nl.multiply)
    return pf


def resume_scalars(G):
    """The span's run-time values ([1, 1] f32 SBUF), once a segment: o, k0 = (o / 1024) % 16 (the store device of
    position o, = the blocks of page c_o below o), c_o = o // 16384, z = (o == 0), the copy-on-write source src and
    cow = (src > 0), the request's own pages of chunks c_o and c_o + 1 (the span may cross one page boundary; past
    the table: the sink), the page the span reads chunk c_o from (src under copy-on-write), the tails page of
    boundary o (the page of position o - 1: chunk c_o's read page when k0 > 0, else ptab[c_o - 1]) and the device s
    = (k0 - 1) % 16 holding that checkpoint; this device's i = (d - k0) % 16 (its store block's offset in the span,
    < 4 inside it) and the copy-on-write flag of its block (cow and d < k0)."""
    rows = G["ptab"].shape[0]
    of = _f(G, "o_i")
    ob = _floor_div(of, RB)                                   # o / 1024
    k0 = _mod16(ob)
    co = _floor_div(of, CHUNK_POS)
    z = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=z, data=of, op0=nl.equal, operand0=0.0)
    src = _f(G, "src_i")
    cow = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=cow, data=src, op0=nl.greater, operand0=0.0)
    own0 = _ptab_f(G, co, rows)
    c1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=c1, data=co, op0=nl.add, operand0=1.0)
    own1 = _ptab_f(G, c1, rows)
    rd0 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)  # own0 + cow (src - own0)
    nisa.tensor_tensor(dst=rd0, data1=src, data2=own0, op=nl.subtract)
    nisa.tensor_tensor(dst=rd0, data1=rd0, data2=cow, op=nl.multiply)
    nisa.tensor_tensor(dst=rd0, data1=rd0, data2=own0, op=nl.add)
    cm1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=cm1, data=co, op0=nl.add, operand0=-1.0, op1=nl.maximum, operand1=0.0)
    prev = _ptab_f(G, cm1, rows)
    k0z = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)  # k0 == 0: the boundary o ends the previous page
    nisa.tensor_scalar(dst=k0z, data=k0, op0=nl.equal, operand0=0.0)
    tpg = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)  # rd0 + k0z (prev - rd0)
    nisa.tensor_tensor(dst=tpg, data1=prev, data2=rd0, op=nl.subtract)
    nisa.tensor_tensor(dst=tpg, data1=tpg, data2=k0z, op=nl.multiply)
    nisa.tensor_tensor(dst=tpg, data1=tpg, data2=rd0, op=nl.add)
    s_ = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=s_, data=k0, op0=nl.add, operand0=15.0)
    s_ = _mod16(s_)
    df = _f(G, "dev_i")
    di_ = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=di_, data1=df, data2=k0, op=nl.subtract)
    nisa.tensor_scalar(dst=di_, data=di_, op0=nl.add, operand0=16.0)
    di_ = _mod16(di_)
    cwd = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=cwd, data1=df, data2=k0, op=nl.less)
    nisa.tensor_tensor(dst=cwd, data1=cwd, data2=cow, op=nl.multiply)
    return dict(o=of, k0=k0, co=co, z=z, src=src, cow=cow, own0=own0, own1=own1, rd0=rd0, tpg=tpg, s=s_, dev=df,
                i=di_, cwd=cwd)


def _blk_page(R, i_f):
    """[1, 1] f32: the own page of the span's store block i (0..3; position o + 1024 i): own0, or own1 past the page
    boundary (k0 + i >= 16)."""
    x = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=x, data1=R["k0"], data2=i_f, op=nl.add)
    nisa.tensor_scalar(dst=x, data=x, op0=nl.greater, operand0=15.5)         # crosses
    pg = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)                     # own0 + x (own1 - own0)
    nisa.tensor_tensor(dst=pg, data1=R["own1"], data2=R["own0"], op=nl.subtract)
    nisa.tensor_tensor(dst=pg, data1=pg, data2=x, op=nl.multiply)
    nisa.tensor_tensor(dst=pg, data1=pg, data2=R["own0"], op=nl.add)
    return pg


def _mine_i(R, nblk):
    """(valid, i): this device's span block i = (d - k0) % 16 when i < nblk (valid 1), else 0 (valid 0)."""
    v = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=v, data=R["i"], op0=nl.less, operand0=float(nblk))
    i_ = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=i_, data1=R["i"], data2=v, op=nl.multiply)
    return v, i_


def _cow_block(v3, lay_f, NPG, R, d, rows, after=()):
    """Copy-on-write of one layer's page block: v3 [layers NPG, rows, d] (a store or tails pool's page-first view);
    block lay NPG + src -> lay NPG + own0 on a device whose block lies below o (cwd), else the sink page onto itself."""
    sp = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sp, data1=R["src"], data2=R["cwd"], op=nl.multiply)
    dp = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=dp, data1=R["own0"], data2=R["cwd"], op=nl.multiply)
    for pg in (sp, dp):
        nisa.scalar_tensor_tensor(dst=pg, data=lay_f, op0=nl.multiply, operand0=float(NPG), op1=nl.add, operand1=pg)
    si, oi = _sc_i(sp), _sc_i(dp)
    for r0 in range(0, rows, P):
        t = nl.ndarray((P, d), dtype=nl.bfloat16, buffer=nl.sbuf)
        rd = _dyn(t, v3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=si, indirect_dim=0))
        wr = nisa.dma_copy(dst=v3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=oi, indirect_dim=0), src=t,
                           dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
        for a in after:     # COW_FENCE: the pool's earlier run-time-offset reads complete first
            for ins in (rd, wr):
                _instr(ins).depends_on(_instr(a), kind=nisa.dependency.runtime)


def _store_write_resume(kg, vg, W, G, R, d):
    """The span's global store write in the 16384 layout: kg / vg [T_r, d] hold its positions in order, so store device
    k with i = (k - k0) % 16 < T_r / 1024 writes rows [1024 i, 1024 i + 1024) into its block of the page of position
    o + 1024 i (own0 / own1); the other devices write rows of block 0 into the sink page 0. Under copy-on-write a
    device whose block lies below o first copies it from the source page."""
    st0 = W["kst"]
    NPG = st0.shape[1]
    nsrc = kg.shape[0] // RB
    v, i_ = _mine_i(R, nsrc)
    pg = _blk_page(R, i_)
    nisa.tensor_tensor(dst=pg, data1=pg, data2=v, op=nl.multiply)
    lay = _pool_slot_f(G, NPG, W["gstat"], 1)
    f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=f, data=lay, op0=nl.multiply, operand0=float(NPG), op1=nl.add, operand1=pg)
    bi, si = _sc_i(f), _sc_i(i_)
    for st, src in ((W["kst"], kg), (W["vst"], vg)):
        s3 = st.reshape((st.shape[0] * NPG, RB, d))
        _cow_block(s3, lay, NPG, R, d, RB)
        g3 = src.reshape((nsrc, RB, d))
        for r0 in range(0, RB, P):
            t = nl.ndarray((P, d), dtype=nl.bfloat16, buffer=nl.sbuf)
            _dyn(t, g3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=si, indirect_dim=0))
            nisa.dma_copy(dst=s3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=bi, indirect_dim=0),
                          src=t)


def _copy_prior_pages(dst, st, G, R, gstat, CT, d):
    """dst [CT 1024, d] <- this rank's block of the request's chunks 0 .. CT - 1 of global layer gl (pages ptab[c];
    chunk c_o's from the read page rd0, the copy-on-write source; entries past the request's chunks are page 0,
    masked by the prior length o)."""
    NPG = st.shape[1]
    s3 = st.reshape((st.shape[0] * NPG, RB, d))
    base = _pool_slot_f(G, NPG, gstat, 1)
    nisa.tensor_scalar(dst=base, data=base, op0=nl.multiply, operand0=float(NPG))
    rows = G["ptab"].shape[0]
    for c in range(CT):
        cf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(cf, float(c))
        pg = _ptab_f(G, cf, rows)
        eq = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)          # c == c_o: the read page
        nisa.tensor_tensor(dst=eq, data1=cf, data2=R["co"], op=nl.equal)
        dlt = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dlt, data1=R["rd0"], data2=pg, op=nl.subtract)
        nisa.tensor_tensor(dst=dlt, data1=dlt, data2=eq, op=nl.multiply)
        nisa.tensor_tensor(dst=pg, data1=pg, data2=dlt, op=nl.add)
        nisa.tensor_tensor(dst=pg, data1=pg, data2=base, op=nl.add)
        bi = _sc_i(pg)
        for r0 in range(0, RB, P):
            t = nl.ndarray((P, d), dtype=nl.bfloat16, buffer=nl.sbuf)
            _dyn(t, s3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=bi, indirect_dim=0))
            nisa.dma_copy(dst=dst[c * RB + r0: c * RB + r0 + P], src=t)


def _tails_page_rw(pool, lstat, G, page_f, buf, d, read):
    """_tails_rw at a page given as a [1, 1] f32 value."""
    NPG = pool.shape[1]
    rows = pool.shape[2] * pool.shape[3]
    v3 = pool.reshape((pool.shape[0] * NPG, rows, d))
    f = _pool_slot_f(G, NPG, lstat, 3)
    nisa.scalar_tensor_tensor(dst=f, data=f, op0=nl.multiply, operand0=float(NPG), op1=nl.add, operand1=page_f)
    bi = _sc_i(f)
    reads = []
    for r0 in range(0, rows, P):
        t = nl.ndarray((P, d), dtype=nl.bfloat16, buffer=nl.sbuf)
        if read:
            reads.append(_dyn(t, v3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=bi, indirect_dim=0)))
            nisa.dma_copy(dst=buf[r0:r0 + P], src=t)
        else:
            nisa.dma_copy(dst=t, src=buf[r0:r0 + P])
            nisa.dma_copy(dst=v3.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=bi, indirect_dim=0),
                          src=t, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    return reads


# the head-group gather of the local layers (resume): per device units of Tb rows (Tb = T_r / 16: 256 or 512): its
# block's K, V, then the tails entry it read, nt = HALO / Tb units of K and nt of V (unit_layout)
U_K, U_V, U_TK = 0, 1, 2


def unit_layout(Tb):
    """(nt, U_TV, UNITS): the checkpoint's units per K / V, the first V checkpoint unit, the units a device sends."""
    nt = HALO // Tb
    return nt, U_TK + nt, 2 + 2 * nt


def _unit_flat(R, u_f, kv, Tb):
    """[1, 1] f32 flat unit index (in hg viewed [16 UNITS, Tb, d]) of the span-relative unit u of K (kv 0) or V
    (kv 1): u < nt the checkpoint before o (device s's tails entry), u >= nt the block of device u - nt. Positions:
    unit u holds o - 512 + Tb u .. + Tb - 1."""
    nt, U_TV, UNITS = unit_layout(Tb)
    lt = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lt, data=u_f, op0=nl.less, operand0=float(nt))
    a = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)                  # tail: UNITS s + U_T* + u
    nisa.scalar_tensor_tensor(dst=a, data=R["s"], op0=nl.multiply, operand0=float(UNITS), op1=nl.add, operand1=u_f)
    nisa.tensor_scalar(dst=a, data=a, op0=nl.add, operand0=float(U_TV if kv else U_TK))
    b = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)                  # block: UNITS (u - nt) + U_K / U_V
    nisa.tensor_scalar(dst=b, data=u_f, op0=nl.add, operand0=-float(nt), op1=nl.multiply, operand1=float(UNITS))
    nisa.tensor_scalar(dst=b, data=b, op0=nl.add, operand0=float(U_V if kv else U_K))
    nisa.tensor_tensor(dst=a, data1=a, data2=b, op=nl.subtract)               # b + lt (a - b)
    nisa.tensor_tensor(dst=a, data1=a, data2=lt, op=nl.multiply)
    nisa.tensor_tensor(dst=a, data1=a, data2=b, op=nl.add)
    return a


def _copy_unit(dst, hv, flat_f, Tb, d):
    """dst [Tb, d] <- unit flat_f of hv [16 UNITS, Tb, d]."""
    fi = _sc_i(flat_f)
    for r0 in range(0, Tb, P):
        t = nl.ndarray((P, d), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=hv.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=fi, indirect_dim=0))
        nisa.dma_copy(dst=dst[r0: r0 + P], src=t)


# resume span, local layers: fences (one-trip loop barriers, moe_device._fence) around the head-group gather of the
# halo / checkpoint units: before it (the send buffer's DMA writes -- the checkpoint is a run-time-offset tails read --
# are not otherwise ordered before the collective) and after it (the halo / checkpoint / ring copies read the gathered
# units at run-time offsets outside any loop, not otherwise ordered after the collective). Measured not helpful at
# the base timing: off by default. ERGO_RESUME_DEP=1 adds them (flag defined above)
# the small MoE path (T <= SMALL_T: resume spans, the small program): the shared expert issued after the routed
# experts instead of before. Before them, its collectives (rs_fixed's device all_to_all) were in flight while the
# small path reached its first loop boundaries (the fence before the h gathers, the overflow loops: 0 trips at few
# tokens), and a 300-token span read wrong rows on some executions (MXFP4 15 / 100 NaN, MXFP8 4 / 100); after them:
# MXFP4 0 / 200, MXFP8 4 / 200 (hardware; same math: byte-identical). ERGO_SHARED_AFTER=0 restores
SHARED_AFTER = _os.environ.get("ERGO_SHARED_AFTER", "1") == "1"
# where the routed experts' step 1 runs (moe_device_lists: lists, slot bases, clamp; reads only the gathered meta mg):
# "mid" after the shared expert's partial, before its reduction; "rs" after the reduction, before its norm; "pre"
# before the shared expert; "0" inside moe_device_body (after the shared expert's norm: it held ~0.5 ms of a 16K
# layer's critical path). Same instructions, same values in every placement. Layers whose shared expert runs after the
# routed experts (SHARED_AFTER) keep "0"
LISTS_EARLY = _os.environ.get("ERGO_MOE_LISTS_EARLY", "mid")


def _local_resume_send(kb2, vb2, W, G, R, Tb, d, n):
    """_local_resume's send buffer and head-group all_gather (issued early by HALO_EARLY) -> hg."""
    bf16 = nl.bfloat16
    nd = G["ndev"]
    nt, U_TV, UNITS = unit_layout(Tb)
    sb = nl.ndarray((UNITS * Tb, d), dtype=bf16, buffer=nl.private_hbm, name=n("rsend"))
    _copy_hbm(sb[U_K * Tb:(U_K + 1) * Tb], kb2, Tb, d, bf16)
    _copy_hbm(sb[U_V * Tb:(U_V + 1) * Tb], vb2, Tb, d, bf16)
    # this device's checkpoint at boundary o (page tpg); device s's is the one the span needs
    reads = _tails_page_rw(W["tails"], W["lstat"], G, R["tpg"], sb[U_TK * Tb:UNITS * Tb], d, read=True)
    hg = nl.ndarray((nd * UNITS * Tb, d), dtype=bf16, buffer=nl.private_hbm, name=n("rhalog"))
    if RESUME_DEP:
        _fence(n("rsfence"))
    ncc.all_gather(dsts=[_u8(hg)], srcs=[_u8(sb)], replica_group=G["head"], collective_dim=0)
    cc_keep.after(n("rhalog"))
    if RESUME_DEP:
        _fence(n("rgfence"))
    return hg, reads


def _local_resume(kb2, vb2, W, G, R, Tb, d, n, hg=None):
    """hg: (gathered, checkpoint reads) from an early _local_resume_send."""
    """The local layer's halo, tails and ring of a resume span (module notes above). Returns (kh, vh [512, d], plen
    [1, 1] int32 SBUF): device d's prior is the 512 positions before o + Tb d -- units d .. d + nt - 1 of [checkpoint
    before o (512); blocks of devices 0..15] -- except at o = 0, where device d < nt has only the d Tb positions of
    the blocks before its own (units nt .., prior d Tb; attention_cte reads the first prior_used_len keys)."""
    bf16, f32 = nl.bfloat16, nl.float32
    nd = G["ndev"]
    nt, U_TV, UNITS = unit_layout(Tb)
    NPG = W["tails"].shape[1]
    if hg is None:
        hg = _local_resume_send(kb2, vb2, W, G, R, Tb, d, n)
    hg, ck_reads = hg
    hv = hg.reshape((nd * UNITS, Tb, d))
    # halo units u0 + h (h < nt), u0 = d, or nt when o = 0 and d < nt
    early = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)              # o == 0 and d < nt
    nisa.tensor_scalar(dst=early, data=R["dev"], op0=nl.less, operand0=float(nt))
    nisa.tensor_tensor(dst=early, data1=early, data2=R["z"], op=nl.multiply)
    u0 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                  # d + early (nt - d)
    nisa.tensor_scalar(dst=u0, data=R["dev"], op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(nt))
    nisa.tensor_tensor(dst=u0, data1=u0, data2=early, op=nl.multiply)
    nisa.tensor_tensor(dst=u0, data1=u0, data2=R["dev"], op=nl.add)
    kh = nl.ndarray((HALO, d), dtype=bf16, buffer=nl.private_hbm, name=n("khalo"))
    vh = nl.ndarray((HALO, d), dtype=bf16, buffer=nl.private_hbm, name=n("vhalo"))
    for h_ in range(nt):
        u = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=u, data=u0, op0=nl.add, operand0=float(h_))
        for kv, dst in ((0, kh), (1, vh)):
            _copy_unit(dst[h_ * Tb:(h_ + 1) * Tb], hv, _unit_flat(R, u, kv, Tb), Tb, d)
    # prior length: 512; at o = 0 d Tb on device d < nt
    pf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                  # 512 - early (512 - Tb d)
    nisa.tensor_scalar(dst=pf, data=R["dev"], op0=nl.multiply, operand0=float(Tb), op1=nl.add,
                       operand1=-float(HALO))
    nisa.tensor_tensor(dst=pf, data1=pf, data2=early, op=nl.multiply)
    nisa.tensor_scalar(dst=pf, data=pf, op0=nl.add, operand0=float(HALO))
    plen = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=plen, src=pf)
    # copy-on-write of this layer's tails entry (devices below k0), then the span's checkpoints: store device k with
    # i = (k - k0) % 16 < T_r / 1024 writes the 512 positions before o + 1024 (i + 1) -- units 1024 (i + 1) / Tb ..
    # + nt -- into its entry of that boundary's page; the other devices write the sink page
    t3 = W["tails"].reshape((W["tails"].shape[0] * NPG, 2 * HALO, d))
    lay = _pool_slot_f(G, NPG, W["lstat"], 3)
    _cow_block(t3, lay, NPG, R, d, 2 * HALO, after=ck_reads if COW_FENCE else ())
    nblk = G["T"] // RB
    v, i_ = _mine_i(R, nblk)
    pg = _blk_page(R, i_)
    nisa.tensor_tensor(dst=pg, data1=pg, data2=v, op=nl.multiply)
    tw = nl.ndarray((2 * HALO, d), dtype=bf16, buffer=nl.private_hbm, name=n("rtw"))
    for h_ in range(nt):
        u = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=u, data=i_, op0=nl.multiply, operand0=float(RB // Tb),
                           op1=nl.add, operand1=float(RB // Tb + h_))
        for kv in range(2):
            r0_ = kv * HALO + h_ * Tb
            _copy_unit(tw[r0_:r0_ + Tb], hv, _unit_flat(R, u, kv, Tb), Tb, d)
    if "tailw" in RFENCE:
        _fence(n("rf_tw0"))
    _tails_page_rw(W["tails"], W["lstat"], G, pg, tw, d, read=False)
    if "tailw" in RFENCE:
        _fence(n("rf_tw1"))
    if "ring" in RFENCE:
        _fence(n("rf_rg0"))
    _ring_export_resume(hv, W, G, R, Tb, d, n)
    if "ring" in RFENCE:
        _fence(n("rf_rg1"))
    return kh, vh, plen, hv


# ------------------------------------------------------------------------- position-aligned attention (resume)
# The chunk program computes a query's attention in its device's 1024-row block: one attention_cte call with the
# block's 1024 queries (the query at row p % 1024), the block's keys and a prior (local: the 512 positions before the
# block; global: the chunk's keys, prior_used_len = 1024 (p % 16384 // 1024)), then (global) one call per earlier
# page, merged in page order. attention_cte's tiling, its sections and its per-query-group choices (which exp engine,
# which tiles a group skips) follow those static shapes and the query's row, so a resume span (256 or 512 rows a
# device, from any 1024-aligned o) computed its rows' attention in other tiles and rounded them differently. With
# ALIGN the span runs exactly the chunk program's calls for each of its devices' rows: a 1024-row query block holding
# the device's rows at their offset in the block (the other rows zero; queries are independent), the block's keys and
# the same prior, and only the device's rows go on to the o_proj. ERGO_RESUME_ALIGN=0 at compile time: the span's
# own (cheaper, placement-dependent) calls.
ALIGN = _os.environ.get("ERGO_RESUME_ALIGN", "1") == "1"
# placement probes only (compile time): a segment runs its first ERGO_DBG_LAYERS layers, the last one returning after
# its attention (ERGO_DBG_STAGE=attn: h1; oproj: the o_proj rows)
DBG_LAYERS = int(_os.environ.get("ERGO_DBG_LAYERS", "0"))
DBG_STAGE = _os.environ.get("ERGO_DBG_STAGE", "")
# debug (compile time): per layer li of a segment, 6 bits at 2^(6 li): 1 h1 (after attention) non-finite, 2 this
# rank's routed partials e_full non-finite, 4 the combined routed rows eb non-finite, 8 h2 non-finite, 16 / 32 the
# small MoE path's overflow item count (min 3); the segment's flag output carries them (rank-local)
DBG_NANTAP = _os.environ.get("ERGO_DBG_NANTAP", "0") == "1"


def _tapadd(G, v, li_bit):
    c = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=c, data=v, op0=nl.multiply, operand0=float(2 ** (6 * G["tap_li"] + li_bit)))
    nisa.tensor_tensor(dst=G["tap"], data1=G["tap"], data2=c, op=nl.add)


def _tapitems(G, v):
    if not DBG_NANTAP or "tap_li" not in G:
        return
    c = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=c, data=v, op0=nl.minimum, operand0=3.0)
    _tapadd(G, c, 4)


def _nantap(G, t, rows, cols, bit):
    """Adds 2^(6 li + bit) to G["tap"] when the HBM tensor t[0:rows, 0:cols] has a non-finite element."""
    if not DBG_NANTAP or "tap_li" not in G:
        return
    f32 = nl.float32
    tot = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(tot, 0.0)
    for r0 in range(0, rows, P):
        m = min(P, rows - r0)
        for c0 in range(0, cols, 2048):
            cw = min(2048, cols - c0)
            x = nl.ndarray((P, cw), dtype=t.dtype, buffer=nl.sbuf)[:m]
            nisa.dma_copy(dst=x, src=t[r0:r0 + m, c0:c0 + cw])
            z = nl.ndarray((P, cw), dtype=f32, buffer=nl.sbuf)[:m]
            nisa.tensor_scalar(dst=z, data=x, op0=nl.multiply, operand0=0.0)       # NaN where non-finite, else 0
            rs = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:m]
            nisa.tensor_reduce(dst=rs, op=nl.add, data=z, axis=1)
            on = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:m]
            nisa.memset(on, 1.0)
            ps = nl.ndarray((1, 1), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(ps, on, rs)
            sv = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=sv, src=ps)
            nisa.tensor_tensor(dst=tot, data1=tot, data2=sv, op=nl.add)
    bad = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=bad, data1=tot, data2=tot, op=nl.equal)            # 1 finite, 0 NaN
    nisa.tensor_scalar(dst=bad, data=bad, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    _tapadd(G, bad, bit)


def _dbg(G, stage):
    """The debug stage applies to the segment's last layer run (G["dbg_last"])."""
    return DBG_STAGE == stage and G.get("dbg_last", False)


def _span_block(G, R, Tb, CT):
    """This device's span rows o + Tb d .. in the 16384 layout -> f32 [1, 1]: (c, b, r) the chunk (clamped to CT - 1:
    rows past the staged pages are pad rows), the 1024-row block in the chunk, and the rows' offset in the block in
    units of Tb (Tb d % 1024 / Tb)."""
    f32 = nl.float32
    p = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=p, data=R["dev"], op0=nl.multiply, operand0=float(Tb), op1=nl.add, operand1=R["o"])
    pb = _floor_div(p, RB)
    c = _floor_div(pb, 16)
    b = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=b, data=c, op0=nl.multiply, operand0=-16.0, op1=nl.add, operand1=pb)
    nisa.tensor_scalar(dst=c, data=c, op0=nl.minimum, operand0=float(CT - 1))
    Q = RB // Tb
    dq = _floor_div(R["dev"], Q)
    r = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                  # d - Q floor(d / Q)
    nisa.scalar_tensor_tensor(dst=r, data=dq, op0=nl.multiply, operand0=-float(Q), op1=nl.add, operand1=R["dev"])
    return c, b, r


def _q_block(q, r_f, tag):
    """q [nq, n, d] bf16 (this device's rows) -> [nq, 1024, d]: rows r n .. r n + n - 1 = q, the rest zero. Static
    writes of run-time-selected tiles of [zero tile; q's tiles] (no write-after-write on a run-time offset)."""
    nq, n, d = q.shape
    bf16, f32 = nl.bfloat16, nl.float32
    nt = n // P
    src = nl.ndarray((nq, nt + 1, P, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_src")
    z = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(z, 0.0)
    for h in range(nq):
        nisa.dma_copy(dst=src[h, 0], src=z)
        for t in range(nt):
            qt = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=qt, src=q[h, t * P:(t + 1) * P, :])
            nisa.dma_copy(dst=src[h, t + 1], src=qt)
    qb = nl.ndarray((nq, RB, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_qb")
    r0f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)               # first tile of the rows: r n / 128
    nisa.tensor_scalar(dst=r0f, data=r_f, op0=nl.multiply, operand0=float(nt))
    for t in range(RB // P):
        # tile t: q tile t - r0 + 1 when r0 <= t < r0 + nt, else the zero tile 0
        u = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=u, data=r0f, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(t))
        ge = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ge, data=u, op0=nl.greater, operand0=-0.5)
        lt = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lt, data=u, op0=nl.less, operand0=nt - 0.5)
        nisa.tensor_tensor(dst=ge, data1=ge, data2=lt, op=nl.multiply)
        nisa.tensor_scalar(dst=u, data=u, op0=nl.add, operand0=1.0)
        nisa.tensor_tensor(dst=u, data1=u, data2=ge, op=nl.multiply)
        ui = _sc_i(u)
        for h in range(nq):
            t_ = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
            _dyn(t_, src.ap(pattern=[[d, P], [1, d]], offset=h * (nt + 1) * P * d, scalar_offset=ui, indirect_dim=1))
            nisa.dma_copy(dst=qb[h, t * P:(t + 1) * P, :], src=t_)
    return qb


QFULL = _os.environ.get("ERGO_RESUME_QFULL", "0") == "1"
# the global layer's page loop on the device's rows only (attn_global_loop_oproj_body loop_q); the causal call keeps
# the chunk program's 1024-row block. On by default (ERGO_RESUME_LOOP_ROWS=0 at compile time: the whole block):
# bit-exact in the standalone and served radix checks (MXFP4: no collective-destination aliasing on the resume
# programs, 4 x 25 spans byte-identical and 0 NaN at T2048 N 300 / 2000 and T4096 N 300 / 3000, served 1M / 131K turns
# identical); a 1M multi-turn follow-up turn's TTFT 3.42 -> 2.72 s.
LOOP_ROWS = _os.environ.get("ERGO_RESUME_LOOP_ROWS", "1") == "1"


def _q_block_full(q, G, R, Tb, tag):
    """q [nq, Tb, d] bf16 (this device's rows) -> [nq, 1024, d]: the whole 1024-row block of queries, as the chunk
    program's device holds it: the devices Q m .. Q m + Q - 1 (Q = 1024 / Tb, m = d // Q) hold the block's rows
    in order; one head-group all_gather (bytes) brings them. attention_cte's output for a row is not independent of
    the other rows of its call (hardware: a span's block with zero rows elsewhere differed by ulps in rows
    of the block's second half), so every row of the call is the chunk program's."""
    nq, n, d = q.shape
    bf16, f32 = nl.bfloat16, nl.float32
    nd = G["ndev"]
    Q = RB // n
    qg = nl.ndarray((nd * nq * n, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_qg")
    ncc.all_gather(dsts=[_u8(qg)], srcs=[_u8(q.reshape((nq * n, d)))], replica_group=G["head"], collective_dim=0)
    cc_keep.after(tag + "_qg")
    q4 = qg.reshape((nd, nq, n, d))
    m = _floor_div(R["dev"], Q)
    qb = nl.ndarray((nq, RB, d), dtype=bf16, buffer=nl.private_hbm, name=tag + "_qb")
    for i in range(Q):
        src_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=src_f, data=m, op0=nl.multiply, operand0=float(Q), op1=nl.add, operand1=float(i))
        si = _sc_i(src_f)
        for h in range(nq):
            for r0 in range(0, n, P):
                t = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
                _dyn(t, q4.ap(pattern=[[d, P], [1, d]], offset=(h * n + r0) * d, scalar_offset=si, indirect_dim=0))
                nisa.dma_copy(dst=qb[h, i * n + r0:i * n + r0 + P, :], src=t)
    return qb


def _patch_span_pages(gg, kspan, R, CT, d):
    """The staged pages gg [16 CT 1024, d] ([device][chunk][1024 rows]) take the span's keys kspan [T_r, d] (position
    order) at their blocks (o / 1024 + s: chunk (.) // 16, device (.) % 16), so the pages hold every position below
    the span's end as the chunk program reads them (page c_o's blocks below o stay the read page's). Blocks past the
    staged pages (pad positions) rewrite the last staged block with its own content."""
    f32, bf16 = nl.float32, nl.bfloat16
    nblk = kspan.shape[0] // RB
    ob = _floor_div(R["o"], RB)
    amax = 16 * CT - 1
    g3 = gg.reshape((16 * CT, RB, d))
    k3 = kspan.reshape((nblk, RB, d))
    NT = RB // P
    for s_ in range(nblk):
        a_ = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=a_, data=ob, op0=nl.add, operand0=float(s_), op1=nl.minimum, operand1=float(amax))
        se = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)             # the span block that lands there
        nisa.tensor_tensor(dst=se, data1=a_, data2=ob, op=nl.subtract)
        ch = _floor_div(a_, 16)
        f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)              # (a % 16) CT + a // 16
        nisa.scalar_tensor_tensor(dst=f, data=ch, op0=nl.multiply, operand0=-16.0, op1=nl.add, operand1=a_)
        nisa.scalar_tensor_tensor(dst=f, data=f, op0=nl.multiply, operand0=float(CT), op1=nl.add, operand1=ch)
        si, fi = _sc_i(se), _sc_i(f)
        t = nl.ndarray((P, NT, d), dtype=bf16, buffer=nl.sbuf)
        _dyn(t, k3.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=0, scalar_offset=si, indirect_dim=0))
        nisa.dma_copy(dst=g3.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=0, scalar_offset=fi, indirect_dim=0),
                      src=t, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)


def _chunk_keys(gg, c_f, CT, nd, d, tag):
    """[16384, d]: chunk c's keys in position order from the staged pages gg [16 CT 1024, d] ([device][chunk])."""
    bf16, f32 = nl.bfloat16, nl.float32
    g3 = gg.reshape((nd * CT, RB, d))
    out = nl.ndarray((nd * RB, d), dtype=bf16, buffer=nl.private_hbm, name=tag)
    o3 = out.reshape((nd, RB, d))
    NT = RB // P
    for k_ in range(nd):
        f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=f, data=c_f, op0=nl.add, operand0=float(k_ * CT))
        t = nl.ndarray((P, NT, d), dtype=bf16, buffer=nl.sbuf)
        _dyn(t, g3.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=0, scalar_offset=_sc_i(f), indirect_dim=0))
        nisa.dma_copy(dst=o3.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=k_ * RB * d), src=t)
    return out


def _block_rows(src, b_f, d, tag):
    """[1024, d] rows 1024 b .. of src [16 1024, d] (b a run-time [1, 1] f32)."""
    bf16 = nl.bfloat16
    s3 = src.reshape((src.shape[0] // RB, RB, d))
    out = nl.ndarray((RB, d), dtype=bf16, buffer=nl.private_hbm, name=tag)
    NT = RB // P
    t = nl.ndarray((P, NT, d), dtype=bf16, buffer=nl.sbuf)
    _dyn(t, s3.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=0, scalar_offset=_sc_i(b_f), indirect_dim=0))
    nisa.dma_copy(dst=out.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=0), src=t)
    return out


def _local_block(hv, R, Tb, d, n):
    """The chunk program's local-layer operands for this device's block (the 1024-aligned block holding o + Tb d:
    span block m = Tb d // 1024): its 1024 keys / values (units nt + Q m ..), the 512 positions before it (units
    Q m .., the checkpoint before o when m = 0) and the prior length (512; 0 at position 0)."""
    bf16, f32 = nl.bfloat16, nl.float32
    nt, _, _ = unit_layout(Tb)
    Q = RB // Tb
    m = _floor_div(R["dev"], Q)
    kb = nl.ndarray((RB, d), dtype=bf16, buffer=nl.private_hbm, name=n("akb"))
    vb = nl.ndarray((RB, d), dtype=bf16, buffer=nl.private_hbm, name=n("avb"))
    kh = nl.ndarray((HALO, d), dtype=bf16, buffer=nl.private_hbm, name=n("akh"))
    vh = nl.ndarray((HALO, d), dtype=bf16, buffer=nl.private_hbm, name=n("avh"))
    for i in range(Q):
        u = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=u, data=m, op0=nl.multiply, operand0=float(Q), op1=nl.add, operand1=float(nt + i))
        for kv, dst in ((0, kb), (1, vb)):
            _copy_unit(dst[i * Tb:(i + 1) * Tb], hv, _unit_flat(R, u, kv, Tb), Tb, d)
    for h_ in range(nt):
        u = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=u, data=m, op0=nl.multiply, operand0=float(Q), op1=nl.add, operand1=float(h_))
        for kv, dst in ((0, kh), (1, vh)):
            _copy_unit(dst[h_ * Tb:(h_ + 1) * Tb], hv, _unit_flat(R, u, kv, Tb), Tb, d)
    z0 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                 # the block starts at position 0
    nisa.tensor_scalar(dst=z0, data=m, op0=nl.equal, operand0=0.0)
    nisa.tensor_tensor(dst=z0, data1=z0, data2=R["z"], op=nl.multiply)
    pf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pf, data=z0, op0=nl.multiply, operand0=-float(HALO), op1=nl.add, operand1=float(HALO))
    plen = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=plen, src=pf)
    return kb, vb, kh, vh, plen


def _pul_hbm(v_i, tag):
    pul = nl.ndarray((1,), dtype=nl.int32, buffer=nl.private_hbm, name=tag)
    nisa.dma_copy(dst=pul.reshape((1, 1)), src=v_i)
    return pul


def _ring_export_resume(hv, W, G, R, Tb, d, n):
    """The decode ring of cache slot g (positions [L - 512, L) at index p % 1024) from the gathered units: device
    dl = (L - 1 - o) // Tb holds L - 1; its halo and block are units dl .. dl + nt (positions p0 - 512 .. p0 + Tb - 1,
    p0 = o + Tb dl, p0 % 1024 = Tb (dl % Q), Q = 1024 / Tb ring parts), so ring part q holds unit dl + e,
    e = (q + nt - dl % Q) % Q (e > nt: a position past the block; its own block again, outside every window). Every
    device has the units, so device g % 16 builds the image itself and writes ring slot g // 16; the others write the
    scratch slot."""
    nt, _, _ = unit_layout(Tb)
    bf16, f32 = nl.bfloat16, nl.float32
    RG = 1024
    kr, vr = W["kr"], W["vr"]
    NRS = kr.shape[1] - 1
    nd = G["ndev"]
    le = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)           # L - 1 - o
    nisa.tensor_copy(dst=le, src=G["len_i"])
    nisa.tensor_tensor(dst=le, data1=le, data2=R["o"], op=nl.subtract)
    nisa.tensor_scalar(dst=le, data=le, op0=nl.add, operand0=-1.0)
    dl = _floor_div(le, Tb)
    Q = RG // Tb
    dq = _floor_div(dl, Q)
    d4 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)           # dl % Q
    nisa.scalar_tensor_tensor(dst=d4, data=dq, op0=nl.multiply, operand0=-float(Q), op1=nl.add, operand1=dl)
    gf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gf, src=G["slot_i"])
    gq = _floor_div(gf, nd)
    gm = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=gm, data=gq, op0=nl.multiply, operand0=-float(nd), op1=nl.add, operand1=gf)
    mine = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mine, data1=gm, data2=R["dev"], op=nl.equal)
    rs = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)                  # NRS + mine (g // 16 - NRS)
    nisa.tensor_scalar(dst=rs, data=gq, op0=nl.add, operand0=-float(NRS))
    nisa.tensor_tensor(dst=rs, data1=rs, data2=mine, op=nl.multiply)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.add, operand0=float(NRS))
    lb = _pool_slot_f(G, NRS + 1, W["lstat"], 3)
    nisa.scalar_tensor_tensor(dst=rs, data=lb, op0=nl.multiply, operand0=float(NRS + 1), op1=nl.add, operand1=rs)
    rsi = _sc_i(rs)
    for kv, ring in enumerate((kr.reshape((kr.shape[0] * (NRS + 1), RG, d)),
                               vr.reshape((vr.shape[0] * (NRS + 1), RG, d)))):
        for q in range(Q):
            e = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)            # (q + nt - dl % Q) % Q, then min(e, nt)
            nisa.tensor_scalar(dst=e, data=d4, op0=nl.multiply, operand0=-1.0, op1=nl.add,
                               operand1=float(q + nt + Q))
            e4 = _floor_div(e, Q)
            nisa.scalar_tensor_tensor(dst=e, data=e4, op0=nl.multiply, operand0=-float(Q), op1=nl.add, operand1=e)
            nisa.tensor_scalar(dst=e, data=e, op0=nl.minimum, operand0=float(nt))
            u = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=u, data1=dl, data2=e, op=nl.add)
            fi = _sc_i(_unit_flat(R, u, kv, Tb))
            for r0 in range(0, Tb, P):
                t = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=hv.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=fi,
                                               indirect_dim=0))
                nisa.dma_copy(dst=ring.ap(pattern=[[d, P], [1, d]], offset=(q * Tb + r0) * d, scalar_offset=rsi,
                                          indirect_dim=0),
                              src=t, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)


def _pad_limit_resume(G, R, Tr, tag):
    """[P, 1] f32: L - o - r Tr, this rank's real rows of the span (r = 8 d + j)."""
    rf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    jf = _f(G, "pos_i")
    nisa.scalar_tensor_tensor(dst=rf, data=R["dev"], op0=nl.multiply, operand0=8.0, op1=nl.add, operand1=jf)
    lf = _f(G, "len_i")
    nisa.tensor_tensor(dst=lf, data1=lf, data2=R["o"], op=nl.subtract)
    nisa.scalar_tensor_tensor(dst=lf, data=rf, op0=nl.multiply, operand0=-float(Tr), op1=nl.add, operand1=lf)
    lh = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.private_hbm, name=tag + "_h")
    nisa.dma_copy(dst=lh, src=lf)
    lb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lb, src=lh.ap(pattern=[[0, P], [1, 1]], offset=0))
    return lb


def layer_body(h, W, G, is_global, is_moe, C, eps, tag):
    """h: [Tr, H] fp32 HBM (own rows) -> new rows [Tr, H] fp32 HBM (private). W: weights dict, G: groups / shapes."""
    Tr, H = h.shape
    T, Tb, nd = G["T"], G["Tb"], G["ndev"]
    bf16, f32 = nl.bfloat16, nl.float32
    n = lambda s: f"{tag}_{s}"

    # ---------------- attention ----------------
    w_an = _bc_row(W["attn_norm"], H)
    xn = nl.ndarray((Tr, H), dtype=bf16, buffer=nl.private_hbm, name=n("xn"))
    _rows_rms(h, w_an, eps, xn, H, Tr, bf16)
    resume_ = G.get("resume") is not None
    xt_src = XT_SRC and Tr <= P and P % Tr == 0 and Tb == 8 * Tr and (
        (Tr == P and not resume_) or (ATT_SMALL and not resume_) or ATT_RESUME)
    x_blk = xT_arg = None
    if xt_src:
        H1_ = H // P
        xs_ = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:Tr]
        nisa.dma_copy(dst=xs_, src=xn)
        xT_ = nl.ndarray((P, H1_, Tr), dtype=bf16, buffer=nl.sbuf)
        for g0 in range(0, H1_, 8):
            gn = min(8, H1_ - g0)
            tp_ = nl.ndarray((P, 8, Tr), dtype=bf16, buffer=nl.psum)
            for k_ in range(gn):
                nisa.nc_transpose(dst=tp_[:, k_, :], data=xs_[:, (g0 + k_) * P: (g0 + k_ + 1) * P])
            nisa.tensor_copy(dst=xT_[:, g0: g0 + gn, :], src=tp_[:, 0:gn, :])
        xnT = nl.ndarray((P, H1_ * Tr), dtype=bf16, buffer=nl.private_hbm, name=n("xnT"))
        nisa.dma_copy(dst=xnT.reshape((P, H1_, Tr)), src=xT_)
        xTg = nl.ndarray((8 * P, H1_ * Tr), dtype=bf16, buffer=nl.private_hbm, name=n("xTg"))
        ncc.all_gather(dsts=[_u8(xTg)], srcs=[_u8(xnT)], replica_group=G["dev"], collective_dim=0)
        cc_keep.after(n("xTg"))
        xT_arg = (xTg, Tb, H, Tr)
    else:
        x_blk = nl.ndarray((Tb, H), dtype=bf16, buffer=nl.private_hbm, name=n("xblk"))
        ncc.all_gather(dsts=[_u8(x_blk)], srcs=[_u8(xn)], replica_group=G["dev"], collective_dim=0)
        cc_keep.after(n("xblk"))
    # K token-major everywhere (k_tm): the KV stores, halo tails and gathered priors are [tokens, d] and concatenate
    d = W["qn"].shape[1]
    halo = {}

    def _halo_send(k_blk, v_blk):
        """The halo exchange's send buffer and head-group all_gather (local layers of the chunk program)."""
        kb2_, vb2_ = k_blk.reshape((Tb, d)), v_blk.reshape((Tb, d))
        sb = nl.ndarray((4 * HALO, d), dtype=bf16, buffer=nl.private_hbm, name=n("halosend"))
        _copy_hbm(sb[0:HALO], kb2_[Tb - HALO: Tb], HALO, d, bf16)
        _copy_hbm(sb[HALO:2 * HALO], vb2_[Tb - HALO: Tb], HALO, d, bf16)
        if G.get("tails_paged"):
            # page-attached tails: the previous chunk's checkpoint (page ptab[c - 1]; chunk 0 reads ptab[0], masked)
            _tails_rw(W["tails"], W["lstat"], G, _prev_chunk_i(G), sb[2 * HALO:4 * HALO], d, read=True)
        else:
            tl_ = W["tails"].reshape((2 * HALO, d))
            _copy_hbm(sb[2 * HALO:4 * HALO], tl_, 2 * HALO, d, bf16)
        hg_ = nl.ndarray((nd * 4 * HALO, d), dtype=bf16, buffer=nl.private_hbm, name=n("halog"))
        ncc.all_gather(dsts=[_u8(hg_)], srcs=[_u8(sb)], replica_group=G["head"], collective_dim=0)
        cc_keep.after(n("halog"))
        halo["hg"] = hg_

    def _halo_send_resume(k_blk, v_blk):
        halo["hg"] = _local_resume_send(k_blk.reshape((Tb, d)), v_blk.reshape((Tb, d)), W, G, G["resume"], Tb, d, n)

    early = HALO_EARLY and not is_global and (
        (not resume_ and Tb > HALO) or (ATT_SMALL and not resume_ and Tb >= HALO) or (ATT_RESUME and resume_))
    after_ = (_halo_send_resume if G.get("resume") is not None else _halo_send) if early else None
    q, kb, vb = attn_proj_body(x_blk, W["wqkv"], W["qn"], W["kn"], G["cos"], G["sin"], not is_global, eps, tag=n("ap"),
                               k_tm=True, after_tail=after_, xT_src=xT_arg)
    kb2, vb2 = kb.reshape((Tb, d)), vb.reshape((Tb, d))
    pul = nl.ndarray((1,), dtype=nl.int32, buffer=nl.private_hbm, name=n("pul"))
    CT = G["CT"]
    if is_global:
        # NoPE + full causal; the prior is every earlier token. This chunk's blocks of every device (head-group
        # all_gather) are the prior of the earlier devices (prior_used_len = d Tb) + the causal block; with CT > 0
        # the earlier chunks come from every rank's store [slot, Tb, d], all-gathered, attended chunk by chunk in a
        # run-time loop (attn_block.attn_global_loop_oproj_body). The CT = 0 program serves chunk 0 only.
        kg = nl.ndarray((nd * Tb, d), dtype=bf16, buffer=nl.private_hbm, name=n("kg"))
        vg = nl.ndarray((nd * Tb, d), dtype=bf16, buffer=nl.private_hbm, name=n("vg"))
        R = G.get("resume")
        kvf = "kgvg" in RFENCE and R is not None
        if kvf:
            _fence(n("rf_kv0"))
        ncc.all_gather(dsts=[_u8(kg)], srcs=[_u8(kb2)], replica_group=G["head"], collective_dim=0)
        cc_keep.after(n("kg"))
        ncc.all_gather(dsts=[_u8(vg)], srcs=[_u8(vb2)], replica_group=G["head"], collective_dim=0)
        cc_keep.after(n("vg"))
        if kvf:
            _fence(n("rf_kv1"))
        ggs = (None, None)
        if CT:
            ggs = []
            for nm, st in (("k", W["kst"]), ("v", W["vst"])):
                if R is not None:
                    # the resume span: the prior chunks' whole page blocks (1024 rows, chunk c_o's from the read
                    # page), gathered [device][chunk][1024, d]; the loop masks them at o
                    stg = nl.ndarray((CT * RB, d), dtype=bf16, buffer=nl.private_hbm, name=n("stg" + nm))
                    _copy_prior_pages(stg, st, G, R, W["gstat"], CT, d)
                    gg = nl.ndarray((nd * CT * RB, d), dtype=bf16, buffer=nl.private_hbm, name=n("gg" + nm))
                    if "stg" in RFENCE:
                        _fence(n("rf_sg0" + nm))
                    ncc.all_gather(dsts=[_u8(gg)], srcs=[_u8(stg)], replica_group=G["head"], collective_dim=0)
                    cc_keep.after(n("gg" + nm))
                    if "stg" in RFENCE:
                        _fence(n("rf_sg1" + nm))
                    ggs.append(gg)
                    continue
                # a kernel input is shared_hbm, which a collective may not read at LNC1: stage the CT slots first
                stg = nl.ndarray((CT * Tb, d), dtype=bf16, buffer=nl.private_hbm, name=n("stg" + nm))
                if G.get("serve"):
                    _copy_page_rows(stg, st, G, W["gstat"], CT, Tb, d)
                else:
                    _copy_hbm(stg, st.reshape((st.shape[0] * Tb, d)), CT * Tb, d, bf16)
                # gathered rank-major [device][slot][Tb, d] (collective_dim must be 0 for HBM tensors)
                gg = nl.ndarray((nd * CT * Tb, d), dtype=bf16, buffer=nl.private_hbm, name=n("gg" + nm))
                ncc.all_gather(dsts=[_u8(gg)], srcs=[_u8(stg)], replica_group=G["head"], collective_dim=0)
                cc_keep.after(n("gg" + nm))
                ggs.append(gg)
        kp = kg.reshape((1, T, d))
        vp = vg.reshape((1, T, d))
        df = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=df, src=G["dev_i"])
        nisa.tensor_scalar(dst=df, data=df, op0=nl.multiply, operand0=float(Tb))      # prior in this chunk: d Tb
        plen = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=plen, src=df)
        nisa.dma_copy(dst=pul.reshape((1, 1)), src=plen)
        window = 0
        stores = ((W["kst"], kb2), (W["vst"], vb2)) if G["ret_stores"] else ()
        if R is not None:
            # the resume span: store devices k0 .. k0 + 3 write its positions (after the prior was staged)
            if kvf:
                _fence(n("rf_sw0"))
            _store_write_resume(kg, vg, W, G, R, d)
            if kvf:
                _fence(n("rf_sw1"))
            stores = ()
        elif G.get("serve") and Tb != W["kst"].shape[2]:
            # the small program (Tb = 512): device k < 8 writes the chunk's positions [1024 k, 1024 k + 1024)
            _store_write_small(kg, vg, W, G, d)
            stores = ()
        cc_i = None
        if stores:
            cc_i = G["chunk_i"] if not G.get("serve") else _store_chunk_index(G, W["kst"], Tb, W["gstat"])
        # this rank's block of this chunk into its store (slot c), after the gathers read the store
        for st, src in stores:
            if G.get("serve"):
                st = st.reshape((st.shape[0] * st.shape[1], Tb, d))      # [16 NPAGE, 1024, d]
            for r0 in range(0, Tb, P):
                t = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=src[r0: r0 + P])
                nisa.dma_copy(dst=st.ap(pattern=[[d, P], [1, d]], offset=r0 * d, scalar_offset=cc_i, indirect_dim=0),
                              src=t)
    elif G.get("resume") is not None:
        # the resume span (Tb = 256 < HALO): halo, checkpoints and ring from one head-group gather (_local_resume)
        kh, vh, plen, hv = _local_resume(kb2, vb2, W, G, G["resume"], Tb, d, n, hg=halo.get("hg"))
        nisa.dma_copy(dst=pul.reshape((1, 1)), src=plen)
        kp = kh.reshape((1, HALO, d))
        vp = vh.reshape((1, HALO, d))
        window = 512
        if ALIGN:       # the chunk program's call for this device's 1024-row block (position-aligned attention)
            local_aligned = _local_block(hv, G["resume"], Tb, d, n)
    else:
        # halo: every device's last HALO K/V of head j (this chunk) and its stored tail of the previous chunk,
        # gathered over the head group (one rank per device; a direct permute (d-1, j) -> (d, j) is not routable on
        # every device pair). Device d > 0 takes device d-1's current tail; device 0 takes device 15's previous tail
        # (chunk c > 0) or nothing.
        if not early:
            _halo_send(kb, vb)
        hg = halo["hg"]
        if not G.get("tails_paged"):
            tl = W["tails"].reshape((2 * HALO, d))
        # source block index f = 2 ((d - 1) mod 16) + (d == 0): [device][cur | prev] blocks of 2 HALO rows
        df = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=df, src=G["dev_i"])
        z = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=z, data=df, op0=nl.equal, operand0=0.0)                # d == 0
        f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=f, data=z, op0=nl.multiply, operand0=float(nd), op1=nl.add, operand1=-1.0)
        nisa.tensor_tensor(dst=f, data1=f, data2=df, op=nl.add)                       # (d - 1) mod 16
        nisa.tensor_scalar(dst=f, data=f, op0=nl.multiply, operand0=2.0)
        nisa.tensor_tensor(dst=f, data1=f, data2=z, op=nl.add)
        fi = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fi, src=f)
        kh = nl.ndarray((HALO, d), dtype=bf16, buffer=nl.private_hbm, name=n("khalo"))
        vh = nl.ndarray((HALO, d), dtype=bf16, buffer=nl.private_hbm, name=n("vhalo"))
        hv = hg.reshape((2 * nd, 2 * HALO, d))
        for r0 in range(0, HALO, P):
            for which, dst in ((0, kh), (1, vh)):
                t = nl.ndarray((P, d), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=hv.ap(pattern=[[d, P], [1, d]], offset=(which * HALO + r0) * d,
                                                 scalar_offset=fi, indirect_dim=0))
                nisa.dma_copy(dst=dst[r0: r0 + P], src=t)
        kp = kh.reshape((1, HALO, d))
        vp = vh.reshape((1, HALO, d))
        cf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cf, src=G["chunk_i"])
        nisa.tensor_tensor(dst=cf, data1=cf, data2=df, op=nl.add)
        nisa.tensor_scalar(dst=cf, data=cf, op0=nl.greater, operand0=0.0, op1=nl.multiply, operand1=float(HALO))
        plen = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)                    # HALO unless device 0 of chunk 0
        nisa.tensor_copy(dst=plen, src=cf)
        nisa.dma_copy(dst=pul.reshape((1, 1)), src=plen)
        window = 512
        if G.get("serve"):
            _ring_export(kb2, vb2, kh, vh, W["kr"], W["vr"], W["lstat"], G, Tb, d, n("rx"))
        # this block's tail becomes the stored tail (read by the next chunk's device 0 from device 15)
        if G["ret_stores"]:
            if G.get("tails_paged"):    # this chunk's checkpoint, attached to its page ptab[c]
                tw = nl.ndarray((2 * HALO, d), dtype=bf16, buffer=nl.private_hbm, name=n("tw"))
                _copy_hbm(tw[0:HALO], kb2[Tb - HALO: Tb], HALO, d, bf16)
                _copy_hbm(tw[HALO:2 * HALO], vb2[Tb - HALO: Tb], HALO, d, bf16)
                _tails_rw(W["tails"], W["lstat"], G, G["chunk_i"], tw, d, read=False)
            else:
                _copy_hbm(tl[0:HALO], kb2[Tb - HALO: Tb], HALO, d, bf16)
                _copy_hbm(tl[HALO:2 * HALO], vb2[Tb - HALO: Tb], HALO, d, bf16)
    o_part = nl.ndarray((Tb, H), dtype=f32, buffer=nl.private_hbm, name=n("opart"))
    R_ = G.get("resume")
    if R_ is not None and ALIGN and is_global and CT:
        # position-aligned (notes above _span_block): the pages patched with the span's keys, then the chunk
        # program's calls for this device's block: its chunk's keys (prior 1024 b), the block's keys, the earlier
        # pages in order; the device's rows go to the o_proj
        for gg_, src_ in zip(ggs, (kg, vg)):
            _patch_span_pages(gg_, src_, R_, CT, d)
        cq, bq, rq = _span_block(G, R_, Tb, CT)
        KP = _chunk_keys(ggs[0], cq, CT, nd, d, n("KP"))
        VP = _chunk_keys(ggs[1], cq, CT, nd, d, n("VP"))
        pb = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=pb, data=bq, op0=nl.multiply, operand0=float(RB))
        attn_global_loop_oproj_body((_q_block_full(q, G, R_, Tb, n("qb")) if QFULL else _q_block(q, rq, n("qb"))), _block_rows(KP, bq, d, n("kbk")).reshape((1, RB, d)),
                                    _block_rows(VP, bq, d, n("vbk")).reshape((1, RB, d)),
                                    KP.reshape((1, CHUNK_POS, d)), VP.reshape((1, CHUNK_POS, d)),
                                    _pul_hbm(_sc_i(pb), n("apul")), ggs[0], ggs[1], nd, CT, _sc_i(cq), W["wo"], o_part,
                                    n("gl"), rows=(_sc_i(rq), Tb), dbg_j=_f(G, "pos_i") if _dbg(G, "attnout") else None,
                                    loop_q=q if (LOOP_ROWS and not QFULL) else None, kn_w=W["kn"])
    elif R_ is not None and ALIGN and not is_global:
        kbA, vbA, khA, vhA, plA = local_aligned
        _, _, rq = _span_block(G, R_, Tb, 1)
        attn_core_oproj_body((_q_block_full(q, G, R_, Tb, n("qb")) if QFULL else _q_block(q, rq, n("qb"))), kbA.reshape((1, RB, d)), vbA.reshape((1, RB, d)),
                             khA.reshape((1, HALO, d)), vhA.reshape((1, HALO, d)), _pul_hbm(plA, n("apul")), W["wo"],
                             512, o_part, tp_k=True, rows=(_sc_i(rq), Tb), tag=n("lc"),
                             dbg_j=_f(G, "pos_i") if _dbg(G, "attnout") else None)
    elif is_global and CT and G.get("resume") is not None:
        attn_global_loop_oproj_body(q, kb, vb, kp, vp, pul, ggs[0], ggs[1], nd, CT, G["chunk_i"], W["wo"], o_part,
                                    n("gl"), prior_pos=G["resume"]["o"], Tp=CHUNK_POS)
    elif is_global and CT:
        attn_global_loop_oproj_body(q, kb, vb, kp, vp, pul, ggs[0], ggs[1], nd, CT, G["chunk_i"], W["wo"], o_part,
                                    n("gl"), dbg_j=_f(G, "pos_i") if _dbg(G, "attnout") else None, kn_w=W["kn"])
    else:
        split = OPROJ_SPLIT if (OPROJ_SPLIT > 1 and R_ is None and not _dbg(G, "attnout")) else 0
        if split:
            Hp = H // split
            a_parts = []
            parts = []
            for si in range(split):
                o_t = nl.ndarray((Tb, Hp), dtype=f32, buffer=nl.private_hbm, name=n(f"opart{si}"))
                a_t = nl.ndarray((Tr, Hp), dtype=f32, buffer=nl.private_hbm, name=n(f"arows{si}"))
                a_parts.append(a_t)
                parts.append((o_t, si * Hp, (si + 1) * Hp,
                              (lambda a_t=a_t, o_t=o_t, si=si: rs_fixed(a_t, o_t, G["dev"], 8, n(f"ars{si}")))))
            o_part = parts
        attn_core_oproj_body(q, kb, vb, kp, vp, pul, W["wo"], window, o_part, tp_k=True,
                             dbg_j=_f(G, "pos_i") if _dbg(G, "attnout") else None)
    a_rows = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=n("arows"))
    if isinstance(o_part, list):
        for si, a_t in enumerate(a_parts):
            for r0 in range(0, Tr, P):
                m_ = min(P, Tr - r0)
                t_ = nl.ndarray((P, Hp), dtype=f32, buffer=nl.sbuf)[:m_]
                nisa.dma_copy(dst=t_, src=a_t[r0:r0 + m_])
                nisa.dma_copy(dst=a_rows[r0:r0 + m_, si * Hp:(si + 1) * Hp], src=t_)
    else:
        rs_fixed(a_rows, o_part, G["dev"], 8, n("ars"))      # rank order (fixed_order.py): placement-independent
    a_n = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=n("an"))
    _rows_rms(a_rows, _bc_row(W["post_attn_norm"], H), eps, a_n, H, Tr, f32, pre_round=True)
    co = nl.ndarray((P, 2, H), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=co, src=W["gres_attn"].ap(pattern=[[0, P], [H, 2], [1, H]], offset=0))
    h1 = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=n("h1"))
    _gres(a_n, h, co, h1, H, Tr)
    _nantap(G, h1, Tr, H, 0)
    if _dbg(G, "attn"):
        return h1
    if _dbg(G, "oproj") or _dbg(G, "attnout"):
        return a_rows

    # ---------------- ffn ----------------
    x2 = nl.ndarray((Tr, H), dtype=bf16, buffer=nl.private_hbm, name=n("x2"))
    _rows_rms(h1, _bc_row(W["ffn_norm"], H), eps, x2, H, Tr, bf16)
    x2_blk = nl.ndarray((Tb, H), dtype=bf16, buffer=nl.private_hbm, name=n("x2blk"))
    ncc.all_gather(dsts=[_u8(x2_blk)], srcs=[_u8(x2)], replica_group=G["dev"], collective_dim=0)
    cc_keep.after(n("x2blk"))
    f_rows = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=n("frows"))
    if is_moe:
        E = W["gate"].shape[1]
        H1 = H // P
        wr = nl.ndarray((P, H1, E), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wr, src=W["gate"].ap(pattern=[[E, P], [P * E, H1], [1, E]], offset=0))
        bias_bc = _bc_row(W["router_bias"], E)
        meta = nl.ndarray((Tr, NMETA), dtype=f32, buffer=nl.private_hbm, name=n("meta"))
        if G.get("resume") is not None:
            lim_b = _pad_limit_resume(G, G["resume"], Tr, n("lim"))
        else:
            lim_b = _pad_limit(G, Tr, n("lim")) if G.get("len_i") is not None else None
        for r0 in range(0, Tr, P):
            m = min(P, Tr - r0)
            xs = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:m]
            nisa.dma_copy(dst=xs, src=x2[r0: r0 + m])
            xT = nl.ndarray((P, H1, m), dtype=bf16, buffer=nl.sbuf)
            for h1_ in range(H1):
                tp = nl.ndarray((P, m), dtype=bf16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=xs[:, h1_ * P: (h1_ + 1) * P])
                nisa.tensor_copy(dst=xT[:, h1_, :], src=tp)
            mt = nl.ndarray((P, NMETA), dtype=f32, buffer=nl.sbuf)[:m]
            router_meta(xT, m, wr, bias_bc, W["rsf"], mt)
            if lim_b is not None:
                # pad rows (chunk position >= L) route nowhere: weight 0, expert id -1 (matches no expert). Identical
                # pad rows all picked the same experts and loaded one device (a 300-token chunk ran slower than a full one)
                io = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:m]
                nisa.iota(io, pattern=[[0, 1]], offset=r0, channel_multiplier=1)
                ok = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)[:m]
                nisa.tensor_tensor(dst=ok, data1=io, data2=lim_b[:m], op=nl.less)
                nisa.tensor_scalar(dst=mt[:, 0:TOPK], data=mt[:, 0:TOPK], op0=nl.multiply, operand0=ok)
                nisa.tensor_scalar(dst=mt[:, TOPK:NMETA], data=mt[:, TOPK:NMETA], op0=nl.add, operand0=1.0,
                                   op1=nl.multiply, operand1=ok)
                nisa.tensor_scalar(dst=mt[:, TOPK:NMETA], data=mt[:, TOPK:NMETA], op0=nl.add, operand0=-1.0)
            nisa.dma_copy(dst=meta[r0: r0 + m], src=mt)
        Cap = G.get("cap", 0)
        if Cap:
            # route-sparse: each device receives only the rows routed to its experts (moe_dispatch)
            xg, mg, dst_, dovf = moe_dispatch(x2_blk, meta, W["gid"], G, Cap, n("dsp"))
            Te = dst_["R"]
        else:
            Te = T
            mg = nl.ndarray((T, NMETA), dtype=f32, buffer=nl.private_hbm, name=n("mg"))
            x2s = x2
            xq_src = XQ_SRC and not XQ_DMA and (XQ_SMALL or not (_MOE_SMALL and T <= _MOE_SMALL_T))
            if xq_src:
                # the MoE's large path: rows MX-quantized here, once, token-major (moe_device.XQ_SRC); the world
                # gather sends them (the routed experts are the only reader of the gathered x)
                RWq = xq_row_words(H)
                x2s = nl.ndarray((Tr, RWq), dtype=nl.uint32, buffer=nl.private_hbm, name=n("x2q"))
                for r0 in range(0, Tr, P):
                    m_ = min(P, Tr - r0)
                    xa = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:m_]
                    nisa.dma_copy(dst=xa, src=x2[r0:r0 + m_])
                    rw_ = nl.ndarray((P, RWq), dtype=nl.uint32, buffer=nl.sbuf)[:m_]
                    xq_rows_pack(xa, H, rw_)
                    nisa.dma_copy(dst=x2s[r0:r0 + m_], src=rw_)
                xg = nl.ndarray((T, RWq), dtype=nl.uint32, buffer=nl.private_hbm, name=n("xgq"))
            else:
                xg = nl.ndarray((T, H), dtype=bf16, buffer=nl.private_hbm, name=n("xg"))
            if XQ_DMA:      # the routed rows' column order for the MoE's DMA-transposed quantization (mx_common)
                x2s = nl.ndarray((Tr, H), dtype=bf16, buffer=nl.private_hbm, name=n("x2p"))
                for r0 in range(0, Tr, P):
                    m_ = min(P, Tr - r0)
                    xa = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:m_]
                    nisa.dma_copy(dst=xa, src=x2[r0:r0 + m_])
                    xp_ = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:m_]
                    xperm_cols(xp_, xa, H)
                    nisa.dma_copy(dst=x2s[r0:r0 + m_], src=xp_)
            ncc.all_gather(dsts=[_u8(xg)], srcs=[_u8(x2s)], replica_group=G["world"], collective_dim=0)
            # the gather's destination by its own name: the quantized rows' "xgq" has its own KEEP_AFTER entry (keyed
            # as "xg", the xgq programs kept none of it: cc_alias_check UNCOVERED in the resume spans)
            cc_keep.after(n("xgq") if xq_src else n("xg"))
            ncc.all_gather(dsts=[_u8(mg)], srcs=[_u8(meta)], replica_group=G["world"], collective_dim=0)
            cc_keep.after(n("mg"))
        # shared expert (TP8 in the device)
        def _shared(at=None):
            # at: {"mid" | "rs": fn}, run after the shared partial ("mid") / after its reduction, before the norm ("rs")
            at = at or {}
            sp = nl.ndarray((Tb, H), dtype=f32, buffer=nl.private_hbm, name=n("sp"))
            shared_partial_body(x2_blk, W["sh_up"], W["sh_dn"], sp)
            if "mid" in at:
                at["mid"]()
            s_rows = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=n("srows"))
            rs_fixed(s_rows, sp, G["dev"], 8, n("srs"))
            if "rs" in at:
                at["rs"]()
            s_n_ = nl.ndarray((Tr, H), dtype=bf16, buffer=nl.private_hbm, name=n("sn"))
            _rows_rms(s_rows, _bc_row(W["sh_scale"], H), eps, s_n_, H, Tr, bf16, pre_round=True)
            return s_n_
        sh_after = SHARED_AFTER and not Cap and _MOE_SMALL and T <= _MOE_SMALL_T
        flag_sb = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        lists = {}

        def _lists():
            lists["v"] = moe_device_lists(mg, W["gid"], C, flag_sb, tag=n("emd"), small=True)
        early = LISTS_EARLY if not sh_after else "0"
        if early == "pre":
            _lists()
        if not sh_after:
            s_n = _shared({early: _lists} if early in ("mid", "rs") else None)
        # routed experts (EP16 x TP8)
        Hs = W["dn_w"].shape[3]
        e_full = nl.ndarray((Te + P, Hs), dtype=f32, buffer=nl.private_hbm, name=n("efull"))
        _zero_hbm(e_full, f32)
        moe_device_body(xg, mg, W["gid"], W["up_w"], W["up_s"], W["dn_w"], W["dn_s"], W["esc"], G["dev"], 8, C, eps,
                        e_full, flag_sb, tag=n("emd"), Hx=H, small=True,
                        tap_items=(lambda v_: _tapitems(G, v_)) if DBG_NANTAP else None, lists=lists.get("v"))
        if sh_after:
            s_n = _shared()
        _nantap(G, e_full, T, Hs, 1)
        if Cap:
            # sparse combine: partials of the routed rows back to their block's ranks, summed there (fp32) -> eb
            eb = moe_combine(e_full, dst_, G, Cap, Tb, Hs, n("cmb"))
            nisa.tensor_tensor(dst=flag_sb, data1=flag_sb, data2=dovf, op=nl.maximum)
        else:
            # combine across devices: all_to_all over the head group (one rank per device; bytes, exact) -- block d' of
            # every device's partial goes to device d' -- then a local fp32 sum of the 16 partials (a reduce_scatter over
            # the same group ran at ~24 GB/s: 2.8 ms for 67 MB at T = 16K)
            # COMBINE_BF16: the partials travel as bf16 (half the bytes; the A2A was ~3 ms of a ~13.5 ms layer at T = 16K)
            # and are summed in fp32 on the receiver
            cdt = bf16 if COMBINE_BF16 else f32
            if COMBINE_BF16:
                e_src = nl.ndarray((T, Hs), dtype=bf16, buffer=nl.private_hbm, name=n("e16"))
                for r0 in range(0, T, P):
                    t32 = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=t32, src=e_full[r0: r0 + P])
                    t16 = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=t16, src=t32)
                    nisa.dma_copy(dst=e_src[r0: r0 + P], src=t16)
            else:
                e_src = e_full[0:T]
            e_rcv = nl.ndarray((T, Hs), dtype=cdt, buffer=nl.private_hbm, name=n("ercv"))
            ncc.all_to_all(srcs=[_u8(e_src)], dsts=[_u8(e_rcv)], replica_group=G["head"], collective_dim=0)
            cc_keep.after(n("ercv"))
            eb = nl.ndarray((Tb, Hs), dtype=f32, buffer=nl.private_hbm, name=n("eb"))
            cmb_dma = COMBINE_DMA and nd <= 16 and not (_MOE_SMALL and T <= _MOE_SMALL_T)
            for r0 in range(0, Tb, P):
                if cmb_dma:
                    nisa.dma_compute(dst=eb[r0: r0 + P], srcs=[e_rcv[k * Tb + r0: k * Tb + r0 + P] for k in range(nd)],
                                     reduce_op=nl.add)
                    continue
                acc = nl.ndarray((P, Hs), dtype=f32, buffer=nl.sbuf)
                if COMBINE_BF16:
                    a16 = nl.ndarray((P, Hs), dtype=bf16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=a16, src=e_rcv[r0: r0 + P])
                    nisa.tensor_copy(dst=acc, src=a16)
                else:
                    nisa.dma_copy(dst=acc, src=e_rcv[r0: r0 + P])
                for k in range(1, nd):
                    part = nl.ndarray((P, Hs), dtype=cdt, buffer=nl.sbuf)
                    nisa.dma_copy(dst=part, src=e_rcv[k * Tb + r0: k * Tb + r0 + P])
                    nisa.tensor_tensor(dst=acc, data1=acc, data2=part, op=nl.add)
                nisa.dma_copy(dst=eb[r0: r0 + P], src=acc)
        _nantap(G, eb, Tb, Hs, 2)
        ea = nl.ndarray((Tb, Hs), dtype=f32, buffer=nl.private_hbm, name=n("ea"))
        ncc.all_to_all(srcs=[_u8(eb)], dsts=[_u8(ea)], replica_group=G["dev"], collective_dim=0)
        cc_keep.after(n("ea"))
        # ea block s = rows of this rank from rank s = column slice s
        for r0 in range(0, Tr, P):
            m = min(P, Tr - r0)
            acc = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)[:m]
            for s_ in range(8):
                nisa.dma_copy(dst=acc[:, s_ * Hs: (s_ + 1) * Hs], src=ea[s_ * Tr + r0: s_ * Tr + r0 + m])
            sb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:m]
            nisa.dma_copy(dst=sb, src=s_n[r0: r0 + m])
            fb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:m]
            nisa.tensor_tensor(dst=fb, data1=acc, data2=sb, op=nl.add)      # bf16(routed + shared), fp32 add
            ff = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)[:m]
            nisa.tensor_copy(dst=ff, src=fb)
            nisa.dma_copy(dst=f_rows[r0: r0 + m], src=ff)
        G["flags"].append(flag_sb)
    else:
        dp = nl.ndarray((Tb, H), dtype=f32, buffer=nl.private_hbm, name=n("dp"))
        shared_partial_body(x2_blk, W["d_up"], W["d_dn"], dp)
        d_rows = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=n("drows"))
        rs_fixed(d_rows, dp, G["dev"], 8, n("drs"))
        for r0 in range(0, Tr, P):
            m = min(P, Tr - r0)
            a_ = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)[:m]
            nisa.dma_copy(dst=a_, src=d_rows[r0: r0 + m])
            b_ = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)[:m]
            nisa.tensor_copy(dst=b_, src=a_)
            c_ = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)[:m]
            nisa.tensor_copy(dst=c_, src=b_)
            nisa.dma_copy(dst=f_rows[r0: r0 + m], src=c_)
    f_n = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=n("fn"))
    _rows_rms(f_rows, _bc_row(W["post_ffn_norm"], H), eps, f_n, H, Tr, f32)
    co2 = nl.ndarray((P, 2, H), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=co2, src=W["gres_ffn"].ap(pattern=[[0, P], [H, 2], [1, H]], offset=0))
    h2 = nl.ndarray((Tr, H), dtype=f32, buffer=nl.private_hbm, name=n("h2"))
    _gres(f_n, h1, co2, h2, H, Tr)
    _nantap(G, h2, Tr, H, 3)
    return h2


@nki.jit
def ergo_layer_test(h, rinfo, cos, sin, attn_norm, post_attn_norm, ffn_norm, post_ffn_norm, gres_attn, gres_ffn,
                    wqkv, qn, kn, wo, gate, router_bias, sh_up, sh_dn, sh_scale, gid, up_w, up_s, dn_w, dn_s, esc,
                    d_up, d_dn, kst, vst, tails, dev=None, head=None, world=None, halo_pairs=None, is_global=False,
                    is_moe=True, T=16384, C=16384, CT=0, rsf=2.8284271247461903, eps=1e-12, ret_stores=False, Cap=0):
    """Test entry: one layer for this rank's rows h [Tr, H] fp32 -> (new rows [Tr, H] fp32, flag [1, 1] int32).
    rinfo [1, 4] int32 = (device d, position j, chunk c, 0). cos/sin [Tb, 64] of the block's positions (c T + d Tb ..).
    kst / vst [Cs, Tb, 128] bf16: this rank's K / V store (global layers; chunk c written, CT earlier chunks gathered),
    tails [2, 512, 128] bf16: the previous chunk's block tail K / V (local layers; rewritten). Both are updated in
    place and returned."""
    Tr, H = h.shape
    di = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=di, src=rinfo)
    G = dict(T=T, Tb=T // 16, ndev=16, dev=dev, head=head, world=world, halo_pairs=halo_pairs, cos=cos, sin=sin,
             dev_i=di[0:1, 0:1], pos_i=di[0:1, 1:2], chunk_i=di[0:1, 2:3], CT=CT, ret_stores=ret_stores, flags=[],
             cap=Cap)
    W = dict(attn_norm=attn_norm, post_attn_norm=post_attn_norm, ffn_norm=ffn_norm, post_ffn_norm=post_ffn_norm,
             gres_attn=gres_attn, gres_ffn=gres_ffn, wqkv=wqkv, qn=qn, kn=kn, wo=wo, gate=gate, router_bias=router_bias,
             rsf=rsf, sh_up=sh_up, sh_dn=sh_dn, sh_scale=sh_scale, gid=gid, up_w=up_w, up_s=up_s, dn_w=dn_w, dn_s=dn_s,
             esc=esc, d_up=d_up, d_dn=d_dn, kst=kst, vst=vst, tails=tails)
    h_in = nl.ndarray((Tr, H), dtype=nl.float32, buffer=nl.private_hbm, name="lt_hin")
    _copy_hbm(h_in, h, Tr, H, nl.float32)
    h2 = layer_body(h_in, W, G, is_global, is_moe, C, eps, "L")
    out = nl.ndarray((Tr, H), dtype=nl.float32, buffer=nl.shared_hbm)
    _copy_hbm(out, h2, Tr, H, nl.float32)
    flag = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    fi = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    if G["flags"]:
        nisa.tensor_copy(dst=fi, src=G["flags"][0])
    else:
        nisa.memset(fi, 0)
    nisa.dma_copy(dst=flag, src=fi)
    if ret_stores:  # in place (aliased outputs): nrtpy runs these; the nki-library capture tool cannot
        return out, flag, kst, vst, tails
    return out, flag


# ----------------------------------------------------------------------------------------------- 4-layer segment
SEG_STACKED = ("attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm", "gres_attn", "gres_ffn", "wqkv", "qn", "kn",
               "wo", "gate", "router_bias", "sh_up", "sh_dn", "sh_scale", "gid", "up_w", "up_s", "dn_w", "dn_s", "esc")


@nki.jit
def ergo_segment(h, rinfo, cos, sin, s_attn_norm, s_post_attn_norm, s_ffn_norm, s_post_ffn_norm, s_gres_attn,
                 s_gres_ffn, s_wqkv, s_qn, s_kn, s_wo, s_gate, s_router_bias, s_sh_up, s_sh_dn, s_sh_scale, s_gid,
                 s_up_w, s_up_s, s_dn_w, s_dn_s, s_esc, d_up, d_dn, kst, vst, tails, kr=None, vr=None, ptab=None, dev=None,
                 head=None, world=None, dense_first=False, T=16384, C=16384, CT=0, rsf=2.8284271247461903, eps=1e-12,
                 ret_stores=False, serve=False, Cap=0, resume=False):
    """SL = 4 g consecutive layers (groups of local, local, local, global; the first one dense with ``dense_first``:
    Ergo's layers 0..SL-1) in one NEFF: one launch per SL layers (a launch of a collective NEFF costs ~7 ms in
    nrt_execute beyond its device time). s_*: the layers' operands stacked on a leading dim of SL (layer_body's W
    keys); d_up / d_dn: layer 0's dense FFN slices (dense_first). kst / vst: the global layers' K / V stores, [CS, Tb,
    128] for SL = 4, else [g, CS, Tb, 128]; tails [3 g, 2, 512, 128]: the local layers' previous-chunk tails (updated
    in place and returned with ret_stores). rinfo [1, 4] int32 = (device d, position j, chunk c, 0).
    Cap: route-sparse MoE dispatch capacity (moe_dispatch.py; 0 = the dense world all_gather, the default).
    h [Tr', H] with Tr' >= Tr = T / 128: rows Tr.. are ignored and come back zero (the small serving program, T = 8192,
    takes and returns 128 rows like the T = 16384 one, so the first-token program serves both).
    serve: the decode caches directly -- kst / vst the whole model's global store pools [n_global, NPAGE, 1024, 128]
    (chunk c of the request written to page ptab[c]; ptab [MAXC, 1] int32 the request's page table), kr / vr the local ring pools [n_local, NRS + 1, 1024,
    128] (each local layer exports positions [L - 512, L) of slot g); rinfo [1, 8] = (d, j, c, g, L, L0, 0, 0): g the
    cache slot, L the prompt end of this chunk (min(prompt, (c + 1) T)), L0 the segment's first model layer (one NEFF
    serves every segment position).
    resume (serve, T in RESUME_TS): the span of T tokens starting at any position o with o % 1024 == 0, rinfo
    = (d, j, o // 16384, g, L, L0, o, src): L the prompt end after the span (<= o + T), src a copy-on-write source
    page or 0 (the "resume program" notes above _f). CT is the prior pages' tier (at least ceil(o / 16384) for every
    o the launch serves), ptab at least CT entries."""
    Tin, H = h.shape
    Tr = T // 128
    assert Tin >= Tr, (Tin, T)
    NR = rinfo.shape[1]
    di = nl.ndarray((1, NR), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=di, src=rinfo)
    G = dict(T=T, Tb=T // 16, ndev=16, dev=dev, head=head, world=world, cos=cos, sin=sin, dev_i=di[0:1, 0:1],
             pos_i=di[0:1, 1:2], chunk_i=di[0:1, 2:3], CT=CT, ret_stores=ret_stores or serve, flags=[], serve=serve,
             cap=Cap)
    if serve:
        # tails [48, NPAGE, 2, 512, d]: page-attached checkpoints (radix prefix hits resume from any cached page)
        G.update(slot_i=di[0:1, 3:4], len_i=di[0:1, 4:5], l0_i=di[0:1, 5:6], pos_i=di[0:1, 1:2], ptab=ptab,
                 tails_paged=len(tails.shape) == 5)
    if resume:
        assert serve and T in RESUME_TS and len(tails.shape) == 5 and NR >= 8, (serve, T, tails.shape, NR)
        assert ptab.shape[0] >= CT, (ptab.shape, CT)
        G.update(o_i=di[0:1, 6:7], src_i=di[0:1, 7:8])
        G["resume"] = resume_scalars(G)
    cc_keep.begin(G["flags"])
    if _pa.GAP_DBG is not None:
        _pa.GAP_DBG.clear()
    stacked = dict(attn_norm=s_attn_norm, post_attn_norm=s_post_attn_norm, ffn_norm=s_ffn_norm,
                   post_ffn_norm=s_post_ffn_norm, gres_attn=s_gres_attn, gres_ffn=s_gres_ffn, wqkv=s_wqkv, qn=s_qn,
                   kn=s_kn, wo=s_wo, gate=s_gate, router_bias=s_router_bias, sh_up=s_sh_up, sh_dn=s_sh_dn,
                   sh_scale=s_sh_scale, gid=s_gid, up_w=s_up_w, up_s=s_up_s, dn_w=s_dn_w, dn_s=s_dn_s, esc=s_esc)
    x = nl.ndarray((Tr, H), dtype=nl.float32, buffer=nl.private_hbm, name="sg_hin")
    _copy_hbm(x, h, Tr, H, nl.float32)
    SL = s_attn_norm.shape[0]
    n_run = min(SL, DBG_LAYERS) if DBG_LAYERS else SL
    if DBG_NANTAP:
        G["tap"] = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(G["tap"], 0.0)
    for li in range(n_run):
        G["dbg_last"] = li == n_run - 1
        G["tap_li"] = li
        W = {k: v[li] for k, v in stacked.items()}
        gi = li // 4
        if serve:
            # whole pools; the layer's pool index = run-time base (rinfo[5] = L0) + static offset in the segment
            ks, vs = kst, vst
            W.update(kr=kr, vr=vr, gstat=gi, lstat=li - (li + 1) // 4)
        else:
            ks, vs = (kst, vst) if len(kst.shape) == 3 else (kst[gi], vst[gi])
        tl_ = tails if (serve and len(tails.shape) == 5) else tails[3 * gi + min(li % 4, 2)]
        W.update(rsf=rsf, d_up=d_up, d_dn=d_dn, kst=ks, vst=vs, tails=tl_)
        is_global = li % 4 == 3
        is_moe = not (dense_first and li == 0)
        x = layer_body(x, W, G, is_global, is_moe, C, eps, f"S{li}")
    out = nl.ndarray((Tin, H), dtype=nl.float32, buffer=nl.shared_hbm)
    _copy_hbm(out, x, Tr, H, nl.float32)
    for r0 in range(Tr, Tin, P):
        m = min(P, Tin - r0)
        zt = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)[:m]
        nisa.memset(zt, 0.0)
        nisa.dma_copy(dst=out[r0:r0 + m], src=zt)
    flag = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    fi = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    if G["flags"]:
        acc = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(acc, 0.0)
        for fl in G["flags"]:
            nisa.tensor_tensor(dst=acc, data1=acc, data2=fl, op=nl.maximum)
        if DBG_NANTAP:      # flag = the taps (the overflow flag dropped: 24 tap bits keep fp32 exact)
            nisa.tensor_copy(dst=acc, src=G["tap"])
        if _pa.GAP_DBG:     # probe: 100 x the largest fixed-offset gap of the segment's global layers
            nisa.memset(acc, -1.0)
            for gm in _pa.GAP_DBG:
                nisa.tensor_tensor(dst=acc, data1=acc, data2=gm, op=nl.maximum)
            nisa.tensor_scalar(dst=acc, data=acc, op0=nl.multiply, operand0=100.0)
        nisa.tensor_copy(dst=fi, src=acc)
    else:
        nisa.memset(fi, 0)
    nisa.dma_copy(dst=flag, src=fi)
    cc_keep.end()
    if serve:
        return out, flag, kst, vst, tails, kr, vr
    if ret_stores:
        return out, flag, kst, vst, tails
    return out, flag
