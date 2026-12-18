"""Decode MoE block for Qwen3-VL-30B-A3B at low token counts (T = 1..16), one TP16 rank, bf16 (not served).

Same contract as the served nkilib moe_block_tkg call (selective.fused_moe_block): RMSNorm(x) with gamma, softmax
router over E = 128 experts, exactly top-8 (ties to the lower expert id), renormalised, then the routed experts. Out:
the fp32 partial [T, H] this rank adds to the layer's TP all-reduce.

The served kernel loops over tokens: every token loads its 8 experts (16 runtime-indexed DMAs) and runs its own small
matmuls, so an expert two tokens picked is loaded twice. Here (after moe_lowc.py, Qwen3.5's MXFP8 kernel):

  1. norm, router and top-8 in-kernel; the experts any token picked are compacted into slots (prefix sum on the PE);
  2. tiles of TS slots: each distinct expert is loaded once and applied to all T tokens (affinity 0 for tokens that did
     not pick it). gate/up runs with the tokens stationary (one LDWEIGHTS per H tile shared by every slot), four H
     tiles side by side in PE column tiles; h = silu(g) * aff * u in SBUF; two experts stack on the 96 contraction
     rows of the down projection, which accumulates every tile in PSUM. The expected number of tiles (uniformly
     random routing) is unrolled with two weight buffers, tile t+1's loads issued before tile t's compute; tiles past
     that run in a runtime loop after the output store (a runtime loop waits for every DMA in flight at its
     boundaries, so it cannot sit inside the pipeline; it still costs ~11 us at T = 13 when it runs zero times).

Measured at T = 13 on one trn3 logical core (scripts/moe_decode_bench.py in the qwen3-vl repo): ~117 us a layer
against ~155 us for the served kernel; the per-core timeline is ~28 us to the first weight DMA (norm, router,
compaction), ~64 us of weight DMA (22 MB a core, 340 GB/s average, issue-bound: each runtime-indexed DMA costs its
engine ~1.1 us), ~25 us of tail (last tile, partition-group and cross-core sums, store, the overflow loop's boundary).

LNC2: the two physical cores split the slots (core s takes the experts at compacted positions s, s+2, ...), each
contracts the full H and produces a full [T, H] partial; one sendrecv of half the columns sums them, and each core
stores its half of H. With one program (LNC1) the core does every slot.

Weight layouts are the served ones: gate_up [E, H, 2, I] (gate | up), down [E, I, H], bf16, I = 48 a rank.
"""

import os

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

P = 128
TOPK = 8
GCOLS = 512  # fp32 columns of one PSUM bank
CW = 32  # PE column tile width (T <= 32)
CT = P // CW  # column tiles
# Column tiles of the down projection (QWEN3_VL_LOWC_DCT, 1..4): more run the pairs side by side on the PE, fewer leave
# fewer partition groups to sum at the end.
DCT = int(os.environ.get("QWEN3_VL_LOWC_DCT", "2"))
# Weight buffer sets (QWEN3_VL_LOWC_NBUF): tile t + NBUF - 1's loads go out before tile t's compute.
NBUF = int(os.environ.get("QWEN3_VL_LOWC_NBUF", "2"))
OCH = 512  # down output columns per matmul / PSUM tile

# Slots per tile (QWEN3_VL_LOWC_TS, default 4 for T <= 2, else 8; must be even: experts stack in pairs).
_TS = os.environ.get("QWEN3_VL_LOWC_TS", "")
# Issue queue of slot k's two weight DMAs (gate/up and down, same engine so one expert-id register load serves
# both): QWEN3_VL_LOWC_QMAP[k % len], s = Sync, a = Scalar (both hardware DGE), p = GpSimd (software DGE, ~1.3 us
# of issue a DMA). Each runtime-indexed DMA costs its issuing engine ~1 us (register load, address math, trigger),
# and Scalar also runs the activations, so it takes fewer.
_QMAP = os.environ.get("QWEN3_VL_LOWC_QMAP", "sa")
# the down loads' map (QWEN3_VL_LOWC_DMAP, default QMAP)
_DMAP = os.environ.get("QWEN3_VL_LOWC_DMAP", _QMAP)
_QNAME = {"s": "sp", "a": "act", "p": "pool"}
# Queue of the overflow loop's id / affinity table DMAs: pool (default; GpSimd is otherwise idle) | sp.
_TQ = os.environ.get("QWEN3_VL_LOWC_TQ", "pool")


def tile_slots(T):
    if _TS:
        return int(_TS)
    return 4 if T <= 2 else 8


def _wdma(dst, src, q):
    """Runtime-indexed weight DMA; unused slots carry an out-of-range expert id and are skipped."""
    if q == "pool":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge, oob_mode=nisa.oob_mode.skip)
    else:
        eng = nisa.engine.sync if q == "sp" else nisa.engine.scalar
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=eng, oob_mode=nisa.oob_mode.skip)


def _tdma(dst, src):
    if _TQ == "pool":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge)
    else:
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


def static_tiles(T, E, nc, TS):
    """Unrolled tiles a core runs: QWEN3_VL_LOWC_STATIC, else enough for the expected number of distinct experts at
    uniformly random routing, E (1 - (1 - 8/E)^T), split over the nc cores."""
    if os.environ.get("QWEN3_VL_LOWC_STATIC"):
        return int(os.environ["QWEN3_VL_LOWC_STATIC"])
    n = E * (1.0 - (1.0 - TOPK / E) ** T) / nc
    return max(1, -(-int(n + 0.999) // TS))


def rmsnorm_perm(x_sb, g_sb, T, H, H1, eps):
    """bf16(x * rsqrt(mean(x^2) + eps) * gamma) [T, H1, 128], the columns permuted to h = p * H1 + h1 (each transpose
    then reads a contiguous slice): one ACT square-reduce, one rsqrt, one Vector op."""
    sq = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    ssq = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=x_sb, reduce_op=nl.add, reduce_res=ssq)
    rstd = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rstd, data=ssq, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=float(eps))
    nisa.activation(dst=rstd, op=nl.rsqrt, data=rstd)
    xn = nl.ndarray((T, H1, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=xn, data=x_sb.ap(pattern=[[H, T], [1, H1], [H1, P]], offset=0), op0=nl.multiply,
                              operand0=rstd, op1=nl.multiply,
                              operand1=g_sb.ap(pattern=[[H, T], [1, H1], [H1, P]], offset=0))
    return xn, rstd


def route_top8(lg, T, E):
    """Router logits [T, E] fp32 -> (sel [T, E] fp32: exp(lg - max) for the 8 picked experts, else 0; rk [T, 1] =
    1 / sum(sel)). The renormalised affinities are sel * rk; rk is applied after the slot compaction, off the path to
    the first weight DMA."""
    mx = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mx, op=nl.max, data=lg, axis=1, negate=True)
    ex = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=ex, op=nl.exp, data=lg, bias=mx)
    # Exactly 8 experts, ties to the lower id: select on ex * (1 - e * 2^-21) (a relative nudge <= 6e-5); the
    # affinities use the unperturbed values. The softmax denominator cancels in the renormalisation.
    tb_i = nl.ndarray((T, E), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(tb_i, pattern=[[1, E]], offset=0, channel_multiplier=0)
    tb = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tb, data=tb_i, op0=nl.multiply, operand0=-(2.0**-21), op1=nl.add, operand1=1.0)
    pt = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pt, data1=ex, data2=tb, op=nl.multiply)
    top8 = nl.ndarray((T, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=pt)
    sel = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    ksum = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=sel, data=pt, op0=nl.greater_equal, operand0=top8[:, TOPK - 1 : TOPK],
                              op1=nl.multiply, operand1=ex, reduce_op=nl.add, reduce_res=ksum)
    rk = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rk, data=ksum)
    return sel, rk


def slot_tables(aff, rk, T, E, TS, U, nc, s):
    """Compact the picked experts; core s of nc takes compacted positions s, s + nc, ... Slot j of this core is
    tile j // TS. Returns the slot -> expert ids [1, NS] and slot affinities [T, NS] in SBUF, and for the tiles >= U
    (the runtime loop) the same tables in HBM and the loop's trip count register."""
    NS = E // nc
    NT = NS // TS
    tp = nl.ndarray((E, T), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=tp, data=aff)
    affT = nl.ndarray((E, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=affT, src=tp)
    amax = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=amax, op=nl.max, data=affT, axis=1)
    act = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=act, data=amax, op0=nl.greater, operand0=0.0)
    tri_i = nl.ndarray((E, E), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(tri_i, pattern=[[1, E]], offset=0, channel_multiplier=-1)  # f - p
    tri = nl.ndarray((E, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tri, data=tri_i, op0=nl.greater, operand0=0)  # tri[l', l] = l' < l
    ps_pos = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(ps_pos, tri, act)
    pos = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pos, src=ps_pos)
    ones = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(ones, 1.0)
    ps_n = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(ps_n, act, ones)
    n_sb = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=n_sb, src=ps_n)

    # this core's one-hot slot matrix M[l, j] = act[l] * (pos[l] == nc * j + s)
    kk_i = nl.ndarray((E, NS), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(kk_i, pattern=[[nc, NS]], offset=s, channel_multiplier=0)
    kk = nl.ndarray((E, NS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kk, src=kk_i)
    msl = nl.ndarray((E, NS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=msl, data=kk, op0=nl.equal, operand0=pos, op1=nl.multiply, operand1=act)

    lid_i = nl.ndarray((E, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(lid_i, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    lid = nl.ndarray((E, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lid, src=lid_i)
    ps_id = nl.ndarray((1, NS), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(ps_id, lid, msl)
    ps_u = nl.ndarray((1, NS), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(ps_u, ones, msl)
    # an unused slot gets id E (out of range: its DMAs are skipped and the buffer keeps earlier finite weights),
    # except in tiles 0 .. NBUF-1, the first fill of each weight buffer: there it loads expert 0 with affinity 0, so
    # no buffer is ever memset (those tiles are full unless this core has fewer than NBUF * TS experts)
    off = nl.ndarray((1, NS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=off, data=ps_u, op0=nl.multiply, operand0=-float(E), op1=nl.add, operand1=float(E))
    nisa.memset(off[0:1, 0 : min(NBUF * TS, NS)], 0.0)
    ids_i = nl.ndarray((1, NS), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ids_i, data1=ps_id, data2=off, op=nl.add)
    ps_a = nl.ndarray((T, NS), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(ps_a, affT, msl)
    affs = nl.ndarray((T, NS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=affs, data=ps_a, op0=nl.multiply, operand0=rk)  # renormalise
    tables = {"ids_i": ids_i, "affs": affs, "reg": None}
    if U >= NT:
        return tables
    # tiles U.. run in a runtime loop: their tables go through HBM (the loop indexes them by its counter) and the trip
    # count is #{i >= U : nc * TS * i < n}, core 0's non-empty tiles past U (tile i of core s is non-empty iff
    # nc * TS * i + s < n), the most of any core
    ids_hbm = nl.ndarray((NT, 1, TS), dtype=nl.int32, buffer=nl.private_hbm, name="lcb_ids")
    _tdma(ids_hbm.reshape((1, NS)), ids_i)  # on the idle GpSimd queue: written long before the loop needs them
    affs_hbm = nl.ndarray((NT, T, TS), dtype=nl.float32, buffer=nl.private_hbm, name="lcb_affs")
    _tdma(affs_hbm.ap(pattern=[[TS, T], [T * TS, NT], [1, TS]], offset=0), affs)
    m = NT - U
    thr_i = nl.ndarray((1, m), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(thr_i, pattern=[[nc * TS, m]], offset=nc * TS * U, channel_multiplier=0)  # core 0's count (the max)
    thr = nl.ndarray((1, m), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=thr, src=thr_i)
    lt = nl.ndarray((1, m), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lt, data=thr, op0=nl.less, operand0=n_sb)
    n_r = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=n_r, op=nl.add, data=lt, axis=1)
    n_ri = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=n_ri, src=n_r)
    reg = nisa.register_alloc()
    nisa.register_load(reg, n_ri)
    tables.update(ids_hbm=ids_hbm, affs_hbm=affs_hbm, reg=reg)
    return tables


@nki.jit
def moe_lowc_bf16(x, gamma, router_w, gate_up, down, eps=1e-6):
    """x [T, H] bf16 (pre-norm), gamma [1, H], router_w [H, E] bf16, gate_up [E, H, 2, I], down [E, I, H].
    Returns the fp32 partial [T, H]."""
    T, H = x.shape
    E = router_w.shape[1]
    I = gate_up.shape[3]
    H1 = H // P
    W = 2 * I
    kernel_assert(T <= CW and H % OCH == 0 and E == P, f"need T <= 32, H % 512 == 0, E == 128 (T={T}, H={H}, E={E})")
    kernel_assert(W <= P, f"two experts' down rows must fit 128 partitions (I={I})")
    _, nc, s = get_verified_program_sharding_info("moe_lowc_bf16", (0, 1))
    TS = tile_slots(T)
    kernel_assert(TS % 2 == 0 and (E // nc) % TS == 0, f"TS={TS} must be even and divide {E // nc}")
    NP = TS // 2
    TPAD = (T + 15) // 16 * 16
    SPB = GCOLS // W  # slots per gate/up PSUM bank
    groups = [(k0, min(TS, k0 + SPB)) for k0 in range(0, TS, SPB)]
    NT = E // nc // TS
    U = min(NT, static_tiles(T, E, nc, TS))

    # two weight buffer sets: even tiles in A, odd tiles in B; tile t+1's loads go out when tile t's compute starts
    bufs = [(nl.ndarray((P, TS, H1, W), dtype=gate_up.dtype, buffer=nl.sbuf),
             nl.ndarray((W, NP, H), dtype=down.dtype, buffer=nl.sbuf)) for _ in range(NBUF)]
    gu_v = gate_up.reshape((E, P, H1, W))  # expert e, row h = p * H1 + h1: 3 KB contiguous a partition
    rw = nl.ndarray((P, H1, E), dtype=router_w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=rw, src=router_w.reshape((P, H1, E)), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)

    # norm, feature-major x^T [128, H1, T] (h = p * H1 + h1, the weights' row order), router logits
    x_sb = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    g_sb = nl.ndarray((T, H), dtype=gamma.dtype, buffer=nl.sbuf)  # gamma row on every token partition
    nisa.dma_copy(dst=g_sb, src=gamma.ap(pattern=[[0, T], [1, H]], offset=0), dge_mode=nisa.dge_mode.hwdge,
                  engine=nisa.engine.scalar)
    def feature_major(t_perm):
        """[T, H1, 128] bf16 -> [128, H1, T] (16 PE transposes into 16-column, 32 B aligned PSUM slots)."""
        tp = nl.ndarray((P, H1, TPAD), dtype=nl.bfloat16, buffer=nl.psum)
        for h1 in range(H1):
            nisa.nc_transpose(dst=tp[:, h1, 0:T], data=t_perm[:, h1, :])
        out = nl.ndarray((P, H1, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out, src=tp[:, :, 0:T])
        return out

    # Router and experts both read bf16(normed x), as the HF model does. (Routing from bf16(x * gamma) with the norm
    # scale applied inside the softmax takes the square-reduce off this path, but its different rounding moved the
    # affinities by ~4e-3 rel-RMS at the output against ~1.7e-3.)
    xn_bf, _ = rmsnorm_perm(x_sb, g_sb, T, H, H1, eps)
    xT = feature_major(xn_bf)
    # router logits, H tiles 4q + c in PE column tile c, the 4 partition groups summed
    ps_lg = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.psum)
    for q in range(H1 // CT):
        for c in range(CT):
            nisa.nc_matmul(ps_lg[CW * c : CW * c + T], xT[:, q * CT + c, :], rw[:, q * CT + c, :],
                           tile_position=(0, CW * c), tile_size=(P, CW), accumulate=(q > 0))
    lg = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lg, src=ps_lg[0:T])
    for c in range(1, CT):
        nisa.tensor_tensor(dst=lg, data1=ps_lg[CW * c : CW * c + T], data2=lg, op=nl.add)

    sel, rk = route_top8(lg, T, E)
    tb = slot_tables(sel, rk, T, E, TS, U, nc, s)

    # the down output of every tile accumulates in PSUM: [128, H] as 4 banks, column tile c (pairs j % 4 == c) on
    # partitions 32c .. 32c + T; the 4 partition groups are summed once at the end
    acc_ps = [nl.ndarray((P, OCH), dtype=nl.float32, buffer=nl.psum) for _ in range(H // OCH)]
    for a in acc_ps:
        nisa.memset(a, 0.0, engine=nisa.engine.vector)
    def load_ids(index):
        ids = nl.ndarray((1, TS), dtype=nl.int32, buffer=nl.sbuf)
        _tdma(ids, tb["ids_hbm"].select(dim=0, index=index))
        return ids

    def regs(ids):
        out = []
        for k in range(TS):
            r = nisa.register_alloc()
            nisa.register_load(r, ids[0:1, k : k + 1])
            out.append(r)
        return out

    def issue(buf, idx):
        """Slot k's gate/up and down loads; all gate/up first (the tile's compute starts on them)."""
        wgu, wd = buf
        for k in range(TS):
            _wdma(wgu[:, k, :, :], gu_v.select(dim=0, index=idx[k]), _QNAME[_QMAP[k % len(_QMAP)]])
        for k in range(TS):
            r = (k % 2) * I
            _wdma(wd[r : r + I, k // 2, :], down.select(dim=0, index=idx[k]), _QNAME[_DMAP[k % len(_DMAP)]])

    def compute_tile(buf, tile):
        """acc_ps += the tile's experts; tile: static index (tables in SBUF) or runtime counter (tables in HBM)."""
        wgu, wd = buf
        if isinstance(tile, int):
            a_t, a_row, a_off = tb["affs"], E // nc, tile * TS  # [T, NS] table, this tile's columns
        else:
            a_t, a_row, a_off = nl.ndarray((T, TS), dtype=nl.float32, buffer=nl.sbuf), TS, 0
            _tdma(a_t, tb["affs_hbm"].select(dim=0, index=tile))
        # gate/up: x^T H tile stationary, every slot's [128, 2I] streamed as moving columns -> [T, slots * 2I].
        # Column tiling: H tiles h1 = 4q + c run side by side in PE column tile c (T <= 32 columns), each into its own
        # partition group 32c .. 32c + T of the PSUM tile; the groups are summed on the way out.
        ps_g = [nl.ndarray((P, k1 - k0, W), dtype=nl.float32, buffer=nl.psum) for k0, k1 in groups]
        for q in range(H1 // CT):
            for gi, (k0, k1) in enumerate(groups):
                for c in range(CT):
                    h1 = q * CT + c
                    nisa.nc_matmul(ps_g[gi][CW * c : CW * c + T], xT[:, h1, :], wgu[:, k0:k1, h1, :],
                                   tile_position=(0, CW * c), tile_size=(P, CW), accumulate=(q > 0))
        # h = silu(g) * aff * u, token-major [T, TS * I] bf16
        h = nl.ndarray((T, TS * I), dtype=nl.bfloat16, buffer=nl.sbuf)
        for gi, (k0, k1) in enumerate(groups):
            ns = k1 - k0
            gu = nl.ndarray((T, ns, W), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=gu, src=ps_g[gi][0:T], engine=nisa.engine.scalar)
            for c in range(1, CT):
                nisa.tensor_tensor(dst=gu, data1=ps_g[gi][CW * c : CW * c + T], data2=gu, op=nl.add)
            g_v = gu.ap(pattern=[[ns * W, T], [W, ns], [1, I]], offset=0)
            u_v = gu.ap(pattern=[[ns * W, T], [W, ns], [1, I]], offset=I)
            sg = nl.ndarray((T, ns, I), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sg, op=nl.silu, data=g_v)
            # the slots' affinities, each repeated over I (stride 0)
            a_b = a_t.ap(pattern=[[a_row, T], [1, ns], [0, I]], offset=a_off + k0)
            nisa.tensor_tensor(dst=sg, data1=sg, data2=a_b, op=nl.multiply)
            nisa.tensor_tensor(dst=h.ap(pattern=[[TS * I, T], [I, ns], [1, I]], offset=k0 * I), data1=sg, data2=u_v,
                               op=nl.multiply)
        # expert pairs -> [2I, T] each (rows 0:I slot 2j, I:2I slot 2j+1)
        tph = nl.ndarray((W, NP, TPAD), dtype=nl.bfloat16, buffer=nl.psum)
        for j in range(NP):
            nisa.nc_transpose(dst=tph[:, j, 0:T], data=h[:, j * W : (j + 1) * W])
        hT = nl.ndarray((W, NP, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hT, src=tph[:, :, 0:T])
        # down: pair j in PE column tile j % 4, accumulated into the kernel-wide PSUM partial
        for b in range(H // OCH):
            for j in range(NP):
                c = j % DCT
                nisa.nc_matmul(acc_ps[b][CW * c : CW * c + T], hT[:, j, :], wd[:, j, b * OCH : (b + 1) * OCH],
                               tile_position=(0, CW * c), tile_size=(P, CW), accumulate=True)

    # Tiles 0 .. U-1 unrolled: tile t+1's loads go out (into the other buffer) before tile t's compute. Tiles U..
    # (past the expected count; none at random routing) follow in a runtime loop that loads then computes in buffer A:
    # a runtime loop waits for every DMA in flight at its boundaries, so it must not sit inside the pipeline.
    def issue_static(t):
        issue(bufs[t % NBUF], regs(tb["ids_i"][0:1, t * TS : (t + 1) * TS]))

    for t in range(min(U, NBUF - 1)):
        issue_static(t)
    for t in range(U):
        if t + NBUF - 1 < U:
            issue_static(t + NBUF - 1)
        compute_tile(bufs[t % NBUF], t)
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    Hh = H // 2
    mine, other = s * Hh, (1 - s) * Hh

    def finish():
        """acc_ps -> out: sum the column tiles' partition groups, then (LNC2) the two cores' partials: each core keeps
        half the columns and sends the other half."""
        acc = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
        for b in range(H // OCH):
            cols = slice(b * OCH, (b + 1) * OCH)
            nisa.tensor_copy(dst=acc[:, cols], src=acc_ps[b][0:T], engine=nisa.engine.scalar)
            for c in range(1, min(DCT, NP)):
                nisa.tensor_tensor(dst=acc[:, cols], data1=acc_ps[b][CW * c : CW * c + T], data2=acc[:, cols],
                                   op=nl.add)
        if nc == 1:
            nisa.dma_copy(dst=out, src=acc)
            return
        recv = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
        nisa.sendrecv(src=acc[:, other : other + Hh], dst=recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
        nisa.tensor_tensor(dst=acc[:, mine : mine + Hh], data1=acc[:, mine : mine + Hh], data2=recv, op=nl.add)
        nisa.dma_copy(dst=out[:, mine : mine + Hh], src=acc[:, mine : mine + Hh])

    finish()
    if U < NT and os.environ.get("QWEN3_VL_LOWC_NOLOOP") != "1":  # NOLOOP: measurement only, drops tiles past U
        # Tiles past U (none at random routing): a runtime loop after the output is stored, since a loop waits for
        # every DMA in flight at its boundaries. Each pass loads and computes one tile in buffer A into acc_ps (which
        # still holds the whole sum) and stores the output again. Both cores run the larger core's trip count (core 0's)
        # so their sendrecvs pair up; the other core's extra tiles are all skipped slots with zero affinity.
        cnt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(cnt, U)

        def rest(_):
            issue(bufs[0], regs(load_ids(cnt)))
            compute_tile(bufs[0], cnt)
            nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1)
            finish()

        nl.fori_loop(0, tb["reg"], rest)
    return out
