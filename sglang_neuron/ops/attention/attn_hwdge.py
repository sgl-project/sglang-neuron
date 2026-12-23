"""In-trace swap for nkilib attention_block_tkg (QWEN3_VL_MOE_ATTN_HWDGE=1): its QKV and O-projection weight loads on the
hardware DMA queues instead of the software (GpSimd-driven) ones.

Why: the single-core profile of the fused kernel at the TP2 shapes (H=2048, 16 q / 2 kv heads) shows 466 of 479 MB
read per graph going through software DGE (143k packets, ~3.2 KB each), the GpSimd engine 60% busy driving it, and
hardware DGE ~1%. nkilib's qkv_tkg / output_projection_tkg call nisa.dma_copy without a dge_mode. The experts kernel
got its loads near the HBM floor once they were on hwdge (the video track, qwen3-vl video branch b41d5c0).

How: while the kernel traces, the `nisa` name inside those two modules points at a proxy whose dma_copy defaults
dge_mode to hwdge (an explicit dge_mode is kept). Everything else in the kernel (K/V cache reads and the in-kernel
cache write, attention) is unchanged.
"""

import collections
import contextlib
import os
import sys


def enabled() -> bool:
    return os.environ.get("QWEN3_VL_MOE_ATTN_HWDGE", "0") == "1"


# set by qk_row while a kernel traces: called with qkv_tkg's local partial sums just before their exchange
_QKV_SEND_HOOK = None


class _NisaHwdge:
    def __init__(self, nisa, tag):
        self._nisa, self._tag, self.calls = nisa, tag, 0

    def __getattr__(self, name):
        return getattr(self._nisa, name)

    def dma_copy(self, *args, **kwargs):
        if kwargs.get("dge_mode") is None:
            kwargs["dge_mode"] = self._nisa.dge_mode.hwdge
            # QWEN3_VL_MOE_ATTN_HWDGE_QMAP (e.g. "sa"): the issuing queue of the n-th swapped load is QMAP[n % len]
            # (s = Sync, a = Scalar), so the weight loads go out on several hardware DMA queues at once
            qmap = os.environ.get("QWEN3_VL_MOE_ATTN_HWDGE_QMAP", "")
            if qmap and kwargs.get("engine") is None:
                eng = {"s": "sync", "a": "scalar"}[qmap[self.calls % len(qmap)]]
                kwargs["engine"] = getattr(self._nisa.engine, eng)
            self.calls += 1
        return self._nisa.dma_copy(*args, **kwargs)

    def sendrecv(self, *args, **kwargs):
        if self._tag == "qkv_tkg" and _QKV_SEND_HOOK is not None:
            _QKV_SEND_HOOK(kwargs.get("src", args[0] if args else None))
        # QWEN3_VL_MOE_ATTN_QKV_SB2SB=1: qkv_tkg's cross-core partial-sum exchange ([B, 512] bf16 at one token) over
        # the GpSimd SBUF-to-SBUF path instead of a DMA queue, in pieces of at most 512 bytes a partition (its limit
        # for 16-bit data); ~2 us in the 1-stream profile, against ~0.5 us for the attention kernel's GpSimd exchanges
        if not (self._tag == "qkv_tkg" and os.environ.get("QWEN3_VL_MOE_ATTN_QKV_SB2SB", "0") == "1"
                and kwargs.get("dma_engine") is None and not args):
            return self._nisa.sendrecv(*args, **kwargs)
        src, dst = kwargs.pop("src"), kwargs.pop("dst")
        esize = 2 if "16" in str(src.dtype) else 4
        cols = src.shape[1]
        piece = max(1, (512 if esize == 2 else 1024) // esize)
        print(f"KMM attention qkv sendrecv on GpSimd SB2SB ({tuple(src.shape)} {src.dtype}) in "
              f"{(cols + piece - 1) // piece} piece(s)", file=sys.stderr, flush=True)
        for a in range(0, cols, piece):
            b = min(cols, a + piece)
            self._nisa.sendrecv(src=src[:, a:b], dst=dst[:, a:b], dma_engine=self._nisa.dma_engine.gpsimd_dma,
                                **kwargs)


@contextlib.contextmanager
def hwdge_weight_loads():
    import importlib

    import nki.isa as nisa

    # by module path: the packages also export functions of the same names
    qkv_mod = importlib.import_module("nkilib.core.qkv.qkv_tkg")
    op_mod = importlib.import_module("nkilib.core.output_projection.output_projection_tkg")

    proxies = {m: _NisaHwdge(nisa, m.__name__.rsplit(".", 1)[-1]) for m in (qkv_mod, op_mod)}
    for m, p in proxies.items():
        m.nisa = p
    try:
        yield
    finally:
        for m in proxies:
            m.nisa = nisa
        print("KMM attention hwdge traced: " + ", ".join(f"{p._tag} {p.calls} dma_copy -> hwdge" for p in proxies.values()),
              file=sys.stderr, flush=True)


def icol_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_QKV_ICOL=1 (from the video track, qwen3-vl e074e27): the QKV projection on nkilib's
    I-column-tiled path, enabled upstream only for H == 3072. The default H-tiled path packs H chunks side by side in
    the PE array and then adds the partial sums with single-partition vector adds from PSUM (qkv_tkg.py:1540, ~2.7 us a
    layer on the critical path at TP16); the I-tiled path packs output column tiles instead, with no reduction."""
    return os.environ.get("QWEN3_VL_MOE_ATTN_QKV_ICOL", "0") == "1"


@contextlib.contextmanager
def qkv_i_column_tiling():
    import importlib

    qkv_mod = importlib.import_module("nkilib.core.qkv.qkv_tkg")
    orig = qkv_mod._validate_and_create_config
    seen = []

    def patched(*args, **kwargs):
        cfg = orig(*args, **kwargs)
        if not cfg.use_I_column_tiling:
            f = cfg.array_tiling_factor
            cfg.use_I_column_tiling = True
            # the same i_tile rule as upstream's I-tiled branch
            cfg.i_tile_size = cfg.I // f if cfg.I <= qkv_mod.F_MAX * f else qkv_mod.F_MAX
            cfg.i_block_size = qkv_mod.NUM_PSUM_BANKS * cfg.i_tile_size
        seen.append((cfg.H, cfg.I, cfg.array_tiling_factor, cfg.i_tile_size))
        return cfg

    qkv_mod._validate_and_create_config = patched
    try:
        yield
    finally:
        qkv_mod._validate_and_create_config = orig
        print(f"KMM attention qkv icol traced: {len(seen)} config(s) (H, I, array factor, i_tile) {sorted(set(seen))}",
              file=sys.stderr, flush=True)


def norm_dma_enabled() -> bool:
    """QWEN3_VL_MOE_NORM_DMA_LOAD=1: the fused input norms (attention_block_tkg's and moe_block_tkg's rmsnorm) load
    x [T, H] into their [128, T, H1] SBUF layout with one permuted strided DMA instead of a contiguous load plus
    nc_transposes on the PE array. nkilib picks the transpose path for H <= _CONTIGUOUS_LOAD_H_THRESHOLD; at T = 1 it is
    ~32 PE instructions, about 3 us in the attention kernel and 4 us in the MoE kernel at TP16."""
    return os.environ.get("QWEN3_VL_MOE_NORM_DMA_LOAD", "0") == "1"


def norm_dma_max_rows() -> int:
    """QWEN3_VL_MOE_NORM_DMA_MAX_ROWS=<n> (with NORM_DMA_LOAD=1): the strided-DMA x load only for inputs of at most n
    rows; larger inputs keep nkilib's contiguous load plus PE transposes. 0 (default): every row count, as before.
    The strided load moves x in 16-byte runs (8 bf16 a partition and H shard), 256 runs a row: at 13 rows the
    attention kernel's rmsnorm starts ~10 us after the residual add (13-row serving profile), and the run count grows
    with the rows, while the contiguous path's transposes stay ~16 PE instructions up to 128 rows. Exact: the same
    values in the same SBUF layout."""
    try:
        return max(0, int(os.environ.get("QWEN3_VL_MOE_NORM_DMA_MAX_ROWS", "0")))
    except ValueError:
        return 0


@contextlib.contextmanager
def norm_dma_load():
    import importlib

    mod = importlib.import_module("nkilib.core.subkernels.norm_tkg_utils")
    orig = mod._CONTIGUOUS_LOAD_H_THRESHOLD
    mod._CONTIGUOUS_LOAD_H_THRESHOLD = 0
    cap = norm_dma_max_rows()
    rms = importlib.import_module("nkilib.core.subkernels.rmsnorm_tkg") if cap else None
    orig_load = rms.load_input_to_sbuf if cap else None
    picks = []

    def load(*args, **kwargs):
        x = kwargs.get("input_hbm", args[0] if args else None)
        rows = x.shape[0]
        dma = rows <= cap
        picks.append((rows, "dma" if dma else "contiguous"))
        mod._CONTIGUOUS_LOAD_H_THRESHOLD = 0 if dma else orig
        try:
            return orig_load(*args, **kwargs)
        finally:
            mod._CONTIGUOUS_LOAD_H_THRESHOLD = 0

    if cap:
        rms.load_input_to_sbuf = load
    try:
        yield
    finally:
        mod._CONTIGUOUS_LOAD_H_THRESHOLD = orig
        if cap:
            rms.load_input_to_sbuf = orig_load
        print(f"KMM norm dma load traced: norm_tkg_utils contiguous-load threshold {orig} -> 0"
              + (f", strided DMA only up to {cap} rows: {sorted(set(picks))}" if cap else ""), file=sys.stderr,
              flush=True)


def pe_k_transpose_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_PE_KT=<n>: for decode batches of at most n, attention_tkg loads the block KV cache's K with a
    plain gather and transposes it on the PE array instead of one indirect DMA transpose per fold. At one decode stream the DMA transpose sits behind a
    semaphore wait of ~18 us a layer (attention_tkg.py:2380 in the 1-stream decode profile); nkilib already takes the
    PE path for small block_len configs (_setup_block_kv_cache). Exact: the same values, transposed elsewhere."""
    return _pe_kt_max_batch() > 0


def _pe_kt_max_batch() -> int:
    try:
        return int(os.environ.get("QWEN3_VL_MOE_ATTN_PE_KT", "0"))
    except ValueError:
        return 0


@contextlib.contextmanager
def pe_k_transpose():
    import importlib

    mod = importlib.import_module("nkilib.core.attention.attention_tkg")
    orig = mod._compute_tile_params

    def patched(*args, **kwargs):
        atp = orig(*args, **kwargs)
        cfg = args[0] if args else kwargs.get("cfg")
        if getattr(cfg, "bs", 0) <= _pe_kt_max_batch():
            atp.use_dma_transpose = False
            print(f"KMM attention K load: PE transpose at bs={cfg.bs}", file=sys.stderr, flush=True)
        return atp

    mod._compute_tile_params = patched
    try:
        yield
    finally:
        mod._compute_tile_params = orig


def nosplit_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_NOSPLIT=<n>: for decode batches of at most n, attention_tkg does not shard the prior over the
    two physical cores of an LNC2 core; each core attends over the whole prior itself. Sharded, the cores trade their
    softmax max/sum and then their partial outputs (two sendrecvs and the online-softmax rescale): in the 1-stream
    decode profile that is ~6 us a layer from the PV matmul to the stored output, against ~1-2 us for doing the other
    half of the QK / exp / PV work on each core. Exact up to the order of the softmax sum."""
    return _nosplit_max_batch() > 0


def _nosplit_max_batch() -> int:
    try:
        return int(os.environ.get("QWEN3_VL_MOE_ATTN_NOSPLIT", "0"))
    except ValueError:
        return 0


@contextlib.contextmanager
def no_sprior_split():
    import importlib

    mod = importlib.import_module("nkilib.core.attention.attention_tkg")
    orig = mod.is_s_prior_sharded

    def patched(bs, *args, **kwargs):
        if bs <= _nosplit_max_batch():
            print(f"KMM attention prior unsharded over the LNC at bs={bs}", file=sys.stderr, flush=True)
            return False
        return orig(bs, *args, **kwargs)

    mod.is_s_prior_sharded = patched
    try:
        yield
    finally:
        mod.is_s_prior_sharded = orig


def bshard_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_BSHARD=<n>: for even decode batches of at most n, attention_tkg splits the rows over the two
    physical cores of an LNC2 core (nkilib's batch-sharded mode, which it picks itself only once batch x query heads
    fills 128 partitions) instead of splitting each row's prior. Each core then attends over the whole prior for half
    of the rows: no softmax max/sum and output exchange between the cores, half the rows in each core's serial row
    loop, and the cache blocks resized to 2x longer sub-blocks (16 tokens, 4 KB a partition, at the 2048 bucket
    instead of 8). Same math up to the order of the softmax sum."""
    return _bshard_max_batch() > 0


def _bshard_max_batch() -> int:
    try:
        return int(os.environ.get("QWEN3_VL_MOE_ATTN_BSHARD", "0"))
    except ValueError:
        return 0


@contextlib.contextmanager
def batch_shard():
    """Swaps nkilib's is_batch_sharded in every loaded nkilib module that holds it (attention_tkg_utils' own
    is_s_prior_sharded and resize calls look it up there; attention_tkg, attention_block_tkg and gen_mask_tkg import
    it by name)."""
    import importlib

    utils = importlib.import_module("nkilib.core.attention.attention_tkg_utils")
    for name in ("nkilib.core.attention.attention_tkg", "nkilib.core.attention.gen_mask_tkg",
                 "nkilib.experimental.transformer.attention_block_tkg"):
        try:
            importlib.import_module(name)
        except ImportError:
            pass
    orig = utils.is_batch_sharded

    def patched(bs, q_head, s_active, curr_sprior, p_max, fuse_rope=False):
        if not fuse_rope and bs % 2 == 0 and 2 <= bs <= _bshard_max_batch():
            return True
        return orig(bs, q_head, s_active, curr_sprior, p_max, fuse_rope)

    swapped = []
    for mname, mod in list(sys.modules.items()):
        if not mname.startswith("nkilib") or mod is None:
            continue
        for attr, val in list(vars(mod).items()):
            if val is orig:
                setattr(mod, attr, patched)
                swapped.append((mod, attr))
    print(f"KMM attention batch-sharded over the LNC for even bs <= {_bshard_max_batch()} "
          f"({len(swapped)} references)", file=sys.stderr, flush=True)
    try:
        yield
    finally:
        for mod, attr in swapped:
            setattr(mod, attr, orig)


def one_exchange_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_ONEXCHG=<n>: for decode batches of at most n with the prior sharded over the two physical
    cores, the cores combine their halves of the softmax with one sendrecv instead of two. Each core sends its
    unnormalized output [d, q] with its max and sum broadcast down the d partitions; each then computes
    (O0 e0 + O1 e1) / (s0 e0 + s1 e1), e_c = exp(m_c - max(m0, m1)), itself. nkilib trades the max/sum, rescales,
    normalizes, then trades and adds the outputs: ~6.8 us a layer from the PV matmul to the stored output in the
    1-stream decode profile, two exchange latencies and a dozen partition broadcasts. Same math up to rounding."""
    return _one_exchange_max_batch() > 0


def _one_exchange_max_batch() -> int:
    try:
        return int(os.environ.get("QWEN3_VL_MOE_ATTN_ONEXCHG", "0"))
    except ValueError:
        return 0


@contextlib.contextmanager
def one_exchange_finalize():
    import importlib

    import nki.isa as nisa
    import nki.language as nl

    mod = importlib.import_module("nkilib.core.attention.attention_tkg")
    orig = mod._finalize_and_store

    def finalize(sink, out, atp, cfg, TC, sbm, bufs, btc, cp_softmax_stats_out=None, DBG_TENSORS=None):
        S = atp.s_active_bqh
        if not (atp.sprior_n_prgs > 1 and sink is None and cp_softmax_stats_out is None and DBG_TENSORS is None
                and cfg.out_in_sb and atp.n_d_tiles == 1 and atp.n_bsq_tiles == 1 and atp.bs_n_prgs == 1
                and atp.bs_full * atp.s_active_qh == S and atp.bs_full <= _one_exchange_max_batch()
                and not atp.max_negated):
            print("KMM attention one-exchange skipped: " + str(dict(
                sharded=atp.sprior_n_prgs, sink=sink is not None, cp=cp_softmax_stats_out is not None,
                dbg=DBG_TENSORS is not None, out_in_sb=cfg.out_in_sb, d_tiles=atp.n_d_tiles, bsq=atp.n_bsq_tiles,
                bs_prgs=atp.bs_n_prgs, bs_full=atp.bs_full, s_active_qh=atp.s_active_qh, S=S,
                max_negated=atp.max_negated)), file=sys.stderr, flush=True)
            return orig(sink, out, atp, cfg, TC, sbm, bufs, btc, cp_softmax_stats_out=cp_softmax_stats_out,
                        DBG_TENSORS=DBG_TENSORS)
        print(f"KMM attention one-exchange finalize at bs={atp.bs_full} (s_active_bqh={S})", file=sys.stderr,
              flush=True)
        d, f32 = atp.d_tile_size, atp.inter_type
        off = btc.global_batch_offset * atp.s_active_qh
        row = os.environ.get("QWEN3_VL_MOE_ATTN_ONEXCHG_ROW", "1") == "1"
        sbm.open_scope()
        # this core's [O | max | sum]: max and sum ([S, 1] each, S on partitions) as rows on partition 0
        pack = sbm.alloc_stack((d, 3 * S), dtype=f32, buffer=nl.sbuf)
        for i in range(2):
            nisa.nc_transpose(pack[:1, (1 + i) * S:(2 + i) * S], bufs.max_sum_pack[0:S, i:i + 1],
                              engine=nisa.vector_engine)
        if not row:
            mod.stream_shuffle_broadcast(src=pack[:1, S:3 * S], dst=pack[:d, S:3 * S])
        nisa.tensor_copy(pack[:, 0:S], bufs.running_output[:, 0:S])
        recv = sbm.alloc_stack((d, 3 * S), dtype=f32, buffer=nl.sbuf)
        use_gpsimd = cfg.use_gpsimd_sb2sb and 3 * S * 4 <= 1024
        nisa.sendrecv(src=pack, dst=recv, send_to_rank=(1 - atp.sprior_prg_id), recv_from_rank=(1 - atp.sprior_prg_id),
                      pipe_id=0, dma_engine=nisa.dma_engine.gpsimd_dma if use_gpsimd else nisa.dma_engine.dma)
        # the weights w_c = exp(m_c - M) / (s0 exp(m0 - M) + s1 exp(m1 - M)), M = max(m0, m1); row: on partition 0
        # (then one PE matmul with a ones row broadcasts them down d), else on every partition
        P = 1 if row else d
        gmax = sbm.alloc_stack((P, S), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gmax, data1=pack[:P, S:2 * S], data2=recv[:P, S:2 * S], op=nl.maximum)
        e = sbm.alloc_stack((P, 2 * S), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=e[:, 0:S], data1=pack[:P, S:2 * S], data2=gmax, op=nl.subtract)
        nisa.tensor_tensor(dst=e[:, S:2 * S], data1=recv[:P, S:2 * S], data2=gmax, op=nl.subtract)
        nisa.activation(dst=e, op=nl.exp, data=e)
        den = sbm.alloc_stack((P, S), dtype=f32, buffer=nl.sbuf)
        u = sbm.alloc_stack((P, S), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=den, data1=pack[:P, 2 * S:3 * S], data2=e[:, 0:S], op=nl.multiply)
        nisa.tensor_tensor(dst=u, data1=recv[:P, 2 * S:3 * S], data2=e[:, S:2 * S], op=nl.multiply)
        nisa.tensor_tensor(dst=den, data1=den, data2=u, op=nl.add)
        nisa.reciprocal(den, den)
        w = sbm.alloc_stack((P, 2 * S), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=w[:, 0:S], data1=e[:, 0:S], data2=den, op=nl.multiply)
        nisa.tensor_tensor(dst=w[:, S:2 * S], data1=e[:, S:2 * S], data2=den, op=nl.multiply)
        if row:
            ones = sbm.alloc_stack((1, d), dtype=f32, buffer=nl.sbuf)
            nisa.memset(ones, value=1.0)
            wb = nl.ndarray((d, 2 * S), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(wb, stationary=ones, moving=w)
        else:
            wb = w
        t = sbm.alloc_stack((d, S), dtype=f32, buffer=nl.sbuf)
        u2 = sbm.alloc_stack((d, S), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t, data1=pack[:, 0:S], data2=wb[:, 0:S], op=nl.multiply)
        nisa.tensor_tensor(dst=u2, data1=recv[:, 0:S], data2=wb[:, S:2 * S], op=nl.multiply)
        nisa.tensor_tensor(dst=out[:, off:off + S], data1=t, data2=u2, op=nl.add)
        sbm.close_scope()

    mod._finalize_and_store = finalize
    try:
        yield
    finally:
        mod._finalize_and_store = orig


def rsqrt_pool_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_RSQRT_POOL=1: the rsqrt of the attention block's input norm (rmsnorm_tkg) and of its q/k norm
    runs as data * scale + bias on Vector, then rsqrt on GpSimd, not as a Scalar activation. With the MoE's rsqrt on
    GpSimd (QWEN3_VL_MOE_LOWC_RSQRT_POOL) and its silu from exp (QWEN3_VL_MOE_LOWC_SILU_EXP), a decode layer's Scalar
    activations are all on the exp table: the 1-stream profile loads a table 4 times a layer (~0.26 ms a step)."""
    return os.environ.get("QWEN3_VL_MOE_ATTN_RSQRT_POOL", "0") == "1"


class _NisaRsqrtPool:
    def __init__(self, nisa):
        self._nisa, self.calls = nisa, 0

    def __getattr__(self, name):
        return getattr(self._nisa, name)

    def activation(self, *args, **kwargs):
        import nki.language as nl

        names = ("dst", "op", "data", "bias", "scale")
        a = dict(zip(names, args))
        a.update(kwargs)
        if a.get("op") is not nl.rsqrt or len(args) > 5 or set(a) - set(names):
            return self._nisa.activation(*args, **kwargs)
        nisa, dst, data = self._nisa, a["dst"], a["data"]
        scale, bias = a.get("scale", 1.0), a.get("bias")
        t = nl.ndarray(tuple(data.shape), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t, data=data, op0=nl.multiply, operand0=scale, op1=nl.add,
                           operand1=0.0 if bias is None else bias, engine=nisa.engine.vector)
        nisa.tensor_scalar(dst=t, data=t, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
        nisa.tensor_copy(dst=dst, src=t, engine=nisa.engine.vector)
        self.calls += 1


@contextlib.contextmanager
def rsqrt_pool():
    import importlib

    import nki.isa as nisa

    mods = [importlib.import_module(m) for m in ("nkilib.core.subkernels.rmsnorm_tkg",
                                                 "nkilib.experimental.transformer.attention_block_tkg")]
    proxy = _NisaRsqrtPool(nisa)
    for m in mods:
        m.nisa = proxy
    try:
        yield
    finally:
        for m in mods:
            m.nisa = nisa
        print(f"KMM attention rsqrt on GpSimd: {proxy.calls} activation(rsqrt) swapped", file=sys.stderr, flush=True)


def qk_row_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_QKROW=1: attention_block_tkg's q/k RMSNorm and RoPE for Q and K together, in a few
    instructions. nkilib runs them per head group (Q, then K): transposes and copies to SBUF, memsets a 128x128 ones
    matrix, squares, sums over the partitions with a matmul, rsqrt, multiplies, DMA-loads the gamma, scales, copies back,
    then RoPE_sbuf (a copy and six multiplies/adds): ~4.1 us a layer on the 1-stream critical path. Here the three
    heads' transposes land in one PSUM tile, the rotate-half partner comes from three more transposes of the half rows
    (swapped onto the other partition half), gamma and cos/sin go into two [d, heads * tokens] tables built while the
    QKV projection runs (C = gamma * cos, S = the partner's gamma * -+sin), and after the projection it is x^2, one ones
    matmul, an rsqrt, x * C + partner * S and one multiply by the rsqrt per output. Same math in fp32 (one bf16
    rounding at the end instead of nkilib's rounding after the norm and inside RoPE)."""
    return os.environ.get("QWEN3_VL_MOE_ATTN_QKROW", "0") == "1"


@contextlib.contextmanager
def qk_row(q_norm, k_norm, cos, sin, n_q_heads=None, eps_val=1e-6):
    import importlib

    import nki.isa as nisa
    import nki.language as nl

    mod = importlib.import_module("nkilib.experimental.transformer.attention_block_tkg")
    orig = mod._QKV_processing
    # QKROW_TABLES: the engine building the tables (act | vector | pool). Scalar by default: Vector waits in order for
    # the QKV partial sums and GpSimd carries qkv_tkg's exchange
    teng_name = os.environ.get("QWEN3_VL_MOE_ATTN_QKROW_TABLES", "act")

    state = {}

    def build_tables(T, q_heads, d, eps_val, after):
        """C, S [d, (q_heads + 1) * T] fp32 and the ones/eps constants into state. after: a tile (qkv_tkg's local
        partial sums) the tables are made to depend on, so the scheduler builds them while the exchange is in flight
        and not ahead of qkv_tkg's own pre-exchange instructions on the same engine (that delays the exchange)."""
        nh, half, f32 = q_heads + 1, d // 2, nl.float32
        W = nh * T
        teng = {"pool": nisa.gpsimd_engine, "vector": nisa.vector_engine}.get(teng_name, nisa.scalar_engine)

        def load(dst, src):
            # on a hardware DMA queue: a software-DGE load is issued by GpSimd, ~0.7 us each, ahead of the exchange
            nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)

        # G columns: gamma_q, gamma_k, then each with its halves swapped; CS [d, 2, T]: cos and sin [d / 2, T] on
        # both partition halves
        Gl = nl.ndarray((d, 4), dtype=q_norm.dtype, buffer=nl.sbuf)
        for j, w in enumerate((q_norm, k_norm)):
            w2 = w.reshape((d, 1))
            load(Gl[:, j:j + 1], w2)
            load(Gl[0:half, 2 + j:3 + j], w2[half:d, :])
            load(Gl[half:d, 2 + j:3 + j], w2[0:half, :])
        G = nl.ndarray((d, 4), dtype=f32, buffer=nl.sbuf)  # tensor_scalar's operands are fp32
        nisa.tensor_copy(dst=G, src=Gl, engine=teng)
        if after is not None:
            n = after.shape[0]
            z = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=z, op=nl.copy, data=after[:, 0:1], scale=0.0)
            nisa.activation(dst=G[0:n, 0:1], op=nl.copy, data=G[0:n, 0:1], bias=z)
        CS = nl.ndarray((d, 2, T), dtype=cos.dtype, buffer=nl.sbuf)
        for j, t in enumerate((cos, sin)):
            t2 = t.reshape((half, T))
            load(CS[0:half, j, :], t2)
            load(CS[half:d, j, :], t2)
        ones = nl.ndarray((d, d), dtype=f32, buffer=nl.sbuf)
        nisa.memset(ones, 1.0)
        eps = nl.ndarray((d, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(eps, eps_val)
        # C[:, h] = gamma_h * cos; S[:, h] = gamma_h(swapped) * sin, negated on the low half (out_lo -= x_hi sin)
        C = nl.ndarray((d, W), dtype=f32, buffer=nl.sbuf)
        S = nl.ndarray((d, W), dtype=f32, buffer=nl.sbuf)
        for h in range(nh):
            j = 0 if h < q_heads else 1
            cols = slice(h * T, (h + 1) * T)
            nisa.tensor_scalar(dst=C[:, cols], data=CS[:, 0, :], op0=nl.multiply, operand0=G[:, j:j + 1],
                               engine=teng)
            nisa.tensor_scalar(dst=S[:, cols], data=CS[:, 1, :], op0=nl.multiply, operand0=G[:, 2 + j:3 + j],
                               engine=teng)
        nisa.tensor_scalar(dst=S[0:half, :], data=S[0:half, :], op0=nl.multiply, operand0=-1.0, engine=teng)
        state.update(C=C, S=S, ones=ones, eps=eps, T=T)

    def send_hook(src):
        if state or src is None or n_q_heads is None or len(src.shape) != 2:
            return
        T = src.shape[0]
        if T * (n_q_heads + 1) > 512 or cos.shape[0] * 2 != q_norm.shape[-1]:
            return
        build_tables(T, n_q_heads, q_norm.shape[-1], eps_val, src)

    def proc(QKV, q_heads, kv_heads, B, S_tkg, d_head, n_bxs_tiles, bxs_tile, rmsnorm_pre_enabled, rmsnorm_pre_eps,
             rmsnorm_pre_W_Q, rmsnorm_pre_W_K, cos, sin, rope_contiguous_layout, rmsnorm_post_enabled,
             rmsnorm_post_eps, rmsnorm_post_W_Q, rmsnorm_post_W_K, kv_quant, kv_quant_dtype, k_scale, v_scale,
             io_dtype, sbm):
        T = B * S_tkg
        ok = (n_bxs_tiles == 1 and QKV.buffer == nl.sbuf and kv_heads == 1 and S_tkg == 1 and d_head == 128
              and rmsnorm_pre_enabled and rmsnorm_pre_W_Q is not None and rmsnorm_pre_W_K is not None
              and cos is not None and sin is not None and cos.buffer != nl.sbuf and cos.shape[0] * 2 == d_head
              and rope_contiguous_layout and not rmsnorm_post_enabled and not kv_quant and T * (q_heads + 1) <= 512)
        if not ok:
            print("KMM attention qk-row skipped: " + str(dict(tiles=n_bxs_tiles, sb=QKV.buffer == nl.sbuf,
                  kv=kv_heads, S=S_tkg, d=d_head, pre=rmsnorm_pre_enabled, post=rmsnorm_post_enabled,
                  contiguous=rope_contiguous_layout, quant=kv_quant)), file=sys.stderr, flush=True)
            state.clear()
            return orig(QKV, q_heads, kv_heads, B, S_tkg, d_head, n_bxs_tiles, bxs_tile, rmsnorm_pre_enabled,
                        rmsnorm_pre_eps, rmsnorm_pre_W_Q, rmsnorm_pre_W_K, cos, sin, rope_contiguous_layout,
                        rmsnorm_post_enabled, rmsnorm_post_eps, rmsnorm_post_W_Q, rmsnorm_post_W_K, kv_quant,
                        kv_quant_dtype, k_scale, v_scale, io_dtype, sbm)
        print(f"KMM attention qk-row q/k norm + RoPE at T={T} (tables on {teng_name})", file=sys.stderr, flush=True)
        d, nh, half, f32 = d_head, q_heads + 1, d_head // 2, nl.float32
        W = nh * T
        teng = {"pool": nisa.gpsimd_engine, "vector": nisa.vector_engine}.get(teng_name, nisa.scalar_engine)

        hooked = state.get("T") == T
        if not hooked:
            build_tables(T, q_heads, d_head, float(rmsnorm_pre_eps), None)
        C, S, ones, eps = state["C"], state["S"], state["ones"], state["eps"]
        state.clear()
        print(f"KMM attention qk-row tables {'during the qkv exchange' if hooked else 'after qkv'}", file=sys.stderr,
              flush=True)

        # after the projection: QKV [T, (nh + 1) * d] -> X [d, (h, t)] and its rotate-half partner P
        # (transposes as matmuls against a [T, T] identity, into fp32 PSUM columns: exact)
        ident = nl.shared_identity_matrix(T, dtype=io_dtype)
        X = nl.ndarray((d, W), dtype=f32, buffer=nl.psum)
        P = nl.ndarray((d, W), dtype=f32, buffer=nl.psum)
        for h in range(nh):
            cols = slice(h * T, (h + 1) * T)
            nisa.nc_matmul(X[:, cols], stationary=QKV[:, nl.ds(h * d, d)], moving=ident)
            nisa.nc_matmul(P[0:half, cols], stationary=QKV[:, nl.ds(h * d + half, half)], moving=ident)
            nisa.nc_matmul(P[half:d, cols], stationary=QKV[:, nl.ds(h * d, half)], moving=ident)
        sq = sbm.alloc_stack((d, W), dtype=f32, buffer=nl.sbuf)
        # on Scalar (two PSUM operands are not allowed on Vector), beside Vector's x * C
        nisa.activation(dst=sq, op=nl.square, data=X)
        ss = nl.ndarray((d, W), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(ss, stationary=ones, moving=sq)
        rs = sbm.alloc_stack((d, W), dtype=f32, buffer=nl.sbuf)
        if rsqrt_pool_enabled():
            # with the input norm's rsqrt on GpSimd too, Scalar keeps the exp table for the attention
            nisa.tensor_scalar(dst=rs, data=ss, op0=nl.multiply, operand0=1.0 / d, op1=nl.add,
                               operand1=float(rmsnorm_pre_eps), engine=nisa.vector_engine)
            nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.gpsimd_engine)
        else:
            nisa.activation(dst=rs, op=nl.rsqrt, data=ss, bias=eps, scale=1.0 / d)
        m = sbm.alloc_stack((d, W), dtype=f32, buffer=nl.sbuf)
        m2 = sbm.alloc_stack((d, W), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=m, data1=X, data2=C, op=nl.multiply)
        nisa.tensor_tensor(dst=m2, data1=P, data2=S, op=nl.multiply)
        nisa.tensor_tensor(dst=m, data1=m, data2=m2, op=nl.add)

        # nkilib's layouts: Q [d, (t, q_head)], K [d, t]
        Q_sb = sbm.alloc_stack((d, T * q_heads), dtype=io_dtype, buffer=nl.sbuf)
        K_sb = sbm.alloc_stack((d, T), dtype=io_dtype, buffer=nl.sbuf)
        qw = q_heads * T
        if T == 1:
            nisa.tensor_tensor(dst=Q_sb, data1=m[:, 0:qw], data2=rs[:, 0:qw], op=nl.multiply)
        else:
            nisa.tensor_tensor(dst=Q_sb.reshape((d, T, q_heads)),
                               data1=m[:, 0:qw].reshape((d, q_heads, T)).permute((0, 2, 1)),
                               data2=rs[:, 0:qw].reshape((d, q_heads, T)).permute((0, 2, 1)), op=nl.multiply)
        nisa.tensor_tensor(dst=K_sb, data1=m[:, qw:W], data2=rs[:, qw:W], op=nl.multiply)

        V_hbm = nl.ndarray((B, kv_heads, S_tkg, d), dtype=io_dtype, buffer=nl.shared_hbm,
                           name=f"{sbm.get_name_prefix()}v_attention_hbm")
        V_sb = sbm.alloc_stack((T, d), dtype=io_dtype, buffer=nl.sbuf)
        nisa.tensor_copy(V_sb, QKV[:, nl.ds(d * nh, d)])
        nisa.dma_copy(V_hbm.reshape((T, d)), V_sb)
        return Q_sb, K_sb, V_hbm, V_sb

    global _QKV_SEND_HOOK
    mod._QKV_processing, _QKV_SEND_HOOK = proc, send_hook
    try:
        yield
    finally:
        mod._QKV_processing, _QKV_SEND_HOOK = orig, None


def blk_pre_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_BLKPRE=1: attention_tkg's per-core block index tables (the sub-block ids its K/V cache
    gathers read) come from the host graph, computed once a step from the block table (block_table_prep), and
    are DMA-loaded, instead of being rebuilt in every layer's kernel by a table load, an iota, a scale-and-add, a PE
    transpose, casts and a predicated copy. Those ran after the QKV exchange (GpSimd and Vector are in-order and wait
    on it), so in the 1-stream profile the K gather started ~2.3 us after the QKV result and the K and V gathers
    (~1.3 us of GpSimd each) gated the attention. Exact: the same integers."""
    return os.environ.get("QWEN3_VL_MOE_ATTN_BLKPRE", "0") == "1"


def block_table_prep(table):
    """[B, kv_heads, blocks] folded block table (-1 inactive) -> [2, 2, 128, B * kv_heads] int32: per physical
    core c of the LNC2 core (each attends over half of the blocks), the sub-block id of partition p for row b, as
    attention_tkg's _load_and_reshape_active_blk_table builds it (block * R + p % R with R = 256 / blocks, negative
    for an inactive block), and the same with inactive entries replaced by p (its _fill_inactive_block_slots_with_
    spread for one column). None unless 256 % blocks == 0."""
    import torch

    rows = table.reshape(-1, table.shape[-1]).to(torch.int64)  # kv heads folded into the batch
    n = rows.shape[-1]
    if 256 % n or n % 2:
        return None
    R, B = 256 // n, rows.shape[0]
    # broadcasts only (an index gather here lowers to one DMA per element in the decode graph): partition
    # p = (block within the core's half) * R + j
    blk = rows.view(B, 2, n // 2, 1).expand(B, 2, n // 2, R).reshape(B, 2, 128)
    j = torch.arange(R, device=table.device, dtype=torch.int64).repeat(n // 2).view(1, 1, 128)
    p = torch.arange(128, device=table.device, dtype=torch.int64).view(1, 1, 128)
    signed = blk * R + j  # [B, 2, 128]
    spread = torch.where(signed < 0, p.expand_as(signed), signed)
    planes = [signed, spread]
    if vidx_pre_enabled():
        planes.append(_vidx_snake(spread, n))
    # -> [core, {signed, spread[, V gather index]}, 128, B]
    return torch.stack(planes, dim=2).permute(1, 2, 3, 0).to(torch.int32).contiguous()


def vidx_pre_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_VIDX_PRE=1 (with QWEN3_VL_MOE_ATTN_BLKPRE): the V gather's index table, in the column-major
    ("snake") order its batched dma_copy reads, also comes from the host graph (a third plane of block_table_prep),
    instead of attention_tkg's _rearrange_indices_for_batched_dma, an SBUF -> HBM copy and a DMA transpose back.
    Why: in the 26-row verify serving profile those two DMAs wait on the K gather's completion (the transpose's
    trigger on Sync waits for the GpSimd queue) and land ~23 us into the layer; the V gather (GpSimd, ~12 us for
    ~2 MB) starts after them, at ~24, though GpSimd is free from ~19.5, and PV waits for V to ~36.6 while the softmax
    is done at ~30.5. Exact: the same integers."""
    return os.environ.get("QWEN3_VL_MOE_ATTN_VIDX_PRE", "0") == "1"


def _vidx_group(B: int, blocks: int, cap: int = 128, batching_cap: int = 64) -> int:
    """attention_tkg's V DMA batch size (_compute_dma_batch_params with one fold a row, the V-load cap 128) for B
    rows of ``blocks`` pages of 128 tokens: block_len = 128 * blocks / 256 tokens a partition."""
    bl = blocks // 2
    for m in range(B, 0, -1):
        if B % m == 0 and m <= batching_cap and m * bl <= cap:
            return m
    return 1


def _vidx_snake(spread, blocks: int):
    """spread [B, 2, 128] (core, partition) -> [B, 2, 128]: per core, _rearrange_indices_for_batched_dma of the
    [128, B] spread table for group size N: out[q, r] = in[p, g * N + n], f = r * 128 + q, g = f // (128 N),
    p = f % (128 N) // N, n = f % N."""
    import torch

    B = spread.shape[0]
    N = _vidx_group(B, blocks)
    q = torch.arange(128, device=spread.device, dtype=torch.int64).view(128, 1)
    r = torch.arange(B, device=spread.device, dtype=torch.int64).view(1, B)
    f = r * 128 + q
    g, rem = f // (128 * N), f % (128 * N)
    flat = ((rem // N) * B + g * N + rem % N).reshape(-1)  # index into in[p, col] flattened as p * B + col
    out = []
    for c in range(2):
        t = spread[:, c, :].t().reshape(-1)  # [128 * B]: in[p, col] at p * B + col
        out.append(t[flat].view(128, B).t())  # [B, 128]
    return torch.stack(out, dim=1)


@contextlib.contextmanager
def blk_prep(pre):
    import importlib

    import nki.isa as nisa
    import nki.language as nl

    mod = importlib.import_module("nkilib.core.attention.attention_tkg")
    orig = mod._load_and_reshape_active_blk_table
    orig_rearr = mod._rearrange_indices_for_batched_dma
    nplanes = pre.shape[1]
    vidx = {}

    def rearranged(active_blocks_sb_u32, total_columns, group_size, TC, sbm):
        hit = vidx.get("tile") is not None and active_blocks_sb_u32 is vidx.get("src")
        if hit and group_size == vidx["N"] and total_columns == pre.shape[-1]:
            vidx["used"] = vidx.get("used", 0) + 1
            print(f"KMM attention V gather index from the host (N={group_size}, columns={total_columns})",
                  file=sys.stderr, flush=True)
            return vidx["tile"]
        print(f"KMM attention V gather index rearranged in the kernel (host N={vidx.get('N')}, N={group_size}, "
              f"columns={total_columns}, host table {'yes' if hit else 'no'})", file=sys.stderr, flush=True)
        return orig_rearr(active_blocks_sb_u32, total_columns, group_size, TC, sbm)

    def patched(active_blk_table, atp, sbm, bufs, btc, fa_ctx, additionally_emit_fold_major=False):
        B = pre.shape[-1]
        R, c = atp.blk_cache_resize_factor, atp.sprior_prg_id
        fold = atp.block_len * 128
        ok = (atp.sprior_n_prgs == 2 and fa_ctx.dynamic_tile_offset_sbuf is None and R > 1
              and active_blk_table.shape[1] * R == 256 and fa_ctx.tile_offset % fold == 0
              and fa_ctx.tile_offset // fold == c and fa_ctx.tile_s_prior <= fold
              and btc.global_batch_offset == 0 and atp.bs == B and not additionally_emit_fold_major
              and bufs.DBG_ACTIVE_TABLE is None and bufs.k_prior_reshaped.shape[0] >= 128)
        if not ok:
            print(f"KMM attention block table from the host skipped (R={R}, core={c}, bs={atp.bs}, B={B})",
                  file=sys.stderr, flush=True)
            return orig(active_blk_table, atp, sbm, bufs, btc, fa_ctx,
                        additionally_emit_fold_major=additionally_emit_fold_major)
        print(f"KMM attention block table from the host at bs={B} (R={R}, core {c})", file=sys.stderr, flush=True)
        atp.num_folds_per_batch = 1
        flat = pre.reshape((nplanes * 2 * 128, B))
        sb = sbm.alloc_stack((128, B), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sb, src=flat[nl.ds(nplanes * c * 128, 128), :], dge_mode=nisa.dge_mode.hwdge,
                      engine=nisa.engine.sync)
        bufs.active_blocks_sb = sb
        if atp.use_dma_transpose or not atp.use_v_dma_skipping:
            sp = sbm.alloc_stack((128, B), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sp, src=flat[nl.ds((nplanes * c + 1) * 128, 128), :], dge_mode=nisa.dge_mode.hwdge,
                          engine=nisa.engine.sync)
            u32 = sbm.alloc_stack((128, B), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.tensor_copy(u32, sp, engine=nisa.vector_engine)
            bufs.active_blocks_sb_u32 = u32
            if nplanes > 2:
                # the V gather's snake-ordered index (QWEN3_VL_MOE_ATTN_VIDX_PRE), loaded with the tables above
                vs = sbm.alloc_stack((128, B), dtype=nl.int32, buffer=nl.sbuf)
                nisa.dma_copy(dst=vs, src=flat[nl.ds((nplanes * c + 2) * 128, 128), :],
                              dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                vu = sbm.alloc_stack((128, B), dtype=nl.uint32, buffer=nl.sbuf, align=32)
                nisa.tensor_copy(vu, vs, engine=nisa.vector_engine)
                vidx.update(tile=vu, src=u32, N=_vidx_group(B, active_blk_table.shape[-1]))

    mod._load_and_reshape_active_blk_table = patched
    if nplanes > 2:
        mod._rearrange_indices_for_batched_dma = rearranged
    try:
        yield
    finally:
        mod._load_and_reshape_active_blk_table = orig
        mod._rearrange_indices_for_batched_dma = orig_rearr


def small_loads_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_SMALL_ACT=1: the decode attention kernel's small input loads (RoPE cos/sin, the position
    ids, the active-mask blocks) go out on the Scalar engine's hardware DMA queue instead of the Sync queue.
    Why: in the 13-row serving profile the Sync queue waits ~14 us a layer for the K gather-transpose on GpSimd
    (its wait ends ~2 us after attention_tkg.py:2380), and these loads sit behind that wait. RoPE then starts at
    ~23 us of the layer although QKV is done at ~16, and QK (24 us) waits on Q, not on K (landed by ~19). The loads
    read kernel inputs only, so they can go first on any queue. Exact: the same bytes, another queue."""
    return os.environ.get("QWEN3_VL_MOE_ATTN_SMALL_ACT", "0") == "1"


# functions whose dma_copy calls are the small input loads (nkilib attention_block_tkg / attention_tkg / gen_mask_tkg)
_SMALL_LOAD_FUNCS = ("_to_sbuf", "_load_and_broadcast_pos_ids", "_load_active_mask_block_kv")


class _NisaSmallLoads:
    def __init__(self, nisa):
        self._nisa, self.calls = nisa, collections.Counter()

    def __getattr__(self, name):
        return getattr(self._nisa, name)

    def dma_copy(self, *args, **kwargs):
        fn = sys._getframe(1).f_code.co_name
        if fn in _SMALL_LOAD_FUNCS and kwargs.get("engine") is None and kwargs.get("dge_mode") is None:
            kwargs["dge_mode"] = self._nisa.dge_mode.hwdge
            kwargs["engine"] = self._nisa.engine.scalar
            self.calls[fn] += 1
        return self._nisa.dma_copy(*args, **kwargs)


@contextlib.contextmanager
def small_loads_on_scalar():
    import importlib

    import nki.isa as nisa

    mods = []
    for name in ("nkilib.experimental.transformer.attention_block_tkg", "nkilib.core.attention.attention_tkg",
                 "nkilib.core.attention.gen_mask_tkg"):
        try:
            mods.append(importlib.import_module(name))
        except ImportError:
            pass
    proxy = _NisaSmallLoads(nisa)
    saved = [(m, m.nisa) for m in mods if hasattr(m, "nisa")]
    for m, _ in saved:
        m.nisa = proxy
    try:
        yield
    finally:
        for m, orig in saved:
            m.nisa = orig
        print(f"KMM attention small loads on the Scalar queue: {dict(proxy.calls)}", file=sys.stderr, flush=True)


def iota_early_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_IOTA_EARLY=1: the decode attention mask's position iota (gen_mask_tkg's block-KV
    iota[p, f] = base + p * block_len + f, one GpSimd iota a fold) is built from two iotas made first in the kernel
    (f, and p) by Vector ops, instead of GpSimd iotas emitted where the mask is made.
    Why: in the 26-row speculative verify profile (13 requests x 2 tokens), core 1's GpSimd runs its mask iota only
    after the V cache-update DMA, which waits on the V gather landing (~40 us into the layer); core 1's mask, QK,
    softmax and PV then run ~11 us after core 0's, and core 0 waits for them in the cross-core exchange. At 13 rows
    the iota runs at ~28 us on both cores. Exact: integer values below 2^24 in fp32, as the iota writes them."""
    return os.environ.get("QWEN3_VL_MOE_ATTN_IOTA_EARLY", "0") == "1"


@contextlib.contextmanager
def iota_early():
    import importlib

    import nki.isa as nisa
    import nki.language as nl

    mod = importlib.import_module("nkilib.core.attention.gen_mask_tkg")
    orig = mod._generate_iota_tensor
    P, FW = 128, 128
    # made first in program order, from no inputs: fcol[p, f] = f, prow[p, 0] = p
    fcol = nl.ndarray((P, FW), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=fcol, pattern=[[1, FW]], offset=0, channel_multiplier=0)
    prow = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=prow, pattern=[[1, 1]], offset=0, channel_multiplier=1)
    used = collections.Counter()

    def patched(tmp_iota, n_sprior_tile, s_prior_per_shard, sprior_prg_id, s_prior_offset, block_len, strided_mm1,
                n_sprior_tile_total=0):
        if not (0 < block_len <= FW and n_sprior_tile % block_len == 0 and tmp_iota.dtype == nl.float32):
            used["gpsimd"] += 1
            return orig(tmp_iota, n_sprior_tile, s_prior_per_shard, sprior_prg_id, s_prior_offset, block_len,
                        strided_mm1, n_sprior_tile_total)
        used[f"vector bl={block_len}"] += 1
        iota_base = sprior_prg_id * s_prior_per_shard + s_prior_offset
        for fold_idx in range(n_sprior_tile // block_len):
            fold_base = iota_base + fold_idx * P * block_len
            col = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            # col[p] = p * block_len + fold_base, then + f: the iota's value, exact in fp32
            nisa.tensor_scalar(dst=col, data=prow, op0=nl.multiply, operand0=float(block_len), op1=nl.add,
                               operand1=float(fold_base), engine=nisa.vector_engine)
            nisa.tensor_scalar(dst=tmp_iota[:, nl.ds(fold_idx * block_len, block_len)], data=fcol[:, 0:block_len],
                               op0=nl.add, operand0=col, engine=nisa.vector_engine)

    mod._generate_iota_tensor = patched
    try:
        yield
    finally:
        mod._generate_iota_tensor = orig
        print(f"KMM attention mask iota early: {dict(used)}", file=sys.stderr, flush=True)


def norm_noshard_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_NORM_NOSHARD=1: the decode attention's input RMSNorm runs on all rows on each core of the
    LNC2 pair, instead of nkilib's BxS split (rmsnorm_tkg shards rows over the two cores above SHARDING_THRESHOLD = 18
    rows and trades the halves with a sendrecv).
    Why: in the 26-row speculative verify profile (13 requests x 2 rows) that sendrecv is the first cross-core exchange
    of the kernel, and the QKV matmul waits for it. Its GpSimd control and its Sync trigger sit behind the K
    gather-transposes in those engines' queues, so it lands ~11 us after the norm (norm done ~14.4 us into the layer,
    QKV matmul at ~26.9). At 13 rows (no split) the QKV matmul starts right after the norm. Exact: each row's norm is
    the same instructions on the same data, done on both cores instead of one."""
    return os.environ.get("QWEN3_VL_MOE_ATTN_NORM_NOSHARD", "0") == "1"


@contextlib.contextmanager
def norm_no_row_shard():
    import importlib

    mod = importlib.import_module("nkilib.core.subkernels.rmsnorm_tkg")
    orig = mod.SHARDING_THRESHOLD
    mod.SHARDING_THRESHOLD = 1 << 30
    try:
        yield
    finally:
        mod.SHARDING_THRESHOLD = orig
        print(f"KMM attention input norm on all rows on each core (rmsnorm_tkg threshold {orig} -> off)",
              file=sys.stderr, flush=True)


def qkv_noshard_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_QKV_NOSHARD=1: the decode attention's input RMSNorm and QKV projection run whole on each core
    of the LNC2 pair (nkilib's rmsnorm_tkg and qkv_tkg see one program), instead of the norm's row split and the QKV's
    split of the H contraction, whose partial sums the cores trade with a sendrecv and add in bf16.
    Why: in the 26-row speculative verify profile both sendrecvs sit on the QKV path, and each one's trigger waits on
    Sync for the K gather-transposes queued on GpSimd: with QWEN3_VL_MOE_ATTN_NORM_NOSHARD the norm's exchange goes,
    and the QKV exchange then holds the QKV result from ~22 to ~36 us into the layer (QK at ~30). Costs each core the
    other half of the QKV matmuls (~1 us) and of the QKV weight read (1 MB). Not byte-equal: the QKV sum is one fp32
    accumulation rounded once, not two bf16 partials added in bf16."""
    return os.environ.get("QWEN3_VL_MOE_ATTN_QKV_NOSHARD", "0") == "1"


@contextlib.contextmanager
def qkv_no_shard():
    import importlib

    mods = [importlib.import_module(n) for n in ("nkilib.core.qkv.qkv_tkg", "nkilib.core.subkernels.rmsnorm_tkg")]
    saved = [(m, m.get_verified_program_sharding_info) for m in mods]
    calls = collections.Counter()

    def one_program(orig, tag):
        def info(*args, **kwargs):
            r = orig(*args, **kwargs)
            calls[f"{tag} lnc {r[1]} -> 1"] += 1
            return (r[0], 1, 0)
        return info

    for m, orig in saved:
        m.get_verified_program_sharding_info = one_program(orig, m.__name__.rsplit(".", 1)[-1])
    try:
        yield
    finally:
        for m, orig in saved:
            m.get_verified_program_sharding_info = orig
        print(f"KMM attention norm + QKV whole on each core: {dict(calls)}", file=sys.stderr, flush=True)


def maybe():
    stack = contextlib.ExitStack()
    if qkv_noshard_enabled():
        stack.enter_context(qkv_no_shard())
    if norm_noshard_enabled():
        stack.enter_context(norm_no_row_shard())
    if iota_early_enabled():
        stack.enter_context(iota_early())
    if pe_k_transpose_enabled():
        stack.enter_context(pe_k_transpose())
    if nosplit_enabled():
        stack.enter_context(no_sprior_split())
    if bshard_enabled():
        stack.enter_context(batch_shard())
    if one_exchange_enabled():
        stack.enter_context(one_exchange_finalize())
    if norm_dma_enabled():
        stack.enter_context(norm_dma_load())
    if icol_enabled():
        stack.enter_context(qkv_i_column_tiling())
    if enabled():
        stack.enter_context(hwdge_weight_loads())
    if rsqrt_pool_enabled():
        stack.enter_context(rsqrt_pool())
    if small_loads_enabled():
        stack.enter_context(small_loads_on_scalar())
    return stack
