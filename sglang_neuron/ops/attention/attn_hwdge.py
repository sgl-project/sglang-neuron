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

import contextlib
import os
import sys


def enabled() -> bool:
    return os.environ.get("QWEN3_VL_MOE_ATTN_HWDGE", "0") == "1"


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


@contextlib.contextmanager
def norm_dma_load():
    import importlib

    mod = importlib.import_module("nkilib.core.subkernels.norm_tkg_utils")
    orig = mod._CONTIGUOUS_LOAD_H_THRESHOLD
    mod._CONTIGUOUS_LOAD_H_THRESHOLD = 0
    try:
        yield
    finally:
        mod._CONTIGUOUS_LOAD_H_THRESHOLD = orig
        print(f"KMM norm dma load traced: norm_tkg_utils contiguous-load threshold {orig} -> 0", file=sys.stderr,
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


def maybe():
    stack = contextlib.ExitStack()
    if pe_k_transpose_enabled():
        stack.enter_context(pe_k_transpose())
    if nosplit_enabled():
        stack.enter_context(no_sprior_split())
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
    return stack
