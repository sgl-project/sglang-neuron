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
    if norm_dma_enabled():
        stack.enter_context(norm_dma_load())
    if icol_enabled():
        stack.enter_context(qkv_i_column_tiling())
    if enabled():
        stack.enter_context(hwdge_weight_loads())
    if rsqrt_pool_enabled():
        stack.enter_context(rsqrt_pool())
    return stack
