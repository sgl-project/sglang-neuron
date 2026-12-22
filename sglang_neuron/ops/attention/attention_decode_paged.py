# SPDX-License-Identifier: Apache-2.0
"""Decode attention of the dense models over a bf16 paged cache: nkilib's attention_block_tkg runs the QKV projection
(with its bias), the per-head RMSNorm of Q and K before RoPE, RoPE, causal attention over the row's pages and its own
token, the K/V write and the output projection in one call per layer.

A rank may hold several KV heads. The cache is [pages, kv_heads, page, d], which the kernel reads as kv_heads blocks per
page: a row's block table and its write slot are folded per KV head (``page * kv_heads + head``). The kernel masks the
prior by position (``pos_ids``) over every block of the graph's table; ``max_context_len`` ends its loop early only on
nkilib's flash-attention path, a prior above its 8K tile. On a CPU the torch path computes the same attention."""

import contextlib
import sys
from dataclasses import dataclass

import nki
import torch
from nkilib.core.utils.common_types import QuantizationType
from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg
from torch import Tensor

from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.utils.hardware_config import get_logical_nc_config
from sglang_neuron.utils.neuron_utils import can_run_kernel


@dataclass
class PagedDecodeInputs:
    """A decode step's kernel inputs, shared by every layer: ``table`` [B, kv_heads, blocks] folded block ids (the
    row's first block again for a block that starts at or after the row's new token, -1 for a row without one),
    ``update_idx`` the new token's folded slot row per KV head ([B, kv_heads, 1], or [B, 1] with one KV head, as the
    kernel takes them), ``pos_ids`` [B, 1] fp32 its position, ``active_mask`` [1, B, q_heads, 1] and ``max_context``
    [1] int32."""

    table: Tensor
    update_idx: Tensor
    pos_ids: Tensor
    active_mask: Tensor
    max_context: Tensor
    # QWEN3_VL_MOE_ATTN_BLKPRE=1: attention_tkg's per-core block index tables (attn_hwdge.block_table_prep)
    blk_pre: Tensor | None = None


def paged_decode_inputs(block_table: Tensor, slots: Tensor, positions: Tensor, *, kv_heads: int, q_heads: int,
                        page: int) -> PagedDecodeInputs:
    """The kernel inputs of a decode step from the runtime's metadata: ``block_table`` [B, blocks] int32 (-1 past a
    row's pages), ``slots`` [B] the new token's slot, ``positions`` [B] its position. A padding row (slot 0, position 0)
    writes SGLang's reserved page 0 and attends nothing before itself. Only a padding row's table names the reserved
    block: a real row's columns past its prior repeat its own first block."""
    rows, blocks = block_table.shape
    heads = torch.arange(kv_heads, device=block_table.device, dtype=torch.int64)
    pages = block_table.to(torch.int64)
    folded = pages[:, None, :] * kv_heads + heads[None, :, None]
    starts = torch.arange(blocks, device=block_table.device, dtype=torch.int64) * page
    positions = positions.to(torch.int64)
    # a block holds prior keys while it starts before the row's new token; the kernel masks the rest by position.
    # Columns past the prior repeat the row's first block: the SDK 2.34 kernel gathers a -1 column from pool pages
    # spread over the cache (page 0, which dummy and padding rows write, among them), and a masked NaN there reaches
    # every row of the batch (0 x NaN).
    prior = starts[None, None, :] < positions[:, None, None]
    first = torch.where(pages[:, None, :1] >= 0, folded[:, :, :1], torch.full_like(folded[:, :, :1], -1))
    table = torch.where(prior, folded, first.expand_as(folded)).to(torch.int32)
    slots = torch.clamp(slots.to(torch.int64), min=0)
    update = ((slots // page)[:, None] * kv_heads + heads[None, :]) * page + (slots % page)[:, None]
    return PagedDecodeInputs(
        table=table,
        update_idx=(update.unsqueeze(-1) if kv_heads > 1 else update).to(torch.int32),
        pos_ids=positions.to(torch.float32).view(rows, 1),
        active_mask=torch.ones((1, rows, q_heads, 1), dtype=torch.uint8, device=block_table.device),
        max_context=(positions.max() + 1).to(torch.int32).reshape(1),
        blk_pre=_blk_pre(table, kv_heads),
    )


def paged_verify_inputs(block_table: Tensor, slots: Tensor, positions: Tensor, s_active: int, *, q_heads: int,
                        page: int) -> PagedDecodeInputs:
    """The kernel inputs of a speculative verify step: each of the B rows of ``block_table`` [B, blocks] brings
    ``s_active`` consecutive new tokens, ``slots`` and ``positions`` [B * s_active] request-major. Token s of row b
    attends the row's prior (the positions before its first new token) and new tokens 0 .. s; all s_active K/V rows
    are written. One KV head a rank (the decode's layout under TP16)."""
    rows, blocks = block_table.shape
    S = s_active
    first = positions.view(rows, S)[:, 0].to(torch.int64)
    starts = torch.arange(blocks, device=block_table.device, dtype=torch.int64) * page
    prior = starts[None, :] < first[:, None]
    table = torch.where(prior, block_table.to(torch.int64), torch.full_like(block_table, -1, dtype=torch.int64))
    table = table.to(torch.int32).unsqueeze(1)
    # key s_k is visible to query s_q when s_k <= s_q: mask [s_k, B, q, s_q]
    active = torch.triu(torch.ones(S, S, dtype=torch.uint8, device=block_table.device))
    return PagedDecodeInputs(
        table=table,
        update_idx=torch.clamp(slots.to(torch.int64), min=0).view(rows, S).to(torch.int32),
        pos_ids=first.to(torch.float32).view(rows, 1).expand(rows, S).contiguous(),
        active_mask=active[:, None, None, :].expand(S, rows, q_heads, S).contiguous(),
        max_context=(positions.to(torch.int64).max() + 1).to(torch.int32).reshape(1),
        blk_pre=_blk_pre(table, 1),
    )


def _blk_pre(table: Tensor, kv_heads: int) -> Tensor | None:
    from sglang_neuron.ops.attention import attn_hwdge

    return attn_hwdge.block_table_prep(table) if attn_hwdge.blk_pre_enabled() and kv_heads == 1 else None


@nki.jit
def _attention_block_tkg(X, W_qkv, bias_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache,
                         V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
                         W_out, rms_gamma=None, rms_eps=None, blk_pre=None, resid=None, W_qkv_b=None, W_out_b=None):
    import sys

    if W_qkv_b is not None:
        return _attention_headsplit(X, W_qkv, W_qkv_b, bias_qkv, q_norm, k_norm, norm_eps, cos, sin,
                                    active_blocks_table, K_cache, V_cache, attention_mask, kv_cache_update_idx,
                                    pos_ids, max_context_len, softmax_scale, W_out, W_out_b, rms_gamma, rms_eps)

    qk_norm = q_norm is not None
    from sglang_neuron.ops.attention import attn_hwdge

    print(f"KMM attention trace: fused input norm={int(rms_gamma is not None)} hwdge={int(attn_hwdge.enabled())}",
          file=sys.stderr, flush=True)
    import contextlib

    qk_row = (attn_hwdge.qk_row(q_norm, k_norm, cos, sin, n_q_heads=W_out.shape[0] // q_norm.shape[-1],
                                 eps_val=float(norm_eps)) if qk_norm and attn_hwdge.qk_row_enabled()
              else contextlib.nullcontext())
    blk = attn_hwdge.blk_prep(blk_pre) if blk_pre is not None else contextlib.nullcontext()
    xs = None
    if resid is not None:
        X, xs = _residual_in_sbuf(X, resid)
    wout = _wout_early(W_out, q_norm.shape[-1] if q_norm is not None else V_cache.shape[-1]) \
        if wout_early_enabled() else contextlib.nullcontext()
    qkvw = _qkvw_early(W_qkv) if qkvw_early_enabled() else contextlib.nullcontext()
    with attn_hwdge.maybe(), qk_row, blk, wout, qkvw:
        res = _attention_block_tkg_call(X, W_qkv, bias_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
                                         K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids,
                                         max_context_len, softmax_scale, W_out, rms_gamma, rms_eps, qk_norm)
    return res if xs is None else (*res, xs)


def headsplit_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_HEADSPLIT=1 (LNC2, 2 query heads and 1 KV head a rank): the two physical cores split the
    rank's attention by query head instead of by the prior. Core s runs nkilib's attention_block_tkg as a one-core
    program on query head s and the shared KV head: its own QKV projection over the whole H (no exchange of QKV
    partials), attention over the whole prior (no exchange of softmax halves), and the output projection of its head
    over every column, stored as row s of a [2, H] output; the graph's all-reduce sums the 32 rows and the two are
    added after it (as QWEN3_VL_MOE_T1_NOX). Both cores write the same new K / V. Costs ~0.5 MB more QKV weights and
    the other half of the prior a core."""
    import os

    return os.environ.get("QWEN3_VL_MOE_ATTN_HEADSPLIT", "0") == "1"


@contextlib.contextmanager
def _one_core_view():
    """While attention_block_tkg traces under headsplit: every sharding query sees one program, and the kernel's
    internal shared HBM tensors become this core's private ones (two one-core programs share nothing)."""
    import nki.language as nl

    saved = (nl.num_programs, nl.program_id, nl.program_ndim, nl.ndarray)
    real_ndarray = saved[3]

    def ndarray(shape, dtype=None, buffer=None, *args, **kwargs):
        if buffer is nl.shared_hbm:
            buffer = nl.private_hbm
        return real_ndarray(shape, dtype, buffer, *args, **kwargs)

    nl.num_programs = lambda *a, **k: 1
    nl.program_id = lambda *a, **k: 0
    nl.program_ndim = lambda *a, **k: 0
    nl.ndarray = ndarray
    try:
        yield
    finally:
        nl.num_programs, nl.program_id, nl.program_ndim, nl.ndarray = saved


def _attention_headsplit(X, W_qkv_a, W_qkv_b, bias_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
                         K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len,
                         softmax_scale, W_out_a, W_out_b, rms_gamma, rms_eps):
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    from sglang_neuron.ops.attention import attn_hwdge

    _, nc, s = get_verified_program_sharding_info("attn_headsplit", (0, 1))
    B, S, H = X.shape
    out = nl.ndarray((2, H), dtype=X.dtype, buffer=nl.shared_hbm)
    qk_norm = q_norm is not None
    W_qkv, W_out = (W_qkv_a, W_out_a) if s == 0 else (W_qkv_b, W_out_b)
    with attn_hwdge.maybe(), _one_core_view():
        res = attention_block_tkg(
            X=X, X_hidden_dim_actual=None, rmsnorm_X_enabled=rms_gamma is not None, rmsnorm_X_eps=rms_eps,
            rmsnorm_X_gamma=rms_gamma, W_qkv=W_qkv, bias_qkv=bias_qkv, quantization_type_qkv=QuantizationType.NONE,
            weight_dequant_scale_qkv=None, input_dequant_scale_qkv=None, rmsnorm_QK_pre_rope_enabled=qk_norm,
            rmsnorm_QK_pre_rope_eps=norm_eps if qk_norm else 0.0, rmsnorm_QK_pre_rope_W_Q=q_norm,
            rmsnorm_QK_pre_rope_W_K=k_norm, cos=cos, sin=sin, rope_contiguous_layout=True,
            rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=0.0, rmsnorm_QK_post_rope_W_Q=None,
            rmsnorm_QK_post_rope_W_K=None, K_cache_transposed=False, active_blocks_table=active_blocks_table,
            K_cache=K_cache, V_cache=V_cache, attention_mask=attention_mask, sink=None, update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx, W_out=W_out, bias_out=None,
            quantization_type_out=QuantizationType.NONE, weight_dequant_scale_out=None, input_dequant_scale_out=None,
            transposed_out=False, out_in_sb=True, softmax_scale=softmax_scale, pos_ids=pos_ids,
            max_context_len=max_context_len)
    o = res[0]
    print(f"KMM attention headsplit traced: core {s} of {nc}, output {tuple(o.shape)} in {o.buffer}",
          file=sys.stderr, flush=True)
    nisa.dma_copy(dst=out[s : s + 1, :], src=o.reshape((1, H)) if tuple(o.shape) != (1, H) else o)
    return out, K_cache, V_cache


def qkvw_early_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_QKVW_EARLY=1: this core's QKV weight shard loads into its own SBUF at the kernel's start.

    Why: in the 1-stream profiles (plugins e77fda0, 4f339bb) qkv_tkg's weight load (1 MB a core, [128, 8, 512]) waits
    on the input RMSNorm's matmul (its SBUF reuses the norm's), so it starts ~4 us into the kernel and the QKV matmuls
    and the cores' exchange of the QKV partials wait for it (~3.5-4 us a layer); nothing in it depends on x."""
    import os

    return os.environ.get("QWEN3_VL_MOE_ATTN_QKVW_EARLY", "0") == "1"


@contextlib.contextmanager
def _qkvw_early(W_qkv):
    """While attention_block_tkg traces: W_qkv's shard of this core [128, H / 128 / nc, I] is loaded here, first in
    program order (two halves on the Sync and Scalar queues), and qkv_tkg's weight tile is that tensor (its own load
    of it is skipped). Only for one I block and one H block a core; anything else keeps qkv_tkg's own load."""
    import importlib

    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    qm = importlib.import_module("nkilib.core.qkv.qkv_tkg")
    _, nc, s = get_verified_program_sharding_info("attn_qkvw", (0, 1))
    H, I = W_qkv.shape
    P = nl.tile_size.pmax
    h1s = H // P // nc
    nt = qm.NUM_TILES_PER_H_BLOCK
    if h1s > nt:
        yield
        return
    pre = nl.ndarray((P, 1, nt, I), dtype=W_qkv.dtype, buffer=nl.sbuf)
    src = W_qkv.reshape((nc, P, h1s, I)).select(dim=0, index=s)
    half = max(1, h1s // 2)
    for j0, eng in ((0, nisa.engine.sync), (half, nisa.engine.scalar)):
        j1 = h1s if j0 else half
        if j1 > j0:
            nisa.dma_copy(dst=pre.select(dim=1, index=0).slice(dim=1, start=j0, end=j1),
                          src=src.slice(dim=1, start=j0, end=j1), dge_mode=nisa.dge_mode.hwdge, engine=eng)
    state = {"pending": False, "used": 0}

    class _Sbm:
        def __init__(self, sbm):
            self._sbm = sbm

        def __getattr__(self, name):
            return getattr(self._sbm, name)

        def alloc_stack(self, shape, *args, name=None, **kwargs):
            if (str(name or "").startswith("qkv_w_sb_block_") and tuple(shape) == (P, 1, nt, I)
                    and kwargs.get("dtype", args[0] if args else None) == W_qkv.dtype):
                state["pending"] = True
                state["used"] += 1
                return pre
            return self._sbm.alloc_stack(shape, *args, name=name, **kwargs)

    class _Nisa:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def dma_copy(self, *args, **kwargs):
            dst = kwargs.get("dst", args[0] if args else None)
            if state["pending"] and dst is not None and tuple(dst.shape) == (P, h1s, I):
                state["pending"] = False
                return None
            return self._inner.dma_copy(*args, **kwargs)

    fns = {n: getattr(qm, n) for n in ("_qkv_projection_I_column_tiled", "_qkv_projection_H_column_tiled")
           if hasattr(qm, n)}

    def wrap(fn):
        def f(hidden_sb, qkv_w_hbm, qkv_out_sb, cfg, i_block_idx, sbm, *a, **k):
            return fn(hidden_sb, qkv_w_hbm, qkv_out_sb, cfg, i_block_idx, _Sbm(sbm), *a, **k)
        return f

    nisa0 = qm.nisa
    qm.nisa = _Nisa(nisa0)
    for n, fn in fns.items():
        setattr(qm, n, wrap(fn))
    try:
        yield
    finally:
        qm.nisa = nisa0
        for n, fn in fns.items():
            setattr(qm, n, fn)
    print(f"KMM attention QKV weights early: {state['used']} weight tile(s) from the preload", file=sys.stderr,
          flush=True)


def wout_early_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_WOUT_EARLY=1: the output-projection weights load into their own SBUF at the kernel's start.

    Why: in the 1-stream profile (plugin e77fda0) the O-projection weight load (1 MB a core) waits on the QKV matmuls
    (it reuses their SBUF), starts once they end and holds all 16 DMA rings for ~3.5 us; the kernel's core barrier
    right after QKV signals the other core through those rings, so attention starts ~4 us late (QKV done 38.1 us,
    attention 42.7 us into the layer)."""
    import os

    return os.environ.get("QWEN3_VL_MOE_ATTN_WOUT_EARLY", "0") == "1"


@contextlib.contextmanager
def _wout_early(W_out, d):
    """While attention_block_tkg traces: W_out's shard of this core [d, heads, H / nc] is loaded here, first in program
    order, and output_projection_tkg's weight tiles are views of it (its own loads of those tiles are skipped)."""
    import importlib

    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    op = importlib.import_module("nkilib.core.output_projection.output_projection_tkg")
    _, nc, s = get_verified_program_sharding_info("attn_wout", (0, 1))
    nd, H = W_out.shape
    n, hs = nd // d, H // nc
    pre = nl.ndarray((d, n, hs), dtype=W_out.dtype, buffer=nl.sbuf)
    src = W_out.reshape((n, d, nc, hs)).select(dim=2, index=s)
    for h in range(n):
        nisa.dma_copy(dst=pre.select(dim=1, index=h), src=src.select(dim=0, index=h), dge_mode=nisa.dge_mode.hwdge,
                      engine=nisa.engine.sync if h % 2 == 0 else nisa.engine.scalar)
    mine = {}  # id(view) -> its h offset

    class _Sbm:
        def __init__(self, sbm):
            self._sbm, self._k = sbm, 0

        def __getattr__(self, name):
            return getattr(self._sbm, name)

        def alloc_stack(self, shape, dtype=None, buffer=None, *args, **kwargs):
            shape = tuple(shape)
            pair = len(shape) == 3 and shape[1] == 2
            if buffer == nl.sbuf and dtype == W_out.dtype and shape[0] == d and (len(shape) == 2 or pair):
                mh = shape[-1]
                per = n // 2 if pair else n
                blk, head = divmod(self._k, per)
                off = blk * mh
                if off + mh <= hs:
                    self._k += 1
                    v = (pre.slice(dim=1, start=2 * head, end=2 * head + 2) if pair
                         else pre.select(dim=1, index=head)).slice(dim=len(shape) - 1, start=off, end=off + mh)
                    mine[id(v)] = off
                    return v
            return self._sbm.alloc_stack(shape, dtype, buffer, *args, **kwargs)

    impl, load = op._output_projection_tkg_impl, op._load_weight_h_block

    def impl2(*args, **kwargs):
        kwargs["sbm"] = _Sbm(kwargs["sbm"])
        return impl(*args, **kwargs)

    def load2(w_sbuf_slot, w_shard_hbm, h_block_size, h_block_offset, cfg):
        if all(mine.get(id(w)) == h_block_offset for w in w_sbuf_slot):
            return None
        return load(w_sbuf_slot, w_shard_hbm, h_block_size, h_block_offset, cfg)

    op._output_projection_tkg_impl, op._load_weight_h_block = impl2, load2
    try:
        yield
    finally:
        op._output_projection_tkg_impl, op._load_weight_h_block = impl, load
    print(f"KMM attention W_out early: {len(mine)} weight tile(s) from the preload", file=sys.stderr, flush=True)


def residual_enabled() -> bool:
    """QWEN3_VL_MOE_ATTN_RESID=1: the decode attention kernel takes the residual stream and the previous layer's
    all-reduced MLP output and adds them itself (Vector, the bf16 round of the graph's add), feeding the sum to the
    QKV projection from SBUF and storing it for the layer's next residual add, so the graph has no add (a DMA and a
    core barrier) between the MLP all-reduce and this kernel."""
    import os

    return os.environ.get("QWEN3_VL_MOE_ATTN_RESID", "0") == "1"


def _residual_in_sbuf(X, H):
    """X, H [B, 1, Hd] @ HBM -> (X + H as the QKV kernel's SBUF input [128, B, Hd / 128], the sum [B, Hd] @ HBM).
    The SBUF layout is the QKV kernel's own LNC load: [p, b, s * h2 + j] = X[b, s * Hd / 2 + p * h2 + j]."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    B, _, Hd = X.shape
    P = nl.tile_size.pmax
    _, nc, s = get_verified_program_sharding_info("attn_resid", (0, 1))
    h2 = Hd // P // nc
    view = lambda t: t.reshape((B, nc, P, h2)).permute((2, 0, 1, 3))  # noqa: E731
    xa = nl.ndarray((P, B, nc, h2), dtype=X.dtype, buffer=nl.sbuf)
    ha = nl.ndarray((P, B, nc, h2), dtype=H.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xa, src=view(X), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    nisa.dma_copy(dst=ha, src=view(H), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    xsb = nl.ndarray((P, B, nc * h2), dtype=X.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xsb.reshape((P, B, nc, h2)), data1=xa, data2=ha, op=nl.add)
    xs = nl.ndarray((B, Hd), dtype=X.dtype, buffer=nl.shared_hbm)
    mine = xs.reshape((B, nc, P, h2)).select(dim=1, index=s).permute((1, 0, 2))
    nisa.dma_copy(dst=mine, src=xsb[:, :, s * h2:(s + 1) * h2], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    return xsb, xs


def _attention_block_tkg_call(X, W_qkv, bias_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table, K_cache,
                              V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len, softmax_scale,
                              W_out, rms_gamma, rms_eps, qk_norm):
    return attention_block_tkg(
        X=X,
        X_hidden_dim_actual=None,
        rmsnorm_X_enabled=rms_gamma is not None,
        rmsnorm_X_eps=rms_eps,
        rmsnorm_X_gamma=rms_gamma,
        W_qkv=W_qkv,
        bias_qkv=bias_qkv,
        quantization_type_qkv=QuantizationType.NONE,
        weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=qk_norm,
        rmsnorm_QK_pre_rope_eps=norm_eps if qk_norm else 0.0,
        rmsnorm_QK_pre_rope_W_Q=q_norm,
        rmsnorm_QK_pre_rope_W_K=k_norm,
        cos=cos,
        sin=sin,
        rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False,
        rmsnorm_QK_post_rope_eps=0.0,
        rmsnorm_QK_post_rope_W_Q=None,
        rmsnorm_QK_post_rope_W_K=None,
        K_cache_transposed=False,
        active_blocks_table=active_blocks_table,
        K_cache=K_cache,
        V_cache=V_cache,
        attention_mask=attention_mask,
        sink=None,
        update_cache=True,
        kv_cache_update_idx=kv_cache_update_idx,
        W_out=W_out,
        bias_out=None,
        quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None,
        input_dequant_scale_out=None,
        transposed_out=False,
        out_in_sb=False,
        softmax_scale=softmax_scale,
        pos_ids=pos_ids,
        max_context_len=max_context_len,
    )


_KW = ("w_qkv", "bias_qkv", "q_norm", "k_norm", "norm_eps", "cos", "sin", "k_cache", "v_cache", "inputs",
       "softmax_scale", "w_out", "rms_gamma", "rms_eps")


def attention_decode_paged(x: Tensor, *, w_qkv: Tensor, bias_qkv: Tensor | None, q_norm: Tensor | None,
                           k_norm: Tensor | None, norm_eps: float, cos: Tensor, sin: Tensor, k_cache: Tensor,
                           v_cache: Tensor, inputs: PagedDecodeInputs, softmax_scale: float, w_out: Tensor,
                           rms_gamma: Tensor | None = None, rms_eps: float | None = None,
                           resid: Tensor | None = None, w_qkv_b: Tensor | None = None, w_out_b: Tensor | None = None):
    """One decode attention layer of x [B, 1, H] (already normed): returns [B, H], this rank's partial of the output
    projection. ``w_qkv`` [H, (q + 2 kv) * d] packs Q, K and V on its output dim, ``bias_qkv`` [1, (q + 2 kv) * d],
    ``q_norm``/``k_norm`` [1, d] the per-head RMSNorm gammas (None for a model without QK norm), cos/sin [d / 2, B, 1]
    the contiguous-halves RoPE tables (a partial RoPE pads its tail with cos 1 and sin 0), ``w_out`` [q * d, H]. The
    caches are written in place. With ``resid`` [B, H] (residual_enabled, with rms_gamma): the layer's input is
    x + resid, and this returns (partial, x + resid [B, H])."""
    args = dict(W_qkv=w_qkv, bias_qkv=bias_qkv, q_norm=q_norm, k_norm=k_norm, norm_eps=norm_eps, cos=cos, sin=sin,
                active_blocks_table=inputs.table, K_cache=k_cache, V_cache=v_cache,
                attention_mask=inputs.active_mask, kv_cache_update_idx=inputs.update_idx, pos_ids=inputs.pos_ids,
                max_context_len=inputs.max_context, softmax_scale=softmax_scale, W_out=w_out)
    if inputs.blk_pre is not None and can_run_kernel(x):
        args.update(blk_pre=inputs.blk_pre)
    if resid is not None and not can_run_kernel(x):
        xs = x + resid.unsqueeze(1)
        return attention_decode_paged(xs, **{k: v for k, v in locals().items() if k in _KW}), xs.squeeze(1)
    if rms_gamma is not None:
        # x is the raw residual stream: the kernel applies the layer's input RMSNorm ([1, H] gamma) first
        if not can_run_kernel(x):
            x = _rms(x, rms_gamma, rms_eps)
        else:
            args.update(rms_gamma=rms_gamma, rms_eps=rms_eps)
    if not can_run_kernel(x):
        return _torch_attention_decode_paged(x, **args)
    if resid is not None:
        out, _, _, xs = wrap_nki(_attention_block_tkg)[get_logical_nc_config()](x, resid=resid.unsqueeze(1), **args)
        return out, xs
    if w_qkv_b is not None:
        # QWEN3_VL_MOE_ATTN_HEADSPLIT: [2, H], one row a core (w_qkv / w_out are core 0's head, the _b ones core 1's)
        args.pop("blk_pre", None)
        out, _, _ = wrap_nki(_attention_block_tkg)[get_logical_nc_config()](x, W_qkv_b=w_qkv_b, W_out_b=w_out_b,
                                                                             **args)
        return out
    out, _, _ = wrap_nki(_attention_block_tkg)[get_logical_nc_config()](x, **args)
    return out


def _rms(x: Tensor, gamma: Tensor, eps: float) -> Tensor:
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * gamma.float().reshape(-1)).to(x.dtype)


def _torch_attention_decode_paged(x, *, W_qkv, bias_qkv, q_norm, k_norm, norm_eps, cos, sin, active_blocks_table,
                                  K_cache, V_cache, attention_mask, kv_cache_update_idx, pos_ids, max_context_len,
                                  softmax_scale, W_out) -> Tensor:
    """The kernel's result by plain attention over every block the table lists, keys masked by position. Static shapes
    and no ``.item()``, so it traces."""
    del attention_mask, max_context_len  # the reference masks by position over every listed block
    rows = x.shape[0]
    pages, kv_heads, page, d = K_cache.shape
    q_heads = W_out.shape[0] // d
    group = q_heads // kv_heads
    qkv = x.reshape(rows, -1) @ W_qkv
    if bias_qkv is not None:
        qkv = qkv + bias_qkv.reshape(-1)
    q = qkv[:, :q_heads * d].view(rows, q_heads, d)
    k = qkv[:, q_heads * d:(q_heads + kv_heads) * d].view(rows, kv_heads, d)
    v = qkv[:, (q_heads + kv_heads) * d:].view(rows, kv_heads, d)
    if q_norm is not None:
        q, k = _rms(q, q_norm, norm_eps), _rms(k, k_norm, norm_eps)
    c = cos.permute(1, 2, 0).reshape(rows, 1, d // 2).repeat(1, 1, 2).to(x.dtype)
    s = sin.permute(1, 2, 0).reshape(rows, 1, d // 2).repeat(1, 1, 2).to(x.dtype)

    def rope(t):
        return t * c + torch.cat((-t[..., d // 2:], t[..., :d // 2]), dim=-1) * s

    q, k = rope(q), rope(k)
    table = active_blocks_table.long()                                         # [B, kv, blocks]
    blocks = table.shape[-1]
    keys = K_cache.reshape(pages * kv_heads, page, d)[table.clamp(min=0)]      # [B, kv, blocks, page, d]
    values = V_cache.reshape(pages * kv_heads, page, d)[table.clamp(min=0)]
    keys = keys.reshape(rows, kv_heads, blocks * page, d).to(x.dtype)
    values = values.reshape(rows, kv_heads, blocks * page, d).to(x.dtype)
    key_pos = torch.arange(blocks * page, device=x.device)
    visible = (table.repeat_interleave(page, dim=-1) >= 0) & (key_pos[None, None, :] < pos_ids.reshape(rows, 1, 1))
    keys = torch.cat([keys, k.unsqueeze(2)], dim=2)                            # the row's own token last
    values = torch.cat([values, v.unsqueeze(2)], dim=2)
    visible = torch.cat([visible, torch.ones(rows, kv_heads, 1, dtype=torch.bool, device=x.device)], dim=-1)
    q = q.view(rows, kv_heads, group, d)
    scores = torch.einsum("bhgd,bhsd->bhgs", q.float(), keys.float()) * softmax_scale
    scores = scores.masked_fill(~visible[:, :, None, :], float("-inf"))
    out = torch.einsum("bhgs,bhsd->bhgd", torch.softmax(scores, dim=-1), values.float()).to(x.dtype)
    index = kv_cache_update_idx.reshape(-1).long()
    K_cache.view(-1, d).index_copy_(0, index, k.reshape(-1, d).to(K_cache.dtype))
    V_cache.view(-1, d).index_copy_(0, index, v.reshape(-1, d).to(V_cache.dtype))
    return out.reshape(rows, q_heads * d) @ W_out
