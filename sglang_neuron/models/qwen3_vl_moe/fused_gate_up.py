"""One fused lhs/rhs-swap gate+up projection for one selected expert at T = 1 (selective decode).

nkilib's swap path runs gate and up as two projections: per 128-row H tile one weight load and one
LDWEIGHTS+MATMUL for gate [128 H, I] and another for up. When 2I <= 128 (TP16 here: I = 48 a rank) both fit in one
stationary tile. The expert's weights are stored [H, 2, I], so for one H row gate and up are adjacent: one DMA loads
the whole H shard as [128, H1_shard, 2I], one matmul per H tile accumulates [2I, T] in PSUM (rows 0:I gate,
I:2I up). Gate and up then sit on different partitions; a PE transpose to [T, 2I] puts them side by side in the free
dim, the two LNC shards exchange one [T, 2I] partial sum, silu(gate) * up runs on [T, I], and a second transpose
writes [I, T] where the unchanged swap-mode down projection reads it."""

import os
import sys

import nki.isa as nisa
import nki.language as nl
from nkilib.core.moe.moe_tkg.mlp_tkg_constants import MLPTKGConstants
from nkilib.core.moe.moe_tkg.mlp_tkg_gate_up_projection import _clamp_lower_upper_limit
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_nl_act_fn_from_type

DOWN_LOAD_SCALAR_ENV = "QWEN3_VL_MOE_DOWN_LOAD_SCALAR"
# QWEN3_VL_MOE_LOAD_SPREAD=1 (batched experts): every third expert's gate/up and down loads go out as software-DGE DMAs
# on GpSimd, a third issue queue next to Sync (gate/up) and Scalar (down). Each dynamic-index load costs ~0.6 us of
# serial issue (index register load, address math, trigger); 16 a token on two queues was ~9 us at TP16.
LOAD_SPREAD_ENV = "QWEN3_VL_MOE_LOAD_SPREAD"


def fused_gate_up_load(gate_up_w, dims, sbm, name="fgu_w", dma_kw=None):
    """One hwdge load of this shard's H rows of one expert's [H, 2, I] gate/up into SBUF [H0, H1_shard, 2, I].
    dma_kw: overrides for the dma_copy (e.g. a software-DGE load on GpSimd)."""
    H0, I, H1s = dims.H0, dims.I, dims.H1_shard
    h_offset = dims.H1_offset * H0
    w_view = gate_up_w.slice(dim=0, start=h_offset, end=h_offset + dims.H_per_shard).reshape_dim(
        dim=0, shape=(H0, H1s)
    )
    w_sb = sbm.alloc_stack((H0, H1s, 2, I), dtype=gate_up_w.dtype, name=name, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w_view, **(dma_kw or {"dge_mode": nisa.dge_mode.hwdge}))
    return w_sb


def noswap_down_load(down_w, I, dims, sbm, name="fdn_w"):
    """One hwdge load of this shard's H columns of one expert's down rows [I, H] into SBUF [I, H_per_shard]."""
    Hs = dims.H_per_shard
    off = dims.H1_offset * dims.H0
    w_sb = sbm.alloc_stack((I, Hs), dtype=down_w.dtype, name=name, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=down_w.slice(dim=1, start=off, end=off + Hs), dge_mode=nisa.dge_mode.hwdge)
    return w_sb


def fused_gate_up_swap(hidden, output, gate_up_w, params, dims, sbm, affinity=None, w_sb=None):
    """hidden [H0, T, H1_shard] (pre-sharded); output [I0, nI, T]; gate_up_w [H, 2, I] in HBM for one expert.
    affinity: optional [>=I, 1] SBUF view of this expert's routing weight, multiplied into the output (fp32, before the
    cast) so the down projection can sum experts in PSUM."""
    H0, T, I, H1s = dims.H0, dims.T, dims.I, dims.H1_shard
    kernel_assert(2 * I <= dims._pmax, f"fused gate/up needs 2I <= {dims._pmax}, got I = {I}")
    kernel_assert(T == 1, "fused gate/up is written for T = 1")
    kernel_assert(not params.skip_gate_proj, "fused gate/up needs a gate projection")
    kernel_assert(not params.quant_params.is_quant(), "fused gate/up is bf16 only")
    kernel_assert(params.bias_params.gate_proj_bias_tensor is None, "fused gate/up has no bias support")
    kernel_assert(H0 * H1s == dims.H_per_shard, "fused gate/up expects H_per_shard = H0 * H1_shard")
    prefix = sbm.get_name_prefix()
    auto = sbm.is_auto_alloc()

    # One weight load (or the caller's prefetched tile): this shard's H rows of [H, 2, I] → [H0, H1_shard, 2, I]
    if w_sb is None:
        w_sb = fused_gate_up_load(gate_up_w, dims, sbm)
    w_flat = w_sb.flatten_dims(2, 3)  # [H0, H1_shard, 2I]

    gu_sb = sbm.alloc_stack((2 * I, T), dtype=nl.float32, name="fgu_sb", buffer=nl.sbuf, align=4)
    gu_t = sbm.alloc_stack((T, 2 * I), dtype=nl.float32, name="fgu_t", buffer=nl.sbuf, align=4)
    gu_recv = None
    if dims.num_shards > 1:
        gu_recv = sbm.alloc_stack((T, 2 * I), dtype=nl.float32, name="fgu_recv", buffer=nl.sbuf, align=4)
    tiles = MLPTKGConstants.calculate_gate_up_tiles(params, dims, sbm, True)

    def psum(shape, bank, name):
        return nl.ndarray(
            shape,
            dtype=nl.float32,
            buffer=nl.psum,
            name=f"{prefix}{name}",
            address=None if auto else (0, bank * dims._psum_fmax * 4),
        )

    # One LDWEIGHTS+MATMUL per 128-row H tile: [128 H, 2I] stationary, [128 H, T] moving → [2I, T].
    gu_ps = psum((dims._pmax, dims._psum_fmax), 0, "fgu_psum")
    h1_dim = dims.hidden_layout.get_h1_dim()
    for h1 in range(H1s):
        nisa.nc_matmul(gu_ps[0 : 2 * I, 0:T], w_flat.select(dim=1, index=h1), hidden.select(dim=h1_dim, index=h1))
    nisa.tensor_copy(dst=gu_sb, src=gu_ps[0 : 2 * I, 0:T])

    # [2I, T] → [T, 2I]: gate and up side by side on the same partitions.
    tp1 = psum((T, 2 * I), 1, "fgu_tp1")
    nisa.nc_transpose(dst=tp1, data=gu_sb)
    nisa.tensor_copy(dst=gu_t, src=tp1)

    if dims.num_shards > 1:
        nisa.sendrecv(
            src=gu_t,
            dst=gu_recv,
            send_to_rank=(1 - dims.shard_id),
            recv_from_rank=(1 - dims.shard_id),
            pipe_id=0,
        )
        nisa.tensor_tensor(dst=gu_t, data1=gu_t, data2=gu_recv, op=nl.add)

    gate_v = gu_t.slice(dim=1, start=0, end=I)
    up_v = gu_t.slice(dim=1, start=I, end=2 * I)
    _clamp_lower_upper_limit(gate_v, params.gate_clamp_lower_limit, params.gate_clamp_upper_limit)
    nisa.activation(dst=gate_v, op=get_nl_act_fn_from_type(params.activation_fn), data=gate_v, scale=1.0)
    _clamp_lower_upper_limit(up_v, params.up_clamp_lower_limit, params.up_clamp_upper_limit)
    nisa.tensor_tensor(dst=up_v, data1=gate_v, data2=up_v, op=nl.multiply)

    # [T, I] → [I, T] into the layout the swap-mode down projection reads.
    tp2 = psum((I, T), 2, "fgu_tp2")
    nisa.nc_transpose(dst=tp2, data=up_v)
    out_v = output.slice(dim=0, start=0, end=I).select(dim=1, index=0)
    if affinity is None:
        nisa.tensor_copy(dst=out_v, src=tp2)
    else:
        nisa.tensor_scalar(dst=out_v, data=tp2, op0=nl.multiply, operand0=affinity.slice(dim=0, start=0, end=I))
    return tiles


def down_psum_banks(dims, sbm, name):
    """The [1, H_per_shard] fp32 PSUM accumulator for one token's down projection (summed over its K experts)."""
    n = dims._psum_fmax
    banks = []
    for c in range((dims.H_per_shard + n - 1) // n):
        banks.append(
            nl.ndarray(
                (dims._pmax, n),
                dtype=nl.float32,
                buffer=nl.psum,
                name=f"{name}_{c}",
                address=None if sbm.is_auto_alloc() else (0, (4 + c) * n * 4),
            )
        )
    return banks


def noswap_down_accumulate(act, down_w, acc, dims, sbm, w_sb=None):
    """Down projection of one expert with the activation as the stationary operand.

    act [I, 1] (SBUF, affinity already applied) is stationary; this shard's down weight rows [I, H_per_shard] are
    moving, 512 H columns per matmul, so H_per_shard / 512 matmuls an expert instead of H_per_shard / 128. All K experts
    accumulate into the same [1, H_per_shard] PSUM (acc), so the per-expert scale-and-add on [H0, H1_shard] goes too.
    The weight rows are contiguous along H: one hardware-DGE load (the expert index is only known at run time)."""
    I = act.shape[0]
    Hs, n = dims.H_per_shard, dims._psum_fmax
    if w_sb is None:
        w_sb = noswap_down_load(down_w, I, dims, sbm)
    for c in range(len(acc)):
        size = min(n, Hs - c * n)
        nisa.nc_matmul(acc[c][0:1, 0:size], act, w_sb.slice(dim=1, start=c * n, end=c * n + size))


def noswap_down_store(acc, out_view, dims, sbm):
    """[1, H_per_shard] (h = h0 * H1_shard + h1) → out_view [H0, H1_shard]: copy to SBUF, then one PE transpose per
    h1 (a stride-H1_shard row of 128 values → one column) into one PSUM tile, then one copy."""
    H0, H1s, Hs, n = dims.H0, dims.H1_shard, dims.H_per_shard, dims._psum_fmax
    kernel_assert(H0 * H1s == Hs, "noswap down expects H_per_shard = H0 * H1_shard")
    stage = sbm.alloc_stack((1, Hs), dtype=nl.float32, name="fdn_stage", buffer=nl.sbuf, align=4)
    for c in range(len(acc)):
        size = min(n, Hs - c * n)
        nisa.tensor_copy(dst=stage.slice(dim=1, start=c * n, end=c * n + size), src=acc[c][0:1, 0:size])
    tp = nl.ndarray(
        (H0, H1s),
        dtype=nl.float32,
        buffer=nl.psum,
        name=f"{sbm.get_name_prefix()}fdn_tp",
        address=None if sbm.is_auto_alloc() else (0, 6 * n * 4),
    )
    stage_v = stage.reshape_dim(dim=1, shape=(H0, H1s))
    for h1 in range(H1s):
        nisa.nc_transpose(dst=tp.slice(dim=1, start=h1, end=h1 + 1), data=stage_v.select(dim=2, index=h1))
    nisa.tensor_copy(dst=out_view, src=tp)


def batched_experts_t1(hidden, expert_idx, token_idx, gate_up_all, down_all, affinity, acc, params, dims, sbm):
    """All K routed experts of one token at once (T = 1, 2I <= 128, K even), summed into acc [1, H_per_shard] PSUM.

    The per-expert path is a serial chain per expert (gate/up matmuls, PSUM copy, transpose, copy, LNC exchange,
    silu * up, transpose, scale, down) that leaves every engine waiting on the previous one. Here each step runs once
    for all K experts:
    - gate/up: the token's H tile is stationary (one LDWEIGHTS per H tile, reused by K matmuls), each expert's
      [128 H, 2I] weights are moving, so the result lands as [1, K * 2I] (gate and up already side by side)
    - one LNC exchange of [1, K * 2I], one silu, one multiply, one affinity scale over [1, K, I]
    - down: two experts stacked on the contraction partitions (rows 0:I expert 2j, I:2I expert 2j+1), so one
      [2I, 1] stationary and two 512-column matmuls a pair, K/2 pairs accumulated in PSUM."""
    H0, I, H1s, K, Hs, n = dims.H0, dims.I, dims.H1_shard, dims.K, dims.H_per_shard, dims._psum_fmax
    kernel_assert(2 * I <= dims._pmax, f"batched experts needs 2I <= {dims._pmax}, got I = {I}")
    kernel_assert(K % 2 == 0, f"batched experts stacks expert pairs, got K = {K}")
    kernel_assert(not params.quant_params.is_quant(), "batched experts is bf16 only")
    kernel_assert(params.bias_params.gate_proj_bias_tensor is None, "batched experts has no bias support")
    prefix = sbm.get_name_prefix()
    auto = sbm.is_auto_alloc()
    P = K // 2
    W = 2 * I

    def psum(shape, bank, name):
        return nl.ndarray(
            shape, dtype=nl.float32, buffer=nl.psum, name=f"{prefix}{name}",
            address=None if auto else (0, bank * n * 4),
        )

    # every load in flight before any compute. QWEN3_VL_MOE_DOWN_LOAD_SCALAR=1: the down loads go out on the Scalar
    # engine's hardware DGE queue, so they run alongside the gate/up loads on the Sync queue instead of behind them
    dn_kw = {"engine": nisa.engine.scalar} if os.environ.get(DOWN_LOAD_SCALAR_ENV, "0") == "1" else {}
    spread = os.environ.get(LOAD_SPREAD_ENV, "0") == "1"
    sw_kw = {"dge_mode": nisa.dge_mode.swdge}  # software DGE runs on GpSimd; engine= is hwdge-only
    on_sw = [k for k in range(K) if spread and k % 3 == 2]
    print(f"KMM batched trace: down_load_scalar={int(bool(dn_kw))} load_spread={int(spread)} gpsimd experts={on_sw}",
          file=sys.stderr, flush=True)
    gu_w, dn_w = [], []
    for j in range(P):
        dn_w.append(sbm.alloc_stack((W, Hs), dtype=down_all.dtype, name=f"bx_dn_{j}", buffer=nl.sbuf))
    off = dims.H1_offset * H0
    for k in range(K):
        off_k = expert_idx.ap(pattern=[[K, 1], [1, 1]], offset=token_idx * K + k)
        sw = k in on_sw
        gu_w.append(fused_gate_up_load(gate_up_all.select(dim=0, index=off_k), dims, sbm, name=f"bx_gu_{k}",
                                       dma_kw=sw_kw if sw else None))
        r = (k % 2) * I
        nisa.dma_copy(
            dst=dn_w[k // 2].slice(dim=0, start=r, end=r + I),
            src=down_all.select(dim=0, index=off_k).slice(dim=1, start=off, end=off + Hs),
            **(sw_kw if sw else dict(dge_mode=nisa.dge_mode.hwdge, **dn_kw)),
        )

    # gate/up: [1, K * 2I] over PSUM banks 0.. (per_bank experts a bank)
    per_bank = n // W
    nb = (K + per_bank - 1) // per_bank
    gu_ps = [psum((dims._pmax, n), b, f"bx_gu_ps{b}") for b in range(nb)]
    h1_dim = dims.hidden_layout.get_h1_dim()
    for h1 in range(H1s):
        x = hidden.select(dim=h1_dim, index=h1)  # [H0, 1]
        for k in range(K):
            b, c = k // per_bank, (k % per_bank) * W
            nisa.nc_matmul(
                gu_ps[b][0:1, c : c + W], x, gu_w[k].flatten_dims(2, 3).select(dim=1, index=h1), accumulate=(h1 > 0)
            )
    gu = sbm.alloc_stack((1, K * W), dtype=nl.float32, name="bx_gu", buffer=nl.sbuf, align=4)
    for b in range(nb):
        k0, k1 = b * per_bank, min(K, (b + 1) * per_bank)
        nisa.tensor_copy(dst=gu[0:1, k0 * W : k1 * W], src=gu_ps[b][0:1, 0 : (k1 - k0) * W])

    if dims.num_shards > 1:
        recv = sbm.alloc_stack((1, K * W), dtype=nl.float32, name="bx_recv", buffer=nl.sbuf, align=4)
        nisa.sendrecv(
            src=gu, dst=recv, send_to_rank=(1 - dims.shard_id), recv_from_rank=(1 - dims.shard_id), pipe_id=0
        )
        nisa.tensor_tensor(dst=gu, data1=gu, data2=recv, op=nl.add)

    g4 = gu.reshape_dim(dim=1, shape=(K, 2, I))
    gate_v, up_v = g4.select(dim=2, index=0), g4.select(dim=2, index=1)  # [1, K, I]
    _clamp_lower_upper_limit(gate_v, params.gate_clamp_lower_limit, params.gate_clamp_upper_limit)
    nisa.activation(dst=gate_v, op=get_nl_act_fn_from_type(params.activation_fn), data=gate_v, scale=1.0)
    _clamp_lower_upper_limit(up_v, params.up_clamp_lower_limit, params.up_clamp_upper_limit)
    act = sbm.alloc_stack((1, K * I), dtype=nl.float32, name="bx_act", buffer=nl.sbuf, align=4)
    act3 = act.reshape_dim(dim=1, shape=(K, I))
    nisa.tensor_tensor(dst=act3, data1=gate_v, data2=up_v, op=nl.multiply)
    # routing weight: row 0 of the [pmax, K] affinity tile, broadcast over I (stride 0)
    aff_b = affinity.ap(pattern=[[K, 1], [1, K], [0, I]], offset=0)
    nisa.tensor_tensor(dst=act3, data1=act3, data2=aff_b, op=nl.multiply)

    # [1, 2I] per expert pair → [2I, 1]: column j of one PSUM tile, then one cast to bf16
    tp = psum((W, P), 2, "bx_tp")
    for j in range(P):
        nisa.nc_transpose(dst=tp.slice(dim=1, start=j, end=j + 1), data=act[0:1, j * W : (j + 1) * W])
    act_t = sbm.alloc_stack((W, P), dtype=down_all.dtype, name="bx_act_t", buffer=nl.sbuf)
    nisa.tensor_copy(dst=act_t, src=tp)

    for j in range(P):
        for c in range(len(acc)):
            size = min(n, Hs - c * n)
            nisa.nc_matmul(
                acc[c][0:1, 0:size], act_t[0:W, j : j + 1], dn_w[j].slice(dim=1, start=c * n, end=c * n + size),
                accumulate=(j > 0),
            )
