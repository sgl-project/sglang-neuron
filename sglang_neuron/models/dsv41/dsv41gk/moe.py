"""DeepSeek-V4.1 decode MoE layer for the one-node GK (Trn2 LNC2, 64 ranks, EP64), ported from Hy4's
``glm53_moe_decode_layer_dp_tp_ep_fp8_giga_internal_kernel`` (hy4gk .../trn2/moe/layer.py, production config:
row-FP8 W8A8 experts, FP8 dispatch, expert software pipeline, split MoE head, weight prefetch).

Calling contract (as Hy4's): ``x_shard`` = this rank's lane-owned shared-HBM rows ``[T_shard, H]`` bf16 (program p
owns columns ``[p H/2, (p+1) H/2)``); returns the lane-owned shared-HBM MLP delta ``[T_shard, H]`` bf16 (the
ffn_norm RMSNorm with ``gamma`` is applied inside). Shapes come from the weights (H, E, top_k, I, I_sh).

Per layer, per rank:
  1. split MoE head: both programs RMSNorm the rows (eps = rms_norm_eps), each contracts its column half of H against
     its half of the router weights (bf16 x bf16 -> fp32 PSUM); the partial logits are exchanged (sendrecv), PNC0 adds
     them and runs the V4.1 router: ``scores = sqrt(softplus(logits))`` (``sqrtsoftplus``, gate_temp 1),
     selection = top_k of ``scores + bias`` (noaux), weights = selected scores / (sum + 1e-20) * route_scale.
     Each program quantizes its own H half of the normed rows to FP8 (one scale a row and lane) into the packed
     dispatch row ``[fp8 row | 2 fp32 scales | E bf16 affinities]``.
  2. EP dispatch: one AllGather of the packed rows over the 64 ranks (T_ep = 64 T_shard rows).
  3. routed experts (this rank's E/64 local experts, all T_ep rows, dense affinities: unselected rows weigh 0),
     moe_tkg all-expert row-FP8 W8A8 gate/up + bf16 x FP8 down, SwiGLU clamp ``gate <= limit, |up| <= limit``,
     affinity applied after the down projection (POST_SCALE; linear, so equal to the reference's pre-down weight).
  4. shared expert: this rank's TP slice (``tp_size`` ranks a slice) over all gathered rows, masked to its TP group's
     rows, the same clamp, added into the routed partial in SBUF, so it rides the EP ReduceScatter (no TP collective).
  5. EP ReduceScatter back to the token-owning rank; each program publishes its own column half.

Callers must call ``trace_names.reset_trace_names()`` at the top of the outermost ``nki.jit`` entry (as the Hy4 GK
does): the two LNC programs are traced separately and their shared-HBM tensors (named with ``unique_name``) are
matched by name; without the reset, PNC1's writes land in a different tensor than PNC0 reads (lane 1 lost).

V4.1 differences from Hy4: sqrt(softplus) instead of sigmoid scores; the shared expert is clamped too; shapes
H 5120, E 384, top_k 6, I 2304 (6 experts a rank); the shared expert's 2304 is split TP64 (36 columns a rank,
zero-padded in the store, see store_moe.py) instead of TP8.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from dsv41gk.expert_mlp import expert_rows_lnc2
from dsv41gk.nk import mlp_tkg_gate_up_projection as _gate_up_proj
from dsv41gk.nk import w8a8_quant as _w8a8_mod
from dsv41gk.nk import DeepseekV3RouterShape
from dsv41gk.nk import (
    _add_selection_bias,
    _select_top_experts,
)
from dsv41gk.nk import (
    load_gamma_broadcast,
    rmsnorm_inplace,
    transpose_into_k_tiles,
)
from dsv41gk.nk import kernel_assert
from dsv41gk.nk import unique_name

import os as _os
from dsv41gk.nk import mlp_tkg_down_projection as _down_mod

_ERROR_PREFIX = "[DSv4.1 MoE Decode Layer]"


def _clamp_fused(tensor, lower_limit, upper_limit):
    """perf: the SwiGLU clamp as ONE tensor_scalar (min then max in the same instruction: identical values to the
    two-instruction projection_utils._clamp_lower_upper_limit)."""
    if upper_limit is not None and lower_limit is not None:
        nisa.tensor_scalar(data=tensor, dst=tensor, op0=nl.minimum, operand0=upper_limit, op1=nl.maximum,
                           operand1=lower_limit)
    elif upper_limit is not None and _SKIP_ON:  # + a finite floor: identity on finite values, -inf/NaN -> finite
        nisa.tensor_scalar(data=tensor, dst=tensor, op0=nl.minimum, operand0=upper_limit, op1=nl.maximum,
                           operand1=-3.0e38)
    elif upper_limit is not None:
        nisa.tensor_scalar(data=tensor, dst=tensor, op0=nl.minimum, operand0=upper_limit)
    elif lower_limit is not None:
        nisa.tensor_scalar(data=tensor, dst=tensor, op0=nl.maximum, operand0=lower_limit)


_gate_up_proj._clamp_lower_upper_limit = _clamp_fused


class _WeightDmaProxy:
    """perf: stands in for ``nki.isa`` inside a moe_tkg projection module, sending its FP8 weight-tile loads
    (HBM -> SBUF) to another DMA queue (data movement only: bit-identical)."""

    def __init__(self, mode, scale_bcast=False, skip=False):
        self._mode, self._bcast, self._skip = mode, scale_bcast, skip

    def __getattr__(self, name):
        return getattr(nisa, name)

    def dma_copy(self, dst, src, **kw):
        if (self._bcast and dst.buffer == nl.sbuf and src.buffer != nl.sbuf and dst.dtype == nl.float32
                and len(dst.shape) == 2 and dst.shape[0] == _P_MAX and dst.shape[1] >= 1024):
            # a row-quant weight scale [T, N] broadcast over the 128 token partitions: load the one row into the 4
            # quadrant-leading partitions, then a Vector quadrant shuffle copies it to the others (1/32 of the DMA
            # bytes; exact copies)
            for q in range(4):
                nisa.dma_copy(dst=dst[32 * q:32 * q + 1, :], src=src[0:1, :], **kw)
            nisa.nc_stream_shuffle(dst=dst, src=dst, shuffle_mask=[0] * 32)
            return None
        regs = _SKIP["regs"]
        if (self._skip and regs is not None and _SKIP["cur"] is not None and dst.buffer == nl.sbuf
                and src.buffer != nl.sbuf and "float8" in str(dst.dtype) and dst.shape[0] == _P_MAX):
            # perf: the weight tile of an unrouted expert loads only partition 0 (its matmul output is then
            # garbage, made finite by the SwiGLU clamps and zeroed by its 0 affinities: bit-identical result)
            r = regs[_SKIP["cur"]]
            ps_, pd_ = src.get_pattern(), dst.get_pattern()
            ps_[0][1] = r
            pd_[0][1] = r
            kw["dge_mode"] = nisa.dge_mode.swdge
            kw.pop("engine", None)
            return nisa.dma_copy(dst=dst.ap(pattern=pd_), src=src.ap(pattern=ps_), **kw)
        if dst.buffer == nl.sbuf and src.buffer != nl.sbuf and "float8" in str(dst.dtype):
            if self._mode == "swdge":
                kw["dge_mode"] = nisa.dge_mode.swdge
            elif self._mode == "act":
                kw["dge_mode"] = nisa.dge_mode.hwdge
                kw["engine"] = nisa.engine.scalar
            elif self._mode == "sync_hw":
                kw["dge_mode"] = nisa.dge_mode.hwdge
                kw["engine"] = nisa.engine.sync
        return nisa.dma_copy(dst=dst, src=src, **kw)


# perf: skip the gate/up weight DMA of local experts no gathered row routes to (`DSV41_PERF_SKIP_EXPERTS`)
_SKIP_ON = _os.environ.get("DSV41_PERF_SKIP_EXPERTS", "0") == "1"
_SKIP = {"regs": None, "cur": None}


def _expert_used_regs(affinities_ep, rank_id, E_L, T):
    """One register per local expert: 128 if any of the T gathered rows has a nonzero affinity to it, else 1 (the
    partition count of its gate/up weight-tile DMAs; 0 is not a legal DMA count). Affinities are >= 0 and exactly 0
    for unselected rows, so a column sum > 0 <=> used."""
    E = affinities_ep.shape[1]
    rk = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(src=rank_id[0:1, 0:1], dst=rk)
    off = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=off, data=rk, op0=nl.multiply, operand0=E_L)
    aff = nl.ndarray((T, E_L), dtype=affinities_ep.dtype, buffer=nl.sbuf)
    nisa.dma_copy(src=affinities_ep.ap(pattern=[[E, T], [1, E_L]], offset=0, scalar_offset=off, indirect_dim=1),
                  dst=aff, dge_mode=nisa.dge_mode.swdge)
    ones = nl.ndarray((T, 1), dtype=affinities_ep.dtype, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ps = nl.ndarray((1, E_L), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=ones, moving=aff)
    cf = nl.ndarray((1, E_L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=cf, data=ps, op0=nl.greater, operand0=0.0, op1=nl.multiply, operand1=float(_P_MAX - 1))
    nisa.tensor_scalar(dst=cf, data=cf, op0=nl.add, operand0=1.0)
    ci = nl.ndarray((1, E_L), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ci, src=cf)
    regs = []
    for e in range(E_L):
        r = nisa.register_alloc()
        nisa.register_load(dst=r, src=ci[0:1, e:e + 1])
        regs.append(r)
    return regs


def _on_expert(hook):
    """The per-expert callback of the expert loop: ``hook()`` (perf: background work interleaved into the expert
    pipeline) and the expert whose gate/up weights load next (the weight-DMA skip)."""
    def _cb(e):
        if hook is not None:
            hook()
        _SKIP["cur"] = e
    return _cb


def _with_weight_queues(fn):
    """Run fn() with the routed down / gate-up weight loads on the queues chosen by DSV41_PERF_DOWN_DMA /
    DSV41_PERF_GU_DMA (perf experiments; default: unchanged)."""
    dm, gm = _os.environ.get("DSV41_PERF_DOWN_DMA", ""), _os.environ.get("DSV41_PERF_GU_DMA", "")
    saved = (_down_mod.nisa, _gate_up_proj.nisa)
    bc = _os.environ.get("DSV41_PERF_SCALE_BCAST", "1") == "1"
    if dm or bc:
        _down_mod.nisa = _WeightDmaProxy(dm, bc)
    if gm or bc or _SKIP_ON:
        _gate_up_proj.nisa = _WeightDmaProxy(gm, bc, skip=_SKIP_ON)
    try:
        return fn()
    finally:
        _down_mod.nisa, _gate_up_proj.nisa = saved


_P_MAX = 128
_PE_COLUMN_TILE_32 = 32
_PE_COLUMN_TILE_64 = 64
_LNC_CORES = (0, 1)
# sendrecv pipes (distinct from the GK's other components: Hy4 attention 8, 12-15, 17-20, 24/25 expert pipeline,
# HC delta reloads 10/11, greedy tail 16; the router split exchange 28 as Hy4's)
_INPUT_PUBLICATION_RELAY_PIPE_ID = 7
_ROUTER_SPLIT_PIPE_ID = 28
# first local routed expert's gate/up chunks prefetched ahead of the EP dispatch
_PREFETCH_CHUNKS = 3
# the auto-alloc gate/up weight tile (mlp_tkg_constants.calculate_gate_up_tiles: min_HTile for FP8)
_GATE_UP_HTILE = 1024


# ---- router ------------------------------------------------------------------------------------------------


def _sqrt_softplus(dst: nl.NkiTensor, logits: nl.NkiTensor, T: int, E: int) -> None:
    """``dst = sqrt(softplus(logits))`` fp32 [T, E], softplus in the overflow-free form
    ``max(x, 0) + log(1 + exp(-|x|))`` (exp of a non-positive argument only)."""
    relu = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=relu, data=logits, op0=nl.maximum, operand0=0.0)
    neg_abs = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)  # x - 2 max(x, 0) = -|x|
    nisa.scalar_tensor_tensor(dst=neg_abs, data=relu, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=logits)
    ex = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=ex, op=nl.exp, data=neg_abs)
    nisa.tensor_scalar(dst=ex, data=ex, op0=nl.add, operand0=1.0)
    lg = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=lg, op=nl.log, data=ex)
    nisa.tensor_tensor(dst=lg, data1=lg, data2=relu, op=nl.add)
    nisa.activation(dst=dst, op=nl.sqrt, data=lg)


def _threshold_affinity(scores_sbuf, for_choice_sbuf, routed_scaling_factor: float, shapes) -> nl.NkiTensor:
    """Normalized, scaled affinities of the experts whose ``for_choice`` is at least its top_k-th value
    (without a tie at the top_k-th value that is the max8 / find_index8 selection), fp32 [T, E]."""
    T, E, top_k = shapes.n_tokens, shapes.n_experts, shapes.top_k
    top_vals_sbuf = nl.ndarray((T, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=top_vals_sbuf, src=for_choice_sbuf)
    gathered_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=gathered_sbuf,
        data=for_choice_sbuf,
        op0=nl.greater_equal,
        operand0=top_vals_sbuf[:, top_k - 1 : top_k],
        op1=nl.multiply,
        operand1=scores_sbuf,
    )
    weight_sum_sbuf = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=weight_sum_sbuf, op=nl.add, data=gathered_sbuf, axis=1, keepdims=True)
    nisa.tensor_scalar(dst=weight_sum_sbuf, data=weight_sum_sbuf, op0=nl.add, operand0=1e-20)
    nisa.reciprocal(dst=weight_sum_sbuf, data=weight_sum_sbuf)
    affinity_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=affinity_sbuf,
        data=gathered_sbuf,
        op0=nl.multiply,
        operand0=weight_sum_sbuf,
        op1=nl.multiply,
        operand1=float(routed_scaling_factor),
    )
    return affinity_sbuf


def _route_program0(scores, router_bias, expert_index, T, E, top_k, routed_scaling_factor) -> nl.NkiTensor:
    """noaux top_k routing of fp32 [T, E] scores; writes the [T, top_k] int32 index to ``expert_index`` (HBM) and
    returns the dense [T, E] bf16 affinities in SBUF."""
    shapes = DeepseekV3RouterShape(
        n_tokens=T, hidden=_P_MAX, n_experts=E, n_group=1, topk_group=1, top_k=top_k,
        normed_h_major=False, weight_h_major=True, dtype=nl.bfloat16,
    )
    for_choice = _add_selection_bias(scores, router_bias, shapes)
    affinity = _threshold_affinity(scores, for_choice, routed_scaling_factor, shapes)
    affinity_bf16 = nl.ndarray((T, E), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=affinity_bf16, src=affinity)
    idx = _select_top_experts(for_choice, shapes)
    idx_i32 = nl.ndarray((T, top_k), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_i32, src=idx[:, 0:top_k])
    nisa.dma_copy(dst=expert_index, src=idx_i32)
    return affinity_bf16


def _router_partial_logits(w: nl.NkiTensor, T: int, E: int, n_k: int, x_tiles2d: nl.NkiTensor) -> nl.NkiTensor:
    """[T, E] fp32 partial logits over ``n_k`` k-tiles (x_tiles2d [P, n_k * T], k-tile k in columns [k T, (k+1) T);
    w [P, n_k, E]), band-packed on the PE (T rows use a 32/64-column tile)."""
    if T <= _PE_COLUMN_TILE_32:
        column_tile = _PE_COLUMN_TILE_32
    elif T <= _PE_COLUMN_TILE_64:
        column_tile = _PE_COLUMN_TILE_64
    else:
        column_tile = _P_MAX
    n_bands = _P_MAX // column_tile
    logits_psum = nl.ndarray((_P_MAX, E), dtype=nl.float32, buffer=nl.psum)
    for h_tile in nl.affine_range(n_k):
        band_offset = (h_tile % n_bands) * column_tile
        nisa.nc_matmul(
            dst=logits_psum[nl.ds(band_offset, T), :],
            stationary=x_tiles2d[0:_P_MAX, nl.ds(h_tile * T, T)],
            moving=w.select(dim=1, index=h_tile),
            tile_position=(0, band_offset),
            tile_size=(_P_MAX, column_tile),
            accumulate=(h_tile >= n_bands),
        )
    logits_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=logits_sbuf, src=logits_psum[0:T, :])
    for band in range(1, min(n_k, n_bands)):
        nisa.tensor_tensor(dst=logits_sbuf, data1=logits_sbuf, data2=logits_psum[nl.ds(band * column_tile, T), :],
                           op=nl.add)
    return logits_sbuf


def _quant_lane_to_packed(cols, packed_shared, lane, T, H, W, dtype):
    """One PNC lane's FP8 row quantization for the FP8 dispatch into its columns of ``packed_shared``: fp8 words
    [lane*H/4, (lane+1)*H/4) and the fp32 scale at words [H/2 + 2*lane, H/2 + 2*lane + 2)."""
    Hh = H // 2
    pk = nl.ndarray((T, W), dtype=dtype, buffer=nl.sbuf)
    pk_f8 = pk.view(nl.float8_e4m3)
    pk_f32 = pk.view(nl.float32)
    hi = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    lo = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=hi, op=nl.maximum, data=cols, axis=1)
    nisa.tensor_reduce(dst=lo, op=nl.minimum, data=cols, axis=1)
    amax = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=amax, data=lo, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=hi)
    sc = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sc, data=amax, op0=nl.maximum, operand0=1e-12, op1=nl.multiply,
                       operand1=1.0 / _w8a8_mod.FP8_MAX)
    inv = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=sc)
    nisa.tensor_scalar(dst=pk_f8[0:T, lane * Hh : (lane + 1) * Hh], data=cols, op0=nl.multiply, operand0=inv)
    nisa.tensor_copy(dst=pk_f32[0:T, H // 4 + lane : H // 4 + lane + 1], src=sc)
    w0 = lane * (H // 4)
    nisa.dma_copy(dst=packed_shared[0:T, w0 : w0 + H // 4], src=pk[0:T, w0 : w0 + H // 4])
    s0 = H // 2 + 2 * lane
    nisa.dma_copy(dst=packed_shared[0:T, s0 : s0 + 2], src=pk[0:T, s0 : s0 + 2])


# ---- LNC2 data movement --------------------------------------------------------------------------------------


def _assemble_full_input_lnc2(x_shard: nl.NkiTensor, rows: int, columns: int) -> nl.NkiTensor:
    """The full lane-owned input rows on both PNCs: own half from HBM, the peer's over sendrecv."""
    program_id = nl.program_id(0)
    half = columns // len(_LNC_CORES)
    owned_sb = nl.ndarray((rows, half), dtype=x_shard.dtype, buffer=nl.sbuf)
    peer_sb = nl.ndarray((rows, half), dtype=x_shard.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=owned_sb, src=x_shard[0:rows, program_id * half : (program_id + 1) * half])
    nisa.sendrecv(src=owned_sb, dst=peer_sb, send_to_rank=1 - program_id, recv_from_rank=1 - program_id,
                  pipe_id=_INPUT_PUBLICATION_RELAY_PIPE_ID)
    full_sb = nl.ndarray((_P_MAX, columns), dtype=x_shard.dtype, buffer=nl.sbuf)
    if program_id == 0:
        nisa.tensor_copy(dst=full_sb[0:rows, 0:half], src=owned_sb)
        nisa.tensor_copy(dst=full_sb[0:rows, half:columns], src=peer_sb)
    else:
        nisa.tensor_copy(dst=full_sb[0:rows, half:columns], src=owned_sb)
        nisa.tensor_copy(dst=full_sb[0:rows, 0:half], src=peer_sb)
    return full_sb


def _all_gather_shared_lnc2(src: nl.NkiTensor, dst_rows: int, replica_group: ReplicaGroup, name: str):
    """AllGather rows directly between shared-HBM tensors (both programs issue it), core-barriered."""
    src_rows, columns = src.shape
    kernel_assert(dst_rows == src_rows * len(replica_group._value[0]), f"{_ERROR_PREFIX} {name}: bad gather rows")
    dst = nl.ndarray((dst_rows, columns), dtype=src.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    ncc.all_gather(srcs=[src], dsts=[dst], replica_group=replica_group, collective_dim=0)
    nisa.core_barrier(data=dst, cores=_LNC_CORES)
    return dst


def _copy_columns_private(src: nl.NkiTensor, column: int, columns: int, name: str) -> nl.NkiTensor:
    """Each PNC's contiguous private copy of ``columns`` columns from ``column`` of the (barrier-complete) rows."""
    rows = src.shape[0]
    kernel_assert(rows <= _P_MAX, f"{_ERROR_PREFIX} {name} rows must be <= {_P_MAX}")
    out = nl.ndarray((rows, columns), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name(name))
    nisa.dma_copy(dst=out, src=src[0:rows, column : column + columns])
    return out


def _load_hidden_lane_lnc2(gathered_f8: nl.NkiTensor) -> nl.NkiTensor:
    """This PNC's H/2 lane of the gathered FP8 rows as moe_tkg's ``[H0, T, H1/2]`` hidden (H0_T_H1)."""
    rows, hidden = gathered_f8.shape
    h1_shard = hidden // (_P_MAX * len(_LNC_CORES))
    view = gathered_f8.reshape_dim(dim=1, shape=(len(_LNC_CORES), _P_MAX, h1_shard)).permute(dims=(2, 0, 1, 3))
    hidden_sb = nl.ndarray((_P_MAX, rows, h1_shard), dtype=gathered_f8.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=hidden_sb, src=view.select(dim=2, index=nl.program_id(0)))
    return hidden_sb


def _fp8_dispatch_act_lnc2(hidden_f8, packed_ep, H, T_ep, io_dtype):
    """FP8 dispatch: this PNC's gathered FP8 lane [128, T, H1] and its scale column -> the W8A8 activation
    (xq [128, K, T], s [T, 1]) registered for a stand-in io-dtype hidden of the same shape, which the expert calls
    take instead (their gate/up projections read only the activation; any other read of it fails the trace)."""
    P, T, K = hidden_f8.shape
    xq = nl.ndarray((P, K, T), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xq, src=hidden_f8.permute((0, 2, 1)))
    s_col = nl.ndarray((T_ep, 1), dtype=nl.float32, buffer=nl.sbuf)
    pid = nl.program_id(0)
    nisa.dma_copy(dst=s_col, src=packed_ep.view(nl.float32)[0:T_ep, H // 4 + pid : H // 4 + pid + 1])
    stand_in = nl.ndarray((P, T, K), dtype=io_dtype, buffer=nl.sbuf)
    _w8a8_mod._cache[id(stand_in)] = (stand_in, xq, s_col)
    _w8a8_mod.REQUIRED.add(id(stand_in))
    return stand_in


def _fp8_dispatch_act_pe_lnc2(packed_ep, H, T_ep, io_dtype):
    """perf: _load_hidden_lane_lnc2 + _fp8_dispatch_act_lnc2 without the 20-byte-packet DMA: this PNC's lane of the
    gathered FP8 rows loads row-major (one 2.5 KB run a row), goes to bf16 (exact), and 20 PE transposes of the
    stride-20 column sets give xq [128 (h0), K = 20, T] directly (back to FP8: exact, the values are FP8's)."""
    pid = nl.program_id(0)
    Hh = H // len(_LNC_CORES)
    K = Hh // _P_MAX
    rows = nl.ndarray((T_ep, Hh), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.dma_copy(dst=rows, src=packed_ep.view(nl.float8_e4m3)[0:T_ep, pid * Hh:(pid + 1) * Hh])
    rows_bf = nl.ndarray((T_ep, Hh), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rows_bf, src=rows)
    xq = nl.ndarray((_P_MAX, K, T_ep), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    G = 8  # transposes a PSUM bank (8 x 128 bf16 = 2 KB a partition)
    for k0 in range(0, K, G):
        g = min(G, K - k0)
        tp = nl.ndarray((_P_MAX, G, T_ep), dtype=nl.bfloat16, buffer=nl.psum)
        for j in range(g):
            nisa.nc_transpose(dst=tp[0:_P_MAX, j, 0:T_ep],
                              data=rows_bf.ap(pattern=[[Hh, T_ep], [K, _P_MAX]], offset=k0 + j))
        nisa.tensor_copy(dst=xq[0:_P_MAX, k0:k0 + g, 0:T_ep], src=tp[0:_P_MAX, 0:g, 0:T_ep])
    s_col = nl.ndarray((T_ep, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s_col, src=packed_ep.view(nl.float32)[0:T_ep, H // 4 + pid : H // 4 + pid + 1])
    stand_in = nl.ndarray((_P_MAX, T_ep, K), dtype=io_dtype, buffer=nl.sbuf)
    _w8a8_mod._cache[id(stand_in)] = (stand_in, xq, s_col)
    _w8a8_mod.REQUIRED.add(id(stand_in))
    return stand_in


@nki.jit
def _prefetch_first_expert(routed_gate_up_weights, H, n_chunks):
    """The first local routed expert's first n_chunks gate/up chunks, issued now, for the routed call's first
    gate/up projection to take (mlp_tkg_gate_up_projection.prefetch_gate_up_tiles)."""
    h_shard = H // len(_LNC_CORES)
    return _gate_up_proj.prefetch_gate_up_tiles(
        routed_gate_up_weights.select(dim=0, index=0),
        H0=128,
        H_per_shard=h_shard,
        h_shard_offset=nl.program_id(0) * h_shard,
        HTile=_GATE_UP_HTILE,
        n_chunks=n_chunks,
    )


def _row_moe_tkg_lnc2(hidden_sb, gate_up, gate_up_scale, down, down_scale, affinities, expert_index, rank_id,
                      swiglu_limit: float, on_expert=None, gate_up_rings: int = 1):
    """The local experts, row-FP8, on this PNC's [H0, T, H1/2] hidden half, tokens stationary in both projections,
    returning this PNC's row-major [T, H/2] output half in SBUF (expert_mlp.py); ``swiglu_limit`` > 0 clamps
    gate <= limit and |up| <= limit before SiLU(gate) * up."""
    return expert_rows_lnc2(hidden_sb, gate_up, gate_up_scale, down, down_scale, affinities, expert_index, rank_id,
                            swiglu_limit, on_expert=on_expert, gate_up_rings=gate_up_rings)


def _tp_group_row_mask_lnc2(rank_id: nl.NkiTensor, tp_size: int, t_shard: int, rows: int) -> nl.NkiTensor:
    """``[rows, 1]`` bf16 SBUF: 1 on the EP-gathered rows of this rank's TP group (contiguous tp_size-rank blocks,
    rank-major gather), else 0. tp_size == ep_size: all ones."""
    for value in (tp_size, t_shard):
        kernel_assert(value & (value - 1) == 0, f"{_ERROR_PREFIX} the TP-group row mask needs power-of-two sizes")
    kernel_assert(rows <= _P_MAX, f"{_ERROR_PREFIX} the TP-group row mask needs one partition tile")
    log_tp, log_t = tp_size.bit_length() - 1, t_shard.bit_length() - 1
    group_sb = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=group_sb, src=rank_id.ap(pattern=[[0, rows], [1, 1]], offset=0))
    nisa.tensor_scalar(dst=group_sb, data=group_sb, op0=nl.right_shift, operand0=log_tp)
    row_sb = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(row_sb, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    owner_sb = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=owner_sb, data=row_sb, op0=nl.right_shift, operand0=log_t + log_tp)
    mask = nl.ndarray((rows, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mask, data1=owner_sb, data2=group_sb, op=nl.equal)
    return mask


def _reduce_scatter_rows_lnc2(partial: nl.NkiTensor, output_rows: int, replica_group: ReplicaGroup, name: str,
                              rs_hook=None):
    """ReduceScatter a shared-HBM [group * output_rows, H] partial by token-owning rank, core-barriered."""
    input_rows, hidden = partial.shape
    group_size = len(replica_group._value[0])
    kernel_assert(input_rows == output_rows * group_size, f"{_ERROR_PREFIX} {name}: bad reduce-scatter rows")
    flat = output_rows * hidden
    reduced = nl.ndarray((1, flat), dtype=partial.dtype, buffer=nl.shared_hbm, name=unique_name(f"{name}_collective"))
    ncc.reduce_scatter(srcs=[partial.reshape((group_size, flat))], dsts=[reduced], op=nl.add,
                       replica_group=replica_group, collective_dim=0)
    if rs_hook is not None:  # perf: independent work emitted into the collective's wait
        rs_hook()
    nisa.core_barrier(data=reduced, cores=_LNC_CORES)
    return reduced.reshape((output_rows, hidden))


def _publish_lane_owned(src: nl.NkiTensor, out: nl.NkiTensor) -> None:
    """Each PNC copies its own column half of the (barrier-complete) reduced rows into ``out``."""
    rows, hidden = out.shape
    half = hidden // len(_LNC_CORES)
    cols = slice(nl.program_id(0) * half, (nl.program_id(0) + 1) * half)
    sb = nl.ndarray((rows, half), dtype=out.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=sb, src=src[:, cols])
    nisa.dma_copy(dst=out[:, cols], src=sb)
    nisa.core_barrier(data=out, cores=_LNC_CORES)


# ---- validation ----------------------------------------------------------------------------------------------


def _validate(T_shard, H, E, E_L, I, I_sh, ep_size, tp_size, top_k, ep_replica_group, tp_replica_group, x_shard,
              router_weights, router_bias, gate_up, gate_up_scale, down, down_scale, sh_gate_up, sh_gate_up_scale,
              sh_down, sh_down_scale):
    n_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    kernel_assert(n_programs == 2, f"{_ERROR_PREFIX} requires LNC=2, got {n_programs} programs")
    kernel_assert(x_shard.dtype == nl.bfloat16, f"{_ERROR_PREFIX} activations must be bf16")
    kernel_assert(router_weights.dtype == nl.bfloat16 and tuple(router_weights.shape) == (H, E),
                  f"{_ERROR_PREFIX} router weights must be [H, E] bf16")
    kernel_assert(router_bias.dtype == nl.float32 and tuple(router_bias.shape) == (1, E),
                  f"{_ERROR_PREFIX} router bias must be [1, E] fp32")
    # split MoE head + FP8 dispatch shape requirements
    kernel_assert(H % (4 * _P_MAX) == 0, f"{_ERROR_PREFIX} H={H} must be a multiple of 512 (even k-tiles a lane)")
    kernel_assert(T_shard % 2 == 0 and T_shard * ep_size <= _P_MAX,
                  f"{_ERROR_PREFIX} T_shard={T_shard} must be even and T_ep <= 128")
    kernel_assert(E <= 512 and E % 8 == 0, f"{_ERROR_PREFIX} E={E} must be <= 512 and a multiple of 8")
    kernel_assert(1 < top_k <= 8, f"{_ERROR_PREFIX} top_k={top_k} must be in [2, 8]")
    kernel_assert((H // 2 + 4 + E) % 2 == 0, f"{_ERROR_PREFIX} FP8 dispatch row must be an even word count")
    kernel_assert(E == E_L * ep_size, f"{_ERROR_PREFIX} E={E} != E_L={E_L} * ep_size={ep_size}")
    kernel_assert(ep_size % tp_size == 0, f"{_ERROR_PREFIX} ep_size must be a multiple of tp_size")
    for w, s, name in ((gate_up, gate_up_scale, "routed"), (sh_gate_up, sh_gate_up_scale, "shared")):
        kernel_assert(w.dtype == nl.float8_e4m3, f"{_ERROR_PREFIX} {name} gate/up weights must be float8_e4m3")
        kernel_assert(s.dtype == nl.float32 and tuple(s.shape) == (w.shape[0], 2, w.shape[-1]),
                      f"{_ERROR_PREFIX} {name} gate/up scales must be ROW [E, 2, I] fp32")
    kernel_assert(tuple(down.shape) == (E_L, I, H) and down.dtype == nl.float8_e4m3,
                  f"{_ERROR_PREFIX} routed down weights must be [E_L, I, H] float8_e4m3")
    kernel_assert(tuple(down_scale.shape) == (E_L, H) and down_scale.dtype == nl.float32,
                  f"{_ERROR_PREFIX} routed down scales must be ROW [E_L, H] fp32")
    kernel_assert(tuple(sh_down.shape) == (1, I_sh, H) and sh_down.dtype == nl.float8_e4m3,
                  f"{_ERROR_PREFIX} shared down weights must be [1, I_sh, H] float8_e4m3")
    kernel_assert(tuple(sh_down_scale.shape) == (1, H) and sh_down_scale.dtype == nl.float32,
                  f"{_ERROR_PREFIX} shared down scales must be ROW [1, H] fp32")
    kernel_assert(ep_replica_group._value == [list(range(ep_size))],
                  f"{_ERROR_PREFIX} EP group must list all {ep_size} ranks in order")
    kernel_assert(tp_replica_group._value == [list(range(d * tp_size, (d + 1) * tp_size))
                                              for d in range(ep_size // tp_size)],
                  f"{_ERROR_PREFIX} TP groups must be consecutive blocks of {tp_size}")


# ---- the layer -----------------------------------------------------------------------------------------------


def dsv41_moe_decode_layer_impl(
    x_shard, gamma, router_weights, router_bias,
    routed_gate_up_weights, routed_gate_up_weights_scale, routed_down_weights, routed_down_weights_scale,
    shared_gate_up_weights, shared_gate_up_weights_scale, shared_down_weights, shared_down_weights_scale,
    shared_affinities, rank_id, shared_rank_id, ep_replica_group, tp_replica_group,
    ep_size: int, tp_size: int, top_k: int, eps: float, routed_scaling_factor: float, swiglu_limit: float,
    shared_swiglu_limit: float | None = None, publish_affinities: bool = False, debug_part: str = "",
    direct_out: bool = False, rs_hook=None, expert_hook=None, skip_experts: bool = False, lane_pe=None,
):
    """The layer; returns ``(delta, affinities)``: ``affinities`` = the gathered [T_ep, E] bf16 dense routing weights
    (shared HBM, barriered) when ``publish_affinities`` (tests), else None. ``shared_swiglu_limit`` defaults to
    ``swiglu_limit`` (V4.1 clamps both)."""
    del shared_affinities  # Hy4 contract; the shared expert's row mask is built in-kernel
    T_shard, H = x_shard.shape
    E = router_weights.shape[-1]
    E_L, _, _, I = routed_gate_up_weights.shape
    I_sh = shared_gate_up_weights.shape[-1]
    T_ep = T_shard * ep_size
    if shared_swiglu_limit is None:
        shared_swiglu_limit = swiglu_limit
    _validate(T_shard, H, E, E_L, I, I_sh, ep_size, tp_size, top_k, ep_replica_group, tp_replica_group, x_shard,
              router_weights, router_bias, routed_gate_up_weights, routed_gate_up_weights_scale, routed_down_weights,
              routed_down_weights_scale, shared_gate_up_weights, shared_gate_up_weights_scale, shared_down_weights,
              shared_down_weights_scale)
    prg = nl.program_id(0)
    Hh = H // 2
    n_k_half = H // _P_MAX // 2

    # this program's half of the router weights, k-tile k = columns c0 + 128 k + p of its column half, loaded
    # ahead of the norm
    rw_half = nl.ndarray((_P_MAX, n_k_half, E), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=rw_half, src=router_weights.ap(pattern=[[E, _P_MAX], [_P_MAX * E, n_k_half], [1, E]],
                                                     offset=prg * Hh * E),
                  dge_mode=nisa.dge_mode.none)

    expert_index_shared = nl.ndarray((T_shard, top_k), dtype=nl.int32, buffer=nl.shared_hbm,
                                     name=unique_name("expert_index_shared"))
    W = Hh + 4 + E  # packed dispatch row, bf16 words: [fp8 row (H bytes) | 2 fp32 lane scales | E bf16 affinities]
    packed_shared = nl.ndarray((T_shard, W), dtype=x_shard.dtype, buffer=nl.shared_hbm,
                               name=unique_name("packed_rows_fp8"))

    # split head: both programs norm the full rows
    x_sb = _assemble_full_input_lnc2(x_shard, T_shard, H)
    rmsnorm_inplace(x_sb[0:_P_MAX, 0:H], load_gamma_broadcast(gamma, T_shard), T_shard, eps)
    if prg == 0:  # lane 0's quantization runs on the Vector engine while the router runs on the PE
        _quant_lane_to_packed(x_sb[0:T_shard, 0:Hh], packed_shared, 0, T_shard, H, W, x_shard.dtype)
    c0 = prg * Hh
    x_t = transpose_into_k_tiles(x_sb[0:T_shard, c0 : c0 + Hh], T_shard)
    part = _router_partial_logits(rw_half, T_shard, E, n_k_half, x_t)
    peer = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.sendrecv(src=part, dst=peer, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=_ROUTER_SPLIT_PIPE_ID)
    if prg == 1:
        _quant_lane_to_packed(x_sb[0:T_shard, Hh:H], packed_shared, 1, T_shard, H, W, x_shard.dtype)
    if prg == 0:
        logits = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=logits, data1=part, data2=peer, op=nl.add)
        scores = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
        _sqrt_softplus(scores, logits, T_shard, E)
        aff_sb = _route_program0(scores, router_bias, expert_index_shared, T_shard, E, top_k, routed_scaling_factor)
        nisa.dma_copy(dst=packed_shared[0:T_shard, Hh + 4 : W], src=aff_sb[0:T_shard, 0:E])
    nisa.core_barrier(data=expert_index_shared, cores=_LNC_CORES)

    # weight prefetch: the first local expert's first gate/up chunks stream while the dispatch collective runs
    pf_tiles = _prefetch_first_expert(routed_gate_up_weights, H, _PREFETCH_CHUNKS)
    nisa.core_barrier(data=packed_shared, cores=_LNC_CORES)

    # EP dispatch
    packed_ep = _all_gather_shared_lnc2(packed_shared, T_ep, ep_replica_group, "packed_ep")
    affinities_ep = _copy_columns_private(packed_ep, Hh + 4, E, "affinities_ep")
    if debug_part == "bf16":  # tests: bf16 rows gathered, the experts W8A16 (no FP8 dispatch, no double_row)
        normed_shared = nl.ndarray((T_shard, H), dtype=x_shard.dtype, buffer=nl.shared_hbm, name=unique_name("dbg_n"))
        if prg == 0:
            nisa.dma_copy(dst=normed_shared, src=x_sb[0:T_shard, 0:H])
        nisa.core_barrier(data=normed_shared, cores=_LNC_CORES)
        normed_ep = _all_gather_shared_lnc2(normed_shared, T_ep, ep_replica_group, "dbg_normed_ep")
        hidden_sb = _load_hidden_lane_lnc2(normed_ep)

        class _NoW8A8:
            REQUIRED = set()

            @staticmethod
            def quantize_tokens(*a, **k):
                return None

        _gate_up_proj._w8a8 = _NoW8A8
    else:
        if lane_pe if lane_pe is not None else _os.environ.get("DSV41_PERF_LANE_PE", "1") == "1":
            hidden_sb = _fp8_dispatch_act_pe_lnc2(packed_ep, H, T_ep, x_shard.dtype)
        else:
            hidden_sb = _load_hidden_lane_lnc2(packed_ep.view(nl.float8_e4m3)[0:T_ep, 0:H])
            hidden_sb = _fp8_dispatch_act_lnc2(hidden_sb, packed_ep, H, T_ep, x_shard.dtype)
    _gate_up_proj.arm_prefetch(pf_tiles)  # taken by the routed call's first expert

    # routed experts, then the shared expert's TP slice masked to its group's rows, summed in SBUF
    if _SKIP_ON and skip_experts and debug_part == "":
        _SKIP["regs"] = _expert_used_regs(affinities_ep, rank_id, E_L, T_ep)
    # (gate and up weight tiles in separate rings, DSV41_PERF_GU_SPLIT x the full ring: up loads need not wait gate)
    routed_sb = _with_weight_queues(lambda: _row_moe_tkg_lnc2(
        hidden_sb, routed_gate_up_weights, routed_gate_up_weights_scale, routed_down_weights,
        routed_down_weights_scale, affinities_ep, expert_index_shared, rank_id, swiglu_limit,
        on_expert=_on_expert(expert_hook), gate_up_rings=int(_os.environ.get("DSV41_PERF_GU_SPLIT", "1"))))
    _SKIP["regs"], _SKIP["cur"] = None, None
    if _os.environ.get("DSV41_PERF_SKIP_SHARED", "0") == "1":  # TIMING ONLY (C4 bound): no shared expert - wrong output
        shared_sb = None
    else:
        shared_sb = _row_moe_tkg_lnc2(hidden_sb, shared_gate_up_weights, shared_gate_up_weights_scale,
                                      shared_down_weights, shared_down_weights_scale,
                                      _tp_group_row_mask_lnc2(rank_id, tp_size, T_shard, T_ep),
                                      nl.ndarray((T_ep, 1), dtype=nl.int32, buffer=nl.sbuf), shared_rank_id,
                                      shared_swiglu_limit)
    if debug_part == "bf16":
        _gate_up_proj._w8a8 = _w8a8_mod
    if debug_part == "shared":  # tests: the shared expert's output alone
        routed_sb = shared_sb
    elif debug_part != "routed" and shared_sb is not None:  # "routed": the routed experts alone
        nisa.tensor_tensor(dst=routed_sb, data1=routed_sb, data2=shared_sb, op=nl.add)

    # EP combine: each PNC writes its own half of the partial, one ReduceScatter, each PNC publishes its half
    routed_source = nl.ndarray((T_ep, H), dtype=x_shard.dtype, buffer=nl.shared_hbm, name=unique_name("moe_partial"))
    nisa.dma_copy(dst=routed_source[0:T_ep, prg * Hh : (prg + 1) * Hh], src=routed_sb)
    nisa.core_barrier(data=routed_source, cores=_LNC_CORES)
    reduced = _reduce_scatter_rows_lnc2(routed_source, T_shard, ep_replica_group, "moe_rs", rs_hook=rs_hook)
    if direct_out:  # perf: the barriered reduced rows themselves (both programs read all columns: load_residual)
        out = reduced
    else:
        out = nl.ndarray((T_shard, H), dtype=x_shard.dtype, buffer=nl.shared_hbm, name=unique_name("moe_layer_out"))
        _publish_lane_owned(reduced, out)

    affinities_out = None
    if publish_affinities:
        affinities_out = nl.ndarray((T_ep, E), dtype=nl.bfloat16, buffer=nl.shared_hbm,
                                    name=unique_name("moe_affinities_out"))
        if prg == 0:
            a_sb = nl.ndarray((T_ep, E), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=a_sb, src=affinities_ep)
            nisa.dma_copy(dst=affinities_out, src=a_sb)
        nisa.core_barrier(data=affinities_out, cores=_LNC_CORES)
    if debug_part == "dump":  # tests: the gathered packed dispatch rows and this rank's routed partial
        dump = nl.ndarray((T_ep, W), dtype=x_shard.dtype, buffer=nl.shared_hbm, name=unique_name("moe_dump"))
        if prg == 0:
            d_sb = nl.ndarray((T_ep, W), dtype=x_shard.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=d_sb, src=packed_ep)
            nisa.dma_copy(dst=dump, src=d_sb)
        nisa.core_barrier(data=dump, cores=_LNC_CORES)
        return out, affinities_out, dump, routed_source
    return out, affinities_out


def dsv41_moe_decode_layer(
    x_shard: nl.NkiTensor,  # [T_shard, H] bf16, lane-owned shared HBM
    gamma: nl.NkiTensor,  # [1, H] bf16 (ffn_norm.weight)
    router_weights: nl.NkiTensor,  # [H, E] bf16 (gate.weight^T)
    router_bias: nl.NkiTensor,  # [1, E] fp32 (gate.bias)
    routed_gate_up_weights: nl.NkiTensor,  # [E_L, H, 2, I] float8_e4m3 (gate = w1, up = w3)
    routed_gate_up_weights_scale: nl.NkiTensor,  # [E_L, 2, I] fp32
    routed_down_weights: nl.NkiTensor,  # [E_L, I, H] float8_e4m3 (w2^T)
    routed_down_weights_scale: nl.NkiTensor,  # [E_L, H] fp32
    shared_gate_up_weights: nl.NkiTensor,  # [1, H, 2, I_sh] float8_e4m3 (this rank's TP slice)
    shared_gate_up_weights_scale: nl.NkiTensor,  # [1, 2, I_sh] fp32
    shared_down_weights: nl.NkiTensor,  # [1, I_sh, H] float8_e4m3
    shared_down_weights_scale: nl.NkiTensor,  # [1, H] fp32
    shared_affinities: nl.NkiTensor,  # [T_sh, 1] bf16 ones (unused; Hy4 contract)
    rank_id: nl.NkiTensor,  # [1, 1] uint32
    shared_rank_id: nl.NkiTensor,  # [1, 1] uint32 zero
    ep_replica_group: ReplicaGroup,
    tp_replica_group: ReplicaGroup,
    ep_size: int,
    tp_size: int,
    top_k: int,
    eps: float,
    routed_scaling_factor: float,
    swiglu_limit: float = 0.0,
    direct_out: bool = False,
    rs_hook=None,
    expert_hook=None,
    lane_pe=None,  # perf: dispatch lane load via PE transposes (None: DSV41_PERF_LANE_PE, default on)
    skip_experts: bool = False,  # perf (off): dynamic weight-DMA skip of unrouted experts; needs < 4 GB weight
    # offsets (layers < 30 of rgu_w_all) and DSV41_PERF_SKIP_EXPERTS=1; slower (SWDGE)
    publish_affinities: bool = False,  # debug (DSV41_DEBUG_ROUTE): also return the gathered dense [T_ep, E] affinities
):
    """One DeepSeek-V4.1 MoE layer (giga-internal): the lane-owned ``[T_shard, H]`` MLP delta (``direct_out``: the
    core-barriered full rows, which each program may read whole)."""
    # DSV41_MOE_W8A16=1 (accuracy A/B, default OFF): the target's experts W8A16 on bf16 gathered rows (the tested
    # debug_part="bf16" path: no FP8 dispatch quantization, no double_row; measured cos 0.99999 vs 0.9995 a layer, ~+0.14
    # ms a layer). The drafter (dspark) keeps W8A8: it only changes acceptance, not the target's tokens.
    dbg = "bf16" if (_os.environ.get("DSV41_MOE_W8A16", "0") == "1" and not _IN_DRAFTER[0]) else ""
    out, aff = dsv41_moe_decode_layer_impl(
        x_shard, gamma, router_weights, router_bias, routed_gate_up_weights, routed_gate_up_weights_scale,
        routed_down_weights, routed_down_weights_scale, shared_gate_up_weights, shared_gate_up_weights_scale,
        shared_down_weights, shared_down_weights_scale, shared_affinities, rank_id, shared_rank_id,
        ep_replica_group, tp_replica_group, ep_size, tp_size, top_k, eps, routed_scaling_factor, swiglu_limit,
        direct_out=direct_out, rs_hook=rs_hook, expert_hook=expert_hook, skip_experts=skip_experts,
        lane_pe=lane_pe, publish_affinities=publish_affinities, debug_part=dbg,
    )
    return (out, aff) if publish_affinities else out


_IN_DRAFTER = [False]  # dspark sets it while tracing the drafter's MoE (DSV41_MOE_W8A16 applies to the target only)
