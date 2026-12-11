"""DSv4.1 routed experts: nkilib's shard-on-I hybrid blockwise MoE (static + dynamic block loops, LNC2) with
row-FP8 per-channel weights, the reference SwiGLU clamps (gate <= 10, |up| <= 10), the routing weight applied
on the intermediate (silu(g) * u * w, as model.Expert) and (quant_inter) the reference's FP8 act_quant of that
intermediate before w2; plus an XLA block-list builder."""
import nki
import nki.isa as nisa
import nki.language as nl

from dsv41pf.kernels.lnc import sync_inputs
import torch
from nkilib.core.moe.moe_cte.bwmm_shard_on_I import (
    FUSE_GATE_WEIGHT_SIZE,
    DimensionSizes,
    OutputTensors,
    calculate_expert_affinity_T,
    check_blockwise_mm_shard_I_kernel_compatibility,
    compute_down_proj_shard_on_intermediate,
    compute_gate_and_up_projections_shard_on_intermediate,
    compute_one_block,
    create_block_hidden_states,
    load_dynamic_block_expert,
    load_hidden_states,
    load_old_block,
    load_token_indices,
    load_token_indices_dynamic_block,
    output_initialization,
    store_block_output_shard_over_block_size,
    transpose_hidden_states_allocated,
)
from nkilib.core.moe.moe_cte.moe_cte_utils import (
    TILE_SIZE,
    ActivationQuantMode,
    Configs,
    InputTensors,
    SkipMode,
    compute_intermediate_states,
    load_block_expert,
)
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

F32, I32 = nl.float32, nl.int32
_P = 128


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _fq_fp8_rows(xf, R, D, block=32):
    """In place on fp32 SBUF xf [R, D]: the reference act_quant (e4m3fn, ue8m0 block scales) of each row's blocks
    (as dsv41gk/fq.fq_fp8_block: y = cast_e4m3(x / 2s) * 2s, the e4m3fn grid for |x/s| >= 2^-5)."""
    nb = D // block
    xv = xf.reshape((R, nb, block))
    ab = _sb((R, nb, block))
    nisa.activation(dst=ab, op=nl.abs, data=xv)
    amax = _sb((R, nb, 1))
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=ab, axis=2, keepdims=True)
    nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=1e-4, op1=nl.multiply, operand1=1.0 / 448.0)
    s = _sb((R, nb, 1))
    nisa.tensor_scalar(dst=s.view(I32), data=amax.view(I32), op0=nl.bitwise_and, operand0=0x7F800000)
    man = _sb((R, nb, 1), I32)
    nisa.tensor_scalar(dst=man, data=amax.view(I32), op0=nl.bitwise_and, operand0=0x7FFFFF)
    nz = _sb((R, nb, 1))
    nisa.tensor_scalar(dst=nz, data=man, op0=nl.greater, operand0=0.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=s, data1=s, data2=nz, op=nl.multiply)
    inv = _sb((R, nb, 1))
    nisa.reciprocal(dst=inv, data=s)
    nisa.tensor_scalar(dst=inv, data=inv, op0=nl.multiply, operand0=0.5)
    nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=2.0)
    q8 = _sb((R, nb, block), nl.float8_e4m3)
    nisa.tensor_tensor(dst=q8, data1=xv, data2=inv.broadcast(2, block), op=nl.multiply)
    nisa.tensor_tensor(dst=xv, data1=q8, data2=s.broadcast(2, block), op=nl.multiply)


def _fq_intermediate(inter, I_sh, B):
    """The reference's act_quant of the expert intermediate (blocks of 32 along I) on the kernel's [I, B] tiles:
    per 128-token tile, transpose every [<=128 I, 128 tokens] tile into one [128 tokens, I] row buffer, quantize the
    rows once (I / 32 blocks; one instruction sequence for all I tiles), transpose back (in place, bf16). The last I
    tile may be partial (I_sh % 128: e.g. 288 = 576 / 2 programs of an EP16 x TP4 rank)."""
    assert I_sh % 32 == 0 and B % TILE_SIZE == 0
    T_ = TILE_SIZE
    n_i = -(-I_sh // T_)
    for b in range(B // T_):
        xf = _sb((T_, I_sh))
        for i in range(n_i):
            ni = min(T_, I_sh - i * T_)
            ps = nl.ndarray((T_, ni), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=ps, data=inter[i][0:ni, b * T_:(b + 1) * T_])
            nisa.tensor_copy(dst=xf[0:T_, i * T_:i * T_ + ni], src=ps)
        _fq_fp8_rows(xf, T_, I_sh)
        xb = _sb((T_, I_sh), nl.bfloat16)
        nisa.tensor_copy(dst=xb, src=xf)
        for i in range(n_i):
            ni = min(T_, I_sh - i * T_)
            pb = nl.ndarray((ni, T_), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=pb, data=xb[0:T_, i * T_:i * T_ + ni])
            nisa.tensor_copy(dst=inter[i][0:ni, b * T_:(b + 1) * T_], src=pb)


def _one_block_q(block_idx, dims, inps, outs, cfg, shard_id):
    """nkilib compute_one_block for this kernel's configuration only (per-channel FP8 weights, no bias, affinity on
    I, accumulating), plus the reference's FP8 fake quant of the intermediate before the down projection."""
    if cfg.use_dynamic_while:
        token_indices = load_token_indices_dynamic_block(inps.token_position_to_id, block_idx, dims,
                                                         skip_dma=cfg.skip_dma)
        block_expert = load_dynamic_block_expert(inps.block_to_expert, block_idx)
    else:
        token_indices = load_token_indices(inps.token_position_to_id, block_idx, dims)
        block_expert = load_block_expert(inps.block_to_expert, block_idx)
    block_hidden_states = create_block_hidden_states(dims.H, dims.NUM_B_TILES, cfg.compute_dtype)
    load_hidden_states(inps.hidden_states, block_hidden_states, token_indices, dims.NUM_B_TILES, cfg.compute_dtype,
                       cfg.skip_dma)
    gup_scale = []
    for _ in range(dims.GUP_N_TILES):
        gup_scale.append([nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)])
    gus = inps.gate_up_proj_scale.reshape((dims.E, 2, dims.I_TP))
    for gt in range(dims.GUP_N_TILES):
        for gate_or_up in range(2):
            off = TILE_SIZE * gt + shard_id * dims.I_TP_sharded
            ne = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * gt)  # partial last tile (e.g. 288 = 2 x 128 + 32)
            if ne < TILE_SIZE:
                nisa.memset(dst=gup_scale[gt][gate_or_up], value=0.0)
            nisa.dma_copy(dst=gup_scale[gt][gate_or_up][0:ne, :],
                          src=gus.ap(pattern=[[1, ne], [1, 1]], offset=gate_or_up * dims.I_TP + off,
                                     scalar_offset=block_expert, indirect_dim=0),
                          oob_mode=nisa.oob_mode.error)
    hT = _hT_fn()(block_hidden_states, dims.H, dims.B, cfg.compute_dtype, is_quant=False)
    gu_states = _gu_fn()(
        inps, block_expert, hT, shard_id, dims, cfg, gup_scale=gup_scale, gate_up_activations_T=None,
        block_idx=block_idx, gate_up_hidden_scale=None, gup_block_scale=None)
    aff_T = calculate_expert_affinity_T(inps, dims, cfg, block_expert, token_indices)
    inter = compute_intermediate_states(gate_and_up_proj_states=gu_states, B=dims.B, I_TP=dims.I_TP_sharded,
                                        dtype=cfg.compute_dtype, activation_function=cfg.activation_function,
                                        expert_affinity_T_broadcasted=aff_T, gup_scale=None,
                                        expert_affinity_multiply_on_I=True, skip_gate_proj=False)
    _fq_intermediate(inter, dims.I_TP_sharded, dims.B)
    block_old = load_old_block(outs.output, token_indices, dims.NUM_B_TILES, cfg.compute_dtype, cfg.skip_dma)
    block_new = _dn_fn()(inter, inps, dims, cfg, block_expert, None, block_old,
                                                        shard_id, allocate=True, outs=outs, block_idx=block_idx,
                                                        down_hidden_scale=None)
    store_block_output_shard_over_block_size(outs.output, block_new, token_indices, dims, shard_id, cfg.skip_dma)

BLOCK = int(__import__("os").environ.get("DSV41PF_MOE_B", "256"))  # token block of the expert kernel


@nki.jit
def dsv41_moe_kernel(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
                     token_position_to_id, block_to_expert, gate_up_proj_scale, down_proj_scale, block_size: int,
                     num_static_block: int, limit: float, quant_inter: bool = True):
    """hybrid shard-on-I (nkilib blockwise_mm_baseline_shard_intermediate_hybrid) with expert_affinity_multiply_on_I.
    conditions [N+1] i32 (active blocks a prefix, last 0), hidden [T+1, H] bf16, aff [(T+1) E, 1] bf16,
    gate_up [E, H, 2, I] fp8, down [E, I, H] fp8, tpti [N B] i32 (-1 empty), b2e [N, 1] i32,
    gate_up_scale [E, 1, 2 I] fp32, down_scale [E, 1, H] fp32 -> [T+1, H] bf16 (zero where no expert)."""
    T, H = hidden_states.shape
    B = block_size
    E, _I_TP, _ = down_proj_weight.shape
    N = token_position_to_id.shape[0] // B
    SHARD_ID = nl.program_id(axis=0)
    dims = DimensionSizes(T=T, H=H, B=B, E=E, N=N, I_TP=_I_TP)
    dims.derive_all_dims()
    inps = InputTensors(
        hidden_states=hidden_states,
        gate_up_proj_weight=gate_up_proj_weight,
        gate_and_up_proj_bias=None,
        down_proj_bias=None,
        down_proj_weight=down_proj_weight,
        gate_up_proj_scale=gate_up_proj_scale,
        down_proj_scale=down_proj_scale,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        expert_affinities_masked=expert_affinities_masked,
    )
    configs = Configs(
        skip_dma=SkipMode(skip_token=True, skip_weight=False),
        compute_dtype=nl.bfloat16,
        scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        weight_dtype=gate_up_proj_weight.dtype,
        io_dtype=hidden_states.dtype,
        is_tensor_update_accumulating=True,
        use_dynamic_while=False,
        linear_bias=False,
        activation_function=ActFnType.SiLU,
        is_quant=True,
        fuse_gate_and_up_load=(dims.H * dims.I_TP_sharded <= FUSE_GATE_WEIGHT_SIZE),
        gate_clamp_upper_limit=limit,
        gate_clamp_lower_limit=None,
        up_clamp_lower_limit=-limit,
        up_clamp_upper_limit=limit,
        expert_affinity_multiply_on_I=True,
        quant_activation_mode=ActivationQuantMode.NONE,
        quant_is_per_tensor=False,
        is_block_quant=False,
        accumulation_dtype=hidden_states.dtype,
    )
    check_blockwise_mm_shard_I_kernel_compatibility(dims, configs)
    sync_inputs(conditions, hidden_states, expert_affinities_masked, token_position_to_id, block_to_expert)
    output = nl.ndarray(hidden_states.shape, dtype=hidden_states.dtype, buffer=nl.shared_hbm, name="moe_output")
    outs = OutputTensors(gate_up_activations_T=None, down_activations=None, output=output)
    output_initialization(output)
    NUM_STATIC_BLOCKS = num_static_block
    one_block = _one_block_q if quant_inter else compute_one_block
    for block_idx in nl.sequential_range(NUM_STATIC_BLOCKS):
        one_block(block_idx, dims, inps, outs, configs, SHARD_ID)
        nisa.core_barrier(output, (0, 1))
    configs.use_dynamic_while = True
    cond_sbuf = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
    conditions_sbuf = nl.ndarray((1, conditions.shape[0]), buffer=nl.sbuf, dtype=nl.int32)
    nisa.dma_copy(dst=conditions_sbuf, src=conditions.reshape((1, conditions.shape[0])))
    nisa.tensor_reduce(dst=cond_sbuf, data=conditions_sbuf, op=nl.add, axis=1)
    cond_reg = nisa.register_alloc()
    nisa.register_load(cond_reg, cond_sbuf)
    block_idx = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
    nisa.memset(block_idx, value=NUM_STATIC_BLOCKS)

    def _dynamic_block_body(i):
        one_block(block_idx, dims, inps, outs, configs, SHARD_ID)
        nisa.core_barrier(output, (0, 1))
        nisa.tensor_scalar(dst=block_idx, data=block_idx, op0=nl.add, operand0=1)
        nisa.core_barrier(block_idx, (0, 1))

    nl.fori_loop(NUM_STATIC_BLOCKS, cond_reg, _dynamic_block_body)
    return output


def _cumsum_rows(m: torch.Tensor, tile: int = 128) -> torch.Tensor:
    """Inclusive cumsum over dim 0 of a 0/1 [T, E] tensor (T % tile == 0) as tile-local lower-triangular matmuls plus
    a cumsum over the T / tile tile totals (XLA's cumsum is slow at T = 16K). fp32, exact below 2^24."""
    T, E = m.shape
    mf = m.float().view(T // tile, tile, E)
    tri = torch.tril(torch.ones(tile, tile, dtype=torch.float32, device=m.device))
    intra = torch.einsum("ij,bje->bie", tri, mf)
    tot = mf.sum(1)  # [T / tile, E]
    off = torch.cumsum(tot, 0) - tot
    return (intra + off[:, None, :]).reshape(T, E)


def block_list(aff: torch.Tensor, B: int = BLOCK, top_k: int = 6):
    """XLA block list of the routed rows. aff [T, E] (0 = not routed) -> tpti [N B] i32 (-1 empty), b2e [N, 1] i32,
    cond [N + 1] i32; expert e's rows fill blocks [start_e, start_e + nb_e) in token order."""
    T, E = aff.shape
    N = (T * min(top_k, E) + B - 1) // B + E
    m = (aff != 0).to(torch.int32)  # [T, E]
    cnt = m.sum(0)  # [E]
    nb = torch.div(cnt + (B - 1), B, rounding_mode="floor")
    end = torch.cumsum(nb, 0)
    start = end - nb
    rank = (_cumsum_rows(m) if T % 128 == 0 else torch.cumsum(m, 0).float()).to(torch.int32) - 1  # [T, E]
    slot = torch.where(m > 0, start[None, :] * B + rank, torch.full_like(rank, N * B))
    tok = torch.arange(T, dtype=torch.int32, device=aff.device)[:, None].expand(T, E)
    tpti = torch.full((N * B + 1,), -1, dtype=torch.int32, device=aff.device)
    tpti = tpti.index_put((slot.reshape(-1).long(),), tok.reshape(-1).contiguous())
    tpti = tpti[:N * B].contiguous()
    b = torch.arange(N, device=aff.device)
    b2e = (b[:, None] >= end[None, :]).to(torch.int32).sum(1).clamp(max=E - 1).to(torch.int32)
    total = end[-1]
    cond = torch.cat([(b < total).to(torch.int32), torch.zeros(1, dtype=torch.int32, device=aff.device)])
    return tpti, b2e.view(N, 1).contiguous(), cond.contiguous()


@nki.jit
def block_list_kernel(aff, base, nslots: int):
    """NKI block list (replaces the XLA cumsum + index_put scatter, 14 ms at T=16K E=6, 63 ms at E=24).
    aff [T, E] fp32 (0 = not routed; T % 128 == 0), base [1, E] fp32 (expert e's first slot = start_e B) ->
    tpti [nslots, 1] i32: slot base_e + (rank of the token among e's tokens, in token order) holds the token, -1 empty.
    Per 128-token tile: in-tile inclusive ranks = U^T m and column totals = 1^T m on the PE (exact in fp32 PSUM),
    then one vector-indirect scatter of the token ids per expert (unrouted -> an out-of-range slot, skipped).
    LNC2: program p memsets half of tpti and scatters the tiles i % 2 == p (both keep the running totals)."""
    T, E = aff.shape
    assert T % _P == 0 and nslots % (2 * _P) == 0
    pid = nl.program_id(0)
    sync_inputs(aff, base)
    tpti = nl.ndarray((nslots, 1), dtype=I32, buffer=nl.shared_hbm, name="moe_tpti")
    # -1 fill of this program's half
    half = nslots // 2
    W = min(half // _P, 2048)
    neg = _sb((_P, W), I32)
    nisa.memset(dst=neg, value=-1)
    for c0 in range(0, half // _P, W):
        w = min(W, half // _P - c0)
        nisa.dma_copy(dst=tpti.ap(pattern=[[half // _P, _P], [1, w]], offset=pid * half + c0),
                      src=neg[0:_P, 0:w], name=f"bl_neg{c0}")
    nisa.core_barrier(tpti, (0, 1))
    # constants: U[k, i] = (k <= i), ones, partition iota
    fi = _sb((_P, _P))
    nisa.iota(dst=fi, pattern=[[1, _P]], offset=0, channel_multiplier=0)
    pi = _sb((_P, 1))
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    U = _sb((_P, _P), nl.bfloat16)
    nisa.tensor_scalar(dst=U, data=fi, op0=nl.greater_equal, operand0=pi)
    ones = _sb((_P, _P), nl.bfloat16)
    nisa.memset(dst=ones, value=1.0)
    run = _sb((_P, E))  # running totals (same value on every partition)
    nisa.dma_copy(dst=run, src=base.ap(pattern=[[0, _P], [1, E]], offset=0), name="bl_base")
    nisa.tensor_scalar(dst=run, data=run, op0=nl.add, operand0=-1.0)  # slot = base + rank - 1
    BIGF = float(1 << 24)  # > nslots: out of range (skipped); fp32-exact integer arithmetic below 2^24
    for i in range(T // _P):
        a = _sb((_P, E))
        nisa.dma_copy(dst=a, src=aff.ap(pattern=[[E, _P], [1, E]], offset=i * _P * E), name=f"bl_a{i}")
        m = _sb((_P, E), nl.bfloat16)
        nisa.tensor_scalar(dst=m, data=a, op0=nl.not_equal, operand0=0.0)
        tot = nl.ndarray((_P, E), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=tot, stationary=ones, moving=m)
        if i % 2 == pid:
            pre = nl.ndarray((_P, E), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(dst=pre, stationary=U, moving=m)
            pos = _sb((_P, E))
            nisa.tensor_tensor(dst=pos, data1=pre, data2=run, op=nl.add)
            mf = _sb((_P, E))
            nisa.tensor_copy(dst=mf, src=m)
            nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=-BIGF)
            nisa.tensor_tensor(dst=pos, data1=pos, data2=mf, op=nl.multiply)
            nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=BIGF)
            pos_i = _sb((_P, E), I32)
            nisa.tensor_copy(dst=pos_i, src=pos)
            tid = _sb((_P, 1), I32)
            nisa.iota(dst=tid, pattern=[[0, 1]], offset=i * _P, channel_multiplier=1)
            for e in range(E):
                nisa.dma_copy(dst=tpti.ap(pattern=[[1, _P], [1, 1]], offset=0, vector_offset=pos_i[0:_P, e:e + 1],
                                          indirect_dim=0),
                              src=tid, oob_mode=nisa.oob_mode.skip, name=f"bl_s{i}_{e}")
        nisa.tensor_tensor(dst=run, data1=run, data2=tot, op=nl.add)
    nisa.core_barrier(tpti, (0, 1))  # both programs scattered into all of tpti: sync before returning
    return tpti


def block_list_nki(aff: torch.Tensor, B: int = BLOCK, top_k: int = 6):
    """block_list with the tpti scatter in NKI (block_list_kernel); b2e / cond from the [E] counts in XLA."""
    from dsv41pf.kernels import LNC, _wrap

    T, E = aff.shape
    N = (T * min(top_k, E) + B - 1) // B + E
    cnt = (aff != 0).to(torch.int32).sum(0)
    nb = torch.div(cnt + (B - 1), B, rounding_mode="floor")
    end = torch.cumsum(nb, 0)
    start = end - nb
    base = (start * B).float().view(1, E).contiguous()
    tpti = (_bl_split(aff, base, N * B) if BL_SPLIT else _wrap("block_list", block_list_kernel)[LNC](aff.float().contiguous(), base, N * B).view(N * B))  # BL_SPLIT: 4.15 item 1(b)
    b = torch.arange(N, device=aff.device)
    b2e = (b[:, None] >= end[None, :]).to(torch.int32).sum(1).clamp(max=E - 1).to(torch.int32)
    cond = torch.cat([(b < end[-1]).to(torch.int32), torch.zeros(1, dtype=torch.int32, device=aff.device)])
    return tpti, b2e.view(N, 1).contiguous(), cond.contiguous()


# ---- B4: no fp8 -> bf16 weight upcast in the routed experts (switches; default off = the code above unchanged) ----
# DSV41PF_MOE_W8MIX=1 (W8A16, lossless): the fp8 weight tiles go to the PE as they are, the bf16 activations on the
# other side (gate / up: weights stationary [128 H, <=128 I] fp8 x hidden^T moving [128 H, B] bf16; down: the
# intermediate stationary [I, 128 B] bf16 x weights moving [I, 512 H] fp8 = fp4moe/mixmm.py's device-exact form), the
# per-channel scale on the fp32 PSUM drain exactly where nkilib applies it. Only the tensor_copy upcasts go.
# DSV41PF_MOE_W8A8=1: gate / up W8A8 double_row as the decode (dsv41gk/moe.py: _quant_lane_to_packed's rule, one scale
# per row and H half "lane", s = max(amax, 1e-12) / 240, xq = e4m3(x / s); double_row contracts two 128-row H tiles
# a matmul, both operands [128, 2, F] fp8), down W8A16 as W8MIX. Re-rounds the activations (expected, lossy).
# Selected by _W8[0] of the function's globals (moe_kernel_variant): 0 shipped, 1 W8MIX, 2 W8A8.
import os as _os

from nkilib.core.moe.moe_cte.bwmm_shard_on_I import (  # noqa: E402
    load_down_proj_weight_shard_intermediate_H_tile,
    load_gate_up_proj_weights_shard_intermediate,
)
from nkilib.core.moe.moe_cte.moe_cte_utils import (  # noqa: E402
    DVE_CHANNELS_PER_BANK,
    N_PSUM_BANKS,
    PSUM_SIZE,
    div_ceil,
)

W8_ENV = 2 if _os.environ.get("DSV41PF_MOE_W8A8", "0") == "1" else (
    1 if _os.environ.get("DSV41PF_MOE_W8MIX", "1") == "1" else 0)
_W8 = (0,)  # the module's (shipped) path; moe_kernel_variant's copies see their own
FP8_MAX = 240.0  # trn2 float8_e4m3 (dsv41gk w8a8_quant.FP8_MAX)


def _gu_fn():
    return (compute_gate_and_up_projections_shard_on_intermediate, _gu_w8mix, _gu_w8a8)[_W8[0]]


def _dn_fn():
    return compute_down_proj_shard_on_intermediate if _W8[0] == 0 else _dn_w8mix


def _hT_fn():
    return _xq_block if _W8[0] == 2 else transpose_hidden_states_allocated


def _gu_clamp(res, dims, cfg, N_PSUM_TILE, GUP_N_TILES, free_size):
    """nkilib's clipping section for this kernel's limits (gate <= upper, lower None; up in [lower, upper])."""
    for psum_tile_idx in range(N_PSUM_TILE):
        for i_tile_idx in range(GUP_N_TILES):
            num_i_tile = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_tile_idx)
            if cfg.gate_clamp_upper_limit != None:  # noqa: E711
                nisa.tensor_scalar(data=res[0][psum_tile_idx][i_tile_idx][0:num_i_tile, 0:free_size], op0=nl.minimum,
                                   operand0=cfg.gate_clamp_upper_limit,
                                   dst=res[0][psum_tile_idx][i_tile_idx][0:num_i_tile, 0:free_size])
            if cfg.gate_clamp_lower_limit != None:  # noqa: E711
                nisa.tensor_scalar(data=res[0][psum_tile_idx][i_tile_idx][0:num_i_tile, 0:free_size], op0=nl.maximum,
                                   operand0=cfg.gate_clamp_lower_limit,
                                   dst=res[0][psum_tile_idx][i_tile_idx][0:num_i_tile, 0:free_size])
            if cfg.up_clamp_upper_limit != None and cfg.up_clamp_lower_limit != None:  # noqa: E711
                nisa.tensor_scalar(data=res[1][psum_tile_idx][i_tile_idx][0:num_i_tile, 0:free_size], op0=nl.minimum,
                                   operand0=cfg.up_clamp_upper_limit, op1=nl.maximum,
                                   operand1=cfg.up_clamp_lower_limit,
                                   dst=res[1][psum_tile_idx][i_tile_idx][0:num_i_tile, 0:free_size])


def _gu_w8mix(inps, block_expert, block_hidden_states_T, shard_id, dims, cfg, gup_scale=None, **_kw):
    """nkilib compute_gate_and_up_projections_shard_on_intermediate (per-channel fp8, no bias, no hidden scale) with the
    fp8 weight tile itself as the stationary operand (no bf16 upcast tile); same PSUM grid / drain / clamps."""
    N_PSUM_TILE = div_ceil(dims.B, PSUM_SIZE)
    GUP_N_TILES = div_ceil(dims.I_TP_sharded, TILE_SIZE)
    h_inner_tripcount = PSUM_SIZE // TILE_SIZE
    cap_psum = (N_PSUM_TILE * GUP_N_TILES) > N_PSUM_BANKS
    free_size = block_hidden_states_T[0][0].shape[-1]
    h_outer_tripcount = div_ceil(dims.H, PSUM_SIZE)
    linearized_h_tripcount = div_ceil(dims.H, TILE_SIZE)
    res = []
    for gate_or_up in range(2):
        psum_lst = []
        for psum_tile_idx in range(N_PSUM_TILE):
            i_lst = []
            for i_tile_idx in range(GUP_N_TILES):
                i_lst.append(nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.sbuf))
            psum_lst.append(i_lst)
        res.append(psum_lst)
    if cfg.fuse_gate_and_up_load:
        gup_weights = load_gate_up_proj_weights_shard_intermediate(
            0, inps.gate_up_proj_weight, block_expert, cfg, dims.NUM_SHARDS, shard_id, load_dst=None)
    for gate_or_up in range(2):
        if not cfg.fuse_gate_and_up_load:
            gup_weights = load_gate_up_proj_weights_shard_intermediate(
                gate_or_up, inps.gate_up_proj_weight, block_expert, cfg, dims.NUM_SHARDS, shard_id, None)
        w_idx = gate_or_up if cfg.fuse_gate_and_up_load else 0
        grid_psum = None
        if not cap_psum:
            grid_psum = []
            for _ in range(N_PSUM_TILE):
                grid_row = []
                for _ in range(GUP_N_TILES):
                    grid_row.append(nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.psum))
                grid_psum.append(grid_row)
        for i_tile_idx in range(GUP_N_TILES):
            i_start = TILE_SIZE * i_tile_idx
            num_i_tile = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_tile_idx)
            col_psum = []
            for b_psum_idx in range(N_PSUM_TILE):
                if cap_psum:
                    col_psum.append(nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.psum))
                else:
                    col_psum.append(grid_psum[b_psum_idx][i_tile_idx])
            for h_outer_idx in range(h_outer_tripcount):
                for h_inner_idx in range(h_inner_tripcount):
                    if h_outer_idx * h_inner_tripcount + h_inner_idx >= linearized_h_tripcount:
                        continue
                    for b_psum_idx in range(N_PSUM_TILE):
                        nisa.nc_matmul(
                            dst=col_psum[b_psum_idx][0:num_i_tile, 0:free_size],
                            stationary=gup_weights[h_outer_idx][0:TILE_SIZE, h_inner_idx, w_idx,
                                                                i_start:i_start + num_i_tile],
                            moving=block_hidden_states_T[h_outer_idx][h_inner_idx][0:TILE_SIZE, b_psum_idx,
                                                                                   0:free_size])
            if cap_psum:
                for b_psum_idx in range(N_PSUM_TILE):
                    nisa.tensor_scalar(data=col_psum[b_psum_idx][0:TILE_SIZE, 0:free_size], op0=nl.multiply,
                                       operand0=gup_scale[i_tile_idx][gate_or_up],
                                       dst=res[gate_or_up][b_psum_idx][i_tile_idx][0:TILE_SIZE, 0:free_size])
        if not cap_psum:
            for psum_tile_idx in range(N_PSUM_TILE):
                for i_tile_idx in range(GUP_N_TILES):
                    nisa.tensor_scalar(data=grid_psum[psum_tile_idx][i_tile_idx][0:TILE_SIZE, 0:free_size],
                                       op0=nl.multiply, operand0=gup_scale[i_tile_idx][gate_or_up],
                                       dst=res[gate_or_up][psum_tile_idx][i_tile_idx][0:TILE_SIZE, 0:free_size])
    _gu_clamp(res, dims, cfg, N_PSUM_TILE, GUP_N_TILES, free_size)
    return res


def _dn_w8mix(intermediate_states, inps, dims, cfg, block_expert, expert_affinity, block_old, shard_id,
              allocate=False, down_scale=None, outs=None, block_idx=0, block_tile_index=0, down_hidden_scale=None):
    """nkilib compute_down_proj_shard_on_intermediate for this kernel (per-channel fp8, no bias, io-dtype accumulation,
    affinity on I, accumulating into block_old) with the fp8 weight slice itself as the moving operand."""
    _bn_dtype = cfg.io_dtype
    block_new_lst = []
    for b_tile_idx in range(dims.NUM_B_TILES):
        block_new_lst.append(nl.ndarray((TILE_SIZE, dims.H), dtype=_bn_dtype, buffer=nl.sbuf))
    block_new_lnc_recv_sbuf_lst = []
    for b_tile_idx in range(dims.NUM_B_TILES_SHARDED):
        block_new_lnc_recv_sbuf_lst.append(nl.ndarray((TILE_SIZE, dims.H), dtype=_bn_dtype, buffer=nl.sbuf))
    GUP_N_TILES = div_ceil(dims.I_TP_sharded, TILE_SIZE)
    H_tile_size = min(1024, dims.H)
    h_i_upper = div_ceil(dims.H, H_tile_size)
    dp_load_dst_lst = []
    for i_tile_idx in range(GUP_N_TILES):
        dp_load_dst_lst.append(nl.ndarray((TILE_SIZE, H_tile_size), dtype=inps.down_proj_weight.dtype, buffer=nl.sbuf))
    for H_tile1024_idx in nl.sequential_range(h_i_upper):
        actual_H_tile_size = min(H_tile_size, dims.H - H_tile_size * H_tile1024_idx)
        num_h_tiles = div_ceil(actual_H_tile_size, PSUM_SIZE)
        down_scale = nl.ndarray((TILE_SIZE, num_h_tiles, PSUM_SIZE), dtype=nl.float32, buffer=nl.sbuf)
        for h_tile_idx in range(num_h_tiles):
            num_psum_elems = min(PSUM_SIZE, dims.H - (PSUM_SIZE * h_tile_idx + H_tile_size * H_tile1024_idx))
            elem_offset = PSUM_SIZE * h_tile_idx + H_tile_size * H_tile1024_idx
            nisa.dma_copy(dst=down_scale[0:1, h_tile_idx, 0:num_psum_elems],
                          src=inps.down_proj_scale.ap(pattern=[[dims.H, 1], [dims.H, 1], [1, num_psum_elems]],
                                                      offset=elem_offset, scalar_offset=block_expert,
                                                      indirect_dim=0))
            for channel_bank_idx in range(4):
                nisa.nc_stream_shuffle(
                    src=down_scale[0:1, h_tile_idx, :],
                    dst=down_scale[nl.ds(DVE_CHANNELS_PER_BANK * channel_bank_idx, DVE_CHANNELS_PER_BANK), h_tile_idx, :],
                    shuffle_mask=[0] * DVE_CHANNELS_PER_BANK)
        dp_weights = load_down_proj_weight_shard_intermediate_H_tile(
            inps.down_proj_weight, block_expert, cfg, dims.NUM_SHARDS, shard_id, H_tile_size, H_tile1024_idx,
            dp_load_dst=dp_load_dst_lst)
        down_proj_lst = []
        for h_idx in range(num_h_tiles):
            down_proj_h_lst = []
            for b_idx in range(dims.NUM_B_TILES):
                down_proj_h_lst.append(nl.ndarray((TILE_SIZE, PSUM_SIZE), dtype=nl.float32, buffer=nl.psum))
            down_proj_lst.append(down_proj_h_lst)
        for B_tile_idx in range(dims.NUM_B_TILES):
            for h_j in range(num_h_tiles):
                num_h_elems = min(PSUM_SIZE, dims.H - (H_tile_size * H_tile1024_idx + PSUM_SIZE * h_j))
                for i_i in range(GUP_N_TILES):
                    num_i_elems = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_i)
                    nisa.nc_matmul(
                        dst=down_proj_lst[h_j][B_tile_idx][0:TILE_SIZE, 0:num_h_elems],
                        stationary=intermediate_states[i_i][0:num_i_elems,
                                                            TILE_SIZE * B_tile_idx:TILE_SIZE * B_tile_idx + TILE_SIZE],
                        moving=dp_weights[i_i].ap(pattern=[[H_tile_size, num_i_elems], [1, num_h_elems]],
                                                  offset=PSUM_SIZE * h_j))
                h0 = H_tile_size * H_tile1024_idx + PSUM_SIZE * h_j
                nisa.tensor_tensor(dst=block_new_lst[B_tile_idx][0:TILE_SIZE, h0:h0 + num_h_elems],
                                   data1=down_proj_lst[h_j][B_tile_idx][0:TILE_SIZE, 0:num_h_elems],
                                   data2=down_scale[0:TILE_SIZE, h_j, 0:num_h_elems], op=nl.multiply)
    N_B_TILES_OFFSET = dims.NUM_B_TILES_SHARDED * shard_id
    for b_shard_tile_idx in range(dims.NUM_B_TILES_SHARDED):
        nisa.sendrecv(src=block_new_lst[b_shard_tile_idx + dims.NUM_B_TILES_SHARDED * (1 - shard_id)][0:TILE_SIZE,
                                                                                                    0:dims.H],
                      dst=block_new_lnc_recv_sbuf_lst[b_shard_tile_idx][0:TILE_SIZE, 0:dims.H],
                      send_to_rank=(1 - shard_id), recv_from_rank=(1 - shard_id), pipe_id=0)
        nisa.tensor_tensor(data1=block_new_lst[b_shard_tile_idx + N_B_TILES_OFFSET][0:TILE_SIZE, 0:dims.H],
                           data2=block_new_lnc_recv_sbuf_lst[b_shard_tile_idx][0:TILE_SIZE, 0:dims.H], op=nl.add,
                           dst=block_new_lnc_recv_sbuf_lst[b_shard_tile_idx][0:TILE_SIZE, 0:dims.H])
    for b_shard_tile_idx in range(dims.NUM_B_TILES_SHARDED):
        nisa.tensor_tensor(data1=block_new_lnc_recv_sbuf_lst[b_shard_tile_idx][0:TILE_SIZE, 0:dims.H],
                           data2=block_old[b_shard_tile_idx + N_B_TILES_OFFSET][0:TILE_SIZE, 0:dims.H], op=nl.add,
                           dst=block_new_lnc_recv_sbuf_lst[b_shard_tile_idx][0:TILE_SIZE, 0:dims.H])
    return block_new_lnc_recv_sbuf_lst


def _xq_block(block_hidden_states, H, B, compute_dtype=None, is_quant=False):
    """W8A8 activation of a block (replaces transpose_hidden_states_allocated): per 128-row tile, the decode's lane
    quantization (_quant_lane_to_packed: per row and H half, amax = max(max, -min), s = max(amax, 1e-12) / 240,
    xq = e4m3(x * (1 / s))) on the token-major rows, then PE transposes (fp8 rows stationary x fp8 identity moving,
    exact) into the decode's [128 (h0), K = H / 128, B] layout (H row = 128 k + h0, as nkilib's hidden^T), and the
    row scales as [128, B] fp32 tiles (s[b] on every partition; ones^T @ diag(s) on the PE) for the PSUM drain.
    Returns (xq, [rs_lane0, rs_lane1])."""
    NB = B // TILE_SIZE
    K = H // TILE_SIZE
    Hh = H // 2
    assert H % (2 * PSUM_SIZE) == 0 and B % TILE_SIZE == 0 and B <= PSUM_SIZE
    fi = _sb((TILE_SIZE, TILE_SIZE))
    nisa.iota(dst=fi, pattern=[[1, TILE_SIZE]], offset=0, channel_multiplier=0)
    pi = _sb((TILE_SIZE, 1))
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    eye = _sb((TILE_SIZE, TILE_SIZE))
    nisa.tensor_scalar(dst=eye, data=fi, op0=nl.equal, operand0=pi)
    eye8 = _sb((TILE_SIZE, TILE_SIZE), nl.float8_e4m3)
    nisa.tensor_copy(dst=eye8, src=eye)
    ones = _sb((TILE_SIZE, TILE_SIZE))
    nisa.memset(dst=ones, value=1.0)
    xq = _sb((TILE_SIZE, K, B), nl.float8_e4m3)
    rs = [_sb((TILE_SIZE, B)) for _ in range(2)]
    rs_ps = [nl.ndarray((TILE_SIZE, B), dtype=F32, buffer=nl.psum) for _ in range(2)]
    G = PSUM_SIZE // B  # k tiles a PSUM bank (fp32)
    q8s = []
    for b in range(NB):
        x = block_hidden_states[b]
        q8 = _sb((TILE_SIZE, H), nl.float8_e4m3)
        for lane in range(2):
            cols = x[0:TILE_SIZE, lane * Hh:(lane + 1) * Hh]
            hi = _sb((TILE_SIZE, 1))
            lo = _sb((TILE_SIZE, 1))
            nisa.tensor_reduce(dst=hi, op=nl.maximum, data=cols, axis=1)
            nisa.tensor_reduce(dst=lo, op=nl.minimum, data=cols, axis=1)
            amax = _sb((TILE_SIZE, 1))
            nisa.scalar_tensor_tensor(dst=amax, data=lo, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=hi)
            sc = _sb((TILE_SIZE, 1))
            nisa.tensor_scalar(dst=sc, data=amax, op0=nl.maximum, operand0=1e-12, op1=nl.multiply,
                               operand1=1.0 / FP8_MAX)
            inv = _sb((TILE_SIZE, 1))
            nisa.reciprocal(dst=inv, data=sc)
            nisa.tensor_scalar(dst=q8[0:TILE_SIZE, lane * Hh:(lane + 1) * Hh], data=cols, op0=nl.multiply,
                               operand0=inv)
            dg = _sb((TILE_SIZE, TILE_SIZE))
            nisa.tensor_scalar(dst=dg, data=eye, op0=nl.multiply, operand0=sc)
            nisa.nc_matmul(dst=rs_ps[lane][0:TILE_SIZE, b * TILE_SIZE:(b + 1) * TILE_SIZE], stationary=ones,
                           moving=dg, is_stationary_onezero=True)
        q8s.append(q8)
    for lane in range(2):
        nisa.tensor_copy(dst=rs[lane], src=rs_ps[lane])
    for k0 in range(0, K, G):
        g = min(G, K - k0)
        tp = nl.ndarray((TILE_SIZE, G, B), dtype=F32, buffer=nl.psum)
        for j in range(g):
            for b in range(NB):
                k = k0 + j
                nisa.nc_matmul(dst=tp[0:TILE_SIZE, j, b * TILE_SIZE:(b + 1) * TILE_SIZE],
                               stationary=q8s[b][0:TILE_SIZE, k * TILE_SIZE:(k + 1) * TILE_SIZE], moving=eye8)
        nisa.tensor_copy(dst=xq[0:TILE_SIZE, k0:k0 + g, 0:B], src=tp[0:TILE_SIZE, 0:g, 0:B])
    return xq, rs


def _gu_w8a8(inps, block_expert, act, shard_id, dims, cfg, gup_scale=None, **_kw):
    """Gate / up W8A8 double_row (the decode's gate_up_projection act_q path, in this kernel's [I, B] orientation:
    weights [128, 2, <=128 I] fp8 stationary, xq [128, 2, B] fp8 moving, H tiles 2c, 2c + 1 a matmul), one PSUM
    accumulator per H lane; drain g = w[i] (P0 rs0[b] + P1 rs1[b]) into nkilib's [2][1][GUP_N_TILES] fp32 tiles, then
    nkilib's clamps."""
    xq, rs = act
    B = dims.B
    GUP_N_TILES = div_ceil(dims.I_TP_sharded, TILE_SIZE)
    h_inner_tripcount = PSUM_SIZE // TILE_SIZE
    h_outer_tripcount = dims.H // PSUM_SIZE
    lane_h = h_outer_tripcount // 2
    res = []
    for gate_or_up in range(2):
        i_lst = []
        for i_tile_idx in range(GUP_N_TILES):
            i_lst.append(nl.ndarray((TILE_SIZE, B), dtype=nl.float32, buffer=nl.sbuf))
        res.append([i_lst])
    if cfg.fuse_gate_and_up_load:
        gup_weights = load_gate_up_proj_weights_shard_intermediate(
            0, inps.gate_up_proj_weight, block_expert, cfg, dims.NUM_SHARDS, shard_id, load_dst=None)
    for gate_or_up in range(2):
        if not cfg.fuse_gate_and_up_load:
            gup_weights = load_gate_up_proj_weights_shard_intermediate(
                gate_or_up, inps.gate_up_proj_weight, block_expert, cfg, dims.NUM_SHARDS, shard_id, None)
        w_idx = gate_or_up if cfg.fuse_gate_and_up_load else 0
        for i_tile_idx in range(GUP_N_TILES):
            i_start = TILE_SIZE * i_tile_idx
            num_i_tile = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_tile_idx)
            ps = [nl.ndarray((TILE_SIZE, B), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
            for h_outer_idx in range(h_outer_tripcount):
                lane = h_outer_idx // lane_h
                for c in range(h_inner_tripcount // 2):
                    k0 = h_outer_idx * h_inner_tripcount + 2 * c
                    nisa.nc_matmul(
                        dst=ps[lane][0:num_i_tile, 0:B],
                        stationary=gup_weights[h_outer_idx][0:TILE_SIZE, 2 * c:2 * c + 2, w_idx,
                                                            i_start:i_start + num_i_tile],
                        moving=xq[0:TILE_SIZE, k0:k0 + 2, 0:B],
                        perf_mode=nisa.matmul_perf_mode.double_row)
            ws = gup_scale[i_tile_idx][gate_or_up]
            dst = res[gate_or_up][0][i_tile_idx]
            t1 = _sb((TILE_SIZE, B))
            if num_i_tile < TILE_SIZE:  # nkilib's drain writes all 128 rows (0 scale past the shard): keep them finite
                nisa.memset(dst=dst, value=0.0)
            nisa.scalar_tensor_tensor(dst=dst[0:num_i_tile, 0:B], data=ps[0][0:num_i_tile, 0:B], op0=nl.multiply,
                                      operand0=ws[0:num_i_tile, 0:1], op1=nl.multiply, operand1=rs[0][0:num_i_tile, 0:B])
            nisa.scalar_tensor_tensor(dst=t1[0:num_i_tile, 0:B], data=ps[1][0:num_i_tile, 0:B], op0=nl.multiply,
                                      operand0=ws[0:num_i_tile, 0:1], op1=nl.multiply, operand1=rs[1][0:num_i_tile, 0:B])
            nisa.tensor_tensor(dst=dst[0:num_i_tile, 0:B], data1=dst[0:num_i_tile, 0:B], data2=t1[0:num_i_tile, 0:B],
                               op=nl.add)
    _gu_clamp(res, dims, cfg, 1, GUP_N_TILES, B)
    return res


_VARIANTS = {}


def moe_kernel_variant(mode: int):
    """dsv41_moe_kernel with the routed experts' weight path `mode` (0: the shipped kernel itself; 1: W8MIX; 2: W8A8).
    A variant is a separate jit kernel (own trace / cache entry): the shipped kernel body and _one_block_q as function
    copies over a globals dict whose _W8 is (mode,) (no shared mutable state: the two LNC programs trace concurrently
    in the simulator)."""
    if mode == 0:
        return dsv41_moe_kernel
    if mode not in _VARIANTS:
        import types

        g = dict(globals())
        g["_W8"] = (mode,)
        for fn in (_gu_fn, _dn_fn, _hT_fn, _one_block_q):
            g[fn.__name__] = types.FunctionType(fn.__code__, g, fn.__name__, fn.__defaults__)
        body = dsv41_moe_kernel.func
        k = types.FunctionType(body.__code__, g, f"dsv41_moe_kernel_w8m{mode}", body.__defaults__)
        k.__qualname__ = k.__name__
        k.__annotations__ = dict(body.__annotations__)
        _VARIANTS[mode] = nki.jit(k)
    return _VARIANTS[mode]


# DSV41PF_BL_SPLIT=1: block_list_kernel's tpti scatter writes E SEPARATE tensors
# (one per local expert) instead of one, so the E indirect scatters of a tile are not ordered behind each other by the
# write-after-write tracking on the single tpti (measured: ~380 DMA_INDIRECT a core, each behind an EVENT_SEMAPHORE, 2.4 us
# apart, 1.46 ms a layer at T = 16384); tpti = elementwise max over the E tensors (XLA).
# Same values by construction: slot(t, e) = base_e + (rank of t among e's routed tokens in token order) - the in-tile ranks
# are the exact PE prefix sums of the 0/1 mask m = (aff != 0) plus the running column totals (fp32-exact below 2^24), so two
# different tokens of one expert get different slots; base_e = start_e * B with start_e = cumsum of ceil(cnt_e / B), so
# expert ranges [base_e, base_e + cnt_e) do not overlap. aff[t, e] is ONE entry per (token, expert) (layer.py: the sum over
# the 6 route slots with loc == e), so a token that names expert e twice in its routes still has one slot. Each tpti_e is
# -1 everywhere except its own expert's written slots, so max_e gives exactly the single-tensor tpti (-1 where no expert
# wrote). Order of the -1 fill vs the scatters: per tensor, as today (fill DMAs, core_barrier(tpti_e), then its scatters).
BL_SPLIT = _os.environ.get("DSV41PF_BL_SPLIT", "1") == "1"


@nki.jit
def block_list_split_kernel(aff, base, nslots: int):
    """block_list_kernel with one output tensor per local expert (see BL_SPLIT): -> E x tpti_e [nslots, 1] i32."""
    T, E = aff.shape
    assert T % _P == 0 and nslots % (2 * _P) == 0
    pid = nl.program_id(0)
    sync_inputs(aff, base)
    outs = [nl.ndarray((nslots, 1), dtype=I32, buffer=nl.shared_hbm, name=f"moe_tpti_e{e}") for e in range(E)]
    half = nslots // 2
    W = min(half // _P, 2048)
    neg = _sb((_P, W), I32)
    nisa.memset(dst=neg, value=-1)
    for e in range(E):
        for c0 in range(0, half // _P, W):
            w = min(W, half // _P - c0)
            nisa.dma_copy(dst=outs[e].ap(pattern=[[half // _P, _P], [1, w]], offset=pid * half + c0),
                          src=neg[0:_P, 0:w], name=f"bls_neg{e}_{c0}")
        nisa.core_barrier(outs[e], (0, 1))
    fi = _sb((_P, _P))
    nisa.iota(dst=fi, pattern=[[1, _P]], offset=0, channel_multiplier=0)
    pi = _sb((_P, 1))
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    U = _sb((_P, _P), nl.bfloat16)
    nisa.tensor_scalar(dst=U, data=fi, op0=nl.greater_equal, operand0=pi)
    ones = _sb((_P, _P), nl.bfloat16)
    nisa.memset(dst=ones, value=1.0)
    run = _sb((_P, E))
    nisa.dma_copy(dst=run, src=base.ap(pattern=[[0, _P], [1, E]], offset=0), name="bls_base")
    nisa.tensor_scalar(dst=run, data=run, op0=nl.add, operand0=-1.0)
    BIGF = float(1 << 24)
    for i in range(T // _P):
        a = _sb((_P, E))
        nisa.dma_copy(dst=a, src=aff.ap(pattern=[[E, _P], [1, E]], offset=i * _P * E), name=f"bls_a{i}")
        m = _sb((_P, E), nl.bfloat16)
        nisa.tensor_scalar(dst=m, data=a, op0=nl.not_equal, operand0=0.0)
        tot = nl.ndarray((_P, E), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=tot, stationary=ones, moving=m)
        if i % 2 == pid:
            pre = nl.ndarray((_P, E), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(dst=pre, stationary=U, moving=m)
            pos = _sb((_P, E))
            nisa.tensor_tensor(dst=pos, data1=pre, data2=run, op=nl.add)
            mf = _sb((_P, E))
            nisa.tensor_copy(dst=mf, src=m)
            nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=-BIGF)
            nisa.tensor_tensor(dst=pos, data1=pos, data2=mf, op=nl.multiply)
            nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=BIGF)
            pos_i = _sb((_P, E), I32)
            nisa.tensor_copy(dst=pos_i, src=pos)
            tid = _sb((_P, 1), I32)
            nisa.iota(dst=tid, pattern=[[0, 1]], offset=i * _P, channel_multiplier=1)
            for e in range(E):
                nisa.dma_copy(dst=outs[e].ap(pattern=[[1, _P], [1, 1]], offset=0, vector_offset=pos_i[0:_P, e:e + 1],
                                             indirect_dim=0),
                              src=tid, oob_mode=nisa.oob_mode.skip, name=f"bls_s{i}_{e}")
        nisa.tensor_tensor(dst=run, data1=run, data2=tot, op=nl.add)
    for e in range(E):
        nisa.core_barrier(outs[e], (0, 1))
    return tuple(outs)


def _bl_split(aff, base, nslots):
    """tpti [nslots] i32 = max over the E per-expert tensors of block_list_split_kernel (each -1 outside its slots)."""
    from dsv41pf.kernels import LNC, _wrap

    outs = _wrap("block_list_split", block_list_split_kernel)[LNC](aff.float().contiguous(), base, nslots)
    return torch.stack([o.view(nslots) for o in outs], 0).amax(0)
