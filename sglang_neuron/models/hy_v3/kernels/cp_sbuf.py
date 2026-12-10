# SPDX-License-Identifier: Apache-2.0
"""The DCP decode collectives of nkilib's attention_block_tkg on SBUF (``SGLANG_NEURON_HY3_CP_SBUF``).

nkilib stages every CP collective of a decode layer through shared HBM: the Q heads' all_gather before attention,
then the softmax stats' all_gather and the output's all_to_all after it (attention_block_tkg_sharding). Each one is
an SBUF -> HBM copy, the collective between HBM buffers and an HBM -> SBUF copy, on every layer's critical path. NKI's
all_gather takes SBUF tensors directly (2D, one free dimension, gathered on dim 1), so:

``SGLANG_NEURON_HY3_CP_SBUF=qso`` (off by default):

* the Q all_gather (one Q head per rank, nkilib's ``q_heads == 1`` path) runs SBUF to SBUF;
* so does the stats all_gather of the output merge. Each core of the logical NeuronCore gathers the stats of its own
  batch rows, which are the only ones it reads;
* the output's all_to_all (NKI has no SBUF all_to_all) becomes an SBUF all_reduce of every head's scaled partial,
  from which each rank keeps its own head with a one-hot of its DCP rank (``CTX["onehot"]``, [1, CP] fp32, a kernel
  input set by the caller during the trace). Each core reduces its own batch rows, then the two cores swap halves
  (``sendrecv``) so both hold every row for the output projection. Before NKI 0.8 (Neuron SDK 2.34) a
  batch-sharded bucket keeps nkilib's merge, whose one collective per rank runs through shared HBM: NKI 0.7 paired
  ``sendrecv`` calls across ranks by pipe id, and on a PD decode under load a request joining the batch garbled
  rows 4-7. NKI 0.8 pairs them by program order (its release notes), and the SBUF merge is clean there.

install() swaps nkilib's two CP collective functions before the decode trace; any shape nkilib's own path would take differently
(q_heads > 1) goes to the original."""

import os

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

MODE = os.environ.get("SGLANG_NEURON_HY3_CP_SBUF", "").strip().lower()
_MODES = ("", "0", "qso")
CTX = {}


def _nki_at_least(major: int, minor: int) -> bool:
    try:
        v = tuple(int(x) for x in nki.__version__.split("+")[0].split(".")[:2])
    except (AttributeError, ValueError):
        return False
    return v >= (major, minor)


# the batch-sharded SBUF output merge: only where sendrecv pairs by program order (NKI 0.8, Neuron SDK 2.34)
SHARDED_SBUF_MERGE = _nki_at_least(0, 8)
_orig = {}


def _cp_input_sbuf(Q_tkg_sb, q_heads, d_head, CP, B, S_tkg, replica_group, sbm):
    if q_heads != 1:
        return _orig["input"](Q_tkg_sb, q_heads, d_head, CP, B, S_tkg, replica_group, sbm)
    dtype = Q_tkg_sb.dtype
    gathered = sbm.alloc_stack((d_head, CP * B * S_tkg), dtype=dtype, buffer=nl.sbuf)
    ncc.all_gather(dsts=[gathered], srcs=[Q_tkg_sb], replica_group=replica_group, collective_dim=1)
    # rank-major (d, H, B, S) -> nkilib's (d, B, H, S)
    out = sbm.alloc_stack((d_head, B * CP * S_tkg), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_copy(out.reshape((d_head, B, CP, S_tkg)),
                     gathered.reshape((d_head, CP, B, S_tkg)).rearrange(("d", "H", "B", "S"), ("d", "B", "H", "S"), {}))
    return out


def _cp_output_sbuf(attn_sb, softmax_max, softmax_sum, CP, B, q_heads, d_head, S_tkg, replica_group, sbm,
                    max_negated=True, atp=None, TC=None, collective_mode=None):
    from nkilib.experimental.transformer import attention_block_tkg_sharding as sh

    onehot = CTX.get("onehot")
    if q_heads != 1 or onehot is None or collective_mode != sh.CPCollectiveMode.ALL_TO_ALL:
        return _orig["output"](attn_sb, softmax_max, softmax_sum, CP, B, q_heads, d_head, S_tkg, replica_group, sbm,
                               max_negated=max_negated, atp=atp, TC=TC, collective_mode=collective_mode)
    H = CP  # heads attended: q_heads (1) x CP
    dtype = attn_sb.dtype
    BQS = B * H * S_tkg
    BQS_local = atp.s_active_bqh if atp is not None else BQS
    if BQS_local < BQS and not SHARDED_SBUF_MERGE:
        # LNC batch sharding (a decode bucket of 8 rows or more): each core holds only its own rows, and an SBUF
        # collective is each core's own, so the cores of one rank would meet other ranks' cores in an order nothing
        # fixes; under load (a PD decode's KV transfers landing) a core reduced another core's rows and corrupted
        # them. nkilib's merge runs one collective per rank through shared HBM.
        return _orig["output"](attn_sb, softmax_max, softmax_sum, CP, B, q_heads, d_head, S_tkg, replica_group, sbm,
                               max_negated=max_negated, atp=atp, TC=TC, collective_mode=collective_mode)
    B_local = BQS_local // (H * S_tkg)
    pid = atp.bs_prg_id if atp is not None else 0
    sharded = BQS_local < BQS

    # steps 1-3 of nkilib's merge (stats gather, correction, scale), the scaled rows kept in SBUF
    scaled = _scaled_rows_sbuf(attn_sb, softmax_max, softmax_sum, CP, B, H, d_head, S_tkg, BQS, BQS_local, dtype,
                               replica_group, sbm, max_negated, atp, TC, B_local, pid)  # [d, B_local*H*S] fp32

    red = sbm.alloc_stack((d_head, BQS_local), dtype=nl.float32, buffer=nl.sbuf)
    ncc.all_reduce(dsts=[red], srcs=[scaled], replica_group=replica_group, op=nl.add)

    # this rank's head: sum_h onehot[h] * red[:, b, h, s]
    oh = sbm.alloc_stack((d_head, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=oh, src=onehot.ap(pattern=[[0, d_head], [1, H]], offset=0))
    mine = sbm.alloc_stack((d_head, B_local * S_tkg), dtype=nl.float32, buffer=nl.sbuf)
    tmp = sbm.alloc_stack((d_head, B_local * S_tkg), dtype=nl.float32, buffer=nl.sbuf)
    red4 = red.reshape((d_head, B_local, H, S_tkg))
    nisa.tensor_scalar(dst=mine.reshape((d_head, B_local, S_tkg)), data=red4[:, :, 0, :], op0=nl.multiply,
                       operand0=oh[:, 0:1])
    for h in nl.static_range(1, H):
        nisa.tensor_scalar(dst=tmp.reshape((d_head, B_local, S_tkg)), data=red4[:, :, h, :], op0=nl.multiply,
                           operand0=oh[:, h:h + 1])
        nisa.tensor_tensor(dst=mine, data1=mine, data2=tmp, op=nl.add)

    out = sbm.alloc_stack((d_head, B * S_tkg), dtype=dtype, buffer=nl.sbuf)
    w = B_local * S_tkg
    if not sharded:
        nisa.tensor_copy(dst=out, src=mine)
        return out
    other = 1 - pid
    send = sbm.alloc_stack((d_head, w), dtype=nl.float32, buffer=nl.sbuf)
    recv = sbm.alloc_stack((d_head, w), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=send, src=mine)
    nisa.sendrecv(src=send, dst=recv, send_to_rank=other, recv_from_rank=other, pipe_id=0)
    nisa.tensor_copy(dst=out[:, pid * w:(pid + 1) * w], src=mine)
    nisa.tensor_copy(dst=out[:, other * w:(other + 1) * w], src=recv)
    return out


def _scaled_rows_sbuf(attn_sb, softmax_max, softmax_sum, CP, B, H, d_head, S_tkg, BQS, BQS_local, dtype,
                      replica_group, sbm, max_negated, atp, TC, B_local, pid):
    """The rank's scaled partial of its rows, [d, B_local * H * S] fp32 (bf16-rounded as nkilib's), with the stats
    gathered SBUF to SBUF."""
    from nkilib.core.utils.kernel_helpers import div_ceil
    from nkilib.experimental.transformer import attention_block_tkg_sharding as sh

    stats_shape = softmax_max.shape
    s_tile, n_tiles = stats_shape
    if BQS_local < BQS:
        n_tiles = div_ceil(BQS_local, TC.p_max)
        stats_shape = (s_tile, n_tiles)
    w = 2 * n_tiles
    local = sbm.alloc_stack((s_tile, w), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(local[:, :n_tiles], softmax_max[:, :n_tiles])
    nisa.tensor_copy(local[:, n_tiles:], softmax_sum[:, :n_tiles])
    allst = sbm.alloc_stack((s_tile, CP * w), dtype=nl.float32, buffer=nl.sbuf)
    ncc.all_gather(dsts=[allst], srcs=[local], replica_group=replica_group, collective_dim=1)

    reduce_max = nl.minimum if max_negated else nl.maximum
    gmax = sbm.alloc_stack(stats_shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(gmax, allst[:, 0:n_tiles])
    for r in nl.static_range(1, CP):
        nisa.tensor_tensor(dst=gmax, data1=gmax, data2=allst[:, r * w:r * w + n_tiles], op=reduce_max)
    local_corr = sbm.alloc_stack(stats_shape, dtype=nl.float32, buffer=nl.sbuf)
    if max_negated:
        nisa.tensor_tensor(dst=local_corr, data1=gmax, data2=local[:, :n_tiles], op=nl.subtract)
    else:
        nisa.tensor_tensor(dst=local_corr, data1=local[:, :n_tiles], data2=gmax, op=nl.subtract)
    nisa.activation(dst=local_corr, op=nl.exp, data=local_corr, scale=1.0)
    gsum = sbm.alloc_stack(stats_shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(gsum, value=0.0)
    for r in nl.static_range(CP):
        corr = sbm.alloc_stack(stats_shape, dtype=nl.float32, buffer=nl.sbuf)
        if max_negated:
            nisa.tensor_tensor(dst=corr, data1=gmax, data2=allst[:, r * w:r * w + n_tiles], op=nl.subtract)
        else:
            nisa.tensor_tensor(dst=corr, data1=allst[:, r * w:r * w + n_tiles], data2=gmax, op=nl.subtract)
        nisa.activation(dst=corr, op=nl.exp, data=corr, scale=1.0)
        nisa.tensor_tensor(dst=corr, data1=corr, data2=allst[:, r * w + n_tiles:(r + 1) * w], op=nl.multiply)
        nisa.tensor_tensor(dst=gsum, data1=gsum, data2=corr, op=nl.add)
    recip = sbm.alloc_stack(stats_shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(recip, gsum)
    scale_tiles = sbm.alloc_stack(stats_shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=scale_tiles, data1=local_corr, data2=recip, op=nl.multiply)
    batp = sh._BroadcastParams.from_bqs(BQS_local, TC.p_max) if BQS_local != atp.s_active_bqh else atp
    scale = sbm.alloc_stack((d_head, BQS_local), dtype=nl.float32, buffer=nl.sbuf)
    sh._s_active_bqh_tile_transpose_broadcast(scale_tiles, scale, batp, TC)
    src = attn_sb[:, pid * BQS_local:pid * BQS_local + BQS_local] if BQS_local < BQS else attn_sb
    scaled_bf = sbm.alloc_stack((d_head, BQS_local), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=scaled_bf, data1=src, data2=scale, op=nl.multiply)
    scaled = sbm.alloc_stack((d_head, BQS_local), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=scaled, src=scaled_bf)
    return scaled


def install():
    """Swap nkilib's CP collectives for the SBUF ones of MODE (idempotent; no-op when MODE is off)."""
    if MODE not in _MODES:
        raise ValueError(f"SGLANG_NEURON_HY3_CP_SBUF={MODE!r}: expected qso (or unset)")
    if MODE in ("", "0") or _orig:
        return
    from nkilib.experimental.transformer import attention_block_tkg as abt
    from nkilib.experimental.transformer import attention_block_tkg_sharding as sh

    _orig["input"] = abt._CP_attention_input_collectives
    abt._CP_attention_input_collectives = _cp_input_sbuf
    _orig["output"] = abt._CP_attention_output_collectives
    abt._CP_attention_output_collectives = _cp_output_sbuf


def wants_onehot() -> bool:
    return MODE == "qso"
