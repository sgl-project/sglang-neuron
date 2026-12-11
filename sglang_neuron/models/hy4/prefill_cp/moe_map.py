# SPDX-License-Identifier: Apache-2.0
"""The block list of a weights-outer routed-expert kernel: each local expert's routed tokens in consecutive blocks.

``blockwise_mapping(aff [T, E], B)`` -> (token_position_to_id [N B] int32, block_to_expert [N] int32, conditions [N]
int32). Expert e's routed tokens (in token order) fill ``ceil(count_e / B)`` consecutive blocks after the blocks of the
experts before it; an empty position holds -1; ``conditions`` is 1 for the active blocks (a prefix) and
``block_to_expert`` does not decrease (the tail's inactive blocks keep the last expert). ``N = T min(k, E) / B + E``
bounds the blocks of any routing in which a token picks at most ``top_k`` local experts."""

from __future__ import annotations

import torch


def blockwise_mapping(aff, B: int, top_k: int = 0):
    T, E = aff.shape
    n = T * (min(top_k, E) if top_k else E) // B + E
    routed = aff > 0
    count = routed.sum(0)
    nbe = (count + B - 1) // B
    start = torch.cumsum(nbe, 0) - nbe
    ar = torch.arange(T, device=aff.device)
    if aff.device.type != "cpu" and T % 128 == 0:
        # each expert's routed tokens in order: the compaction kernel (GpSimd nonzero_with_count a row)
        from sglang_neuron.backend.stack import wrap_nki
        from sglang_neuron.models.hy4.kernels.decode_compact import decode_compact
        from sglang_neuron.utils.hardware_config import get_logical_nc_config

        order, _ = wrap_nki(decode_compact)[get_logical_nc_config()](
            routed.t().contiguous().to(torch.float32), ar.to(torch.int32)[None, :].expand(E, T).contiguous(),
            cap=T, pad_row=0)
        order = order.to(torch.int64)
    else:
        order = torch.argsort((~routed).to(torch.int32) * T + ar[:, None], dim=0).t()
    b = torch.arange(n, device=aff.device)
    owns = (b[:, None] >= start[None, :]) & (nbe[None, :] > 0)
    be = torch.where(owns, torch.arange(E, device=aff.device)[None, :], torch.full_like(owns, -1, dtype=torch.int64))
    be = be.amax(1).clamp(min=0)
    pos = (b - start[be])[:, None] * B + torch.arange(B, device=aff.device)[None, :]
    live = (b < nbe.sum())[:, None] & (pos >= 0) & (pos < count[be][:, None])
    tok = order.reshape(-1)[be[:, None] * T + pos.clamp(min=0, max=T - 1)]
    tok = torch.where(live, tok, torch.full_like(tok, -1))
    cond = (b < nbe.sum()).to(torch.int32)
    return tok.reshape(-1).to(torch.int32), be.to(torch.int32), cond


def _cumsum_rows(x):
    """Inclusive cumulative sum over dim 0 of a small [E, 1] tensor, as one triangular matmul (fp32)."""
    e = x.shape[0]
    tri = torch.tril(torch.ones(e, e, dtype=torch.float32, device=x.device))
    return (tri @ x.to(torch.float32)).to(torch.int64)


try:  # the nkilib subkernels as jit kernels, made at import (not inside a trace)
    import nki as _nki
    from nkilib.core.subkernels.find_nonzero_indices import find_nonzero_indices as _fnz
    from nkilib.core.subkernels.indexed_flatten import indexed_flatten as _iflat

    _FNZ, _IFLAT = _nki.jit()(_fnz), _nki.jit()(_iflat)
except Exception:  # noqa: BLE001 -- a host without the NKI DSL: blockwise_mapping only
    _FNZ = _IFLAT = None


def blockwise_mapping_nki(aff, B: int, top_k: int = 0):
    """blockwise_mapping with nkilib's find_nonzero_indices (each expert's routed tokens, in order) and
    indexed_flatten (the token list laid out at each expert's first block): the same three outputs."""
    from sglang_neuron.backend.stack import wrap_nki

    T, E = aff.shape
    k = min(top_k, E) if top_k else E
    mask = (aff > 0).to(torch.float32)
    chunk = min(T, 16384)
    f_len = min(128, T // 16)
    zero = torch.zeros(1, dtype=torch.int32, device=aff.device)
    indices, count = wrap_nki(_FNZ)[2](input_tensor=mask, col_start_id=zero, n_cols=E,
                                                                  chunk_size=chunk)
    nbe = ((count.to(torch.int64) + B - 1) // B).reshape(E, 1)
    n = min(-(-(T * k - (E - 1)) // B) + E - 1, T * k)
    incl = _cumsum_rows(nbe)
    excl = torch.cat([torch.zeros(1, 1, dtype=incl.dtype, device=aff.device), incl[:-1]], 0)
    tpti = wrap_nki(_IFLAT)[2](input_tensor=indices, f_len=f_len, output_len=n * B + T,
                                                   row_offsets=(excl * (B // f_len)).reshape(-1).to(torch.int32),
                                                   row_offsets_start=zero, padding_val=-1)[:n * B]
    b = torch.arange(n, device=aff.device, dtype=torch.int64)
    b2e = (b[None, :] >= excl[1:]).sum(0)
    cond = (tpti.view(n, B) != -1).any(1).to(torch.int32)
    return tpti.to(torch.int32), b2e.to(torch.int32), cond


def blockwise_mapping_nki_tp(aff, B: int, top_k: int, tp_gather, tp_max, t):
    """blockwise_mapping_nki with the work split over the TP group: TP rank ``t`` (int64 tensor [1]) finds the routed
    tokens of its E / TP experts, the counts are all-gathered (``tp_gather(x, dim)``), each rank lays out its own
    experts' tokens (-1 elsewhere) and one MAX all-reduce (``tp_max(x)``) merges the layouts."""
    from sglang_neuron.backend.stack import wrap_nki

    T, E = aff.shape
    k = min(top_k, E) if top_k else E
    tp = 4
    ek = E // tp
    mask = (aff > 0).to(torch.float32)
    chunk = min(T, 16384)
    f_len = min(128, T // 16)
    col0 = (t.reshape(1).to(torch.int32) * ek).to(torch.int32)
    indices, count_l = wrap_nki(_FNZ)[2](input_tensor=mask, col_start_id=col0, n_cols=ek, chunk_size=chunk)
    count = tp_gather(count_l.reshape(-1).contiguous(), 0)  # [E]
    nbe = ((count.to(torch.int64) + B - 1) // B).reshape(E, 1)
    n = min(-(-(T * k - (E - 1)) // B) + E - 1, T * k)
    incl = _cumsum_rows(nbe)
    excl = torch.cat([torch.zeros(1, 1, dtype=incl.dtype, device=aff.device), incl[:-1]], 0)
    part = wrap_nki(_IFLAT)[2](input_tensor=indices, f_len=f_len, output_len=n * B + T,
                               row_offsets=(excl * (B // f_len)).reshape(-1).to(torch.int32),
                               row_offsets_start=col0, padding_val=-1)[:n * B].contiguous()
    tpti = tp_max(part)
    b = torch.arange(n, device=aff.device, dtype=torch.int64)
    b2e = (b[None, :] >= excl[1:]).sum(0)
    cond = (tpti.view(n, B) != -1).any(1).to(torch.int32)
    return tpti.to(torch.int32), b2e.to(torch.int32), cond
