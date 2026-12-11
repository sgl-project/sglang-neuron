"""Single-call decode step (Hy4 hy4_megakernel_dfly order): DSpark drafter first, from the device carry of the
previous call (io_main_hidden, its kept rows' window slots and bonus token t_a from the host), writing io_drafts;
then the target GK on verify rows [t_a, drafts] built on the device (rows_device: ids, embeddings, engram windows),
40 layers + head + sampling. The host reads the tokens and the drafts once (rank-0 canonical), accepts, and builds
the next call's positional inputs.

Arguments: the target GK's (dsv41_gk) with row_host_ids / row_didx / row_tails / embed_shard instead of x_shard /
eng_win, the drafter's per-step inputs prefixed dk_ (dk_dwin_slot, dk_x_shard, dk_bwin_slot, dk_bwin_mask, dk_cos_m,
dk_sin_m, dk_cos_b, dk_sin_b, dk_t_a), its weights under their names (MoE prefixed d: dgamma_all ..), dwin_cache,
io_drafts, and the drafter's top-k as d_top_k.
Returns the target's outputs + (io_drafts, dwin_cache).
"""

import inspect

from dsv41gk.nk import reset_trace_names

from .dspark import dsv41_dspark_kernel
from .dsv41_gk import dsv41_decode_giga_kernel_trn2

_TARGET = dsv41_decode_giga_kernel_trn2.func
_T_PARAMS = set(inspect.signature(_TARGET).parameters)
_D_PARAMS = list(inspect.signature(dsv41_dspark_kernel).parameters)
_D_STEP = ("dwin_slot", "x_shard", "bwin_slot", "bwin_mask", "cos_m", "sin_m", "cos_b", "sin_b", "t_a")
_D_MOE = ("gamma_all", "router_w_all", "router_b_all", "rgu_w_all", "rgu_s_all", "rd_w_all", "rd_s_all", "sgu_w_all",
          "sgu_s_all", "sd_w_all", "sd_s_all")


def dsv41_step_kernel(**kw):
    reset_trace_names()
    dk = {}
    for p in _D_PARAMS:
        if p == "_reset":
            continue
        if p == "main_hidden":
            dk[p] = kw["io_main_hidden"]
        elif p in _D_STEP:
            dk[p] = kw["dk_" + p]
        elif p in _D_MOE:
            dk[p] = kw["d" + p]
        elif p == "top_k":
            dk[p] = kw["d_top_k"]
        elif p == "debug_trace":
            dk[p] = False
        elif p in kw:
            dk[p] = kw[p]
    drafts, dwin = dsv41_dspark_kernel(**dk, _reset=False)
    tk = {p: kw[p] for p in _T_PARAMS if p in kw and p != "io_drafts"}
    outs = _TARGET(**tk, io_drafts=drafts, _reset=False)
    return tuple(outs) + (drafts, dwin)
