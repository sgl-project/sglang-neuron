# SPDX-License-Identifier: Apache-2.0
"""The Ergo kernels as torch-traceable calls (``backend.stack.wrap_nki``), the GLM-5.2 ops/gk_decode.py pattern.

Each ``@nki.jit`` wrapper takes the kernel's tensors, its meshes as tuples of rank tuples (rebuilt as ReplicaGroups
inside the trace: a ReplicaGroup is not a value a torch graph can carry) and its static values, reinterprets the MX
weight words the host holds as int32 as uint32 (serve/weights.py), and calls the hardware-validated kernel unchanged:

- ``segment``: kernels/layer.ergo_segment with ``serve=True`` (4 layers of one 16384-token chunk, or of the small
  program's 8192-token chunk 0, the decode caches
  written in place: the chunk's global K / V into page ptab[c] of the paged stores, its local tails checkpoint into
  page ptab[c] of the page-attached tails pool [48, NPAGE, 2, 512, 128], which the kernel takes as 5-D: tails_paged);
- ``first_token``: decode/first.ergo_first_token (the greedy next token after a prompt's last chunk);
- ``decode_step``: decode/step.ergo_dec_step over layers 0..63 with the device head (greedy ids), paged: the step's
  page tables ``ptab`` [R MAXC, 1] and the static NS = MAXC x 1024; ``moe_tp`` the expert-TP routed experts
  (``SGLANG_NEURON_ERGO_DECODE_MOE=tp``).

The NKI compile cache keys on a wrapper's source and arguments, not on the kernels it calls, so every call passes
``layout.kernel_digest()`` (``_VENDOR_DIGEST``): editing a kernel file compiles again. The wrappers return the
kernel's outputs as they are; the caches among them alias their inputs (the kernels write them in place).
"""
from __future__ import annotations

import nki
import nki.language as nl
from nki.collectives import ReplicaGroup as _ReplicaGroup

from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.models.ergo.decode.first import ergo_first_token
from sglang_neuron.models.ergo.decode.step import ergo_dec_step
from sglang_neuron.models.ergo.kernels.layer import ergo_segment
from sglang_neuron.models.ergo.serve import layout as L

_VENDOR_DIGEST = L.kernel_digest()
_MESHES = L.meshes()


def _u32(t):
    """The MX weight words, held as int32 (MXFP8) / int16 (MXFP4) by torch, as the uint32 / uint16 x4 words the
    kernels take (same bytes; kernels/mx_common.w_x4)."""
    if t is not None and t.dtype == nl.int32:
        return t.view(nl.uint32)
    if t is not None and t.dtype == nl.int16:
        return t.view(nl.uint16)
    return t


def _group(ranks):
    return _ReplicaGroup([list(g) for g in ranks])


@nki.jit
def _segment_wrapper(h, rinfo, cos, sin, s_attn_norm, s_post_attn_norm, s_ffn_norm, s_post_ffn_norm, s_gres_attn,
                     s_gres_ffn, s_wqkv, s_qn, s_kn, s_wo, s_gate, s_router_bias, s_sh_up, s_sh_dn, s_sh_scale, s_gid,
                     s_up_w, s_up_s, s_dn_w, s_dn_s, s_esc, d_up, d_dn, kst, vst, tails, kr, vr, ptab,
                     dev_ranks: tuple = (), head_ranks: tuple = (), world_ranks: tuple = (), dense_first: int = 0,
                     T: int = 16384, C: int = 32768, CT: int = 0, rsf: float = 2.8284271247461903, eps: float = 1e-12,
                     Cap: int = 0, resume: int = 0, vendor_digest: str = ""):
    """Trace-time adapter of ergo_segment (serve=True; resume: the resume program, T in RESUME_TS)."""
    del vendor_digest
    return ergo_segment(h, rinfo, cos, sin, s_attn_norm, s_post_attn_norm, s_ffn_norm, s_post_ffn_norm, s_gres_attn,
                        s_gres_ffn, s_wqkv, s_qn, s_kn, s_wo, s_gate, s_router_bias, s_sh_up, s_sh_dn, s_sh_scale,
                        s_gid, _u32(s_up_w), s_up_s, _u32(s_dn_w), s_dn_s, s_esc, d_up, d_dn, kst, vst, tails,
                        kr=kr, vr=vr, ptab=ptab, dev=_group(dev_ranks), head=_group(head_ranks),
                        world=_group(world_ranks),
                        dense_first=bool(dense_first), T=T, C=C, CT=CT, rsf=rsf, eps=eps, serve=True, Cap=Cap,
                        resume=bool(resume))


@nki.jit
def _first_wrapper(h, rinfo, final_norm, w_head, bones, dev_ranks: tuple = (), world_ranks: tuple = (),
                   T: int = 16384, eps: float = 1e-12, vendor_digest: str = ""):
    """Trace-time adapter of ergo_first_token."""
    del vendor_digest
    return ergo_first_token(h, rinfo, final_norm, w_head, bones, dev=_group(dev_ranks), world=_group(world_ranks),
                            T=T, eps=eps)


@nki.jit
def _step_wrapper(h, rinfo, am, kdst, ridx, gslot, own, lsrc, cos, sin, tcol, cbias, bones, w_attn_norm,
                  w_post_attn_norm, w_ffn_norm, w_post_ffn_norm, w_gres_attn, w_gres_ffn, w_wqkv, w_qn, w_kn, w_wo,
                  w_gate, w_router_bias, w_sh_up, w_sh_dn, w_sh_scale, w_gid, w_up_w, w_up_s, w_dn_w, w_dn_s, w_esc,
                  d_up, d_dn, kst, vst, kr, vr, rpos, final_norm, w_head, ptab, dev_ranks: tuple = (),
                  head_ranks: tuple = (), world_ranks: tuple = (), R: int = 1, S: int = 1, NS: int = 0,
                  rsf: float = 2.8284271247461903, eps: float = 1e-12, moe_tp: int = 0, vendor_digest: str = ""):
    """Trace-time adapter of ergo_dec_step over every layer (L0 0, L1 64) with the device head, paged (ptab, NS)."""
    del vendor_digest
    return ergo_dec_step(h, rinfo, am, kdst, ridx, gslot, own, lsrc, cos, sin, tcol, cbias, bones, w_attn_norm,
                         w_post_attn_norm, w_ffn_norm, w_post_ffn_norm, w_gres_attn, w_gres_ffn, w_wqkv, w_qn, w_kn,
                         w_wo, w_gate, w_router_bias, w_sh_up, w_sh_dn, w_sh_scale, w_gid, _u32(w_up_w), w_up_s,
                         _u32(w_dn_w), w_dn_s, w_esc, d_up, d_dn, kst, vst, kr, vr, rpos, final_norm=final_norm,
                         w_head=w_head, ptab=ptab, dev=_group(dev_ranks), head=_group(head_ranks),
                         world=_group(world_ranks), L0=0, L1=64, R=R, S=S, rsf=rsf, eps=eps, ret_state=True, NS=NS,
                         moe_tp=bool(moe_tp))


# lnc=1: the kernels are traced at grid[1] on the 128 physical cores
_wrapped_segment = wrap_nki(_segment_wrapper)
_wrapped_first = wrap_nki(_first_wrapper)
_wrapped_step = wrap_nki(_step_wrapper)


def segment(h, rinfo, cos, sin, weights: list, d_up, d_dn, caches: dict, ptab, *, dense_first: bool, ct: int,
            rsf: float, eps: float, T: int = L.CHUNK, safe: bool = False):
    """One 4-layer segment of a T-token chunk (``ptab`` [>= max(MAXC, CT), 1] int32 the request's page table;
    ``caches`` kst, vst, kr, vr and the tails pool; T = 8192: the small program, h's rows 64.. padding; T in RESUME_TS
    at a tier >= 1: the resume program, a span from rinfo's start, rows T / 128.. padding): (out [128, H] fp32, flag [1, 1] int32, kst,
    vst, tails, kr, vr). ``safe``: the MoE capacity no routing can pass (layout.safe_moe_capacity; the safe span)."""
    if int(T) not in (L.CHUNK, L.SMALL_T) + L.RESUME_TS:
        raise ValueError(f"a {T}-token segment: the serving chunks are {L.CHUNK}, {L.SMALL_T} and the resume "
                         f"spans {L.RESUME_TS}")
    return _wrapped_segment[1](
        h, rinfo, cos, sin, *weights, d_up, d_dn, caches["kst"], caches["vst"], caches["tails"], caches["kr"],
        caches["vr"], ptab,
        _MESHES["dev"], _MESHES["head"], _MESHES["world"], int(bool(dense_first)), int(T),
        L.safe_moe_capacity(T) if safe else L.prefill_moe_capacity(T),
        int(ct), float(rsf), float(eps), L.PREFILL_DISPATCH_CAP, int(L.is_resume(T, ct)), _VENDOR_DIGEST)


def first_token(h, rinfo, final_norm, w_head, bones, *, eps: float):
    """The greedy next token after the chunk whose last segment output is ``h``: ids [2, 1] int32, row 0 the token."""
    return _wrapped_first[1](h, rinfo, final_norm, w_head, bones, _MESHES["dev"], _MESHES["world"], L.CHUNK,
                             float(eps), _VENDOR_DIGEST)


def decode_step(h, rinfo, meta: dict, consts: dict, stacks: list, d_up, d_dn, caches: dict, final_norm, w_head, *,
                rows: int, ns: int, rsf: float, eps: float, moe_tp: bool = False):
    """One decode step of ``rows`` requests x 1 token over every layer (``meta["ptab"]`` [rows MAXC, 1], ``ns`` = MAXC
    x 1024; ``moe_tp``: the expert-TP routed experts, decode/moe_tp.py): (out, flag, ids [rows, 1] int32, kst, vst,
    kr, vr)."""
    return _wrapped_step[1](
        h, rinfo, meta["am"], meta["kdst"], meta["ridx"], meta["gslot"], meta["own"], meta["lsrc"], meta["cos"],
        meta["sin"], consts["tcol"], consts["cbias"], consts["bones"], *stacks, d_up, d_dn, caches["kst"],
        caches["vst"], caches["kr"], caches["vr"], meta["rpos"], final_norm, w_head, meta["ptab"], _MESHES["dev"],
        _MESHES["head"], _MESHES["world"], int(rows), 1, int(ns), float(rsf), float(eps), int(bool(moe_tp)),
        _VENDOR_DIGEST)
