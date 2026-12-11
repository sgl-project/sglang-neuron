"""NkiComm: layer.Comm with the collectives as NKI kernels (kernels/coll_kernels.py). Engine hook: DSV41PF_NKI_COLL=1
(engine.py builds NkiComm instead of Comm). Same call signatures and results as Comm (XLA funcol); see
tests/test_coll.py for the bit-exactness / timing checks.

DSV41PF_NKI_COLL_OPS (comma list): which collectives go to NKI: tp_ag, tp_rs, world_ag, world_rs, + fused forms win,
comb, multi, cache; the rest stay XLA. No all-to-all of any kind (all-to-all collectives are not used on trn2). DSV41PF_NKI_COLL_ISSUE (both | p0), DSV41PF_NKI_COLL_STAGE (direct | copy).
"""
from __future__ import annotations

import os

import torch

from dsv41pf.layer import Comm

LNC = 2
_W = {}


def _k(name, inplace=False):
    if name not in _W:
        from torch_neuronx.nki_hop import wrap_nki

        from dsv41pf.kernels import coll_kernels as K

        _W[name] = wrap_nki(getattr(K, name), alias_outputs_in_place=inplace)
    return _W[name][LNC]


def cells_tp(world, tp=4):
    return tuple(tuple(range(c * tp, (c + 1) * tp)) for c in range(world // tp))


def cells_world(world):
    return (tuple(range(world)),)


def _tag(op, x):
    return f"cc_{op}_" + "x".join(str(s) for s in x.shape) + "_" + str(x.dtype).replace("torch.", "")


class NkiComm(Comm):
    """Comm whose collectives run as NKI kernels (world = len(world cells); TP groups = consecutive 4 ranks)."""

    def __init__(self, tp_pg=None, cp_pg=None, world_pg=None, tp=4, world=64, ops=None, issue=None, stage=None):
        super().__init__(tp_pg, cp_pg, world_pg, tp)
        self.world_n = world
        self.ctp, self.cworld = cells_tp(world, tp), cells_world(world)
        ops = ops if ops is not None else os.environ.get("DSV41PF_NKI_COLL_OPS",
                                                         "tp_ag,tp_rs,world_ag,world_rs")
        self.ops = set(filter(None, ops.split(","))) if isinstance(ops, str) else set(ops)
        self.issue = issue or os.environ.get("DSV41PF_NKI_COLL_ISSUE", "both")
        self.stage = stage or os.environ.get("DSV41PF_NKI_COLL_STAGE", "direct")

    # -- generic -----------------------------------------------------------------------------------------------------
    def _ag(self, cells, x, op):
        shp = x.shape
        x2 = x.reshape(shp[0], -1).contiguous()
        y = _k("all_gather_kernel")(x2, cells=cells, tag=_tag(op, x2), issue=self.issue, stage=self.stage)
        return y.view(-1, *shp[1:])

    def _rs(self, cells, x, op):
        shp = x.shape
        x2 = x.reshape(shp[0], -1).contiguous()
        y = _k("reduce_scatter_kernel")(x2, cells=cells, tag=_tag(op, x2), issue=self.issue, stage=self.stage)
        return y.view(-1, *shp[1:])

    # -- Comm API ----------------------------------------------------------------------------------------------------
    def tp_gather(self, x, dim=0):
        if "tp_ag" not in self.ops or dim % x.dim() != 0:
            return super().tp_gather(x, dim)
        return self._ag(self.ctp, x, "tpag")

    def world_gather(self, x, dim=0):
        if "world_ag" not in self.ops or dim % x.dim() != 0:
            return super().world_gather(x, dim)
        if x.dtype == torch.bool:
            return super().world_gather(x, dim)
        return self._ag(self.cworld, x, "wag")

    def tp_scatter(self, x):
        if "tp_rs" not in self.ops:
            return super().tp_scatter(x)
        return self._rs(self.ctp, x, "tprs")

    def world_scatter(self, x):
        if "world_rs" not in self.ops:
            return super().world_scatter(x)
        return self._rs(self.cworld, x, "wrs")

    # -- fused forms (used by layer.py hooks when present) -----------------------------------------------------------
    def window_gather(self, prior, kv):
        """cat(prior [128, W], world_gather(kv)) in one kernel."""
        if "world_ag" not in self.ops or "win" not in self.ops:
            return torch.cat([prior, self.world_gather(kv, 0)], 0)
        return _k("window_gather_kernel")(prior.contiguous(), kv.contiguous(), cells=self.cworld,
                                         tag=_tag("win", kv), issue=self.issue)

    def world_gather_pair(self, a, b):
        """(world_gather(a, 0), world_gather(b, 0)) as ONE all-gather of the column-packed pair (the MoE routes: w
        [R, 6] fp32 + idx [R, 6] i32; the runtime rejects coalesced gathers). Operands travel as 4-byte bit patterns
        (exact)."""
        if "world_ag" not in self.ops or "multi" not in self.ops:
            return self.world_gather(a, 0), self.world_gather(b, 0)
        a2, b2 = (x.reshape(x.shape[0], -1).contiguous().view(torch.int32) for x in (a, b))
        ya, yb = _k("all_gather_pack_kernel")(a2, b2, cells=self.cworld, tag=_tag("wagp", a2) + "_" + _tag("", b2))
        return ya.view(a.dtype).view(-1, *a.shape[1:]), yb.view(b.dtype).view(-1, *b.shape[1:])

    def gather_into_caches(self, ck, ik, comp, idxk, slots):
        """comp.index_put_((slots,), world_gather(ck)); idxk.index_put_((slots,), world_gather(ik)) in one kernel
        (one coalesced gather + in-kernel indirect row scatter, in place)."""
        if "world_ag" not in self.ops or "cache" not in self.ops:
            comp.index_put_((slots,), self.world_gather(ck, 0))
            idxk.index_put_((slots,), self.world_gather(ik, 0))
            return
        _k("gather_into_caches_kernel", inplace=True)(ck.contiguous(), ik.contiguous(), comp, idxk,
                                                      slots.to(torch.int32).contiguous(), cells=self.cworld,
                                                      tag=_tag("cache", ck) + f"_{comp.shape[0]}")

    def moe_combine(self, y, ys):
        """rb(world_scatter(y) + tp_scatter(ys)) [R, D] bf16 in one kernel."""
        if "world_rs" not in self.ops or "comb" not in self.ops:
            from dsv41pf.quant import rb

            return rb(self.world_scatter(y) + self.tp_scatter(ys))
        return _k("rs_add_bf16_kernel")(y.float().contiguous(), ys.float().contiguous(), world_cells=self.cworld,
                                       tp_cells=self.ctp, tag=_tag("comb", y), issue=self.issue)
