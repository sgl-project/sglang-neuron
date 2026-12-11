# SPDX-License-Identifier: Apache-2.0
"""dsv41cp FFN sublayer (S2): mlp_block(W, L, cfg, h, pre, st, comm, kern, t) -> (h, pre_next).

THE MATH is dsv41pf.layer.ffn_block's (validated against the CPU reference in the old engine's accuracy suite): mHC
front (mixes + Sinkhorn, pre, ffn_norm), the gate (fp32 scores, sqrt-softplus + noaux bias, top-6, route_scale),
act_quant, the routed experts (row-FP8 e4m3 codes, fp32 row scales; swiglu limit 10; act_quant of the intermediate),
the shared expert (bf16 exact dequant, TP4 intermediate shard), mHC post.

THE COLLECTIVES are Hy4 prefill_cp.layer.mlp_block's, on the residual rows (L.residual_rows(n, rank), R = n / 64):
  route on the R rows -> world all-gather of x (act-quantized bf16) / chosen weights / expert ids (rank-major = the
  world order) -> this rank's 6 experts over all n rows (aff [n, 6]: the chosen weight where the id is local) ->
  fp32 world reduce-scatter (each rank its R rows) + the shared expert's TP reduce-scatter. Hy4 feeds the shared
  expert a TP all-gather of x; here its input (this CP index's Q = 4R rows) is the slice [4cR, 4cR + Q) of the
  world-gathered x (the same bytes, one collective fewer). No all-to-all.

EXPERTS: EP64 (rank r owns [6r, 6r+6)), in the decode GK's store ($DSV41_STORE/moe, dsv41gk/store_moe.py):
routed_gate_up_weights [6, H, 2, I] / routed_down_weights [6, I, H] trn2-E4M3 bytes (|v| <= 192, so the same bytes
as e4m3fn) with fp32 power-of-two output-row scales, byte-identical to dsv41pf.weights.fp4_rowfp8
(tests_cp/check_store_moe.py). store_expert_weights() maps them zero-copy (np.load mmap) into W's moe_* keys, so one
resident copy can serve the prefill and the decode.

st keys: "real" [R] fp32 (1: position < P), "expert0" [1] i64 (= rank * 6), "ident" i64 arange(>= max(R, 256)),
"moe_ovf" int32 [40, 3] (stats), "cp_row0" [1] i64 (= 4 c R; derived from expert0 when absent), optional
"moe_hot". W[L] keys: hc_ffn_fn / _scale / _base, ffn_norm, gate_w [5120, 384] fp32, gate_b, moe_gu / moe_gu_s /
moe_dn / moe_dn_s, sh_w1 / sh_w3 / sh_w2 (dsv41pf.weights.layer_weights; experts from the store).
Kernels (kern.extras): route, shared_mlp; kern.moe (NKI block list + expert kernel), as the old engine."""
from __future__ import annotations

import numpy as np
import torch

from dsv41cp import paths as _paths
from dsv41pf import layer as LY
from dsv41pf.weights import E_LOCAL

STORE = _paths.store() + "/moe"


def mlp_block(W, L, cfg, h, pre, st, comm, kern, t, dbg=None):
    """FFN sublayer of layer L on this rank's residual rows (h [R, 4, 5120] bf16, pre [R, 4] fp32) -> (h, pre_next)."""
    if "cp_row0" not in st and not comm.single:
        R = h.shape[0]
        rank = torch.div(st["expert0"].reshape(1).to(torch.int64), E_LOCAL, rounding_mode="trunc")
        st = dict(st, cp_row0=torch.div(rank, comm.tp, rounding_mode="trunc") * (comm.tp * R))
    if dbg is not None:  # (DSV41CP_DBG) FFN internals into the list dbg
        return LY.ffn_block(W, L, cfg, h, pre, st, comm, kern, t, dbg=dbg)
    return LY.ffn_block(W, L, cfg, h, pre, st, comm, kern, t)


def store_expert_weights(store: str, L: int, rank: int, device=None) -> dict:
    """This rank's routed experts of layer L from the decode store, as W keys (zero-copy views on the host):
    moe_gu [6, 5120, 2, 2304] e4m3fn, moe_gu_s [6, 1, 4608] fp32 (w1 scales | w3 scales), moe_dn [6, 2304, 5120]
    e4m3fn, moe_dn_s [6, 1, 5120] fp32."""
    d = f"{store}/L{L}/rank{rank:02d}"
    ld = lambda n: torch.from_numpy(np.load(f"{d}/{n}.npy", mmap_mode="r"))  # noqa: E731 (read-only mmap view)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # non-writable numpy views: never written
        gu, gus = ld("routed_gate_up_weights"), ld("routed_gate_up_weights_scale")
        dn, dns = ld("routed_down_weights"), ld("routed_down_weights_scale")
    E = gu.shape[0]
    out = {"moe_gu": gu.view(torch.float8_e4m3fn), "moe_gu_s": gus.reshape(E, 1, -1),
           "moe_dn": dn.view(torch.float8_e4m3fn), "moe_dn_s": dns.reshape(E, 1, -1)}
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out


def layer_ffn_weights(ck, L: int, rank: int, cfg: dict, store: str = STORE, tp: int = 4) -> dict:
    """W[L]'s FFN keys for `rank`: the dense parts from the checkpoint (dsv41pf.weights) and the experts from the
    store (no FP4 conversion at load)."""
    from dsv41pf.weights import TP, bf16T, dense

    t = rank % tp
    iq = 2304 // tp
    p = f"layers.{L}."
    f32 = lambda n: ck.get(n).float()  # noqa: E731
    W = {"ffn_norm": f32(p + "ffn_norm.weight"),
         "hc_ffn_fn": f32(p + "hc_ffn_fn").t().contiguous(), "hc_ffn_base": f32(p + "hc_ffn_base"),
         "hc_ffn_scale": f32(p + "hc_ffn_scale")}
    f = p + "ffn."
    W["gate_w"] = ck.get(f + "gate.weight").float().t().contiguous()
    W["gate_b"] = f32(f + "gate.bias")
    sh = f + "shared_experts."
    W["sh_w1"] = bf16T(dense(ck, sh + "w1")[t * iq:(t + 1) * iq])
    W["sh_w3"] = bf16T(dense(ck, sh + "w3")[t * iq:(t + 1) * iq])
    W["sh_w2"] = bf16T(dense(ck, sh + "w2")[:, t * iq:(t + 1) * iq])
    W.update(store_expert_weights(store, L, rank))
    assert TP == tp
    return W
