"""store_dspark.py: weight store of the DSpark drafter (checkpoint mtp.0 .. mtp.2), layouts of dspark.py.

<store>/common/  d_attn_norm [3, H] f32, d_q_norm [3, 1280], d_kv_norm [3, 512], d_hc_{attn,ffn}_fn [3, 24, 4H],
                 d_hc_{attn,ffn}_aff [3, 2, 24], main_norm_w [H], d_norm_w [1, H], markov_embed [V, 256] bf16
<store>/q<q>/    d_w1 [3, 2, 128, 40, 224], d_wq_b [3, 2, 128, 10, 4096], d_sinks [3, 2, 8], d_wo_a [3, 2, 128, 32, 1024],
                 d_wo_b [3, 2, 128, 8, 5120], main_proj [2, 128, 120, 640]   (bf16, the two lanes of rank-in-chip q)
<store>/rank<r>/ markov_head_t [256, 2020] bf16, MoE (128 experts, 2 a rank; shared TP64 padded to 128):
                 gamma_all [3, 1, H] bf16, router_w_all [3, H, 128] bf16, router_b_all [3, 1, 128] f32,
                 rgu_w_all [3, 2, H, 2, I] u8, rgu_s_all [3, 2, 2, I] f32, rd_w_all [3, 2, I, H] u8, rd_s_all [3, 2, H],
                 sgu_w_all [3, 1, H, 2, 128] u8, sgu_s_all [3, 1, 2, 128], sd_w_all [3, 1, 128, H] u8, sd_s_all [3, 1, H]
CLI: python -m dsv41gk.store_dspark <store> [--workers 16]
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import store_attn as SA
from . import store_moe as SM

H, I, LANES = 5120, 2304, 8
E_D, EL_D = 128, 2
V_S = 2020


def _moe_rank(args):
    store, rank = args
    torch.set_num_threads(4)
    out = {k: [] for k in ("gamma_all", "router_w_all", "router_b_all", "rgu_w_all", "rgu_s_all", "rd_w_all",
                           "rd_s_all", "sgu_w_all", "sgu_s_all", "sd_w_all", "sd_s_all")}
    for j in range(3):
        p = f"mtp.{j}.ffn."
        out["gamma_all"].append(SM.get(f"mtp.{j}.ffn_norm.weight").float().numpy().astype(SM.BF16).reshape(1, H))
        out["router_w_all"].append(np.ascontiguousarray(SM.get(p + "gate.weight").float().numpy().T).astype(SM.BF16))
        out["router_b_all"].append(SM.get(p + "gate.bias").float().numpy().reshape(1, E_D).astype(np.float32))
        gu = np.empty((EL_D, H, 2, I), np.uint8); gus = np.empty((EL_D, 2, I), np.float32)
        dn = np.empty((EL_D, I, H), np.uint8); dns = np.empty((EL_D, H), np.float32)
        for k in range(EL_D):
            e = rank * EL_D + k
            q_ = f"{p}experts.{e}."
            for c, wn in enumerate(("w1", "w3")):
                w, s = SM.fp4_to_rowfp8(SM.get(q_ + wn + ".weight"), SM.get(q_ + wn + ".scale"), q_ + wn)
                gu[k, :, c, :] = w.T
                gus[k, c] = s
            w, s = SM.fp4_to_rowfp8(SM.get(q_ + "w2.weight"), SM.get(q_ + "w2.scale"), q_ + "w2")
            dn[k] = w.T
            dns[k] = s
        out["rgu_w_all"].append(gu); out["rgu_s_all"].append(gus); out["rd_w_all"].append(dn); out["rd_s_all"].append(dns)
        deq = {wn: SM.fp8_block_dequant(SM.get(p + f"shared_experts.{wn}.weight"), SM.get(p + f"shared_experts.{wn}.scale"))
               for wn in ("w1", "w2", "w3")}
        width, ipad = I // 64, 128
        sl = slice((rank % 64) * width, (rank % 64 + 1) * width)
        sgu = np.zeros((1, H, 2, ipad), np.uint8); sgus = np.ones((1, 2, ipad), np.float32)
        for c, wn in enumerate(("w1", "w3")):
            w, s, _ = SM.rowfp8_pow2(deq[wn][sl])
            sgu[0, :, c, :width] = w.T
            sgus[0, c, :width] = s
        sdn = np.zeros((1, ipad, H), np.uint8)
        w, s, _ = SM.rowfp8_pow2(deq["w2"][:, sl])
        sdn[0, :width] = w.T
        out["sgu_w_all"].append(sgu); out["sgu_s_all"].append(sgus); out["sd_w_all"].append(sdn)
        out["sd_s_all"].append(s.reshape(1, H))
    d = Path(store) / f"rank{rank}"
    d.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        arr = np.stack(v)
        np.save(d / f"{k}.npy", arr.view(np.uint16) if arr.dtype.name == "bfloat16" else arr)
    return rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    st = Path(a.store)
    st.mkdir(parents=True, exist_ok=True)
    man = {}
    torch.set_num_threads(32)
    # ---- attention lanes (window-only: no w2)
    lanes = [SA.layer_lane_tensors_prefix(f"mtp.{j}.attn.") for j in range(3)]
    for q in range(4):
        d = st / f"q{q}"
        for name in ("w1", "wq_b", "sinks", "wo_a", "wo_b"):
            arr = torch.stack([torch.stack([lanes[j][name][2 * q], lanes[j][name][2 * q + 1]]) for j in range(3)])
            SA.save(d, "d_" + name, SA.f32(arr) if name == "sinks" else SA.bf16(arr), "f32" if name == "sinks" else "bf16", man)
    Wm = SA.deq("mtp.0.main_proj")  # [5120, 15360]
    for q in range(4):
        SA.save(st / f"q{q}", "main_proj", SA.bf16(torch.stack([SA.kmajor(Wm[l * 640:(l + 1) * 640].t()) for l in (2 * q, 2 * q + 1)])),
                "bf16", man)
    c = st / "common"
    SA.save(c, "d_attn_norm", SA.f32(torch.stack([SA.get(f"mtp.{j}.attn_norm.weight") for j in range(3)])), "f32", man)
    SA.save(c, "d_q_norm", SA.f32(torch.stack([SA.get(f"mtp.{j}.attn.q_norm.weight") for j in range(3)])), "f32", man)
    SA.save(c, "d_kv_norm", SA.f32(torch.stack([SA.get(f"mtp.{j}.attn.kv_norm.weight") for j in range(3)])), "f32", man)
    for sub in ("attn", "ffn"):
        SA.save(c, f"d_hc_{sub}_fn", SA.f32(torch.stack([SA.get(f"mtp.{j}.hc_{sub}_fn") for j in range(3)])), "f32", man)
        affs = []
        for j in range(3):
            sc, base = SA.get(f"mtp.{j}.hc_{sub}_scale").float(), SA.get(f"mtp.{j}.hc_{sub}_base").float()
            affs.append(torch.stack([torch.cat([sc[0].repeat(4), sc[1].repeat(4), sc[2].repeat(16)]), base]))
        SA.save(c, f"d_hc_{sub}_aff", SA.f32(torch.stack(affs)), "f32", man)
    SA.save(c, "main_norm_w", SA.f32(SA.get("mtp.0.main_norm.weight")), "f32", man)
    SA.save(c, "d_norm_w", SA.f32(SA.get("mtp.2.norm.weight").view(1, H)), "f32", man)
    SA.save(c, "markov_embed", SA.bf16(SA.get("mtp.2.markov_head.embed.weight")), "bf16", man)
    mh = SA.get("mtp.2.markov_head.head.weight")  # [V, 256]
    for r in range(64):
        SA.save(st / f"rank{r}", "markov_head_t", SA.bf16(mh[r * V_S:(r + 1) * V_S].t()), "bf16", man)
    json.dump(man, open(st / "manifest.json", "w"), indent=0)
    import multiprocessing as mp
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:  # fork after torch deadlocks
        for r in ex.map(_moe_rank, [(str(st), r) for r in range(64)]):
            print("moe rank", r, flush=True)
    print("STORE_DSPARK_DONE", flush=True)


if __name__ == "__main__":
    main()
