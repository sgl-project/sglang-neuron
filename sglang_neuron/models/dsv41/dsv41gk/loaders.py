"""Weight / cache loaders and kernel argument lists of the DSv4.1 decode GK (moved here from tests/gk_runner.py, which
re-exports them): per-rank resident tensors from the stores (load_static: target weights + caches sized by ctx,
load_dspark: drafter), the kernels' positional argument names (STEP / WEIGHTS / CACHES, D_*), the replica groups, and
make_shim (the nki.jit wrapper binding names, scalars and groups; tests/mrank.py keeps its own copy for unit cases)."""
import importlib
import json
import os
import sys

from dsv41gk import paths as _paths

STORE = _paths.store()
RANKS, ROWS, H = 64, 8, 5120


def groups():
    return {"chip_group": [list(range(4 * c, 4 * c + 4)) for c in range(16)],
            "ep_group": [list(range(RANKS))], "tp_group": [list(range(RANKS))],
            "vocab_group": [list(range(RANKS))]}


def load_static(rank: int, ctx: int, layers: int):
    import numpy as np
    import torch
    sys.path.insert(0, os.environ.get("DSV41_SRC") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from dsv41gk import store_moe

    man = json.load(open(f"{STORE}/attn/manifest.json"))

    def ld(sub, name):
        a = np.load(f"{STORE}/attn/{sub}/{name}.npy", mmap_mode="r")
        t = torch.from_numpy(np.ascontiguousarray(a))
        return t.view(torch.bfloat16) if man[f"{sub}/{name}"]["dtype"] == "bf16" else t

    q = rank % 4
    t = {}
    for n in ("attn_norm", "q_norm", "kv_norm", "comp_norm", "idx_wk_t", "idx_k_norm", "idx_wq_b", "hc_attn_fn",
              "hc_attn_aff", "hc_ffn_fn", "hc_ffn_aff", "eng_qkw", "norm_w"):
        t[n] = ld("common", n)
    for n in ("w1", "w2_r2", "w2_r1", "w2_ix", "wq_b", "sinks", "wo_a", "wo_b", "eng_wkv"):
        t[n] = ld(f"q{q}", n)
    if os.environ.get("DSV41_ATTN_FP8", "1") == "1":  # store_attn_fp8: e4m3 codes + output-column scales
        sub = os.environ.get("DSV41_ATTN_FP8_LAYERS")  # debug bisect: FP8 on a layer range only (bf16 kept too)
        for n in ("w1", "wq_b", "wo_a", "wo_b"):
            codes = torch.from_numpy(np.ascontiguousarray(np.load(f"{STORE}/attn_fp8/q{q}/{n}.npy", mmap_mode="r")))
            if sub:
                t[n + "_q"] = codes
            else:
                t[n] = codes
            t[n + "_s"] = torch.from_numpy(np.ascontiguousarray(np.load(f"{STORE}/attn_fp8/q{q}/{n}_s.npy", mmap_mode="r")))
    t["lm_head_t"] = ld("head", f"rank{rank}")
    t["vocab_base"] = torch.tensor([[rank * 2020]], dtype=torch.int32)
    names = {"gamma": "gamma_all", "router_weights": "router_w_all", "router_bias": "router_b_all",
             "routed_gate_up_weights": "rgu_w_all", "routed_gate_up_weights_scale": "rgu_s_all",
             "routed_down_weights": "rd_w_all", "routed_down_weights_scale": "rd_s_all",
             "shared_gate_up_weights": "sgu_w_all", "shared_gate_up_weights_scale": "sgu_s_all",
             "shared_down_weights": "sd_w_all", "shared_down_weights_scale": "sd_s_all"}
    per = [store_moe.load_rank(f"{STORE}/moe", L, rank, 64, 128) for L in range(layers)]
    for k, kn in names.items():
        arr = np.stack([np.asarray(p[k]) for p in per])
        is_bf16 = arr.dtype.name == "bfloat16"
        tt = torch.from_numpy(arr.view(np.uint16) if is_bf16 else arr)
        if is_bf16:
            tt = tt.view(torch.bfloat16)
        t[kn] = tt
    t["shared_affinities"] = torch.ones(128, 1, dtype=torch.bfloat16)
    t["rank_id"] = torch.tensor([[rank]], dtype=torch.int32).view(torch.uint32)
    t["shared_rank_id"] = torch.zeros(1, 1, dtype=torch.int32).view(torch.uint32)
    from dsv41gk import sampling as smp  # per-row sampling tables (column hash / pad bias of this rank's shard)
    ch, cb = smp.column_tables(rank, 2020, 129280)
    t["smp_colhash"] = torch.from_numpy(ch)
    t["smp_colbias"] = torch.from_numpy(cb)
    nc2, nc1 = ctx // 2, ctx
    t["win_cache"] = torch.zeros(layers, 136, 512, dtype=torch.bfloat16)
    t["comp_r2"] = torch.zeros(3, nc2 + 1, 512, dtype=torch.bfloat16)  # + the null key row (attn_core)
    t["comp_r1"] = torch.zeros(nc1 + 1, 512, dtype=torch.bfloat16)
    if "idx" in os.environ.get("DSV41_KV_FP8", ""):  # FP8 index-key records (contract v1; dsv41gk.indexer IDXK_FP8)
        if os.environ.get("DSV41_KV_FP8_PAIR", "1") == "1":  # contract v1.1 pair tiles, 2-byte typed (dma_transpose)
            sp = 1 if os.environ.get("DSV41_IDXW_DGE", "hw") == "hw" else 0  # + a spare tile (host.IDX_SPARE_TILE)
            t["idxk_r2"] = torch.zeros(3, nc2 // 16 + sp, 66 * 16, dtype=torch.bfloat16)
            t["idxk_r1"] = torch.zeros(nc1 // 32 + sp, 66 * 32, dtype=torch.bfloat16)
        else:
            t["idxk_r2"] = torch.zeros(3, nc2 // 16, 132 * 16, dtype=torch.uint8)
            t["idxk_r1"] = torch.zeros(nc1 // 32, 132 * 32, dtype=torch.uint8)
    else:
        t["idxk_r2"] = torch.zeros(3, nc2, 128, dtype=torch.bfloat16)
        t["idxk_r1"] = torch.zeros(nc1, 128, dtype=torch.bfloat16)
    if os.environ.get("DSV41_XFER_FP8", "1") == "1":  # FP8-KV Stage A staging buffer (kvstage.stage_layout)
        from dsv41gk.kvstage import stage_layout
        t["kv_stage"] = torch.zeros(stage_layout(ctx)["_total"][0], dtype=torch.uint8)
    t["io_tokens"] = torch.zeros(128, 1, dtype=torch.int32).view(torch.uint32)
    t["io_state"] = torch.zeros(3, 8, 1024, dtype=torch.float32)
    t["io_main_hidden"] = torch.zeros(3, 2, 5120, dtype=torch.bfloat16)
    return t


D_STEP = ["main_hidden", "dwin_slot", "x_shard", "bwin_slot", "bwin_mask", "cos_m", "sin_m", "cos_b", "sin_b", "t_a"]
D_WEIGHTS = ["d_attn_norm", "d_w1", "d_q_norm", "d_kv_norm", "d_wq_b", "d_sinks", "d_wo_a", "d_wo_b", "d_hc_attn_fn",
             "d_hc_attn_aff", "d_hc_ffn_fn", "d_hc_ffn_aff", "main_proj", "main_norm_w", "d_norm_w", "markov_embed",
             "markov_head_t", "lm_head_t", "vocab_base", "gamma_all", "router_w_all", "router_b_all", "rgu_w_all",
             "rgu_s_all", "rd_w_all", "rd_s_all", "sgu_w_all", "sgu_s_all", "sd_w_all", "sd_s_all",
             "shared_affinities", "rank_id", "shared_rank_id"]
D_MOE = {"gamma_all", "router_w_all", "router_b_all", "rgu_w_all", "rgu_s_all", "rd_w_all", "rd_s_all", "sgu_w_all",
         "sgu_s_all", "sd_w_all", "sd_s_all"}  # resident under "d" + name (the target's MoE owns the bare names)
D_CACHES = ["dwin_cache", "io_drafts"]


def load_dspark(rank: int):
    import numpy as np
    import torch
    D = f"{STORE}/dspark"
    man = json.load(open(f"{D}/manifest.json"))

    def ld(sub, name, bf=None):
        a = np.ascontiguousarray(np.load(f"{D}/{sub}/{name}.npy", mmap_mode="r"))
        t = torch.from_numpy(a)
        isbf = man.get(f"{sub}/{name}", {}).get("dtype") == "bf16" if bf is None else bf
        return t.view(torch.bfloat16) if isbf else t
    t = {}
    for n in ("d_attn_norm", "d_q_norm", "d_kv_norm", "d_hc_attn_fn", "d_hc_attn_aff", "d_hc_ffn_fn", "d_hc_ffn_aff",
              "main_norm_w", "d_norm_w", "markov_embed"):
        t[n] = ld("common", n)
    q = rank % 4
    for n in ("d_w1", "d_wq_b", "d_sinks", "d_wo_a", "d_wo_b", "main_proj"):
        t[n] = ld(f"q{q}", n)
    t["markov_head_t"] = ld(f"rank{rank}", "markov_head_t")
    for n, bf in (("gamma_all", True), ("router_w_all", True), ("router_b_all", False), ("rgu_w_all", False),
                  ("rgu_s_all", False), ("rd_w_all", False), ("rd_s_all", False), ("sgu_w_all", False),
                  ("sgu_s_all", False), ("sd_w_all", False), ("sd_s_all", False)):
        t["d" + n] = ld(f"rank{rank}", n, bf)
    t["dwin_cache"] = torch.zeros(3, 136, 512, dtype=torch.bfloat16)
    t["io_drafts"] = torch.zeros(16, 5, dtype=torch.float32)
    return t


STEP = ["x_shard", "cos_c", "sin_c", "cos_s", "sin_s", "cos_g2", "sin_g2", "win_slot", "win_mask", "comp_slot_r2",
        "comp_slot_r1", "carry_r2", "lens_r2", "lens_r1", "last_blk", "emb_rows", "smp_keys", "smp_inv", "smp_neg"]
if "idx" in os.environ.get("DSV41_KV_FP8", ""):
    STEP = STEP + ["idxo_r2", "idxo_r1"]
WEIGHTS = ["attn_norm", "w1", "w2_r2", "w2_r1", "w2_ix", "q_norm", "kv_norm", "comp_norm", "idx_wk_t", "idx_k_norm",
           "idx_wq_b", "wq_b", "sinks", "wo_a", "wo_b", "hc_attn_fn", "hc_attn_aff", "hc_ffn_fn", "hc_ffn_aff",
           "eng_wkv", "eng_qkw", "norm_w", "lm_head_t", "vocab_base", "gamma_all", "router_w_all", "router_b_all",
           "rgu_w_all", "rgu_s_all", "rd_w_all", "rd_s_all", "sgu_w_all", "sgu_s_all", "sd_w_all", "sd_s_all",
           "shared_affinities", "rank_id", "shared_rank_id", "smp_colhash", "smp_colbias"]
CACHES = ["win_cache", "comp_r2", "comp_r1", "idxk_r2", "idxk_r1", "io_tokens", "io_state", "io_main_hidden"]


def greedy_sample_inputs(rows: int = 128):
    """The per-step sampling inputs of an all-greedy step (key 0, 1/T = 1, noise sign 0)."""
    import numpy as np
    return {"smp_keys": np.zeros((rows, 1), np.int32), "smp_inv": np.ones((rows, 1), np.float32),
            "smp_neg": np.zeros((rows, 1), np.float32)}


def make_shim(kernel_ref, names, scalars, groups, pack=None):
    """pack (packed step inputs, Hy4 runtime.make_shim): (packed param name, [(input name, byte offset, bytes, shape,
    nl dtype name)]) - those inputs are typed views of the one packed uint8 buffer, not parameters."""
    import nki
    import nki.language as nl  # noqa: F401
    from nki.collectives import ReplicaGroup

    mod, fn = kernel_ref.split(":")
    K = getattr(importlib.import_module(mod), fn)
    params = ", ".join(names)
    views = ""
    if pack is not None:
        pn, entries = pack
        views = "".join(f"    kw[{n!r}] = {pn}[{off}:{off + nb}].view(nl.{dt}).reshape({tuple(shp)})\n"
                        for n, off, nb, shp, dt in entries)
    kw_names = [n for n in names if pack is None or n != pack[0]]
    body = (f"def shim({params}):\n"
            f"    kw = dict({', '.join(f'{n}={n}' for n in kw_names)})\n" + views +
            "    kw.update({k: ReplicaGroup([list(x) for x in v]) for k, v in G.items()})\n"
            "    kw.update(S)\n"
            "    return K(**kw)\n")
    ns = {"ReplicaGroup": ReplicaGroup, "G": groups, "S": scalars, "K": K, "nl": nl}
    exec(body, ns)
    return nki.jit(ns["shim"])
