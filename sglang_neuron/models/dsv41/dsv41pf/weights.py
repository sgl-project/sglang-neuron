"""Per-rank weights of the dsv41pf prefill engine, prepared on the host from the DeepSeek-V4.1-Flash checkpoint.

Formats (device):
* dense FP8 (e4m3fn + ue8m0 32x32 blocks) linears -> exact bf16, transposed [in, out] (x @ W). The reference
  fake-quantizes the activation (act_quant) before each, so bf16 x bf16 with fp32 accumulation is the reference math.
* attention TP4 shards (rank t of a chip): wq_b heads [16t, 16t+16), wo_a groups [2t, 2t+2), wo_b input rows
  [2048t, 2048t+2048); shared expert intermediate [576t, 576t+576). Everything else replicated.
* routed experts EP64: rank r owns experts [6r, 6r+6); FP4 -> row-FP8 exactly (e4m3 bytes |v| <= 192, power-of-two
  per-output-row fp32 scale): gate_up [6, 5120, 2, 2304], down [6, 2304, 5120] (+ scales).
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np
import torch
from safetensors import safe_open

from dsv41pf import paths as _paths

MODEL = _paths.model_dir()
TP = 4
N_EXPERTS, EP = 384, 64
E_LOCAL = N_EXPERTS // EP
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class Ckpt:
    def __init__(self, model=MODEL):
        self.model = model
        self.wm = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
        self._h = {}

    def has(self, name):
        return name in self.wm

    def get(self, name) -> torch.Tensor:
        fn = self.wm[name]
        h = self._h.get(fn)
        if h is None:
            h = self._h[fn] = safe_open(os.path.join(self.model, fn), framework="pt", device="cpu")
        return h.get_tensor(name)

    def memmap(self, name) -> np.ndarray:
        """A read-only numpy memmap of a tensor's raw bytes ([rows, row_bytes] uint8)."""
        path = os.path.join(self.model, self.wm[name])
        with open(path, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hl))
        meta = hdr[name]
        a, b = meta["data_offsets"]
        shape = meta["shape"]
        mm = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + hl + a, shape=(b - a,))
        return mm.reshape(shape[0], -1)


def deq_fp8(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """e4m3fn [out, in] + ue8m0 [ceil(out/32), ceil(in/32)] -> exact fp32 [out, in]."""
    out, inn = w.shape
    sf = s.float()
    sf = sf.repeat_interleave(32, 0)[:out].repeat_interleave(32, 1)[:, :inn]
    return w.float() * sf


def dense(ck: Ckpt, name: str) -> torch.Tensor:
    """A checkpoint linear [out, in] (FP8 block or bf16) as exact fp32 [out, in]."""
    w = ck.get(name + ".weight")
    if w.dtype == torch.float8_e4m3fn:
        return deq_fp8(w, ck.get(name + ".scale"))
    return w.float()


def bf16T(w: torch.Tensor) -> torch.Tensor:
    return w.t().contiguous().to(torch.bfloat16)


def fp4_rowfp8(w: torch.Tensor, s: torch.Tensor, name=""):
    """FP4 int8 [out, in/2] + ue8m0 [out, in/32] -> (e4m3fn [out, in] with |v| <= 192, fp32 row scale [out]),
    exactly (checked)."""
    u = w.view(torch.uint8)
    codes = torch.stack([FP4_TABLE[(u & 0x0F).long()], FP4_TABLE[(u >> 4).long()]], -1).flatten(-2)  # [out, in]
    ex = (s.view(torch.uint8).to(torch.int32) - 127)  # [out, in/32]
    m = ex.amax(1, keepdim=True)
    shift = (ex - m + 5).repeat_interleave(32, 1)
    v = torch.ldexp(codes, shift.float())
    q = v.to(torch.float8_e4m3fn)
    if not torch.equal(q.float(), v) or float(v.abs().max()) > 240:
        raise ValueError(f"{name}: FP4 -> row-FP8 not exact")
    scale = torch.ldexp(torch.ones(m.shape[0]), (m[:, 0] - 5).float())
    return q, scale


def layer_weights(ck: Ckpt, L: int, rank: int, cfg: dict, tp: int = TP, lazy_experts: bool = False) -> dict:
    """Host tensors of backbone layer L for `rank` (see the module docstring). tp=1: unsharded (world-1 CPU checks);
    lazy_experts: keep the checkpoint FP4 experts (moe_torch_lazy dequantizes on use)."""
    t = rank % tp
    hq, gq, iq = 32768 // tp, 8 // tp, 2304 // tp
    p = f"layers.{L}."
    W = {}
    f32 = lambda n: ck.get(n).float()  # noqa: E731
    W["attn_norm"] = f32(p + "attn_norm.weight")
    W["ffn_norm"] = f32(p + "ffn_norm.weight")
    for k in ("attn", "ffn"):
        W[f"hc_{k}_fn"] = f32(p + f"hc_{k}_fn").t().contiguous()  # [20480, 24]
        W[f"hc_{k}_base"] = f32(p + f"hc_{k}_base")
        W[f"hc_{k}_scale"] = f32(p + f"hc_{k}_scale")
    a = p + "attn."
    W["wq_a"] = bf16T(dense(ck, a + "wq_a"))  # [5120, 1280]
    W["q_norm"] = f32(a + "q_norm.weight")
    wq_b = dense(ck, a + "wq_b")  # [32768, 1280]
    W["wq_b"] = bf16T(wq_b[t * hq:(t + 1) * hq])  # [1280, 8192]: heads 16t..16t+15
    W["wkv"] = bf16T(dense(ck, a + "wkv"))  # [5120, 512]
    W["kv_norm"] = f32(a + "kv_norm.weight")
    wo_a = dense(ck, a + "wo_a").view(8, 1024, 4096)[gq * t:gq * (t + 1)]  # [2 groups, r, d]
    W["wo_a"] = wo_a.transpose(1, 2).contiguous().to(torch.bfloat16)  # [2, 4096, 1024]
    wo_b = dense(ck, a + "wo_b")  # [5120, 8192]
    W["wo_b"] = bf16T(wo_b[:, t * gq * 1024:(t + 1) * gq * 1024])  # [2048, 5120]
    W["attn_sink"] = f32(a + "attn_sink")
    ratio = cfg["compress_ratios"][L]
    if L in cfg["kv_source_layers"]:
        c = a + "compressor."
        W["cmp_wkv"] = bf16T(ck.get(c + "wkv.weight").float())  # [5120, 512]
        if ratio > 1:
            W["cmp_wgate"] = bf16T(ck.get(c + "wgate.weight").float())
        W["cmp_norm"] = f32(c + "norm.weight")
    if L in cfg["index_source_layers"]:
        i = a + "indexer."
        W["idx_wq_b"] = bf16T(dense(ck, i + "wq_b"))  # [1280, 4096]
        W["idx_wproj"] = bf16T(ck.get(i + "weights_proj.weight").float())  # [5120, 32]
        if L in cfg["kv_source_layers"]:
            W["idx_wk"] = bf16T(ck.get(i + "wk.weight").float())  # [512, 128]
            W["idx_knorm"] = f32(i + "k_norm.weight")
    f = p + "ffn."
    W["gate_w"] = ck.get(f + "gate.weight").float().t().contiguous()  # [5120, 384] fp32
    W["gate_b"] = f32(f + "gate.bias")
    sh = f + "shared_experts."
    W["sh_w1"] = bf16T(dense(ck, sh + "w1")[t * iq:(t + 1) * iq])  # [5120, 576]
    W["sh_w3"] = bf16T(dense(ck, sh + "w3")[t * iq:(t + 1) * iq])
    W["sh_w2"] = bf16T(dense(ck, sh + "w2")[:, t * iq:(t + 1) * iq])  # [576, 5120]
    if lazy_experts:
        W["moe_lazy"] = (ck, f, list(range(N_EXPERTS)))
        return _engram(ck, L, cfg, p, W)
    gu, gus, dn, dns = [], [], [], []
    for e in range(rank * E_LOCAL, (rank + 1) * E_LOCAL):
        ex = f + f"experts.{e}."
        q1, s1 = fp4_rowfp8(ck.get(ex + "w1.weight"), ck.get(ex + "w1.scale"), ex + "w1")
        q3, s3 = fp4_rowfp8(ck.get(ex + "w3.weight"), ck.get(ex + "w3.scale"), ex + "w3")
        q2, s2 = fp4_rowfp8(ck.get(ex + "w2.weight"), ck.get(ex + "w2.scale"), ex + "w2")
        gu.append(torch.stack([q1.t(), q3.t()], 1))  # [5120, 2, 2304]
        gus.append(torch.cat([s1, s3])[None])  # [1, 4608]
        dn.append(q2.t())  # [2304, 5120]
        dns.append(s2[None])  # [1, 5120]
    W["moe_gu"] = torch.stack(gu).contiguous()
    W["moe_gu_s"] = torch.stack(gus).contiguous()
    W["moe_dn"] = torch.stack(dn).contiguous()
    W["moe_dn_s"] = torch.stack(dns).contiguous()
    return _engram(ck, L, cfg, p, W)


def hot_expert_weights(ck: Ckpt, L: int, ids, rank: int, tp: int = TP) -> dict:
    """The replicated hot experts `ids` of layer L, TP-sharded on the intermediate like the shared expert (rank t of
    a chip: [576t, 576t+576)), dequantized exactly to bf16 (row-FP8 with power-of-two scales):
    hot_w1 / hot_w3 [k, 5120, 576], hot_w2 [k, 576, 5120], hot_ids [k] i64."""
    t, iq = rank % tp, 2304 // tp
    f = f"layers.{L}.ffn."
    w1, w3, w2 = [], [], []
    for e in ids:
        ex = f + f"experts.{e}."
        q1, s1 = fp4_rowfp8(ck.get(ex + "w1.weight"), ck.get(ex + "w1.scale"), ex + "w1")
        q3, s3 = fp4_rowfp8(ck.get(ex + "w3.weight"), ck.get(ex + "w3.scale"), ex + "w3")
        q2, s2 = fp4_rowfp8(ck.get(ex + "w2.weight"), ck.get(ex + "w2.scale"), ex + "w2")
        d1 = (q1.float() * s1[:, None])[t * iq:(t + 1) * iq]  # [576, 5120]
        d3 = (q3.float() * s3[:, None])[t * iq:(t + 1) * iq]
        d2 = (q2.float() * s2[:, None])[:, t * iq:(t + 1) * iq]  # [5120, 576]
        for d in (d1, d3, d2):
            assert torch.equal(d.to(torch.bfloat16).float(), d)
        w1.append(d1.t().to(torch.bfloat16))
        w3.append(d3.t().to(torch.bfloat16))
        w2.append(d2.t().to(torch.bfloat16))
    return {"hot_w1": torch.stack(w1).contiguous(), "hot_w3": torch.stack(w3).contiguous(),
            "hot_w2": torch.stack(w2).contiguous(), "hot_ids": torch.tensor(list(ids), dtype=torch.int64)}


def _engram(ck, L, cfg, p, W):
    if L in cfg["engram_layer_ids"]:
        e = p + "engram."
        W["eg_wkv"] = bf16T(dense(ck, e + "wkv"))  # [6144, 25600]
        W["eg_qk"] = (ck.get(e + "q_weight").float() * ck.get(e + "k_weight").float())  # [4, 5120]
    return W


def mtp_weights(ck: Ckpt, rank: int, tp: int = TP) -> dict:
    """DSpark window seeding: main_proj (TP output columns), main_norm, the 3 draft layers' wkv / kv_norm."""
    t, c = rank % tp, 5120 // tp
    W = {"main_proj": bf16T(dense(ck, "mtp.0.main_proj")[t * c:(t + 1) * c]),  # [15360, 1280]
         "main_norm": ck.get("mtp.0.main_norm.weight").float()}
    for j in range(3):
        W[f"wkv{j}"] = bf16T(dense(ck, f"mtp.{j}.attn.wkv"))
        W[f"kv_norm{j}"] = ck.get(f"mtp.{j}.attn.kv_norm.weight").float()
    return W
