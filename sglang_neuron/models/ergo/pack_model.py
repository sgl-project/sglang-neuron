# SPDX-License-Identifier: Apache-2.0
"""Pack an Ergo checkpoint into the per-rank operands of the trn3 prefill kernels (128 ranks, LNC1).

    python -m sglang_neuron.models.ergo.pack_model --ckpt <checkpoint> --out <pack> \
        [--layers 0-63] [--placement routing.json] [--workers 32] [--only layers,head,emb]

Per layer directory ``L<ii>/`` (numpy .npy, memory-mappable):

  common (every rank):  attn_norm post_attn_norm ffn_norm post_ffn_norm [1, H] fp32, gres_attn gres_ffn [2, H] fp32
                        (the reference's gated-residual coefficients), qn kn [1, 128] fp32;
                        MoE: gate [H, 256] bf16, router_bias [1, 256] fp32, sh_scale [1, H] fp32
  per device position j (index j = rank % 8): wqkv [8, H, 1280] bf16 (KV head j's 8 q heads | k | v, x @ w),
                        wo [8, 1024, H] bf16; MoE: sh_up [8, H, 1024], sh_dn [8, 1024, H] bf16;
                        dense: d_up [8, H, 4096], d_dn [8, 4096, H] bf16
  per rank (MoE):       gid [128, 1, 16] fp32 (the device's experts), up_w [128, 16, 128, 16, 512] uint32 and up_s
                        [128, 16, 16, 16, 512] uint8 (I-slice j of each expert's up_proj, pack.pack_expert_weight),
                        dn_w [128, 16, 128, 8, 1024] uint32 and dn_s [128, 16, 16, 8, 1024] uint8 (H-slice j of
                        down_proj), esc [128, 16, 1024] fp32 (H-slice of the expert output norm scale)

Head and embedding (``head/``, ``emb/``): rank r = 8 d + j owns vocabulary rows r V/128 .. (r + 1) V/128 - 1 (V/128 =
2048 of Ergo's 262144):

  head/final_norm.npy   [1, H] fp32: ``norm.weight``
  head/w_r<rrr>.npy     [H, V/128] bf16 (as uint16): rank r's rows of ``output.weight`` [V, H], transposed (x @ w; the
                        first-token and decode heads, decode/head.py, add r V/128 to the shard's argmax)
  emb/e_r<rrr>.npy      [V/128, H] fp32: rank r's rows of ``tok_embeddings.weight`` (serve/layout.EmbeddingShards,
                        serve/weights.py)

Nothing is folded into them: the reference head is rms(h, norm.weight) @ output.weight^T and the embedding a plain
lookup. The tensors are the same in the bf16 and the MXFP4 exports.

Expert placement: ``placement[layer] = [device of expert e for e in 0..255]`` (16 experts per device), from
``--placement`` (a JSON written by ``calibrate_placement``) or experts 16 d .. 16 d + 15 on device d. A placement is a
permutation of the experts (lossless). bf16 weights stay bf16; only the routed experts are requantized (MXFP8, the
serving recipe's quantizer, pack.py).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from sglang_neuron.models.ergo import pack as PK

H, NH, NKV, D, E, NDEV, NPOS = 8192, 64, 8, 128, 256, 16, 8


def _bf16(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


def gres_coef(s: torch.Tensor) -> np.ndarray:
    s = s.float()
    sg = torch.sigmoid(s)
    rc = torch.where(s < 1.0, torch.sqrt(1.0 - sg * sg), sg * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)))
    return torch.stack([sg, rc]).numpy()


def _pack_expert(args):
    """(up [K, I], down [I, H]) bf16 of one expert -> its 8 I-slices / H-slices, packed."""
    up, dn = args
    uq, us = PK.mx_quantize_ref(up)
    dq, ds = PK.mx_quantize_ref(dn)
    ups, dns = [], []
    for j in range(NPOS):
        w, s = PK.pack_consecutive(uq[:, 512 * j: 512 * (j + 1)].contiguous(), us[:, 512 * j: 512 * (j + 1)].contiguous())
        ups.append((w.numpy().view(np.uint32).reshape(w.shape[:-1]), s.numpy()))
        w, s = PK.pack_consecutive(dq[:, 1024 * j: 1024 * (j + 1)].contiguous(), ds[:, 1024 * j: 1024 * (j + 1)].contiguous())
        dns.append((w.numpy().view(np.uint32).reshape(w.shape[:-1]), s.numpy()))
    return ups, dns


def _pack_expert4(args):
    """One expert of a pre-quantized MXFP4 checkpoint: (up q4 [I, H/2], up s [I, H/32], down q4 [H, I/2],
    down s [H, I/32]) uint8 -> its 8 I-slices / H-slices as uint16 x4 words (pack.pack_consecutive4, no arithmetic)."""
    uq, us, dq, ds = args
    ups, dns = [], []
    for j in range(NPOS):
        w, s = PK.pack_consecutive4(uq[512 * j: 512 * (j + 1)].contiguous(), us[512 * j: 512 * (j + 1)].contiguous())
        ups.append((w.numpy().view(np.uint16).reshape(w.shape[:-1]), s.numpy()))
        w, s = PK.pack_consecutive4(dq[1024 * j: 1024 * (j + 1)].contiguous(), ds[1024 * j: 1024 * (j + 1)].contiguous())
        dns.append((w.numpy().view(np.uint16).reshape(w.shape[:-1]), s.numpy()))
    return ups, dns


EXPERT_W = ("up_w", "up_s", "dn_w", "dn_s")


def pack_experts_on_base(ck, layer: int, out: Path, base: Path, workers: int, mx4: bool) -> None:
    """Layer ``layer`` of a pack that differs from ``base`` only in the routed experts' MX words and scales: every
    other array (attention, norms, shared / dense FFN, router, gid, esc) is hard-linked from ``base`` (the
    checkpoints' non-expert tensors are byte-identical across the bf16 / mxfp8 / mxfp4 exports, manifest CRC64), and
    the experts are packed in base's placement (its gid)."""
    d, b = out / f"L{layer:02d}", base / f"L{layer:02d}"
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted(b.iterdir()):
        if f.suffix == ".npy" and f.stem not in EXPERT_W and not (d / f.name).exists():
            os.link(f, d / f.name)
    if not (b / "up_w.npy").exists():       # the dense layer
        return
    gid = np.load(b / "gid.npy")
    dev_experts = [[int(e) for e in gid[dv * NPOS, 0]] for dv in range(NDEV)]
    _pack_routed(ck, layer, d, dev_experts, workers, mx4)


def _pack_routed(ck, layer, d, dev_experts, workers, mx4):
    pre = f"layers.{layer}.feed_forward."
    up, dn = ck.get(pre + "up_proj"), ck.get(pre + "down_proj")
    with ProcessPoolExecutor(workers) as ex:
        if mx4:
            us_, ds_ = ck.get(pre + "up_proj_scale"), ck.get(pre + "down_proj_scale")
            assert up.dtype == torch.uint8 and tuple(up.shape) == (E, 4096, H // 2), (up.dtype, up.shape)
            assert tuple(dn.shape) == (E, H, 2048) and tuple(us_.shape) == (E, 4096, H // 32), (dn.shape, us_.shape)
            packed = list(ex.map(_pack_expert4, [(up[e], us_[e], dn[e], ds_[e]) for e in range(E)], chunksize=4))
        else:
            packed = list(ex.map(_pack_expert, [(up[e], dn[e]) for e in range(E)], chunksize=4))
    N = NDEV * NPOS
    shapes = {"up_w": (N, 16, 128, 16, 512), "up_s": (N, 16, 16, 16, 512), "dn_w": (N, 16, 128, 8, 1024),
              "dn_s": (N, 16, 16, 8, 1024)}
    wdt = np.uint16 if mx4 else np.uint32      # x4 words: MXFP4 (4 E2M1 nibbles) / MXFP8 (4 e4m3 bytes)
    dts = {"up_w": wdt, "up_s": np.uint8, "dn_w": wdt, "dn_s": np.uint8}
    mm = {k: np.lib.format.open_memmap(d / f"{k}.npy.tmp", mode="w+", dtype=dts[k], shape=s)
          for k, s in shapes.items()}
    for dv in range(NDEV):
        for j in range(NPOS):
            r = dv * NPOS + j
            for li, e in enumerate(dev_experts[dv]):
                (uw, us), (dw, ds) = packed[e][0][j], packed[e][1][j]
                mm["up_w"][r, li], mm["up_s"][r, li], mm["dn_w"][r, li], mm["dn_s"][r, li] = uw, us, dw, ds
    for k, v in mm.items():
        v.flush()
        del v
        os.replace(d / f"{k}.npy.tmp", d / f"{k}.npy")


def pack_layer(ck, layer: int, out: Path, placement, workers: int, mx4: bool = False) -> None:
    p = ck.layer(layer)
    cfgd = ck.cfg
    moe = layer >= cfgd["num_dense_blocks"]
    d = out / f"L{layer:02d}"
    d.mkdir(parents=True, exist_ok=True)
    save = lambda name, arr: np.save(d / f"{name}.npy", arr)
    save("attn_norm", p["attention_norm.weight"].float()[None].numpy())
    save("post_attn_norm", p["post_attention_norm.weight"].float()[None].numpy())
    save("ffn_norm", p["ffn_norm.weight"].float()[None].numpy())
    save("post_ffn_norm", p["post_ffn_norm.weight"].float()[None].numpy())
    save("gres_attn", gres_coef(p["post_attention_residual.scale"]))
    save("gres_ffn", gres_coef(p["post_ffn_residual.scale"]))
    save("qn", p["attention.q_norm.weight"].float()[None].numpy())
    save("kn", p["attention.k_norm.weight"].float()[None].numpy())
    wqkv, wo = p["attention.wqkv.weight"], p["attention.wo.weight"]
    q_l, k_l, v_l = [], [], []
    wq_s, wo_s = [], []
    for j in range(NPOS):
        rows = list(range(j * 1024, (j + 1) * 1024)) + list(range(NH * D + j * D, NH * D + (j + 1) * D)) + \
            list(range(NH * D + NKV * D + j * D, NH * D + NKV * D + (j + 1) * D))
        wq_s.append(_bf16(wqkv[rows].t()))
        wo_s.append(_bf16(wo[:, j * 1024:(j + 1) * 1024].t()))
    save("wqkv", np.stack(wq_s))
    save("wo", np.stack(wo_s))
    if not moe:
        dup, ddn = p["feed_forward.up.weight"], p["feed_forward.down.weight"]
        save("d_up", np.stack([_bf16(dup[4096 * j:4096 * (j + 1)].t()) for j in range(NPOS)]))
        save("d_dn", np.stack([_bf16(ddn[:, 4096 * j:4096 * (j + 1)].t()) for j in range(NPOS)]))
        return
    save("gate", _bf16(p["feed_forward.gate_kernel"]))
    save("router_bias", p["feed_forward.router_bias"].float()[None].numpy())
    save("sh_scale", p["feed_forward.shared_expert_output_norm.scale"].float()[None].numpy())
    shu, shd = p["feed_forward.shared_up_proj"], p["feed_forward.shared_down_proj"]
    save("sh_up", np.stack([_bf16(shu[:, 1024 * j:1024 * (j + 1)]) for j in range(NPOS)]))
    save("sh_dn", np.stack([_bf16(shd[1024 * j:1024 * (j + 1)]) for j in range(NPOS)]))
    up, dn = p["feed_forward.up_proj"], p["feed_forward.down_proj"]
    esc = p["feed_forward.expert_output_norm.scale"].float()
    with ProcessPoolExecutor(workers) as ex:
        if mx4:
            us_, ds_ = p["feed_forward.up_proj_scale"], p["feed_forward.down_proj_scale"]
            assert up.dtype == torch.uint8 and tuple(up.shape) == (E, 4096, H // 2), (up.dtype, up.shape)
            assert tuple(dn.shape) == (E, H, 2048) and tuple(us_.shape) == (E, 4096, H // 32), (dn.shape, us_.shape)
            packed = list(ex.map(_pack_expert4, [(up[e], us_[e], dn[e], ds_[e]) for e in range(E)], chunksize=4))
        else:
            packed = list(ex.map(_pack_expert, [(up[e], dn[e]) for e in range(E)], chunksize=4))
    place = placement[layer] if placement else [e // 16 for e in range(E)]
    dev_experts = [[e for e in range(E) if place[e] == dv] for dv in range(NDEV)]
    assert all(len(x) == 16 for x in dev_experts), "a placement puts 16 experts on each device"
    N = NDEV * NPOS
    shapes = {"up_w": (N, 16, 128, 16, 512), "up_s": (N, 16, 16, 16, 512), "dn_w": (N, 16, 128, 8, 1024),
              "dn_s": (N, 16, 16, 8, 1024)}
    wdt = np.uint16 if mx4 else np.uint32      # x4 words: MXFP4 (4 E2M1 nibbles) / MXFP8 (4 e4m3 bytes)
    dts = {"up_w": wdt, "up_s": np.uint8, "dn_w": wdt, "dn_s": np.uint8}
    mm = {k: np.lib.format.open_memmap(d / f"{k}.npy", mode="w+", dtype=dts[k], shape=s) for k, s in shapes.items()}
    gid = np.zeros((N, 1, 16), np.float32)
    escs = np.zeros((N, 16, 1024), np.float32)
    for dv in range(NDEV):
        for j in range(NPOS):
            r = dv * NPOS + j
            gid[r, 0] = dev_experts[dv]
            for li, e in enumerate(dev_experts[dv]):
                (uw, us), (dw, ds) = packed[e][0][j], packed[e][1][j]
                mm["up_w"][r, li], mm["up_s"][r, li], mm["dn_w"][r, li], mm["dn_s"][r, li] = uw, us, dw, ds
                escs[r, li] = esc[e, 1024 * j:1024 * (j + 1)].numpy()
    for v in mm.values():
        v.flush()
    save("gid", gid)
    save("esc", escs)


WORLD = NDEV * NPOS


def pack_head_emb(ck, out: Path, parts=("head", "emb")) -> None:
    """The pack's ``head/`` and/or ``emb/`` shards (module docstring) from checkpoint ``ck`` (any reader with
    ``get(name)``)."""
    if "head" in parts:
        d = out / "head"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "final_norm.npy", ck.get("norm.weight").float().reshape(1, -1).numpy())
        w = ck.get("output.weight")
        assert w.shape[0] % WORLD == 0 and w.shape[1] == H, tuple(w.shape)
        vs = w.shape[0] // WORLD
        for r in range(WORLD):
            np.save(d / f"w_r{r:03d}.npy", _bf16(w[vs * r:vs * (r + 1)].t()))
        del w
    if "emb" in parts:
        d = out / "emb"
        d.mkdir(parents=True, exist_ok=True)
        e = ck.get("tok_embeddings.weight")
        assert e.shape[0] % WORLD == 0 and e.shape[1] == H, tuple(e.shape)
        vs = e.shape[0] // WORLD
        for r in range(WORLD):
            np.save(d / f"e_r{r:03d}.npy", e[vs * r:vs * (r + 1)].float().contiguous().numpy())


def calibrate_placement(topk_dir: str, layers, tokens: int | None = None) -> dict:
    """LPT placement of each layer's experts on the 16 devices from routing counts (``topk_<i>.pt``: each
    layer's routed expert ids [tokens, k] over a calibration text)."""
    out = {}
    for i in layers:
        ids = torch.load(f"{topk_dir}/topk_{i}.pt").long()
        if tokens:
            ids = ids[:tokens]
        c = torch.bincount(ids.flatten(), minlength=E).float()
        load, cnt, place = [0.0] * NDEV, [0] * NDEV, [0] * E
        for e in torch.argsort(c, descending=True).tolist():
            b = min((b for b in range(NDEV) if cnt[b] < 16), key=lambda b: load[b])
            place[e] = b; load[b] += float(c[e]); cnt[b] += 1
        out[i] = place
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="the Ergo checkpoint directory")
    ap.add_argument("--out", required=True, help="the pack directory to write")
    ap.add_argument("--layers", default="0-63")
    ap.add_argument("--placement", default="")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--base", default="", help="an existing pack: only the routed experts are packed, every other "
                    "array (and head/, emb/) is hard-linked from it, in its placement")
    ap.add_argument("--only", default="layers,head,emb", help="what to write, a comma list: layers (L<ii>/ of "
                    "--layers), head (head/), emb (emb/)")
    a = ap.parse_args()
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    if not only or only - {"layers", "head", "emb"}:
        raise SystemExit(f"--only {a.only!r}: a comma list of layers, head, emb")
    cfg = json.loads((Path(a.ckpt) / "config.json").read_text())
    qm = (cfg.get("quantization_config") or {}).get("quant_method", "")
    mx4 = qm == "mxfp4"
    if qm and not mx4:
        raise SystemExit(f"pre-quantized {qm} checkpoints are not packed here: pack the bf16 checkpoint (MXFP8 is "
                         "requantized by pack.mx_quantize_ref) or the mxfp4 one")
    # the MXFP4 checkpoint: experts as stored (q4 + UE8M0 slabs), the rest as bf16 packs
    from sglang_neuron.models.ergo.checkpoint import ErgoCheckpoint
    ck = ErgoCheckpoint(a.ckpt)
    lo, hi = (int(x) for x in a.layers.split("-"))
    placement = {int(k): v for k, v in json.loads(Path(a.placement).read_text()).items()} if a.placement else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if placement:
        (out / "placement.json").write_text(json.dumps(placement))
    parts = tuple(p for p in ("head", "emb") if p in only)
    if parts and not a.base:        # with --base, head/ and emb/ are hard-linked from the base pack below
        t0 = time.time()
        pack_head_emb(ck, out, parts)
        print(f"{'/'.join(parts)} packed in {time.time() - t0:.0f}s", flush=True)
    if "layers" not in only:
        return
    (out / "pack_meta.json").write_text(json.dumps({"experts": "mxfp4" if mx4 else "mxfp8", "ckpt": str(a.ckpt)}))
    if a.base:
        base = Path(a.base)
        for sub in sorted(base.iterdir()):           # head/, emb/, placement.json, ...: everything but the layers
            if sub.name.startswith("L") and sub.is_dir() or sub.name == "pack_meta.json" or (out / sub.name).exists():
                continue
            if sub.is_dir():
                for f in sub.rglob("*"):
                    t = out / f.relative_to(base)
                    if f.is_dir():
                        t.mkdir(parents=True, exist_ok=True)
                    elif not t.exists():
                        t.parent.mkdir(parents=True, exist_ok=True)
                        os.link(f, t)
            else:
                os.link(sub, out / sub.name)
    for layer in range(lo, hi + 1):
        t0 = time.time()
        if a.base:
            pack_experts_on_base(ck, layer, out, Path(a.base), a.workers, mx4)
        else:
            pack_layer(ck, layer, out, placement, a.workers, mx4=mx4)
        print(f"layer {layer} packed in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
