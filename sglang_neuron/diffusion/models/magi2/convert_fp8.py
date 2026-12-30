# SPDX-License-Identifier: Apache-2.0
"""Convert MAGI-2 Base's routed experts to FP8 offline: a model directory that serves like the released one.

    python -m sglang_neuron.diffusion.models.magi2.convert_fp8 <MAGI-2> <MAGI-2-FP8> [--workers N]

<MAGI-2> is the downloaded model (``base/``, ``text_encoder/``, ``vae/``, ...); <MAGI-2-FP8> gets ``base/`` with FP8
experts and every other entry linked to the released one's.

Each MoE layer's ``W_gate_up`` [E, 2 I, H] and ``W_down`` [E, H, I] become FP8 (e4m3, at most 240: Trn2's e4m3)
with an fp32 scale per output channel, ``<name>.scale`` [E, 2 I] and [E, H] (kernels.quantize_fp8); every other
tensor and file is the released one's, linked. The experts are ~96% of the weights: the DiT's HBM a rank halves
(13.5 of its 18 GiB were experts).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

EXPERTS = ("mlp.moe_mlp.W_gate_up", "mlp.moe_mlp.W_down")
#: experts converted at a time (host memory)
CHUNK = 256


def _shard(layer: int) -> str:
    return f"model-fp8-layer{layer:02d}.safetensors"


def _convert_layer(src: str, dst: str, layer: int, shards: dict) -> str:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from sglang_neuron.diffusion.models.magi2.kernels import quantize_fp8

    out = {}
    for suffix in EXPERTS:
        name = f"block.layers.{layer}.{suffix}"
        with safe_open(os.path.join(src, shards[name]), framework="pt") as f:
            sl = f.get_slice(name)
            experts = sl.get_shape()[0]
            qs, scales = [], []
            for first in range(0, experts, CHUNK):
                q, scale = quantize_fp8(sl[first:first + CHUNK], -1)  # a scale per row: an output channel
                qs.append(q)
                scales.append(scale)
        out[name] = torch.cat(qs)
        out[name + ".scale"] = torch.cat(scales)
    tmp = os.path.join(dst, "." + _shard(layer))
    save_file(out, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(dst, _shard(layer)))
    return _shard(layer)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    root, out = os.path.abspath(args.src), os.path.abspath(args.dst)
    os.makedirs(out, exist_ok=True)
    for entry in os.listdir(root):
        if entry != "base" and not os.path.lexists(os.path.join(out, entry)):
            os.symlink(os.path.relpath(os.path.join(root, entry), out), os.path.join(out, entry))
    src, dst = os.path.join(root, "base"), os.path.join(out, "base")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(src, "model.safetensors.index.json")) as f:
        index = json.load(f)
    shards = index["weight_map"]
    layers = sorted({int(n.split(".")[2]) for n in shards if n.endswith(EXPERTS)})
    todo = [i for i in layers if not os.path.exists(os.path.join(dst, _shard(i)))]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for done in pool.map(_convert_layer, [src] * len(todo), [dst] * len(todo), todo, [shards] * len(todo)):
            print(f"{done} ({time.time() - t0:.0f} s)", flush=True)
    weight_map = dict(shards)
    for layer in layers:
        for suffix in EXPERTS:
            name = f"block.layers.{layer}.{suffix}"
            weight_map[name] = weight_map[name + ".scale"] = _shard(layer)
    # the released files, linked (the experts' old shards too: they hold the layer's other tensors)
    for entry in os.listdir(src):
        if entry in ("model.safetensors.index.json", "config.json") or os.path.lexists(os.path.join(dst, entry)):
            continue
        os.symlink(os.path.relpath(os.path.join(src, entry), dst), os.path.join(dst, entry))
    with open(os.path.join(src, "config.json")) as f:
        config = json.load(f)
    config["neuron_quantization"] = {"routed_experts": "fp8_e4m3", "max": 240.0, "scale": "per_output_channel"}
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": index.get("metadata", {}), "weight_map": weight_map}, f, indent=2)
    print(f"{dst}: {len(layers)} layers' experts in FP8 ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
