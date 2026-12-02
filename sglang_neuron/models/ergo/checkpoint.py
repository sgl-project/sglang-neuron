# SPDX-License-Identifier: Apache-2.0
"""Reader of an Ergo checkpoint: the Hugging Face layout (``model.safetensors.index.json`` maps each tensor to its
shard; ``Amazon-FMR/Ergo``, ``Amazon-FMR/Ergo-bf16``), or the export layout, whose ``ergo_export_manifest.json`` lists
single-tensor shards and stores the routed experts as slabs ``<name>[lo:hi]`` of the expert axis."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class ErgoCheckpoint:
    def __init__(self, path, threads: int = 32):
        self.d = Path(path)
        self.cfg = json.loads((self.d / "config.json").read_text())
        self.index: dict = {}
        hf_index = self.d / "model.safetensors.index.json"
        if not (self.d / "ergo_export_manifest.json").exists() and hf_index.exists():
            for t, shard in json.loads(hf_index.read_text())["weight_map"].items():
                self.index[t] = (shard, t)
            self.pool = ThreadPoolExecutor(threads)
            return
        man = json.loads((self.d / "ergo_export_manifest.json").read_text())
        for s in man["shards"]:
            t = s["tensor"]
            if t.endswith("]"):
                base, rng = t[:-1].split("[")
                lo, hi = (int(x) for x in rng.split(":"))
                self.index.setdefault(base, []).append((lo, hi, s["shard"], t))
            else:
                self.index[t] = (s["shard"], t)
        self.pool = ThreadPoolExecutor(threads)

    def _read(self, shard: str, tensor: str = ""):
        """The tensor ``tensor`` of ``shard`` (a pre-quantized export keeps an expert slab and its scales in one
        shard, keyed by their manifest names); a single-tensor shard's only tensor."""
        from safetensors import safe_open
        with safe_open(str(self.d / shard), "pt") as f:
            keys = list(f.keys())
            if tensor in keys:
                return f.get_tensor(tensor)
            if len(keys) != 1:
                raise KeyError(f"{shard}: {tensor!r} not among {keys}")
            return f.get_tensor(keys[0])

    def get(self, name: str, experts=None):
        """The tensor ``name``; for an expert slab tensor, all experts concatenated, or {expert: tensor} for the
        experts in ``experts``."""
        import torch
        v = self.index[name]
        if isinstance(v, tuple):
            t = self._read(*v)
            return t if experts is None else {int(e): t[int(e)] for e in experts}
        parts = sorted(v)
        if experts is None:
            return torch.cat(list(self.pool.map(lambda p: self._read(p[2], p[3]), parts)))
        want = {int(e) for e in experts}
        parts = [p for p in parts if any(p[0] <= e < p[1] for e in want)]
        out = {}
        for (lo, hi, _, _), t in zip(parts, self.pool.map(lambda p: self._read(p[2], p[3]), parts)):
            for e in range(lo, hi):
                if e in want:
                    out[e] = t[e - lo]
        return out

    @property
    def quant_method(self) -> str:
        """"mxfp4" / "mxfp8" for a pre-quantized checkpoint (routed experts only), else "" (bf16)."""
        return (self.cfg.get("quantization_config") or {}).get("quant_method", "")

    def layer(self, i: int, experts=None) -> dict:
        """Layer i's tensors keyed by their names below ``layers.<i>.``."""
        pre = f"layers.{i}."
        out = {}
        for k in [k for k in self.index if k.startswith(pre)]:
            short = k[len(pre):]
            # expert slabs (weights, and the MX scales of a pre-quantized checkpoint) by expert
            out[short] = self.get(k, experts) if isinstance(self.index[k], list) else self.get(k)
        return out
