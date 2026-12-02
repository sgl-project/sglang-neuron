# SPDX-License-Identifier: Apache-2.0
"""One rank's Ergo weights on the device, from the pack (pack_model.py layout), shared by the prefill and the decode
graphs of an aggregated server.

The decode step takes whole-model stacks (leading dim = layer, 64), the prefill segments [4, ...] stacks of their
layers. One copy holds both: each key is one [64, ...] device stack, filled layer by layer from the pack
(pack_layout.layer_operands) so a rank never holds a key's whole stack in host memory, and a
segment's operand is the stack's leading-dim view [4 s, 4 s + 4) (contiguous, no copy on the host side). Besides them:
layer 0's dense FFN slices (d_up / d_dn), two [128, 128] zero stand-ins the segments after the first take for them, the
head (final_norm [1, H] fp32, w_head [H, V / 128] bf16 = the rank's vocabulary columns) and the rank's embedding shard
(fp32 [V / 128, H], with a zero row first for the decode graph's out-of-shard tokens).

Dtypes as the kernels were compiled with: bf16 for the pack's uint16 arrays, fp32, uint8; the MX weight words
(up_w / dn_w, uint32 in an MXFP8 pack, uint16 in an MXFP4 one) are held as int32 / int16 (torch-neuronx has no uint32
device factory) and reinterpreted as uint32 / uint16 inside the NKI trace (serve/kernels.py), as the GLM-5.2 wrapper reinterprets its uint16 MX tiles.

Expert-TP decode (``SGLANG_NEURON_ERGO_DECODE_MOE=tp``): the decode step's routed experts come from the decode pack
(pack_dec.py, ``SGLANG_NEURON_ERGO_DECODE_PACK``): the same five keys (up_w, up_s, dn_w, dn_s, esc) in the expert-TP
shapes (or, from a ``--blob`` pack, the slot-blob shapes: up_w / up_s hold a slot's up and down bytes in one row,
dn_w / dn_s are shape-only placeholders; decode/moe_tp.py tells them apart by up_w's rank). A PD decode node holds only
those; an aggregated server holds both (the prefill segments keep EP16 x TP8, the
decode graph takes ``decode_stack``), i.e. the routed experts twice.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import torch

from sglang_neuron.models.ergo.serve import layout as L

logger = logging.getLogger(__name__)

PACK_ENV = "SGLANG_NEURON_ERGO_PACK"
# the 21 stacked keys, in the kernels' order (kernels/layer.SEG_STACKED == decode/step.STACKED)
STACKED = ("attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm", "gres_attn", "gres_ffn", "wqkv", "qn", "kn",
           "wo", "gate", "router_bias", "sh_up", "sh_dn", "sh_scale", "gid", "up_w", "up_s", "dn_w", "dn_s", "esc")
N_LAYERS = 64
# the routed-expert keys the decode pack replaces, and their expert-TP per-rank shapes (pack_dec.py)
TP_KEYS = ("up_w", "up_s", "dn_w", "dn_s", "esc")
TP_SHAPES = {"up_w": ((256, 128, 16, 32), np.uint32), "up_s": ((256, 16, 16, 32), np.uint8),
             "dn_w": ((256, 128, 8, 64), np.uint32), "dn_s": ((256, 16, 8, 64), np.uint8),
             "esc": ((256, 64), np.float32)}
# the slot-blob decode pack (pack_dec.py --blob, layout.json {"blob": 1})
TP_BLOB_SHAPES = {"up_w": ((256, 128, 1024), np.uint32), "up_s": ((256, 16, 1024), np.uint8),
                  "dn_w": ((1, 1, 8, 64), np.uint32), "dn_s": ((1, 1, 8, 64), np.uint8),
                  "esc": ((256, 64), np.float32)}


def tp_shapes(pack: str) -> dict:
    """The expert-TP per-rank shapes of the decode pack ``pack`` (its layout.json marks the slot-blob layout), the
    expert words in the pack's dtype (uint32 MXFP8 / uint16 MXFP4, pack_layout.expert_word_dtype)."""
    from sglang_neuron.models.ergo.pack_layout import MX_WORD_KEYS, expert_word_dtype
    marker = Path(pack) / "layout.json"
    blob = marker.is_file() and bool(json.loads(marker.read_text()).get("blob"))
    wdt = expert_word_dtype(pack)
    if blob and wdt != np.uint32:
        raise ValueError(f"{pack}: the slot-blob decode pack is MXFP8 only")
    shapes = TP_BLOB_SHAPES if blob else TP_SHAPES
    if wdt == np.uint32:
        return shapes
    return {k: (shp, wdt if k in MX_WORD_KEYS else dt) for k, (shp, dt) in shapes.items()}


def pack_dir() -> str:
    """The pack this launch serves (``SGLANG_NEURON_ERGO_PACK``)."""
    path = os.environ.get(PACK_ENV, "").strip()
    if not path or not os.path.isdir(path):
        raise ValueError(f"{PACK_ENV}={path!r}: the Ergo graphs load their per-rank operands from the pack "
                         "pack_model.py writes (L00..L63, head/, emb/); set it to that directory")
    return path


def decode_pack_dir() -> str:
    """The expert-TP decode pack (``SGLANG_NEURON_ERGO_DECODE_PACK``, written by pack_dec.py)."""
    path = os.environ.get(L.DECODE_PACK_ENV, "").strip()
    marker = Path(path) / "layout.json" if path else None
    if not path or not marker.is_file() or json.loads(marker.read_text()).get("moe") != "tp":
        raise ValueError(f"{L.DECODE_PACK_ENV}={path!r}: {L.DECODE_MOE_ENV}=tp loads the decode step's routed "
                         "experts from the pack pack_dec.py writes (layout.json {\"moe\": \"tp\"}); set it to that "
                         "directory")
    return path


def tp_expert_operands(pack: str, layer: int, rank: int) -> dict:
    """Rank ``rank``'s expert-TP routed experts of layer ``layer`` (zeros for the dense layer 0)."""
    d = Path(pack) / f"L{layer:02d}"
    shapes = tp_shapes(pack)
    if not (d / "up_w.npy").exists() or layer == 0:
        return {k: np.zeros(shp, dt) for k, (shp, dt) in shapes.items()}
    ops = {k: np.asarray(np.load(d / f"{k}.npy", mmap_mode="r")[rank]) for k in TP_KEYS}
    for k, (shp, dt) in shapes.items():
        if ops[k].shape != shp or ops[k].dtype != dt:
            raise ValueError(f"{d}/{k}.npy rank {rank}: {ops[k].dtype} {ops[k].shape}, expected {dt} {shp} "
                             "(not a pack_dec.py pack)")
    return ops


def to_torch(array: np.ndarray, name: str = "") -> torch.Tensor:
    """A pack array as the torch tensor the kernels take: uint16 -> bf16, uint32 -> int32 (same bytes); the MX
    expert words (``name`` up_w / dn_w) in uint16 (MXFP4) -> int16, reinterpreted as uint16 in the trace."""
    a = np.ascontiguousarray(array)
    if a.dtype == np.uint16 and name in ("up_w", "dn_w"):
        return torch.from_numpy(a.view(np.int16))
    if a.dtype == np.uint16:
        return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
    if a.dtype == np.uint32:
        return torch.from_numpy(a.view(np.int32))
    return torch.from_numpy(a)


def _put(stacks: dict, name: str, layer: int, value: torch.Tensor, device) -> None:
    """Copy ``value`` into layer ``layer`` of the [64, ...] stack ``name`` on ``device`` (allocated at the first layer)
    (the Kimi-K3 decode loader's put_layer)."""
    stack = stacks.get(name)
    if stack is None:
        stack = stacks[name] = torch.empty((N_LAYERS, *value.shape), dtype=value.dtype, device=device)
    elif tuple(stack.shape[1:]) != tuple(value.shape) or stack.dtype != value.dtype:
        raise ValueError(f"layer {layer} of {name} is {value.dtype} {tuple(value.shape)}; the stack is "
                         f"{stack.dtype} {tuple(stack.shape[1:])}")
    stack[layer].copy_(value)


class ErgoWeights:
    """Rank ``rank``'s weights on ``device`` (the module docstring)."""

    def __init__(self, stacks: dict, d_up, d_dn, d_zero, final_norm, w_head, emb_pad, rank: int,
                 dec_stacks: dict | None = None):
        # d_zero: the [128, 128] stand-ins (up, down) of the segments after the first, two tensors: one tensor passed
        # twice would be one deduplicated graph input
        self.stacks, self.d_up, self.d_dn, self.d_zero = stacks, d_up, d_dn, tuple(d_zero)
        self.final_norm, self.w_head, self.emb_pad, self.rank = final_norm, w_head, emb_pad, int(rank)
        self.dec_stacks = dict(dec_stacks or {})

    def decode_stack(self, name: str):
        """The decode step's stack ``name``: the expert-TP experts when an aggregated server holds both layouts."""
        return self.dec_stacks.get(name, self.stacks[name])
    def segment(self, s: int) -> list:
        """Segment s's 21 operands: the stacks' layers [4 s, 4 s + 4), in STACKED order."""
        lo = L.SEGMENT_LAYERS * int(s)
        return [self.stacks[k][lo:lo + L.SEGMENT_LAYERS] for k in STACKED]

    @classmethod
    def load(cls, pack: str, rank: int, device, phases=("prefill", "decode")) -> "ErgoWeights":
        """``phases``: the graphs this process builds. With expert-TP decode the decode graph's routed experts come
        from the decode pack: in ``stacks`` on a decode-only node, in ``dec_stacks`` beside the prefill's EP ones on
        an aggregated server."""
        from sglang_neuron.models.ergo.pack_layout import layer_operands

        _, j = L.rank_coords(rank)
        tp = "decode" in phases and L.decode_moe() == "tp"
        tp_pack = decode_pack_dir() if tp else None
        keep_ep = "prefill" in phases or not tp
        stacks, dec_stacks, dense = {}, {}, None
        for layer in range(N_LAYERS):
            ops, d = layer_operands(pack, layer, j, rank)
            if d is not None:
                dense = d
            for name in STACKED:
                if name in TP_KEYS and not keep_ep:
                    continue
                _put(stacks, name, layer, to_torch(ops[name], name), device)
            if tp:
                for name, value in tp_expert_operands(tp_pack, layer, rank).items():
                    _put(dec_stacks if keep_ep else stacks, name, layer, to_torch(value, name), device)
        if dense is None:
            raise ValueError(f"{pack}: no dense layer among L00..L63 (layer 0 is Ergo's dense ReLU^2 block)")
        head = Path(pack) / "head"
        w_head = to_torch(np.load(head / f"w_r{rank:03d}.npy"))
        final_norm = to_torch(np.load(head / "final_norm.npy").astype(np.float32))
        emb = np.load(Path(pack) / "emb" / f"e_r{rank:03d}.npy", mmap_mode="r")
        emb_pad = torch.cat([torch.zeros(1, emb.shape[1], dtype=torch.float32), to_torch(np.asarray(emb, np.float32))])
        weights = cls(stacks, to_torch(dense[0]).to(device), to_torch(dense[1]).to(device),
                      [torch.zeros(128, 128, dtype=torch.bfloat16).to(device) for _ in range(2)],
                      final_norm.reshape(1, -1).to(device),
                      w_head.to(device), emb_pad.to(device), rank, dec_stacks)
        logger.info("[ergo] rank %d weights loaded from %s%s: %d stacks of %d layers, %.2f GB", rank, pack,
                    f" (decode experts: expert-TP from {tp_pack})" if tp else "", len(stacks), N_LAYERS,
                    sum(t.numel() * t.element_size() for t in [*stacks.values(), *dec_stacks.values()]) / 1e9)
        return weights
