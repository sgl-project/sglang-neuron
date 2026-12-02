# SPDX-License-Identifier: Apache-2.0
"""The operand layout of an Ergo pack (pack_model.py, pack_dec.py): the per-layer keys, their shapes, and the one
loader that reads a rank's operands of a layer (serve/weights.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

COMMON = ("attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm", "gres_attn", "gres_ffn", "qn", "kn")
PER_J = ("wqkv", "wo")
MOE_COMMON = ("gate", "router_bias", "sh_scale")
MOE_PER_J = ("sh_up", "sh_dn")
MOE_PER_RANK = ("gid", "up_w", "up_s", "dn_w", "dn_s", "esc")
DENSE_PER_J = ("d_up", "d_dn")


def layer_kind(i: int, n_dense: int = 1, every: int = 4) -> str:
    if i < n_dense:
        return "dense"
    return "global" if (i + 1) % every == 0 else "local"


SEG_KEYS = ("attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm", "gres_attn", "gres_ffn", "wqkv", "qn", "kn",
            "wo", "gate", "router_bias", "sh_up", "sh_dn", "sh_scale", "gid", "up_w", "up_s", "dn_w", "dn_s", "esc")
SEG_SHAPES = {"gate": ((8192, 256), np.uint16), "router_bias": ((1, 256), np.float32), "sh_up": ((8192, 1024), np.uint16),
              "sh_dn": ((1024, 8192), np.uint16), "sh_scale": ((1, 8192), np.float32), "gid": ((1, 16), np.float32),
              "up_w": ((16, 128, 16, 512), np.uint32), "up_s": ((16, 16, 16, 512), np.uint8),
              "dn_w": ((16, 128, 8, 1024), np.uint32), "dn_s": ((16, 16, 8, 1024), np.uint8),
              "esc": ((16, 1024), np.float32)}


MX_WORD_KEYS = ("up_w", "dn_w")


def expert_word_dtype(pack) -> np.dtype:
    """The routed experts' x4 word dtype of ``pack``: uint32 (MXFP8) or uint16 (MXFP4, pack_model.py of an mxfp4
    checkpoint), read from the first MoE layer's up_w header (pack_dec.py packs keep the words as they are)."""
    for i in range(1, 64):
        f = Path(pack) / f"L{i:02d}" / "up_w.npy"
        if f.exists():
            # uint16 words = MXFP4; anything else is served as the MXFP8 pack always was
            return np.dtype(np.uint16 if np.load(f, mmap_mode="r").dtype == np.uint16 else np.uint32)
    return np.dtype(np.uint32)


def seg_shapes(pack) -> dict:
    """SEG_SHAPES with the expert words in ``pack``'s dtype (expert_word_dtype)."""
    wdt = expert_word_dtype(pack)
    if wdt == np.uint32:
        return SEG_SHAPES
    return {k: (shp, wdt if k in MX_WORD_KEYS else dt) for k, (shp, dt) in SEG_SHAPES.items()}


def layer_operands(pack, i, j, r):
    """Rank r's (= 8 d + j) operands of layer i from the pack (pack_model.py layout), keyed by SEG_KEYS (the segment
    and decode-step stacks' keys, every layer the same shapes), and layer i's dense FFN slices (d_up, d_dn) or None:
    COMMON / MOE_COMMON as stored, PER_J / MOE_PER_J at position j, MOE_PER_RANK at rank r; the dense layer's MoE
    entries are zeros of SEG_SHAPES."""
    d = Path(pack) / f"L{i:02d}"
    ld = lambda name: np.load(d / f"{name}.npy", mmap_mode="r")  # noqa: E731
    ops = {k: np.asarray(ld(k)) for k in COMMON}
    ops.update({k: np.asarray(ld(k)[j]) for k in PER_J})
    if layer_kind(i) == "dense":
        ops.update({k: np.zeros(shp, dt) for k, (shp, dt) in seg_shapes(pack).items()})
        return ops, (np.asarray(ld("d_up")[j]), np.asarray(ld("d_dn")[j]))
    ops.update({k: np.asarray(ld(k)) for k in MOE_COMMON})
    ops.update({k: np.asarray(ld(k)[j]) for k in MOE_PER_J})
    ops.update({k: np.asarray(ld(k)[r]) for k in MOE_PER_RANK})
    return ops, None
