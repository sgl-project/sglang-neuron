# SPDX-License-Identifier: Apache-2.0
"""Ergo model dimensions and what the trn3 prefill kernels assume of them.

``ErgoDims.from_hf`` reads a checkpoint's config (HF ``config.json`` keys of ``ErgoForCausalLM``); ``problems()``
lists what the kernels in ``kernels/`` cannot run (empty: they can). The kernels hard-code Ergo's shape: 64 layers
in 16 groups of three sliding-window layers and one global layer, GQA 64 / 8 heads of 128, 256 non-gated ReLU^2
experts of width 4096 with top-8 sigmoid routing, one leading dense ReLU^2 block, a shared expert, and the 128-rank
layout of a trn3.48xlarge (16 devices x 8 cores at LNC1: attention CP16 x TP8, MoE EP16 x TP8).
"""
from __future__ import annotations

from dataclasses import dataclass

P = 128
WORLD = 128
DEVICES = 16
DEVICE_RANKS = 8
HALO = 512


def _get(cfg, name, default=None):
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


@dataclass(frozen=True)
class ErgoDims:
    hidden: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab: int
    global_every: int
    window: int
    num_experts: int
    top_k: int
    moe_intermediate: int
    shared_intermediate: int
    dense_intermediate: int
    num_dense: int
    rope_theta: float
    rms_eps: float
    routed_scaling: float
    routing: str
    load_balance: str
    expert_output_norm: bool
    global_attention_scale: object

    @classmethod
    def from_hf(cls, hf_config) -> "ErgoDims":
        c = hf_config
        return cls(
            hidden=int(_get(c, "hidden_size")), num_layers=int(_get(c, "num_hidden_layers")),
            num_heads=int(_get(c, "num_attention_heads")), num_kv_heads=int(_get(c, "num_key_value_heads")),
            head_dim=int(_get(c, "head_dim", 128)), vocab=int(_get(c, "vocab_size")),
            global_every=int(_get(c, "global_attention_every_n_layers", 4)),
            window=int(_get(c, "local_attention_window", 512)), num_experts=int(_get(c, "num_experts", 0)),
            top_k=int(_get(c, "num_experts_per_tok", 0)), moe_intermediate=int(_get(c, "moe_intermediate_size", 0)),
            shared_intermediate=int(_get(c, "shared_intermediate_size", 0)),
            dense_intermediate=int(_get(c, "first_dense_intermediate_size", 0)),
            num_dense=int(_get(c, "num_dense_blocks", 0)), rope_theta=float(_get(c, "rope_theta", 1e6)),
            rms_eps=float(_get(c, "rms_norm_eps", 1e-12)),
            routed_scaling=float(_get(c, "moe_routed_scaling_factor", 1.0)),
            routing=str(_get(c, "moe_routing_method", "")), load_balance=str(_get(c, "moe_load_balance_strategy", "")),
            expert_output_norm=bool(_get(c, "moe_expert_output_rms_norm", False)),
            global_attention_scale=_get(c, "global_attention_scale"),
        )

    def is_global(self, layer: int) -> bool:
        """Global (NoPE, full causal) every ``global_every``-th layer (1-indexed), else sliding window + RoPE."""
        return (layer + 1) % self.global_every == 0

    def is_moe(self, layer: int) -> bool:
        return layer >= self.num_dense

    def problems(self) -> list:
        """What the prefill kernels cannot run for this model (empty: they can)."""
        want = dict(hidden=8192, num_layers=64, num_heads=64, num_kv_heads=8, head_dim=128, global_every=4,
                    window=512, num_experts=256, top_k=8, moe_intermediate=4096, shared_intermediate=8192,
                    dense_intermediate=32768, num_dense=1)
        out = [f"{k} is {getattr(self, k)}; the kernels hard-code {v}" for k, v in want.items() if getattr(self, k) != v]
        if self.routing != "sigmoid_topk":
            out.append(f"moe_routing_method {self.routing!r}: the router kernel is sigmoid top-k")
        if self.load_balance != "deepseek":
            out.append(f"moe_load_balance_strategy {self.load_balance!r}: the router adds the aux-loss-free bias")
        if not self.expert_output_norm:
            out.append("the expert kernels apply each expert's output RMSNorm (moe_expert_output_rms_norm)")
        if self.global_attention_scale is not None:
            out.append("global_attention_scale is set: the attention kernel uses head_dim^-0.5 on every layer")
        return out


def chunk_problems(T: int) -> list:
    """What a prefill chunk of T tokens does not fit (empty: it fits): every rank holds whole 128-row tiles, a device
    block is at least the sliding-window halo."""
    out = []
    if T % (WORLD * P):
        out.append(f"chunk {T} is not a multiple of {WORLD * P} (128 rows on each of 128 ranks)")
    elif T // DEVICES < HALO:
        out.append(f"chunk {T}: a device block of {T // DEVICES} tokens is shorter than the {HALO}-token halo")
    return out
