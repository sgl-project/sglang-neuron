# SPDX-License-Identifier: Apache-2.0
"""``tp_attention.shard`` against the unsharded attention, on the host, without a process group.

Each simulated TP rank runs with an all-reduce that returns its partial sum; the ranks' partial outputs must add up to
the unsharded module's output, and their caption / reference K and V must be the unsharded ones' head bands."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from sglang_neuron.diffusion.models.vidu_s3 import patches, tp_attention

patches.install()

from sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini import DenseAttention  # noqa: E402
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner import RefinerAttention  # noqa: E402
from sglang.kernels.ops.attention.vidu_s3_rope import temporal_rotary  # noqa: E402
from sglang.kernels.ops.attention.vidu_s3_rope import video_rotary as rope  # noqa: E402

HIDDEN, HEADS, TP = 256, 8, 4


class PartialSum:
    """A TP group of ``world_size`` whose all-reduce leaves this rank's partial sum."""

    def __init__(self, rank):
        self.world_size, self.rank_in_group = TP, rank

    def all_reduce(self, x):
        return x


def _close(name, got, want):
    err = (got.float() - want.float()).abs().max().item()
    scale = want.float().abs().max().item()
    assert err <= 2e-2 * scale + 1e-3, f"{name}: max |err| {err} vs max |ref| {scale}"


def _init(module):
    torch.manual_seed(0)
    for p in module.parameters():
        p.data = torch.randn_like(p, dtype=torch.float32).mul_(0.05).to(p.dtype)
    return module


@pytest.fixture(autouse=True)
def _cpu_attention():
    from sglang.multimodal_gen.runtime.layers.attention import selector
    from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context

    # LocalAttention picks its backend from the server args; the default TORCH_SDPA is all this needs.
    defaults = SimpleNamespace(attention_backend=None, attention_backend_config={}, component_attention_backends={},
                               component_attention_backend_roles={}, enable_attention_backend_autotune=False)
    before = selector.get_global_server_args
    selector.get_global_server_args = lambda: defaults
    try:
        with torch.inference_mode(), set_forward_context(current_timestep=0, attn_metadata=None):
            yield
    finally:
        selector.get_global_server_args = before


def test_dense():
    full = _init(DenseAttention(HIDDEN, HEADS, avatar=False, last=False, quantized=False, dtype=torch.bfloat16))
    head_dim = HIDDEN // HEADS
    reference = torch.randn(2 * 16, HIDDEN, dtype=torch.bfloat16)
    caption = torch.randn(5, HIDDEN, dtype=torch.bfloat16)
    ref_rope = rope(((2, 4, 4),), 0, head_dim, "cpu", mode="exp2", pinned=True)
    # The one-row segment table upstream's Editing prefill builds (mini.py: temporal_rotary(2, 1, ...)).
    segment = temporal_rotary(2, 1, head_dim, "cpu", mode="pow", dtype=torch.bfloat16)
    want = full.prefill_editing(reference, caption, ref_rope, segment)
    ref_out, cap_out, keys = 0, 0, []
    for rank in range(TP):
        shard = copy.deepcopy(full)
        tp_attention.shard(shard, PartialSum(rank))
        r, c, kv = shard.prefill_editing(reference, caption, ref_rope, segment)
        ref_out, cap_out = ref_out + r.float(), cap_out + c.float()
        keys.append(kv)
    _close("dense reference_out", ref_out, want[0])
    _close("dense caption_out", cap_out, want[1])
    for i, label in enumerate(("reference", "caption")):
        for j, kv_name in enumerate(("k", "v")):
            got = torch.cat([kv[i][j] for kv in keys], dim=1)
            _close(f"dense {label} {kv_name}", got, want[2][i][j])


def test_refiner():
    full = _init(RefinerAttention(HIDDEN, HEADS, avatar=False, quantized=False))
    head_dim = HIDDEN // HEADS
    video = torch.randn(1, 2 * 16, HIDDEN, dtype=torch.bfloat16)
    video_rope = rope(((2, 4, 4),), 0, head_dim, "cpu", mode="exp")
    want, _ = full(video, None, video_rope, None)
    got = 0
    for rank in range(TP):
        shard = copy.deepcopy(full)
        tp_attention.shard(shard, PartialSum(rank))
        out, _ = shard(video, None, video_rope, None)
        got = got + out.float()
    _close("refiner x_out", got, want)
