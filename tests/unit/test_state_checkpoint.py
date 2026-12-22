# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from sglang_neuron.mem_cache.state_checkpoint import track_slot_of
from sglang_neuron.mem_cache.state_ops import TorchStateOps
from sglang_neuron.mem_cache.state_spec import CHANNEL_MAJOR, gdn_spec, kda_spec


@pytest.mark.parametrize("mask", [None, torch.tensor([False])])
def test_untracked_chunk_needs_no_capture_metadata(mask):
    batch = SimpleNamespace(mamba_track_mask=mask)
    assert track_slot_of(batch, sink=5, size=4) == 5


def _chunk(slot: int, hint: int = 3583) -> SimpleNamespace:
    return SimpleNamespace(
        mamba_track_mask=torch.tensor([True]),
        extend_prefix_lens=torch.tensor([2048]),
        seq_lens=torch.tensor([3583]),
        mamba_track_seqlens=torch.tensor([hint]),
        mamba_track_indices=torch.tensor([slot]),
    )


@pytest.mark.parametrize("slot", [1, 4])
def test_chunk_end_uses_tracking_slot(slot):
    assert track_slot_of(_chunk(slot), sink=5, size=4) == slot


@pytest.mark.parametrize("slot", [-1, 0, 5])
def test_tracked_chunk_rejects_noncanonical_slot(slot):
    with pytest.raises(RuntimeError, match=f"tracking slot {slot} is outside"):
        track_slot_of(_chunk(slot), sink=5, size=4)


def test_chunk_end_cannot_supply_intermediate_state():
    with pytest.raises(ValueError, match="in-forward capture"):
        track_slot_of(_chunk(2, hint=3073), sink=5, size=4)


@pytest.mark.parametrize("spec", [
    gdn_spec(layer_ids=(0, 2), tp_size=1, num_k_heads=1, num_v_heads=2, head_k_dim=4, head_v_dim=4, conv_kernel=4),
    kda_spec(layer_ids=(0, 2), tp_size=1, num_heads=2, head_dim=4, conv_kernel=4, conv_layout=CHANNEL_MAJOR),
], ids=["gdn", "kda"])
def test_restore_shared_checkpoint_into_independent_slots(spec):
    ops = TorchStateOps()
    checkpoint = track_slot_of(_chunk(2), sink=5, size=4)
    tensors = {}
    for component in spec.components:
        tensor = torch.zeros((spec.num_layers, 6, *component.shape), dtype=getattr(torch, component.dtype))
        tensor[:, 1] = torch.arange(tensor[:, 1].numel()).reshape_as(tensor[:, 1])
        tensors[component.name] = tensor
    expected = {name: tensor[:, 1].clone() for name, tensor in tensors.items()}
    ops.copy_slots(tensors, [1], [checkpoint])
    ops.clear_slots(tensors, [1])
    ops.copy_slots(tensors, [checkpoint, checkpoint], [3, 4])
    ops.clear_slots(tensors, [3])
    for name, tensor in tensors.items():
        assert torch.equal(tensor[:, checkpoint], expected[name])
        assert torch.equal(tensor[:, 4], expected[name])
        assert not tensor[:, [0, 1, 3, 5]].count_nonzero()
