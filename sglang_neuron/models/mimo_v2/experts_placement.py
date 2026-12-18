# SPDX-License-Identifier: Apache-2.0
"""MiMo-V2's expert placement: which checkpoint expert each EP slot holds, per layer
(``SGLANG_NEURON_MIMO_EXPERT_PLACEMENT``, a .npy of int [layers, experts]; row ``i`` the permutation of layer ``i``).

The expert-parallel MoE gives rank r the slots r * E_local .. (r + 1) * E_local - 1, and slot s holds the checkpoint's
expert ``perm[s]``: the router's rows and selection bias are permuted the same way, so the routing picks slot s exactly
where the checkpoint's router picks expert perm[s], and the MoE's output (each chosen expert's output times its
affinity, summed) is the checkpoint's. Only which rank computes which expert changes: a prefill chunk's MoE waits at
its all-reduce for its busiest rank, and a placement fitted to measured route counts (tools/mimo_v2/expert_placement)
spreads the busy experts over the ranks. Unset: slot s holds expert s."""

from __future__ import annotations

import functools
import os
import re
from typing import Optional

import torch

ENV = "SGLANG_NEURON_MIMO_EXPERT_PLACEMENT"


@functools.lru_cache(maxsize=None)
def _table(path: str):
    import numpy as np

    table = np.load(path)
    if table.ndim != 2:
        raise ValueError(f"{ENV}={path}: a placement is int [layers, experts], not shape {table.shape}")
    for i, row in enumerate(table):
        if sorted(row.tolist()) != list(range(table.shape[1])):
            raise ValueError(f"{ENV}={path}: row {i} is not a permutation of 0 .. {table.shape[1] - 1}")
    return table


def layer_perm(layer_key: str, num_experts: int) -> Optional[torch.Tensor]:
    """[experts] int64: the checkpoint expert each slot of layer ``layer_key`` (``layers.<i>``) holds, or None (the
    identity: no placement, or a layer it does not name)."""
    path = os.environ.get(ENV, "").strip()
    match = re.fullmatch(r"layers\.(\d+)", layer_key or "")
    if not path or match is None:
        return None
    table = _table(path)
    if table.shape[1] != num_experts:
        raise ValueError(f"{ENV}={path}: {table.shape[1]} experts a layer, the model has {num_experts}")
    layer = int(match.group(1))
    if layer >= table.shape[0]:
        return None
    perm = torch.as_tensor(table[layer], dtype=torch.int64)
    return None if bool((perm == torch.arange(num_experts)).all()) else perm
