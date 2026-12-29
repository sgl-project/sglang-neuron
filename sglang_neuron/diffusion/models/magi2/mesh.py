# SPDX-License-Identifier: Apache-2.0
"""The 64-rank TP8 x Ulysses8 mesh MAGI-2 runs on a trn2.48xlarge (LNC 2).

MAGI-2's own layout (every rank one Ulysses rank, dense weights replicated) holds ~36 GB of dense weights a rank,
more than a NeuronCore's 24 GB. Here the dense weights are tensor parallel and the sequence is split twice:

- **SP (Ulysses) group** ``j``: the 8 consecutive ranks ``[8j, 8j + 8)``, both devices ``2j, 2j + 1`` whole. The
  Neuron runtime runs an ``all_to_all`` only over such blocks. Every member holds TP shard ``t = j``: query heads
  ``8t .. 8t + 7``, key / value head ``t``, MoE heads ``2t, 2t + 1``.
- **TP group** ``k``: one core of each of the 8 device pairs, the pair's side alternating with its parity, so its 8
  devices are connected on the 4 x 4 torus (a stride-8 group, ``{c, c + 8, ...}``, is not: the runtime has no
  algorithm for it). Every member holds the rows of sequence chunk ``k``; member ``t`` its ``t``-th sub-chunk.

A rank's rows of the residual stream are sub-chunk ``t`` of chunk ``k``: ``Lp / 64`` contiguous rows. Within an SP
group the members hold chunks in the order ``chunk_of(8j + s)``, a permutation of 0..7 (identity for even ``j``), so
every row gathered over an SP group is in that order; :func:`sp_gather_order` gives it.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

WORLD = 64
TP = 8
SP = 8
CORES_PER_DEVICE = 4


def sp_groups() -> list[list[int]]:
    return [list(range(SP * j, SP * j + SP)) for j in range(TP)]


def tp_groups() -> list[list[int]]:
    groups = []
    for k in range(SP):
        group = []
        for j in range(TP):
            side = (k // CORES_PER_DEVICE + j) % 2
            group.append(CORES_PER_DEVICE * (2 * j + side) + k % CORES_PER_DEVICE)
        groups.append(group)
    return groups


def tp_shard_of(rank: int) -> int:
    """The TP shard (= SP group) of ``rank``."""
    return rank // SP


def sp_index_of(rank: int) -> int:
    """``rank``'s place in its SP group."""
    return rank % SP


def chunk_of(rank: int) -> int:
    """The sequence chunk (= TP group) of ``rank``."""
    j, s = tp_shard_of(rank), sp_index_of(rank)
    side = (s // CORES_PER_DEVICE + j) % 2
    return CORES_PER_DEVICE * side + s % CORES_PER_DEVICE


def sp_gather_order(tp_shard: int) -> list[int]:
    """The chunks in the order an SP gather of TP shard ``tp_shard`` concatenates them."""
    return [chunk_of(SP * tp_shard + s) for s in range(SP)]


def own_rows(rank: int, total: int) -> tuple[int, int]:
    """``[start, end)`` of ``rank``'s rows of a ``total``-row sequence."""
    if total % WORLD:
        raise ValueError(f"{total} rows do not split over {WORLD} ranks")
    sub = total // WORLD
    start = chunk_of(rank) * (total // SP) + tp_shard_of(rank) * sub
    return start, start + sub


def world_gather_order(total: int) -> list[tuple[int, int]]:
    """Each rank's ``own_rows``, in rank order: a world all-gather of the ranks' rows concatenates these ranges."""
    return [own_rows(r, total) for r in range(WORLD)]


@dataclass
class Mesh:
    """This rank's groups and places, built once per process (every rank must build it, in the same order)."""

    rank: int
    tp_group: object
    sp_group: object
    world_group: object

    @property
    def tp_shard(self) -> int:
        return tp_shard_of(self.rank)

    @property
    def sp_index(self) -> int:
        return sp_index_of(self.rank)

    @property
    def chunk(self) -> int:
        return chunk_of(self.rank)


@functools.lru_cache(maxsize=1)
def build() -> Mesh:
    """Create the TP and SP groups on the world (a collective call: every rank, once) and register their full
    partitions with torch-neuronx's collective lowering."""
    import torch.distributed as dist

    from sglang_neuron.diffusion.neuron_api import register_process_group_replica_groups

    rank, world = dist.get_rank(), dist.get_world_size()
    if world != WORLD:
        raise ValueError(f"MAGI-2 on Neuron runs on {WORLD} ranks (TP {TP} x Ulysses {SP}), not {world}")
    mine = {}
    for name, parts in (("sp", sp_groups()), ("tp", tp_groups())):
        for ranks in parts:
            group = dist.new_group(ranks)
            if rank in ranks:
                mine[name] = group
        register_process_group_replica_groups(mine[name].group_name, parts)
    world_group = dist.new_group(list(range(WORLD)))
    register_process_group_replica_groups(world_group.group_name, [list(range(WORLD))])
    return Mesh(rank=rank, tp_group=mine["tp"], sp_group=mine["sp"], world_group=world_group)
