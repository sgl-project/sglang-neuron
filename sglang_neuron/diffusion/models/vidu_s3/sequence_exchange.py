# SPDX-License-Identifier: Apache-2.0
"""SGLang's Vidu S3 Ulysses exchange as equal-split all_to_alls, which torch-neuronx lowers in a graph.

``layers.sequence_to_heads`` / ``heads_to_sequence`` swap a sequence shard for a head band with one
``all_to_all_single`` whose split sizes are the ranks' token counts. When the counts differ (the refiner's video
tokens do not divide over the Ulysses group), that is an ``all_to_all_v`` of a 5-D tensor, which torch-neuronx fails to
lower to StableHLO ("failed to legalize unresolved materialization"). These versions pad each rank's tokens to the
largest count, exchange one 2-D tensor in equal blocks, and drop the padding: the same result, row for row.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as dist
from torch import Tensor

#: layers.sequence_to_heads / heads_to_sequence at fba287ba.
UPSTREAM_MD5 = {
    "sequence_to_heads": "710c18b8148c650e56d5ede65c90b281",
    "heads_to_sequence": "7585073515fe85dc0656609196ef4978",
}


def _pad_tokens(value: Tensor, width: int) -> Tensor:
    """``value`` ``[..., tokens, *rest]`` (tokens at dim 1) padded with zeros to ``width`` tokens."""
    missing = width - value.shape[1]
    if missing == 0:
        return value
    return torch.cat([value, value.new_zeros((value.shape[0], missing, *value.shape[2:]))], dim=1)


def _exchange(blocks: Tensor, group) -> Tensor:
    """``blocks`` ``[size, ...]``, block ``j`` to rank ``j``; returns ``[size, ...]``, block ``i`` from rank ``i``."""
    send = blocks.reshape(blocks.shape[0], -1).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    return received.reshape(blocks.shape)


def sequence_to_heads(value: Tensor, counts: Sequence[int], group) -> Tensor:
    """[local tokens, all heads, ...] -> [all tokens, local heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    local = counts[dist.get_rank(group)]
    heads = value.shape[1] // size
    tail = value.shape[2:]
    if sum(counts) == 0:
        return value.new_empty((0, heads, *tail))
    width = max(counts)
    send = value.reshape(local, size, heads, *tail).movedim(1, 0)
    received = _exchange(_pad_tokens(send, width), group)
    if min(counts) == width:
        return received.reshape(size * width, heads, *tail)
    return torch.cat([received[rank, :count] for rank, count in enumerate(counts)])


def heads_to_sequence(value: Tensor, counts: Sequence[int], group) -> Tensor:
    """[all tokens, local heads, ...] -> [local tokens, all heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    if sum(counts) == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    local = counts[dist.get_rank(group)]
    width = max(counts)
    if min(counts) == width:
        send = value.reshape(size, width, *value.shape[1:])
    else:
        send = torch.stack([_pad_tokens(part.unsqueeze(0), width)[0] for part in torch.split(value, list(counts))])
    received = _exchange(send, group)[:, :local]
    return received.movedim(0, 1).flatten(1, 2).contiguous()


def install() -> None:
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import layers, mini, refiner

    from sglang_neuron.sglang_patches import source_guard

    for name, md5 in UPSTREAM_MD5.items():
        source_guard.check(getattr(layers, name), md5, f"{layers.__name__}.{name}", __name__)
    for module in (layers, mini, refiner):
        module.sequence_to_heads = sequence_to_heads
        module.heads_to_sequence = heads_to_sequence
