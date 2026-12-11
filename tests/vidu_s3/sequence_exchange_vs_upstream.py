# SPDX-License-Identifier: Apache-2.0
"""``sequence_exchange`` against SGLang's ``layers.sequence_to_heads`` / ``heads_to_sequence``, over 4 gloo ranks on the
host, for even and uneven token counts; the results must be equal element for element.

    TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=<sglang>/python:<sglang-neuron> python tests/vidu_s3/sequence_exchange_vs_upstream.py
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4


def _run(rank: int) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29531")
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import layers

    from sglang_neuron.diffusion.models.vidu_s3 import sequence_exchange as ours

    group = dist.group.WORLD
    for counts in ((6, 6, 6, 6), (7, 6, 6, 6), (25, 25, 24, 24), (3, 0, 0, 0)):
        torch.manual_seed(rank)
        value = torch.randn(counts[rank], 8, 3, 16)  # [local tokens, heads, 3, head_dim]
        want = layers.sequence_to_heads(value, counts, group)
        got = ours.sequence_to_heads(value, counts, group)
        assert torch.equal(got, want), f"sequence_to_heads {counts}"
        back_want = layers.heads_to_sequence(want, counts, group)
        back_got = ours.heads_to_sequence(want, counts, group)
        assert torch.equal(back_got, back_want), f"heads_to_sequence {counts}"
        assert torch.equal(back_got, value), f"round trip {counts}"
    dist.barrier()
    if rank == 0:
        print("OK")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(_run, nprocs=WORLD)
