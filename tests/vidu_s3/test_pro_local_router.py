# SPDX-License-Identifier: Apache-2.0
"""pro_bf16.moe_forward (each rank routes its own rows) against SGLang's routing of the whole sequence, over gloo."""

import collections
import os
import socket
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

HIDDEN, EXPERTS, TOP_K = 64, 16, 4


def _weights():
    g = torch.Generator().manual_seed(0)
    return dict(
        proj=torch.randn(HIDDEN, HIDDEN, generator=g) / HIDDEN**0.5,
        gate=torch.randn(EXPERTS, HIDDEN, generator=g) / HIDDEN**0.5,
        bias=torch.randn(EXPERTS, generator=g) * 0.1,
        experts=torch.randn(EXPERTS, HIDDEN, HIDDEN, generator=g) / HIDDEN**0.5,
    )


def _reference(x, w):
    """Pro's router and experts on one rank, full widths."""
    logits = F.linear(F.gelu(F.linear(x, w["proj"])).float(), w["gate"].float())
    scores = logits.sigmoid()
    indices = (scores + w["bias"]).topk(TOP_K, dim=-1).indices
    weights = scores.gather(-1, indices)
    weights = weights / weights.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    for k in range(TOP_K):
        expert = w["experts"][indices[:, k]]
        out += weights[:, k : k + 1] * torch.einsum("th,tho->to", x, expert)
    return out, indices


def _rank(rank, size, port, total, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=size)
    torch.set_grad_enabled(False)
    try:
        from sglang_neuron.diffusion.models.vidu_s3 import pro_bf16

        w = _weights()
        x = torch.randn(total, HIDDEN, generator=torch.Generator().manual_seed(1))
        counts = pro_bf16.sequence_counts(total, None if size == 1 else dist.group.WORLD)
        band = HIDDEN // size
        router = types.SimpleNamespace(
            proj=torch.nn.Linear(HIDDEN, band, bias=False), gate=torch.nn.Linear(band, EXPERTS, bias=False),
            expert_bias=w["bias"], top_k=TOP_K)
        router.proj.weight.data = w["proj"][rank * band : (rank + 1) * band].clone()
        router.gate.weight.data = w["gate"][:, rank * band : (rank + 1) * band].clone()
        local = EXPERTS // size
        seen = {}

        def run_experts(tokens, weights, indices):
            seen["weights"], seen["indices"] = weights, indices
            out = torch.zeros_like(tokens)
            for k in range(TOP_K):
                mine = (indices[:, k] >= rank * local) & (indices[:, k] < (rank + 1) * local)
                expert = w["experts"][indices[:, k].clamp(0, EXPERTS - 1)]
                out += (weights[:, k] * mine)[:, None] * torch.einsum("th,tho->to", tokens, expert)
            return out

        moe = types.SimpleNamespace(tp_group=dist.group.WORLD, router=router, _run_experts=run_experts)
        start = sum(counts[:rank])
        mine = x[start : start + counts[rank]]
        out = pro_bf16.moe_forward(moe, mine, counts)
        want, want_indices = _reference(x, w)
        width = max(counts)
        assert out.shape == (width, HIDDEN)
        torch.testing.assert_close(out[: counts[rank]], want[start : start + counts[rank]], rtol=1e-4, atol=1e-4)
        assert not out[counts[rank] :].any()
        # padding rows: zero weights; real rows: SGLang's experts
        routed = seen["indices"].view(size, width, TOP_K)
        for r, c in enumerate(counts):
            begin = sum(counts[:r])
            assert torch.equal(routed[r, :c], want_indices[begin : begin + c])
            assert not seen["weights"].view(size, width, TOP_K)[r, c:].any()
        queue.put((rank, None))
    except Exception as error:  # noqa: BLE001
        queue.put((rank, repr(error)))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("size,total", [(4, 10), (4, 12), (2, 7)])
def test_local_router_matches_global(size, total):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_rank, args=(r, size, port, total, queue)) for r in range(size)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=120) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    assert all(v is None for v in results.values()), results


def _padded_rank(rank, size, port, total, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=size)
    torch.set_grad_enabled(False)
    try:
        from sglang_neuron.diffusion.models.vidu_s3 import pro_bf16

        group = dist.group.WORLD
        x = torch.randn(total, HIDDEN, generator=torch.Generator().manual_seed(2))
        counts = pro_bf16.sequence_counts(total, group)
        start = sum(counts[:rank])
        mine = x[start : start + counts[rank]]
        padded = pro_bf16.gather_padded(mine, counts, group)
        assert padded.shape[0] == size * max(counts)
        assert torch.equal(pro_bf16.drop_padding(padded, counts, group), x)
        assert torch.equal(pro_bf16.drop_padding(padded @ padded.new_ones(HIDDEN, 3), counts, group),
                           x @ x.new_ones(HIDDEN, 3))
        # the dense MLP: padded in, reduce-scattered out, as SGLang's gather / MLP / reduce_scatter_sequence
        g = torch.Generator().manual_seed(3)
        fc1, fc2 = torch.randn(2 * HIDDEN, HIDDEN, generator=g), torch.randn(HIDDEN, 2 * HIDDEN, generator=g)
        band = 2 * HIDDEN // size
        mlp = types.SimpleNamespace(
            tp_group=group,
            linear_fc1=lambda t: F.linear(t, fc1[rank * band : (rank + 1) * band]),
            linear_fc2=lambda t: F.linear(t, fc2[:, rank * band : (rank + 1) * band]))
        out = pro_bf16.mlp_forward(mlp, mine, counts)
        want = F.linear(F.gelu(F.linear(x, fc1)), fc2)[start : start + counts[rank]]
        torch.testing.assert_close(out[: counts[rank]], want, rtol=1e-4, atol=1e-3)
        assert not out[counts[rank] :].any()
        # attention rows in the padded layout to the all-to-all, as the real rows through heads_to_sequence
        heads = torch.randn(padded.shape[0], size, 8, generator=torch.Generator().manual_seed(4))
        want = pro_bf16.heads_to_sequence(pro_bf16.drop_padding(heads, counts, group), counts, group)
        assert torch.equal(pro_bf16.padded_heads_to_sequence(heads, counts, group), want)
        phases = collections.namedtuple("Phases", "cos sin widths")(
            torch.arange(total * 2.0).view(total, 2), torch.zeros(total, 2), (4,))
        got = pro_bf16.pad_phases(phases, counts, group)
        assert torch.equal(pro_bf16.drop_padding(got.cos, counts, group), phases.cos) and got[2] == (4,)
        queue.put((rank, None))
    except Exception as error:  # noqa: BLE001
        queue.put((rank, repr(error)))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("size,total", [(4, 10), (4, 12)])
def test_padded_sequence(size, total):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_padded_rank, args=(r, size, port, total, queue)) for r in range(size)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=120) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    assert all(v is None for v in results.values()), results
