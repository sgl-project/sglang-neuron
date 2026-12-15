# SPDX-License-Identifier: Apache-2.0
"""One sharded Wan decode window against the unsharded decoder, over 8 gloo ranks on the host.

A small random-weight ``WanDecoder3d`` (with its mid-block whole-frame attention) decodes one latent frame; each rank
decodes its block of a 2 x 4 grid through ``vae_shard.install_on_decoder`` (the halo exchanges, the sharded attention,
the matmul convolutions and norms), the blocks are gathered, and the frame must match the unsharded decode. Both the
default "line" halo and the "mask" halo are checked, and an even grid next to one with zero-padded blocks."""

from __future__ import annotations

import copy
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 8


def _decoder():
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanDecoder3d

    torch.manual_seed(0)
    decoder = WanDecoder3d(dim=16, z_dim=4, dim_mult=(1, 2, 2), num_res_blocks=1, temperal_upsample=(False, False))
    for p in decoder.parameters():
        p.data = torch.randn_like(p).mul_(0.2)
    return decoder.eval()


def _run(rank: int, port: int, kind: str, height: int, width: int, failures) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), VIDU_CONV_NKI="0", VIDU_NORM_NKI="0")
    full = _decoder()  # before the process group: built under one, it asks for SGLang's decode group
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        from sglang_neuron.diffusion.models.vidu_s3 import vae_shard

        torch.manual_seed(1)
        z = torch.randn(1, 4, 1, height, width)
        with torch.no_grad():
            want = full(z)
            ctx = vae_shard.context_for(dist.group.WORLD, height, width, kind=kind)
            grid = None if ctx is None else (ctx.n_h, ctx.n_w, getattr(ctx, "padded", None))
            assert grid is not None and grid[:2] == (2, 4), f"expected a 2 x 4 grid, got {grid}"
            sharded = copy.deepcopy(full)
            vae_shard.install_on_decoder(sharded, ctx)
            local = ctx.local_slice(vae_shard.pad_to_grid(ctx, z, 1)).contiguous()
            got = ctx.gather_full(sharded(local).contiguous())
            got = got[..., : want.shape[-2], : want.shape[-1]]
        err = (got - want).abs().max().item()
        scale = want.abs().max().item()
        # FP32 throughout; only the summation order of the matmul convolutions and norms differs
        assert err <= 1e-4 * scale, f"{kind} {height}x{width}: max |err| {err:.3e} vs max |ref| {scale:.3e}"
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        failures.put(f"rank {rank}: {type(exc).__name__}: {exc}")
        raise
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("kind", ["line", "mask"])
@pytest.mark.parametrize("height,width", [(4, 8), (39, 40)])  # whole blocks; 20 x 10 blocks, the last row padded
def test_sharded_window_matches_unsharded(kind, height, width):
    from conftest import free_port

    failures = mp.get_context("spawn").SimpleQueue()
    try:
        mp.spawn(_run, args=(free_port(), kind, height, width, failures), nprocs=WORLD)
    except Exception:
        messages = []
        while not failures.empty():
            messages.append(failures.get())
        pytest.fail("\n".join(messages) or "a rank died")
