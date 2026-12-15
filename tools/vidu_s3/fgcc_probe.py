# SPDX-License-Identifier: Apache-2.0
"""Probe: the Vidu S3 refiner block's four TP projections, TP all-reduce (today) vs sequence parallel on the compiler's
collectives vs sequence parallel on the FGCC kernels (``sglang_neuron.diffusion.kernels.vidu.fgcc``).

Each mode is one graph of ``LAYERS`` blocks of: Q/K/V projection, out-projection, SwiGLU fc1, fc2 (no attention; the
out-projection reads the first ``heads / TP`` heads' Q columns), at the refiner's shapes. ``m`` rows per rank under SP
(``R * m`` rows a TP group, all of them on every rank under TP).

    torchrun --nproc-per-node 8 tools/vidu_s3/fgcc_probe.py      # env: TP=4|8 ROWS=254 LAYERS=24 MODES=ar,sp,fgcc
"""

import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

HIDDEN, FFN, HEADS = 4096, 10880, 32
TP = int(os.environ.get("TP", "4"))
ROWS = int(os.environ.get("ROWS", "254"))
LAYERS = int(os.environ.get("LAYERS", "24"))
ITERS = int(os.environ.get("ITERS", "20"))
MODES = os.environ.get("MODES", "ar,sp,fgcc").split(",")
SPLIT_FC1 = int(os.environ.get("SPLIT_FC1", "0"))  # FGCC fc1 as this many allgather_swiglu calls over column slices


def main():
    import torch_neuronx  # noqa: F401  registers the "neuron" device and c10d backend

    dist.init_process_group(backend="neuron")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("neuron")
    groups = tuple(tuple(range(s, s + TP)) for s in range(0, world, TP))
    pgs = [dist.new_group(list(g)) for g in groups]
    pg = pgs[rank // TP]
    from sglang_neuron.backend.stack import register_mesh

    register_mesh(pg.group_name, [list(g) for g in groups])

    from sglang_neuron.backend.stack import wrap_nki
    from sglang_neuron.diffusion.compile_backend import compile_graph
    from sglang_neuron.diffusion.kernels.vidu import fgcc
    from sglang_neuron.diffusion.models.vidu_s3.graphs import TRANSFORMER_COMPILER_ARGS

    g = torch.Generator().manual_seed(0)
    inner, local_heads_cols = FFN // TP, HIDDEN // TP

    def w(k, n):
        return (torch.randn(k, n, generator=g) / k**0.5).to(torch.bfloat16).to(device)

    # [K, N] layouts, this rank's shard (the same values on every rank is fine for timing; correctness compares modes)
    w_qkv, w_o = w(HIDDEN, 3 * local_heads_cols), w(local_heads_cols, HIDDEN)
    w_gate, w_up, w_down = w(HIDDEN, inner), w(HIDDEN, inner), w(inner, HIDDEN)
    torch.manual_seed(1000 + rank)
    x_full = (torch.randn(TP * ROWS, HIDDEN) * 0.5).to(torch.bfloat16)
    me = rank % TP
    x_rows = x_full[me * ROWS:(me + 1) * ROWS].contiguous().to(device)
    x_full = x_full.to(device)

    def ar(x):  # today: every TP rank holds all R * m rows
        for _ in range(LAYERS):
            q = x @ w_qkv
            o = q[:, :local_heads_cols] @ w_o
            dist.all_reduce(o, group=pg)
            h = x + 0.1 * o
            u = F.silu(h @ w_gate) * (h @ w_up)
            d = u @ w_down
            dist.all_reduce(d, group=pg)
            x = h + 0.1 * d
        return x

    def mm(x):  # ar without its collectives: the matmuls' floor
        for _ in range(LAYERS):
            q = x @ w_qkv
            h = x + 0.1 * (q[:, :local_heads_cols] @ w_o)
            u = F.silu(h @ w_gate) * (h @ w_up)
            x = h + 0.1 * (u @ w_down)
        return x

    def gather(x):
        out = x.new_empty((TP * x.shape[0], x.shape[1]))
        dist.all_gather_into_tensor(out, x, group=pg)
        return out

    def scatter(x):
        out = x.new_empty((x.shape[0] // TP, x.shape[1]))
        dist.reduce_scatter_tensor(out, x, group=pg)
        return out

    def sp(x):  # SP, compiler collectives: rank holds m rows between the projections
        for _ in range(LAYERS):
            q = gather(x) @ w_qkv
            h = x + 0.1 * scatter(q[:, :local_heads_cols] @ w_o)
            hf = gather(h)
            u = F.silu(hf @ w_gate) * (hf @ w_up)
            x = h + 0.1 * scatter(u @ w_down)
        return x

    ag_mm = wrap_nki(fgcc.allgather_matmul)
    ag_swiglu = wrap_nki(fgcc.allgather_swiglu)
    mm_rs = wrap_nki(fgcc.matmul_reduce_scatter)
    slices = SPLIT_FC1 or 1
    bounds = [inner * i // slices for i in range(slices + 1)]
    gates = [w_gate[:, bounds[i]:bounds[i + 1]].contiguous() for i in range(slices)]
    ups = [w_up[:, bounds[i]:bounds[i + 1]].contiguous() for i in range(slices)]

    def fgcc_sp(x):
        for _ in range(LAYERS):
            q = ag_mm[2](x, w_qkv, groups=groups)
            h = x + 0.1 * mm_rs[2](q[:, :local_heads_cols].contiguous(), w_o, groups=groups, padded_rows=TP * ROWS)
            u = torch.cat([ag_swiglu[2](h, gt, up, groups=groups) for gt, up in zip(gates, ups)], dim=1)
            x = h + 0.1 * mm_rs[2](u, w_down, groups=groups, padded_rows=TP * ROWS)
        return x

    fns = {"mm": (mm, x_full), "ar": (ar, x_full), "sp": (sp, x_rows), "fgcc": (fgcc_sp, x_rows)}
    outs = {}
    for mode in MODES:
        fn, x0 = fns[mode]
        graph = compile_graph(fn, TRANSFORMER_COMPILER_ARGS)
        t0 = time.perf_counter()
        out = graph(x0)
        out.cpu()
        first = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(ITERS):
            out = graph(x0)
        out = out.cpu()
        ms = (time.perf_counter() - t0) / ITERS * 1e3
        outs[mode] = out if mode == "ar" else out  # [R*m] rows for ar, [m] for sp/fgcc
        if rank == 0:
            print(f"TP={TP} m={ROWS} layers={LAYERS} {mode}: {ms:.2f} ms/graph ({ms / LAYERS:.3f} ms/block), "
                  f"first {first:.1f} s", flush=True)
    if rank == 0 and "sp" in outs and "fgcc" in outs:
        a, b = outs["sp"].float(), outs["fgcc"].float()
        print(f"fgcc vs sp: max|d| {(a - b).abs().max():.4g}, cos {F.cosine_similarity(a.flatten(), b.flatten(), 0):.6f}")
    if rank == 0 and "ar" in outs and "sp" in outs:
        a, b = outs["ar"][me * ROWS:(me + 1) * ROWS].float(), outs["sp"].float()
        print(f"sp vs ar: max|d| {(a - b).abs().max():.4g}, cos {F.cosine_similarity(a.flatten(), b.flatten(), 0):.6f}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
