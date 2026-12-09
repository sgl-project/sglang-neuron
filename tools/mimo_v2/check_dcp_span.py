#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Hardware check of a full layer's NEURON_MTP verify span under DCP, as the decode runs it (kernels/attn_half.py with
``dcp`` > 1 and ``pos``): S tokens a row, each row's prior in 128-token blocks kept round-robin over the DCP group
(distributed.decode_context_parallel.DcpLayout), ``pos`` this rank's share of the prior, the span's active mask gated
by each key's owner (key k of row b counted on the rank that keeps position base + k), and the new K / V written on
their owners only (slot 0 elsewhere). Every rank must return its head's attention over the WHOLE sequence through the
output projection, computed here in torch over the unsharded sequence, and its cache must hold exactly the span tokens
it owns.

    torchrun --nproc-per-node 8 tools/mimo_v2/check_dcp_span.py      # SPAN (4), ROWS (8), QH (1 query head a rank)

With --nproc-per-node 1 it checks the same span without DCP. Run on free NeuronCores (rank r on core --first-core + r)."""

import argparse
import os
import sys

D, VD, H, PAGE = 256, 128, 4096, 128
S = int(os.environ.get("SPAN", "4"))
QH = int(os.environ.get("QH", "1"))  # query heads a rank
# priors chosen so spans straddle a block boundary (126 + 4 crosses 128) and the virtual page (1022 + 4 crosses 1024)
BASES = ([5, 126, 700, 1022, 2047, 3000, 9, 1500] * 4)[:int(os.environ.get("ROWS", "8"))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-core", type=int, default=0)
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(args.first_core + rank)
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:62185")
    cache = os.environ.get("CHECK_CACHE", "/tmp/check_dcp_span")
    for name, sub in (("TORCH_NEURONX_NEFF_CACHE_DIR", "neff"), ("TORCH_NEURONX_HLO_CACHE_DIR", "hlo"),
                      ("NKI_COMPILE_CACHE_URL", "nki")):
        os.environ[name] = os.path.join(cache, sub, f"rank{rank}")
    from sglang_neuron.process_init import init_stack

    init_stack()
    import torch
    import torch.distributed as dist

    from sglang_neuron.backend import stack
    from sglang_neuron.backend.stack import wrap_nki
    from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS
    from sglang_neuron.models.mimo_v2.kernels.attn_half import attn_half
    from sglang_neuron.models.mimo_v2.rope import RotaryTables, rotate
    from sglang_neuron.ops.attention.attention_decode import dcp_collective_mode
    from sglang_neuron.parallel.neuron_init import init_neuron_ranks
    from sglang_neuron.parallel.state import _make_group
    from sglang_neuron.utils.hardware_config import get_logical_nc_config

    init_neuron_ranks(rank, world, rank, world)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    _make_group([list(range(world))], rank, "mimo_dcp_span_check")
    mesh = (tuple(range(world)),)
    rows, eps, scale = len(BASES), 1e-6, 192 ** -0.5
    shared = torch.Generator().manual_seed(2)
    w_k = 0.02 * torch.randn(H, D, generator=shared)
    w_v = 0.02 * torch.randn(H, D, generator=shared)
    w_q_all = 0.02 * torch.randn(world * QH, H, D, generator=shared)
    for w in (w_k, w_q_all):
        w[..., 192:] = 0
    w_v[:, VD:] = 0
    w_o_all = (0.02 * torch.randn(world * QH, VD, H, generator=shared)).to(torch.bfloat16)
    x = torch.randn(rows, S, H, generator=shared).to(torch.bfloat16)
    ln_w = (1 + 0.1 * torch.randn(H, generator=shared)).to(torch.bfloat16)
    max_len = max(BASES) + S
    k_seq = torch.randn(rows, max_len, D, generator=shared).to(torch.bfloat16)
    v_seq = torch.randn(rows, max_len, D, generator=shared).to(torch.bfloat16)
    k_seq[..., 192:] = 0
    v_seq[..., VD:] = 0
    w_qkv = torch.cat([*w_q_all[rank * QH:(rank + 1) * QH], w_k, w_v], dim=1).to(torch.bfloat16)
    w_o_mine = torch.cat(list(w_o_all[rank * QH:(rank + 1) * QH]), dim=0)

    # global block j of a row on rank j % world, its (j // world)-th local block; the table one virtual page past the
    # span's last token (decode_context_parallel.decode_context)
    blocks_per_row = -(-max_len // (PAGE * world)) + 1
    blocks_per_row = -(-blocks_per_row // 2) * 2
    pages = 1 + rows * blocks_per_row
    k_cache = torch.zeros(pages, 1, PAGE, D, dtype=torch.bfloat16)
    v_cache = torch.zeros(pages, 1, PAGE, D, dtype=torch.bfloat16)
    table = torch.full((rows, blocks_per_row), -1, dtype=torch.int32)
    pos = torch.zeros(rows, S)
    slots = torch.zeros(rows * S, 1, dtype=torch.int32)
    mask = torch.zeros(S, rows, world * QH, S, dtype=torch.uint8)
    owned = []  # (row, span token, local slot) this rank keeps
    for b, base in enumerate(BASES):
        for i in range(blocks_per_row):
            table[b, i] = 1 + b * blocks_per_row + i
        kept = 0
        for p in range(base):
            j = p // PAGE
            if j % world == rank:
                k_cache[table[b, j // world], 0, p % PAGE] = k_seq[b, p]
                v_cache[table[b, j // world], 0, p % PAGE] = v_seq[b, p]
                kept += 1
        pos[b, :] = kept
        for s in range(S):
            p = base + s
            j = p // PAGE
            if j % world == rank:
                slot = int(table[b, j // world]) * PAGE + p % PAGE
                slots[b * S + s, 0] = slot
                owned.append((b, s, slot))
                # key s visible to every query q >= s, on its owner only
                for q in range(s, S):
                    mask[s, b, :, q] = 1
    positions = torch.tensor([base + s for base in BASES for s in range(S)])
    cos, sin = RotaryTables(1e7, 64)(positions)  # [B x S, D / 2]

    def reference(head=None):
        """([B x S, H] this rank's heads through its o_proj, [B x S, D] K, [B x S, D] V of the span, [B x S, VD] the
        first head's output)."""
        heads_of = range(rank * QH, (rank + 1) * QH) if head is None else [head]
        xn = x.float().reshape(rows * S, H)
        xn = (ln_w.float() * (xn * torch.rsqrt(xn.pow(2).mean(-1, keepdim=True) + eps)).bfloat16().float())
        xn = xn.bfloat16().float()
        k = (xn @ w_k.bfloat16().float()).view(rows * S, 1, D)
        v = (xn @ w_v.bfloat16().float()).bfloat16().float()
        k = rotate(k, cos, sin)[:, 0].bfloat16().float()
        out = torch.zeros(rows * S, H)
        first = None
        for hq in heads_of:
            q = (xn @ w_q_all[hq].bfloat16().float()).view(rows * S, 1, D)
            q = rotate(q, cos, sin)[:, 0].bfloat16().float()
            heads = torch.zeros(rows * S, VD)
            for b, base in enumerate(BASES):
                for s_ in range(S):
                    r = b * S + s_
                    keys = torch.cat([k_seq[b, :base].float(), k[b * S:r + 1]])
                    vals = torch.cat([v_seq[b, :base].float(), v[b * S:r + 1]])
                    probs = torch.softmax((keys @ q[r]) * scale, dim=0)
                    heads[r] = (probs @ vals)[:VD]
            first = heads if first is None else first
            out += heads.bfloat16().float() @ w_o_all[hq].float()
        return out, k, v, first

    device = torch.device("neuron", rank)
    cos_in, sin_in = cos.t().reshape(D // 2, rows, S), sin.t().reshape(D // 2, rows, S)
    inputs = [x, ln_w.view(1, H).float(), w_qkv, cos_in.contiguous(), sin_in.contiguous(), table, k_cache, v_cache,
              mask, slots, w_o_mine, pos]
    dev = [t.contiguous().to(device) for t in inputs]

    def fn(X, gamma, wq, c, s, tbl, kc, vc, m, sl, wo, ps):
        return wrap_nki(attn_half)[get_logical_nc_config()](
            X, gamma, wq, c, s, tbl, kc, vc, m, None, sl, wo, rmsnorm_X_eps=eps, softmax_scale=scale, v_head_dim=VD,
            pos=ps, **({} if world == 1 else dict(dcp=world, dcp_mesh=mesh, dcp_mode=dcp_collective_mode(world))))

    with stack.compile_scope(COMPILER_ARGS):
        out, kc_out, vc_out = torch.compile(fn, backend=stack.compile_backend_name(), fullgraph=True,
                                            dynamic=False)(*dev)
    got = out.cpu().float()
    want, k_ref, v_ref, _ = reference()
    rel = ((got - want).norm() / want.norm()).item()
    failures = int(rel >= 2e-2)
    print(f"rank {rank} {'PASS' if rel < 2e-2 else 'FAIL'} span output: relative L2 {rel:.2e}", flush=True)
    kc_flat = kc_out.cpu().float().reshape(-1, D)
    vc_flat = vc_out.cpu().float().reshape(-1, D)
    bad = 0
    for b, s, slot in owned:
        r = b * S + s
        bad += int((kc_flat[slot] - k_ref[r]).abs().max() > 0.05 or (vc_flat[slot, :VD] - v_ref[r, :VD]).abs().max()
                   > 0.05)
    # nothing written outside the owned slots and the null slot 0's page
    expect = k_cache.float().reshape(-1, D).clone()
    for _, _, slot in owned:
        expect[slot] = kc_flat[slot]
    stray = int((kc_flat[PAGE:] != expect[PAGE:]).any(dim=1).sum())
    failures += int(bad > 0 or stray > 0)
    print(f"rank {rank} {'PASS' if bad == 0 and stray == 0 else 'FAIL'} span writes: {len(owned)} owned, {bad} wrong, "
          f"{stray} stray rows", flush=True)
    dist.barrier()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
