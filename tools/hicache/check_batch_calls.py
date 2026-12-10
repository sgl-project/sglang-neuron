#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU check of HiCache L2's batch-call bounds (mem_cache/host_pool.split_runs / batch_calls): every call within
MAX_BATCH_OPS ops and MAX_BATCH_BYTES bytes (so its DMA descriptors fit the driver's H2T ring), every op of the
transfer in exactly one call and in order (an op larger than MAX_BATCH_BYTES, one page larger than it, alone), and the split runs copying the same pages as the runs.

    python3 tools/hicache/check_batch_calls.py"""

import sys

import numpy as np


def main() -> int:
    from sglang_neuron.mem_cache.host_pool import _column, batch_calls, batch_ops, split_runs

    rng = np.random.default_rng(7)
    ok = True
    for tensors, page_kib, max_ops, max_mib in ((84, (256, 64), 512, 4), (242, (16,), 512, 4), (3, (2048,), 64, 1),
                                                (8, (4, 1024), 4096, 16)):
        page = np.array([page_kib[i % len(page_kib)] * 1024 for i in range(tensors)], dtype=np.int64)
        # columns as TransferEngine keeps them: (device base, host base, page bytes) per tensor
        cols = (_column(np.zeros(tensors)), _column(np.zeros(tensors)), _column(page))
        runs, d, h = [], 0, 0
        for _ in range(int(rng.integers(20, 200))):
            n = int(rng.integers(1, 300))
            runs.append((d, h, n))
            d += n + int(rng.integers(0, 5))
            h += n + int(rng.integers(0, 5))
        max_bytes = max_mib << 20
        split = split_runs(runs, cols[2], max_bytes)
        pages = lambda rs: [(dd + k, hh + k) for dd, hh, nn in rs for k in range(nn)]
        same_pages = pages(split) == pages(runs)
        ops = batch_ops(split, *cols)
        calls = batch_calls(ops, max_ops, max_bytes)
        sizes = ops["size"].astype(np.int64)
        # an op larger than max_bytes (a page larger than it) goes in a call of its own
        def fits(call):
            n_bytes = sum(int(sizes[r, a:a + c].sum()) for r, a, c in call)
            return sum(c for _, _, c in call) <= max_ops and (n_bytes <= max_bytes or (len(call) == 1 == call[0][2]))

        within = all(fits(call) for call in calls)
        covered = [(r, i) for call in calls for r, a, c in call for i in range(a, a + c)]
        in_order = covered == [(r, i) for r in range(ops.shape[0]) for i in range(ops.shape[1])]
        res = same_pages and within and in_order
        ok &= res
        print(f"  {tensors} tensors, pages {page_kib} KiB, {len(runs)} runs -> {ops.shape[1]} split runs, "
              f"{len(calls)} calls (<= {max_ops} ops, {max_mib} MiB): "
              f"pages {'same' if same_pages else 'DIFF'}, bounds {'ok' if within else 'EXCEEDED'}, "
              f"ops {'each once in order' if in_order else 'WRONG'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
