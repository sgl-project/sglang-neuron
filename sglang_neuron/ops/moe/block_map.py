# SPDX-License-Identifier: Apache-2.0
"""The prefill MoE's token-to-block mapping for the hybrid kernel in one NKI kernel (SGLANG_NEURON_MOE_BLOCK_MAP=1).

build_blockwise_mapping builds it from find_nonzero_indices, a cumulative-sum matmul, indexed_flatten, a compare-sum
for block_to_expert and an any-reduce for the conditions: five device calls a layer, two of them splitting the experts
over the two cores and merging through an exchange. With at most 8 local experts one GpSimd nonzero_with_count
instruction compacts every expert at once (each of the 8 GpSimd cores takes one), so this kernel does it all on one
core: the compaction, the block counts and offsets (a triangular matmul over the partitions), the ordered writes of
each expert's token list at its block offset (each one's -1 tail overwritten by the next expert, as indexed_flatten
does), block_to_expert and the conditions. Integer results, the same as build_blockwise_mapping's."""

import os

import nki
import nki.isa as nisa
import nki.language as nl

BLOCK_MAP_ENV = "SGLANG_NEURON_MOE_BLOCK_MAP"


def enabled() -> bool:
    return os.environ.get(BLOCK_MAP_ENV, "0") == "1"


_GP = 16  # partitions between GpSimd cores: nonzero_with_count reads and writes partitions 0, 16, ..., 112


@nki.jit
def block_map(sel_t, block_size: int, num_blocks: int):
    """sel_t [E, T] float32, 1.0 where token t is routed to local expert e (E <= 8, T a multiple of block_size and of
    128, block_size a power of two). Returns (flat [N * B + T] int32, block_to_expert [N] int32, conditions [N + 1]
    int32): flat[:N * B] is token_position_to_id (each expert's tokens in order at its first block, -1 elsewhere),
    block_to_expert names each block's expert (blocks past the filled ones name the last expert) and conditions is 1
    for a filled block, 0 after (its last entry 0)."""
    E, T = sel_t.shape
    B, N = block_size, num_blocks
    P = nl.tile_size.pmax
    assert E <= 8 and T % B == 0 and T % P == 0 and N + 1 <= P
    L = N * B + T
    assert L % P == 0 and L % B == 0
    flat = nl.ndarray((L,), dtype=nl.int32, buffer=nl.shared_hbm)
    b2e = nl.ndarray((N,), dtype=nl.int32, buffer=nl.shared_hbm)
    cond = nl.ndarray((N + 1,), dtype=nl.int32, buffer=nl.shared_hbm)
    if nl.program_id(0) == 0:
        # every slot -1 first; the expert lists land over it
        init = nl.ndarray((P, L // P), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=init, value=-1)
        nisa.dma_copy(dst=flat.reshape((P, L // P)), src=init)

        # expert e's row on partition 16 e
        src = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
        for e in range(E):
            nisa.dma_copy(dst=src[_GP * e:_GP * e + 1, 0:T], src=sel_t[e:e + 1, 0:T])
        idx = nl.ndarray((P, T + 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=idx[:, T:T + 1], value=0)
        nisa.nonzero_with_count(dst=idx, src=src, index_offset=0, padding_val=-1)

        # sel[p, e] = 1.0 at p == 16 e: iota 16 e - p, compared with 0
        sel = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=sel, pattern=[[_GP, E]], offset=0, channel_multiplier=-1)
        nisa.tensor_scalar(dst=sel, data=sel, op0=nl.equal, operand0=0.0)
        any_e = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=any_e, op=nl.add, data=sel, axis=1)

        # blocks of each expert: ceil(count / B) at its partition, 0 elsewhere
        # (the count of thresholds 0, B, 2B, ... below the count; exact in fp32)
        cnt = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cnt, src=idx[:, T:T + 1])
        nisa.tensor_tensor(dst=cnt, data1=cnt, data2=any_e, op=nl.multiply)
        thr = nl.ndarray((P, T // B), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=thr, pattern=[[B, T // B]], offset=0, channel_multiplier=0)
        nisa.tensor_scalar(dst=thr, data=thr, op0=nl.less, operand0=cnt)
        blk = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=blk, op=nl.add, data=thr, axis=1)
        blk_b = nl.ndarray((P, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=blk_b, src=blk)

        # first block of each expert: the sum over the partitions before it (upper[p, q] = 1 for p < q)
        upper = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=upper, pattern=[[1, P]], offset=0, channel_multiplier=-1)
        upper_b = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=upper_b, data=upper, op0=nl.greater, operand0=0.0)
        fb_ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=fb_ps, stationary=upper_b, moving=blk_b)
        fb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fb, src=fb_ps)
        fb_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fb_i, src=fb)

        # each expert's list at its first block, in expert order: its -1 tail lands on the next experts' blocks
        # (rewritten by them) or on the T slots past the N blocks
        flat_blocks = flat.reshape((L // B, B))
        for e in range(E):
            nisa.dma_copy(dst=flat_blocks.ap(pattern=[[B, 1], [1, T]], offset=0,
                                             scalar_offset=fb_i[_GP * e:_GP * e + 1, 0:1], indirect_dim=0),
                          src=idx[_GP * e:_GP * e + 1, 0:T])

        # every partition n gets each expert's first block and the end of the last: d[p, e] = sel[p, e] * fb[p],
        # d[p, E] = sel[p, E - 1] * (fb + blocks)[p]; ones^T @ d sums each column over the partitions
        d = nl.ndarray((P, E + 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=d[:, 0:E], data=sel, op0=nl.multiply, operand0=fb)
        end = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=end, data1=fb, data2=blk, op=nl.add)
        nisa.tensor_tensor(dst=d[:, E:E + 1], data1=sel[:, E - 1:E], data2=end, op=nl.multiply)
        ones = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        bc_ps = nl.ndarray((P, E + 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=bc_ps, stationary=ones, moving=d)
        bc = nl.ndarray((P, E + 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=bc, src=bc_ps)

        # block n on partition n: its expert is the count of experts 1..E-1 that start at or before it
        nidx = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=nidx, pattern=[[0, E]], offset=0, channel_multiplier=1)
        ge = nl.ndarray((P, E - 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ge, data1=nidx[:, 0:E - 1], data2=bc[:, 1:E], op=nl.greater_equal)
        b2e_f = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=b2e_f, op=nl.add, data=ge, axis=1)
        b2e_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=b2e_i, src=b2e_f)
        nisa.dma_copy(dst=b2e.reshape((N, 1)), src=b2e_i[0:N, 0:1])
        # filled: n < the end of the last expert
        c_f = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=c_f, data1=nidx[:, 0:1], data2=bc[:, E:E + 1], op=nl.less)
        c_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=c_i, src=c_f)
        nisa.dma_copy(dst=cond.reshape((N + 1, 1)), src=c_i[0:N + 1, 0:1])
    return flat, b2e, cond
