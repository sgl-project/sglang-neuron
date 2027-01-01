# SPDX-License-Identifier: Apache-2.0
"""NKI kernels of MAGI-2 (device only; ``models/magi2/kernels.py`` holds the torch forms and the call sites).

Module-level kernels, not closures: a kernel a traced graph calls must not close over local cells (Dynamo stores the
wrapped kernel as a constant and cannot convert closure cells)."""

from __future__ import annotations

import nki
import nki.language as nl
from nkilib.core.attention.attention_cte import attention_cte

from sglang_neuron.diffusion.kernels.fgcc import allgather_matmul, matmul_reduce_scatter
from sglang_neuron.diffusion.kernels.fgcc_f8 import allgather_matmul_f8
from sglang_neuron.diffusion.kernels.magi2_sol_attention import magi2_sol_attention, magi2_sol_tiles
from sglang_neuron.diffusion.kernels.magi2_attention import magi2_blocked_attention
from sglang_neuron.diffusion.kernels.magi2_experts import magi2_routed_experts, magi2_router
from sglang_neuron.diffusion.kernels.magi2_mhc import magi2_mhc_post, magi2_mhc_pre
from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel


@nki.jit
def _attention(q, k, v, k_tail, v_tail, tail_used, sink):
    # the keys: k (every one valid), then the first ``tail_used`` of k_tail (nkilib's prior keys: the order of the
    # keys does not matter without a causal mask), so one graph serves any number of valid keys
    return attention_cte(q=q, k=k, v=v, scale=1.0, causal_mask=False, k_prior=k_tail, v_prior=v_tail,
                         prior_used_len=tail_used, sink=sink, tp_q=True, tp_k=True, tp_out=False, cache_softmax=False,
                         softmax_dtype=nl.float32, mm_out_dtype=nl.float32)


attention_launch = wrap_nki_kernel(_attention, supported_lnc=(1, 2))
blocked_attention_launch = wrap_nki_kernel(magi2_blocked_attention, supported_lnc=(1, 2))
routed_experts_launch = wrap_nki_kernel(magi2_routed_experts, supported_lnc=(1, 2))
router_launch = wrap_nki_kernel(magi2_router, supported_lnc=(1, 2))
mhc_post_launch = wrap_nki_kernel(magi2_mhc_post, supported_lnc=(1, 2))
mhc_pre_launch = wrap_nki_kernel(magi2_mhc_pre, supported_lnc=(1, 2))
# FGCC: a TP gather fused with the matmul that follows it, and a matmul with the reduce-scatter after it
gather_matmul_launch = wrap_nki_kernel(allgather_matmul, supported_lnc=(2,))
matmul_scatter_launch = wrap_nki_kernel(matmul_reduce_scatter, supported_lnc=(2,))
# the gather's FP8 form (an FP8 checkpoint): e4m3 rows and weight on the double-row matmul
gather_matmul_f8_launch = wrap_nki_kernel(allgather_matmul_f8, supported_lnc=(2,))
# Sol block-sparse attention (MAGI2_SOL=1): the exact tiles' layouts, then the kernel
sol_tiles_launch = wrap_nki_kernel(magi2_sol_tiles, supported_lnc=(2,))
sol_attention_launch = wrap_nki_kernel(magi2_sol_attention, supported_lnc=(2,))
