"""Opt-in: the selective-expert decode's gate/up projection on nkilib's column-tiling (non lhs/rhs-swap) path.

In nkilib moe_tkg's selective mode each routed expert's gate and up run in lhs/rhs-swap mode: the weight tile
[128 H, I] is the stationary operand, so every 128-row H tile is a weight load plus a matmul for one output column
(T = 1). Measured on trn3 at TP8 (I = 96 a rank): 24.6k such matmuls a decode step, the TensorE ~95% busy. The
column-tiling path keeps the T = 1 hidden stationary and streams the weights as the moving operand, packing up to
four H tiles side by side in the PE array (column tiling), and transposes the result back to the layout the down
projection reads. nkilib turns it on only for all-expert FP8 with 32 <= T <= 128; this switches it on for the
selective bf16 decode while the fused block is traced, and leaves every other trace untouched."""

import contextlib
import os
import sys

KMM_ENV = "QWEN3_VL_MOE_GATE_UP_COLTILE"


def enabled() -> bool:
    return os.environ.get(KMM_ENV, "0") == "1"


@contextlib.contextmanager
def column_tiled_gate_up():
    """While tracing: MLPParameters built by moe_tkg get use_tkg_gate_up_proj_column_tiling=True, and the selective
    impl's gate/up call drops share_memory_scope (the column-tiling path does not take it) and turns the flag back on (the
    selective impl clears it before its expert loop)."""
    from nkilib.core.moe.moe_tkg import moe_tkg as moe_tkg_mod
    from nkilib.core.moe.moe_tkg import selective_expert_impl as sel_mod

    real_params, real_gate_up = moe_tkg_mod.MLPParameters, sel_mod.process_gate_up_projection

    class ColumnTiledParams(real_params):
        def __init__(self, *args, **kwargs):
            kwargs["use_tkg_gate_up_proj_column_tiling"] = True
            print("KMM column tiling: MLPParameters patched", file=sys.stderr, flush=True)
            super().__init__(*args, **kwargs)

    def gate_up(*args, **kwargs):
        kwargs["share_memory_scope"] = False
        # _selective_expert_moe_tkg resets the flag to False before its expert loop: set it again per call
        kwargs["params"].use_tkg_gate_up_proj_column_tiling = True
        print("KMM column tiling: gate/up call patched", file=sys.stderr, flush=True)
        return real_gate_up(*args, **kwargs)

    print("KMM column tiling: tracing with the patch", file=sys.stderr, flush=True)
    # the column-tiling weight load is a static DMA (all-expert addresses are known at compile time); a selected
    # expert's address comes from the router at run time, so it needs the hardware DGE, as the swap path uses
    import nki.isa as nisa
    from nkilib.core.moe.moe_tkg import mlp_tkg_gate_up_projection as gate_up_mod

    real_dge = gate_up_mod._DGE_MODE_NONE
    moe_tkg_mod.MLPParameters, sel_mod.process_gate_up_projection = ColumnTiledParams, gate_up
    gate_up_mod._DGE_MODE_NONE = nisa.dge_mode.hwdge
    try:
        yield
    finally:
        moe_tkg_mod.MLPParameters, sel_mod.process_gate_up_projection = real_params, real_gate_up
        gate_up_mod._DGE_MODE_NONE = real_dge


FUSED_ENV = "QWEN3_VL_MOE_FUSED_GATE_UP"
# QWEN3_VL_MOE_EAGER_AFFINITIES=1 (with the batched experts): the router hands the experts kernel its top-k values
EAGER_ENV = "QWEN3_VL_MOE_EAGER_AFFINITIES"
# set only while the experts call that received the router's top-k values is traced
EAGER_LIVE_ENV = "_QWEN3_VL_MOE_EAGER_LIVE"


def fused_enabled() -> bool:
    """The vendored expert loop runs when the fused gate/up or the non-swap down (or both) is switched on."""
    return os.environ.get(FUSED_ENV, "0") == "1" or os.environ.get("QWEN3_VL_MOE_DOWN_NOSWAP", "0") == "1"


@contextlib.contextmanager
def fused_gate_up():
    """While tracing: moe_tkg's selective path runs the vendored expert loop (selective_expert_fused.py) whose gate
    and up are one fused lhs/rhs-swap projection per expert (fused_gate_up.py). Needs 2I <= 128 (TP16)."""
    from nkilib.core.moe.moe_tkg import moe_tkg as moe_tkg_mod

    from sglang_neuron.models.qwen3_vl_moe import selective_expert_fused

    from nkilib.core.moe_block import moe_block_tkg as block_mod

    real = moe_tkg_mod._selective_expert_moe_tkg
    real_router, real_experts = block_mod._router_topk, block_mod._moe_tkg
    eager = os.environ.get(EAGER_ENV, "0") == "1"
    print(f"KMM fused gate/up: tracing with the patch (eager affinities={int(eager)})", file=sys.stderr, flush=True)
    moe_tkg_mod._selective_expert_moe_tkg = selective_expert_fused._selective_expert_moe_tkg
    if eager:
        held = {}

        def router(*a, **kw):
            # one decode token: keep only the top-k values (eager [T, k]); skip the dense [T, E] one-hot scatter
            if kw.get("expert_index") is not None and kw["expert_index"].shape[0] == 1 and not kw.get("return_eager_affi"):
                kw.update(return_eager_affi=True, skip_store_expert_affinities=True)
                out = real_router(*a, **kw)
                held["eager"] = out[3]
                print("KMM router: eager top-k affinities, no dense scatter", file=sys.stderr, flush=True)
                return out
            return real_router(*a, **kw)

        def experts(*a, **kw):
            # moe_block_tkg always passes an expert_affinities_eager buffer in selective mode, filled only for MX
            # weights: replace it with the router's top-k values, and tell the expert loop (selective_expert_fused.py,
            # trace time) that they are live
            e = held.pop("eager", None)
            if e is None:
                return real_experts(*a, **kw)
            kw["expert_affinities_eager"] = e
            os.environ[EAGER_LIVE_ENV] = "1"
            try:
                return real_experts(*a, **kw)
            finally:
                os.environ.pop(EAGER_LIVE_ENV, None)

        block_mod._router_topk, block_mod._moe_tkg = router, experts
    try:
        yield
    finally:
        moe_tkg_mod._selective_expert_moe_tkg = real
        block_mod._router_topk, block_mod._moe_tkg = real_router, real_experts
