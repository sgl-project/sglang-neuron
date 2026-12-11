"""Process / rank setup for the dsv41pf prefill engine on one trn2.48xlarge (64 ranks = 16 chips x 4 LNC2 cores).

RANKS (as Hy4 prefill_cp): rank = c * TP + t. TP group = the 4 ranks of one chip [4c, 4c+4); CP group = ranks sharing
t, [t, t+4, ..., t+60]; world = all 64. Experts: EP over the world (rank r owns experts [6r, 6r+6)).
"""
from __future__ import annotations

import os
import time

from dsv41pf import paths as _paths

TP = 4
CP = 16
WORLD = TP * CP


def rank_env(rank: int, cache: str) -> None:
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(rank)
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:62183")
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "600")
    os.environ.setdefault("NEURON_RT_IO_RING_CACHE_SIZE", "4")  # as Hy4's prefill (serve/launch_pd_prefill.sh)
    os.environ.setdefault("NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE", "1")
    os.environ["SGLANG_NEURON_CPU_MODE"] = "0"
    os.environ["UNSAFE_FP8FNCAST"] = "1"
    os.environ.setdefault("NEURON_RT_DBG_ENFORCE_RDH_LOCAL_HANDSHAKE", "1")
    os.environ.setdefault("NEURON_RT_DBG_ENFORCE_RDH_GLOBAL_HANDSHAKE", "1")
    os.environ.setdefault("NKI_ENABLE_TRACE_CACHE", "0")
    for name, sub in (("TORCH_NEURONX_NEFF_CACHE_DIR", "neff"), ("TORCH_NEURONX_HLO_CACHE_DIR", "hlo"),
                      ("NKI_COMPILE_CACHE_URL", "nki"), ("TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR", "neff_local")):
        os.environ[name] = os.path.join(cache, sub)


def log(rank, *a):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class Dist:
    """Rank state + process groups + the compile function."""

    _GROUPS = {}  # (world, rank) -> (g_world, g_tp, g_cp): built once per process (idempotent, any constructor order)

    def __init__(self, cache=None, external=False, device=None, groups=None):
        """external=True: inside a host process that already set up the stack, the Neuron device and the 64-rank
        torch.distributed world (an SGLang rank): only the compile caches are configured (setdefault, before the
        first compile) and the TP / CP / world groups are built (collective: every rank, same order). The NRT env
        (NEURON_RT_DBG_ENFORCE_RDH_*_HANDSHAKE=1, NEURON_RT_EXEC_TIMEOUT, ...) must then be in the launch env."""
        cache = cache or _paths.env_path("DSV41PF_CACHE")
        if external:
            import torch
            import torch.distributed as dist

            self.rank, self.world = dist.get_rank(), dist.get_world_size()
            os.environ.setdefault("NKI_ENABLE_TRACE_CACHE", "0")
            os.environ["UNSAFE_FP8FNCAST"] = "1"
            for name, sub in (("TORCH_NEURONX_NEFF_CACHE_DIR", "neff"), ("TORCH_NEURONX_HLO_CACHE_DIR", "hlo"),
                              ("NKI_COMPILE_CACHE_URL", "nki"), ("TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR", "neff_local")):
                os.environ.setdefault(name, os.path.join(cache, sub))
            if device is None:
                from sglang_neuron.model_executor.runtime_init import neuron_device

                device = neuron_device()
            torch.set_grad_enabled(False)
        else:
            self.rank, self.world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
            rank_env(self.rank, cache)
            from sglang_neuron.process_init import init_stack

            init_stack()
            import torch
            import torch.distributed as dist

            from sglang_neuron.parallel.neuron_init import init_neuron_ranks

            torch.set_grad_enabled(False)
            init_neuron_ranks(self.rank, self.world, self.rank, self.world)
            dist.init_process_group("gloo", rank=self.rank, world_size=self.world)
        from sglang_neuron.parallel.state import _make_group

        self.dist = dist
        self.torch = torch
        self.dev = device if device is not None else torch.device("neuron", self.rank)
        self.tp_rank, self.cp_rank = self.rank % TP, self.rank // TP
        if groups is not None:  # (world_pg, tp_pg, cp_pg) the host already made (same rank sets / order as below)
            self.g_world = self.g_tp = self.g_cp = None
            self.world_pg, self.tp_pg, self.cp_pg = groups
        elif self.world == WORLD:
            key = (self.world, self.rank)
            if key not in Dist._GROUPS:  # every rank builds them once, in this order (collective)
                Dist._GROUPS[key] = (
                    _make_group([list(range(WORLD))], self.rank, "pf_world"),
                    _make_group([[c * TP + t for t in range(TP)] for c in range(CP)], self.rank, "pf_tp"),
                    _make_group([[c * TP + t for c in range(CP)] for t in range(TP)], self.rank, "pf_cp"))
            self.g_world, self.g_tp, self.g_cp = Dist._GROUPS[key]
            assert self.g_tp.rank_in_group == self.tp_rank and self.g_cp.rank_in_group == self.cp_rank
            self.world_pg, self.tp_pg, self.cp_pg = (g.device_group for g in (self.g_world, self.g_tp, self.g_cp))
        torch._dynamo.config.cache_size_limit = 1 << 20
        torch._dynamo.config.accumulated_cache_size_limit = 1 << 20

    def compiler_args(self):
        from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS

        from sglang_neuron.models.hy4.sglang_model import FP8_HLO_OPTION, NO_MODULAR_SPLIT, with_fp8_option

        args = ["-O1" if a in ("-O0", "-O2", "-O3") else a for a in COMPILER_ARGS]
        # NO_MODULAR_SPLIT (--modular-flow-mac-threshold=1000000, as Hy4's prefill): the default threshold (10)
        # splits the graph into modules around every big op, which made the layer programs ~10x slower
        opts = (FP8_HLO_OPTION, NO_MODULAR_SPLIT) if os.environ.get("DSV41PF_MODULAR", "0") != "1" else (FP8_HLO_OPTION,)
        # DSV41PF_NO_MODULE_REUSE=1: neuronx-cc --layer-unroll-factor=0 ("Number of layers to be clustered into a
        # module (partition). Set this to zero to treat the entire graph as a single module."): no modular partition, so no
        # de-duplicated module executes its collectives more than once per execution (the common factor of every
        # encoder stall seen). NOTE the NEFF cache key is the HLO hash only (torch_neuronx compile._content_key), so
        # this flag needs its own NEFF / HLO cache dirs.
        if os.environ.get("DSV41PF_NO_MODULE_REUSE", "1") == "1":
            args = args + ["--layer-unroll-factor=0"]
        return with_fp8_option(args, opts)

    def compile(self, fn, tensor_guards_only=False):
        import torch

        from sglang_neuron.backend import stack

        opts = {"fallback_execution": False}
        if tensor_guards_only:
            opts["guard_filter_fn"] = torch.compiler.keep_tensor_guards_unsafe
        return torch.compile(fn, backend=stack.compile_backend_name(), fullgraph=True, dynamic=False, options=opts)

    def scope(self):
        from sglang_neuron.backend import stack

        return stack.compile_scope(self.compiler_args())

    def barrier(self):
        self.dist.barrier()

    def log(self, *a):
        log(self.rank, *a)
