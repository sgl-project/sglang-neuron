"""DSV41GKForCausalLM: the model host SGLang builds for the GK shim checkpoint (dsv41serve.shim).

It holds no SGLang graphs: every step of the server runs through its DSPARK worker (worker.py) on this rank's
DSv41GKCore. load_weights loads the rank's weights from the dsv41 store (waves of 16 ranks, as the core tests do),
_ensure_runtime (SGLang's decode graph runner slot, NeuronGraphRunner) compiles the two kernels and warms them with idle
steps on every rank. SGLang's own pools are the shim config's tiny MHA pool, which nothing reads: the KV lives in the
core's caches.

Environment:
  DSV41_STORE         the weight store (required)
  DSV41_CTX           positions a slot holds (default 16384; the kernels' cache shapes)
  DSV41_SYNTHETIC_AL  golden-AL synthetic acceptance (benchmark only): a mean acceptance length, e.g. 3.51 (AgentX /
                      InferenceX golden AL of DeepSeek-V4.1-Flash, thinking on, 5 drafts); unset / 0 = real acceptance
  DSV41_NO_DSPARK     1: no drafter (one token a step; debugging)
  DSV41_CC_FLAGS / DSV41_OPT_LEVEL  the kernels' compiler flags (default the backend option
                      --skip-pass=address_rotation_sb, -O2), held while they compile (the plugin refuses NEURON_CC_FLAGS
                      in the launch environment)
"""
from __future__ import annotations

import logging
import os
import time

import torch
from torch import nn

from dsv41serve import paths as _paths
from sglang_neuron.models.base import NeuronModel

logger = logging.getLogger(__name__)

ARCHITECTURE = "DSV41GKForCausalLM"
ALGORITHM = "DSPARK"
SLOTS = 16
CC_FLAGS = "--internal-backend-options=--skip-pass=address_rotation_sb"
CORE = None  # this rank's DSv41GKCore once loaded (worker.resident_caches)
DRY = os.environ.get("DSV41_DRY", "0") == "1"  # launch-path probe: no engine loads (requests fail)
PF_ENGINE = os.environ.get("DSV41_PF_ENGINE", "cp")  # the PD prefill role's engine: pf (dsv41pf) | cp (dsv41cp)


def _install_wq_tree_fix() -> None:
    """SGLang's SchedulePolicy keeps a simulated RadixCache (waiting_queue_radix_tree) for in-batch prefix caching:
    every scheduling pass reset()s it and inserts each short-prefix waiting request's whole prompt (an array('q') key
    + a torch.bool value of 1 B a token). reset() only swaps in a new root; the old tree is a reference cycle
    (child.parent <-> parent.children), freed only by the cyclic GC, which barely runs after SGLang's gc.freeze(): on
    the PD prefill (1M-token prompts, 64 ranks) the old trees piled up (a census: orphan TreeNodes holding 95-138M
    key tokens a rank after 5 min; ~4-5 GiB/min node-wide). On a SIMULATED tree (no req_to_token_pool) reset() now
    dismantles the old tree (children / parent / key / value dropped), so reference counting frees it at once.
    DSV41_WQ_TREE_DISMANTLE=0: off."""
    if os.environ.get("DSV41_WQ_TREE_DISMANTLE", "1") != "1":
        return
    try:
        from sglang.srt.mem_cache.radix_cache import RadixCache
    except ImportError:
        return
    if getattr(RadixCache.reset, "_dsv41_dismantle", False):
        return
    orig = RadixCache.reset

    def reset(self, *args, **kwargs):
        old = getattr(self, "root_node", None) if getattr(self, "req_to_token_pool", "x") is None else None
        out = orig(self, *args, **kwargs)
        stack = [old] if old is not None else []
        while stack:
            n = stack.pop()
            ch = getattr(n, "children", None)
            if ch:
                stack.extend(ch.values())
                ch.clear()
            n.parent = None
            n.key = None
            n.value = None
        return out

    reset._dsv41_dismantle = True
    RadixCache.reset = reset


_install_wq_tree_fix()


def env_float(name: str, default: float = 0.0) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


class _RuntimeSlot:
    """What SGLang's decode graph runner slot reads of a runtime (as the Kimi-K3 decode host's): the batch sizes the
    decode serves and that it is a decode runtime."""

    graphs = "decode"
    dp_lockstep = True

    def __init__(self, batch: int):
        self.buckets = type("Buckets", (), {"num_seqs_buckets": (batch,)})()
        self.decode_token_width = int(batch)
        self.dp_identity_bucket = None


class DSV41GKForCausalLM(NeuronModel):
    name = "DeepSeek-V4.1 GK"
    # the drafter's KV is in the core's caches: SGLang budgets and builds no draft KV pool
    draft_kv_in_model_pools = True
    # every step runs through the worker; forward is refused
    runs_no_sglang_attention = True

    @classmethod
    def speculative_worker_cls(cls, algorithm: str):
        from dsv41serve import worker

        return worker.worker_class() if str(algorithm).upper() == ALGORITHM else None

    def set_dspark_layers_to_capture(self, layer_ids) -> None:
        """SGLang's DSPARK capture setting: the GK feeds its drafter from its own target layers (37-39)."""

    def __init__(self, config, quant_config=None, prefix: str = "", **kwargs):
        super().__init__()
        self.hf_config = config
        self.start_layer, self.end_layer = 0, int(config.num_hidden_layers)
        self.store = _paths.store()
        self.ctx = int(os.environ.get("DSV41_CTX", "16384"))
        self.synthetic_al = env_float("DSV41_SYNTHETIC_AL")
        self.dspark = os.environ.get("DSV41_NO_DSPARK", "0") != "1"
        self.core = None
        self.runtime = None
        self.engine = None
        self.role = pd_role()
        if self.role == "prefill":
            from dsv41serve import sched_aging

            sched_aging.install()  # bounded waits under shortest-prefill-first (this scheduler process)

    # -- weights ------------------------------------------------------------------------------------------------------
    def load_weights(self, weights):
        """SGLang's checkpoint iterator (the shim's placeholder) is left unread: the rank's tensors come from the store."""
        import torch.distributed as dist
        from sglang.srt.distributed import parallel_state as sgl_ps

        RANKS = 64
        if DRY:
            logger.info("%s: DSV41_DRY=1: no engine is loaded (launch-path probe only)", self.name)
            self.runtime = _RuntimeSlot(SLOTS)
            return
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != RANKS:
            raise ValueError(f"{self.name}: the GK runs on {RANKS} ranks (--tp-size {RANKS}), not {world}")
        group = sgl_ps.get_tp_group().cpu_group
        if self.role == "prefill":
            # the PD prefill role: the prefill engine (its own weights and compiled programs), no GK. DSV41_PF_ENGINE:
            # "pf" the dsv41pf PrefillEngine (replicated caches, its own prefix cache); "cp" the dsv41cp engine on
            # Hy4's layout (stores = SGLang's pool pages, built and warmed in configure_kv_cache)
            t0 = time.time()
            if PF_ENGINE == "cp":
                from dsv41serve.prefill_host_cp import PrefillHostCP

                self.engine = PrefillHostCP(rank)
            else:
                from dsv41serve.prefill_host import PrefillHost

                self.engine = PrefillHost(rank)
                self.engine.warm()
            self.runtime = _RuntimeSlot(SLOTS)
            if rank == 0:
                logger.info("%s: PD prefill role, PrefillEngine built and warm in %.0fs", self.name, time.time() - t0)
            return
        from dsv41gk.runtime_core import DSv41GKCore
        from sglang_neuron.model_executor.runtime_init import neuron_device

        global CORE
        self.core = CORE = DSv41GKCore(rank, self.store, self.ctx, dspark=self.dspark, synthetic_al=self.synthetic_al,
                                       device=neuron_device())
        t0 = time.time()
        for wave in range(RANKS // 16):  # a rank's host copies are its whole weight set
            if rank // 16 == wave:
                self.core.load()
            dist.barrier(group=group)
        if rank == 0:
            logger.info("%s: weights of 64 ranks resident in %.0fs (store %s, %d positions a slot, dspark %s, "
                        "synthetic AL %s)", self.name, time.time() - t0, self.store, self.ctx, self.dspark,
                        self.synthetic_al or "off")

    # -- SGLang's pools -----------------------------------------------------------------------------------------------
    def configure_kv_cache(self, configurator, *, pre_model_load_memory):
        """SGLang's request table, token accounting pool (one minimal layer on the host: nothing reads or writes it; the
        KV lives in the GK's caches) and the platform's paged allocator, for the launch's --max-total-tokens (as Hy4's
        accounting pool, models/hy4/kv.py)."""
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigResult
        from sglang.srt.platforms import current_platform
        from sglang.srt.runtime_context import get_schedule

        schedule = get_schedule()
        page = int(schedule.page_size)
        if not schedule.max_total_tokens:
            raise ValueError(f"{self.name}: launch with --max-total-tokens (SGLang's token accounting only)")
        tokens = int(schedule.max_total_tokens) // page * page
        running = int(schedule.max_running_requests or SLOTS)
        if running > SLOTS:
            raise ValueError(f"{self.name}: --max-running-requests {running}: the GK has {SLOTS} slots")
        req_pool = configurator._build_req_to_token_pool(max_num_reqs=running)
        pool = accounting_pool_cls()(tokens, page_size=page, dtype=torch.bfloat16, head_num=1, head_dim=8, layer_num=1,
                                     device=configurator.device, enable_memory_saver=False, start_layer=0,
                                     end_layer=0)
        allocator = current_platform.get_paged_allocator_cls()(tokens, page_size=page, dtype=torch.bfloat16,
                                                               device=configurator.device, kvcache=pool,
                                                               need_sort=True)
        if self.role == "prefill" and PF_ENGINE == "cp" and not DRY:
            # the pool's pages are the engine's per-CP-index stores (page p of every store = SGLang page p)
            pool.dsv41_stores = self.engine.build_stores(tokens, page)
            try:  # HiCache's host tier mirrors these stores (neuron_host_pool); builds before cp_split3 have none
                from dsv41cp.hicache import bind_engine
            except ImportError:
                bind_engine = None
            if bind_engine is not None:
                bind_engine(self.engine.eng)
            self.engine.warm()
        return KVCacheConfigResult(max_total_num_tokens=tokens, max_running_requests=running,
                                   full_max_total_num_tokens=None, swa_max_total_num_tokens=None,
                                   req_to_token_pool=req_pool, token_to_kv_pool=pool,
                                   token_to_kv_pool_allocator=allocator, memory_pool_config=None)

    # -- runtime ------------------------------------------------------------------------------------------------------
    def _ensure_runtime(self, model_runner=None):
        if self.runtime is not None:
            return self.runtime
        import torch.distributed as dist

        from dsv41serve.worker import Engine

        from sglang_neuron.backend import stack

        rank = dist.get_rank()
        t0 = time.time()
        # the plugin owns the compiler environment (a launch may not set NEURON_CC_FLAGS): the GK's own arguments are
        # held while its kernels compile, the values the core tests compile with (torch-neuronx's -O2 and the backend
        # option the kernels need)
        env = {"NEURON_CC_FLAGS": os.environ.get("DSV41_CC_FLAGS", CC_FLAGS),
               "NEURON_COMPILER_OPT_LEVEL": os.environ.get("DSV41_OPT_LEVEL", "-O2")}
        with stack._held_compiler_env(env):
            self.core.compile()
            # the first calls trace and compile both kernels (cold: minutes) and fix their IO buffers; all slots idle
            for _ in range(2):
                self.core.step()
        if rank == 0:
            logger.info("%s: kernels compiled and warm in %.0fs; idle step %s ms [md, hash+engram, upload, target, "
                        "book, draft]", self.name, time.time() - t0, self.core.timing)
        self.engine = Engine(self.core, rank, role=self.role)
        self.runtime = _RuntimeSlot(SLOTS)
        return self.runtime

    def _runtime_for(self, phase: str):
        return self.runtime

    def bind_kv_cache(self, pool):
        raise RuntimeError(f"{self.name} keeps its KV in the GK's own caches")

    def forward(self, *args, **kwargs):
        raise RuntimeError(f"{self.name} runs every step through its DSPARK worker (dsv41serve.worker), not the model "
                           "runner's forward")


def pd_role() -> str:
    """SGLang's --disaggregation-mode of this launch: "null" (one node), "prefill" or "decode"."""
    try:
        from sglang.srt.runtime_context import get_disagg

        return str(get_disagg().disaggregation_mode or "null")
    except Exception:  # noqa: BLE001
        from sglang.srt.runtime_context import get_server_args

        return str(getattr(get_server_args(), "disaggregation_mode", "null") or "null")


def accounting_pool_cls():
    """SGLang's token accounting over one minimal layer, its buffers on the host (Hy4's Hy4AccountingPool)."""
    from sglang_neuron.mem_cache.memory_pool import NeuronMHATokenToKVPoolKind

    class DSv41AccountingPool(NeuronMHATokenToKVPoolKind):
        def _create_buffers(self) -> None:
            k_shape, shape = self.get_kv_buffer_shape()
            self.k_buffer = [torch.zeros((1, *k_shape[1:]), dtype=self.store_dtype, device="cpu")]
            self.v_buffer = [torch.zeros((1, *shape[1:]), dtype=self.store_dtype, device="cpu")]

        def get_contiguous_buf_infos(self, *args, **kwargs):
            """The NIXL KV manager's regions: dsv41serve.handoff's (the hand-off staging / slot caches), else the
            minimal host layer's."""
            try:
                from dsv41serve import handoff
            except ImportError:
                handoff = None
            fn = getattr(handoff, "pool_buf_infos", None)
            if fn is not None:
                return fn(self, pd_role())
            return super().get_contiguous_buf_infos(*args, **kwargs)

        def get_device_pool_infos(self, *args, **kwargs):
            raise RuntimeError("the DSv4.1 GK's KV lives in its own caches, not the accounting pool")

        def neuron_host_pool(self, *, page_size, host_size, pool_label="kv"):
            """HiCache's host tier (L2) over the prefill engine's stores (dsv41cp.hicache.DSv41HostPool, as Hy4's
            Hy4HostPool): sglang_neuron.mem_cache.mla_host_pool.build_kv_host_pool dispatches here."""
            from dsv41cp.hicache import host_pool_for
            return host_pool_for(self, page_size=page_size, host_size=host_size, pool_label=pool_label)

    return DSv41AccountingPool


class DeepseekV4ForCausalLM(DSV41GKForCausalLM):
    """The real checkpoint's model class: SGLang normalizes DeepseekV41ForCausalLM to this name
    (configs/deepseek_v41.py); the catalog entry "DeepseekV41ForCausalLM" serves it (launch rules: dsv41serve.launch)."""

    name = "DeepSeek-V4.1-Flash"


EntryClass = [DSV41GKForCausalLM, DeepseekV4ForCausalLM]
