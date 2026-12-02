# SPDX-License-Identifier: Apache-2.0
"""ErgoForCausalLM: the host SGLang builds for an Ergo checkpoint (models/host.py), on one trn3.48xlarge (``--tp-size
128`` at LNC1), greedy only, on the GLM-5.2 route: an aggregated server (prefill and decode in one process group) or one
PD role (``--disaggregation-mode prefill`` / ``decode``, a node each):

- the graphs (serve/graph.py): the prefill's programs, launched one after another a chunk (segment 0, segments 1..15
  on one shared program a prior tier, then the first token), and the decode step kernel (every layer and the head) in
  one graph per batch bucket, each calling the
  hardware-validated NKI kernels through ``wrap_nki`` (serve/kernels.py);
- the weights (serve/weights.py): loaded once from the pack (pack_model.py, ``SGLANG_NEURON_ERGO_PACK``) into
  whole-model device stacks both graphs share; SGLang's checkpoint iterator is left unread;
- the KV (serve/pools.py): the model's own caches (global stores paged by SGLang's 16384-token page id, page 0 the
  sink, with the local layers' tails checkpoint attached to each page; local rings of NSLOT = --max-running-requests
  request rows, slot = request row - 1), which both phases write in place, under SGLang's request pool and paged
  allocator over an accounting token pool; the prefix cache is the chunk-keyed radix tree over those pages, with
  HiCache's host tier (serve/hicache.py);
- the runtime (serve/runtime.py): the platform's, with the kernels' step inputs;
- the launch rules (launch.py): what the graphs serve, refused before any scheduler starts.

The checkpoint's dimensions must be the kernels' (config.ErgoDims.problems). A PD role builds only its phase's graph
(models/host.py: ``model_phase()`` is the role), so a prefill node warms the prefill programs alone and a decode node
the decode step alone; the KV moves between the two nodes' caches over NIXL (models/ergo/pd)."""
from __future__ import annotations

import logging

from sglang_neuron.models.ergo.config import ErgoDims
from sglang_neuron.models.ergo.serve.runtime import ErgoRuntime
from sglang_neuron.models.host import ModelHost, place_rest_on_device

logger = logging.getLogger(__name__)


class ErgoForCausalLM(ModelHost):
    """The Ergo server's host (the module docstring)."""

    name = "Ergo"
    # the prefill attention is the segment kernel's, not the platform's segmented kernel
    segmented_prefill = False
    # the prefill runs whole 16384-token chunks only (a prompt's last piece is zero-padded into the chunk)
    prefill_ladder = False
    runtime_class = ErgoRuntime

    def check_launch(self, config) -> None:
        """Refuse, before any group is built, a checkpoint whose dimensions the kernels do not run and a layout other
        than one 128-rank TP group (any role: aggregated, PD prefill, PD decode)."""
        from sglang_neuron import sglang_tree
        from sglang_neuron.models.ergo.serve import layout

        problems = ErgoDims.from_hf(config).problems()
        pc = sglang_tree.parallel_config()
        if int(pc.tp_size) != layout.WORLD or int(pc.pp_size) > 1:
            problems.append(f"--tp-size {pc.tp_size} --pp-size {pc.pp_size}: the kernels run on {layout.WORLD} ranks "
                            "(--tp-size 128, no pipeline)")
        if problems:
            raise ValueError("Ergo cannot be served with: " + "; ".join(problems))

    def build_graph(self, phase: str, config):
        """The phase's graph of this rank; its weights and caches are bound at load and at pool build."""
        from sglang_neuron.models.ergo.serve.graph import ErgoDecodeGraph, ErgoPrefillGraph
        from sglang_neuron.parallel.groups import get_neuron_attn_tp_group

        rank = get_neuron_attn_tp_group().rank_in_group
        graph = ErgoPrefillGraph if phase == "prefill" else ErgoDecodeGraph
        return graph(config, ErgoDims.from_hf(config), rank)

    def neuron_compiler_args(self, phase: str, default_args: list[str]) -> list[str]:
        """The platform's arguments for both phases: the graphs are the NKI kernels' custom calls and the glue around
        them, so ModelHost's -O2 decode switch would only change the glue."""
        return list(default_args)

    def fleet_digest(self) -> tuple:
        """The kernel sources every rank traces (serve/layout.kernel_digest) and the prior tiers it compiles."""
        from sglang_neuron.models.ergo.serve import layout

        return ("ergo", layout.kernel_digest(), ",".join(map(str, layout.TIERS)))

    def load_weights(self, weights):
        """Load this rank's operands from the pack once (serve/weights.ErgoWeights) and bind them into both graphs;
        SGLang's checkpoint iterator is left unread (the pack is the checkpoint the kernels run)."""
        if self._weights_loaded:
            raise NotImplementedError(f"{self.name} on Neuron does not update its weights in place")
        from sglang_neuron.model_executor.runtime_init import neuron_device
        from sglang_neuron.models.ergo.serve.weights import ErgoWeights, pack_dir

        device = neuron_device()
        rank = next(iter(self.model_graphs.values())).rank
        loaded = ErgoWeights.load(pack_dir(), rank, device, phases=tuple(self.model_graphs))
        for phase, graph in self.model_graphs.items():
            graph.bind_weights(loaded)
            place_rest_on_device(self.name, phase, graph, device)
        self._weights_loaded = True
        logger.info("%s weights loaded onto %s from the pack %s", self.name, device, pack_dir())

    def configure_kv_cache(self, configurator, *, pre_model_load_memory):
        """SGLang's request pool of the cache slots over an accounting token pool, and the model's caches on the device
        (serve/pools.configure_kv_cache)."""
        from sglang_neuron.models.ergo.serve import pools

        return pools.configure_kv_cache(configurator, self, pre_model_load_memory=pre_model_load_memory)

    def ergo_rank(self) -> int:
        """This process's rank r = 8 d + j (every graph's)."""
        return int(next(iter(self.model_graphs.values())).rank)

    def cache_keys(self) -> tuple:
        """The caches this process's graphs read and write (a PD decode's step graph: no tails pool)."""
        keys = set()
        for graph in self.model_graphs.values():
            keys.update(graph.cache_keys)
        return tuple(sorted(keys))

    def bind_caches(self, caches: dict, geo) -> None:
        """Bind the model's caches into every graph (both phases write them in place)."""
        for graph in self.model_graphs.values():
            graph.bind_caches(caches, geo)


EntryClass = ErgoForCausalLM
