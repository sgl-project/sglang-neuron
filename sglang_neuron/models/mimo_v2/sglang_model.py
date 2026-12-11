# SPDX-License-Identifier: Apache-2.0
"""MiMoV2ForCausalLM: the host SGLang builds for a MiMo-V2 checkpoint (models/host.py), its graphs model.MiMoV2Graph.

Served on attention TP (no DP attention: SparseMoE and the aggregated server refuse it) with the experts over EP; the
target layout is TP64 / EP64 on the 64 logical cores of a trn2.48xlarge: one query head and one KV head of each
layer and 4 of the 256 experts a rank."""

import os

from torch import nn

from sglang_neuron.models.host import ModelHost
from sglang_neuron.models.mimo_v2.config import NAME, MiMoV2Config, mimo_v2_config
from sglang_neuron.models.mimo_v2.model import MiMoV2Graph, expert_scale_suffix
from sglang_neuron.models.transformer.config import check_bf16_launch


def check_layout(config: MiMoV2Config, tp: int, ep: int, attn_dp: int, role: str = "null") -> None:
    """Refuse a parallel layout the graphs cannot shard, before any weight loads. DP attention is served on a PD
    decode, with the experts over EP across the replicas (moe.MiMoV2MoE.serves_dp_attention)."""
    problems = []
    if attn_dp > 1 and role != "decode":
        problems.append("DP attention on a server that is not a --disaggregation-mode decode (the runtime serves it on "
                        "a PD decode only)")
    if attn_dp > 1 and ep != tp:
        problems.append(f"DP attention with --ep-size {ep}: the experts span the replicas, --ep-size {tp}")
    attn_tp = tp // max(attn_dp, 1)
    for kind_name, kind in (("full", config.full), ("sliding", config.swa)):
        if kind.num_heads % attn_tp:
            problems.append(f"{kind.num_heads} {kind_name}-attention heads do not shard over an attention TP of "
                            f"{attn_tp}")
        if attn_tp % kind.num_kv_heads:
            # the decode kernel attends one KV head per rank, so every rank replicates exactly one
            problems.append(f"{kind.num_kv_heads} {kind_name}-attention KV heads do not replicate one a rank across "
                            f"an attention TP of {attn_tp} (a multiple of {kind.num_kv_heads})")
    if config.num_experts % ep or tp % ep:
        problems.append(f"{config.num_experts} experts do not split over --ep-size {ep} within --tp-size {tp}")
    elif config.moe_intermediate_size % (tp // ep):
        problems.append(f"an expert intermediate size of {config.moe_intermediate_size} does not shard over the "
                        f"{tp // ep} ranks of each expert")
    if config.intermediate_size % attn_tp:
        problems.append(f"a dense intermediate size of {config.intermediate_size} does not shard over an attention TP "
                        f"of {attn_tp}")
    if config.vocab_size % attn_tp:
        problems.append(f"a vocabulary of {config.vocab_size} does not shard over an attention TP of {attn_tp}")
    if problems:
        raise ValueError(f"{NAME}: " + "; ".join(problems))


# the decode graphs' context rungs, a comma list (tokens, or K = 1024 tokens); decode_context_ladder's by default
DECODE_CONTEXTS_ENV = "SGLANG_NEURON_MIMO_DECODE_CONTEXTS"


class MiMoV2ForCausalLM(ModelHost):
    name = NAME

    def _set_stage(self, config) -> None:
        super()._set_stage(config)
        from sglang_neuron.models.mimo_v2 import mtp

        if mtp.enabled():
            # the KV pool's layers after the target's are the MTP layers' (SGLang sizes the pool from end_layer)
            self.end_layer += mtp.num_layers()

    @property
    def runtime_class(self):
        from sglang_neuron.models.mimo_v2.runtime import MiMoV2Runtime

        return MiMoV2Runtime

    @staticmethod
    def decode_context_ladder(context: int) -> list:
        """The decode's contexts (graph_runner.BucketConfig): the decode attention reads its graph's whole table, so a
        row's step costs its graph's context, not its own. Rungs at every power-of-two fraction of the context down to
        1/64, and at 3/4 of the top three (3/4, 3/8, 3/16: above an eighth of the context no rung is more than 4/3 of the
        next), none below 8K. At a 1M server: 16K 32K 64K 128K 192K 256K 384K 512K 768K 1M. A 100K row runs the 128K
        graph, not the 256K one: its 9 full-attention layers take about 485 us each instead of 712, 23.3 -> 20.4 ms a
        step at 8 rows of 100K, and AgentX 1M conc 8 measured P90 interactivity 51.8 against 48.6."""
        import os

        listed = os.environ.get(DECODE_CONTEXTS_ENV, "").strip()
        if listed:
            # the rungs themselves, in tokens or with a K suffix (1024 tokens): a batch's step costs its longest row's
            # rung times its batch bucket, so rungs closer together cost less padding (a 300K row in a 512K graph
            # costs its whole batch 85 ms a step at bs 8, the 320K graph's ~65)
            rungs = set()
            for item in listed.split(","):
                item = item.strip().lower()
                value = int(item[:-1]) * 1024 if item.endswith("k") else int(item)
                if value <= 0:
                    raise ValueError(f"{DECODE_CONTEXTS_ENV}={listed!r}: a rung must be above 0")
                rungs.add(min(value, context))
            rungs.add(context)
            return sorted(rungs)
        rungs = {context >> k for k in range(7)} | {3 * (context >> k) // 4 for k in range(3)}
        return sorted(r for r in rungs if r >= min(8192, context))

    def check_launch(self, config) -> None:
        from sglang_neuron import sglang_tree

        check_bf16_launch(config, self.name)
        mimo = mimo_v2_config(config)
        pc = sglang_tree.parallel_config()
        from sglang.srt.runtime_context import get_server_args as _args

        check_layout(mimo, int(pc.tp_size), int(pc.ep_size or 1), sglang_tree.attention_dp_size(pc),
                     str(getattr(_args(), "disaggregation_mode", "null") or "null"))
        dcp = int(getattr(pc, "attn_dcp_size", 1) or 1)
        if dcp > 1:
            from sglang.srt.runtime_context import get_server_args

            from sglang_neuron.distributed.decode_context_parallel import validate_dcp_heads

            from sglang_neuron.distributed.decode_context_parallel import full_layers_only

            # each DCP group's ranks share one KV head of every layer kind it shards (8 sliding KV heads: at most 8 at
            # TP64); on the hybrid SWA pool (a PD decode) it shards the full layers alone
            only_full = full_layers_only(get_server_args())
            for kind in ((mimo.full,) if only_full else (mimo.full, mimo.swa)):
                validate_dcp_heads(NAME, kind.num_heads, kind.num_kv_heads, int(pc.tp_size), dcp)
            if only_full and mimo.full.num_heads * dcp // int(pc.tp_size) == mimo.swa.num_heads // int(pc.tp_size):
                # the step kernel tells the full layers' owner-gated span mask from the sliding layers' by head count
                raise ValueError(f"{NAME}: --dcp-size {dcp} gathers as many full-layer query heads as a sliding "
                                 "layer holds; their span masks would share one key")
        if int(getattr(pc, "pp_size", 1) or 1) > 1:
            raise ValueError(f"{NAME}: --pp-size is not served; the graphs build every layer")

    def build_graph(self, phase: str, config) -> nn.Module:
        from sglang_neuron.models.mimo_v2.attention import fp8_kv_cache

        if fp8_kv_cache():
            # token-major FP8 K pages, the layout nkilib's decode attention reads heads of 256 in (attention.py)
            from sglang_neuron.model_executor import kv_layout

            kv_layout.declare(kv_layout.KVLayout(fp8_k_packed=False))
        mimo = mimo_v2_config(config)
        suffix = expert_scale_suffix(config)
        return MiMoV2Graph(mimo, phase, quantized=bool(mimo.quant_method), expert_suffix=suffix)

    def neuron_compiler_args(self, phase: str, default_args: list[str]) -> list[str]:
        """FP8 experts on Trn2 compile their float8_e4m3fn tensors as Trn2's e4m3 (launch.py): a frontend option,
        passed through the hlo2tensorizer options."""
        from sglang_neuron.models.mimo_v2.launch import FP8_CAST, FP8_FN_AS_E4M3

        args = super().neuron_compiler_args(phase, default_args)
        if os.environ.get(FP8_CAST) != "1":
            return args
        prefix = "--internal-hlo2tensorizer-options="
        for i, arg in enumerate(args):
            if arg.startswith(prefix):
                if FP8_FN_AS_E4M3 not in arg:
                    args = [*args[:i], f"{arg} {FP8_FN_AS_E4M3}", *args[i + 1:]]
                return args
        return [*args, prefix + FP8_FN_AS_E4M3]


EntryClass = [MiMoV2ForCausalLM]
