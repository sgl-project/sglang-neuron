"""DeepSeek-V4.1-Flash's launch rules (catalog.ModelSpec.launch_hooks of "DeepseekV41ForCausalLM"). Imports stay inside
the functions: the launching process reads this module first.

The checkpoint is served as-is ($MODEL_DIR): SGLang's DeepseekV41Config normalizes its
architecture to DeepseekV4ForCausalLM (configs/deepseek_v41.py) and would take its DeepSeek-V4 path (DSA attention,
hybrid SWA window pools, the vision tower). On Neuron the model package owns all of it:
- text only: the checkpoint carries a 32-layer vision tower the GK / prefill engines do not serve; a launch that names
  no --enable-multimodal is served text-only, one that asks for it is refused;
- one pool: the package's configure_kv_cache builds the pool (decode role: SGLang's token accounting only, the KV in
  the GK's slot caches; prefill role: the dsv41cp engine's per-CP-index stores as the pool's pages), so SGLang's
  hybrid SWA window pool is off (--disable-hybrid-swa-memory) and no SGLang attention backend runs a step
  (DeepseekV4ForCausalLM.runs_no_sglang_attention);
- speculative decoding is DSPARK (the GK's in-kernel drafter), --speculative-dspark-block-size 5.
"""

import os


def prepare_process() -> None:
    """Nothing to register: the pinned SGLang knows the deepseek_v41 config type."""


def kv_page_size(server_args) -> int:
    from sglang_neuron.platform import PAGE_SIZE

    return PAGE_SIZE


def apply_defaults(server_args) -> None:
    if hasattr(server_args, "enable_multimodal") and getattr(server_args, "enable_multimodal", None) is None:
        server_args.enable_multimodal = False
    if hasattr(server_args, "disable_hybrid_swa_memory"):
        server_args.disable_hybrid_swa_memory = True


def launch_problems(server_args, checkpoint_config, environ=os.environ) -> list:
    problems = []
    if getattr(server_args, "enable_multimodal", None):
        problems.append("--enable-multimodal: the DeepSeek-V4.1 Neuron engines serve the text decoder only (no vision "
                        "tower)")
    algo = getattr(server_args, "speculative_algorithm", None)
    if algo and str(algo).upper() != "DSPARK":
        problems.append(f"--speculative-algorithm {algo}: the GK's drafter is DSPARK")
    if int(getattr(server_args, "tp_size", 64) or 64) != 64:
        problems.append(f"--tp-size {server_args.tp_size}: the engines run on 64 ranks (--tp-size 64)")
    return problems


def launch_settings(server_args) -> tuple:
    return ()


def rank_runtime_env(role) -> dict:
    return {}
