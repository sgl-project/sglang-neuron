# SPDX-License-Identifier: Apache-2.0
"""The launch rules of Qwen3 (catalog.ModelSpec.launch_hooks), all of them about ``--speculative-algorithm NGRAM``
(speculative/ngram.py): what its worker and its decode graphs serve, refused by name in the launching process, and the
request options they do not serve, refused at the tokenizer. A launch without the flag keeps the platform's rules.
Imports at module level are stdlib only."""

from __future__ import annotations

ALGORITHM = "NGRAM"
DRAFT_TOKENS = 4
"""S without --speculative-num-draft-tokens: the tokens a decode step feeds a row, its last one and S - 1 drafts."""
DRAFT_TOKENS_SERVED = (2, 8)
"""The least and most S: below 2 there is no draft, and the decode attention kernel takes at most 8 tokens a row."""
MAX_RUNNING_REQUESTS = 48
"""The batch without --max-running-requests: what SGLang sets for this algorithm."""

TREE_FIELDS = ("speculative_ngram_min_bfs_breadth", "speculative_ngram_max_bfs_breadth", "speculative_ngram_match_type",
               "speculative_ngram_max_trie_depth", "speculative_ngram_capacity")
"""The settings of the token tree SGLang's own NGRAM worker drafts from, which this one does not have."""


def _ngram(server_args) -> bool:
    return str(getattr(server_args, "speculative_algorithm", None) or "").upper() == ALGORITHM


def _tree_defaults() -> dict:
    from sglang.srt.arg_groups.arg_utils import record_fields
    from sglang.srt.server_args import ServerArgs

    return {field.name: field.default for field in record_fields(ServerArgs) if field.name in TREE_FIELDS}


def kv_page_size(server_args) -> int:
    from sglang_neuron.platform import PAGE_SIZE

    return PAGE_SIZE


def launch_settings(server_args) -> tuple:
    return ()


def rank_runtime_env(role: str) -> dict:
    return {}


def apply_defaults(server_args) -> None:
    """Set S before SGLang does (12), and one draft a position in place of SGLang's default: its NGRAM resolution
    refuses a wider token tree on pages above one token. A breadth the launch set stays, for launch_problems to
    refuse. The batch is SGLang's own, set before the platform sizes the decode graphs from it
    (platform.default_decode_batch_sizes): SGLang sets it after, which would leave its own, denser sizes."""
    if not _ngram(server_args):
        return
    if server_args.speculative_num_draft_tokens is None:
        server_args.speculative_num_draft_tokens = DRAFT_TOKENS
    if server_args.max_running_requests is None:
        server_args.max_running_requests = MAX_RUNNING_REQUESTS
    if server_args.speculative_ngram_max_bfs_breadth == _tree_defaults()["speculative_ngram_max_bfs_breadth"]:
        server_args.speculative_ngram_max_bfs_breadth = 1


def launch_problems(server_args, checkpoint_config: dict, environ) -> list:
    if not _ngram(server_args):
        return []
    from sglang_neuron import sampling, serving_policy, sglang_tree

    role = str(getattr(server_args, "disaggregation_mode", None) or "null")
    drafts, (least, most) = server_args.speculative_num_draft_tokens, DRAFT_TOKENS_SERVED
    refused = {
        "without --disable-overlap-schedule: a step drafts from the tokens the last one accepted, so the overlap "
        "schedule is not served": not getattr(server_args, "disable_overlap_schedule", False),
        f"with --speculative-num-draft-tokens {drafts}: a decode step takes {least} to {most} tokens a row":
            not least <= drafts <= most,
        f"with --disaggregation-mode {role}: an aggregated server only": role != "null",
        "with DP attention (--enable-dp-attention, --dp-size)": sglang_tree.attention_dp_size(server_args) > 1,
        "with --enable-hierarchical-cache": bool(getattr(server_args, "enable_hierarchical_cache", False)),
        "with --speculative-ngram-external-corpus-path: the drafts come from a request's own tokens":
            bool(getattr(server_args, "speculative_ngram_external_corpus_path", None)),
        "with SGLANG_RUST_SERVER, which does not run the plugin's request checks":
            serving_policy._sglang_bool(environ.get("SGLANG_RUST_SERVER")),
        f"with SGLANG_NEURON_SAMPLER={sampling.sampler_mode()}: the drafts are verified against the greedy sampler's "
        "tokens": sampling.sampler_mode() != "greedy",
        f"with SGLANG_NEURON_MAX_TOP_LOGPROBS={sampling.MAX_TOP_LOGPROBS}: its requests get no logprobs, and the "
        "decode graphs would compute them for all S tokens": sampling.MAX_TOP_LOGPROBS > 0,
    }
    for name, default in _tree_defaults().items():
        value = getattr(server_args, name)
        served = (default, 1) if name == "speculative_ngram_max_bfs_breadth" else (default,)
        refused[f"with --{name.replace('_', '-')} {value}: the drafts come from a request's own tokens, not from "
                "SGLang's token tree"] = value not in served
    return [f"--speculative-algorithm {ALGORITHM} is not served {why}" for why, on in refused.items() if on]


def validate_request(obj, preferred, server_args, vocab_size: int) -> None:
    """The options the greedy sampler serves on a plain decode and NGRAM's worker does not. The sampler's own refusals
    (a sampled request, penalties, constrained output) have run before."""
    if not _ngram(server_args):
        return
    logprobs = getattr(obj, "return_logprob", None)
    asked = [name for name, on in (("return_logprob", any(logprobs) if isinstance(logprobs, list) else logprobs),
                                   ("session_params", getattr(obj, "session_params", None))) if on]
    if asked:
        raise ValueError(f"--speculative-algorithm {ALGORITHM} does not serve {' and '.join(asked)}: send the request "
                         "without it, or serve it from a server without speculative decoding")
