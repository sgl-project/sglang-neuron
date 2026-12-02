# SPDX-License-Identifier: Apache-2.0
"""The launch rules of Ergo (catalog.ModelSpec.launch_hooks): one aggregated server on a trn3.48xlarge, or one PD role
(``--disaggregation-mode prefill`` / ``decode`` with ``--disaggregation-transfer-backend nixl``) on each of two.

The platform runs ``apply_defaults``, ``kv_page_size`` and ``launch_problems`` in the launching process, before any
scheduler starts, and applies ``launch_settings`` there; ``prepare_process`` runs in the launching process and in every
scheduler process; each rank takes ``rank_runtime_env``'s settings before its Neuron runtime starts.

Served: ``--tp-size 128`` at LNC1 (the kernels' 16 devices x 8 ranks), prefill and decode in the one TP group, the
prefill in whole 16384-token chunks (``--chunked-prefill-size 16384``, one request a forward), the prefix cache on the
chunk-keyed tree only (``--radix-cache-backend neuron-chunk``, which ``apply_defaults`` sets on an aggregated server or
a PD prefill that keeps the radix cache; or ``--disable-radix-cache``): its page is the chunk, one Ergo page, and it
keys only the pages a prompt fills, each written by the prompt's prefill with its store rows and its tails checkpoint
(mem_cache.chunk_keyed_tree.insert_cap), so a hit shares cached pages by reference and its prefill resumes at the next
chunk. SGLang's default tree would also key the pages a decode fills, which hold no tails checkpoint. HiCache
(``--enable-hierarchical-cache``) runs on that tree, the host tier moving whole pages with their tails
(serve/hicache.py). No speculative decoding, no DP attention, the greedy sampler, ``--max-running-requests`` cache
slots (at most
128: a decode step's block holds 128 requests) and a stated ``--context-length`` of at most 1M (the caches are sized
for it; the prefill compiles a graph per prior tier it reaches). SGLang's KV page is the 16384-token chunk (the global
stores are paged by SGLang's page id, serve/pools.py), and its pool is every request row at the context:
``--max-total-tokens`` = NSLOT x ceil(context / 16384) x 16384 (``apply_defaults`` sets it, ``launch_problems`` refuses
another value). The weights come from the pack pack_model.py writes
(``SGLANG_NEURON_ERGO_PACK``). A launch must fit a rank's 18 GiB of HBM with room for its requests (``hbm_budget``:
weights, caches, the runtime's own, the shared scratchpad at the role's page ``SCRATCHPAD_PAGE_MB``, and the loaded
programs' code, each part measured). Every refusal names the flag or variable to change.

A PD role takes the same flags at the same geometry; each node's --max-running-requests and --context-length size its
own caches (a prefill may hold fewer slots than its decode). A prefill serves the radix cache and HiCache as an
aggregated server does. A decode also needs --disaggregation-decode-extra-slots 0 (apply_defaults sets it) and no
HiCache; SGLang's fake backend serves a decode alone. A decode may keep a radix cache
(``--disaggregation-decode-enable-radix-cache``, on the chunk-keyed tree, which apply_defaults then sets): it keeps
the whole prompt pages of finished requests, so a later prompt sharing them (a multi-turn session's next turn) takes
only its new pages and its ring from the prefill (models/ergo/pd/handoff.transfer_page_indices).

Imports at module level are stdlib only: the catalog names this module and the launching process imports it before
anything else is decided; the rest is imported where it is used."""
from __future__ import annotations

import json
import os

WORLD = 128
CHUNK = 16384
MAX_CONTEXT = 1 << 20
# SGLang's KV page: one 16384-token chunk, one 1024-row block of every rank's global stores (serve/layout.PAGE)
PAGE = CHUNK
DECODE_MOE_ENV = "SGLANG_NEURON_ERGO_DECODE_MOE"      # serve/layout.DECODE_MOE_ENV
DECODE_PACK_ENV = "SGLANG_NEURON_ERGO_DECODE_PACK"    # serve/layout.DECODE_PACK_ENV
# expert-TP default up to 32 slots (serve/layout.DECODE_MOE_TP_ROWS: 8 routes a row; up to 16 rows one 128-pair
# partition tile, up to 32 two, decode/moe_tp.py). The 16-row step loads on the decode role's 128 MiB scratchpad page: an earlier "Failed to allocate resource"
# was the 3584 MiB page leaving no HBM, not the program (128K x 16, 2.0 GiB free; TPOT at 16
# requests 44.3 / 67.3 ms at 1K / 126K vs 50.8 / 73.3 ms on EP)
TP_MAX_ROWS = 32
HEADROOM_PAGES = 2          # serve/layout.HEADROOM_PAGES (stdlib-only module: kept in step by a unit test)
PACK_ENV = "SGLANG_NEURON_ERGO_PACK"
# the checkpoint's config.json model_type, which apply_defaults records for prepare_process in every process
MODEL_TYPE_ENV = "SGLANG_NEURON_ERGO_MODEL_TYPE"
DEFAULT_MODEL_TYPE = "ergo"
SAMPLER_ENV = "SGLANG_NEURON_SAMPLER"
# a program (the 64-layer decode step above all) may compile for longer than torch-neuronx's default 1200 s NEFF
# cache lock, past which every rank would compile it again
NEFF_CACHE_LOCK_TIMEOUT_S = "10800"
# a PD request's bootstrap and KV-transfer waits (SGLang's defaults 300 s each): at 1M a request queued behind two
# prompts on its prefill (~100 s each) passes 300 s and is aborted ("timed out after 301.3s in
# KVPoll.Bootstrapping", and "fail to receive KV Cache transfer done signal"); a PD launch defaults both to 1800 s
PD_TIMEOUT_ENVS = ("SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT", "SGLANG_DISAGGREGATION_WAITING_TIMEOUT")
PD_TIMEOUT_S = "1800"
# the decode step's grouped long loop (decode/attn.py ERGO_LG_PACK2 / ERGO_LG_PIPE, "auto" = on at R >= 8): a launch
# whose context reaches LONG_DECODE_CONTEXT turns both on for every batch bucket (row probe at 1M, byte-identical:
# R 1 30.2 -> 26.9, R 4 34.5 -> 31.0 ms; at 5K R 1 / R 4 lose 0.2 / 0.6 ms, which a long-context deployment accepts)
LONG_DECODE_CONTEXT = 1 << 19
LONG_DECODE_ENVS = ("ERGO_LG_PACK2", "ERGO_LG_PIPE")
PACK_LAYERS = 64
# the PD roles served besides the aggregated server, one node each at the same 128-rank geometry (models/ergo/pd)
ROLES = ("prefill", "decode")
# the radix-cache backend Ergo's prefix cache runs on (sglang_patches.chunk_keyed_tree.BACKEND): the chunk-keyed tree
RADIX_BACKEND = "neuron-chunk"
# the small prefill program (serve/layout.SMALL_ENV, SMALL_T): chunk 0 of a prompt of at most 8192 tokens, 2 more
# loaded programs. The launch turns it on by itself where the rank's HBM budget (hbm_budget) keeps SMALL_AUTO_FREE_GIB
# free after warm-up, and takes a stated SGLANG_NEURON_ERGO_SMALL_PREFILL=1 while MIN_FREE_GIB stays free
SMALL_ENV = "SGLANG_NEURON_ERGO_SMALL_PREFILL"
# the resume program (serve/layout.RESUME_ENV): a prefill forward resumes inside a page (whole-page hits, and the
# partial-page entries beside the radix tree, serve/layout.PARTIAL_PAGES_ENV), spans of 2048, 4096 and 8192 tokens: 6
# more loaded programs. On by itself where the HBM budget keeps SMALL_AUTO_FREE_GIB free with it; its 8192 span at o = 0 is
# the small program's (bit for bit, same time), so with it the small program stays off unless stated
RESUME_PROGRAMS = 6         # a resume tier's (serve/layout.resume_tiers: one, or two past RESUME_LOW_TIER pages)
RESUME_LOW_TIER = 8         # serve/layout.RESUME_LOW_TIER (kept in step by a unit test)
SAFE_PROGRAMS = 2           # the safe span's (serve/layout.SAFE_T): loaded with the resume program
RESUME_ENV = "SGLANG_NEURON_ERGO_RESUME"
PARTIAL_PAGES_ENV = "SGLANG_NEURON_ERGO_PARTIAL_PAGES"
PARTIAL_PAGES_MIN = 8       # the default partial-page entries' floor (apply_defaults)
TIERS = (1, 4, 16, 64)      # serve/layout.TIERS (kept in step by a unit test)
# The HBM scratchpad page, MiB, by serving role (catalog.ModelSpec.scratchpad_page_mb): the graphs compile with it
# (--hbm-scratchpad-page-size) and the runtime bills it (NEURON_SCRATCHPAD_PAGE_SIZE). Every loaded program shares one
# scratchpad a rank, the largest program's intermediate tensors rounded up to whole pages, and a page must hold the largest
# intermediate tensor (one crossing a page boundary gets a private copy). Measured in the NEFFs: a prefill
# segment program needs 907-972 MiB (the prior tier does not change it), the first-token program 5 MiB,
# a decode step 1-2 MiB. The plugin's 3584 MiB page billed a whole 3.5 GiB a rank in every role. The
# collective-destination alias guard (kernels/cc_keep.py) keeps buffers live past the collectives; the 16384-row
# segment programs' intermediate-tensor extent (def.json, max offset + size of the virtual buffers) grew from 744 to
# 1089 MiB (resume span 180 -> 285, small program 357 -> 485), past a 1024 MiB page (two pages: +1 GiB a rank). 1152
# MiB holds it in one page. The decode step does not load a prefill segment and keeps its 128 MiB page.
SCRATCHPAD_PAGE_MB = (("aggregated", 1152), ("prefill", 1152), ("decode", 128))
# A rank's HBM (GiB), measured with neuron-monitor (docs/model-recipes/ergo.md, "HBM budget"): what bounds a launch is
# the rank's 18 GiB (a trn3 device's 144 GiB over its 8 ranks), not a count of loaded programs (an earlier "9th program fails"
# was the 3.5 GiB scratchpad page leaving no HBM)
HBM_RANK_GIB = 18.0
WEIGHTS_GIB = 12.77          # the 21 layer stacks, head and embedding: 13.71e9 B with either expert layout
TP_EXPERTS_GIB = 8.25        # the expert-TP routed experts an aggregated server would hold beside the EP ones
# MXFP4 routed experts (a pack whose up_w holds uint16 x4 words, pack_model.py of an mxfp4 checkpoint): half the MXFP8
# expert words, the scales unchanged: 63 MoE layers x 64 MiB a rank fewer, in either layout (an MXFP4
# decode at 1M x 4 measured 6.6 GiB free, MXFP8 2.58)
MX4_SAVED_GIB = 63 * 64 / 1024
# the runtime's own: tensors past the weights and caches (IO sets, staging; 0.24 decode / 0.37 prefill) and
# constants (0.14 / 0.22)
RUNTIME_GIB = (("decode", 0.39), ("prefill", 0.6))
SCRATCH_EXTRA_GIB = 0.07     # the scratchpad's billing over its page
PROGRAM_GIB = (("decode", 0.025), ("prefill", 0.115))   # a loaded program's code (DMA rings, instructions)
# what a launch must keep free after warm-up for its requests' tensors (0.08 GiB left failed the first
# request on a 64 MiB allocation; 0.14 GiB served); the small program goes on by itself only above SMALL_AUTO_FREE_GIB
MIN_FREE_GIB = 0.25
SMALL_AUTO_FREE_GIB = 0.75
# the caches a rank holds a page (serve/layout.page_bytes_per_rank: 16 global layers' K / V store pages and, where a
# prefill writes them, 48 local layers' tails checkpoints) and a ring slot (48 local layers' K / V rings of 1024
# positions), bf16. A PD decode holds no tails pool (its step never reads it, the handoff does not send it)
STORE_PAGE_BYTES = 2 * 16 * 1024 * 128 * 2
TAILS_PAGE_BYTES = 48 * 2 * 512 * 128 * 2
PAGE_BYTES = STORE_PAGE_BYTES + TAILS_PAGE_BYTES
RING_SLOT_BYTES = 48 * 2 * 1024 * 128 * 2


def _get(server_args, name: str, default=None):
    value = getattr(server_args, name, None)
    return default if value is None else value


def _int(server_args, name: str, default: int = 1) -> int:
    return int(_get(server_args, name, default))


def kv_page_size(server_args) -> int:
    """SGLang's KV page: the chunk, whose page id is the global stores' block on every rank (serve/pools.py)."""
    return PAGE


def pool_tokens(server_args):
    """--max-total-tokens of a launch: every request row (--max-running-requests) at the context in whole pages
    (serve/layout.CacheGeometry.pool_tokens), or None while either is unset."""
    running, context = _get(server_args, "max_running_requests"), _get(server_args, "context_length")
    if running is None or context is None:
        return None
    return (int(running) * (-(-int(context) // PAGE)) + HEADROOM_PAGES) * PAGE   # serve/layout.HEADROOM_PAGES


def _served_tiers(context: int) -> tuple:
    """serve/layout.served_tiers: the prefill's prior tiers up to the one of the context's last chunk."""
    last = -(-int(context) // CHUNK) - 1
    top = next((t for t in TIERS if t >= last), TIERS[-1])
    return tuple(t for t in TIERS if t <= top)


def loaded_programs(server_args, small: bool, resume: bool = False):
    """The programs one rank of this launch loads, {"prefill": n, "decode": n} (None while the context is unset): a
    prefill's segment 0 and segment n of each tier its context reaches, its first token and, with ``small`` /
    ``resume``, the small / resume program's two segments; a decode step program a batch bucket (an aggregated server
    loads both)."""
    context = _get(server_args, "context_length", None)
    if context is None:
        return None
    buckets = len(_get(server_args, "cuda_graph_bs_decode", None) or [1])
    role = _role(server_args)
    rtiers = 1 if -(-int(context) // PAGE) <= RESUME_LOW_TIER else 2      # serve/layout.resume_tiers
    prefill = (2 * len(_served_tiers(context)) + 1 + (2 if small else 0)
               + (RESUME_PROGRAMS * rtiers + SAFE_PROGRAMS if resume else 0))
    return {"prefill": 0 if role == "decode" else prefill, "decode": 0 if role == "prefill" else buckets}


def cache_bytes(nslot: int, context: int, tails: bool = True) -> int:
    """The model's caches on a rank (serve/layout.CacheGeometry.bytes_per_rank): NSLOT x MAXC + HEADROOM_PAGES + 1
    pages (with their tails checkpoints where ``tails``: every role that prefills) and ceil(NSLOT / 16) + 1 ring
    slots."""
    pages = int(nslot) * (-(-int(context) // PAGE)) + HEADROOM_PAGES + 1
    return pages * (PAGE_BYTES if tails else STORE_PAGE_BYTES) + (-(-int(nslot) // 16) + 1) * RING_SLOT_BYTES


def pack_is_mxfp4(pack) -> bool:
    """Whether a pack's routed experts are MXFP4: its L01/up_w.npy holds uint16 words (the npy header's descr; an
    MXFP8 pack's are uint32). False when the pack or the file is missing."""
    import ast
    path = os.path.join(str(pack or ""), "L01", "up_w.npy")
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if head[:6] != b"\x93NUMPY":
                return False
            v1 = head[6] == 1
            n = int.from_bytes(head[8:10] if v1 else head[8:12], "little")
            f.seek(10 if v1 else 12)
            descr = ast.literal_eval(f.read(n).decode("latin1").strip()).get("descr", "")
    except (OSError, ValueError, SyntaxError, AttributeError):
        return False
    return descr in ("<u2", "|u2", "u2")


def _expert_pack(role: str, environ) -> str:
    """The pack whose routed experts a role holds: a decode's decode pack where set, else the pack."""
    if role == "decode" and environ.get(DECODE_PACK_ENV, "").strip():
        return environ[DECODE_PACK_ENV].strip()
    return environ.get(PACK_ENV, "").strip()


def hbm_budget(server_args, small: bool, environ=os.environ, resume: bool = False):
    """A rank's HBM after warm-up as the measured parts predict it (GiB, by part; None while the slots or the context
    are unset): weights, caches, the runtime's own, the shared scratchpad (one page of the role's) and the loaded
    programs' code; "free" is what is left for the requests."""
    running, context = _get(server_args, "max_running_requests"), _get(server_args, "context_length")
    if running is None or context is None or not 0 < int(running) <= WORLD or not 0 < int(context) <= MAX_CONTEXT:
        return None     # unset or refused on its own
    role = _role(server_args)
    if role not in ("null",) + ROLES:
        return None
    kind = "decode" if role == "decode" else "prefill"
    programs = loaded_programs(server_args, small, resume)
    tp_twice = role == "null" and environ.get(DECODE_MOE_ENV, "").strip().lower() == "tp"
    page = dict(SCRATCHPAD_PAGE_MB)["aggregated" if role == "null" else role] / 1024
    saved = MX4_SAVED_GIB if pack_is_mxfp4(_expert_pack(role, environ)) else 0.0
    parts = {"weights": WEIGHTS_GIB - saved + ((TP_EXPERTS_GIB - saved) if tp_twice else 0.0),
             "caches": cache_bytes(int(running), int(context), tails=role != "decode") / 2**30,
             "runtime": dict(RUNTIME_GIB)[kind],
             "scratchpad": page + SCRATCH_EXTRA_GIB,
             "programs": sum(n * dict(PROGRAM_GIB)[k] for k, n in programs.items())}
    parts["free"] = HBM_RANK_GIB - sum(parts.values())
    return parts


def _budget_text(parts: dict) -> str:
    return ", ".join(f"{k} {v:.2f}" for k, v in parts.items()) + " GiB"


def _checkpoint_model_type(server_args):
    config = os.path.join(str(_get(server_args, "model_path", "")), "config.json")
    if not os.path.isfile(config):
        return None
    with open(config) as f:
        return json.load(f).get("model_type")


def apply_defaults(server_args, environ=os.environ) -> None:
    """The launch values the kernels fix, where the launch leaves them unset: the 16384-token chunk, the decode batch
    buckets (each a 64-layer step program to compile; one, --max-running-requests, on an aggregated server, the powers
    of two below it too on a PD decode; set in the resolved --cuda-graph-config as well), no extra decode request rows
    on a PD decode (every row is a cache slot), the chunk-keyed radix tree (``RADIX_BACKEND``) on a launch that keeps
    the radix cache and prefills (an aggregated server or a PD prefill), the pool's tokens (--max-total-tokens,
    ``pool_tokens``), the small prefill program where the HBM budget leaves room for it and the NEFF cache lock's
    timeout; and the checkpoint's model_type for prepare_process. launch_problems refuses another chunk, pool size or
    radix backend, and a launch past the HBM budget."""
    environ.setdefault("TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT", NEFF_CACHE_LOCK_TIMEOUT_S)
    if _role(server_args) in ROLES:
        for name in PD_TIMEOUT_ENVS:
            environ.setdefault(name, PD_TIMEOUT_S)
    context_ = getattr(server_args, "context_length", None)
    if _role(server_args) != "prefill" and context_ is not None and int(context_) >= LONG_DECODE_CONTEXT:
        for name in LONG_DECODE_ENVS:
            environ.setdefault(name, "1")
    model_type = _checkpoint_model_type(server_args)
    if model_type:
        environ.setdefault(MODEL_TYPE_ENV, str(model_type))
    if getattr(server_args, "chunked_prefill_size", None) is None:
        server_args.chunked_prefill_size = CHUNK
    if _role(server_args) == "decode" and getattr(server_args, "disaggregation_decode_extra_slots", None) is None:
        # every request row is a cache slot (SGLang's default reserves extra rows for requests in transfer)
        server_args.disaggregation_decode_extra_slots = 0
    running_ = getattr(server_args, "max_running_requests", None)
    if (_role(server_args) == "decode" and environ.get(DECODE_PACK_ENV, "").strip()
            and not environ.get(DECODE_MOE_ENV, "").strip() and (running_ is None or int(running_) <= TP_MAX_ROWS)):
        # a PD decode with a decode pack runs the expert-TP routed experts (balanced across the devices; the full step
        # measured 41.6 -> 31.0 ms at R = 4, same KL): the decode node holds only that layout
        environ[DECODE_MOE_ENV] = "tp"
    keeps_tree = (getattr(server_args, "disaggregation_decode_enable_radix_cache", False)
                  if _role(server_args) == "decode" else not getattr(server_args, "disable_radix_cache", False))
    if keeps_tree and getattr(server_args, "radix_cache_backend", None) is None:
        # SGLang's default tree would key the pages a decode fills, which hold no tails checkpoint (and, on a PD
        # decode, KV its own steps wrote, not the prefill's)
        server_args.radix_cache_backend = RADIX_BACKEND
    running = getattr(server_args, "max_running_requests", None)
    locked = getattr(server_args, "_cuda_graph_config_locked", None) or ()
    if (running is not None and getattr(server_args, "cuda_graph_bs_decode", None) is None
            and ("decode", "bs") not in locked):
        # each bucket is one 64-layer step program (~20 MiB of code a rank). A PD decode takes the powers of two below
        # its slots too (_decode_ladder): a light load runs a smaller step (expert-TP, 128K x 8 slots, TPOT at 1K /
        # 126K: 1 request 19.1 / 20.8 ms on bucket 1 vs 22.8 / 28.8 ms on bucket 4). An aggregated
        # server, which also loads the prefill programs, takes one bucket.
        small = _decode_ladder(int(running)) if _role(server_args) == "decode" else ()
        _set_decode_buckets(server_args, sorted(set(small + (int(running),))))
    tokens = pool_tokens(server_args)
    if tokens is not None and getattr(server_args, "max_total_tokens", None) is None:
        server_args.max_total_tokens = tokens
    prefills = _role(server_args) != "decode"
    budget = hbm_budget(server_args, small=False, environ=environ, resume=True)
    if prefills and budget is not None and not environ.get(RESUME_ENV, "").strip():
        # the resume program (a forward resumes inside a page: whole-page hits and partial pages, ~0.5-0.6 s a span
        # instead of ~0.9 s a chunk) where its 4 programs fit with HBM to spare
        environ[RESUME_ENV] = "1" if budget["free"] >= SMALL_AUTO_FREE_GIB else "0"
    resume = environ.get(RESUME_ENV, "").strip() == "1"
    if (prefills and resume and not getattr(server_args, "disable_radix_cache", False)
            and not environ.get(PARTIAL_PAGES_ENV, "").strip() and running is not None):
        # a partial page per session, four a slot and at least PARTIAL_PAGES_MIN: a multi-turn client keeps more
        # sessions in flight than the prefill has slots, and the tree's eviction frees the entries first
        # (a 1M multi-turn benchmark, 4 sessions on 2 slots: 4 entries recomputed 5.83M tokens, 8 entries 4.84M)
        environ[PARTIAL_PAGES_ENV] = str(max(PARTIAL_PAGES_MIN, 4 * int(running)))
    budget = hbm_budget(server_args, small=True, environ=environ, resume=resume)
    if prefills and budget is not None and not environ.get(SMALL_ENV, "").strip():
        # the small prefill program (chunk 0 of a short prompt, ~0.2 s off its TTFT) where its 2 programs fit with
        # HBM to spare (SMALL_AUTO_FREE_GIB), unless the resume program's 8192 span serves those prompts
        environ[SMALL_ENV] = "1" if budget["free"] >= SMALL_AUTO_FREE_GIB and not resume else "0"


def _decode_ladder(running: int) -> tuple:
    """A PD decode's batch buckets below its slots: the powers of two (a batch pads to at most twice its size)."""
    out, size = [], 1
    while size < running:
        out.append(size)
        size *= 2
    return tuple(out)


def _set_decode_buckets(server_args, buckets: list) -> None:
    """The decode batch buckets: --cuda-graph-bs-decode and the decode bs of the resolved --cuda-graph-config, which
    the runtime reads (graph_runner: SGLang's resolved decode batch sizes). SGLang folds --cuda-graph-bs-decode into
    the config before any model hook runs, so the flag alone would leave its default sizes [1, 2, 3, ..] in place and
    the runtime would build a step program for every batch up to --max-running-requests."""
    server_args.cuda_graph_bs_decode = list(buckets)
    config = getattr(server_args, "cuda_graph_config", None)
    if config is not None and hasattr(config, "decode"):
        from sglang.srt.model_executor.cuda_graph_config import Phase, with_phase

        server_args.cuda_graph_config = with_phase(config, Phase.DECODE, bs=list(buckets), max_bs=max(buckets))


def _pack_problems(environ) -> list:
    pack = environ.get(PACK_ENV, "").strip()
    if not pack:
        return [f"{PACK_ENV} unset: set it to the pack pack_model.py wrote for this checkpoint (L00..L63, head/, emb/)"]
    missing = [f"L{i:02d}" for i in range(PACK_LAYERS) if not os.path.isdir(os.path.join(pack, f"L{i:02d}"))]
    missing += [f"head/w_r{r:03d}.npy" for r in range(WORLD) if not os.path.isfile(os.path.join(pack, "head",
                                                                                                  f"w_r{r:03d}.npy"))]
    missing += [f"emb/e_r{r:03d}.npy" for r in range(WORLD) if not os.path.isfile(os.path.join(pack, "emb",
                                                                                                 f"e_r{r:03d}.npy"))]
    if not os.path.isfile(os.path.join(pack, "head", "final_norm.npy")):
        missing.append("head/final_norm.npy")
    if missing:
        shown = ", ".join(missing[:6]) + (f" and {len(missing) - 6} more" if len(missing) > 6 else "")
        return [f"{PACK_ENV}={pack}: the pack lacks {shown} (pack_model.py writes every layer; the head and embedding "
                "shards are the pack's head/ and emb/)"]
    return []


def launch_problems(server_args, checkpoint_config: dict, environ=os.environ) -> list:
    """Every reason the launch is not served (the module docstring), naming the flag or variable to change."""
    from sglang_neuron.models.ergo.config import ErgoDims

    problems = [f"the checkpoint: {p}" for p in ErgoDims.from_hf(checkpoint_config).problems()]
    problems += _role_problems(server_args)
    if _int(server_args, "tp_size") != WORLD:
        problems.append(f"--tp-size {_int(server_args, 'tp_size')}: the kernels run on the {WORLD} NeuronCores of a "
                        f"trn3.48xlarge; launch with --tp-size {WORLD}")
    if _int(server_args, "pp_size") != 1:
        problems.append("--pp-size: the kernels run every layer on every rank; launch without it")
    if _int(server_args, "ep_size") != 1:
        problems.append("--ep-size: the kernels run their own EP16 x TP8 experts inside; launch without it")
    if bool(_get(server_args, "enable_dp_attention", False)) or _int(server_args, "dp_size") != 1:
        problems.append("--dp-size / --enable-dp-attention: the kernels run their own attention layout; launch without")
    chunk = _get(server_args, "chunked_prefill_size", None)
    if chunk is None or int(chunk) != CHUNK:
        problems.append(f"--chunked-prefill-size {chunk}: the prefill segments run {CHUNK}-token chunks; launch with "
                        f"--chunked-prefill-size {CHUNK}")
    if bool(_get(server_args, "enable_mixed_chunk", False)):
        problems.append("--enable-mixed-chunk: a prefill forward runs one request's chunk alone; launch without it")
    problems += _prefix_cache_problems(server_args)
    if _get(server_args, "speculative_algorithm", None):
        problems.append(f"--speculative-algorithm {server_args.speculative_algorithm}: the serving decode step is "
                        "one token a request; launch without it")
    running = _get(server_args, "max_running_requests", None)
    if running is None:
        problems.append("--max-running-requests unset: it is the number of cache slots the caches hold; launch with "
                        "--max-running-requests N (1..128)")
    elif not 0 < int(running) <= WORLD:
        problems.append(f"--max-running-requests {running}: a decode step's block holds at most {WORLD} requests")
    for bs in _get(server_args, "cuda_graph_bs_decode", None) or ():
        if running is not None and not 0 < int(bs) <= int(running):
            problems.append(f"--cuda-graph-bs-decode {bs}: a decode batch is 1..--max-running-requests ({running})")
    context = _get(server_args, "context_length", None)
    if context is None:
        problems.append(f"--context-length unset: the caches are sized for it (at most {MAX_CONTEXT}); launch with "
                        "--context-length")
    elif not 0 < int(context) <= MAX_CONTEXT:
        problems.append(f"--context-length {context}: the served contexts are 1..{MAX_CONTEXT}")
    stated, tokens = _get(server_args, "max_total_tokens", None), pool_tokens(server_args)
    if stated is not None and tokens is not None and int(stated) != tokens:
        problems.append(f"--max-total-tokens {stated}: the Ergo pool is every request row at the context, "
                        f"{tokens} tokens ({tokens // PAGE} pages of {PAGE}); launch without it")
    small = environ.get(SMALL_ENV, "").strip()
    if small not in ("", "0", "1"):
        problems.append(f"{SMALL_ENV}={small}: 1 (the small prefill program) or 0; unset, the launch decides")
        small = ""
    resume = environ.get(RESUME_ENV, "").strip()
    if resume not in ("", "0", "1"):
        problems.append(f"{RESUME_ENV}={resume}: 1 (the resume program) or 0; unset, the launch decides")
        resume = ""
    partial = environ.get(PARTIAL_PAGES_ENV, "").strip()
    if partial and not partial.isdigit():
        problems.append(f"{PARTIAL_PAGES_ENV}={partial}: the number of partial-page entries (0: none)")
    elif partial and int(partial) and resume != "1":
        problems.append(f"{PARTIAL_PAGES_ENV}={partial} without the resume program ({RESUME_ENV}=1), which is what "
                        "reads them")
    budget = hbm_budget(server_args, small == "1", environ, resume=resume == "1")
    if budget is not None and budget["free"] < MIN_FREE_GIB:
        what = " with the small prefill program" if small == "1" else ""
        what += " with the resume program" if resume == "1" else ""
        problems.append(f"the rank's HBM{what}: {_budget_text(budget)} of {HBM_RANK_GIB:.0f} (a launch keeps "
                        f"{MIN_FREE_GIB} GiB free for its requests' tensors); launch with fewer "
                        "--max-running-requests or a smaller --context-length"
                        + (f", or {SMALL_ENV}=0" if small == "1" else "")
                        + (f", or {RESUME_ENV}=0" if resume == "1" else "")
                        + (", or fewer decode buckets" if _role(server_args) != "prefill" else ""))
    sampler = environ.get(SAMPLER_ENV, "").strip().lower()
    if sampler not in ("", "greedy"):
        problems.append(f"{SAMPLER_ENV}={sampler}: the kernels' heads select the greedy token on the device; set it to "
                        "greedy or unset it")
    problems += _pack_problems(environ)
    from sglang_neuron.models.ergo.serve import xnode

    problems += xnode.config_problems(server_args, environ)
    return problems


def _prefix_cache_problems(server_args) -> list:
    """The prefix cache and HiCache rules (the module docstring): on an aggregated server or a PD prefill, a radix cache
    is the chunk-keyed tree, and HiCache needs it; a decode keeps neither (its own rules, _role_problems, refuse its
    radix flag)."""
    radix = not bool(_get(server_args, "disable_radix_cache", False))
    backend = _get(server_args, "radix_cache_backend", None)
    hicache = bool(_get(server_args, "enable_hierarchical_cache", False))
    if _role(server_args) == "decode":
        if hicache:
            return ["--enable-hierarchical-cache on a decode: its pages arrive from the prefill and only its device "
                    "tree keeps them; launch the decode without it"]
        if (bool(_get(server_args, "disaggregation_decode_enable_radix_cache", False))
                and backend != RADIX_BACKEND):
            return [f"--radix-cache-backend {backend} on a decode with --disaggregation-decode-enable-radix-cache: "
                    "the Ergo decode keeps only the whole prompt pages its prefills sent, which only the chunk-keyed "
                    f"tree keys; launch with --radix-cache-backend {RADIX_BACKEND} (the default when unset)"]
        return []
    problems = []
    if radix and backend != RADIX_BACKEND:
        problems.append(f"--radix-cache-backend {backend}: the Ergo prefix cache keys whole 16384-token pages a "
                        "prompt fills, each with its tails checkpoint, which only the chunk-keyed tree keeps (other "
                        "trees also key pages a decode fills); launch with --radix-cache-backend "
                        f"{RADIX_BACKEND} (the default when unset) or --disable-radix-cache")
    if hicache and not radix:
        problems.append("--enable-hierarchical-cache with --disable-radix-cache: HiCache backs the radix tree's "
                        f"pages; launch with --radix-cache-backend {RADIX_BACKEND}")
    return problems


def _role(server_args) -> str:
    role = str(_get(server_args, "disaggregation_mode", "null") or "null")
    return "null" if role in ("null", "none", "") else role


def _role_problems(server_args) -> list:
    """A PD role's own refusals: its KV moves over NIXL into the model's caches (models/ergo/pd), which no other
    backend reaches (SGLang's fake one serves a role measured alone: a decode on whatever its caches hold, a prefill
    that sends no KV, sglang_patches.pd_fake_prefill); a decode's every request row is a cache slot, so it holds no
    extra rows for requests in transfer. A cross-node prefill stage (serve/xnode.py) has its own (xnode.config_problems)."""
    role = _role(server_args)
    if role == "null":
        return []
    if role not in ROLES:
        return [f"--disaggregation-mode {role}: Ergo serves an aggregated server or a PD prefill or decode"]
    problems = []
    backend = str(_get(server_args, "disaggregation_transfer_backend", ""))
    if backend not in ("nixl", "fake"):
        problems.append(f"--disaggregation-transfer-backend {backend}: the Ergo {role} moves its KV with NIXL "
                        f"(--disaggregation-transfer-backend nixl, or fake for a {role} measured alone)")
    if role == "decode":
        extra = _get(server_args, "disaggregation_decode_extra_slots", 0)
        if int(extra or 0) != 0:
            problems.append(f"--disaggregation-decode-extra-slots {extra}: every decode request row is a cache slot "
                            "(--max-running-requests of them); launch with --disaggregation-decode-extra-slots 0")
    return problems


def request_problems(obj) -> list:
    """What a request asks that the Ergo graphs do not return: their heads select greedily on the device and return
    the token ids alone (serve/graph.py: {"token_ids"}), no logprobs and no hidden states."""
    problems = []
    if (getattr(obj, "return_logprob", False) or getattr(obj, "top_logprobs_num", 0)
            or getattr(obj, "token_ids_logprob", None)):
        problems.append("logprobs")
    if getattr(obj, "return_hidden_states", False):
        problems.append("hidden states")
    return problems


def validate_request(obj, preferred, server_args, vocab_size: int) -> None:
    """Refuse a request the graphs do not serve (``request_problems``) at the tokenizer of any role, with HTTP 400.
    Admitted, a logprob request reached the PD prefill's result copy, which raised and took the server down."""
    problems = request_problems(obj)
    if problems:
        raise ValueError("Ergo on Neuron returns greedy token ids only, not " + ", ".join(problems))


def launch_settings(server_args) -> tuple:
    """No settings beyond the catalog's: the kernels read no environment at import."""
    return ()


def rank_runtime_env(role: str) -> dict:
    """No Neuron runtime settings over the plugin's defaults (runtime_init.runtime_defaults)."""
    return {}


def prepare_process() -> None:
    """Register the checkpoint's config type with Transformers' AutoConfig in this process when Transformers does not
    know it (an Ergo config.json ships no configuration code): SGLang reads the config through AutoConfig. The type is
    the one apply_defaults read from the checkpoint (``SGLANG_NEURON_ERGO_MODEL_TYPE``), else ``ergo``."""
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from sglang_neuron.models.ergo.hf_config import ErgoConfig

    model_type = os.environ.get(MODEL_TYPE_ENV, "").strip() or DEFAULT_MODEL_TYPE
    if model_type in CONFIG_MAPPING:
        return
    if model_type != ErgoConfig.model_type:
        # a picklable class per type: SGLang ships the config to its scheduler processes
        raise ValueError(f"Ergo checkpoint model_type {model_type!r}: only {ErgoConfig.model_type!r} is registered")
    AutoConfig.register(model_type, ErgoConfig)
