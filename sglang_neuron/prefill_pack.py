# SPDX-License-Identifier: Apache-2.0
"""Packed prefill (opt-in, SGLANG_NEURON_PREFILL_PACK=K, K >= 2): up to K waiting requests share one prefill forward.

Each request takes one segment of S tokens (S the chunk, --chunked-prefill-size) of a k * S-token graph (2 <= k <= K
requests): its prompt sits at the start of its segment, the rest of the segment is padding. Everything token-wise
(embedding, QKV and its KV writes at each token's slot, norms, MoE, collectives) runs over the whole k * S rows; the
segmented attention runs once per segment, over that request's block table row and prior, so no request sees another's
keys. The LM head and the sampler take one row per request (its last token).

A request joins a pack only if it fits one segment whole (no chunking), no request of the pass is chunked, and the
launch serves the packed graphs (the scheduler and the model read the same variable). A pass with one request runs the
single-request graphs as before."""

from __future__ import annotations

import os

PACK_ENV = "SGLANG_NEURON_PREFILL_PACK"
# a packed request's segment in tokens (default the chunk): a multiple of 512 up to the chunk, e.g. 1536 for ~1.2k-token
# prompts (the attention reads its prior in 512-token tiles when the segment is not a tile itself)
SEGMENT_ENV = "SGLANG_NEURON_PREFILL_PACK_SEGMENT"
# a model's own admission rule beside the ones below, (adder, req) -> bool, set by its runtime (Muse-Glimmer's tight
# packing, models/muse_glimmer/sglang_model.py, admits text first chunks up to its largest packed graph); None: none
PACK_FILTER = None


def pack_max() -> int:
    """K: the most requests a packed prefill forward takes (0 or 1: packing off)."""
    try:
        k = int(os.environ.get(PACK_ENV, "0") or 0)
    except ValueError:
        raise ValueError(f"{PACK_ENV} must be an integer, got {os.environ.get(PACK_ENV)!r}") from None
    return k if k >= 2 else 0


def segment_tokens(chunk: int = None) -> int:
    """S: a packed request's segment, SGLANG_NEURON_PREFILL_PACK_SEGMENT or the launch's prefill chunk."""
    if chunk is None:
        from sglang.srt.runtime_context import get_schedule

        chunk = int(get_schedule().chunked_prefill_size or 0)
    seg = int(os.environ.get(SEGMENT_ENV, "0") or 0) or chunk
    if seg % 512 or seg > chunk:
        raise ValueError(f"{SEGMENT_ENV}={seg}: a packed segment is a multiple of 512 tokens up to the chunk ({chunk})")
    return seg


def segment_tile(seg: int) -> int:
    """The segmented attention's prior-KV tile for a segment: the segment, or the largest supported tile dividing it."""
    from sglang_neuron.utils.bucket_utils import SUPPORTED_KV_SEGMENT_SIZES

    if seg in SUPPORTED_KV_SEGMENT_SIZES:
        return seg
    return max(t for t in SUPPORTED_KV_SEGMENT_SIZES if seg % t == 0)


def _extend_len(req) -> int:
    return len(req.full_untruncated_fill_ids) - int(req.prefix_len)


def admits(adder, req) -> bool:
    """Whether ``req`` may join the pass's pack beside the requests already in it."""
    k = pack_max()
    if not k or len(adder.can_run_list) >= k or getattr(adder, "carries_chunked_req", False):
        return False
    if getattr(adder, "new_chunked_req", None) is not None:
        return False
    s = segment_tokens()
    if s <= 0:
        return False
    if not 0 < _extend_len(req) <= s:
        return False
    if not all(0 < r.extend_len <= s for r in adder.can_run_list):
        return False
    return PACK_FILTER is None or bool(PACK_FILTER(adder, req))


def add_packed(original_fn, adder, req, has_chunked_req, *args, **kwargs):
    """Admit ``req`` with a whole segment of chunk budget, so it is never cut, then give the pass its own budget back."""
    budget = adder.rem_chunk_tokens
    if budget is not None:
        adder.rem_chunk_tokens = segment_tokens()
    try:
        return original_fn(adder, req, has_chunked_req, *args, **kwargs)
    finally:
        if budget is not None:
            adder.rem_chunk_tokens = budget
