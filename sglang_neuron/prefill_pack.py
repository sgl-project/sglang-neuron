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


def pack_max() -> int:
    """K: the most requests a packed prefill forward takes (0 or 1: packing off)."""
    try:
        k = int(os.environ.get(PACK_ENV, "0") or 0)
    except ValueError:
        raise ValueError(f"{PACK_ENV} must be an integer, got {os.environ.get(PACK_ENV)!r}") from None
    return k if k >= 2 else 0


def segment_tokens() -> int:
    """S: a packed request's segment, the launch's prefill chunk."""
    from sglang.srt.runtime_context import get_schedule

    return int(get_schedule().chunked_prefill_size or 0)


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
    return all(0 < r.extend_input_len <= s for r in adder.can_run_list)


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
