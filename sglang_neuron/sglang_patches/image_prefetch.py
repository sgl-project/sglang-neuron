# SPDX-License-Identifier: Apache-2.0
"""QWEN3_VL_IMAGE_PREFETCH=1: an image request's data-URL images start decoding as soon as the chat request is parsed,
in a small thread pool, while the chat template renders and the prompt tokenizes. The multimodal processor's own two
steps then take the prefetched results: ``snapshot_media_source`` (the image's bytes and their content digest, the
artifact cache's key) and ``decode_media_snapshot`` (the decoded image). Without a prefetched result either step runs
as before. The snapshot is SGLang's own (sglang.srt.multimodal.cache.identity: the same bytes and digest), and the
decode is the processor's own decoder, so the artifact and its cache key are unchanged. The environment variable is
read on every request.

Single-stream image first token: the decode (4.3 ms for the 832x480 gate image with QWEN3_VL_FAST_PNG=2) and the
snapshot's base64 decode and digest (0.8 ms) began 5.4 ms after the request arrived; prefetched they begin at 2.1 ms."""

import collections
import concurrent.futures
import logging
import os
import threading

logger = logging.getLogger(__name__)

PREFETCH_ENV = "QWEN3_VL_IMAGE_PREFETCH"
# requests whose prefetched images were never taken (an artifact-cache hit, a request rejected before its images were
# processed) leave entries behind; the oldest go past this many
MAX_ENTRIES = 32
_lock = threading.Lock()
_by_url = collections.OrderedDict()
_by_digest = collections.OrderedDict()
_pool = None


def enabled() -> bool:
    return os.environ.get(PREFETCH_ENV, "0") == "1"


def _put(table, key, future):
    with _lock:
        table[key] = future
        while len(table) > MAX_ENTRIES:
            table.popitem(last=False)


def _take(table, key):
    with _lock:
        return table.pop(key, None)


def _image_urls(request):
    for message in getattr(request, "messages", None) or ():
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
            if kind != "image_url":
                continue
            image_url = part.get("image_url") if isinstance(part, dict) else getattr(part, "image_url", None)
            url = image_url.get("url") if isinstance(image_url, dict) else getattr(image_url, "url", None)
            if isinstance(url, str) and url.startswith("data:image/"):
                yield url


def _work(url, snapshot_future, image_future, decode):
    try:
        from sglang.srt.multimodal.cache import identity

        snapshot = identity.snapshot_media(url)
    except BaseException as exc:  # the processor's own snapshot reports it
        snapshot_future.set_exception(exc)
        image_future.set_result(None)
        return
    # the decode's entry first: a processor holding the snapshot finds it
    _put(_by_digest, snapshot.content_digest, image_future)
    snapshot_future.set_result(snapshot)
    try:
        image_future.set_result(decode(snapshot.data))
    except BaseException:
        image_future.set_result(None)


def prefetch(request, decode) -> None:
    """Start the snapshot and decode of each data-URL image of a chat request. ``decode(bytes)`` returns the decoded
    image or None (the processor's decoder then runs as usual)."""
    global _pool
    urls = [u for u in _image_urls(request)]
    if not urls:
        return
    if _pool is None:
        _pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="qwen3vl-image-prefetch")
    for url in urls:
        with _lock:
            if url in _by_url:
                continue
        snapshot_future = concurrent.futures.Future()
        image_future = concurrent.futures.Future()
        _put(_by_url, url, snapshot_future)
        _pool.submit(_work, url, snapshot_future, image_future, decode)


def take_snapshot(source):
    """The prefetched snapshot of a data URL (str, or an ImageData / mapping holding one), or None."""
    url = getattr(source, "url", None)
    if url is None and isinstance(source, dict) and "format" not in source:
        url = source.get("url")
    if url is None:
        url = source
    if not isinstance(url, str) or not url.startswith("data:image/"):
        return None
    future = _take(_by_url, url)
    if future is None:
        return None
    try:
        return future.result()
    except BaseException:
        return None


def take_image(snapshot):
    """The prefetched decode of a snapshot's bytes, or None."""
    digest = getattr(snapshot, "content_digest", None)
    if digest is None:
        return None
    future = _take(_by_digest, digest)
    return None if future is None else future.result()
