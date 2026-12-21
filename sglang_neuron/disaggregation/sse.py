# SPDX-License-Identifier: Apache-2.0
"""One line of an SGLang server's event stream (``data: {...}``), read by the PD load balancer, which watches a streamed
prefill's own stream and the decode's first event until the decode streams its first token
(balancer._Attempt.first_event)."""

from __future__ import annotations

import json
from typing import Optional, Tuple

DONE = b"data: [DONE]"


def _parse(line: bytes) -> Tuple[Optional[dict], Optional[str], Optional[int]]:
    """read_line's (meta_info, failure), and the HTTP status the failure names, if it names one."""
    try:
        chunk = json.loads(line[len(b"data:"):])
    except ValueError:
        return None, f"stream line that is not JSON: {line[:200]!r}", None
    if not isinstance(chunk, dict):
        return None, f"stream line that is not an object: {line[:200]!r}", None
    if "error" in chunk:
        error = chunk["error"]
        return None, f"stream error: {error}", _status(error.get("code") if isinstance(error, dict) else None)
    meta = chunk.get("meta_info") or {}
    finish = meta.get("finish_reason")
    if isinstance(finish, dict) and finish.get("type") == "abort":
        return None, f"aborted by the server: {finish.get('message')}", _status(finish.get("status_code"))
    return meta, None, None


def _status(value) -> Optional[int]:
    """An HTTP status, or None for a value that is not one (OpenAI's error ``code`` may also be a string)."""
    return value if isinstance(value, int) and not isinstance(value, bool) and 100 <= value < 600 else None


def read_line(line: bytes) -> Tuple[Optional[dict], Optional[str]]:
    """One ``data:`` line of a server's stream: (its meta_info, None) for an output chunk, or (None, the failure it
    reports): SGLang's error envelope, an output the server finished as aborted, or a line that is no JSON object. The
    line is parsed, not searched, since an answer's own text can make the bytes of a key: a chunk whose text is the
    token ``error``, or ends in a quote and ``error``, serializes as ``"error"``."""
    meta, error, _ = _parse(line)
    return meta, error


def stream_error(line: bytes) -> Optional[str]:
    """The failure one ``data:`` line of a server's stream reports, or None for an output chunk (read_line)."""
    return _parse(line)[1]


def stream_failure(line: bytes) -> Tuple[Optional[str], Optional[int]]:
    """(the failure one ``data:`` line reports, the HTTP status it names), or (None, None) for an output chunk. SGLang
    names one in its error envelope's ``code`` (400 for a request it refuses) and in an abort's ``status_code`` (500 for
    a KV transfer that failed); a line that is no JSON names none."""
    return _parse(line)[1:]


def first_token_text(line: bytes) -> Tuple[str, Optional[str]]:
    """What one ``data:`` line of a chat stream is to the prefill's first token (balancer --prefill-first-token):
    ``("role", None)`` for the opening chunk (the role and no text), ``("content", text)`` for a chunk of text alone,
    ``("name", function name)`` for a forced tool call's opening chunk (one call, index 0, its name and no arguments;
    QWEN3_VL_TOOL_NAME_EARLY sends it with the first token), each with one choice, no finish and no logprobs; else
    ``("other", None)``."""
    try:
        chunk = json.loads(line[len(b"data:"):])
    except ValueError:
        return "other", None
    choices = chunk.get("choices") if isinstance(chunk, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return "other", None
    choice = choices[0]
    delta = choice.get("delta")
    if choice.get("finish_reason") is not None or choice.get("logprobs") or not isinstance(delta, dict):
        return "other", None
    if delta.get("reasoning_content"):
        return "other", None
    content = delta.get("content")
    calls = delta.get("tool_calls")
    if calls:
        if content or not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
            return "other", None
        function = calls[0].get("function") or {}
        if calls[0].get("index") == 0 and function.get("name") and not function.get("arguments"):
            return "name", function["name"]
        return "other", None
    if isinstance(content, str) and content:
        return "content", content
    if delta.get("role") and not content:
        return "role", None
    return "other", None


def _plain(chunk: dict) -> bytes:
    return b"data: " + json.dumps(chunk, ensure_ascii=False, separators=(",", ":")).encode()


def without_prefix(line: bytes, prefix: str) -> Tuple[Optional[bytes], str, bool]:
    """A decode chat stream's ``data:`` line once the client has the prefill's first token text: (the line to send, or
    None to drop it; the part of ``prefix`` still to match; whether the line failed to match). The decode's opening
    chunk is dropped, since the client has the prefill's. A text chunk loses the part of ``prefix`` it starts with,
    and is rewritten only when it holds more text than that."""
    kind, text = first_token_text(line)
    if kind == "role":
        return None, prefix, False
    if kind != "content":
        return line, "", True
    if prefix.startswith(text):
        return None, prefix[len(text):], False
    if not text.startswith(prefix):
        return line, "", True
    chunk = json.loads(line[len(b"data:"):])
    chunk["choices"][0]["delta"]["content"] = text[len(prefix):]
    return _plain(chunk), "", False


def without_first_name(line: bytes, name: str) -> Tuple[Optional[bytes], bool, bool]:
    """A decode chat stream's ``data:`` line once the client has the prefill's opening chunk of a forced tool call
    named ``name``: (the line to send, or None to drop it; whether the decode's own opening of that call has passed;
    whether the line failed to match). The decode's role chunk is dropped; so is its first call's name (the client
    has the prefill's, with the prefill's call id), the call's arguments in that chunk kept without its id. A chunk
    with nothing of a call, a text or a finish (a usage-only chunk) passes unchanged."""
    kind, _ = first_token_text(line)
    if kind == "role":
        return None, False, False
    try:
        chunk = json.loads(line[len(b"data:"):])
        choice = chunk["choices"][0]
        delta = choice.get("delta") or {}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return line, True, True
    calls = delta.get("tool_calls") or []
    first = next((c for c in calls if isinstance(c, dict) and c.get("index") == 0
                  and (c.get("function") or {}).get("name")), None)
    if first is None:
        if not calls and not delta.get("content") and choice.get("finish_reason") is None:
            return line, False, False
        return line, True, True
    if first["function"]["name"] != name:
        return line, True, True
    kept = [c for c in calls if c is not first]
    if first["function"].get("arguments"):
        kept.insert(calls.index(first), dict(first, id=None, function=dict(first["function"], name=None)))
    delta["tool_calls"] = kept or None
    if not kept and not delta.get("content") and choice.get("finish_reason") is None and not chunk.get("usage"):
        return None, True, False
    return _plain(chunk), True, False
