# SPDX-License-Identifier: Apache-2.0
"""SGLANG_NEURON_TOOL_ARGS_WS (on by default; 0 turns it off): a forced tool call's arguments may start with JSON
whitespace.

For a named or required tool choice SGLang builds a legacy structural tag per tool: a fixed begin (for the qwen parser
``<tool_call>\\n{"name":"<name>", "arguments":``), the arguments as a JSON schema (the tool's parameters when strict,
``{}`` otherwise) and a fixed end. XGrammar's JSON grammar has no whitespace before the root value, so the token
after ``"arguments":`` cannot start with a space, although JSON allows whitespace there and the model's own format
writes ``"arguments": {`` (its preferred token is `` {"``). Masked off its token, greedy decoding of a non-strict call
falls back to whatever the any-JSON grammar still allows: on Qwen3-VL-30B-A3B the string ``":{"`` or ``{}`` instead of
the report.

Here each tag of a legacy structural tag is compiled as XGrammar's own conversion of it
(``StructuralTag.from_legacy_structural_tag``: a triggered tag of begin, JSON-schema content, end), with the content a
sequence of JSON whitespace and the same JSON schema. Inside the JSON the grammar is unchanged; the whitespace takes
SGLang's ``--constrained-json-max-whitespace-cnt`` bound when one is set. Structural tags in XGrammar's own format
pass through unchanged.

The device sampler (SGLANG_NEURON_DEVICE_GRAMMAR) masks with the bitmask this grammar fills on the host, so both
samplers allow the same tokens.

Upstream: SGLang can take this as it is (python/sglang/srt/constrained/xgrammar_backend.py, the legacy branch of
dispatch_structural_tag)."""

from __future__ import annotations

import json
import os

ENV = "SGLANG_NEURON_TOOL_ARGS_WS"
_TARGET = "sglang.srt.constrained.xgrammar_backend.XGrammarGrammarBackend.dispatch_structural_tag"
# JSON's insignificant whitespace (RFC 8259 section 2)
_WS = "[ \\t\\n\\r]"


def enabled() -> bool:
    return os.environ.get(ENV, "1") == "1"


def leading_whitespace(max_whitespace_cnt=None) -> str:
    """The regex of the whitespace a tag's JSON content may start with."""
    return _WS + ("*" if max_whitespace_cnt is None else "{0,%d}" % int(max_whitespace_cnt))


def rewrite(key_string: str, max_whitespace_cnt=None) -> str:
    """A legacy structural tag's key as an XGrammar structural tag whose JSON contents may start with whitespace;
    any other key unchanged."""
    from sglang.srt.constrained.utils import is_legacy_structural_tag

    try:
        tag = json.loads(key_string)
    except (json.decoder.JSONDecodeError, TypeError):
        return key_string
    if not isinstance(tag, dict) or not is_legacy_structural_tag(tag):
        return key_string
    content = {"type": "json_schema", "json_schema": None}
    if max_whitespace_cnt is not None:
        content["max_whitespace_cnt"] = int(max_whitespace_cnt)
    tags = []
    for structure in tag.get("structures", []):
        schema = structure.get("schema")
        schema = {} if schema is None else schema
        if isinstance(schema, str):
            schema = json.loads(schema)
        tags.append({"type": "tag", "begin": structure["begin"], "end": structure["end"],
                     "content": {"type": "sequence", "elements": [
                         {"type": "regex", "pattern": leading_whitespace(max_whitespace_cnt)},
                         dict(content, json_schema=schema)]}})
    return json.dumps({"type": "structural_tag",
                       "format": {"type": "triggered_tags", "triggers": tag["triggers"], "tags": tags,
                                  "at_least_one": bool(tag.get("at_least_one", False))}})


def dispatch_structural_tag(original_fn, self, key_string, *args, **kwargs):
    """AROUND XGrammarGrammarBackend.dispatch_structural_tag."""
    if enabled():
        key_string = rewrite(key_string, getattr(self, "max_whitespace_cnt", None))
    return original_fn(self, key_string, *args, **kwargs)


def register(registry, around) -> None:
    registry.register(_TARGET, dispatch_structural_tag, around)
