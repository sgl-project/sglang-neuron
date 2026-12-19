# SPDX-License-Identifier: Apache-2.0
"""Mini's caption at a fixed length (``VIDU_CAPTION_PAD``, default on), so a new prompt reuses the compiled graphs.

SGLang trims T5Gemma's output to the prompt's own token count, and that count is a dimension of every backbone
graph: the caption's K/V join each block's attention, in the condition prefill and in every step. Each new prompt
length compiled the backbone again (one device: 445-520 s a request instead of 7 s), and T5Gemma's eager kernels on the
device were generated again too (0.4 -> 4.8 s).

Here the caption is padded to the next bucket (``VIDU_CAPTION_BUCKETS``, default 32, 128, 256, 768, 2048, 4096 tokens) and the
padding is exact:

- ``prepare_caption`` pads the caption on the host and sets this bucket's device mask (a persistent tensor, updated
  in place, so the graphs read it as an input).
- Each block's ``c_qkv`` (the caption's only projection to Q/K/V) multiplies its output rows by the mask: the padding's
  q, k and v are zero, and stay zero through the q/k RMSNorm (the caption has no RoPE).
- The caption's K/V go last in every attention's keys (they were already, except in an Editing step, whose keys
  ``forward_editing`` reorders here; attention does not depend on the order of its keys), so the padding is the
  keys' zero tail. The blocks' attention (``flash_attention``) counts it among the last bucket's keys and has the
  kernel attend the keys before it (``cp_attention.nki_attention_trailing_zero_keys_masked``, ``kv_used_len``): the
  padding drops out as if absent.
- With T5Gemma on the device, its tokens are padded to the same bucket (with the attention mask, so the real tokens'
  output is unchanged) and its eager kernels stay at one shape.

The padding's own rows (zero queries) compute an average of the values that only ever feeds the padding again.
"""

from __future__ import annotations

import importlib
import os

import torch

_MINI = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini"
_STAGES = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3"

#: Bucket -> the device mask (``[P, 1]``, 1 for the prompt's tokens, 0 for the padding), updated in place.
_MASKS: dict[int, torch.Tensor] = {}
#: The bucket of the caption being prepared (a Python int: a graph specializes on it, as on any shape).
_BUCKET = [0]


def enabled() -> bool:
    return os.environ.get("VIDU_CAPTION_PAD", "1") == "1"


def buckets() -> tuple[int, ...]:
    # 32 holds the cookbook's one-device prompts (6-9 tokens, a benchmark's rewrites up to 27), 768 its 4x H200 ones
    # (567-693 tokens); every bucket a request uses compiles the backbone graphs once and loads them for good
    value = os.environ.get("VIDU_CAPTION_BUCKETS", "32,128,256,768,2048,4096")
    return tuple(sorted(int(v) for v in value.split(",") if v.strip()))


def bucket(length: int) -> int:
    for size in buckets():
        if length <= size:
            return size
    raise ValueError(f"caption of {length} tokens is longer than the largest bucket {buckets()[-1]}")


def current_bucket() -> int:
    """The caption bucket of the request being run (0 before any): the padding is among this many last keys."""
    return _BUCKET[0]


def set_length(length: int, size: int, device) -> None:
    """Point the caption mask at ``length`` real tokens in a bucket of ``size``."""
    host = torch.zeros(size, 1, dtype=torch.bfloat16)
    host[:length] = 1
    mask = _MASKS.get(size)
    if mask is None or mask.device != torch.device(device):
        _MASKS[size] = host.to(device)
    else:
        mask.copy_(host)
    _BUCKET[0] = size


class MaskedCaptionQKV(torch.nn.Module):
    """A block's ``c_qkv`` with the caption padding's output rows zeroed (the caption mask)."""

    def __init__(self, inner: torch.nn.Module, cp_group):
        super().__init__()
        self.inner = inner
        self.cp_group = cp_group

    def forward(self, x):
        out = self.inner(x)
        size = _BUCKET[0]
        if not size:
            return out
        mask = _MASKS[size]
        rows = x.shape[0]
        if rows != size:  # the prefill's sequence-split caption: this rank's rows of it
            from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import sequence_counts
            import torch.distributed as dist

            counts = sequence_counts(size, self.cp_group)
            start = sum(counts[: dist.get_rank(self.cp_group)])
            mask = mask[start: start + rows]
        return out * mask.to(out.dtype)


def wrap_model(model) -> int:
    """Zero the caption padding in each Mini block of ``model`` and mask zero keys in its attention; returns how
    many blocks."""
    mini = importlib.import_module(_MINI)
    count = 0
    for module in model.modules():
        if isinstance(module, mini.DenseAttention) and not isinstance(module.c_qkv, MaskedCaptionQKV):
            module.c_qkv = MaskedCaptionQKV(module.c_qkv, module.cp_group)
            module.attn.zero_key_mask = True
            count += 1
    return count


def _pad_prompt(self, request, prefill, original):
    prompt, mask = request.prompt, request.prompt_mask
    if prompt is None:
        out = original(self, request, prefill)
        length = getattr(self, "_vidu_caption_length", None)
        if length is not None:
            set_length(length, out.shape[0], out.device)
        return out
    prompt, mask = prompt.cpu(), None if mask is None else mask.cpu()
    if prompt.ndim == 3 and prompt.shape[0] == 1:
        prompt = prompt[0]
    if mask is not None:
        if mask.ndim == 2 and mask.shape[0] == 1:
            mask = mask[0]
        prompt = prompt[mask.to(torch.bool)]
    if prompt.ndim != 2 or not prompt.shape[0]:
        return original(self, request, prefill)  # upstream's own error
    length = prompt.shape[0]
    padded = prompt.new_zeros(bucket(length), prompt.shape[1])
    padded[:length] = prompt
    out = original(self, _Prompted(request, padded), prefill)
    self._vidu_caption_length = length
    set_length(length, out.shape[0], out.device)
    return out


class _Prompted:
    """A backbone request seen with a padded prompt and no mask."""

    def __init__(self, request, prompt):
        self._request, self.prompt, self.prompt_mask = request, prompt, None

    def __getattr__(self, name):
        return getattr(self._request, name)


class _BucketTokenizer:
    """T5Gemma's tokenizer, padding to the caption bucket (with the attention mask)."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __call__(self, prompts, *, padding=False, truncation=False, max_length=None, return_tensors=None, **kwargs):
        lengths = self._tokenizer(prompts, truncation=truncation, max_length=max_length, **kwargs)["input_ids"]
        size = bucket(max(len(ids) for ids in lengths))
        return self._tokenizer(prompts, padding="max_length", truncation=truncation, max_length=size,
                               return_tensors=return_tensors, **kwargs)

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)


#: DenseAttention.forward_editing at fba287ba: the step keys with the caption last (it sat before the current video).
_EDITING_KEYS = [
    ("""            + [conditions.reference, conditions.caption]
        )
        start = sum(kv.key.shape[0] for kv in blocks)
        key, value = concat_kv(blocks + [current, source_kv])""",
     """            + [conditions.reference]
        )
        start = sum(kv.key.shape[0] for kv in blocks)
        key, value = concat_kv(blocks + [current, source_kv, conditions.caption])"""),
    ("""        elif source_out is not None:
            step_kv.key[step_kv.end :].copy_(source_kv.key)
            step_kv.value[step_kv.end :].copy_(source_kv.value)""",
     """        elif source_out is not None:
            source_rows = slice(step_kv.end, step_kv.end + source_kv.key.shape[0])
            step_kv.key[source_rows].copy_(source_kv.key)
            step_kv.value[source_rows].copy_(source_kv.value)"""),
    ("""            if source_out is not None:
                step_kv.key[step_kv.end :].copy_(source_kv.key)
                step_kv.value[step_kv.end :].copy_(source_kv.value)""",
     """            if source_out is not None:
                source_rows = slice(step_kv.end, step_kv.end + source_kv.key.shape[0])
                step_kv.key[source_rows].copy_(source_kv.key)
                step_kv.value[source_rows].copy_(source_kv.value)"""),
]


def install() -> None:
    """Pad Mini's caption to its bucket (``prepare_caption``), put it last in an Editing step's keys, and pad
    T5Gemma's tokens when it runs on the device."""
    if not enabled():
        return
    from sglang_neuron.sglang_patches import source_guard

    mini = importlib.import_module(_MINI)
    attention = mini.DenseAttention
    if not getattr(attention.forward_editing, "_vidu_caption_last", False):
        rebuilt = source_guard.with_substitutions(attention.forward_editing, _EDITING_KEYS)
        rebuilt._vidu_caption_last = True
        attention.forward_editing = rebuilt
    backbone = mini.ViduS3DenseBackbone
    if not getattr(backbone.prepare_caption, "_vidu_caption_pad", False):
        original = backbone.prepare_caption

        def prepare_caption(self, request, prefill):
            return _pad_prompt(self, request, prefill, original)

        prepare_caption._vidu_caption_pad = True
        backbone.prepare_caption = prepare_caption

    stage = importlib.import_module(_STAGES).ViduS3TextEncodingStage
    if not getattr(stage._encode, "_vidu_caption_pad", False):
        encode = stage._encode

        def _encode(self, prompts):
            encoder = self.modules["text_encoder"]
            tokenizer = self.modules["tokenizer"]
            on_device = encoder.get_input_embeddings().weight.device.type != "cpu" and \
                os.environ.get("VIDU_CAPTION_PAD_TEXT", "1") == "1"
            if on_device and not isinstance(tokenizer, _BucketTokenizer):
                self.modules["tokenizer"] = _BucketTokenizer(tokenizer)
            elif not on_device and isinstance(tokenizer, _BucketTokenizer):
                self.modules["tokenizer"] = tokenizer._tokenizer
            return encode(self, prompts)

        _encode._vidu_caption_pad = True
        stage._encode = _encode
