# SPDX-License-Identifier: Apache-2.0
"""``VIDU_PRO_PRELUDE`` (default 1): the realtime Avatar Pro backbone's work around its block graphs.

A chunk is three ``forward_step`` evaluations of the same audio, and the host work before each one's first block
graph ran with the cores idle. Here, with the same values:

- ``stage_chunk``: the chunk's host->device copies (the refiner's DAC tokens and noise, the backbone's DAC + Wav2Vec
  tokens and its initial noise) as one copy; each copy waits for every graph queued before it.
- ``patch_embed`` / ``a_embed`` as one graph a shape (``_embedded``) instead of ~10 eager launches, the audio's once a
  chunk (``_audio_embedding``).
- the references' identity ids, a ``torch.tensor(..., device=...)`` copy each evaluation, kept per layout.
"""

from __future__ import annotations

import inspect
import os
import sys

import torch

from sglang_neuron.sglang_patches import source_guard

_PRO = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.pro"

_A_EMBED = """\
            audio = self.a_embed(
                split_sequence(
                    audio[0].T.to(self.device, self.dtype), self.tp_group
                )
            )
"""
_A_EMBED_CACHED = "            audio = _vidu_audio_embedding(self, audio)\n"
_REFERENCE_IDS = """\
                torch.tensor(
                    [
                        i
                        for i, shape in enumerate(reference_grids, 1)
                        for _ in range(math.prod(shape))
                    ],
                    device=self.device,
                    dtype=torch.long,
                ),
"""
_REFERENCE_IDS_CACHED = "                _vidu_reference_ids(reference_grids, self.device),\n"
_AUDIO_UPLOADS = """\
    return torch.cat(
        [
            value[..., start : start + count].to(self.device, torch.float32)
            for value in features
        ],
        dim=1,
    )
"""
_AUDIO_UPLOAD = "    return _vidu_staged_audio(self, features, start, count)\n"
_NOISE = """\
        noise = torch.randn(
            (frames * height * width, channels),
            generator=self.generator,
            device="cpu",
            dtype=torch.float32,
        )
"""
_NOISE_STAGED = "        noise = _vidu_staged_noise(self, (frames * height * width, channels))\n"

_PATCH_EMBED = """\
        tokens = (
            video[0].permute(1, 2, 3, 0).flatten(0, 2).to(self.device, self.dtype)
        )
        x = self.patch_embed(split_sequence(tokens, self.tp_group))
"""
_PATCH_EMBED_GRAPH = "        x = _vidu_embedded(self, \"video\", video)\n"

_ids: dict = {}


#: VIDU_PRO_PRELUDE_GRAPHS (default 1): ``_embedded``'s graphs (0: the same work eager, once a chunk for the audio).
_GRAPHS = os.environ.get("VIDU_PRO_PRELUDE_GRAPHS", "1") == "1"


def enabled() -> bool:
    return os.environ.get("VIDU_PRO_PRELUDE", "1") == "1"


def _audio_embedding(self, audio: torch.Tensor) -> torch.Tensor:
    """``forward_step``'s ``a_embed`` of ``audio``, kept while the same ``audio`` tensor comes back (one chunk)."""
    held = self.__dict__.get("_vidu_audio_embedding")
    if held is not None and held[0] is audio:
        return held[1]
    embedded = _embedded(self, "audio", audio)
    self.__dict__["_vidu_audio_embedding"] = (audio, embedded)
    return embedded


def _embedded(self, kind: str, value: torch.Tensor) -> torch.Tensor:
    """``patch_embed`` of a ``[1, C, T, H, W]`` video latent or ``a_embed`` of ``[1, C, L]`` audio tokens, this rank's
    rows of them (``split_sequence``), as ``forward_step`` computes them: on Neuron (Avatar) one graph a shape, not
    the ~10 eager launches of the permute, the casts, the Linear and the RMSNorm, which follow the drain of the
    chunk's first upload with the cores idle (~40 ms at the start of every chunk)."""
    split = sys.modules[_PRO].split_sequence
    if kind == "video":
        module = self.patch_embed

        def rows(v):
            return v[0].permute(1, 2, 3, 0).flatten(0, 2)
    else:
        module = self.a_embed

        def rows(v):
            return v[0].T
    if value.device.type != "neuron" or getattr(self, "task", None) != "avatar" or not _GRAPHS:
        return module(split(rows(value).to(self.device, self.dtype), self.tp_group))
    graphs = self.__dict__.setdefault("_vidu_embed_graphs", {})
    key = (kind, tuple(value.shape), value.dtype)
    graph = graphs.get(key)
    if graph is None:
        import torch.distributed as dist

        from sglang_neuron.diffusion.compile_backend import compile_graph

        total = rows(value).shape[0]
        if self.tp_group is None:
            start, count = 0, total
        else:
            counts = sys.modules[_PRO].sequence_counts(total, self.tp_group)
            rank = dist.get_rank(self.tp_group)
            start, count = sum(counts[:rank]), counts[rank]
        dtype = self.dtype

        def embed(v):
            return module(rows(v).to(dtype).narrow(0, start, count).contiguous())

        graph = graphs[key] = compile_graph(embed, ("--model-type=transformer", "-O1"))
    return graph(value.contiguous())


def stage_chunk(model, extra: dict, decode: bool, device) -> bool:
    """A realtime Avatar chunk's host->device copies as one: the refiner's DAC tokens (``extra["_vidu_audio_ref"]``,
    BF16 as the refiner casts them), the refiner noise drawn ahead (``interleave.refiner_noise``), the backbone's DAC
    and Wav2Vec tokens (``prepare_audio``) and, on a ``decode`` chunk, its initial noise, drawn here from the
    backbone's generator as ``infer`` would draw it next (``_staged_noise``). Each copy waits for every graph queued
    before it; after the first they cost the host ~5 ms each with the cores idle. False: nothing staged (also for a
    Mini backbone, whose ``infer`` does not take the staged noise)."""
    if (not enabled() or getattr(model, "task", None) != "avatar" or getattr(device, "type", None) != "neuron"
            or not getattr(getattr(type(model), "forward_step", None), "_vidu_prelude", False)):
        return False
    from sglang_neuron.diffusion.models.vidu_s3 import interleave

    if model.__dict__.get("_vidu_staged_noise") is not None:
        raise RuntimeError("the previous chunk's staged noise was never drawn: the backbone generator is out of step")
    pieces = []
    dac, speech = extra.get("audio_ref"), extra.get("speech_cond")
    if not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in (dac, speech)):
        return False
    pieces.append(("audio_ref", dac.to(torch.bfloat16).to(torch.float32)))
    pieces.append(("audio", torch.cat([dac.to(torch.float32), speech.to(torch.float32)], dim=1)))
    for key, noise in interleave._NEXT_NOISE.items():
        pieces.append((("refiner", key), noise.to(torch.float32)))
    grid, generator = getattr(model, "grid", None), getattr(model, "generator", None)
    if decode and grid and generator is not None:
        channels = model.patch_embed[0].in_features
        shape = (3 * grid[0] * grid[1], channels)
        pieces.append(("noise", torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32)))
    flat = torch.cat([piece.reshape(-1) for _, piece in pieces]).to(device)
    views, offset = {}, 0
    for name, piece in pieces:
        views[name] = flat.narrow(0, offset, piece.numel()).view(piece.shape)
        offset += piece.numel()
    extra["_vidu_audio_ref"] = views["audio_ref"].to(torch.bfloat16)
    model.__dict__["_vidu_staged_audio"] = (dac, speech, views["audio"])
    model.__dict__["_vidu_staged_noise"] = views.get("noise")
    refiner = {name[1]: view for name, view in views.items() if isinstance(name, tuple)}
    if refiner:
        interleave._REFINER_NOISE.clear()
        interleave._REFINER_NOISE.update(refiner)
        interleave._NEXT_NOISE.clear()
    return True


def _staged_audio(self, features, start: int, count: int) -> torch.Tensor:
    """``prepare_audio``'s result: the staged copy (``stage_chunk``) when it is of these whole features, else one
    copy of the two slices concatenated on the host."""
    staged = self.__dict__.get("_vidu_staged_audio")
    if (staged is not None and staged[0] is features[0] and staged[1] is features[1] and start == 0
            and count == features[0].shape[-1]):
        del self.__dict__["_vidu_staged_audio"]
        return staged[2]
    return torch.cat([value[..., start : start + count].to(torch.float32) for value in features], dim=1).to(self.device)


def _staged_noise(self, shape) -> torch.Tensor:
    """``infer``'s chunk noise: the staged one (drawn from ``self.generator`` in ``stage_chunk``, which this call
    then does not draw again) if there is one of this shape, else drawn now."""
    staged = self.__dict__.pop("_vidu_staged_noise", None)
    if staged is not None and tuple(staged.shape) == tuple(shape):
        return staged
    if staged is not None:
        raise RuntimeError(f"staged chunk noise {tuple(staged.shape)} drawn for an infer of {tuple(shape)}")
    return torch.randn(shape, generator=self.generator, device="cpu", dtype=torch.float32)


def _reference_ids(reference_grids, device) -> torch.Tensor:
    """``forward_step``'s reference identity ids (read-only), one device copy per layout."""
    key = (tuple(tuple(grid) for grid in reference_grids), str(device))
    ids = _ids.get(key)
    if ids is None:
        import math

        if len(_ids) > 8:
            _ids.clear()
        ids = _ids[key] = torch.tensor(
            [i for i, shape in enumerate(reference_grids, 1) for _ in range(math.prod(shape))],
            device=device, dtype=torch.long)
    return ids


def install() -> None:
    if not enabled():
        return
    pro = sys.modules.get(_PRO)
    if pro is None:
        import importlib

        pro = importlib.import_module(_PRO)
    cls = pro.ViduS3MoEBackbone
    if getattr(cls.forward_step, "_vidu_prelude", False):
        return
    pro._vidu_audio_embedding, pro._vidu_reference_ids = _audio_embedding, _reference_ids
    pro._vidu_embedded = _embedded
    step = source_guard.with_substitutions(cls.forward_step, [(_PATCH_EMBED, _PATCH_EMBED_GRAPH),
                                                              (_A_EMBED, _A_EMBED_CACHED),
                                                              (_REFERENCE_IDS, _REFERENCE_IDS_CACHED)])
    step._vidu_prelude = True
    cls.forward_step = step
    pro._vidu_staged_audio, pro._vidu_staged_noise = _staged_audio, _staged_noise
    cls.prepare_audio = source_guard.with_substitutions(cls.prepare_audio, [(_AUDIO_UPLOADS, _AUDIO_UPLOAD)])
    infer = source_guard.with_substitutions(inspect.unwrap(cls.infer), [(_NOISE, _NOISE_STAGED)],
                                            decorators=("@torch.inference_mode()\n",))
    cls.infer = torch.inference_mode()(infer)
