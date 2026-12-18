# SPDX-License-Identifier: Apache-2.0
"""Monolithic LingBot-World serving's UMT5 and Wan VAE on the DiT's own ranks.

With ``--lingbot-serving monolithic`` every DiT rank builds UMT5 (tensor-parallel over the DiT's
world) and the Wan VAE's streaming condition encoder and decoder, spatially sharded on one 8 x 8
grid over the 64 ranks (the frame's 60 latent rows padded to 64), and holds every session's
encoder and decoder state (:class:`StreamingWanComponents`). The model's chunk loop calls them
(``NeuronLingBotWorldModel._monolithic_finish``).

Every graph launches on ``device_io``'s in-flight bound, as the DiT's, and every hand-off stays on
the device:

* UMT5's output is the prompt embedding the DiT's text K/V graph reads;
* a chunk's condition encode ends in the condition graph (:class:`_Condition`: the mask and the
  normalized latent), which the DiT's prep reads;
* a chunk's decode starts from the commit graph's clean latent (:class:`_DecodeFrame`: frame
  pick, un-normalize, the sharded per-frame decode, the frame all-gather and the uint8
  rounding), and rank 0 reads the pixels back on the side stream (:meth:`StreamingWanComponents.frames`).

The condition encoder's fixed point (the chunk whose returned encoder history equals the one it
was given, so every later chunk's condition equals it) is checked on the host one chunk late,
before the next chunk's encode is queued (:meth:`StreamingWanComponents.resolve_condition`).
Every DiT rank makes the same calls in the same order (the collectives line up).
"""

from __future__ import annotations

import functools
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

#: UMT5's prompt length (tokens).
PROMPT_TOKENS = 512


@dataclass
class _EncodeSession:
    """One session's condition sequence (every DiT rank)."""

    image: torch.Tensor  # host [1, 3, 1, H, W] in [-1, 1]
    chunks: int | None
    state: object | None = None  # the encoder's WanStreamingEncodeState (None past the fixed point)
    encoded: int = 0  # chunks launched
    fixed: torch.Tensor | None = None  # the fixed point's device condition
    fixed_chunk: int | None = None
    # [(chunk, device condition, its reader, readers of the encoder history after it)] not yet
    # checked for the fixed point
    pending: list = field(default_factory=list)
    prev_latent: torch.Tensor | None = None
    prev_history: list | None = None
    last: torch.Tensor | None = None  # the last launched chunk's device condition
    conditions: dict = field(default_factory=dict)  # chunk -> device condition (recent chunks)
    launch_ms: dict = field(default_factory=dict)  # chunk -> host launch ms


@dataclass
class _DecodeSession:
    """One session's decoder cache (every DiT rank)."""

    feat_map: list | None = None
    frames: int = 0


class _DecodeFrame(nn.Module):
    """One latent frame of the streaming decode from the DiT's clean latent, one launch.

    ``x0`` (fp32 ``[1, 16, F, h, w]``, normalized) and ``select`` (fp32 one-hot ``[F]``) ->
    the un-normalized latent frame in the decoder's ``dtype`` (bf16) -> the sharded per-frame
    decode (``ShardedWanDecoderFrame``: this rank's block, its causal cache, the frame
    all-gather) -> ``[3, T, H, W]`` pixels holding the uint8 values as bf16
    (``roles.uint8_frames``' arithmetic: ``(v / 2 + 0.5).clamp(0, 1)`` in the decoder dtype, then
    ``* 255`` and round in fp32; every integer up to 256 is exact in bf16).
    """

    def __init__(self, frame, mean, std, dtype=torch.bfloat16):
        super().__init__()
        self.frame = frame
        self.dtype = dtype
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

    def forward(self, x0, select, *flat_cache, first_chunk):
        from sglang_neuron.diffusion.distributed.autoencoders.wan_spatial_shard import (
            SpatialShardContext,
        )

        z = SpatialShardContext._masked_select(x0, select > 0, 2).unsqueeze(2)
        z = (z * self.std + self.mean).to(self.dtype)
        video, *cache = self.frame(z, *flat_cache, first_chunk=first_chunk)
        video = video.clamp(-1.0, 1.0)
        pixels = (video[0] / 2 + 0.5).clamp(0, 1).float().mul(255).round().to(torch.bfloat16)
        return pixels, *cache


class _Condition(nn.Module):
    """``[1, 20, F, h, w]`` fp32 condition (the temporal mask and the normalized image latent)
    from the encoder's gathered moments of the chunk's ``F`` latent frames."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

    def forward(self, mask, *moments):
        latent = torch.cat(moments, dim=2)
        latent = latent[:, : latent.shape[1] // 2].float()
        latent = (latent - self.mean) / self.std
        return torch.cat((mask, latent), dim=1)


class StreamingWanComponents:
    """UMT5 and the sharded VAE on every DiT rank, and the sessions' encoder / decoder state."""

    def __init__(
        self,
        *,
        model_path: str,
        height: int,
        width: int,
        frames_per_chunk: int,
        device,
        latents_mean: torch.Tensor,
        latents_std: torch.Tensor,
        vae_grid: tuple[int, int],
    ) -> None:
        """Load UMT5 and the checkpoint's Wan VAE, then build, compile and warm up every graph
        (collective: every DiT rank, in the same order). Every graph launches on
        ``backend.device_io`` (``before_launch`` / ``after_launch``: the thread's in-flight bound,
        shared with the DiT's graphs) and every host read waits only for its own graph
        (``readback_many`` with the graph's launch event, on the side stream)."""
        import torch.distributed as dist

        from sglang_neuron.diffusion.distributed.autoencoders.wan_spatial_shard import (
            SpatialShardContext,
        )
        from sglang_neuron.diffusion.models.lingbot_world.roles import (
            TEXT_COMPILER_ARGS,
            _compile_backend,
            load_wan_vae,
        )
        from sglang_neuron.diffusion.models.umt5_encoder.umt5_encoder import (
            NeuronTextEncoderWrapper,
        )

        text_encoder = NeuronTextEncoderWrapper(
            model_path=model_path, dtype=torch.bfloat16, tp_group=dist.group.WORLD
        )
        text_encoder.load_weights(os.path.join(model_path, "text_encoder"))
        text_encoder.compile(
            backend=_compile_backend(),
            fullgraph=True,
            dynamic=False,
            options={"model_name": "lingbot_text_encoder", "compiler_args": list(TEXT_COMPILER_ARGS)},
        )
        vae = load_wan_vae(model_path, device)
        vae_group = dist.group.WORLD
        grid = tuple(int(v) for v in vae_grid)
        # The decoder's context, then the encoder's (each pads its own rows): every rank creates
        # their row / column groups in this order.
        decoder_ctx, encoder_ctx = (
            SpatialShardContext.for_group(vae_group, *grid) for _ in range(2)
        )
        self._build(
            text_encoder.to(device),
            vae,
            vae_group,
            decoder_ctx,
            encoder_ctx,
            height=height,
            width=width,
            frames_per_chunk=frames_per_chunk,
            device=device,
            latents_mean=latents_mean,
            latents_std=latents_std,
        )

    @classmethod
    def from_parts(
        cls,
        *,
        text_encoder,
        vae,
        group,
        decoder_ctx,
        encoder_ctx,
        height: int,
        width: int,
        frames_per_chunk: int,
        device,
        latents_mean: torch.Tensor,
        latents_std: torch.Tensor,
    ) -> StreamingWanComponents:
        """The components on a loaded ``text_encoder`` and ``vae`` (``device``) and the VAE's
        ``group`` with its decoder's and encoder's shard contexts on one grid (as ``__init__``
        builds them); built and warmed up as ``__init__`` does."""
        self = cls.__new__(cls)
        self._build(
            text_encoder,
            vae,
            group,
            decoder_ctx,
            encoder_ctx,
            height=height,
            width=width,
            frames_per_chunk=frames_per_chunk,
            device=device,
            latents_mean=latents_mean,
            latents_std=latents_std,
        )
        return self

    def _build(
        self,
        text_encoder,
        vae,
        vae_group,
        dec_ctx,
        enc_ctx,
        *,
        height,
        width,
        frames_per_chunk,
        device,
        latents_mean,
        latents_std,
    ) -> None:
        """The VAE's graphs on its shard contexts, then the warm-up. On the CPU
        (``SGLANG_NEURON_CPU_MODE``) every graph runs eagerly, as :meth:`launch` calls it."""
        from sglang_neuron.diffusion.distributed.autoencoders.wan_spatial_shard import (
            ShardedWanDecoderFrame,
            SpatialShardedWanDecoder,
            SpatialShardedWanEncoder,
        )
        from sglang_neuron.diffusion.models.lingbot_world.roles import (
            DECODER_COMPILER_ARGS,
            ENCODER_COMPILER_ARGS,
            _compile_backend,
        )

        self.device = device
        self.height, self.width = int(height), int(width)
        self.frames_per_chunk = int(frames_per_chunk)
        self.latent_hw = (self.height // 8, self.width // 8)
        #: The launch event of the last graph :meth:`launch` queued (None on the CPU).
        self.last_event = None
        self.text_encoder = text_encoder
        self.vae = vae
        mean, std = latents_mean.float().to(device), latents_std.float().to(device)
        grid = (dec_ctx.n_h, dec_ctx.n_w)
        on_device = device.type != "cpu"

        def compiled(module, name, args):
            if not on_device:
                return module
            return torch.compile(
                module,
                backend=_compile_backend(),
                fullgraph=True,
                dynamic=False,
                options={"model_name": name, "compiler_args": list(args)},
            )

        # A grid whose rows do not divide the frame (8 x 8 of 60 latent rows) pads its bottom to
        # the next multiple (exact: see SpatialShardContext.set_row_padding); a no-op otherwise.
        latent_h = self.latent_hw[0]
        dec_ctx.set_row_padding(latent_h, -(-latent_h // grid[0]) * grid[0])
        decoder = SpatialShardedWanDecoder(vae, vae_group, *grid, ctx=dec_ctx, pad_rows=True)
        if on_device:
            decoder.register_replica_groups()
        frame = _DecodeFrame(
            ShardedWanDecoderFrame(vae.post_quant_conv, vae.decoder, dec_ctx), mean, std, vae.dtype
        )
        self._decode_graphs = {
            first: functools.partial(
                compiled(
                    frame,
                    f"lingbot_monolithic_dec_{'first' if first else 'rest'}",
                    DECODER_COMPILER_ARGS,
                ),
                first_chunk=first,
            )
            for first in (True, False)
        }
        f = self.frames_per_chunk
        self._frame_select = [
            torch.nn.functional.one_hot(torch.tensor(i), f).float().to(device) for i in range(f)
        ]
        self._dec_block = dec_ctx.local_extent(dec_ctx.padded_height(latent_h), self.latent_hw[1])

        self.encoder = SpatialShardedWanEncoder(vae, vae_group, *grid, ctx=enc_ctx, pad_rows=True)
        if on_device:
            self.encoder.compile(
                backend=_compile_backend(),
                fullgraph=True,
                dynamic=False,
                options={
                    "model_name": "lingbot_monolithic_enc",
                    "compiler_args": list(ENCODER_COMPILER_ARGS),
                },
            )
        self._condition_graph = compiled(
            _Condition(mean, std), "lingbot_monolithic_condition", ENCODER_COMPILER_ARGS
        )
        in_h, in_w = self.encoder.input_extent(self.height, self.width)
        # Cast on the host, then upload: no eager dtype conversion on the device.
        self._zero_block = torch.zeros(1, 3, 4, in_h, in_w, dtype=vae.dtype).to(device)
        self._masks = {}
        for first in (True, False):
            m = torch.zeros(1, 4, f, *self.latent_hw, dtype=torch.float32)
            if first:
                m[:, :, 0] = 1
            self._masks[first] = m.to(device)
        self.grid = grid
        self._encodes: dict[str, _EncodeSession] = {}
        self._decodes: dict[str, _DecodeSession] = {}
        self._warm_up()

    # -- warm-up ------------------------------------------------------------------------

    def _warm_up(self) -> None:
        """Compile every graph (UMT5, both encoder graphs and the condition graph, both decode
        graphs) under the serving's inference mode: Dynamo guards on it, so a warm-up in another
        grad mode would leave every graph to retrace in the first served session."""
        ids = torch.zeros(1, PROMPT_TOKENS, dtype=torch.long)
        with torch.inference_mode():
            self.umt5(ids, torch.ones_like(ids)).cpu()
            self.open_encode("__warmup__", torch.zeros(1, 3, 1, self.height, self.width), None)
            for chunk in range(2):  # the opening and the continuation graphs
                self.condition("__warmup__", chunk).cpu()
            self.resolve_condition("__warmup__")
            x0 = torch.zeros(1, 16, self.frames_per_chunk, *self.latent_hw).to(self.device)
            for _ in range(2):  # the first-frame and the steady decode graphs
                for out, _ in self.launch_decode("__warmup__", x0):
                    out.cpu()
        self.release("__warmup__")

    # -- ENCODE: the prompt -------------------------------------------------------------

    def umt5(self, input_ids, attention_mask) -> torch.Tensor:
        """UMT5 of one prompt: ``[1, 512, 4096]`` bf16 on the device, on every rank."""
        # Called directly (its output is a model output, not a tensor the queue can track).
        out = self.text_encoder(input_ids.to(self.device), attention_mask.to(self.device))
        return out.last_hidden_state

    # -- ENCODE: the image condition ----------------------------------------------------

    def open_encode(self, session_id: str, image: torch.Tensor, chunks: int | None) -> None:
        """Every rank: start ``session_id``'s condition sequence from its source image."""
        self._encodes[session_id] = _EncodeSession(
            image=image.float().cpu(),
            chunks=chunks,
            state=self.encoder.new_encode_state(session_id),
        )

    def launch(self, graph, *args):
        """Queue one graph on ``device_io``'s in-flight bound and keep its launch event
        (:attr:`last_event`); returns the graph's outputs."""
        if self.device.type == "cpu":
            self.last_event = None
            return graph(*args)
        from sglang_neuron.backend import device_io

        device_io.before_launch()
        out = graph(*args)
        self.last_event = device_io.after_launch()
        return out

    def _launch_encode(self, enc: _EncodeSession, chunk: int):
        """Queue chunk ``chunk``'s encode (one encoder step per latent frame: the image, then 4
        zero pixel frames each) and its condition graph; returns the device condition and the
        launch events of the condition graph and of the last encoder step."""
        size = (self.height, self.width)
        moments = []
        for i in range(self.frames_per_chunk):
            if chunk == 0 and i == 0:
                image = self.encoder.ctx.pad_rows(enc.image.to(self.vae.dtype))
                block = self.encoder.ctx.local_slice_haloed(image, 1)
                x = block.contiguous().to(self.device)
            else:
                x = self._zero_block
            moments.append(
                self.encoder.encode_step(x, enc.state, full_size=size, launch=self.launch)
            )
        history_event = self.last_event  # the last encoder step: its outputs are the history
        cond = self.launch(self._condition_graph, self._masks[chunk == 0], *moments)
        return cond, self.last_event, history_event

    @torch.no_grad()
    def condition(self, session_id: str, chunk: int) -> torch.Tensor:
        """Chunk ``chunk``'s ``[1, 20, F, h, w]`` fp32 condition on the device (every rank, in
        lockstep; no host wait). The fixed point's once it is known, else the chunk's encode,
        queued on its first call (a chunk's later calls return the same tensor; chunks come in
        order). Past the session's chunk count, the last chunk's.

        The fixed point is checked one chunk late (:meth:`resolve_condition`, before the next
        chunk's encode is queued): until then a chunk past it is encoded as well, and equals it.
        """
        enc = self._encodes[session_id]
        known = enc.conditions.get(chunk)
        if known is not None:
            return known
        if enc.fixed is None and enc.pending:
            self.resolve_condition(session_id)
        if enc.fixed is not None:
            cond = enc.fixed
        elif enc.chunks is not None and chunk >= enc.chunks:
            cond = enc.last
        else:
            if enc.encoded != chunk:
                raise RuntimeError(f"condition chunks out of order: {chunk} after {enc.encoded}")
            t0 = time.perf_counter()
            cond, cond_event, history_event = self._launch_encode(enc, chunk)
            enc.launch_ms[chunk] = round((time.perf_counter() - t0) * 1e3, 2)
            enc.encoded += 1
            enc.last = cond
            # The events of the condition graph and of the last encoder step (whose outputs are the
            # history): the reads wait only for them, after more launches are queued.
            enc.pending.append((chunk, cond, cond_event, list(enc.state.feat_map), history_event))
        # Keep this chunk's and the one before (a chunk started early reads its own again).
        enc.conditions = {c: t for c, t in enc.conditions.items() if c >= chunk - 1}
        enc.conditions[chunk] = cond
        return cond

    @torch.no_grad()
    def resolve_condition(self, session_id: str) -> None:
        """The fixed-point checks of the chunks encoded since the last call, in order, as the
        role workers': a returned history bit-identical to the one given, read back only once
        two consecutive conditions agree. Host readbacks, every rank in lockstep, each decision
        agreed over the ranks."""
        from sglang_neuron.diffusion.models.lingbot_world.roles import _agreed

        enc = self._encodes.get(session_id)
        if enc is None:
            return
        pending, enc.pending = enc.pending, []
        from sglang_neuron.backend import device_io

        for chunk, cond, cond_event, history_dev, history_event in pending:
            if enc.fixed is not None:
                break
            latent = device_io.readback_many((cond,), cond_event)[0][:, 4:]
            fixed = False
            repeated = enc.prev_latent is not None and torch.equal(latent, enc.prev_latent)
            if _agreed(repeated, rank0=False):
                history = device_io.readback_many(tuple(history_dev), history_event)
                same = enc.prev_history is not None and all(
                    torch.equal(a, b) for a, b in zip(enc.prev_history, history, strict=True)
                )
                fixed = _agreed(same, rank0=False)
                enc.prev_history = history
            else:
                enc.prev_history = None
            enc.prev_latent = latent
            if fixed:
                enc.fixed, enc.fixed_chunk = cond, chunk
                if enc.state is not None:
                    enc.state.release()
                enc.state = None
                enc.prev_history = enc.prev_latent = None

    # -- DECODE -------------------------------------------------------------------------

    @torch.no_grad()
    def launch_decode(self, session_id: str, x0: torch.Tensor) -> list[tuple]:
        """Queue the chunk's decode (one graph per latent frame) from the device ``x0``; returns
        each frame's device pixels and its graph's launch event (every rank; rank 0 reads them
        back, :class:`DeferredFrames`)."""
        dec = self._decodes.setdefault(session_id, _DecodeSession())
        if dec.feat_map is None:
            probe = torch.zeros(1, 16, 1, *self._dec_block, dtype=self.vae.dtype).to(self.device)
            dec.feat_map = self.vae._init_feat_cache(probe)
        outs = []
        for i in range(self.frames_per_chunk):
            graph = self._decode_graphs[dec.frames == 0]
            res = self.launch(graph, x0, self._frame_select[i], *dec.feat_map)
            outs.append((res[0], self.last_event))
            dec.feat_map = list(res[1:])
            dec.frames += 1
        return outs

    @staticmethod
    def frames(outs: list[tuple]) -> np.ndarray:
        """Rank 0: the decoded chunk's ``(T, H, W, 3)`` uint8 frames. Each frame is read on the
        side stream with its decode graph's launch event (``device_io.readback_many``), so the read
        waits only for that graph, not for the next chunk's work queued after it."""
        from sglang_neuron.backend import device_io

        host = [device_io.readback_many((pixels,), event)[0] for pixels, event in outs]
        planar = torch.cat(host, dim=1).to(torch.uint8).numpy()
        return np.ascontiguousarray(planar.transpose(1, 2, 3, 0))

    def timings(self, session_id: str, chunk: int) -> dict:
        """The chunk's host-side condition times for its timing row (the device work is queued)."""
        out = {}
        enc = self._encodes.get(session_id)
        if enc is not None:
            if chunk in enc.launch_ms:
                out["condition_launch_ms"] = enc.launch_ms.pop(chunk)
            if enc.fixed_chunk is not None:
                out["condition_fixed_chunk"] = enc.fixed_chunk
        return out

    def has_encode(self, session_id: str) -> bool:
        return session_id in self._encodes

    def release_decode(self, session_id: str) -> None:
        self._decodes.pop(session_id, None)

    def release(self, session_id: str) -> None:
        enc = self._encodes.pop(session_id, None)
        if enc is not None and enc.state is not None:
            enc.state.release()
        self._decodes.pop(session_id, None)

    def shutdown(self) -> None:
        for session_id in list(self._encodes):
            self.release(session_id)


__all__ = ["PROMPT_TOKENS", "StreamingWanComponents"]
