# SPDX-License-Identifier: Apache-2.0
"""SGLang's encode-while-decoding MP4 writer, off CUDA.

``ViduS3RefineDecodeStage`` streams each decoded window to ``CudaVideoEncoder`` (an ffmpeg pipe fed by a writer
thread), so the MP4 is encoded while the VAE decodes the rest and is done when the last window is. That class takes
CUDA frames only: it queues the uint8 conversion on a CUDA stream and stages it through pinned memory. Off CUDA the
stage then saves the video after the decode, on the host (6 s of a 10 s Avatar request at 768 x 1376).

``HostVideoEncoder`` keeps the rest of ``CudaVideoEncoder`` (the ffmpeg command, the audio, the queue, abort and
clean-up) and replaces those two CUDA steps: ``write`` brings each chunk to the host, and the writer thread converts
it to uint8 RGB24 and pipes it, overlapping the device's next window.
"""

from __future__ import annotations

import os

import torch
from sglang.multimodal_gen.runtime.entrypoints import utils as entrypoint_utils

#: CudaVideoEncoder.can_open, .write and ._pipe_frames, and EncodeWhileDecoding._open, at fba287ba.
UPSTREAM_MD5 = {
    "CudaVideoEncoder.can_open": "bbe7e5864d9803084492ba8e468bf742",
    "CudaVideoEncoder.write": "2c33444f7f8d409e47b36bbbcef5a293",
    "CudaVideoEncoder._pipe_frames": "896e71e1c72655009cbdb52240d1616f",
    "EncodeWhileDecoding._open": "3c772696b1b403794a7b64ccfb9a75bd",
}
_OPEN_CALL = "return CudaVideoEncoder.open("


class HostVideoEncoder(entrypoint_utils.CudaVideoEncoder):
    """``CudaVideoEncoder`` for frames on any device, converted on the host."""

    @classmethod
    def can_open(cls, save_file_path, *, device, output_compression=None) -> bool:
        if os.path.splitext(save_file_path)[1].lower() != ".mp4":
            return False
        quality = output_compression / 10 if output_compression is not None else 5
        return 1 <= quality <= 10

    def write(self, frames: torch.Tensor) -> None:
        """Queue [3, t, H, W] frames in [0, 1]; raise once the encoder has failed."""
        if frames.dim() == 3:
            frames = frames.unsqueeze(1)
        if int(frames.shape[0]) != 3 or tuple(frames.shape[2:]) != (self._height, self._width):
            raise ValueError(f"expected [3, t, {self._height}, {self._width}] frames, got {tuple(frames.shape)}")
        num_frames = int(frames.shape[1])
        if frames.device.type == "neuron" and os.environ.get("VIDU_FAST_RGB", "1") != "0":
            # The conversion as a kernel on the device (``nki_rgb``, the same bytes): a quarter of the FP32 frames'
            # bytes cross to the host, at ~2 GB/s the bulk of a window's hand-off (25 ms an Editing window).
            from sglang_neuron.diffusion.models.vidu_s3 import nki_rgb

            rgb = nki_rgb.rgb24_device(frames)  # [t, H, W, 3] uint8, queued on the device
            if os.environ.get("VIDU_ASYNC_COPY", "1") == "1":
                # The copy (which waits for the device) on a copy thread, the frames' order kept by its one worker:
                # this thread goes on queueing the next window's graphs.
                if getattr(self, "_copier", None) is None:
                    from concurrent.futures import ThreadPoolExecutor

                    self._copier = ThreadPoolExecutor(1, thread_name_prefix="vidu-d2h")
                self._put(self._copier.submit(rgb.cpu))
                self._frames_queued += num_frames
                return
            rgb = rgb.cpu()
            for start in range(0, num_frames, self._chunk_frames):
                end = min(start + self._chunk_frames, num_frames)
                self._put(rgb[start:end])
                self._frames_queued += end - start
            return
        frames = frames.cpu()
        for start in range(0, num_frames, self._chunk_frames):
            end = min(start + self._chunk_frames, num_frames)
            self._put(frames[:, start:end])
            self._frames_queued += end - start

    def _pipe_frames(self) -> None:
        try:
            if self._write_audio is not None:
                self._write_audio()
                if self._finished:
                    raise RuntimeError("video encoder aborted before ffmpeg started")
                self._start_ffmpeg()
            stdin = self._process.stdin
            if stdin is None:
                raise RuntimeError("ffmpeg stdin pipe was not created")
            while (chunk := self._queue.get()) is not None:
                # As CudaVideoEncoder.write converts: scale, clamp, truncate to uint8, [t, H, W, 3].
                if not isinstance(chunk, torch.Tensor):  # a copy thread's future (VIDU_ASYNC_COPY)
                    chunk = chunk.result()
                if chunk.dtype == torch.uint8:  # converted on the device (``write``), [t, H, W, 3]
                    rgb = chunk.contiguous()
                else:
                    rgb = (chunk.float() * 255).clamp_(0, 255).to(torch.uint8).permute(1, 2, 3, 0).contiguous()
                del chunk
                entrypoint_utils._write_all(stdin.fileno(), memoryview(rgb.numpy()).cast("B"))
        except BaseException as exc:
            self._error = exc
            while self._queue.get() is not None:
                pass


def _video_encoder(device: torch.device):
    return entrypoint_utils.CudaVideoEncoder if device.type == "cuda" else HostVideoEncoder


def install() -> None:
    """Make ``EncodeWhileDecoding`` open a ``HostVideoEncoder`` for frames that are not on a CUDA device."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages import encode_while_decoding

    from sglang_neuron.sglang_patches import source_guard

    owners = {"CudaVideoEncoder": entrypoint_utils.__name__, "EncodeWhileDecoding": encode_while_decoding.__name__}
    for name, md5 in UPSTREAM_MD5.items():
        module = owners[name.split(".")[0]]
        source_guard.check(source_guard.resolve(module, name), md5, f"{module}.{name}", __name__)
    encode_while_decoding._neuron_video_encoder = _video_encoder
    cls = encode_while_decoding.EncodeWhileDecoding
    cls._open = source_guard.with_substitutions(
        cls._open, [(_OPEN_CALL, "return _neuron_video_encoder(frames.device).open(")])
