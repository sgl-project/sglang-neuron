# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL-MoE's vision tower as a graph of its own, and the per-chunk inputs the prefill graph splices its rows from.

The tower is MiniMax-H3's Neuron Qwen3-VL tower (diffusion/models/minimax_h3/encoders.NeuronQwen3VLVisionModel): the
attention heads, the MLP and the patch mergers sharded over the attention TP group, an all-reduce after each, NKI flash
attention over the image as one segment. Its output is ``[rows, out_hidden * 4]`` per image: each merged 2x2 patch
block's embedding, then its three deepstack features, the layout SGLang's Qwen3-VL splits (models/qwen3_vl.py).

One compiled graph serves one image grid, so the server serves one size, ``VISION_GRID`` (t, h, w in 16-pixel patches;
default 1 x 30 x 52, an 832x480 image, 390 image tokens). The graph's output carries one zero row after the image's
rows: a text token's index points at it, so the prefill graph splices nothing and adds no deepstack at text rows."""

import logging
import os
from collections import OrderedDict

import torch

logger = logging.getLogger(__name__)

# t, h, w of the one image grid served, in patches (the image processor's image_grid_thw)
GRID_ENV = "QWEN3_VL_VISION_GRID"
DEFAULT_GRID = (1, 30, 52)
# images whose tower output stays on the device for the next chunks of their prompt (a prompt's image can span chunks)
CACHE_ENTRIES = 8
# QWEN3_VL_VISION_TIMING=1: wait for each tower call and log its time (a device sync before the prefill)
TIMING_ENV = "QWEN3_VL_VISION_TIMING"
# QWEN3_VL_VISION_PROFILE=1: cProfile the host side of tower calls 4 to 6 (no device sync added)
PROFILE_ENV = "QWEN3_VL_VISION_PROFILE"


def served_grid() -> tuple:
    raw = os.environ.get(GRID_ENV)
    if not raw:
        return DEFAULT_GRID
    grid = tuple(int(x) for x in raw.replace("x", ",").split(","))
    if len(grid) != 3:
        raise ValueError(f"{GRID_ENV}={raw!r}: give t,h,w in patches, e.g. 1,30,52")
    return grid


class VisionEncoder:
    """The tower on this rank's device, compiled for ``served_grid()``. ``rows_for(item)`` returns the image's
    ``[rows + 1, out_hidden * 4]`` device tensor (the last row zeros), cached by the item's hash."""

    def __init__(self, hf_config, tp_group, dtype=torch.bfloat16):
        from sglang_neuron.diffusion.models.minimax_h3.encoders import NeuronQwen3VLVisionModel

        self.vision_config = vc = hf_config.vision_config
        self.grid = served_grid()
        t, h, w = self.grid
        merge = vc.spatial_merge_size
        if h % merge or w % merge:
            raise ValueError(f"{GRID_ENV}: the grid {self.grid} does not merge by {merge}")
        self.patches = t * h * w
        self.rows = self.patches // merge ** 2
        self.width = vc.out_hidden_size * (1 + len(vc.deepstack_visual_indexes))
        self.patch_width = vc.in_channels * vc.temporal_patch_size * vc.patch_size ** 2
        self.dtype = dtype
        self.tp_group = tp_group
        self.module = NeuronQwen3VLVisionModel(vc, dtype=dtype, tp_group=tp_group)
        self.compiled = None
        self.device = None
        self._host_inputs = None
        self._zeros = None
        self._cache = OrderedDict()

    def load(self, checkpoint_path: str, device) -> int:
        from sglang_neuron.diffusion.models.minimax_h3.encoders import load_checkpoint

        n = load_checkpoint(self.module, checkpoint_path, prefix="model.visual.", tp_group=self.tp_group)
        self.module.to(device)
        self.device = device
        logger.info("Qwen3-VL vision tower: %d tensors loaded onto %s, grid %s (%d patches, %d image tokens)", n,
                    device, self.grid, self.patches, self.rows)
        return n

    def _inputs(self):
        """The grid's host-side tower inputs (bilinear position taps, 2-D rotary), on the device once."""
        if self._host_inputs is None:
            from sglang_neuron.diffusion.vn.model.qwen3_vl.utils.vision_preprocessing import (
                compute_position_indices_and_weights,
                compute_rotary_pos_emb,
            )

            vc, grid = self.vision_config, torch.tensor([self.grid])
            merge = vc.spatial_merge_size
            idx, wts = compute_position_indices_and_weights(grid, int(vc.num_position_embeddings ** 0.5), merge)
            cos, sin = compute_rotary_pos_emb(grid, vc.hidden_size // vc.num_heads, merge)
            # the taps' weights in the table's dtype, as HF's fast_pos_embed_interpolate; the rotary in fp32, which
            # apply_rotary_pos_emb_vision computes in
            self._host_inputs = [x.to(self.device) for x in (idx, wts.to(self.dtype), cos.float(), sin.float())]
        return self._host_inputs

    def _forward(self, pixel_values, pos_indices, pos_weights, cos, sin):
        out = self.module(pixel_values, pos_indices, pos_weights, cos, sin)[0]
        # the row a text token's index reads: zeros, so the splice keeps its text embedding and adds no deepstack
        return torch.cat([out, out.new_zeros(1, out.shape[-1])], dim=0)

    def compile(self, compiler_args) -> None:
        """Compile and run the tower once on a zero image, under the prefill family's compiler arguments."""
        from sglang_neuron.backend import stack
        from sglang_neuron.model_executor import program_fence
        from sglang_neuron.model_executor.graph_runner import _NO_EAGER_FALLBACK

        if self.compiled is not None:
            return
        compiled = torch.compile(self._forward, backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                                 options=dict(_NO_EAGER_FALLBACK))
        # a program of its own beside the prefill and decode graphs: the ranks meet before it like before them
        self.compiled = program_fence.wrap_compiled(compiled, programs=2)
        import time

        t0 = time.time()
        with stack.compile_scope(compiler_args):
            out = self.run(torch.zeros(self.patches, self.patch_width))
            out.cpu()
        logger.info("Qwen3-VL vision tower compiled and warmed in %.1fs: output %s", time.time() - t0,
                    tuple(out.shape))

    def run(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if tuple(pixel_values.shape) != (self.patches, self.patch_width):
            raise ValueError(f"pixel_values {tuple(pixel_values.shape)}: the vision graph takes one image of "
                             f"{(self.patches, self.patch_width)} patches")
        import time

        self._calls = getattr(self, "_calls", 0) + 1
        prof = None
        if os.environ.get(PROFILE_ENV, "0") == "1" and 4 <= self._calls <= 6:
            import cProfile

            prof = cProfile.Profile()
            prof.enable()
        t0 = time.perf_counter()
        pv = pixel_values.to("cpu", self.dtype).to(self.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            out = self.compiled(pv, *self._inputs())
        if prof is not None:
            import io
            import pstats

            prof.disable()
            buf = io.StringIO()
            pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(30)
            logger.info("[neuron] Qwen3-VL vision call %d host: upload %.2f ms, graph call %.2f ms\n%s", self._calls,
                        (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3, buf.getvalue())
        if os.environ.get(TIMING_ENV, "0") == "1":
            # waits for the tower on the device: the time from the pixels on the host to the rows on the device
            out[-1, :1].cpu()
            logger.info("[neuron] Qwen3-VL vision tower: %.2f ms (upload + graph)", (time.perf_counter() - t0) * 1e3)
        return out

    def zeros(self) -> torch.Tensor:
        """A text-only prefill's rows: every index points at a zero row."""
        if self._zeros is None:
            self._zeros = torch.zeros(self.rows + 1, self.width, dtype=self.dtype, device=self.device)
        return self._zeros

    def rows_for(self, item) -> torch.Tensor:
        key = getattr(item, "hash", None)
        if key is not None and key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        thw = getattr(item, "image_grid_thw", None)
        if thw is None:
            thw = (getattr(item, "model_specific_data", None) or {}).get("image_grid_thw")
        grid = tuple(int(x) for x in torch.as_tensor(thw).reshape(-1).tolist())
        if grid != self.grid:
            raise ValueError(f"an image of grid {grid} (t, h, w patches): this server's vision graph serves "
                             f"{self.grid} only ({GRID_ENV}); resize images to {self.grid[2] * 16}x{self.grid[1] * 16}")
        # the serve profile window over vision tower runs (SGLANG_NEURON_PROFILE_SERVE_PHASE=vision; the runtime sets it)
        capture = getattr(self, "serving_capture", None)
        if capture is not None:
            capture.before()
        out = self.run(item.feature)
        if capture is not None:
            capture.after(out)
        if key is not None:
            self._cache[key] = out
            while len(self._cache) > CACHE_ENTRIES:
                self._cache.popitem(last=False)
        return out


def image_items(mm_input) -> list:
    if mm_input is None:
        return []
    items = [item for item in getattr(mm_input, "mm_items", None) or [] if item.feature is not None or
             getattr(item, "precomputed_embeddings", None) is not None]
    for item in items:
        modality = getattr(getattr(item, "modality", None), "name", str(getattr(item, "modality", "")))
        if modality.upper() != "IMAGE":
            raise ValueError(f"Qwen3-VL-MoE on Neuron serves image input only, not {modality}")
    return items


def chunk_vision_inputs(encoder: VisionEncoder, mm_input, positions: torch.Tensor):
    """``(rows, index)`` for one prefill chunk: the image's tower output and, per chunk token at absolute prompt
    position ``positions[j]``, its row (the image token's place in the image) or the zero row ``encoder.rows``."""
    items = image_items(mm_input)
    index = torch.full((positions.shape[0],), encoder.rows, dtype=torch.int32)
    if not items:
        return encoder.zeros(), index
    hit = []
    for item in items:
        offsets = list(item.offsets or [])
        if len(offsets) != 1:
            raise ValueError(f"an image item with {len(offsets)} token runs; one run per image is served")
        start, end = (int(x) for x in offsets[0])
        if end - start + 1 != encoder.rows:
            raise ValueError(f"an image of {end - start + 1} tokens; the vision graph emits {encoder.rows}")
        inside = (positions >= start) & (positions <= end)
        if bool(inside.any()):
            hit.append((item, start, inside))
    if not hit:
        return encoder.zeros(), index
    if len(hit) > 1:
        raise ValueError("a prefill chunk spans two images; the prefill graph splices one image per chunk (lower "
                         "--chunked-prefill-size or send one image per request)")
    item, start, inside = hit[0]
    index[inside] = (positions[inside] - start).to(torch.int32)
    return encoder.rows_for(item), index
