# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL-MoE's vision tower as a graph of its own, and the per-chunk inputs the prefill graph splices its rows from.

The tower is MiniMax-H3's Neuron Qwen3-VL tower (diffusion/models/minimax_h3/encoders.NeuronQwen3VLVisionModel): the
attention heads, the MLP and the patch mergers sharded over the attention TP group, an all-reduce after each, NKI flash
attention over the image as one segment. Its output is ``[rows, out_hidden * 4]`` per image: each merged 2x2 patch
block's embedding, then its three deepstack features, the layout SGLang's Qwen3-VL splits (models/qwen3_vl.py).

One compiled graph serves one image grid, so the server serves one size, ``VISION_GRID`` (t, h, w in 16-pixel patches;
default 1 x 30 x 52, an 832x480 image, 390 image tokens). The graph's output carries one zero row after the image's
rows: a text token's index points at it, so the prefill graph splices nothing and adds no deepstack at text rows.

Video input (QWEN3_VL_VIDEO=1): one more graph of the same tower for one video grid, the clip lbw-web sends (12 frames,
16 fps, 352x208; sglang_patches/qwen3_vl_video.py). Its patches attend within their temporal group only (HF's
cu_seqlens: h*w patches per group, t groups), and its rows are the groups' rows in order. Both graphs emit the same
row count (the larger of the two grids', zero rows after a grid's own), so the prefill graph takes either."""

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
# QWEN3_VL_VISION_SP=1: the tower sequence-parallel over the group instead of tensor-parallel: every rank holds the
# full weights and runs its own block of patch rows (a multiple of the 2x2 merge); each layer all-gathers K and V
# (one collective a layer instead of two all-reduces), the attention runs in torch (fp32 softmax), and the merged rows
# are all-gathered once at the end. The host uploads only the rank's rows.
SP_ENV = "QWEN3_VL_VISION_SP"
# QWEN3_VL_VISION_EARLY=1: each rank runs a new request's image through the tower as the scheduler takes the request in
# (right after process_input_requests), not when its prefill launches: the tower runs on the device while the host
# schedules and builds the prefill. Every rank takes the same requests at the same point of its loop, so the ranks
# still run the same programs in the same order. The rows stay cached for the prefill (EARLY_CACHE_ENTRIES images).
EARLY_ENV = "QWEN3_VL_VISION_EARLY"
EARLY_CACHE_ENTRIES = 32
# QWEN3_VL_VIDEO=1: serve video input too (one more tower graph, VIDEO_GRID_ENV; the prefill graph's row count becomes
# the larger of the image and video grids')
VIDEO_ENV = "QWEN3_VL_VIDEO"
# t,h,w of the one video grid served, in patches; default derived from the checkpoint's video processor (video_grid)
VIDEO_GRID_ENV = "QWEN3_VL_VIDEO_GRID"
# the one video input served: what lbw-web's /api/describe sends (an H.264 mp4 of its newest 12 frames at 16 fps,
# downscaled to 352 px wide)
VIDEO_FRAMES = 12
VIDEO_FPS = 16.0
VIDEO_SIZE = (352, 208)  # width, height
# QWEN3_VL_VIDEO_DIGEST=1: the tokenizer logs the sha256 of each video request's fp32 patches (the gate compares them
# with the CPU reference's; sglang_patches/qwen3_vl_video.py)
VIDEO_DIGEST_ENV = "QWEN3_VL_VIDEO_DIGEST"
# QWEN3_VL_VIDEO_DUMP=<path>: rank 0 saves the first video's tower rows and patches there (a debug check)
DUMP_ENV = "QWEN3_VL_VIDEO_DUMP"
# the image processor's normalization (Qwen3-VL's preprocessor_config: image_mean = image_std = 0.5 per channel), for
# uint8 features (sglang_patches/qwen3_vl_image_size.py, QWEN3_VL_PIXELS_U8)
U8_NORM = (0.5, 0.5)


def served_grid() -> tuple:
    raw = os.environ.get(GRID_ENV)
    if not raw:
        return DEFAULT_GRID
    grid = tuple(int(x) for x in raw.replace("x", ",").split(","))
    if len(grid) != 3:
        raise ValueError(f"{GRID_ENV}={raw!r}: give t,h,w in patches, e.g. 1,30,52")
    return grid


def video_enabled() -> bool:
    return os.environ.get(VIDEO_ENV, "0") == "1"


def video_grid(model_dir=None) -> tuple:
    """t, h, w in patches of the served video (VIDEO_FRAMES frames of VIDEO_SIZE): QWEN3_VL_VIDEO_GRID, else what the
    checkpoint's HF video processor gives it (its smart_resize to multiples of patch x merge within its pixel bounds,
    t = frames / temporal patch)."""
    raw = os.environ.get(VIDEO_GRID_ENV)
    if raw:
        grid = tuple(int(x) for x in raw.replace("x", ",").split(","))
        if len(grid) != 3:
            raise ValueError(f"{VIDEO_GRID_ENV}={raw!r}: give t,h,w in patches, e.g. 6,12,22")
        return grid
    import json
    import math

    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor, smart_resize

    cfg = {}
    path = os.path.join(model_dir or "", "video_preprocessor_config.json")
    if model_dir and os.path.isfile(path):
        with open(path) as f:
            cfg = json.load(f)
    size = cfg.get("size") or Qwen3VLVideoProcessor.size
    patch = int(cfg.get("patch_size", Qwen3VLVideoProcessor.patch_size))
    merge = int(cfg.get("merge_size", Qwen3VLVideoProcessor.merge_size))
    tps = int(cfg.get("temporal_patch_size", Qwen3VLVideoProcessor.temporal_patch_size))
    w, h = VIDEO_SIZE
    rh, rw = smart_resize(num_frames=VIDEO_FRAMES, height=h, width=w, temporal_factor=tps, factor=patch * merge,
                          min_pixels=size["shortest_edge"], max_pixels=size["longest_edge"])
    grid = (math.ceil(VIDEO_FRAMES / tps), rh // patch, rw // patch)
    logger.info("Qwen3-VL video: %d frames of %dx%d -> the processor's %dx%d (multiples of %d), grid %s (t, h, w "
                "patches; pixel bounds %s)", VIDEO_FRAMES, w, h, rw, rh, patch * merge, grid, size)
    return grid


def modality_name(item) -> str:
    modality = getattr(item, "modality", None)
    return str(getattr(modality, "name", modality or "")).upper()


class VisionEncoder:
    """The tower on this rank's device, compiled for ``served_grid()``. ``rows_for(item)`` returns the image's
    ``[rows + 1, out_hidden * 4]`` device tensor (the last row zeros), cached by the item's hash. With video on
    (QWEN3_VL_VIDEO=1), ``self.video`` is a second encoder over the same weights for the video grid; ``rows`` is then
    the larger grid's row count, both graphs' output rows."""

    def __init__(self, hf_config, tp_group, dtype=torch.bfloat16, grid=None, video=False, shared=None):
        from sglang_neuron.diffusion.models.minimax_h3.encoders import NeuronQwen3VLVisionModel

        self.hf_config = hf_config
        self.vision_config = vc = hf_config.vision_config
        self.is_video = video
        self.grid = tuple(grid) if grid is not None else served_grid()
        t, h, w = self.grid
        merge = vc.spatial_merge_size
        if h % merge or w % merge:
            raise ValueError(f"{VIDEO_GRID_ENV if video else GRID_ENV}: the grid {self.grid} does not merge by {merge}")
        if not video and t != 1:
            raise ValueError(f"{GRID_ENV}: an image grid has t = 1, not {t}")
        self.patches = t * h * w
        # the grid's own rows (merged 2x2 blocks), and the graph's output rows before its zero row (``rows``: the
        # larger of the image and video grids' when video is on)
        self.grid_rows = self.patches // merge ** 2
        self.rows = self.grid_rows
        # attention segments: HF's cu_seqlens repeat h*w per temporal group, so a video's patches attend within
        # their own group (an image is one segment)
        self.segments = t if video else 1
        self.width = vc.out_hidden_size * (1 + len(vc.deepstack_visual_indexes))
        self.patch_width = vc.in_channels * vc.temporal_patch_size * vc.patch_size ** 2
        self.dtype = dtype
        self.tp_group = tp_group
        self.sp = os.environ.get(SP_ENV, "0") == "1"
        self.sp_rank, self.sp_size, self.sp_rows = 0, 1, self.patches
        if self.sp:
            import torch.distributed as dist

            ranks = dist.get_process_group_ranks(tp_group)
            self.sp_size, self.sp_rank = len(ranks), dist.get_rank(tp_group)
            step = merge ** 2
            # the rank's rows: the patches split into equal blocks of whole 2x2 merges, the last block padded
            self.sp_rows = -(-self.patches // (self.sp_size * step)) * step
            if shared is None:
                # every rank creates every one-rank group, in the same order; the tower's layers take this rank's own
                mine = None
                for r in ranks:
                    pg = dist.new_group(ranks=[r])
                    if r == dist.get_rank():
                        mine = pg
                tp_group = mine
        if shared is not None:
            # the video graph: the image encoder's tower module (its weights, its groups)
            self.module_group, self.module = shared.module_group, shared.module
        else:
            self.module_group = tp_group
            self.module = NeuronQwen3VLVisionModel(vc, dtype=dtype, tp_group=tp_group)
        self.video = None
        if shared is None and video_enabled():
            self.video = VisionEncoder(hf_config, self.tp_group, dtype, grid=video_grid(hf_config._name_or_path),
                                       video=True, shared=self)
            self.rows = self.video.rows = max(self.grid_rows, self.video.grid_rows)
            logger.info("Qwen3-VL vision: video on (%s=1), video grid %s (%d patches, %d tokens in %d groups of %d), "
                        "image grid %s (%d tokens); both tower graphs emit %d rows", VIDEO_ENV, self.video.grid,
                        self.video.patches, self.video.grid_rows, self.video.segments,
                        self.video.grid_rows // self.video.segments, self.grid, self.grid_rows, self.rows)
        self.compiled = None
        self.device = None
        self._host_inputs = None
        self._zeros = None
        self._cache = OrderedDict()

    def load(self, checkpoint_path: str, device) -> int:
        from sglang_neuron.diffusion.models.minimax_h3.encoders import load_checkpoint

        n = load_checkpoint(self.module, checkpoint_path, prefix="model.visual.", tp_group=self.module_group)
        self.module.to(device)
        self.device = device
        if self.video is not None:
            self.video.device = device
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
            inputs = [idx, wts.to(self.dtype), cos.float(), sin.float()]
            if self.sp:
                # this rank's rows; the padded rows read table row 0 at weight 0 and an identity rotary
                lo, n = self.sp_rank * self.sp_rows, self.sp_rows
                idx, wts = self._rows(idx, lo, n, dim=1), self._rows(inputs[1], lo, n, dim=1)
                cos = self._rows(inputs[2], lo, n, dim=0, fill=1.0)
                sin = self._rows(inputs[3], lo, n, dim=0)
                inputs = [idx, wts, cos, sin]
                if self.segments > 1:
                    # each query row's and each key's temporal group (the padded query rows read the last group's
                    # keys, so their softmax has terms; their rows are dropped)
                    seg = self.patches // self.segments
                    q_seg = (torch.arange(lo, lo + n) // seg).clamp(max=self.segments - 1).to(torch.int32)
                    k_seg = (torch.arange(self.patches) // seg).to(torch.int32)
                    inputs += [q_seg, k_seg]
            self._host_inputs = [x.to(self.device) for x in inputs]
        return self._host_inputs

    @staticmethod
    def _rows(x, lo, n, dim, fill=0.0):
        """Rows ``lo:lo + n`` of ``x`` along ``dim``, padded with ``fill`` past its end."""
        part = x.narrow(dim, lo, max(0, min(n, x.shape[dim] - lo)))
        if part.shape[dim] == n:
            return part.contiguous()
        shape = list(x.shape)
        shape[dim] = n - part.shape[dim]
        return torch.cat([part, torch.full(shape, fill, dtype=x.dtype)], dim=dim)

    def _sp_attention(self, attn, x, cos, sin, seg=None):
        import torch.distributed._functional_collectives as funcol
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

        rows, heads, dim = x.shape[0], attn.num_heads, attn.head_dim
        qkv = torch.matmul(x, attn.qkv.weight) + attn.qkv.bias
        q, k, v = qkv.view(rows, 3, heads, dim).unbind(1)
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        kv = torch.cat([k.to(x.dtype), v], dim=-1).reshape(rows, heads * 2 * dim).contiguous()
        kv = funcol.all_gather_tensor(kv, 0, self.tp_group)[:self.patches].view(self.patches, heads, 2 * dim)
        k, v = kv[..., :dim], kv[..., dim:]
        scores = torch.einsum("shd,nhd->hsn", q.to(x.dtype), k).float() * attn.scale
        if seg is not None:
            # a video: each patch attends to its own temporal group's patches only
            same = seg[0].unsqueeze(1) == seg[1].unsqueeze(0)
            scores = scores.masked_fill(~same.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(x.dtype)
        out = torch.einsum("hsn,nhd->shd", probs, v).reshape(rows, heads * dim)
        return torch.matmul(out, attn.proj.weight) + attn.proj.bias

    def _sp_forward(self, pixel_values, pos_indices, pos_weights, cos, sin, seg=None):
        import torch.distributed._functional_collectives as funcol

        m = self.module
        hidden = m.patch_embed(pixel_values)
        pos = (m.pos_embed(pos_indices.long()) * pos_weights[..., None]).sum(0)
        hidden = hidden + pos.to(hidden.dtype)
        features = []
        for layer_idx, block in enumerate(m.blocks):
            hidden = hidden + self._sp_attention(block.attn, block.norm1(hidden), cos, sin, seg)
            hidden = hidden + block.mlp(block.norm2(hidden))
            if layer_idx in m.deepstack_visual_indexes:
                features.append(m.deepstack_merger_list[m.deepstack_visual_indexes.index(layer_idx)](hidden))
        local = torch.cat([m.merger(hidden)] + features, dim=-1).contiguous()
        return funcol.all_gather_tensor(local, 0, self.tp_group)[:self.grid_rows]

    def _segment_attention(self, attn, x, cos, sin):
        """NeuronQwen3VLVisionAttention's forward with each temporal group its own attention segment: the groups are
        contiguous and equal (h*w patches), so they fold into the flash attention's batch next to the heads."""
        import torch.distributed as dist
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

        import sglang_neuron.diffusion.vn.functional as NF
        from sglang_neuron.diffusion.vn.functional.attention.attention_cte import flash_attention
        from sglang_neuron.diffusion.vn.functional.attention.o_proj import o_proj

        S, t = x.shape[0], self.segments
        heads, dim = attn.num_heads, attn.head_dim
        qkv = NF.qkv_proj(hidden=x.unsqueeze(0), qkv_weights=attn.qkv.weight, bias=attn.qkv.bias.unsqueeze(0)).squeeze(0)
        q, k, v = qkv.view(S, 3, heads, dim).unbind(1)
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q, k, v = (y.transpose(0, 1).reshape(heads * t, S // t, dim) for y in (q, k, v))
        out = flash_attention(q, k, v, scale=attn.scale, causal_mask=False, tp_q=True, tp_k=True)
        out = out.reshape(heads, S, dim)
        output = o_proj(out.transpose(1, 2).unsqueeze(0), attn.proj.weight).squeeze(0)
        if attn.tp_size > 1:
            dist.all_reduce(output, group=attn.tp_group)
        return output + attn.proj.bias

    def _segment_forward(self, pixel_values, pos_indices, pos_weights, cos, sin):
        """NeuronQwen3VLVisionModel's forward over a video's temporal groups (``_segment_attention``)."""
        m = self.module
        hidden = m.patch_embed(pixel_values)
        pos = (m.pos_embed(pos_indices.long()) * pos_weights[..., None]).sum(0)
        hidden = hidden + pos.to(hidden.dtype)
        features = []
        for layer_idx, block in enumerate(m.blocks):
            hidden = hidden + self._segment_attention(block.attn, block.norm1(hidden), cos, sin)
            hidden = hidden + block.mlp(block.norm2(hidden))
            if layer_idx in m.deepstack_visual_indexes:
                features.append(m.deepstack_merger_list[m.deepstack_visual_indexes.index(layer_idx)](hidden))
        return torch.cat([m.merger(hidden)] + features, dim=-1)

    def _forward(self, pixel_values, pos_indices, pos_weights, cos, sin, *seg):
        if self.sp:
            out = self._sp_forward(pixel_values, pos_indices, pos_weights, cos, sin, tuple(seg) if seg else None)
        elif self.segments > 1:
            out = self._segment_forward(pixel_values, pos_indices, pos_weights, cos, sin)
        else:
            out = self.module(pixel_values, pos_indices, pos_weights, cos, sin)[0]
        # the row a text token's index reads: zeros, so the splice keeps its text embedding and adds no deepstack;
        # rows past the grid's own (the other grid is larger) are zeros too, and no index reads them
        return torch.cat([out, out.new_zeros(self.rows + 1 - out.shape[0], out.shape[-1])], dim=0)

    def compile(self, compiler_args) -> None:
        """Compile and run the tower once on a zero image, under the prefill family's compiler arguments."""
        from sglang_neuron.backend import stack
        from sglang_neuron.model_executor import program_fence
        from sglang_neuron.model_executor.graph_runner import _NO_EAGER_FALLBACK

        if self.video is not None:
            self.video.compile(compiler_args)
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
        logger.info("Qwen3-VL %s tower compiled and warmed in %.1fs: grid %s, output %s",
                    "video" if self.is_video else "vision", time.time() - t0, self.grid, tuple(out.shape))

    def _u8_rows(self, pixels: torch.Tensor) -> torch.Tensor:
        """The tower's input rows of uint8 patches ``[patches, C, P, P]`` (QWEN3_VL_PIXELS_U8): this rank's rows only
        under QWEN3_VL_VISION_SP, rescaled and normalized as the HF processor does, bit for bit in fp32 ((x - 255 *
        mean) / (255 * std), x in 0..255; mean = std = 0.5 for Qwen3-VL), each frame repeated over the temporal patch,
        then cast to the tower's dtype. Padded rows are zeros, as the fp32 path's."""
        vc = self.vision_config
        lo, n = (self.sp_rank * self.sp_rows, self.sp_rows) if self.sp else (0, self.patches)
        part = pixels[lo:lo + n]
        mean, std = U8_NORM
        x = (part.to(torch.float32) - 255.0 * mean) / (255.0 * std)
        x = x.unsqueeze(2).expand(-1, -1, vc.temporal_patch_size, -1, -1).reshape(part.shape[0], -1).to(self.dtype)
        if x.shape[0] < n:
            x = torch.cat([x, x.new_zeros(n - x.shape[0], x.shape[1])], dim=0)
        return x

    def run(self, pixel_values: torch.Tensor) -> torch.Tensor:
        vc = self.vision_config
        if not self.is_video and pixel_values.dtype == torch.uint8 and tuple(pixel_values.shape) == (
                self.patches, vc.in_channels, vc.patch_size, vc.patch_size):
            return self._run(pixel_values, u8=True)
        if tuple(pixel_values.shape) != (self.patches, self.patch_width):
            raise ValueError(f"pixel_values {tuple(pixel_values.shape)}: the {'video' if self.is_video else 'vision'} "
                             f"graph takes {(self.patches, self.patch_width)} patches (grid {self.grid})")
        return self._run(pixel_values, u8=False)

    def _run(self, pixel_values: torch.Tensor, u8: bool) -> torch.Tensor:
        import time

        self._calls = getattr(self, "_calls", 0) + 1
        prof = None
        if os.environ.get(PROFILE_ENV, "0") == "1" and 4 <= self._calls <= 6:
            import cProfile

            prof = cProfile.Profile()
            prof.enable()
        t0 = time.perf_counter()
        if u8:
            pv = self._u8_rows(pixel_values)
        else:
            pv = pixel_values.to("cpu", self.dtype)
            if self.sp:
                pv = self._rows(pv, self.sp_rank * self.sp_rows, self.sp_rows, dim=0)
        pv = pv.to(self.device)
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
            logger.info("[neuron] Qwen3-VL %s tower: %.2f ms (upload + graph)", "video" if self.is_video else "vision",
                        (time.perf_counter() - t0) * 1e3)
        return out

    def run_waiting(self, scheduler) -> None:
        """Run the tower for the images of the scheduler's waiting requests not run yet (QWEN3_VL_VISION_EARLY)."""
        for req in getattr(scheduler, "waiting_queue", None) or ():
            mm = getattr(req, "multimodal_inputs", None)
            if mm is None or getattr(req, "_neuron_vision_early", False):
                continue
            req._neuron_vision_early = True
            for item in vision_items(mm):
                if getattr(item, "feature", None) is not None and getattr(item, "hash", None) is not None:
                    self.rows_for(item)

    def install_early(self) -> None:
        """Hook the scheduler's request intake (QWEN3_VL_VISION_EARLY=1) so this encoder runs new images there."""
        from sglang.srt.managers.scheduler import Scheduler

        global CACHE_ENTRIES
        CACHE_ENTRIES = max(CACHE_ENTRIES, EARLY_CACHE_ENTRIES)
        original = Scheduler.process_input_requests
        if getattr(original, "_neuron_vision_early", False):
            return
        encoder = self

        def process_input_requests(scheduler, *args, **kwargs):
            out = original(scheduler, *args, **kwargs)
            encoder.run_waiting(scheduler)
            return out

        process_input_requests._neuron_vision_early = True
        Scheduler.process_input_requests = process_input_requests
        logger.info("Qwen3-VL vision tower: new images run at request intake (%s=1)", EARLY_ENV)

    def item_encoder(self, item) -> "VisionEncoder":
        """The encoder of an item's modality (an image's: this one; a video's: ``self.video``)."""
        if modality_name(item) != "VIDEO":
            return self
        if self.video is None:
            raise ValueError(f"video input is off on this server: launch with {VIDEO_ENV}=1")
        return self.video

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
        enc = self.item_encoder(item)
        name = "video_grid_thw" if enc.is_video else "image_grid_thw"
        thw = (getattr(item, "model_specific_data", None) or {}).get(name)
        grid = None if thw is None else tuple(int(x) for x in torch.as_tensor(thw).reshape(-1).tolist())
        if grid != enc.grid:
            if enc.is_video:
                raise ValueError(f"a video of grid {grid} (t, h, w patches): this server's video graph serves "
                                 f"{enc.grid} only ({VIDEO_FRAMES} frames of {VIDEO_SIZE[0]}x{VIDEO_SIZE[1]})")
            raise ValueError(f"an image of grid {grid} (t, h, w patches): this server's vision graph serves "
                             f"{self.grid} only ({GRID_ENV}); resize images to {self.grid[2] * 16}x{self.grid[1] * 16}")
        # the serve profile window over vision tower runs (SGLANG_NEURON_PROFILE_SERVE_PHASE=vision; the runtime sets it)
        capture = getattr(self, "serving_capture", None)
        if capture is not None:
            capture.before()
        out = enc.run(item.feature)
        if capture is not None:
            capture.after(out)
        dump = os.environ.get(DUMP_ENV, "")
        if dump and enc.is_video and not getattr(self, "_dumped", False):
            import torch.distributed as dist

            self._dumped = True
            if not dist.is_initialized() or dist.get_rank() == 0:
                # the tower's rows of the first video (its merged rows, then the three deepstack features), on the
                # host: a CPU check against HF's tower on the same patches (qwen3-vl scripts/video_tower_check.py)
                torch.save({"rows": out[:enc.grid_rows].cpu(), "grid": enc.grid,
                            "feature": item.feature.to(torch.float32).cpu()}, dump)
                logger.info("[neuron] Qwen3-VL video tower rows saved to %s", dump)
        if key is not None:
            self._cache[key] = out
            while len(self._cache) > CACHE_ENTRIES:
                self._cache.popitem(last=False)
        return out


def vision_items(mm_input) -> list:
    """A request's image and video items (anything else is refused)."""
    if mm_input is None:
        return []
    items = [item for item in getattr(mm_input, "mm_items", None) or [] if item.feature is not None or
             getattr(item, "precomputed_embeddings", None) is not None]
    for item in items:
        modality = modality_name(item)
        if modality not in ("IMAGE", "VIDEO"):
            raise ValueError(f"Qwen3-VL-MoE on Neuron serves image and video input only, not {modality}")
    return items


def chunk_vision_inputs(encoder: VisionEncoder, mm_input, positions: torch.Tensor):
    """``(rows, index)`` for one prefill chunk: the item's tower output and, per chunk token at absolute prompt
    position ``positions[j]``, its row or the zero row ``encoder.rows``. An image is one token run; a video is one run
    per temporal group (SGLang's Qwen3-VL prompt puts a timestamp and the vision start/end tokens between them), run k
    taking the tower rows of group k."""
    items = vision_items(mm_input)
    index = torch.full((positions.shape[0],), encoder.rows, dtype=torch.int32)
    if not items:
        return encoder.zeros(), index
    hit = []
    for item in items:
        enc = encoder.item_encoder(item)
        offsets = [tuple(int(x) for x in run) for run in item.offsets or []]
        if len(offsets) != enc.segments:
            kind = "a video" if enc.is_video else "an image"
            raise ValueError(f"{kind} item with {len(offsets)} token runs; {enc.segments} served (grid {enc.grid})")
        per_run = enc.grid_rows // enc.segments
        mask = torch.zeros(positions.shape[0], dtype=torch.bool)
        local = torch.zeros(positions.shape[0], dtype=torch.int32)
        for k, (start, end) in enumerate(offsets):
            if end - start + 1 != per_run:
                raise ValueError(f"a token run of {end - start + 1} tokens; the "
                                 f"{'video' if enc.is_video else 'vision'} graph emits {per_run} per run")
            inside = (positions >= start) & (positions <= end)
            if bool(inside.any()):
                mask |= inside
                local[inside] = (positions[inside] - start + k * per_run).to(torch.int32)
        if bool(mask.any()):
            hit.append((item, mask, local))
    if not hit:
        return encoder.zeros(), index
    if len(hit) > 1:
        raise ValueError("a prefill chunk spans two images or videos; the prefill graph splices one per chunk (lower "
                         "--chunked-prefill-size or send one per request)")
    item, mask, local = hit[0]
    index[mask] = local[mask]
    return encoder.rows_for(item), index
