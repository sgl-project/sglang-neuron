# SPDX-License-Identifier: Apache-2.0
"""Muse-Glimmer's vision path as graphs of their own: the transformers vision tower, adapter, projection and the
weight-less perception norm (HF MuseGlimmerModel.get_image_features), one compiled graph per served grid
(media.served_grids: the image shapes and the 8-frame video), and the per-chunk inputs the prefill graph splices.

The graph form is the one validated on Neuron with fullgraph=True (Muse-Glimmer-30B muse_compile.py, and the vLLM
Neuron port's vision_encoder_bf16.py): the grid bookkeeping (cu_seqlens, window index, position ids, interpolation
taps, pixel-shuffle index) is computed once per grid on the host and handed to the tower, which pops it from its
kwargs, and the per-window attention runs as one SDPA under a block-diagonal mask.

Every rank runs the whole tower (no collectives), as the vLLM port does. A graph's output is ``[R + 1, hidden]``: the
item's embeddings, zero rows up to R (the most tokens of any served grid), and one zero row more, the row a text
token's index points at, so the prefill graph splices nothing there."""

import copy
import logging
import os
import time
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

from sglang_neuron.models.muse_glimmer import media

logger = logging.getLogger(__name__)

DTYPE = torch.bfloat16
# items whose embeddings stay on the device for the next chunks of their prompt
CACHE_ENTRIES = 8
# MUSE_GLIMMER_VISION_TIMING=1: wait for each tower call and log its time (a device sync before the prefill)
TIMING_ENV = "MUSE_GLIMMER_VISION_TIMING"
# MUSE_GLIMMER_VISION_EARLY=1: run a new request's media through the tower when the scheduler takes the request in,
# not when its prefill launches (every rank takes the same requests at the same point of its loop)
EARLY_ENV = "MUSE_GLIMMER_VISION_EARLY"
EARLY_CACHE_ENTRIES = 32
# MUSE_GLIMMER_VISION_TP=1: the tower's attention heads and MLP sharded over the attention TP group (an all-reduce after
# each, two a layer); the patch embedding, norms, adapter and projection stay whole on every rank. Off: every rank runs
# the whole tower (the vLLM port's form)
TP_ENV = "MUSE_GLIMMER_VISION_TP"
META_KEYS = ("cu_seqlens", "window_index", "cu_window_seqlens", "position_ids", "interp_indices", "interp_weights",
             "pixel_shuffle_index")
PREFIXES = ("vision_tower.", "vision_adapter.", "vision_projection.")


def hf_config(path: str):
    """The checkpoint's transformers MuseGlimmerConfig (SGLang's own config is flat and names the vision keys
    differently)."""
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig

    return MuseGlimmerConfig.from_pretrained(path)


def _block_diag_mask(cu_seqlens, seq_len, device):
    pos = torch.arange(seq_len, device=device)
    seg = (pos[:, None] >= cu_seqlens[None, 1:].to(device)).sum(-1)
    return seg[:, None] == seg[None, :]


def _vision_attention_forward(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
    """HF MuseGlimmerVisionAttention with the per-segment loop as one SDPA under a block-diagonal mask."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    seq_length = hidden_states.shape[0]
    q = self.q_proj(hidden_states).reshape(1, seq_length, -1, self.head_dim)
    k = self.k_proj(hidden_states).reshape(1, seq_length, -1, self.head_dim)
    v = self.v_proj(hidden_states).reshape(1, seq_length, -1, self.head_dim)
    cos, sin = position_embeddings
    q, k = mg.apply_rotary_pos_emb_vision(q, k, cos, sin)
    q, k, v = (t.transpose(2, 1) for t in (q, k, v))
    mask = _block_diag_mask(cu_seqlens, seq_length, hidden_states.device)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scaling)
    out = out.transpose(1, 2).reshape(seq_length, -1).contiguous()
    return self.proj(out)


class VisionModule(nn.Module):
    """HF vision tower + adapter + projection + perception norm."""

    def __init__(self, config, rows: int):
        super().__init__()
        from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

        vc = copy.deepcopy(config.vision_config)
        vc._attn_implementation = "sdpa"
        # the checkpoint names the axial RoPE "default", which the tower refuses; same theta
        vc.rope_parameters = {**dict(vc.rope_parameters or {}), "rope_type": "axial"}
        # one SDPA a layer, the validated fullgraph form (the class's method: only this process builds the tower)
        mg.MuseGlimmerVisionAttention.forward = _vision_attention_forward
        self.vision_tower = mg.MuseGlimmerVisionModel(vc)
        self.vision_adapter = mg.MuseGlimmerVisionAdapter(config)
        self.vision_projection = nn.Linear(config.projector_hidden_size, config.text_config.hidden_size, bias=False)
        self.perception_emb_norm = mg.MuseGlimmerRMSNorm(eps=config.text_config.rms_norm_eps, with_scale=False)
        self.rows = rows

    def forward(self, pixel_values, grid_thw, cu_seqlens, window_index, cu_window_seqlens, position_ids,
                interp_indices, interp_weights, pixel_shuffle_index):
        feats = self.vision_tower(pixel_values=pixel_values, grid_thw=grid_thw, cu_seqlens=cu_seqlens,
                                  window_index=window_index, cu_window_seqlens=cu_window_seqlens,
                                  position_ids=position_ids, interp_indices=interp_indices,
                                  interp_weights=interp_weights,
                                  pixel_shuffle_index=pixel_shuffle_index).last_hidden_state
        emb = self.perception_emb_norm(self.vision_projection(self.vision_adapter(feats)))
        # zero rows up to R, and the text tokens' zero row
        return torch.cat([emb, emb.new_zeros(self.rows + 1 - emb.shape[0], emb.shape[1])], dim=0)


class TPLayer(nn.Module):
    """One HF MuseGlimmerVisionEncoderLayer with this rank's heads and MLP columns (Megatron split): fused QKV and fc1
    by output columns, proj and fc2 by input rows, an all-reduce after each, their biases added once after it."""

    def __init__(self, layer, rank: int, size: int, group):
        super().__init__()
        attn = layer.attn
        heads, d = attn.num_heads, attn.head_dim
        if heads % size:
            raise ValueError(f"{heads} vision heads do not shard over {size} ranks")
        nh = heads // size
        lo, hi = rank * nh * d, (rank + 1) * nh * d
        self.norm1, self.norm2 = layer.norm1, layer.norm2
        self.nh, self.d, self.scaling, self.group = nh, d, attn.scaling, group
        w = torch.cat([attn.q_proj.weight[lo:hi], attn.k_proj.weight[lo:hi], attn.v_proj.weight[lo:hi]], 0)
        b = torch.cat([attn.q_proj.bias[lo:hi], attn.k_proj.bias[lo:hi], attn.v_proj.bias[lo:hi]], 0)
        self.qkv_w = nn.Parameter(w.t().contiguous(), requires_grad=False)
        self.qkv_b = nn.Parameter(b.contiguous(), requires_grad=False)
        self.proj_w = nn.Parameter(attn.proj.weight[:, lo:hi].t().contiguous(), requires_grad=False)
        self.proj_b = nn.Parameter(attn.proj.bias.detach().clone(), requires_grad=False)
        inter = layer.mlp.fc1.weight.shape[0]
        if inter % size:
            raise ValueError(f"a vision MLP of {inter} does not shard over {size} ranks")
        m = inter // size
        self.fc1_w = nn.Parameter(layer.mlp.fc1.weight[rank * m:(rank + 1) * m].t().contiguous(), requires_grad=False)
        self.fc1_b = nn.Parameter(layer.mlp.fc1.bias[rank * m:(rank + 1) * m].contiguous(), requires_grad=False)
        self.fc2_w = nn.Parameter(layer.mlp.fc2.weight[:, rank * m:(rank + 1) * m].t().contiguous(),
                                  requires_grad=False)
        self.fc2_b = nn.Parameter(layer.mlp.fc2.bias.detach().clone(), requires_grad=False)

    def forward(self, h, cos, sin, mask):
        from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

        from sglang_neuron.parallel import collectives

        S = h.shape[0]
        x = self.norm1(h)
        q, k, v = (x @ self.qkv_w + self.qkv_b).view(1, S, 3, self.nh, self.d).unbind(2)
        q, k = mg.apply_rotary_pos_emb_vision(q, k, cos, sin)
        q, k, v = (t.transpose(2, 1) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scaling)
        o = o.transpose(1, 2).reshape(S, self.nh * self.d)
        h = h + (collectives.all_reduce(self.group, o @ self.proj_w) + self.proj_b)
        y = F.gelu(self.norm2(h) @ self.fc1_w + self.fc1_b)
        return h + (collectives.all_reduce(self.group, y @ self.fc2_w) + self.fc2_b)


class TPVisionModule(nn.Module):
    """VisionModule with the tower's layers sharded (MUSE_GLIMMER_VISION_TP): the HF tower's own forward unrolled
    (patch embedding + interpolated position table, ln_pre, window order, axial RoPE, the layers, the inverse order,
    ln_post, pixel shuffle), then the whole adapter, projection and perception norm."""

    def __init__(self, full: VisionModule, rank: int, size: int, group):
        super().__init__()
        t = full.vision_tower
        self.patch_embedding = t.patch_embedder.patch_embedding
        self.position_embedding_table = t.patch_embedder.position_embedding_table
        self.rotary_emb, self.ln_pre, self.ln_post = t.rotary_emb, t.ln_pre, t.ln_post
        self.layer_full = [lt == "full_attention" for lt in t.config.layer_types]
        self.layers = nn.ModuleList([TPLayer(layer, rank, size, group) for layer in t.layers])
        self.merge = t.merge_size
        self.vision_adapter, self.vision_projection = full.vision_adapter, full.vision_projection
        self.perception_emb_norm, self.rows = full.perception_emb_norm, full.rows

    def forward(self, pixel_values, grid_thw, cu_seqlens, window_index, cu_window_seqlens, position_ids,
                interp_indices, interp_weights, pixel_shuffle_index):
        h = self.patch_embedding(pixel_values)
        pos = (self.position_embedding_table(interp_indices) * interp_weights[:, :, None]).sum(1)
        h = self.ln_pre(h + pos.to(h.dtype))
        h = h[window_index, :]
        pid = (position_ids.flip(-1) + 1)[window_index, :]
        cos, sin = self.rotary_emb(h, pid)
        S = h.shape[0]
        full = _block_diag_mask(cu_seqlens, S, h.device)
        window = _block_diag_mask(cu_window_seqlens, S, h.device)
        for is_full, layer in zip(self.layer_full, self.layers):
            h = layer(h, cos, sin, full if is_full else window)
        h = h[torch.argsort(window_index), :]
        h = self.ln_post(h)
        f, dim = self.merge, h.shape[-1]
        h = h[pixel_shuffle_index].view(-1, f * f, dim).permute(0, 2, 1).reshape(-1, dim * f * f)
        emb = self.perception_emb_norm(self.vision_projection(self.vision_adapter(h)))
        return torch.cat([emb, emb.new_zeros(self.rows + 1 - emb.shape[0], emb.shape[1])], dim=0)


def precompute(tower, grid) -> dict:
    """The grid's host-side tower inputs (muse_compile.precompute_vision_kwargs)."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg
    from transformers.vision_utils import (
        get_vision_cu_seqlens,
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
        get_vision_window_index,
    )

    grid_thw = torch.tensor([grid])
    pe = tower.patch_embedder
    window_index, cu_window_seqlens = get_vision_window_index(
        grid_thw, spatial_merge_size=tower.spatial_merge_size, window_size=tower.window_size,
        patch_size=tower.patch_size)
    interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
        grid_thw, num_grid_per_side=pe.num_grid_per_side, mode=pe.interpolation_mode,
        align_corners=pe.interpolation_align_corners, spatial_merge_size=1, padding=pe.interpolation_padding)
    return dict(
        cu_seqlens=get_vision_cu_seqlens(grid_thw),
        window_index=window_index,
        cu_window_seqlens=torch.as_tensor(cu_window_seqlens, dtype=torch.int32),
        position_ids=get_vision_position_ids(grid_thw, spatial_merge_size=tower.spatial_merge_size),
        interp_indices=interp_indices,
        interp_weights=interp_weights,
        pixel_shuffle_index=mg.get_vision_pixel_shuffle_index(grid_thw, tower.merge_size),
    )


def load_vision_state(module: nn.Module, path: str) -> int:
    """The vision weights of the checkpoint (``model.vision_*``) into ``module``, in its dtype."""
    import json

    from safetensors import safe_open

    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(index):
        weight_map = json.load(open(index))["weight_map"]
        files = sorted({f for k, f in weight_map.items() if k.startswith("model.vision_")})
    else:
        files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
    state = {}
    for name in files:
        with safe_open(os.path.join(path, name), framework="pt") as f:
            for key in f.keys():
                if key.startswith("model.") and key[len("model."):].startswith(PREFIXES):
                    state[key[len("model."):]] = f.get_tensor(key)
    own = module.state_dict()
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    if missing or unexpected:
        raise RuntimeError(f"Muse-Glimmer vision weights: missing {missing[:6]}, unexpected {unexpected[:6]}")
    module.load_state_dict({k: v.to(own[k].dtype) for k, v in state.items()}, strict=True)
    return len(state)


class VisionEncoder:
    """The vision graphs on this rank's device. ``rows_for(item)`` returns the item's ``[R + 1, hidden]`` device
    tensor, cached by the item's hash."""

    def __init__(self, path: str, tp_group=None):
        self.config = hf_config(path)
        self.tp_group = tp_group if os.environ.get(TP_ENV, "0") == "1" else None
        self.grids = media.served_grids()  # patches -> grid
        self.rows = media.max_tokens()
        self.hidden = self.config.text_config.hidden_size
        self.patch_width = 3 * self.config.vision_config.patch_temporal * self.config.vision_config.patch_size ** 2
        with torch.device("cpu"):
            self.module = VisionModule(self.config, self.rows).to(DTYPE)
        self.module.eval()
        self.path = path
        self.compiled = None
        self.device = None
        self._meta = {}
        self._zeros = None
        self._cache = OrderedDict()

    def load(self, device) -> int:
        t0 = time.time()
        n = load_vision_state(self.module, self.path)
        tower = self.module.vision_tower
        if self.tp_group is not None:
            g = self.tp_group
            with torch.no_grad():
                self.module = TPVisionModule(self.module, g.rank_in_group, g.world_size, g)
            logger.info("Muse-Glimmer vision: tower layers sharded over %d ranks (%s=1)", g.world_size, TP_ENV)
        self.module.to(device)
        self.device = device
        for patches, grid in self.grids.items():
            meta = precompute(tower, grid)
            self._meta[patches] = [torch.tensor([grid]).to(device)] + [meta[k].to(device) for k in META_KEYS]
        logger.info("Muse-Glimmer vision: %d tensors loaded onto %s in %.1fs; grids %s (%d rows a graph)", n, device,
                    time.time() - t0, sorted(self.grids.values()), self.rows)
        return n

    def compile(self, compiler_args) -> None:
        """Compile and run one graph per served grid on zero pixels, under the prefill's compiler arguments."""
        from sglang_neuron.backend import stack
        from sglang_neuron.model_executor import program_fence
        from sglang_neuron.model_executor.graph_runner import _NO_EAGER_FALLBACK

        if self.compiled is not None:
            return
        compiled = torch.compile(self.module, backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                                 options=dict(_NO_EAGER_FALLBACK))
        self.compiled = program_fence.wrap_compiled(compiled, programs=1 + len(self.grids))
        for patches, grid in self.grids.items():
            t0 = time.time()
            with stack.compile_scope(compiler_args):
                out = self.run(torch.zeros(patches, self.patch_width))
                out.cpu()
            logger.info("Muse-Glimmer vision graph for grid %s compiled and warmed in %.1fs: output %s", grid,
                        time.time() - t0, tuple(out.shape))

    def run(self, pixel_values: torch.Tensor) -> torch.Tensor:
        patches = pixel_values.shape[0]
        if patches not in self.grids or pixel_values.shape[1] != self.patch_width:
            raise ValueError(f"pixel_values {tuple(pixel_values.shape)}: the vision graphs take "
                             f"{sorted(self.grids)} patches of {self.patch_width}")
        t0 = time.perf_counter()
        # the tower's patch embedding casts the patches to its dtype first: the same cast, on the host
        pv = pixel_values.to("cpu", DTYPE).to(self.device)
        with torch.no_grad():
            out = self.compiled(pv, *self._meta[patches])
        if os.environ.get(TIMING_ENV, "0") == "1":
            out[-1, :1].cpu()
            logger.info("[neuron] Muse-Glimmer vision tower %s: %.2f ms (upload + graph)", self.grids[patches],
                        (time.perf_counter() - t0) * 1e3)
        return out

    def zeros(self) -> torch.Tensor:
        """A text-only prefill's rows: every index points at a zero row."""
        if self._zeros is None:
            self._zeros = torch.zeros(self.rows + 1, self.hidden, dtype=DTYPE, device=self.device)
        return self._zeros

    def rows_for(self, item) -> torch.Tensor:
        key = getattr(item, "hash", None)
        if key is not None and key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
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

    def run_waiting(self, scheduler) -> None:
        """Run the tower for the media of the scheduler's waiting requests not run yet (MUSE_GLIMMER_VISION_EARLY)."""
        for req in getattr(scheduler, "waiting_queue", None) or ():
            mm = getattr(req, "multimodal_inputs", None)
            if mm is None or getattr(req, "_neuron_vision_early", False):
                continue
            req._neuron_vision_early = True
            for item in media_items(mm):
                if getattr(item, "feature", None) is not None and getattr(item, "hash", None) is not None:
                    self.rows_for(item)

    def install_early(self) -> None:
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
        logger.info("Muse-Glimmer vision: new media run at request intake (%s=1)", EARLY_ENV)


def media_items(mm_input) -> list:
    if mm_input is None:
        return []
    items = [item for item in getattr(mm_input, "mm_items", None) or [] if item.feature is not None]
    for item in items:
        modality = getattr(getattr(item, "modality", None), "name", str(getattr(item, "modality", "")))
        if modality.upper() not in ("IMAGE", "VIDEO"):
            raise ValueError(f"Muse-Glimmer on Neuron serves image and video input, not {modality}")
    return items


def chunk_vision_inputs(encoder: VisionEncoder, mm_input, positions: torch.Tensor):
    """``(rows, index)`` for one prefill chunk: the item's vision output and, per chunk token at absolute prompt
    position ``positions[j]``, its embedding row (the placeholder's place among the item's placeholders) or the zero
    row ``encoder.rows``."""
    items = media_items(mm_input)
    index = torch.full((positions.shape[0],), encoder.rows, dtype=torch.int32)
    hit = []
    for item in items:
        done = 0
        inside_any = torch.zeros_like(positions, dtype=torch.bool)
        local = torch.zeros_like(positions)
        for start, end in item.offsets or []:
            start, end = int(start), int(end)
            inside = (positions >= start) & (positions <= end)
            local = torch.where(inside, positions - start + done, local)
            inside_any |= inside
            done += end - start + 1
        if done > encoder.rows:
            raise ValueError(f"a media item of {done} tokens; the vision graphs emit at most {encoder.rows}")
        if bool(inside_any.any()):
            hit.append((item, inside_any, local))
    if not hit:
        return encoder.zeros(), index
    if len(hit) > 1:
        raise ValueError("a prefill chunk spans two media items; the prefill graph splices one item per chunk (raise "
                         "--chunked-prefill-size or send one image or video per request)")
    item, inside, local = hit[0]
    index[inside] = local[inside].to(torch.int32)
    return encoder.rows_for(item), index
