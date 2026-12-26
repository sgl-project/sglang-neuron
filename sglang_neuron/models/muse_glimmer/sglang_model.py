# SPDX-License-Identifier: Apache-2.0
"""MuseGlimmerForConditionalGeneration: the host SGLang builds for a Muse-Glimmer checkpoint (models/host.py).

Without --language-model-only it serves image and video input: SGLang's Muse-Glimmer processor (patched in
sglang_patches/muse_glimmer_media.py) resizes each input to a fixed shape and expands its placeholder; the vision graphs
(vision.py) turn its patches into embedding rows, and the prefill graph takes them at the placeholder tokens in place
of the token embeddings (1-D positions, as text). With --language-model-only the text graphs alone, as before."""

import copy
import os
import logging

import torch
from torch import nn

from sglang_neuron.model_executor.graph_runner import NeuronModelRuntime
from sglang_neuron.models.host import ModelHost
from sglang_neuron.models.muse_glimmer.config import ARCHITECTURE, text_config
from sglang_neuron.models.muse_glimmer.graph import MuseGlimmerGraph
from sglang_neuron.models.transformer.config import check_bf16_launch, check_no_expert_parallel

logger = logging.getLogger(__name__)


def decoder_config(config):
    """The decoder's config object the runtime reads (layers, heads, layer_types, sliding_window): a Hugging Face
    config's text_config, carrying the checkpoint path the host loads from; SGLang's flat config as it is."""
    text = getattr(config, "text_config", None)
    if text is None:
        return config
    text = copy.copy(text)
    text._name_or_path = getattr(config, "_name_or_path", "") or getattr(text, "_name_or_path", "")
    for name in ("dtype", "torch_dtype"):
        if getattr(text, name, None) is None and getattr(config, name, None) is not None:
            setattr(text, name, getattr(config, name))
    return text


class MuseGlimmerForConditionalGeneration(ModelHost):
    name = "Muse-Glimmer"
    # the prefill attention is the graph's own (plain PyTorch), not the segmented kernel, and runs whole chunks
    segmented_prefill = False
    prefill_ladder = False

    def __init__(self, config, quant_config=None, prefix: str = "", **kwargs):
        # --language-model-only: the text graphs alone; otherwise the vision graphs and the media-taking prefill too
        self.serves_media = not getattr(config, "language_model_only", False)
        super().__init__(decoder_config(config), quant_config, prefix, **kwargs)
        self.vision = None
        if self.serves_media:
            from sglang_neuron.models.muse_glimmer.vision import VisionEncoder

            from sglang_neuron.parallel import groups

            self.vision = VisionEncoder(self.hf_config._name_or_path, groups.get_neuron_attn_tp_group())

    @property
    def runtime_class(self):
        if self.serves_media:
            return MuseGlimmerRuntime
        own = os.environ.get(PREFILL_BUCKETS_ENV, "").strip() or os.environ.get(PREFILL_FRESH_ENV, "0") == "1"
        return MuseGlimmerTextRuntime if own else None

    def load_weights(self, weights):
        super().load_weights(weights)
        if self.vision is not None:
            from sglang_neuron.model_executor.runtime_init import neuron_device

            self.vision.load(neuron_device())

    def pad_input_ids(self, input_ids, mm_inputs):
        """SGLang's padding: each item's placeholder tokens become its hash pad values (the radix tree keys media by
        content), which the runtime embeds as id 0 and the prefill graph replaces with the item's rows."""
        from sglang.srt.managers.mm_utils import pad_mm_tokens

        if mm_inputs and mm_inputs.mm_items and not self.serves_media:
            raise ValueError(f"{ARCHITECTURE} was launched with --language-model-only and takes no image or video")
        return pad_mm_tokens(input_ids, mm_inputs)

    def check_launch(self, config) -> None:
        check_bf16_launch(config, self.name)
        check_no_expert_parallel(self.name)
        if getattr(config, "quantization_config", None):
            raise ValueError(f"{self.name}: the graphs serve bf16 checkpoints; this one is quantized")
        cfg = text_config(config)
        if cfg.tie_word_embeddings:
            raise ValueError(f"{self.name}: tied word embeddings are not served")
        logger.info("%s decoder: %s", self.name, cfg)

    def neuron_compiler_args(self, phase: str, default_args: list[str]) -> list[str]:
        """The platform's arguments, and with MUSE_GLIMMER_NEURON_MODEL_TYPE set (e.g. "transformer", what the vLLM
        Neuron port compiles the same graphs with) that model type in place of the platform's generic one: a list that
        names a model type keeps it (backend/stack.py). Unset: the platform's arguments as they are."""
        import os

        args = super().neuron_compiler_args(phase, default_args)
        model_type = os.environ.get("MUSE_GLIMMER_NEURON_MODEL_TYPE", "")
        if model_type:
            args = [a for a in args if not a.startswith("--model-type")] + [f"--model-type={model_type}"]
            logger.info("%s %s compiler arguments: %s", self.name, phase, args)
        return args

    def build_graph(self, phase: str, config) -> nn.Module:
        return MuseGlimmerGraph(text_config(config), phase, vision=getattr(self, "serves_media", False))


# MUSE_GLIMMER_PREFILL_BUCKETS (opt-in, comma list, e.g. 128,512): prefill graphs below the chunk. The prefill's attention
# is the graph's own PyTorch over any token count, so a short prompt runs the smallest graph that holds it instead of
# the whole chunk's (the shared ladder only offers KV segment tiles of 512 and up, for the segmented kernel).
PREFILL_BUCKETS_ENV = "MUSE_GLIMMER_PREFILL_BUCKETS"


# MUSE_GLIMMER_PREFILL_FRESH=1 (opt-in): each prefill bucket also has a graph for a first chunk (no cached prior: radix
# cache off, or a miss), fed a one-page block table instead of the context's whole table. The prefill's attention
# reads the prior through the table and masks every prior slot of a first chunk, so this graph's attention spans one
# masked page plus the chunk instead of the whole context plus the chunk (at the 1024 bucket 1152 key columns instead
# of 4096), and gathers one page a layer instead of the table's. A later chunk runs the chunk's whole-table graph (the
# buckets below the chunk have no whole-table graph then).
PREFILL_FRESH_ENV = "MUSE_GLIMMER_PREFILL_FRESH"
FRESH_KIND = "prefill_fresh"


def add_prefill_buckets(runtime) -> None:
    raw = os.environ.get(PREFILL_BUCKETS_ENV, "").strip()
    have = list(runtime.buckets.prefill_token_buckets)
    if not raw or not have:
        return
    extra = {int(t) for t in raw.split(",") if t.strip()}
    tp = int(runtime.model_tp_size)
    bad = [t for t in extra if t % 128 or t % tp or t <= tp]
    if bad:
        raise ValueError(f"{PREFILL_BUCKETS_ENV} {sorted(bad)}: a prefill bucket must be a multiple of 128 and of the "
                         f"attention TP size ({tp}), and above it")
    runtime.buckets.prefill_token_buckets = sorted(set(have) | {t for t in extra if t < have[-1]})


class MuseGlimmerTextRuntime(NeuronModelRuntime):
    """The platform runtime of a text-only launch with MUSE_GLIMMER_PREFILL_BUCKETS or MUSE_GLIMMER_PREFILL_FRESH: the
    text runtime with the extra prefill graphs."""

    def __init__(self, model_runner, sgl_model, phase=None):
        super().__init__(model_runner, sgl_model, phase)
        add_prefill_buckets(self)
        self._fresh_graphs = os.environ.get(PREFILL_FRESH_ENV, "0") == "1"
        self._warming_full = False

    def _warm_shapes(self) -> list:
        shapes = super()._warm_shapes()
        if self.graphs == "prefill" and self._fresh_graphs:
            # a later chunk (a cached prefix) runs the chunk's whole-table graph only (run_prefill), so the buckets
            # below the chunk have their first-chunk graph alone
            chunk = self.buckets.prefill_token_buckets[-1]
            shapes = [s for s in shapes if not (s[0] == "prefill" and s[1] < chunk and not self.is_pack_bucket(s[1]))]
            shapes += [(FRESH_KIND, tb, None) for tb in self.buckets.prefill_token_buckets]
        return shapes

    def run_prefill(self, fb, md, bucket=None, pp_proxy=None):
        if self._fresh_graphs and bucket is None and md.batch_size == 1 and int(md.cached_seq_len) != 0:
            bucket = self.buckets.prefill_token_buckets[-1]
        return super().run_prefill(fb, md, bucket, pp_proxy=pp_proxy)

    def _synthetic_inputs(self, kind, bucket, context=None):
        # the warm-up's prefill of each kind: "prefill" the whole table (a later chunk's graph), FRESH_KIND one page
        self._warming_full = kind == "prefill"
        try:
            return super()._synthetic_inputs("prefill" if kind == FRESH_KIND else kind, bucket, context)
        finally:
            self._warming_full = False

    def build_model_inputs(self, md, token_ids, bucket, temperatures=None, token_plan=None, seeds=None, filters=None,
                           *, context=None) -> dict:
        out = super().build_model_inputs(md, token_ids, bucket, temperatures, token_plan, seeds, filters,
                                         context=context)
        if (self._fresh_graphs and md.is_prefill and md.batch_size == 1 and int(md.cached_seq_len) == 0
                and not self._warming_full):
            # a first chunk reads no prior: its graph takes a one-page table, so the attention spans one masked page and
            # the chunk instead of the context's whole table (every prior slot is masked either way)
            from sglang_neuron.backend.device_io import upload_many
            from sglang_neuron.model_executor.runtime_init import neuron_device

            table = torch.full((1, 1), -1, dtype=torch.int32)
            if md.block_table.shape[1]:
                table[0, 0] = md.block_table[0, 0]
            (table_d,) = upload_many([table], neuron_device())
            for layer_md in {id(m): m for m in out["attn_metadata"].values()}.values():
                layer_md["block_table_tensor"] = table_d
                layer_md["max_blocks_per_seq"] = 1
        return out


class MuseGlimmerRuntime(MuseGlimmerTextRuntime):
    """The platform runtime of a media-serving launch: a prefill first runs the request's image or video through its
    vision graph (once per item; a later chunk of the prompt reuses its rows) and adds the chunk's row index; a decode
    is the text one."""

    def run_prefill(self, fb, md, bucket=None, pp_proxy=None):
        from sglang_neuron.models.muse_glimmer import vision

        if md.batch_size > 1:
            raise RuntimeError("Muse-Glimmer's media prefill runs one request a forward")
        if not hasattr(self.sgl_model.vision, "serving_capture"):
            self.sgl_model.vision.serving_capture = self._decode_serving_capture("vision")
        n = int(md.num_tokens)
        mm = (getattr(fb, "mm_inputs", None) or [None])[0]
        md.vl_rows, md.vl_index = vision.chunk_vision_inputs(self.sgl_model.vision, mm,
                                                             md.positions[:n].to("cpu", torch.long))
        return super().run_prefill(fb, md, bucket, pp_proxy=pp_proxy)

    def build_model_inputs(self, md, token_ids, bucket, temperatures=None, token_plan=None, seeds=None, filters=None,
                           *, context=None) -> dict:
        from sglang_neuron.backend.device_io import upload_many
        from sglang_neuron.model_executor.runtime_init import neuron_device

        # a media token's id is SGLang's hash pad value, past the vocabulary: embed id 0 (the graph replaces its row).
        # Prefill only: a decode's ids are sampled ones, and an eager op on them costs a device round trip a step.
        if md.is_prefill:
            vocab = self.sgl_model.model_graph.config.vocab_size
            token_ids = torch.where((token_ids < 0) | (token_ids >= vocab), torch.zeros_like(token_ids), token_ids)
        out = super().build_model_inputs(md, token_ids, bucket, temperatures, token_plan, seeds, filters,
                                         context=context)
        if md.is_prefill:
            encoder = self.sgl_model.vision
            n = int(md.num_tokens)
            index = torch.full((bucket,), encoder.rows, dtype=torch.int32)
            chunk_index = getattr(md, "vl_index", None)
            if chunk_index is not None:
                index[:n] = chunk_index
            rows = getattr(md, "vl_rows", None)
            (index_d,) = upload_many([index], neuron_device())
            out.update(vision_rows=encoder.zeros() if rows is None else rows, vision_index=index_d)
        return out

    def warmup_all(self):
        super().warmup_all()
        if self.graphs == "prefill":
            import os

            from sglang_neuron.models.muse_glimmer import vision

            self.sgl_model.vision.compile(self.compiler_args)
            if os.environ.get(vision.EARLY_ENV, "0") == "1":
                self.sgl_model.vision.install_early()


EntryClass = [MuseGlimmerForConditionalGeneration]
