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
        own = (os.environ.get(PREFILL_BUCKETS_ENV, "").strip() or os.environ.get(PREFILL_FRESH_ENV, "0") in ("1", "2")
               or os.environ.get(PACK_BUCKETS_ENV, "").strip())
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
# MUSE_GLIMMER_PREFILL_FRESH=2: the same graphs, and a first chunk reads no prior at all: its attention is the packed
# path's block-diagonal causal one over a single request (graph.py _packed_first_chunks), with no page gather.
PREFILL_FRESH_ENV = "MUSE_GLIMMER_PREFILL_FRESH"
FRESH_KIND = "prefill_fresh"


# MUSE_GLIMMER_PACK_BUCKETS (opt-in, comma list of token counts, e.g. 1152,1664,2176; with SGLANG_NEURON_PREFILL_PACK=K):
# up to K waiting text requests' first chunks share one prefill forward, back to back in one row of the smallest of
# these graphs that holds them all (not one chunk-sized segment each, as the platform's packed graphs). The attention is
# block-diagonal causal and reads no prior (graph.py _packed_first_chunks), so a pack takes only requests with nothing
# cached (radix cache off, or a miss) and no image or video; the scheduler admits a request only while the pack's tokens
# fit the largest graph (pack_admits). A pass with one request runs the single-request graphs as before.
PACK_BUCKETS_ENV = "MUSE_GLIMMER_PACK_BUCKETS"
# MUSE_GLIMMER_PACK_MIN_WAITING=N (with MUSE_GLIMMER_PACK_BUCKETS; default 0, always): pack only on a pass that starts with
# at least N requests waiting. A pack's members all wait for its whole forward (about 160 ms for four ~530-token
# prompts against about 52 ms for one), so with a short queue one request a forward gives the earlier ones their first
# token sooner; with a deep one the pack's lower cost a request shortens everyone's wait.
PACK_MIN_WAITING_ENV = "MUSE_GLIMMER_PACK_MIN_WAITING"
PACK_KIND = "prefill_pack_tight"


def pack_buckets() -> list:
    raw = os.environ.get(PACK_BUCKETS_ENV, "").strip()
    out = sorted({int(t) for t in raw.split(",") if t.strip()}) if raw else []
    bad = [t for t in out if t % 128]
    if bad:
        raise ValueError(f"{PACK_BUCKETS_ENV} {bad}: a packed graph's tokens are a multiple of 128")
    return out


def _new_tokens(req) -> int:
    return len(req.full_untruncated_fill_ids) - int(req.prefix_len)


def _packable(req) -> bool:
    return int(req.prefix_len) == 0 and getattr(req, "multimodal_inputs", None) is None


def pack_admits(adder, req) -> bool:
    """The scheduler's rule for a tight pack (prefill_pack.PACK_FILTER): text first chunks only, and the pack's tokens
    within the largest packed graph."""
    if int(getattr(adder, "waiting_queue_len", 0) or 0) < int(os.environ.get(PACK_MIN_WAITING_ENV, "0") or 0):
        return False
    reqs = list(adder.can_run_list) + [req]
    if not all(_packable(r) for r in reqs):
        return False
    return sum(_new_tokens(r) for r in reqs) <= pack_buckets()[-1]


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
        self._fresh_mode = int(os.environ.get(PREFILL_FRESH_ENV, "0") or 0)
        self._fresh_graphs = self._fresh_mode >= 1
        self._warming_full = False
        self._pack_buckets = pack_buckets()
        if self._pack_buckets:
            from sglang_neuron import prefill_pack

            self._pack_k = prefill_pack.pack_max()
            if not self._pack_k:
                raise ValueError(f"{PACK_BUCKETS_ENV} packs with SGLANG_NEURON_PREFILL_PACK=K (K >= 2 requests a pack)")
            prefill_pack.PACK_FILTER = pack_admits

    def _warm_shapes(self) -> list:
        shapes = super()._warm_shapes()
        if self.graphs == "prefill" and self._fresh_graphs:
            # a later chunk (a cached prefix) runs the chunk's whole-table graph only (run_prefill), so the buckets
            # below the chunk have their first-chunk graph alone
            chunk = self.buckets.prefill_token_buckets[-1]
            shapes = [s for s in shapes if not (s[0] == "prefill" and s[1] < chunk and not self.is_pack_bucket(s[1]))]
            shapes += [(FRESH_KIND, tb, None) for tb in self.buckets.prefill_token_buckets]
        if self.graphs == "prefill" and self._pack_buckets:
            # the tight packed graphs in place of the platform's chunk-a-request ones
            shapes = [s for s in shapes if not (s[0] == "prefill" and self.is_pack_bucket(s[1]))]
            shapes += [(PACK_KIND, tb, None) for tb in self._pack_buckets]
        return shapes

    def run_prefill(self, fb, md, bucket=None, pp_proxy=None):
        if md.batch_size > 1 and self._pack_buckets:
            # the planner's bucket is the platform's packed graph (a chunk a request): the tight graph that holds them
            n = int(md.num_tokens)
            fit = [t for t in self._pack_buckets if t >= n]
            if not fit:
                raise RuntimeError(f"a packed prefill of {n} tokens; the largest packed graph takes {self._pack_buckets[-1]}")
            bucket = fit[0]
        elif self._fresh_graphs and md.batch_size == 1 and int(md.cached_seq_len) != 0:
            # a later chunk: the chunk's whole-table graph (the buckets below it have only their first-chunk graph)
            bucket = self.buckets.prefill_token_buckets[-1]
        return super().run_prefill(fb, md, bucket, pp_proxy=pp_proxy)

    def _synthetic_inputs(self, kind, bucket, context=None):
        # the warm-up's prefill of each kind: "prefill" the whole table (a later chunk's graph), FRESH_KIND one page
        if kind == PACK_KIND:
            return self._synthetic_pack(bucket)
        self._warming_full = kind == "prefill"
        try:
            return super()._synthetic_inputs("prefill" if kind == FRESH_KIND else kind, bucket, context)
        finally:
            self._warming_full = False

    def build_model_inputs(self, md, token_ids, bucket, temperatures=None, token_plan=None, seeds=None, filters=None,
                           *, context=None) -> dict:
        if md.is_prefill and md.batch_size > 1 and self._pack_buckets:
            return self._tight_pack_inputs(md, token_ids, bucket, temperatures, token_plan, seeds, filters, context)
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
            hosts = [table] + ([torch.zeros(bucket, dtype=torch.int32)] if self._fresh_mode == 2 else [])
            uploaded = upload_many(hosts, neuron_device())
            for layer_md in {id(m): m for m in out["attn_metadata"].values()}.values():
                layer_md["block_table_tensor"] = uploaded[0]
                layer_md["max_blocks_per_seq"] = 1
                if self._fresh_mode == 2:  # one request, one segment: no prior read
                    layer_md["pack_seg"] = uploaded[1]
        return out

    def _synthetic_pack(self, bucket):
        """A warm-up pack of K requests splitting the graph's tokens, every KV write to the reserved slot 0."""
        from sglang_neuron.attention.backend import NeuronForwardMetadata

        K = self._pack_k
        lens = [bucket // K + (1 if j < bucket % K else 0) for j in range(K)]
        md = NeuronForwardMetadata(
            is_prefill=True, batch_size=K, num_tokens=bucket,
            block_table=torch.zeros((K, self.buckets.max_blocks()), dtype=torch.int32),
            slot_mapping=torch.zeros(bucket, dtype=torch.long),
            seq_lens=torch.tensor(lens, dtype=torch.long),
            positions=torch.cat([torch.arange(n, dtype=torch.long) for n in lens]),
            cached_seq_len=0, extend_lens=lens, prefix_lens=[0] * K,
        )
        return self.build_model_inputs(md, token_ids=torch.ones(bucket, dtype=torch.int32), bucket=bucket)

    def _tight_pack_inputs(self, md, token_ids, bucket, temperatures, token_plan, seeds, filters, context):
        """A tight pack's inputs: the platform's packed inputs for K requests (their sampling rows and per-request
        tensors), with the tokens, positions and KV slots back to back in ``bucket`` tokens, each token's request in
        pack_seg, the K sampling rows at each request's last token, and a one-page table (no prior is read)."""
        from sglang_neuron.backend.device_io import upload_many
        from sglang_neuron.model_executor.runtime_init import neuron_device

        K = self._pack_k
        lens = [int(n) for n in (md.extend_lens or [])]
        if len(lens) != md.batch_size or md.batch_size > K:
            raise RuntimeError(f"a packed prefill of {md.batch_size} requests (lens {lens}); a pack takes up to {K}")
        if any(int(p) for p in (md.prefix_lens or [])):
            raise RuntimeError(f"{PACK_BUCKETS_ENV}: a packed request has a cached prefix ({md.prefix_lens}); a pack takes "
                               "first chunks only")
        n = sum(lens)
        if n > bucket:
            raise RuntimeError(f"a packed prefill of {n} tokens on a {bucket}-token graph")
        out = NeuronModelRuntime.build_model_inputs(self, md, token_ids, self.pack_bucket(K), temperatures,
                                                    token_plan, seeds, filters, context=context)
        input_ids = torch.zeros(bucket, dtype=torch.int32)
        input_ids[:n] = token_ids[:n].to(torch.int32)
        positions = torch.zeros(bucket, dtype=torch.long)
        positions[:n] = md.positions[:n]
        slots = torch.zeros(bucket, dtype=torch.long)
        slots[:n] = md.slot_mapping[:n]
        seg = torch.full((bucket,), K, dtype=torch.int32)
        sampling = torch.full((K,), bucket - 1, dtype=torch.long)
        off = 0
        for j, nj in enumerate(lens):
            seg[off:off + nj] = j
            sampling[j] = off + nj - 1
            off += nj
        table = torch.zeros((1, 1), dtype=torch.int32)
        ids_d, pos_d, slots_d, seg_d, samp_d, table_d = upload_many(
            [input_ids, positions, slots, seg, sampling, table], neuron_device())
        out.update(input_ids=ids_d, positions=pos_d, sampling_positions=samp_d)
        for layer_md in {id(m): m for m in out["attn_metadata"].values()}.values():
            layer_md.update(slot_mapping=slots_d, block_table_tensor=table_d, max_blocks_per_seq=1,
                            max_query_len=bucket, pack_seg=seg_d)
        return out


class MuseGlimmerRuntime(MuseGlimmerTextRuntime):
    """The platform runtime of a media-serving launch: a prefill first runs the request's image or video through its
    vision graph (once per item; a later chunk of the prompt reuses its rows) and adds the chunk's row index; a decode
    is the text one."""

    def run_prefill(self, fb, md, bucket=None, pp_proxy=None):
        from sglang_neuron.models.muse_glimmer import vision

        if md.batch_size > 1:
            # MUSE_GLIMMER_PACK_BUCKETS: a pack of text first chunks (pack_admits keeps media out)
            if not self._pack_buckets or any(m is not None for m in (getattr(fb, "mm_inputs", None) or [])):
                raise RuntimeError("Muse-Glimmer's media prefill runs one request a forward")
            return MuseGlimmerTextRuntime.run_prefill(self, fb, md, bucket, pp_proxy=pp_proxy)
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
