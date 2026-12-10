# SPDX-License-Identifier: Apache-2.0
"""Hy4-Flash's role graphs (one class, ``phase`` prefill or decode) on attention TP with the routed experts over EP.

A layer, on the ``hc_mult`` residual streams [T, hc, H] (the reference's HYV4FlashDecoderLayer):

    streams = engram(streams)                                   # 4 of the layers
    post, x = attn_hc(streams);  streams += post x attention(input_layernorm(x))
    post, x = ffn_hc(streams);   streams += post x mlp(post_attention_layernorm(x))

then ``hc_head`` collapses the streams, the final norm and the vocabulary-sharded LM head. The embedding starts every
stream at the token's embedding. The streams, the iHC mixes and the Engram gates are replicated on every rank; the
attention (attention.py) and the MLPs (moe.py) shard over the TP and end in one all-reduce each.

The graph declares its layers (``layer_names``, ``sliding_windows``): the checkpoint's ``layer_types`` name sparse
layers ``deepseek_sparse_attention``, which the runtime's contract does not derive, and the declared windows give the
sliding layers a decode table trimmed to their window."""

from __future__ import annotations

import torch
from sglang.srt.distributed.parallel_state import get_attn_tp_group
from torch import nn

from sglang_neuron.layers import ColumnParallelLinear
from sglang_neuron.layers.embedding import VocabDimShardedEmbedding
from sglang_neuron.mem_cache.kv_cache import KVSpec, LayerSpec
from sglang_neuron.models.hy_v4_flash import ops, weights
from sglang_neuron.models.hy_v4_flash.attention import Attention, write_rows
from sglang_neuron.models.hy_v4_flash.config import INDEX_DIM, INDEX_RATIO, Hy4FlashConfig
from sglang_neuron.models.hy_v4_flash.engram import Engram, ngram_tokens
from sglang_neuron.models.hy_v4_flash.moe import DenseMLP, LatentMoE
from sglang_neuron.models.transformer import weights as dense_weights
from sglang_neuron.models.transformer.config import DTYPE
from sglang_neuron.models.transformer.model import RMSNorm
from sglang_neuron.parallel import collectives as neuron_collectives
from sglang_neuron.parallel import groups
from sglang_neuron.utils.checkpoints import SafetensorsCheckpoint
from sglang_neuron.utils.neuron_utils import can_run_kernel
from sglang_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader


# a decode of at least this many rows runs the MoE half kernel; one row keeps the graph's MoE, whose expert kernel
# reads only the experts it chose (moe_hits.py): the half kernel reads all 16 local experts (0.66 ms at one row)
KERNEL_MOE_MIN_ROWS = 2
# the decode kernels take at most this many rows (a tile of partitions)
KERNEL_MAX_ROWS = 128
# a sliding layer's attention kernel (kernels/attn_swa.attn_swa) runs up to this many rows: in the TP32 server's
# 64-row decode it took about 20 ms a layer (the step 750 ms against 146 ms with the graph's attention), though one
# core runs it in 1.14 ms; c=1 keeps it (TPOT 26 against 42 ms)
KERNEL_ATTN_MAX_ROWS = 16
# a prefill chunk's iHC mixes run in kernels/hc_prefill.py when its rows are whole tiles of this many: the graph's mix
# (an fp32 matmul 8 columns wide, on the vector engine) was about 200 ms of a 2048-token chunk's 550 at TP32; two
# layers of a chunk on one core: 148.0 ms against 390.9
HC_KERNEL_TILE = 128
# a prefill chunk whose rows split evenly over the attention TP runs its layers sequence parallel (forward_sp): the
# iHC mixes and adds, the norms and the Engram gates on a rank's T / tp rows instead of every rank on all of them
PREFILL_SP = True


class HyperConnection(nn.Module):
    """One block's iHC (``attn_hc`` / ``ffn_hc``): fn [2 hc, hc H], base [2 hc], scale [2], all fp32."""

    def __init__(self, config: Hy4FlashConfig):
        super().__init__()
        self.config = config
        hc, h = config.hc_mult, config.hidden_size
        self.fn = nn.Parameter(torch.empty(2 * hc, hc * h, dtype=torch.float32), requires_grad=False)
        self.base = nn.Parameter(torch.empty(2 * hc, dtype=torch.float32), requires_grad=False)
        self.scale = nn.Parameter(torch.empty(2, dtype=torch.float32), requires_grad=False)
        for p in (self.fn, self.base, self.scale):
            set_weight_loader(p, weights.vector(torch.float32))
        # set by Hy4FlashGraph.prepare_kernels on a prefill graph's mixes
        self.prefill_kernel = False

    def prepare_prefill_kernel(self) -> None:
        """The prefill mix kernel's fn (kernels/hc_prefill.py), transposed in its bf16 part and the bf16 rest, as
        buffers so the compiled graph takes them as inputs."""
        fnT = self.fn.detach().t().contiguous()
        hi = fnT.to(torch.bfloat16)
        self.register_buffer("k_fn_hi", hi, persistent=False)
        self.register_buffer("k_fn_lo", (fnT - hi.float()).to(torch.bfloat16), persistent=False)
        self.prefill_kernel = True

    def forward(self, streams):
        c = self.config
        if self.prefill_kernel and streams.shape[0] % HC_KERNEL_TILE == 0 and can_run_kernel(streams):
            from sglang_neuron.backend.stack import wrap_nki
            from sglang_neuron.models.hy_v4_flash.kernels.hc_prefill import hc_mix_rows
            from sglang_neuron.utils.hardware_config import get_logical_nc_config

            kernel = wrap_nki(hc_mix_rows)[get_logical_nc_config()]
            return kernel(streams, self.k_fn_hi, self.k_fn_lo, self.base.view(1, -1), self.scale.view(1, -1),
                          eps=float(c.rms_norm_eps), hc_eps=float(c.hc_eps), hc_mag=float(c.hc_magnitude))
        return ops.hc_mix(streams, self.fn, self.base, self.scale, c.hc_mult, c.hc_magnitude, c.hc_eps,
                          c.rms_norm_eps)

    def weight_mappings(self, src: str, dst: str) -> dict:
        return {f"{dst}.fn": f"{src}.hc_fn", f"{dst}.base": f"{src}.hc_base", f"{dst}.scale": f"{src}.hc_scale"}


class DecoderLayer(nn.Module):
    def __init__(self, config: Hy4FlashConfig, layer_idx: int, phase: str, engram: Engram | None):
        super().__init__()
        self.layer_idx = layer_idx
        self.engram = engram
        self.attn_hc = HyperConnection(config)
        self.ffn_hc = HyperConnection(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config, layer_idx)
        self.mlp = LatentMoE(config, phase) if config.moe_layers[layer_idx] else DenseMLP(config)
        # set by Hy4FlashGraph.prepare_kernels on a decode graph's MoE layers and sliding layers
        self.decode_kernel = False
        self.attn_kernel = False

    def forward(self, streams, attend, ngrams, real=None, attend_half=None):
        if self.engram is not None:
            streams = self.engram(streams, ngrams)
        if self.attn_kernel and streams.shape[0] <= KERNEL_ATTN_MAX_ROWS and can_run_kernel(streams):
            # a sliding layer's mix, norm and attention up to its all-reduce in one kernel (kernels/attn_swa.py)
            partial, post = attend_half(streams, self.attn_hc, self.input_layernorm)
            streams = ops.hc_add(streams, post, self.self_attn.finish_half(partial))
        else:
            post, x = self.attn_hc(streams)
            streams = ops.hc_add(streams, post, attend(self.input_layernorm(x)))
        if self.decode_kernel and streams.shape[0] >= KERNEL_MOE_MIN_ROWS and can_run_kernel(streams):
            # the FFN block's mix, norm and MoE up to its all-reduce in one kernel (kernels/moe_half.py)
            partial, post = self.mlp.decode_half(streams, self.ffn_hc, self.post_attention_layernorm)
            return ops.hc_add(streams, post, self.mlp.finish_half(partial))
        post, x = self.ffn_hc(streams)
        return ops.hc_add(streams, post, self.mlp(self.post_attention_layernorm(x), real))

    def forward_sp(self, streams, attend, ngrams, real, group):
        """forward for a sequence-parallel prefill chunk: ``streams`` are this rank's T / tp rows; the attention and
        the MLP take the chunk's normed rows all-gathered (``attend`` returns this rank's partial before the
        all-reduce) and hand back their partials reduce-scattered, so the iHC mixes, the norms and the adds run on a
        rank's own rows."""
        if self.engram is not None:
            streams = self.engram(streams, ngrams, scatter=True)
        post, x = self.attn_hc(streams)
        a = neuron_collectives.all_gather(group, self.input_layernorm(x), dim=0)
        h = neuron_collectives.reduce_scatter(group, attend(a), dim=0)
        streams = ops.hc_add(streams, post, self.self_attn.post_norm(h))
        post, x = self.ffn_hc(streams)
        b = neuron_collectives.all_gather(group, self.post_attention_layernorm(x), dim=0)
        d = neuron_collectives.reduce_scatter(group, self.mlp.partial(b, real), dim=0)
        return ops.hc_add(streams, post, self.mlp.finish(d))

    def weight_mappings(self, src: str, dst: str) -> dict:
        m = {f"{dst}.input_layernorm.weight": f"{src}.input_layernorm.weight",
             f"{dst}.post_attention_layernorm.weight": f"{src}.post_attention_layernorm.weight"}
        m.update(self.attn_hc.weight_mappings(f"{src}.hc_attn_layer.hc_pre", f"{dst}.attn_hc"))
        m.update(self.ffn_hc.weight_mappings(f"{src}.hc_mlp_layer.hc_pre", f"{dst}.ffn_hc"))
        m.update(self.self_attn.weight_mappings(src, f"{dst}.self_attn"))
        m.update(self.mlp.weight_mappings(src, f"{dst}.mlp"))
        if self.engram is not None:
            m.update(self.engram.weight_mappings(src, f"{dst}.engram"))
        return m


# the graph whose per-slot state travels with each page (bind_state); both role graphs share one state
_PAGE_STATE_GRAPH = []


def _register_page_state(graph) -> None:
    """List ``graph``'s per-slot state with the pool's page side buffers (memory_pool.PAGE_SIDE_BUFFERS), so a PD
    transfer moves each page's IndexPool keys and token ids with its KV: a decode needs the prompt's group keys to
    select, the token keys of its last incomplete group to pool it, and the last token ids for the Engram n-grams. A
    platform without page side buffers registers nothing (an aggregated server needs none)."""
    try:
        from sglang_neuron.mem_cache import memory_pool
    except ImportError:
        return
    if not hasattr(memory_pool, "PAGE_SIDE_BUFFERS"):
        return
    _PAGE_STATE_GRAPH[:] = [graph]

    def provider(pool):
        if not _PAGE_STATE_GRAPH:
            return []
        blocks = int(pool.num_blocks)
        state = _PAGE_STATE_GRAPH[0].page_state()
        # the full pool's pages only: a hybrid SWA pool's window pool (the sliding layers) has fewer
        if state[-1][1].shape[0] != blocks * int(pool.page_size):
            return []
        return [(layer, t.view(blocks, t.shape[0] // blocks, *t.shape[1:])) for layer, t in state]

    provider.__name__ = "hy4_flash_page_state"
    if not any(getattr(p, "__name__", "") == provider.__name__ for p in memory_pool.PAGE_SIDE_BUFFERS):
        memory_pool.PAGE_SIDE_BUFFERS.append(provider)


class Hy4FlashGraph(nn.Module):
    """One role graph (``phase`` "prefill" or "decode")."""

    def __init__(self, config: Hy4FlashConfig, phase: str):
        super().__init__()
        if phase not in ("prefill", "decode"):
            raise ValueError(f"a role graph is a prefill or a decode, not {phase!r}")
        self.config = config
        self.phase = phase
        self.tp_group = get_attn_tp_group()
        self.lm_head_tp_group = group = groups.get_neuron_attn_tp_group()
        self.embed_tokens = VocabDimShardedEmbedding(config.vocab_size, config.hidden_size, dtype=DTYPE,
                                                     tp_group=group.device_group)
        engrams = {layer: Engram(config, i) for i, layer in enumerate(config.engram_layers)}
        self.layers = nn.ModuleList([DecoderLayer(config, i, phase, engrams.get(i))
                                     for i in range(config.num_hidden_layers)])
        hc, h = config.hc_mult, config.hidden_size
        self.hc_fn = nn.Parameter(torch.empty(hc, hc * h, dtype=torch.float32), requires_grad=False)
        self.hc_base = nn.Parameter(torch.empty(hc, dtype=torch.float32), requires_grad=False)
        self.hc_scale = nn.Parameter(torch.empty(1, dtype=torch.float32), requires_grad=False)
        for p in (self.hc_fn, self.hc_base, self.hc_scale):
            set_weight_loader(p, weights.vector(torch.float32))
        self.norm = RMSNorm(h, config.rms_norm_eps)
        # held [H, V / tp] (the matmul's layout): an [V / tp, H] weight is transposed on the device every call
        self.lm_head = ColumnParallelLinear(h, config.vocab_size, dtype=DTYPE, gather_output=True,
                                            tp_group=group.device_group, weight_layout="in_out")
        set_weight_loader(self.embed_tokens.weight,
                          dense_weights.vocab_rows_loader(self.embed_tokens.vocab_size_per_rank, h))
        rows = dense_weights.vocab_rows_loader(self.lm_head.out_features_per_rank, h)
        set_weight_loader(self.lm_head.weight, SafetensorsWeightLoader(
            transform=lambda slices, rank, rows=rows: rows.transform(slices, rank).t().contiguous()))
        # the runtime's layer contract (models/contract.declared_layer_kinds)
        self.layer_names = [config.layer_name(i) for i in range(config.num_hidden_layers)]
        self.sliding_windows = config.sliding_windows
        # bound by bind_kv_cache: each KV slot's token id, read by the Engram layers' n-grams
        self.token_history = None

    # -----------------------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def forward(self, input_ids, positions, attn_metadata, sampling_positions, rank):
        cfg = self.config
        ids = input_ids.to(torch.int64)
        hidden = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        streams = hidden.unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous()
        full = attn_metadata[self.layers[cfg.sparse_layer_ids[0]].self_attn.name]
        table, block = full["block_table_tensor"], int(full["block_size"])
        write_rows(self.token_history.view(-1, 1), ids.to(torch.int32).view(-1, 1), full["slot_mapping"])
        decode = self.phase == "decode"
        rows_table = torch.arange(ids.shape[0], device=ids.device) if decode else None
        ngrams = (ngram_tokens(self.token_history, ids, positions, table, block, rows_table, cfg.engram_max_ngram,
                               cfg.engram_pad_id) if cfg.engram_layers else None)
        prior = full["cached_seq_len"]
        # a prefill chunk's real rows: those up to its sampled (last real) one
        real = None if decode else torch.arange(ids.shape[0], device=ids.device) <= sampling_positions.reshape(())
        group = self.layers[0].self_attn.attn_tp_group
        tp = group.world_size
        if not decode and PREFILL_SP and tp > 1 and ids.shape[0] % tp == 0:
            return self._prefill_sp(streams, positions, attn_metadata, sampling_positions, ngrams, real, prior,
                                    group)
        for layer in self.layers:
            attn = layer.self_attn
            md = attn_metadata[attn.name]
            half = None
            if decode:
                attend = lambda x, a=attn, m=md: a.decode(x, positions, m)  # noqa: E731
                half = lambda st, hc, ln, a=attn, m=md: a.decode_half(st, positions, m, hc, ln)  # noqa: E731
            else:
                attend = lambda x, a=attn, m=md: a.prefill(x, positions, m, prior)  # noqa: E731
            streams = layer(streams, attend, ngrams, real, half)
        streams = streams.index_select(0, sampling_positions)
        return self._head(streams)

    def _head(self, streams):
        cfg = self.config
        hidden = ops.hc_head(streams, self.hc_fn, self.hc_base, self.hc_scale, cfg.hc_eps, cfg.rms_norm_eps)
        return self.lm_head(self.norm(hidden))

    def _prefill_sp(self, streams, positions, attn_metadata, sampling_positions, ngrams, real, prior, group):
        """The prefill's layers sequence parallel over the attention TP (DecoderLayer.forward_sp): each rank holds
        T / tp rows of the streams; the sampled row comes back from the rank that holds it."""
        tp, tokens = group.world_size, streams.shape[0]
        rows = tokens // tp
        rank = group.rank_in_group_tensor.reshape(1).to(torch.int64)
        streams = streams.view(tp, rows, *streams.shape[1:]).index_select(0, rank).view(rows, *streams.shape[1:])
        for layer in self.layers:
            attn = layer.self_attn
            md = attn_metadata[attn.name]
            attend = lambda x, a=attn, m=md: a.prefill(x, positions, m, prior, reduce=False)  # noqa: E731
            streams = layer.forward_sp(streams, attend, ngrams, real, group)
        # the sampled row from its rank (one rank holds it; the others add zeros)
        local = sampling_positions.to(torch.int64) - rank * rows
        here = ((local >= 0) & (local < rows)).to(streams.dtype)
        picked = streams.index_select(0, local.clamp(0, rows - 1)) * here.view(-1, 1, 1)
        return self._head(neuron_collectives.all_reduce(group, picked))

    # -----------------------------------------------------------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        return KVSpec(layers=[LayerSpec(name=layer.self_attn.name) for layer in self.layers])

    def bind_kv_cache(self, kv_caches: dict) -> None:
        """Bind each layer's K and V pool buffers ([blocks, 1, block, 288], bf16 or FP8) as token rows; the host
        allocates the per-slot state beside them once for both role graphs (bind_state), one row per slot of the full
        pool, which the sparse layers and the token history address."""
        for layer in self.layers:
            k, v = kv_caches[layer.self_attn.name]
            if v.dim() != 4 or v.shape[1] != 1 or k.numel() != v.numel():
                raise ValueError(f"Hy4-Flash keeps one KV head a rank in the pool, not {tuple(k.shape)}: launch with "
                                 "--tp-size equal to the config's 32 KV heads")
            # an FP8 pool's K is laid out for the platform's kernels ([blocks, 1, block / 2, 288, 2]); the pool moves
            # and zeroes whole blocks, so the graphs keep their own token rows inside each block, as in V
            layer.self_attn.k_cache = k.view(-1, v.shape[-1])
            layer.self_attn.v_cache = v.view(-1, v.shape[-1])
        sparse = self.layers[self.config.sparse_layer_ids[0]].self_attn
        self.pool_slots = int(sparse.k_cache.shape[0])
        self.pool_device = sparse.k_cache.device

    def bind_state(self, slots: int, device, shared: dict | None = None) -> dict:
        """Allocate (or, ``shared`` from the other role graph, reuse) the per-slot state."""
        state = shared if shared is not None else {}
        if "history" not in state:
            state["history"] = torch.zeros(slots, dtype=torch.int32, device=device)
        self.token_history = state["history"]
        for layer in self.layers:
            idx = layer.self_attn.indexer
            if idx is None:
                continue
            key = ("index", layer.layer_idx)
            if key not in state:
                state[key] = (torch.zeros(slots, INDEX_DIM, dtype=DTYPE, device=device),
                              torch.zeros(slots // INDEX_RATIO, INDEX_DIM, dtype=DTYPE, device=device))
            idx.token_keys, idx.group_keys = state[key]
        _register_page_state(self)
        return state

    def page_state(self) -> list:
        """(layer, tensor) of the per-slot state a PD prefill hands to its decode with each page: every sparse layer's
        token keys and group keys, then the token history. Slot s is row s of each, and a page is 128 slots."""
        out = []
        for layer in self.layers:
            idx = layer.self_attn.indexer
            if idx is not None:
                out += [(layer.layer_idx, idx.token_keys), (layer.layer_idx, idx.group_keys)]
        return out + [(0, self.token_history)]

    def hf_weight_mappings(self, rank: int) -> dict:
        lm = "model.embed_tokens.weight" if self.config.tie_word_embeddings else "lm_head.weight"
        m = {"embed_tokens.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight",
             "lm_head.weight": lm, "hc_fn": "model.hc_head.hc_head_fn", "hc_base": "model.hc_head.hc_head_base",
             "hc_scale": "model.hc_head.hc_head_scale"}
        for layer in self.layers:
            m.update(layer.weight_mappings(f"model.layers.{layer.layer_idx}", f"layers.{layer.layer_idx}"))
        return m

    def load_weights(self, checkpoint_path: str, device: torch.device) -> None:
        rank = self.tp_group.rank_in_group
        checkpoint = SafetensorsCheckpoint(checkpoint_path)
        state = checkpoint.load_sharded_pipelined(rank, self.tp_group.world_size, self, self.hf_weight_mappings(rank),
                                                  device).state_dict
        self.load_state_dict(state, strict=False, assign=True)
        self.bind_hashes()

    def prepare_kernels(self) -> None:
        """After the weights load: a decode graph's MoE layers take the MoE half kernel (kernels/moe_half.py) and its
        sliding layers the attention half kernel (kernels/attn_swa.py); a prefill graph's iHC mixes take
        kernels/hc_prefill.py."""
        if self.phase != "decode":
            for layer in self.layers:
                layer.attn_hc.prepare_prefill_kernel()
                layer.ffn_hc.prepare_prefill_kernel()
            return
        for layer in self.layers:
            if isinstance(layer.mlp, LatentMoE):
                layer.mlp.prepare_decode_kernel(layer.ffn_hc)
                layer.decode_kernel = True
            if layer.self_attn.sliding:
                layer.self_attn.prepare_decode_kernel(layer.attn_hc)
                layer.attn_kernel = True

    def bind_hashes(self) -> None:
        for layer in self.layers:
            if layer.engram is not None:
                layer.engram.bind_hash()
