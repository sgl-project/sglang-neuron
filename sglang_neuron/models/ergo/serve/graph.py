# SPDX-License-Identifier: Apache-2.0
"""The Ergo serving graphs of one rank: torch modules whose forward calls the hardware-validated NKI kernels through
``wrap_nki`` (serve/kernels.py), one per phase of the aggregated server.

``ErgoPrefillGraph``: the prefill's programs, one compiled graph each, which the runtime launches one after another
for a 16384-token chunk of one request (runtime.ErgoRuntime.run_prefill):

- a segment call: kernels/layer.ergo_segment (serve=True) over 4 layers, writing their K / V into the decode caches in
  place (the global layers' into the request's page of the chunk, ``ergo_ptab``; the local rings into its row's
  ring; the local layers' tails checkpoint into the page-attached tails pool at the chunk's page, after reading the
  previous chunk's at its page). The layer base is the run-time rinfo row's L0 and every per-segment tensor (the 21
  operands: leading-dim views of the whole-model stacks; the dense slices or their zero stand-in) is an input, so one
  graph serves segment 0 (dense first) and one serves segments 1..15, per prior tier CT (the shape of the
  ``ergo_tier`` input, [CT + 1]) and chunk size T (the RoPE rows' shape, [T / 16, 64]: 16384, 8192 for the small
  program, chunk 0 of a short prompt at CT 0, or 4096 for the resume program, a span from any 1024-aligned position
  at the resume tier); the tails pool, like the caches, is one buffer every segment call shares;
- the first-token call: decode/first.ergo_first_token on the last segment's rows, the greedy token after the chunk,
  which SGLang keeps only after a prompt's last chunk.

``ErgoDecodeGraph``: one step of R requests x 1 token (R the batch bucket, static). The batch's tokens arrive on the
device (the platform's decode token I/O); each rank looks up those in its vocabulary shard of the embedding, an
all-reduce over the 128 ranks gives every rank every row (the GLM-5.2 decode graph's embedding), and rank (d, j) takes
rows Tr j .. Tr j + Tr - 1 of the Bp = 8 Tr-row step block (layout.step_tr: the smallest block holding the bucket's R
rows, so every collective and row pass of the step moves Bp rows, not 128). decode/step.ergo_dec_step runs layers
0..63 with the device head over the paged stores (``ergo_ptab`` [R MAXC, 1], static NS = MAXC x 1024) and returns each request's greedy id.

Both graphs hold the same weights (serve/weights.ErgoWeights: whole-model device stacks; a segment's operands are
their leading-dim views, passed to the segment calls as inputs) and the same caches (serve/pools.allocate_caches),
registered as buffers once the host loads them; the caches (and, in the prefill graph, the tails pool) are written in
place, which the warm-up proves for every program."""
from __future__ import annotations

import logging

import torch
from torch import nn

from sglang_neuron.models.ergo.serve import layout as L

logger = logging.getLogger(__name__)

CACHE_KEYS = ("kst", "vst", "kr", "vr")
# the prefill graph's caches: the decode's and the page-attached tails pool, which only the prefill segments write
PREFILL_CACHE_KEYS = CACHE_KEYS + ("tails",)


class _NoLmHead(nn.Module):
    """The LM head is the kernels' (first-token / step head); ModelHost sets ``gather_output`` on a graph's head."""

    gather_output = False


class _ErgoGraph(nn.Module):
    """What both phase graphs share: the platform's model-graph interface and the bound weights and caches."""

    # the kernels select the greedy token on the device: ModelHost runs the graph without the device sampler
    samples_in_forward = True
    sampler_modes = ("greedy",)

    def __init__(self, config, dims, rank: int):
        super().__init__()
        self.config, self.dims, self.rank = config, dims, int(rank)
        self.lm_head = _NoLmHead()
        # the layers the graph declares to the model contract: the kernels' own attention, no SGLang metadata layer
        n = int(config.num_hidden_layers)
        self.layer_names = [f"model.layers.{i}.self_attn" for i in range(n)]
        self.sliding_windows = [None] * n
        self.weights = None
        self.caches = None
        self.geo = None

    def get_kv_spec(self):
        from sglang_neuron.models.ergo.serve.pools import accounting_kv_spec

        return accounting_kv_spec()

    def bind_kv_cache(self, caches: dict) -> None:
        """No layer reads SGLang's pool (``get_kv_spec``): the caches are the model's own (``bind_caches``)."""
        if caches:
            raise ValueError(f"the Ergo graphs read no SGLang KV layer, but were handed {sorted(caches)}")

    def _buffer(self, name: str, tensor) -> None:
        self.register_buffer(name, tensor, persistent=False)

    def bind_weights(self, weights) -> None:
        self.weights = weights
        self._buffer("_final_norm", weights.final_norm)
        self._buffer("_w_head", weights.w_head)
        self._buffer("_bones", torch.from_numpy(L.bones()).to(weights.d_up.device))

    # the caches this graph reads and writes in place
    cache_keys = CACHE_KEYS

    def bind_caches(self, caches: dict, geo) -> None:
        self.caches, self.geo = caches, geo
        for key in self.cache_keys:
            self._buffer(f"_cache_{key}", caches[key])

    def _cache_buffers(self) -> dict:
        return {key: getattr(self, f"_cache_{key}") for key in self.cache_keys}

    def in_place_targets(self) -> dict:
        if self.caches is None:
            raise RuntimeError("the Ergo caches are not allocated: SGLang builds them with the pools "
                               "(serve/pools.configure_kv_cache), before the first step")
        return {key: self.caches[key] for key in self.cache_keys}

    def load_weights(self, path: str, device) -> None:  # pragma: no cover - the host loads once for both graphs
        raise RuntimeError("the Ergo host loads the weights once and binds them into both graphs "
                           "(ErgoForCausalLM.load_weights)")


class ErgoPrefillGraph(_ErgoGraph):
    """The prefill's programs (the module docstring): one compiled graph per program, picked by the call's inputs."""

    # the segments write the page-attached tails pool too (every program but the first token; the runtime proves each
    # program's own share, runtime.ErgoRuntime._program_targets)
    cache_keys = PREFILL_CACHE_KEYS

    def segment_inputs(self, s: int) -> dict:
        """Segment s's per-segment inputs: its 21 operands (leading-dim views [4 s, 4 s + 4) of the whole-model
        stacks) and layer 0's dense slices or the zero stand-in."""
        w = self.weights
        out = {f"ergo_w_{name}": view for name, view in zip(_stacked(), w.segment(s))}
        out["ergo_d_up"], out["ergo_d_dn"] = (w.d_up, w.d_dn) if s == 0 else w.d_zero
        return out

    def forward(self, ergo_h, ergo_rinfo, ergo_cos=None, ergo_sin=None, ergo_ptab=None, ergo_tier=None,
                ergo_d_up=None, ergo_d_dn=None, **ergo_w):
        """A segment call (``ergo_cos`` given): ergo_h [128, H] fp32 rows in, ergo_rinfo [1, 8] int32 (the segment's
        row: its L0 is the run-time layer base), ergo_cos / ergo_sin [1024, 64], ergo_ptab [prefill_ptab_rows, 1] int32
        (the request's page table, padded with page 0: chunk c's tails are written at page ptab[c], the previous
        chunk's read at ptab[c - 1]), ergo_tier [CT + 1] (only its shape is read) and the ergo_w_<key> operands; the
        chunk size T = 16 x ergo_cos rows (the small program: [512, 64], T = 8192, rows 64.. of ergo_h padding);
        dense_first is read from ergo_d_up's shape (layer 0's slice, not the [128, 128] stand-in). Returns {"rows":
        [128, H] fp32, "flag": [1, 1] int32 (the routes the MoE capacity clamp left out, the most of the segment's
        layers)}.

        The first-token call (``ergo_cos`` None): ergo_h the last segment's rows, ergo_rinfo the last segment's row.
        Returns {"token_ids": [1] int32}, the greedy token after the chunk."""
        from sglang_neuron.models.ergo.serve import kernels

        if ergo_cos is None:
            ids = kernels.first_token(ergo_h, ergo_rinfo, self._final_norm, self._w_head, self._bones,
                                      eps=self.dims.rms_eps)
            if isinstance(ids, (tuple, list)):
                ids = ids[0]
            return {"token_ids": ids.reshape(-1)[0:1].to(torch.int32)}
        weights = [ergo_w[f"ergo_w_{name}"] for name in _stacked()]
        dense_first = tuple(ergo_d_up.shape) != (128, 128)
        ct, safe = L.tier_parts(int(ergo_tier.shape[0]) - 1)
        out = kernels.segment(ergo_h, ergo_rinfo, ergo_cos, ergo_sin, weights, ergo_d_up, ergo_d_dn,
                              self._cache_buffers(), ergo_ptab, dense_first=dense_first,
                              ct=ct, rsf=self.dims.routed_scaling, eps=self.dims.rms_eps,
                              T=L.DEVICES * int(ergo_cos.shape[0]), safe=safe)
        # the caches and the tails pool alias their inputs (written in place): the rows are read, and the flag (the
        # routes the MoE capacity clamp left out, kernels/moe_device.py) by the runtime's drop watch
        return {"rows": out[0], "flag": out[1]}


class ErgoDecodeGraph(_ErgoGraph):
    """One step of the batch's requests (the module docstring)."""

    def __init__(self, config, dims, rank: int):
        super().__init__(config, dims, rank)
        d, j = L.rank_coords(self.rank)
        # every factory names device="cpu": the host builds graphs under a meta-device context
        self.register_buffer("_rinfo", torch.tensor([[d, j, 0, 0]], dtype=torch.int32, device="cpu"),
                             persistent=False)
        self._pos_j = int(j)        # this rank's rows of a step block: Tr j .. Tr j + Tr - 1
        # j as data, not a constant of the trace: every rank must compile the same program (SPMD check)
        self.register_buffer("_pos_j_t", torch.tensor([int(j)], dtype=torch.int64, device="cpu"), persistent=False)
        tcol, cbias = L.decode_consts(1)
        self.register_buffer("_tcol", torch.from_numpy(tcol).to("cpu"), persistent=False)
        self.register_buffer("_cbias", torch.from_numpy(cbias).to("cpu"), persistent=False)

    def bind_weights(self, weights) -> None:
        super().bind_weights(weights)
        self._buffer("_d_up", weights.d_up)
        self._buffer("_d_dn", weights.d_dn)
        for name in _stacked():     # the decode step's routed experts: expert-TP ones when configured
            self._buffer(f"_w_{name}", weights.decode_stack(name))
        self._buffer("_emb_pad", weights.emb_pad)
        shard = int(weights.emb_pad.shape[0]) - 1
        self.vocab_shard = shard
        self._buffer("_vocab_lo", torch.tensor(self.rank * shard, dtype=torch.int64).to(weights.emb_pad.device))

    def forward(self, input_ids, positions, attn_metadata=None, sampling_positions=None, rank=None, *, ergo_am,
                ergo_kdst, ergo_ridx, ergo_gslot, ergo_own, ergo_lsrc, ergo_cos, ergo_sin, ergo_rpos, ergo_ptab):
        from sglang_neuron.models.ergo.serve import kernels
        from sglang_neuron.parallel import collectives
        from sglang_neuron.parallel.groups import get_neuron_attn_tp_group

        ids = input_ids.reshape(-1).to(torch.int64)
        rows = int(ids.shape[0])
        # 1. the batch's embedding rows: this rank's shard's rows of the batch's tokens, all-reduced over the world
        local = ids - self._vocab_lo
        inside = (local >= 0) & (local < self.vocab_shard)
        emb = self._emb_pad.index_select(0, torch.where(inside, local + 1, torch.zeros_like(local)))
        emb = collectives.all_reduce(get_neuron_attn_tp_group(), emb)
        # 2. the bucket's step block of Bp = 8 Tr rows (request i at row i), this rank's rows Tr j .. Tr j + Tr - 1
        h = own_block_rows(emb, self._pos_j_t)
        meta = {"am": ergo_am, "kdst": ergo_kdst, "ridx": ergo_ridx, "gslot": ergo_gslot, "own": ergo_own,
                "lsrc": ergo_lsrc, "cos": ergo_cos, "sin": ergo_sin, "rpos": ergo_rpos, "ptab": ergo_ptab}
        consts = {"tcol": self._tcol, "cbias": self._cbias, "bones": self._bones}
        stacks = [getattr(self, f"_w_{name}") for name in _stacked()]
        out = kernels.decode_step(h, self._rinfo, meta, consts, stacks, self._d_up, self._d_dn,
                                  self._cache_buffers(), self._final_norm, self._w_head, rows=rows, ns=self.geo.ns,
                                  rsf=self.dims.routed_scaling, eps=self.dims.rms_eps,
                                  moe_tp=L.decode_moe() == "tp")
        # (rows, flag, ids [rows, 1], kst, vst, kr, vr): the caches alias their inputs
        return {"token_ids": out[2].reshape(-1)[:rows].to(torch.int32)}


def own_block_rows(emb, j: int):
    """Rows Tr j .. Tr j + Tr - 1 of the step block of the batch's rows ``emb`` [rows, H] (request i at row i, zero
    padding rows to Bp = 8 Tr, layout.step_tr): a rank's h input of the step."""
    rows = int(emb.shape[0])
    tr = L.step_tr(rows)
    bp = L.POSITIONS * tr
    if rows < bp:
        emb = torch.cat([emb, torch.zeros((bp - rows, emb.shape[1]), dtype=emb.dtype, device=emb.device)])
    if isinstance(j, int):
        return emb[tr * j:tr * (j + 1)].contiguous()
    idx = torch.arange(tr, dtype=torch.int64, device=emb.device) + j.to(emb.device) * tr
    return emb.index_select(0, idx).contiguous()


def _stacked() -> tuple:
    from sglang_neuron.models.ergo.serve.weights import STACKED

    return STACKED
