# Ergo on Neuron

Ergo (`ErgoForCausalLM`, the MXFP4 checkpoint [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo)) is a
64-layer MoE model: 16 groups of three sliding-window (512-token) attention layers and one global attention layer,
GQA with 64 query and 8 KV heads of 128, 256 ReLU² routed experts with top-8 sigmoid routing, a shared expert and one
leading dense block, and a context of up to 1,048,576 tokens. It is served on Trainium3, one trn3.48xlarge per server:
`--tp-size 128` at one rank per physical NeuronCore (LNC1, the kernels' 16 devices x 8 ranks), greedy sampling only.
Three deployments are served:

- **Aggregated**: one server, prefill and decode in one process group.
- **P/D**: a prefill node and a decode node of the same geometry, the KV moved over NIXL (LIBFABRIC over EFA)
  ([P/D](#pd)). Several prefill and decode nodes can sit behind one balancer.
- **Cross-node prefill**: one prompt's prefill split by layers over 2 or more prefill nodes, for long-context
  time to first token ([Cross-node prefill](#cross-node-prefill)).

Ergo follows the GLM-5.2 route: model-owned caches under an accounting KV pool, a custom `NeuronModelRuntime`
(`sglang_neuron/models/ergo/serve/runtime.py`), and torch graphs (`serve/graph.py`) that call Ergo's own NKI kernels
(`kernels/`, `decode/`) through `backend.stack.wrap_nki`. The model is in `sglang_neuron/models/ergo/`; its design notes
sit next to the code: [the paged KV](../../sglang_neuron/models/ergo/serve/PAGING.md), [the cross-node prefill](../../sglang_neuron/models/ergo/serve/XNODE_PREFILL.md) and
[the decode step](../../sglang_neuron/models/ergo/decode/DESIGN.md). The [example](../../examples/ergo/) has the aggregated server and a P/D pair
as scripts.

## Packing the weights

The server reads its weights from a pack, not from the checkpoint's safetensors. `pack_model.py` writes it once per
checkpoint. It packs the Hugging Face checkpoints `Amazon-FMR/Ergo` (MXFP4 routed experts, the one served by
default) and `Amazon-FMR/Ergo-bf16`; the pre-quantized `Amazon-FMR/Ergo-mxfp8` is refused (pack the bf16 one for
MXFP8 experts):

```bash
huggingface-cli download Amazon-FMR/Ergo --local-dir $CKPT_DIR
python -m sglang_neuron.models.ergo.pack_model --ckpt $CKPT_DIR --out $PACK_DIR \
    [--layers 0-63] [--placement placement.json] [--workers 32] [--only layers,head,emb]
```

The routed experts are packed by a pool of `--workers` processes that receive each layer's expert tensors through
shared memory (`/dev/shm`). In a container, run `pack_model` with `docker run --ipc=host`, or a `--shm-size` with room
for one layer's expert tensors (about 9 GB for `Amazon-FMR/Ergo`): Docker's default 64 MB `/dev/shm` fails the first
MoE layer with `unable to allocate shared memory`.
Packing `Amazon-FMR/Ergo` with `--workers 64` takes about 50 s a layer.

- `L00..L63/`: each layer's per-rank operands (`sglang_neuron/models/ergo/pack_layout.py` lists the keys and shapes). Attention, shared expert
  and dense FFN weights stay bf16. The routed experts are MXFP8 from `Amazon-FMR/Ergo-bf16` (requantized by
  `pack.py`), or MXFP4 as stored from `Amazon-FMR/Ergo` (half the expert bytes; `pack_meta.json` records which).
- `head/`: `final_norm.npy` and `w_r<rank>.npy`, rank r's vocabulary rows of the LM head, transposed.
- `emb/`: `e_r<rank>.npy`, rank r's vocabulary rows of the embedding (fp32).
- `--placement`: an expert-to-device placement per layer (16 experts a device). The default is experts 16 d .. 16 d +
  15 on device d. Any placement is a lossless permutation.
- `--base <pack>`: repack only the routed experts and hard-link everything else from an existing pack.

A PD decode node runs its routed experts expert-TP (every expert split over the 128 ranks; [Decode](#decode)). Its
pack is a repack of the prefill pack (a byte permutation, hard-linking every unchanged file):

```bash
python -m sglang_neuron.models.ergo.pack_dec --src $PACK_DIR --dst $DECODE_PACK_DIR
```

## Launch

The commands below run inside the container ([container guide](../guides/container.md), [examples/README.md](../../examples/README.md#start-the-image)),
with the checkpoint, the packs and a persistent compile cache (`TORCH_NEURONX_NEFF_CACHE_DIR`,
`TORCH_NEURONX_HLO_CACHE_DIR`) on mounts; the [example](../../examples/ergo/) scripts set these. The first start compiles
the role's programs (about 13 minutes for the aggregated server below); later starts load them from the cache.

Aggregated:

```bash
SGLANG_NEURON_ERGO_PACK=$PACK_DIR \
python -m sglang.launch_server --model-path $CKPT_DIR \
    --tp-size 128 --chunked-prefill-size 16384 --radix-cache-backend neuron-chunk \
    --max-running-requests 4 --context-length 131072 \
    --host 0.0.0.0 --port 30000
```

- `--max-running-requests` is the number of cache slots NSLOT (1..128). Slot g is SGLang request row g + 1.
- `--context-length` sizes the caches (at most 1,048,576) and decides which prefill prior tiers are compiled.
- SGLang's KV page is one 16384-token chunk (`launch.kv_page_size`). `--max-total-tokens` is (NSLOT x ceil(context /
  16384) + 2) x 16384: every slot at the full context, plus the two spare pages SGLang's admission check needs
  (`layout.HEADROOM_PAGES`). The launch sets it and refuses any other value.
- The prefix cache is on, on the chunk-keyed tree ([Prefix cache](#prefix-cache-and-hicache)). Launch with
  `--disable-radix-cache` to run without it.

`launch.apply_defaults` fills in what the kernels fix when the launch leaves it unset: `--chunked-prefill-size
16384`, `--max-total-tokens`, the radix backend `neuron-chunk`, the decode batch buckets (`--cuda-graph-bs-decode`:
NSLOT on an aggregated server, the powers of two below it too on a PD decode, written into the resolved
`--cuda-graph-config` as well), `--disaggregation-decode-extra-slots 0` on a decode, the expert-TP decode MoE on a
decode with a decode pack, the resume and small prefill programs where the [HBM budget](#hbm-budget) has room,
`TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=10800` (a decode step compiles for longer than the default lock), and SGLang's
PD bootstrap and waiting timeouts at 1800 s on a PD role (a 1M prompt queued behind two others passes the 300 s
default). `launch.launch_problems` refuses every launch the kernels do not serve and names the flag to change.

### Environment

| Variable | Default | Meaning |
|---|---|---|
| `SGLANG_NEURON_ERGO_PACK` | required | The pack `pack_model.py` wrote. |
| `SGLANG_NEURON_ERGO_DECODE_PACK` | unset | The expert-TP decode pack `pack_dec.py` wrote (PD decode). |
| `SGLANG_NEURON_ERGO_DECODE_MOE` | `tp` on a decode with a decode pack and at most 32 slots, else `ep` | The decode step's routed experts: `ep` (EP16 x TP8, the prefill pack's layout) or `tp` (expert-TP). |
| `SGLANG_NEURON_ERGO_RESUME` | set by the launch | `1`: the resume program ([below](#resume-program-and-partial-pages)). |
| `SGLANG_NEURON_ERGO_PARTIAL_PAGES` | 4 x slots, at least 8 (with the resume program and the radix cache) | Partial-page entries kept beside the radix tree. `0`: none. |
| `SGLANG_NEURON_ERGO_SMALL_PREFILL` | set by the launch | `1`: the small T = 8192 program for short cold prompts. Off whenever the resume program is on (its 8192 span at offset 0 is the same program). |
| `SGLANG_NEURON_ERGO_PD_EARLY_SEND` | `1` | PD prefill: post the last page and ring to the decode segment by segment while the last forward runs. |
| `SGLANG_NEURON_ERGO_MOE_RECOVER` | `1` | Rerun a prompt whose prefill MoE dropped routes as safe spans ([below](#moe-capacity)). `0`: log only. |
| `SGLANG_NEURON_ERGO_XNODE*` | unset | Cross-node prefill ([below](#cross-node-prefill)). |
| `SGLANG_NEURON_ERGO_PD_CHECKSUM` | unset | Debug: a directory; both PD roles checksum every 256 KiB item a request moved (`pd/checksum.py`, compared with `checksum.compare`). |
| `SGLANG_NEURON_ERGO_FORCE_SLOT` | unset | Debug: every request takes this cache slot when it is free. |

[The configuration reference](../guides/reference-configuration.md) lists them all with their full semantics.

## What runs

| Phase | Graph | Programs per forward |
|---|---|---|
| prefill (one request, one 16384-token chunk) | `ErgoPrefillGraph` | 17: segment 0 (the dense-first program of the chunk's prior tier), segments 1..15 on one shared segment-n program, then the first token |
| prefill (a resume span of 2048 / 4096 / 8192 tokens) | the same graph | 17, on the span's programs |
| decode (R requests x 1 token) | `ErgoDecodeGraph`, one per batch bucket | 1: `ergo_dec_step`, layers 0..63 and the device LM head |

**Prefill.** A forward is one request's 16384-token chunk run as 16 segment programs of 4 layers (attention CP16 x
TP8; MoE EP16 x TP8 with MX routed experts), each launched through the platform's `_submit` with the program-switch
fence between programs. Chunk c reads the prior chunks from its page table at the smallest compiled prior tier >= c
(`layout.TIERS` = 1, 4, 16, 64; a 1M context compiles all four). A rank's 128 embedding rows are gathered on the host
from the pack's `emb/` shards (`layout.EmbeddingShards`, read with `preadv`); a device lookup would all-reduce the
chunk's 512 MB of rows. A chunk that does not end its prompt launches no first-token program.

**Decode.** The batch's tokens arrive through the platform's decode token I/O and are looked up in each rank's `emb`
shard on the device. The host builds the step's tables (slot tables, page tables `[R x MAXC]`, store and ring rows of
the new tokens, RoPE rows, ring positions); nothing is read back. The heads select the greedy token on the device.
The decode step in detail: [its design note](../../sglang_neuron/models/ergo/decode/DESIGN.md).

**Weights** load once into whole-model `[64, ...]` device stacks (`serve/weights.py`, one layer at a time through
`pack_layout.layer_operands`); each prefill segment's operands are leading-dim views of the same stacks.

**KV** (design: [the paged KV](../../sglang_neuron/models/ergo/serve/PAGING.md)), a rank, bf16:

- `kst` / `vst` `[16, NPAGE, 1024, 128]`: the 16 global layers' stores, paged. An SGLang page (16384 tokens) is
  exactly one 1024-row block on every rank, so SGLang page id P is block P of every rank's stores. Page 0 is SGLang's
  reserved padding page: the write sink and the pad entry of every page table, never handed out
  (`pools.check_allocator` checks it at start).
- `tails` `[48, NPAGE, 2, 512, 128]`: page-attached checkpoints of the 48 local (sliding-window) layers, so a page
  holds everything a later chunk needs to resume from it. Prefill roles only.
- `kr` / `vr` `[48, RPD, 1024, 128]`: each request row's local-layer ring, on device g % 16 at ring slot g // 16.
- A rank holds 20 MiB a page on a prefill (8 MiB of stores, 12 MiB of tails), 8 MiB on a PD decode, plus the rings.
  The `[ergo] caches` log line shows the geometry.

SGLang's pool is an accounting pool over the same page ids (no graph reads its buffers); a slot fence on the request
pool keeps a row's ring from being reused while a step still reads it.

## P/D

A prefill node and a decode node, each `--tp-size 128` with the same geometry, pair over NIXL. Each node sizes its own
caches with its own `--max-running-requests` and `--context-length`; a request's slot on one node has no relation to
its slot on the other.

Decode node:

```bash
SGLANG_NEURON_ERGO_PACK=$PACK_DIR SGLANG_NEURON_ERGO_DECODE_PACK=$DECODE_PACK_DIR \
python -m sglang.launch_server --model-path $CKPT_DIR \
    --disaggregation-mode decode --disaggregation-transfer-backend nixl \
    --tp-size 128 --max-running-requests 8 --context-length 131072 \
    --host 0.0.0.0 --port 30000
```

Prefill node:

```bash
SGLANG_NEURON_ERGO_PACK=$PACK_DIR \
python -m sglang.launch_server --model-path $CKPT_DIR \
    --disaggregation-mode prefill --disaggregation-transfer-backend nixl \
    --tp-size 128 --radix-cache-backend neuron-chunk \
    --max-running-requests 4 --context-length 131072 \
    --disaggregation-bootstrap-port 8998 --host 0.0.0.0 --port 30000
```

Balancer (repeat `--prefill` / `--decode` for more nodes):

```bash
python -m sglang_neuron.disaggregation.balancer --prefill http://<prefill-ip>:30000 --bootstrap-port 8998 \
    --decode http://<decode-ip>:30000 --port 8000
```

- Each role builds and warms only its own phase: the prefill programs on a prefill node, `ergo_dec_step` on a decode.
- A decode runs with `--disaggregation-decode-extra-slots 0` (every request row is a cache slot) and without HiCache.
  `--disaggregation-transfer-backend fake` runs a decode alone, over whatever its caches hold (a smoke test).
- `--optimistic-prefill-attempts 1` on the prefill cuts the bootstrap wait before a forward (~50 ms to ~16 ms).
- The first token is upstream's: the prefill's last forward returns it in the room's metadata, and the decode's first
  step reads it from there.
- A decode restarted under a live prefill leaves the prefill's NIXL peers stale: restart the prefill after the decode.

### The KV handoff (`pd/`)

Both roles register the model's caches as their NIXL regions (`serve/pools.pd_regions`): 128 entries, one per layer of
`kst`, `vst`, `kr` and `vr`, each item 256 KiB (a store page block or a ring slot). The tails are never sent (the
decode never reads them). The pools publish an `sglang-neuron:ergo` layout with their geometry, so a peer that is not
Ergo of the same layout is refused at registration. `pd/placement.py` is the pure placement logic, `pd/handoff.py` the
hooks that `sglang_patches/kernel_kv_handoff` pins.

- **Pages go page to page.** Prefill rank r sends to decode rank r: for each of the 32 store entries, the prefill's
  page of chunk k to the decode's page of chunk k, with pages consecutive on both sides merged into one descriptor
  (8 MiB a page a rank, 1.07 GB a page over the node). Each chunk's page goes with that chunk's send; earlier pages
  overlap the later chunks' prefill.
- **The ring goes across ranks.** Slot g's ring lives on device g % 16 on either node, so it goes from prefill rank
  (g_p % 16, j) to decode rank (g_d % 16, j), with the prompt's last page. To make that possible each decode rank
  (d, j) registers with all 16 prefill ranks of its KV head j, and each prefill rank serves the 16 decode ranks of its
  head; `send_kvcache` writes only the runs `placement.send_runs` places.
- **Destinations name the slot and the pages.** The decode publishes `encode_destination(g_d, P', last)` for each
  chunk's page. The prefill finds its own slot from the room's request (`handoff.ring_slot`), never from the page:
  a page the radix tree shares may have been computed by another request.
- **Per-segment send** (`pd/early_send.py`, on by default). Segment s is the only writer of global layer 4 s + 3's
  store block and of local layers 4 s .. 4 s + 2's ring rows. For the forward holding a prompt's last page the runtime
  posts each retired segment's entries while later segments run, so the send after the forward has almost nothing left.
- **Sends use NIXL's unprepared path** (`initialize_xfer` with descriptors from both sides' registered addresses):
  the stores and the rings differ in item count, which upstream's prepared lists cannot express.
- **Decode prefix cache** (opt-in, `--disaggregation-decode-enable-radix-cache`, on the chunk-keyed tree). The decode
  keeps the whole prompt pages the prefill sent for finished requests and matches new prompts against them, so the
  prefill sends only the pages past the hit plus the ring. A hit never covers the page of the prompt's last token
  (`chunk_keyed_tree.set_decode_tail_tokens(1)`), since that page's send carries the ring. With a fast EFA link it
  saves bytes but not TTFT, and it costs a few ms of decode host time, so it is off by default.

The handoff is bit-exact: with `SGLANG_NEURON_ERGO_PD_CHECKSUM` every 256 KiB item the prefill wrote equals what the
decode holds before its first step, including rings moved across devices and pages sent during the forward.

## Prefix cache and HiCache

```bash
# radix (the default when the radix cache is on)
    --radix-cache-backend neuron-chunk
# + the host tier: whole pages (stores and tails) backed up to pinned host memory
    --radix-cache-backend neuron-chunk --enable-hierarchical-cache --hicache-size <GB a rank>
```

`--hicache-size` is per rank (128 ranks pin 128 x that); a host page is 20 MiB a rank. The platform sets
`--hicache-io-backend direct --hicache-mem-layout layer_first`. Both run on the aggregated server and the PD prefill.

- **The tree** is the platform's chunk-keyed radix tree (`mem_cache/chunk_keyed_tree.py`): its page is the 16384-token
  chunk, so a match is whole pages and a hit's prefill starts on the chunk grid.
- **Only pages a prompt fills are keyed** (`insert_cap`, `layout.cacheable_tokens`): those were written by the prompt's
  prefill with complete store rows and tails checkpoints. A partial last page and every page a decode writes are never
  keyed. SGLang's default tree would key them, so the launch refuses any other backend.
- **A hit shares pages by reference**: the request's page table names the cached pages and the next chunk reads the
  previous page's tails checkpoint. No copy.
- **The last chunk always runs** (a match stops at least one token short, floored to the page): it rebuilds the
  request's ring and gives the first token.
- **Decode never writes a shared page**: it appends at positions >= the prompt length, in the request's own last page.
- **HiCache** (`serve/hicache.py`): the Ergo host pool is the platform's `NeuronPagedHostPool` over a page's 80 regions
  (`kst` 16 layers, `vst` 16, `tails` 48). Backups wait for the graphs launched before them; a load-back lands before
  the forward that reads it. Page 0 never moves.

### Resume program and partial pages

Multi-turn sessions append a few thousand tokens to a long prompt. Rerunning a whole 16384-token chunk for them costs
~0.9 s; the resume program makes a turn's prefill scale with its new tokens instead.

- **The resume program** (`kernels/layer.py`, `ergo_segment(serve=True, resume=True)`) runs a span of T_r = 2048, 4096
  or 8192 tokens from any offset o with o % 1024 == 0 (`layout.RESUME_TS`). `layout.prefill_plan` picks the smallest
  span that holds the forward's work, else the 16384-token chunk programs. The caches keep the 16384 layout: each
  device writes the span's rows into its own block of the right page, and the local layers' halo, tails checkpoints
  and ring come from one head-group gather. The global prior is every page of the span's resume tier, masked at o; the
  tiers (`layout.resume_tiers`) are the context's pages and, past 8 pages, 8 as well, so a short prompt on a 1M server
  does not stage 64 pages.
- **Copy-on-write in the kernel.** A span resuming inside a page that another request owns first copies that page's
  blocks below o into the request's own page, then reads the chunk from it.
- **Partial pages** (`mem_cache/partial_pages.py`). At release, a prompt's partial last page (its whole 1024-token
  blocks) is offered to entries keyed under its whole pages. Entries own their pages, count as evictable and are
  evicted first under pressure (`SGLANG_NEURON_PARTIAL_EVICT_LAST` changes the order). SGLang's match stays whole
  pages; the tree looks the entry up at the forward's allocation and hands the hit to the runtime
  (`partial_pages.PENDING`), which resumes past it with the entry's page as the copy source. `cached_tokens` counts
  it, so hits are multiples of 1024.
- With the resume program the small program is off: its 8192 span at offset 0 is the same program, bit for bit.

### Numerical independence

The kernels keep a token's numerics close to independent of where it is computed: its decode batch row, its offset in
a chunk or span, the program (chunk or resume span), or what pads the chunk after it. The chunk and span programs
agree to within numerical tolerance, not bit for bit in every case, so a prefix hit, a partial-page resume or a P/D
handoff decodes as a cold aggregated run does up to that tolerance; greedy text can diverge late on some prompts
(one 27K-token prompt computed wholly on the 2048-token safe spans first differed from its chunk-program run a few
dozen tokens into the answer, both answers correct). The kernels get there by:

- summing collective partials in a fixed rank order (`kernels/fixed_order.py`: an all-to-all or all-gather of the
  partials as bytes, then a rank-order sum) instead of ring reduce-scatters and all-reduces, whose order follows a
  row's or slot's position (o_proj, shared expert, dense FFN, the MoE's expert sums of squares);
- running a resume span's attention as the chunk program's calls for the 1024-aligned block holding its rows;
- `attention_cte` flags set by Ergo (`kernels/attn_block.py`): Scalar-engine exp, per-tile row sums summed in tile
  order, and pinned engines, so the same call gives the same bytes in every program.

These cost ~1.5 % on a 16384 chunk, 1.5-4 % on a decode step and 5-8 % on a 4096 span. Compile-time flags restore the
cheaper forms (`ERGO_RING_REDUCE=1`, `ERGO_RESUME_ALIGN=0`, `ERGO_ATTN_NO_VEXP=0`, `ERGO_ATTN_EXP_CHAIN=1`,
`ERGO_ATTN_PIN_ENGINES=0`, `ERGO_MOE_SS_ALLREDUCE=1`) at the price of placement-dependent rounding.

### MoE capacity

The prefill MoE has a fixed slot capacity a device; a pathological prompt (a long run of one repeated token) can route
more tokens to one device than it holds, and the excess routes are dropped. Each segment reports its drops. With the
resume program on, the runtime checks them at the forward that ends the prompt and, if any forward dropped routes,
reruns the prompt from that forward as 2048-token safe spans whose capacity no routing can exceed
(`serve/runtime.py` `_late_check`, `layout.SAFE_T`). On a PD prefill only the last forward can be rerun (earlier
pages already went to the decode); the drops are logged and the result is kept.

## Decode

The decode step (`decode/step.py` `ergo_dec_step`) runs all 64 layers and the LM head in one program per batch bucket.
Its routed experts run one of two ways:

- **EP16 x TP8** (`decode/moe.py`, the prefill pack's layout): each device owns 16 experts. At small batches the most
  loaded device sets the pace.
- **Expert-TP** (`decode/moe_tp.py`, from a `pack_dec.py` pack): every expert is split over all 128 ranks, so each
  rank streams 1/128 of every touched expert and the load is balanced. Default on a PD decode with a decode pack and
  at most 32 slots. An aggregated server cannot hold both layouts in HBM and stays on EP.

A PD decode's buckets are the powers of two up to its slots, so a light load runs a smaller step. At contexts of
512K and more the launch turns on the grouped long-context loop for every bucket (`ERGO_LG_PACK2`, `ERGO_LG_PIPE`;
by default on for R >= 8 only).

## Cross-node prefill

A 1M-token prompt takes ~90-100 s to prefill on one node. N prefill nodes of the same launch can run one prompt as a
layer pipeline (`serve/xnode.py`, design and measurements in [the cross-node prefill note](../../sglang_neuron/models/ergo/serve/XNODE_PREFILL.md)): stage s runs segments
`bounds[s] .. bounds[s + 1] - 1` of every span. The **tail** (last stage) is the PD prefill the requests reach; the
**head** and any middle stages take no requests and run each span the tail describes. Upstream stages merge their
layers' KV into the tail's caches, so the tail's handoff to a decode is unchanged.

```bash
# head (stage 0): a prefill server that takes no requests
SGLANG_NEURON_ERGO_XNODE=head SGLANG_NEURON_ERGO_XNODE_SPLIT=8 ... \
python -m sglang.launch_server ... --disaggregation-mode prefill --skip-server-warmup
# tail: the PD prefill behind the balancer
SGLANG_NEURON_ERGO_XNODE=tail SGLANG_NEURON_ERGO_XNODE_SPLIT=8 SGLANG_NEURON_ERGO_XNODE_PEER=<head-ip> ... \
python -m sglang.launch_server ... --disaggregation-mode prefill
```

Three stages: `SPLIT=6,11`, the middle stage `SGLANG_NEURON_ERGO_XNODE=1` with `PEER=<head-ip>`, the tail with
`PEER=<head-ip>,<middle-ip>`. Every stage takes the same model flags, packs and programs.

## Chat

The chat template is the checkpoint's. No reasoning parser is set, so the model's reasoning comes back inline in
`content`, before the answer. Requests are greedy (`temperature` 0); logprobs are refused.

## Supported and refused

Supported: aggregated server; PD prefill and decode over NIXL (and `fake` for a role measured alone); the cross-node
prefill; the prefix cache on `neuron-chunk`, with or without HiCache, on the aggregated server and PD prefill; the
decode prefix cache; greedy sampling; 1..128 slots; contexts up to 1M; MXFP8 or MXFP4 routed experts.

Refused (`launch.launch_problems`, `ErgoForCausalLM.check_launch`), each with the flag to change:

- `--tp-size` other than 128, PP, DP attention, `--ep-size`;
- a chunked-prefill size other than 16384, mixed chunks, speculative decoding, samplers other than greedy;
- a PD transfer backend other than NIXL (or `fake`), decode extra slots, HiCache on a decode;
- a radix backend other than `neuron-chunk`, HiCache without the radix cache;
- a launch whose [HBM budget](#hbm-budget) leaves less than 0.25 GiB a rank after warm-up;
- a missing or incomplete pack;
- logprobs and hidden states, refused per request with HTTP 400 (`launch.validate_request`): the graphs return token
  ids only.

## HBM budget

A rank has 18 GiB (a trn3 device's 144 GiB over its 8 ranks). `launch.hbm_budget` predicts a launch's parts and is
calibrated against `neuron-monitor` after warm-up:

| part (GiB a rank) | decode 128K x 8 | decode 128K x 16 | prefill 128K x 4 |
|---|---|---|---|
| weights (MXFP8 experts; MXFP4 saves ~3.9) | 12.77 | 12.77 | 12.77 |
| caches | 1.36 | 2.61 | 0.73 |
| other tensors and constants | 0.37 | 0.38 | 0.59 |
| shared scratchpad | 0.13 | 0.13 | 1.10 |
| programs' code | 0.08 | 0.11 | 0.86 |
| free after warm-up | ~4.0 | ~2.0 | ~2.0 |

- **The scratchpad page is Ergo's own** (`launch.SCRATCHPAD_PAGE_MB`: 1152 MiB on an aggregated server and a PD
  prefill, 128 MiB on a decode). Every loaded program shares one scratchpad a rank, the largest program's intermediate
  tensors rounded up to whole pages. The prefill segments need up to ~1.1 GiB, the decode step ~2 MiB; the plugin's
  default 3584 MiB page would bill 2.5-3.4 GiB a rank for nothing. The page changes only billing, not the programs.
- A program's code is ~0.11 GiB (prefill segment), ~0.02 GiB (decode step): what limits the loaded programs is HBM.
- `apply_defaults` turns the resume (or small) program on where the budget predicts >= 0.75 GiB free with it;
  `launch_problems` refuses a launch that leaves < 0.25 GiB.
- At 1M context a prefill fits 2 slots with MXFP4 experts, a decode 8-16.

## Measured

Representative numbers on trn3.48xlarge nodes with 16 EFA interfaces, MXFP8 experts unless noted.

Aggregated server, 128K x 4 slots, radix on:

| | |
|---|---|
| TTFT 300 / 3000 / 8000 / 16000 tokens | ~0.40 / 0.42 / 0.57 / 0.87 s |
| TTFT 32768 / 60000 tokens | ~1.8 / 3.7 s |
| a 49K prompt repeated (radix hit) | ~0.4 s |
| TPOT (EP decode) | ~34 ms |

PD, prefill 128K x 4 and expert-TP decode 128K x 8:

| | |
|---|---|
| TTFT 300 / 3000 / 8000 / 16000 tokens | ~0.47 / 0.50 / 0.65 / 0.93 s |
| TTFT 21384 / 32768 tokens (2 chunks) | ~1.5 / 1.8 s |
| a 120K radix hit | ~0.76 s |
| TPOT 1 / 8 / 16 concurrent (3K context) | ~20 / 28 / 31 ms |
| KV transfer after the forward (last page + ring) | 45-65 ms |

Decode TPOT by context and batch (expert-TP, ms):

| context | batch 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| 1K | 19.0 | 22.8 | 30.7 | 44.3 |
| 126K | 20.7 | 29.0 | 42.8 | 67.3 |
| 1M (MXFP4) | ~27 | ~31 | ~37 | |

1M context (MXFP4):

| | |
|---|---|
| cold 1.04M-token prompt, one prefill node | ~90 s |
| the same, 2 / 3 stages of the cross-node prefill | ~52 / ~36 s |
| warm turn of a 1M session (radix hit + resume span) | ~2-7 s |
| decode tokens/s a node, 8 concurrent ~1M requests | ~220 |
| 3 prefill + 2 decode nodes | ~105 cold 1M prompts an hour, ~440 decode tokens/s |

Multi-turn replay (sessions growing to 1M through 1P1D, HiCache on the prefill): every turn a radix hit; TTFT p50
~1.1 / 2.7 / 7.1 s at <= 128K / 128K-512K / 512K-1M, TPOT p50 ~19 / 23 / 30 ms.

A serving check of the public `Amazon-FMR/Ergo` weights on the aggregated server (4 x 128K, packed with
`pack_model` from the Hugging Face download): factual, arithmetic, logic and code chat prompts answer correctly, a
needle in 2.8K to 54K tokens of generated filler is found, TTFT 0.83 s at 14.7K tokens (one chunk) and 1.85 s at 33K,
and a decode inter-token latency of 30.5 ms at batch 1 with the EP decode.
