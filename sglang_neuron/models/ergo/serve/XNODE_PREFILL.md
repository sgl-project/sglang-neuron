# Cross-node prefill of one prompt

Goal: cut the cold time to first token of a very long prompt (~90-100 s for a 1.04M-token prompt on one
trn3.48xlarge) by running one prompt's prefill on more than one node. Implementation: `serve/xnode.py`.

## Where the time goes

A prefill forward is one 16384-token chunk (or one resume span) run as 16 segment programs of 4 layers, segment 0 the
dense-first program, every segment holding one global layer (layers 3, 7, .., 63). A 1M prompt is 64 forwards in
sequence. Chunk c costs ~0.74 s + ~21-26 ms x c: the 16 global layers' prior-page loop grows with c, the rest (MoE,
projections, local layers, host) is per chunk. Nothing in a chunk can start before the previous chunk's same layer:
chunk c's layer l reads chunks 0 .. c - 1 of layer l (the global stores, the local tails halo).

## Options

| | what moves between nodes | new kernels | verdict |
|---|---|---|---|
| (a) layer pipeline: node A segments 0..7, node B 8..15 | each span's boundary rows, 4 MiB a rank, once a span | none: the same programs, run in part | **chosen** |
| (b) sequence split (A chunks 0..31, B 32..63) | per layer, B's chunk needs A's KV of every earlier chunk | cross-node collectives inside the programs (one 256-rank world) | (a)'s gain at far more traffic and new programs |
| (c) KV-split prior attention with an LSE merge | per global layer per chunk: q out, partial o + lse back | new attention and merge kernels | only the prior-page loop parallelizes: half the gain of (a) |

SGLang's own pipeline parallelism does not fit either: Ergo needs all 128 ranks of a node for one stage, so PP2 would
be `--nnodes 2` with one 256-rank NRT world, and the Ergo programs name their replica groups by absolute rank, so
stage 1 would need its own programs.

## Design

N ordinary prefill servers of the same launch (geometry, packs, compiled programs), each its own 128-rank world,
paired rank to rank. Stage s runs segments `bounds[s] .. bounds[s + 1] - 1` (`SGLANG_NEURON_ERGO_XNODE_SPLIT`: `8` for
two stages, `6,11` or `4,8,12` for three or four).

- The **tail** (the last stage) is the PD prefill the requests reach: SGLang's scheduler, radix tree, partial pages and
  KV handoff. For each forward span it first describes the span to every other stage (`span_message`: token ids,
  cached tokens, cache slot, page table, prior tier, T, start and copy-on-write source page: every argument of
  `ErgoRuntime._chunk_inputs`), then builds its own inputs, waits for the previous stage's rows, and runs its segments
  and the first token.
- The **head** (stage 0) and any **middle** stage are prefill servers that take no requests (`--skip-server-warmup`).
  From the scheduler's idle hook (`on_idle`) each runs every described span into the **same page ids and cache slot**
  of its own caches (its page table is the tail's): the head on its embedding rows, a middle stage on the previous
  stage's rows. Each sends its last segment's rows (`[128, 8192]` fp32 a rank, 4 MiB) to the same rank of the next
  stage.
- **Transport.** TCP connections carry control: the tail's connection to every other stage (stage s, rank r listens at
  `SGLANG_NEURON_ERGO_XNODE_PORT` + 256 s + r) carries the span descriptions; the rows link from stage s + 1 to stage s
  (+ 128 + r) carries landing notes. The rows go over NIXL (LIBFABRIC over EFA) from a registered host arena into one
  of N landing slots on the next stage; each WRITE is followed, once DONE, by its landing note, and the receiver checks
  the slot's crc32 (`SGLANG_NEURON_ERGO_XNODE_CRC`). The stages mirror every forward the tail runs (radix hits,
  partial-page copies, evictions name the same pages on every node), so a later prompt's hit finds every layer.
- **KV for the decode** (`SGLANG_NEURON_ERGO_XNODE_MERGE`, on by default). Ergo's handoff pairs one 128-rank prefill
  with one decode, and SGLang's decode takes a request's KV from one bootstrap server. So each upstream stage merges its
  own layers into the tail's caches: after a span's rows it WRITEs, VRAM to VRAM over NIXL, its global layers' store
  blocks of the span's page (2 blocks of 256 KiB a segment and rank, the same page id on every node) and, at the
  prompt's last span, the slot's ring blocks of its local layers, and only then posts the landing note. Since stage
  s + 1 runs a span only after stage s's note, every upstream layer is in the tail's caches before the tail launches
  its own segments, hence before any send of that page. The decode is unchanged.

### Lookahead

SGLang schedules a request's next chunk only once the previous chunk's result is processed, so a description sent at
the start of each forward would serialize the nodes. As soon as the rows of a chunk that does not end the prompt have
landed, the tail describes the next forward (`Tail.prefetch`): the prompt's next ids (a `Scheduler.run_batch` hook
keeps the requests), the plan the runtime would pick, and the pages the allocator hands out next (`next_pages`). With N
stages it keeps N - 1 forwards described ahead, so every stage has a span to run. The next forward takes the oldest
described span's rows if its own description is the same; otherwise it drains every span described ahead and
describes itself. A wrong guess named a page that was free, so it wrote only pages and a ring nothing reads.

Getting the page guess right on a full pool needs SGLang's allocation order modelled exactly:

- An extend asks the tree to free its pages plus one headroom page a request before it allocates, so `next_pages`
  evicts when fewer than n + 1 pages are free and staged, and asks for n + 1.
- An allocation takes the free list's head; staged pages are merged and sorted only when it is empty.
  `NeuronPagedTokenToKVPoolAllocator.queue_staged` moves the staged pages behind the free list, sorted, so every
  described page sits in the free list in the order the allocations hand it out, and pages evicted later queue behind.
- **A description is immutable.** `Tail.pending()` maps each described chunk to its page, and
  `xnode.check_description` refuses a description that renames a pending chunk, describes it twice or writes a pending
  page. Otherwise a page freed between two lookaheads could shift the guesses so that a later chunk's KV overwrote an
  earlier described chunk's page while every description still matched.

### Page safety

The upstream merges are NIXL WRITEs into the tail's caches, not ordered with the tail's device stream, and on a full
pool `next_pages` evicts radix-tree pages ahead of SGLang. No page under an in-flight KV transfer, or read by another
request, is ever handed out, evicted or rewritten:

1. A request's pages go back only after its KV transfer has ended: SGLang's PD prefill releases them when the sender
   polls `KVPoll.Success`, which NIXL sets only once every WRITE of the room is DONE on every rank. The plugin
   allocator frees a prefill's pages only then (`mem_cache/allocator.py`).
2. Eviction takes only unlocked leaves (`evict_from_tree_cache`, the call SGLang's own allocation makes). A request
   reading a cached prefix holds its nodes locked for its whole life. A partial-page entry is unlocked, but a hit copies
   its blocks per layer inside its own forward, so each stage reads only its own layers of the source page.
3. A wrong guess lands before the page's next owner runs: the tail runs a forward only after draining every span
   described ahead (the landing note follows the merge's DONE), so for any later owner of a guessed page, the guessed
   merge < its landing note < the owner's description < the owner's writes < its KV send.
4. The upstream stages only write their own caches, on their own stream, in the tail's span order.

## Launch

Every stage takes the same model flags, packs and `--context-length` / `--max-running-requests`, as a PD prefill:

```bash
# stage 0 (head): takes no requests
SGLANG_NEURON_ERGO_XNODE=head SGLANG_NEURON_ERGO_XNODE_SPLIT=6,11 SGLANG_NEURON_ERGO_PACK=$PACK_DIR \
python -m sglang.launch_server --model-path /path/to/ergo-checkpoint --disaggregation-mode prefill \
    --disaggregation-transfer-backend nixl --tp-size 128 ... --skip-server-warmup
# stage 1 (middle): takes no requests
SGLANG_NEURON_ERGO_XNODE=1 SGLANG_NEURON_ERGO_XNODE_SPLIT=6,11 SGLANG_NEURON_ERGO_XNODE_PEER=<head> ... \
    --skip-server-warmup
# stage 2 (tail): the PD prefill behind the balancer
SGLANG_NEURON_ERGO_XNODE=tail SGLANG_NEURON_ERGO_XNODE_SPLIT=6,11 SGLANG_NEURON_ERGO_XNODE_PEER=<head>,<middle> ...
```

- `SGLANG_NEURON_ERGO_XNODE_PORT` (default 20000) is the base port; N stages take `[base, base + 256 (N - 1))`, and the
  launch refuses stage ports that overlap `--port` or the bootstrap port.
- Each stage holds every layer's weights (a segment's operands are views of the whole-model stacks).
- `python -m sglang_neuron.models.ergo.serve.xnode <stage> --split .. --peers ..` probes the rows transport between
  nodes without a device.

## Measured

1.04M-token prompts, MXFP4 experts, 2 slots a prefill, through the PD balancer to an expert-TP decode. Every output
token is identical to a one-node prefill's, and the handoff checksums show the decode receives the same bytes:

| | 1 node | 2 stages | 3 stages |
|---|---|---|---|
| cold 1.04M TTFT | ~93 s | ~52 s | ~36-38 s |
| a needle question at 900K (54 pages a radix hit) | 22.3 s | 14.9 s | 12.3 s |
| two cold 1M prompts sent together | 93.6 / 183 s | 52.9 / 102 s | 36.6 / 70 s |
| a cold 1M prompt on a full pool | ~93 s | ~52 s | ~36 s |
| 131K / 300 tokens | 6.8 / 0.40 s | 4.4 / 0.42 s | 3.5 / 0.33 s |
| decode TPOT at 1M | 26.8 ms | 26.8 ms | 26.8 ms |

- Rows transport: 4 MiB a rank a span, ~5 ms median through one hop and 12-16 ms through two, overlapped with the next
  stage's compute. The KV merge adds ~3 ms a span.
- The tail's per-chunk host turn (uploads, launches, SGLang's scheduling) does not shrink with N: ~4.5 s of a 1M
  prompt, ~15 % of the TTFT at 4 stages (expected ~31 s).
- Short prompts gain nothing (one span, nothing to overlap) and lose nothing measurable.
- Throughput per node is unchanged: a pair finishes one 1M prompt every ~52 s, two independent nodes two every ~93 s.

## Limitations

- A stage that dies takes the pipeline down (the others see the connection reset); restart every stage.
- Each stage holds the full weights. Binding only its own layers' stacks would free ~4.7 GB a rank for slots.
- Two prompts interleaving on the tail can make lookahead guesses miss (drained and recomputed: correct, slower).
- A host-only edit to a module a kernel import reaches (general_plugin -> launch -> xnode) changes the compile cache's
  kernel-sources digest, so it recompiles the programs.
