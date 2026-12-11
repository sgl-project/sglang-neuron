# DeepSeek-V4.1-Flash on Trn2 (sglang-neuron, 1P1D): optimization log

Model: deepseek-ai/DeepSeek-V4.1-Flash (40 layers = 20-layer causal encoder + 20-layer decoder, 3 DSpark draft
layers; hidden 5120; 64 heads x 512 with one shared KV head; per-layer 128-key window + compressed KV made by L2 / L8 /
L14 (2:1) and L20 (1:1); top-512 indexer with a layer-20 candidate stage; 384 routed FP4 experts top-6 + 1 shared FP8
expert; mHC with 4 residual copies; Engram tables on layers 1 and 14).
Hardware: 2x trn2.48xlarge, one prefill node + one decode node, 64 ranks each (16 chips x 4 logical cores, LNC2),
KV hand-off over NIXL LIBFABRIC / EFA. Benchmark: AgentX (InferenceX client) at concurrency 16, golden acceptance
length 3.51 (thinking on, 5 drafts); accuracy gate GSM8K / MMLU-Pro / AIME 2025.
Release: prefill `cp_split11` + decode GK `cand_1208`.
Code: `sglang_neuron/models/dsv41/{dsv41gk,dsv41cp,dsv41pf,dsv41serve}`; tools and this log under `tools/dsv41`.
Sources: the project's working logs (GK_LOG, PREFILL_LOG, INTEGRATION_LOG, PERF_LOG, MOE_LOG, FP4_MOE_LOG, XFER_LOG,
LONGCTX_LOG, DECODE_NODE_LOG, PREFILL_COLL_LOG, the design notes and PARKED.md; working logs, not in the repo). Run
tags in parentheses (agxG16, rrt1, ...) are the tags used there.

## Results over time

### Decode: one GK step (16 slots x 8 rows; target call incl. readback unless noted)

| stage | 16K context | 1M context | notes |
|---|---|---|---|
| first 40-layer GK, one call a step | 229 ms a call | | unoptimized, ~5.6 ms a layer |
| null-key selection, batched inverse RoPE + FP8, fast fake quant | device step 62.3 -> 50.0 ms | | 12-02 |
| spec decoding, persistent aliased IO buffers | step 230 -> 61 ms (target 52, drafter 6, host 3) | | 12-02 |
| perf rounds 1 + 2 (PERF_LOG e1-e26) | step 63.0 -> 57.0, then sum-of-parts ~55.5; target 52.7 -> ~46.0 | 120K synthetic hand-off: step 63 -> 57 | all kept changes bit-identical |
| decode node as booted | step 84.8 (target 56.2, draft 25.0) | 85 | deep CPU idle states |
| decode node, C1E / C6 off | step 56.8 (target 47.8, draft 7.0) | | = dev box 56.0 |
| + packed step inputs | step 55.9 (target 47.0) | | default on |
| fused single call (opt-in) | 55.2 vs 56.8 two-call (same session) | 56.4 | ~1.1 ms faster; not served |
| FP32 exact re-rank (rrt1, parked) | target 47.3 -> 49.9 | 60.5 -> 67.4 | +5.5 % .. +11.4 % |
| cand_1208 (gkW control arm) | target 46.0-46.1 | 57.7-57.9 | the released decode |
| FP8 KV const, cand8 + pair writer (gkW, not released) | target 46.5 | 58.1 | tokens identical |

Under AgentX c16 on the PD pair the decode step was 58.6 ms (point A, cp_split5), 58.8 ms (agxT16), 56.9 ms (agxF16
and agxG16, cand_1208; 7.9 slots busy, realized AL 3.50).

### Prefill: dev-box harness, final call with 1,800 new tokens (async wall), and a 105K cold request

| build | 2K final | 105K final | 1M final | 105K cold | notes |
|---|---|---|---|---|---|
| serving build 12-04 (TAIL_SPLIT=1) | | | | 128K cold 5.95 s (22.0K tok/s) | finals ~0.6-0.85 s fixed cost |
| cp_split5 | | 0.965 | | | host LM head on rank 0 |
| cp_split6 (device LM head) | | 0.791-0.799 | | | PD floor p50 0.98 s incl. SYNC_PROGRAMS=1 |
| cp_split8 (bounded replay, 512-row tail, batched finals) | | | | | PD floor p50 0.661 s |
| cp_split9 config (FP8 KV records + readers), harness | | 0.624-0.637 | 0.961-1.001 | | parity with bf16 |
| + HC / FRONT / SHARED NKI + MOE_NOPAD (round a) | | 0.588 (off 0.688) | 0.957 (off 1.038) | | |
| + A1 small-row finals | 0.307-0.310 (off 0.524-0.531) | 0.323-0.329 (off 0.537-0.540) | 0.566-0.575 (off 0.893-0.917) | | |
| cp_split10 (ENC2, W8MIX, WINHEAD early) | .303 | .322 | .534 | 3.653 s | release-arm medians of the cp_split11 A/Bs |
| + NO_MODULE_REUSE alone | .292 | .310 | .524 | 3.695 s | bitwise 16/16 |
| + CMASK_ONCE alone | .286 | .304 | .520 | 3.633 s | bitwise 16/16 |
| cp_split11 (all three, s11_b / s11_c) | 0.269-0.275 | 0.288-0.291 | 0.493-0.512 | 3.616 s | bitwise 16/16 vs cp_split10 |

### AgentX c16, 3600 s, golden AL 3.51 (InferenceX format where available)

| point | prefill + decode | TTFT mean / p50 / p90 / p95 (s) | intvty p50 / p90 (tok/s/user) | TPOT p50 / p90 (ms) | output tok/s | per GPU total / output tok/s | prefill final floor p50 |
|---|---|---|---|---|---|---|---|
| A | cp_split5 | - / 2.21 / 5.19 / - | 55 / - | 18.2 / - | 427 | | 0.98 s |
| agxB16 | cp_split7b | - / 1.95 / 4.52 / - | | | 433.5 | | 0.82 s |
| agxT16 | cp_split8 | 1.918 / 1.604 / 3.242 / 4.001 | 54.75 / 48.64 | 18.3 / 20.5 | 443.3 | 1794 / 13.85 | 0.661 s |
| agxF16 | cp_split9 + cand_1208 | 1.891 / 1.642 / 3.054 / 3.758 | 56.64 / 49.87 | 17.6 / 20.0 | 448.7 | 1813 / 14.02 | 0.689 s |
| agxG16 | cp_split10 + cand_1208 | 1.237 / 1.079 / 2.116 / 2.770 | 56.26 / 48.45 | 17.8 / 20.6 | 455.6 | 1855 / 14.24 | 0.309 s |
| agxH16 | cp_split11 + cand_1208 | pending | | | | | expected ~0.28 s |

All listed points are VALID with 0 errors (1605 / 1606 / 1668 requests for agxT16 / agxF16 / agxG16). A c32 point on
cp_split5 (agxC32) ran prefill-bound: 642 tok/s, TTFT p50 / p90 14.86 / 35.17 s, engine utilization 0.83; c32 points
were stopped after that by decision.

### Accuracy through the PD front end (greedy no-think; AIME x8 at T 0.9)

| build | GSM8K | MMLU-Pro | AIME greedy | AIME x8 (3 runs pooled) |
|---|---|---|---|---|
| H100 reference | 96.89 | 85.40 | 66.67 | 75.00 |
| cp_split6 (exact replay) | 96.82 | 85.40 | 80.00 | 71.67 |
| cp_split6b (bounded replay) | 96.97 | 85.20 | 76.67 | 72.50 |
| cp_split7b (+ batched finals) | 96.97 | 85.20 | 73.33 | 73.61 |
| cp_split8 (+ 512-row tail) | 96.66 | 84.50 | 63.33 | 73.75 |
| cp_split9 + cand_1208 | 96.82 | 84.70 | 73.33 | 73.06 |
| cp_split10 + cand_1208 | 96.89 | 85.70 | 66.67 | 72.64 |
| cp_split11 + cand_1208 | pending (bitwise to cp_split10 on 16 prompts on the dev box) | | | |

AIME greedy is 30 items (one item = 3.3 pt) and moves with any numerics change; the sign-off metric is AIME x8 pooled
(cp_split10 - cp_split9: -0.42, problem bootstrap 95 % CI [-3.33, +2.36]).

## Decode (GK gigakernel, `dsv41gk`): steps, measurements and findings

1. **Structure.** As Hy4's GK: 64 ranks, 16 slots, one slot per 4-rank chip group; one kernel call verifies 8 rows a
   slot through 40 layers, samples in-kernel, and a second call runs the 3-layer DSpark drafter (5 drafts). Reused
   from Hy4 / kaena: CP combine, indexer top-k local / merge, the MoE layer, the head / sampling tail, the P3 push
   admission. New: Sinkhorn mHC, the CSA2 source / reuse wiring, hierarchical candidates, the compressor, Engram, the
   drafter, MQA-512 sparse attention. First 40-layer run: compile 146 s, tokens equal to the CPU reference on the short
   prompt, 229 ms a call.
2. **Numeric facts fixed on day one** (fq.py): OCP e4m3fn and legacy e4m3 cannot be mixed in a kernel; the native
   e4m3 cast is RNE and equals torch's e4m3fn below 240; no divide on any engine (reciprocal multiply; differs at exact
   ties: the FP4-with-e4m3-scale path is 99.93 % exact, the others 100 %); int32 add runs through fp32, so only
   bitwise integer ops are safe on bit patterns.
3. **Routed experts FP4 -> row-FP8, lossless** (store_moe, asserted exact per tensor): the Hy4 W8A8 row-FP8 MoE path
   is reused unchanged. MoE per layer 0.57-0.63 ms marginal, DMA / HBM bound (212 MB of routed FP8 weights a rank a
   layer; Hy4 151 MB). W8A8 buys ~0.14 ms a layer over W8A16 at cos 0.9995 vs 0.99999 a layer.
4. **First optimizations (12-02):** a zero-row null key for missing selections (exact denominator correction, no score
   mask), batched inverse RoPE + FP8 of all rows, fast FP8 fake quant: device step 62.3 -> 50.0 ms. Persistent
   aliased IO buffers for every kernel output: step 230 -> 61 ms. Sinkhorn on GpSimd: 13 ms, slower, reverted.
5. **Perf rounds (PERF_LOG, every kept change bit-identical; greedy 16/16 identical, lockstep 0 bad):**
   - mHC mixers emitted into the reduce-scatter waits, then as background generators after each attention row / each
     routed expert: target 52.5 -> 50.8 -> 49.1 ms.
   - Act-quant of few-row tiles spread over 80 / 128 partitions: 50.8 -> 50.5.
   - Next step's position-only inputs uploaded while the drafter runs: step 58.0 -> 57.0.
   - Routed weight scales loaded as 4 rows + a Vector shuffle instead of a [128, N] broadcast: target 48.4 -> 47.5.
   - MoE dispatch lane load as one row-major DMA + PE transposes (target only): target 47.4 -> 46.0.
   - Accept-independent drafter inputs built while the target runs: sum of parts 56.52 -> 55.51.
   - Not kept: routed down-projection loads on SWDGE (50.8 -> 52.1), separate gate / up rings (50.5 -> 51.2), a
     6-chunk first-expert prefetch (47.5 -> 48.0), next-layer weight prefetch during the MoE reduce-scatter (47.5 ->
     48.5), skipping unrouted experts (dynamic-pattern DMAs need offsets < 4 GB and must be SWDGE: 47.9 -> 50.0).
6. **Per-request sampling in the kernel** (12-03): the head's Gumbel-max with sglang_neuron's hash noise; greedy rows
   stay an exact argmax. top_k / top_p rows go through the platform sampler on the emitted logit shard
   (DSV41_EMIT_LOGITS=1, the served configuration).
7. **Device Engram** (DSV41_ENGRAM=device): NKI hash + shard gather + world reduce-scatter + e4m3fn decode; hash exact
   against the host reference. At 1M on the decode node: 84.1 ms vs 85.0 host Engram (before the C-state fix). Tables
   3.17 GB a rank resident (HBM 19.4 GB a rank vs 15.7-16.3 with host Engram).
8. **1M context.** Constant ~3 ms of 1M-capacity overhead at short context (candidate path always on). Greedy at 1M
   capacity is 16/16 identical to 16K; indexer selections identical in 576 / 576 (index layer x row) cases between
   16K and 1M builds. 3000-step soaks at 1M, T = 0.9: 56.2 ms two-call, 56.0 fused, sampled outputs identical.
9. **Decode node C-states** (DECODE_NODE_LOG): the node booted with C1E / C6 enabled; every small H2D copy, dispatch
   and readback paid a C6 wake (190 us). Step 84.0 -> 56.8 ms at 16K with C1E / C6 disabled (target -8 ms, draft
   -17.5 ms). The launch script disables them at start.
10. **Packed step inputs** (DSV41_PACK, default on): the ~20 per-step inputs as one uint8 H2D buffer: 56.8 -> 55.9 ms.
11. **Fused single call** (DSV41_FUSED=1): a hang was a double shm broadcast without a kernel call between (fixed: one
    broadcast of tokens + drafts); ~1.1 ms faster in an alternating A/B, gated at 16K and 1M. Not served: the PD decode
    runs two-call (DSV41_FUSED=0).
12. **Indexer exactness.** Today's bf16 ranking vs the exact top-512: overlap 99.4-100 % at 6K, 97.7-100 % at 100K
    (bf16 near-ties). The exact FP32 two-stage re-rank (DSV41_INDEXER_RERANK=1) passes its gates (255 / 256 rows equal
    to the fp64 top-512, the one difference an fp32 tie) but costs +2.6 ms (16K) to +6.9 ms (1M) of target, above the
    3 % bar, and its stage-1 completeness check fires structurally on short rows: off by default, parked.
13. **FP8 attention weights** (DSV41_ATTN_FP8=1, store_attn_fp8; released in cand_1208): bf16 stationary x fp8 moving
    is bit-exact against bf16 x bf16 on the PE with the same weight values, so this is W8A16. Against the CPU
    reference over 16 prompts: mean logits cos 0.99031 (bf16) / 0.98997 (FP8), top-1 15/16 vs 16/16.
14. **The 1M fault that parked FP8 attention for a day, and what fixed it.** NRT 1006 (out-of-bounds indirect DMA) at
    1M with FP8 on layers 20-39: garbage positions at the first candidate user (L24), nondeterministic. Fencing the
    candidate mask and the cache scatters did not remove it (3/3 fenced runs faulted). The lane-gather corruption of
    item 16, found a day later, has the same signature (garbage positions at the first candidate user); with the HBM
    gather the FP8 attention build ran clean and is the release.
15. **FP8 KV records into the decode** (DSV41_XFER_FP8=1): the prefill pushes compressed-KV / index-key records into a
    per-slot `kv_stage` buffer; the decode converts them to its bf16 caches on device at admit (kv_convert). Decode
    stage time under AgentX (agxG16): p50 / p90 / max 2.0 / 3.3 / 23.2 ms; 28.4 ms for a 1M cold. Round trip of the
    codec exact on real caches (0 non-exact rows in all 28 stores).
16. **Lane-gather corruption** (12-07 / 12-08): rank 0's all_gather destination received a byte-exact copy of
    unrelated SBUF at a fixed offset; no instruction in the compiled program moves those bytes; every change that
    only shifted allocation changed the failure rate (0/8 to 8/8) without fixing it. Mitigation, the release default
    (DSV41_IDX_GATHER_HBM=1): the pair goes to a shared-HBM uint8 buffer and the all_gather runs HBM -> shared HBM.
    A detector (DSV41_IDX_GATHER_CHECK=1, default on) counts gathered positions out of range every call; gather_bad
    was 0 on every PD run since.
17. **IDX_FUSE / FQ_FUSE** (in cand_1208): the mask add writes the bf16 snake tile directly (no cast) and the L20 block
    max reads the bf16 scores; the fake-quant passes are fused. cand_1208 = ship_1208 + IDX_FUSE + FQ_FUSE + FP8
    attention weights + the unfenced HBM gather + the detector: target 46.0-46.1 ms at 16K, 57.7-57.9 at 1M.
18. **Determinism.** Slot reuse identity: all arms bitwise identical (reuse_id). A runtime `fori_loop` must have the
    same trip count on both programs of an LNC2 pair (1554 vs 1555 iterations hung 10/10; fixed by equal halves).

### Decode: dropped or parked

| item | result | status |
|---|---|---|
| FP8 KV as the decode's cache format (cand8) | +1.5-2.0 ms of target a step from 4.7K one-byte DMA packets a step; with the whole-pair writer 46.5 vs 46.0-46.1 (16K), 58.1 vs 57.7-57.9 (1M), ~+0.36 ms of device wall left | not released: not faster than the bf16 cache yet |
| FP4 routed experts unpacked on device | best real variant +23 % a layer (Vector engine becomes the bound) | dropped |
| Decode MoE W8A16 accuracy A/B | prepared, not run | cancelled (W8A8 accepted); switch DSV41_MOE_W8A16 stays, off |
| Exact FP32 indexer re-rank | +5.5 % .. +11.4 % of target | parked, off |
| mHC row split (DSV41_MHC_ROWSPLIT) | bench 0.0648 -> 0.0513 ms a sublayer, bitwise | built, never timed in the full GK |
| Lane-major gather copies | variant 1 not lossless (84 / 320 rows select a different set); variant 2 bitwise 18/18, not timed | parked |
| MoE persistent weight rings | down ring +0.18 ms a layer, both +0.23 | dropped |
| 24 / 32-slot decode | desk estimate only | not built |

## Prefill (`dsv41cp` on `dsv41pf`): steps, measurements and findings

1. **Layout.** The first engine (dsv41pf: replicated caches, own prefix cache) was moved to Hy4's prefill layout
   (dsv41cp): TP4 x CP16, the per-CP-index stores are SGLang's pool pages, one resident 16,384-row bucket at a 1M
   context (DSV41CP_SINGLE=1, MAXP 1048576, a 4M-token pool). Encoder L0-19 runs on every token; the decoder tail
   L20-39 and the DSpark capture run on the last rows only.
2. **Device hang at the tail, fixed by per-layer tail programs** (DSV41CP_TAIL_SPLIT=1, 12-04): a soak hung after
   ~1,221 requests; one program per tail layer L24-39 removed it (soak_sb3: 2000 ok / 0 err). The serving build has
   run the split tail since.
3. **Boundary suite as the standing gate** (12-05): hit == cold, chunking, recompute, batch and trace cells, bitwise.
   It found a pad past the 1M context on the final sub-chunk (CTX_CLAMP) and a program variant traced under traffic.
   cp_split5 is the call-plan-invariant build: 360 / 360 bitwise.
4. **LM head on device** (cp_split6): rank 0's host fp32 GEMV took 200 ms on its one thread. Final 0.965 -> 0.792 s.
   On the PD the gain was smaller until DSV41PF_SYNC_PROGRAMS=1 (a sync after every program, an old hang workaround)
   was found in the launch script: +0.13-0.14 s a final; off since.
5. **Bounded replay** (DSV41CP_BOUNDED_REPLAY=1, adopted 12-07): decoder layers attend window keys from the last 128
   positions only (the reference server's SWA rule); the encoder stays exact. P-defined, so every invariance holds:
   360 / 360 bitwise within the mode. GSM8K 96.97 vs 96.82 exact.
6. **512-row bounded tail** (DSV41CP_BOUNDED_TAIL=1, cp_split8): the tail runs 512 rows instead of 3,584. PD final
   floor p50 0.82 -> 0.67 s (agxB16 -> agxT16). It changes outputs on short prompts beyond the within-mode floor
   (GSM8K identical texts 407 / 1319); cleared on AIME x8 pooled 73.75 vs 73.61.
7. **Batched finals** (DSV41CP_BATCH_FINALS=1, b = 2): two waiting requests' finals in one engine call, bitwise to
   each alone (48 / 48). 105K + 105K 1.118 s vs 1.559 s for two alone. Under agxG16: 99 pairs, 10.7 % of finals.
8. **FP8 KV records end to end** (DSV41CP_KV8=ci, KV8_REC=1, KV8_READ8=1; cp_split9): the first form (XLA integer
   codec) was +80 ms slower at 1M (1.084 vs 1.003 s). FP8-native writers (hardware fp8 cast, tile-granular index
   writes) and record readers (idx_read8, sparse_attn_fp8: codes x scale in SBUF) brought it to parity: 105K
   0.624-0.637, 1M 0.961-1.001 vs bf16 0.624-0.630 / 0.959-0.983. Push per hand-off p50 23.8 vs 34.5 MiB, 35.8 vs
   65.1 ms (agxF16 vs agxT16). DSV41CP_KV8_CHECK_EVERY=256 thins the writer self-check.
9. **NKI kernel set** (round a / b, cp_split10): hc, front, shared expert, route, o-path, qb, ffn act-quant, index
   front as NKI kernels, MoE without padding. 105K 0.688 -> 0.588 s, 1M 1.038 -> 0.957; encoder group program 154.1
   -> 129.5 ms (105K). MOE_NOPAD alone is bitwise; the others change rounding but are not farther from the exact CPU
   reference (mean logits cos 0.97868 off / 0.97872 on over the first prompts).
10. **W8MIX** (DSV41PF_MOE_W8MIX=1): fp8 routed weights to the PE, lossless (equal to the previous build to the
    digit): 105K 0.500-0.508 -> 0.481-0.488 s, 1M 0.861-0.866 -> 0.825-0.829. W8A8 on gate / up was faster still
    (0.475-0.478) but lowered the mean cos (0.98537 vs 0.98952): not taken.
11. **A1 small-row finals** (ENC2 implies it): a final of <= 2048 / 4096 new rows runs small-bucket encoder programs.
    -0.21..-0.22 s a final up to 105K, -0.33 s at 1M. neuronx-cc lowers some reductions differently per row count, so
    the Engram gate, the re-rank scores and the L20 pre-norm became row-count-free NKI kernels (a1_fix); the reuse
    cells are then bitwise vs cold (24 / 24).
12. **WINHEAD** (DSV41CP_WINHEAD=1 + WINHEAD_EARLY=1): rank 0 produces the 136-row window head for L0-19 so the push
    carries records only, no bf16 window pages. With the input copy after the tail launch it cost +45-50 ms a final;
    uploaded at call start it is at parity (105K 0.538-0.542 vs 0.532-0.562 off).
13. **ENC2 encoder** (DSV41CP_ENC2=1, cp_split10): 3 NEFFs / 4 executions a sub-chunk instead of 11 programs, the
    embedding and Engram on device (shards resident, +2.95 GiB a rank; HBM max ~21.2-21.35 GiB a logical core). The TP
    coordinate is a tensor, so each program is one NEFF. ENC2 alone is +4..6 ms on a 105K final against the old path
    with small finals; it removes the host Engram rows from the critical path. The old path (ENC2=0) stays as the
    profiling configuration: the device profiler does not fit beside the resident Engram shards.
14. **Program fence** (DSV41CP_FENCE=enc): the platform's NEFF-keyed fence around the encoder sub-chunks, ~20 fences a
    cold 100K request. Later reading of the fence code: its device wait returns at once when nothing is in flight,
    so it is a host rank meeting; it did not prevent the stall of item 15.
15. **Device stall and NO_MODULE_REUSE** (cp_split11): cp_split10 stalled 3 times in ~1,872 encoder chunk calls (277
    dense colds) on the dev box, 0 times in ~2,000 PD finals + 40 PD dense colds. All three stalled programs
    contain collectives inside compiler-rolled layer loops; the per-layer tail programs never stalled. Compiling
    with `--layer-unroll-factor=0` (DSV41PF_NO_MODULE_REUSE=1): 0 stalls in 2,700 chunk calls (400 colds; ~4.3
    expected at the release rate), bitwise 16/16, finals 10-12 ms faster, cold +1.1 %, first compile +~250 s once.
16. **CMASK_ONCE** (DSV41CP_CMASK_ONCE=1, cp_split11): the candidate mask is built once in L20-23 instead of in each
    index layer: bitwise 16/16; finals 2K .305 -> .286, 105K .321 -> .304, 1M .534 -> .520; cold 3.667 -> 3.633 s.
17. **BL_SPLIT** (DSV41PF_BL_SPLIT=1, cp_split11): the MoE block-list scatters un-serialized: bitwise 16/16; ~-3.3 ms
    an encoder group, 105K cold 3.439 -> 3.398 s, finals unchanged.
18. **cp_split11 confirmation** (dev box, own cache namespace): bitwise 16/16 vs cp_split10; finals 0.269-0.275 /
    0.288-0.291 / 0.493-0.512 s (2K / 105K / 1M); 105K cold 3.616 s (29.0K tok/s); HBM max 21.35 GiB a logical core.
    300 dense ~100K colds: 300 / 300, no runtime hang report (cp_split10's rate would have given ~3). The PD run of
    cp_split11 (evals, agxH16) had not been made when this log was cut.

### Prefill: dropped or parked (PARKED.md, condensed)

| item | measured / expected | bitwise | status |
|---|---|---|---|
| bf16 MoE-output reduce-scatter (MOE_RS=bf16) | -9.7 ms a 16384 group, 105K cold -0.245 s | no | passed the checks except one prompt's KL; needs PD evals |
| MoE kernel writes fp32 (OUT32) | no gain (cold +0.047 s) | yes | dropped |
| D2 decoder tail (entry + reused 4-layer group + exit) | synced -38..-51 ms, async ~0 | yes | parked; a 4-layer tail at the 3,584-row size hung |
| TAILST_EARLY (tail inputs uploaded at call start) | expected -5..-12 ms a 105K final | yes | reviewed, next release |
| context buckets by P (256K + 1M) | -21 ms at 105K, -26 ms at 2K | expected | next release (second buffer set, +~6 min warm-up) |
| ROUTE_PACK | ~-0.25 ms a group | - | broken in the model, not pursued |
| KVG_EARLY | expected -1.0..-1.3 ms a group | yes | edited the wrong attention; to re-port |
| free-order candidate scan | expected ~-16 ms a 105K final | no | not implemented |
| route single-softplus fix | closes most of the KL gap on some prompts | no | needs the noise band + PD evals |
| W8A8 gate / up in the prefill MoE | 105K 0.475-0.478 s | no (mean cos 0.98537) | parked |
| Engram on a host thread | a loss | - | kept off |
| NKI collectives replacing XLA collectives (PREFILL_COLL_LOG) | unit-tested on 8 ranks | - | paused; all-to-all is never used |

## Serving / PD (`dsv41serve` + platform edits)

1. **Model package.** The catalog entry `DeepseekV41ForCausalLM` points at `dsv41serve`: the decode role runs every
   step through the GK core under a DSPARK worker, the prefill role runs the dsv41cp engine behind SGLang's prefill
   scheduler; SGLang's own DeepSeek-V4 pools and attention backends are never entered.
2. **Hand-off (P3 device push over NIXL LIBFABRIC).** Each prefill rank writes its store rows straight into the
   decode slot's caches; an incremental push sends only rows past the reused prefix. Device-to-device rates 61-113
   GB/s in the unit test (3057.8 MiB at P 1,000,100 in 28.35 ms). Pushing concurrently into one decode chip is bound
   by that chip's EFA ingress (~25 GB/s).
3. **HiCache host tier on the prefill** (ratio 8, write-through): 12.5 GiB a rank at bf16 (800 GiB mlocked), 11.35
   GiB a rank with FP8 records. Platform fixes: batched tensor read / write calls capped at 512 ops and retried with
   half the ops (one large call failed with -12 on a fragmented host after ~40 min); a failed store poisons its host
   pages and a load that reads them makes the prefill recompute the span.
4. **Decode slot quarantine**: a slot whose transfer was dropped in flight is held until the transfer concludes or
   120 s pass, so a late push cannot land in a re-admitted slot. Drops / live / tracebacks 0 on every point since.
5. **Prefill scheduling**: shortest-prefill-first with pass-count aging 250 (DSV41_PF_AGE_PASSES): soak 2000 ok / 0
   err. Engine utilization at c16 fell from 0.51 (point A) to 0.20 (agxG16).
6. **Host memory**: glibc MALLOC_MMAP_THRESHOLD_=1048576 / MALLOC_TRIM_THRESHOLD_=67108864 on the prefill (about -2.9
   GiB a rank of warm anon, timings within ~1 %); SGLang's simulated waiting-queue radix tree is dismantled on reset
   (orphan trees had grown ~4-5 GiB a minute node-wide with 1M-token prompts).
7. **Balancer keep-alive 600 s**: the AgentX client pools connections for 300 s; uvicorn's 5 s default closed one
   under a request.
8. **Stall handling**: NEURON_RT_EXEC_TIMEOUT=120 (below the 300 s prefill watchdog) turns a device stall into a
   runtime error with a report; the server exits and the restart loop brings it back. The engine state is not
   reusable after that error, so recovery is a restart.
9. **TTFT decomposition at agxG16** (cached requests, p50): queue before the first prefill call 0.327 s, final call
   0.330 s, after the call 0.079 s. 1325 of 1668 requests arrived to an idle engine and still waited p50 0.23 s: front
   end, PD bootstrap / decode reservation and scheduler, not the engine. A per-request timing switch
   (DSV41_PF_REQ_TIMES=1) and tools/dsv41 req_split.py were added to split it.

## Pitfalls found

- Collectives at LNC2: every buffer both programs touch must have the same name in both programs' traces; 64-rank
  collectives need identical data in both programs; a large SBUF reduce-scatter ([128, 12672] bf16) fails to load.
- An int32-typed HBM all_gather was not bit-exact (remote words came back with low bits rounded, as if through
  fp32); private-HBM collective buffers at LNC2 gave program 1 different data. Use uint8-typed shared HBM.
- `nisa.core_barrier` blocks the engine that runs it; DMA queues are not fenced by it.
- A runtime scalar_offset HWDGE dma_copy inside a dynamic loop into an SBUF tile the PE then consumes gave
  nondeterministic results; the dma_transpose form of the same read is safe.
- A runtime loop count or branch flag must be the same value on both programs of an LNC2 pair (unequal: hang).
- Count small DMA packets on shared rings (packets x 1 / size), not their own ring time: 4.7K one-byte packets a
  step cost about 1.6 ms of overlap.
- FP8 x FP8 does not speed up a K = 128 contraction on the PE; double_row helps only a 256-row contraction.
- `.ap(offset=)` on a sliced view adds to the slice offset; batched indirect gathers flatten column-major; int32
  `mod` goes through fp32 in the simulator and is not exact.
- neuronx-cc lowers the same reduction differently for different row counts: bucket-invariant results need NKI
  kernels with a fixed reduction order.
- Programs that bake a rank coordinate as a Python int compile to one NEFF per value and break NEFF-keyed fences;
  pass the coordinate as a tensor.
- The persistent NEFF cache key includes the compiler arguments; compiled-program keys also depend on source paths,
  so a cache built from another tree path misses every program. Build the cache at the serving path.
- Never set environment variables in a process whose rank threads are already running (a harness race crashed runs).
- All-to-all collectives are not used on trn2 (XLA or NKI): all_gather / reduce_scatter only.
- Deep CPU idle states on the host cost ~27 ms a decode step (84.0 -> 56.8 ms); disable C1E / C6.
- A device hang inside one program showed as one TP group's all-gather started on all 4 members and never
  completing; the runtime reports it only with NEURON_RT_EXEC_TIMEOUT set.

## Known issues

- **Device stall in the encoder programs**: 3 in ~1,872 chunk calls on cp_split10 (dev box only). cp_split11 compiles
  without module reuse: 0 in 2,700 chunk calls on the fix alone and 0 in the 300 dense colds of the assembled
  cp_split11 (dev box); its PD run had not been made when this log was cut. The mechanism below the compiler flag is
  not explained.
- **KL vs the exact reference** on some single prompts is higher for the NKI-kernel build than for cp_split9's
  switches (code 0.199 vs ~0.04, qa 5.1e-2 vs 1.1e-3) while each kernel is closer to fp64 than the XLA path it
  replaced; the PD evals are the arbiter and are within noise. The route softplus fix is the known lever.
- **Restart recovery** is the prefill warm-up, 490-520 s with every NEFF cached (NEFF loads + first executions on 64
  ranks). The decode warm start is ~240 s.
- **Lane-gather corruption** is mitigated (HBM gather) and monitored (detector), not root-caused; a note for the
  Neuron SDK team was drafted (NEURON_SDK_NOTE_allgather, working notes).
- **FP8 KV as the decode cache format** is not released (about +0.36 ms of device wall left).
- **Acceptance length**: the first drafter build agreed only ~50 % with the reference drafts (real AL 1.6); after
  the drafter fix the real AL on chat prompts was 3.39 (code prompts 3.97). Benchmark runs use the golden AL 3.51
  synthetic acceptance; evals run with real acceptance.
- **AgentX image labels** of the stored results are stale: every point since cp_split6 carries the cp_split6 text,
  including agxT16, agxF16 and agxG16.
- **First start** after a release compiles every program (dev box ~12 min of compiles, PD estimate 15-30 min).
