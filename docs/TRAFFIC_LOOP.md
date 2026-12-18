# Qwen3-VL-30B-A3B on trn3: optimization loop for the customer traffic profile

Resume by pasting the loop command below. It follows the e2e-latency-optimization skill.

## Starting point (branch `vision`, shipping defaults, 832x480 image)

- Vision tower: 12.4 ms. Image first token: 89-95 ms (text 70 ms).
- 1 stream: 290-296 tok/s. 6 streams: 127-128 per stream. 13 streams: 101-103 per stream.
- Decode is device-bound: graphs run back to back, host always queued ahead.

## Traffic profile

- Text-only, or text plus one JPEG image resized to at most 512 px on the longer side (about 512x295; a 512x512 bucket covers it). No video.
- About 1.2k tokens in and 400 out. Moderation calls: about 500 in, 20 out.
- Streaming chat completions, qwen tool-call parser, 32k context.
- About 6 requests in flight on average; 13 streams per replica with no queueing.

## Targets

- First token 50-100 ms.
- 285 tok/s per request.
- Moderation call about 115 ms end to end.
- 13 streams per 4-chip replica.

## Known pressure points

1. Moderation: 20 output tokens at ~3.4 ms each is ~65 ms, leaving ~50 ms for first token at 500 tokens in.
2. The 512x295 image gives about 144 image tokens instead of about 390: a new compiled bucket for the vision tower and prefill.
3. The reference deployment runs FP8 weights; this plugin runs bf16. FP8 is a possible decode lever and needs its own gate.

## From the text-only handoff (qwen3-vl docs/SGLANG_TEXT_HANDOFF.md)

- Already on `vision`: selective/fused/batched decode, fused gate/up, no-swap and Scalar down loads, norm DMA and bf16 gamma, the three attention flags, eager affinities, decode contexts.
- Not ported, paths `vision` doesn't run: the batched-experts tuning (GU_COLTILE, DOWN_ROWGROUP, DOWN_ROWSTORE, DOWN_LOAD_SYNC_*), because `vision` decodes 1-16 rows on the low-latency MoE kernel; the prefill ladder, CTE_HWDGE, PREFILL_AR_REAL and AFF_ONEHOT, because `vision` uses expert-parallel prefill.
- Candidates: fp8 experts (text branch: 6/13 streams 7-11% faster, no 1-stream gain); a tuned prefill size for ~500-token moderation prompts.
- Accuracy gate to add: GSM8K-500 at 8 parallel gives identical answers run to run.
- Don't redo: the handoff's "Tried and dropped" list, and n-gram speculative decoding (lost at 1 and 13 streams).

## Loop command

```
/loop Use the e2e-latency-optimization skill on trn3-dev1 for the customer traffic profile in docs/TRAFFIC_LOOP.md, Qwen3-VL-30B-A3B-Instruct on the sglang-neuron plugin, fork branch vision (current shipping defaults are the baseline). One replica = the customer's 4-chip unit; confirm what that is on trn3 (cores, TP) before the first run. Traffic: text-only, or text plus one JPEG image resized to at most 512 px on the longer side (about 512x295; use a 512x512 bucket), about 1.2k tokens in and 400 out, streaming chat completions with the qwen tool-call parser, 32k context. Moderation calls: about 500 in, 20 out. Load: about 6 requests in flight on average, 13 streams with no queueing. Targets: first token 50 to 100 ms, 285 tok/s per request, moderation call about 115 ms end to end, 13 streams per replica. First reproduce the baseline on this traffic and measure the noise floor. Then, for each phase (JPEG decode and resize, vision tower, prefill, decode at 1, 6 and 13 streams, moderation end to end), give the measured breakdown, the ceiling at hardware peak with its inputs, and the reason for the gap, comparing against the 832x480 runs already done. Rank by measured minus ceiling, test the largest gap at the smallest decisive scale, ship wins behind opt-in flags, gate every change on the answer matching eager, and re-measure end to end. Record progress in docs/TRAFFIC_LOOP.md. Commit to the vision branch on the fork. Keep every free node busy with the next experiment on the largest gap. Report in a few lines. Never stop to ask, and don't open a PR without asking.
```

## Progress

(The loop appends results here: phase, measured, ceiling, gap, change, verdict.)
Jobs: ~/qwen3-vl qwen3-vl-30b-a3b-sglang-trn3-vision-job.yaml through scripts/mkjob.py.

### 2026-12-18: baseline on the traffic profile

Replica: one l-lnc2 claim, 4 trn3 devices in one devicegroup4, LNC2, 16 ranks, TP16 (4 replicas a node).
Config: plugin 92b5dac (shipping defaults), qwen3-vl 78101fa, cat_512x295.jpg served at 512x512 (grid 1,32,32,
256 image tokens), --context-length 32768, --tool-call-parser qwen25, 400 output tokens.

- Noise: two nodes agree within 0.3% (1 stream 263.4 / 263.2 tok/s, 13 streams 77.5 / 77.3).
- Gate: deterministic over 3 cold runs, cached prefix == cold; against CPU fp32 teacher-forced top-1 45/48,
  CE 0.243 (832x480 was 60/61, CE 0.226). 512x288 (grid 1,18,32, 144 tokens): cold answer equals CPU fp32.
- Staggered arrivals (sglang_traffic_bench.py --stagger), chat 1.2k in / 400 out:
  1 stream TTFT 72 ms, 263 tok/s; 6 streams TTFT 78 ms, 99 tok/s each; 13 streams TTFT 83 ms, 72 tok/s each.
  Synchronized starts gave TTFT 180 / 400 ms at 6 / 13 streams: the bench, not the server.
- Moderation 522 in / 20 out: 127 ms alone (TTFT 55); 443 / 781 ms with 6 / 13 concurrent moderation streams.
- Image: first token 81-86 ms vs text 69-72 ms at 1 stream.

### Decode: the 32k context

- Measured: 4096-context server, same everything: 1 stream 284.5 (image) / 286.8 (chat) tok/s, 6 streams 130.8,
  13 streams 108.5 per stream, against 263.9 / 102.5 / 77.4 at 32768.
- Cause: the decode graphs are the context ladder (quarter, half, whole): 8192/16384/32768 at 32k, so a 1.6k-token
  row decodes over an 8192 context; 1024/2048/4096 at 4k (the 2048 graph).
- Ceiling (estimate): 1 stream reads ~6 GB of active weights a token over 4 x ~4.9 TB/s -> ~0.3 ms; 13 streams
  touch nearly all 128 experts a layer -> ~58 GB/step -> ~3 ms/step (~290 tok/s a stream). Decode is far from the
  bandwidth ceiling at 1 stream (3.8 ms) and the 13-stream target sits at it.
- Tried: an extra short decode context (SGLANG_NEURON_DECODE_CONTEXTS=2048 or 4096) in the 32k server crashes at
  warmup of batch 13 with a sequencer BAD_OPCODE (MD 0xb8, block 5), the signature of the R4 GpSimd constants in
  ac375fe. Batches 1-8 warm fine; a 4k-context server runs batch 13 at 1024-4096 fine. Still crashes with
  HEADSPLIT, BLKPRE or ATTN_HWDGE off. In test: QKV_ICOL off, LOWC_DECODE off, FUSED_NORM + NORM_DMA off, batch 16.
- Refuted: the tool-call parser (no effect at any load).

### Prefill

- Prefill buckets must be KV segment tiles (512, 1024, 2048, ...): a 522-token moderation prompt runs the 1024
  graph, a 1222-token chat the 2048 graph (--cuda-graph-bs-prefill 640/768/1280/1536 refused at launch).
- Host trace: ~40 ms launch-to-stream for ~0.5-0.8k tokens, ~53 ms for ~1.3k. Ceiling (estimate): ~3.4 TFLOP and
  ~60 GB of expert weights at 2048 tokens -> ~3 ms. Device profile of one image prefill in analysis.

