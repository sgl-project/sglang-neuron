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

## Current best (full stack, 2026-12-21, plugin 09ed50d, qwen3-vl f473e50)

Every merged opt-in win on together, on split serving: 1 prefill + 1 decode server, 4 chips each (TP16, LNC2), both
pods on -72, the plugin balancer in front with `--prefill-first-token`.
- Prefill: SGLANG_NEURON_PD_PREFILL_FIRST_TOKEN=1.
- Decode: SGLANG_NEURON_DEVICE_GRAMMAR_ROW_SPLIT=1, QWEN3_VL_LOWC_WIDE=1, SGLANG_NEURON_SAMPLER_GREEDY_TAIL=1, and
  `--max-running-requests 26 --max-total-tokens 65536 --cuda-graph-bs-decode 1 2 3 4 6 7 13 26`.
- Both: the customer config (SGLANG_NEURON_DEVICE_GRAMMAR=1, SGLANG_NEURON_SAMPLER=topk_topp,
  SGLANG_NEURON_SAMPLED_DECODE_O2=1, 32k context with SGLANG_NEURON_DECODE_CONTEXT_LADDER=2048,4096,
  QWEN3_VL_TOOL_NAME_EARLY=1, QWEN3_VL_VISION_GRID=1,18,32, `--tool-call-parser qwen`).
- Control: the previous best (dd140e5), the same servers (decode with the same buckets up to 26
  rows) without LOWC_WIDE and GREEDY_TAIL. Same prefill server
  throughout; the decode server restarted as control, stack, control, stack. Each cell is pass 1 / pass 2, medians.
- Greedy requests send temperature 0; sampled requests send temperature 0.7, top_p 0.8, top_k 20.

Gates, each decode start against the first control (cache flushed before each): image 3 cold runs identical (67
tokens) and equal to the control; greedy text 4/4; 13/13 constrained streamed (enum, json_schema, forced, strict
forced); 24/24 seeded sampled answers (plain chat and strict forced tool calls, four samplers). All four starts pass.
No request errors. The flags stack with no conflict. Warm-up from cache 1043 s for the stack (42 shapes) against
660 s (24 shapes).

Plain chat, 1.2k in, 400 out, staggered (first token ms; tok/s a stream):

| requests | streams | control first token | stack first token | control tok/s | stack tok/s |
|---|---|---|---|---|---|
| greedy | 1 | 77 / 81 | 78 / 78 | 265 / 264 | 285 / 284 |
| greedy | 6 | 77 / 83 | 76 / 82 | 158 / 158 | 168 / 168 |
| greedy | 13 | 77 / 78 | 77 / 77 | 124 / 124 | 124 / 124 |
| sampled | 1 | 75 / 77 | 77 / 75 | 264 / 264 | 264 / 264 |
| sampled | 6 | 77 / 77 | 77 / 77 | 159 / 158 | 158 / 158 |
| sampled | 13 | 77 / 78 | 77 / 77 | 124 / 124 | 124 / 124 |

Forced tool calls, staggered (first token ms; first argument ms; tok/s a stream):

| requests | streams | control | stack |
|---|---|---|---|
| greedy | 1 | 89 / 93 ; 193 / 199 ; 170 / 169 | 91 / 94 ; 197 / 192 ; 184 / 184 |
| greedy | 6 | 90 / 99 ; 260 / 271 ; 112 / 112 | 93 / 90 ; 255 / 256 ; 117 / 116 |
| greedy | 13 | 90 / 100 ; 282 / 292 ; 94 / 94 | 92 / 91 ; 288 / 288 ; 94 / 94 |
| sampled | 1 | 88 / 92 ; 190 / 198 ; 171 / 170 | 88 / 87 ; 182 / 180 ; 180 / 172 |
| sampled | 6 | 90 / 97 ; 257 / 259 ; 112 / 118 | 90 / 90 ; 243 / 253 ; 118 / 118 |
| sampled | 13 | 90 / 99 ; 290 / 291 ; 95 / 94 | 90 / 90 ; 272 / 280 ; 103 / 97 |

Moderation, 522 in, 20 out, end to end ms (beside 12 chat: chat tok/s in brackets):

| requests | run | control | stack |
|---|---|---|---|
| greedy | alone | 139 / 140 | 136 / 139 |
| greedy | beside 12 chat | 232 / 239 (124 / 124) | 231 / 231 (124 / 124) |
| sampled | alone | 139 / 141 | 140 / 140 |
| sampled | beside 12 chat | 231 / 239 (124 / 124) | 232 / 231 (124 / 124) |

Chat with the 512x295 JPEG, 400 out, all streams sent at once (first token ms; tok/s a stream):

| requests | streams | control | stack |
|---|---|---|---|
| greedy | 1 | 88 / 93 ; 264 / 264 | 92 / 91 ; 277 / 275 |
| greedy | 6 | 97 / 107 ; 157 / 157 | 102 / 98 ; 167 / 167 |
| greedy | 13 | 101 / 107 ; 123 / 123 | 102 / 102 ; 123 / 123 |
| sampled | 1 | 89 / 93 ; 264 / 264 | 92 / 88 ; 264 / 264 |
| sampled | 6 | 100 / 104 ; 157 / 157 | 101 / 120 ; 157 / 158 |
| sampled | 13 | 104 / 110 ; 123 / 123 | 100 / 104 ; 123 / 123 |

26 streams of chat, staggered (first token ms; tok/s a stream; aggregate tok/s; moderation beside 25 chat ms):

| requests | control | stack |
|---|---|---|
| greedy | 88 / 88 ; 53 / 53 ; 1316 / 1315 ; 454 / 472 | 83 / 82 ; 101 / 101 ; 2332 / 2335 ; 267 / 267 |
| sampled | 88 / 88 ; 53 / 53 ; 1316 / 1315 ; 454 / 472 | 82 / 82 ; 101 / 101 ; 2322 / 2322 ; 266 / 267 |

- What the stack adds: greedy chat at 1 stream 264-265 -> 284-285 tok/s (+7.5%, at the 285 target), greedy chat
  and images at 6 streams +6%, greedy tool calls +8% at 1 stream and +4% at 6, and 26 streams 53 -> 101 tok/s a
  stream (aggregate 1316 -> 2330 tok/s), with first token 88 -> 82 ms and moderation beside 25 chat 454-472 -> 267 ms.
- What it does not change: every sampled number at 1 / 6 / 13 streams (the greedy tail runs only when all rows are
  greedy), anything at 13 streams, first token, and moderation (136-140 ms alone, ~231 beside 12 chat). Sampled tool
  calls at 13 streams read 103 / 97 against 95 / 94 and first argument 272-280 against 290: each run sends different
  prompts and the sampled answers differ in length, so this is not counted as a gain.
- Still open against the targets: 285 tok/s for sampled requests (264), moderation ~115 ms (136-140).
- Scripts in /tmp/trf/joblogs/q3vl-fs-scripts, logs in /tmp/trf/joblogs/q3vl-fs-logs.

## Previous best (2026-12-21, plugin 0661b6a, qwen3-vl d4da8bf)

Recommended deployment, re-measured end to end with every merged win on: split serving, 1 prefill + 1 decode
server, 4 chips each (TP16, LNC2, so 8 chips for the pair), the plugin balancer in front with
`--prefill-first-token`. Prefill: SGLANG_NEURON_PD_PREFILL_FIRST_TOKEN=1. Decode:
SGLANG_NEURON_DEVICE_GRAMMAR_ROW_SPLIT=1. Both: the customer config (SGLANG_NEURON_DEVICE_GRAMMAR=1,
SGLANG_NEURON_SAMPLER=topk_topp, SGLANG_NEURON_SAMPLED_DECODE_O2=1, 32k context with
SGLANG_NEURON_DECODE_CONTEXT_LADDER=2048,4096, QWEN3_VL_TOOL_NAME_EARLY=1, QWEN3_VL_VISION_GRID=1,18,32,
`--tool-call-parser qwen`). Control: one normal 4-chip server with the same customer config, same node (-22),
right after. Each cell is pass 1 / pass 2, medians.

- Gates, split against normal (cache flushed before each): image 3 cold runs identical (67 tokens) and equal;
  greedy text 4/4; constrained 13/13 streamed (enum, json_schema, forced, strict forced). No request errors.

Plain chat, 1.2k in, 400 out, staggered (targets: first token 50-100 ms, 285 tok/s):

| streams | split first token ms | split tok/s | normal first token ms | normal tok/s |
|---|---|---|---|---|
| 1 | 79 / 79 | 262 / 261 | 71 / 73 | 267 / 267 |
| 6 | 83 / 84 | 158 / 159 | 73 / 79 | 142 / 142 |
| 13 | 77 / 78 | 124 / 124 | 75 / 75 | 104 / 104 |

Chat with the 512x295 JPEG, 400 out, all streams sent at once:

| streams | split first token ms | split tok/s | normal first token ms | normal tok/s |
|---|---|---|---|---|
| 1 | 93 / 91 | 258 / 263 | 83 / 81 | 266 / 266 |
| 6 | 104 / 108 | 157 / 157 | 334 / 252 | 150 / 150 |
| 13 | 118 / 114 | 123 / 123 | 502 / 493 | 112 / 112 |

Forced tool calls, staggered, greedy (first token ms; first argument ms; tok/s):

| streams | split | normal |
|---|---|---|
| 1 | 93 / 90; 197 / 199; 166 / 167 | 84 / 82; 178 / 174; 172 / 176 |
| 6 | 96 / 99; 266 / 278; 110 / 108 | 92 / 90; 246 / 249; 102 / 100 |
| 13 | 100 / 100; 295 / 293; 93 / 93 | 93 / 92; 282 / 290; 75 / 74 |

Forced tool calls, staggered, topk_topp (same columns):

| streams | split | normal |
|---|---|---|
| 1 | 91 / 90; 196 / 202; 166 / 167 | 83 / 84; 178 / 188; 176 / 176 |
| 6 | 97 / 98; 263 / 260; 116 / 116 | 88 / 91; 256 / 246; 104 / 100 |
| 13 | 99 / 99; 297 / 292; 94 / 94 | 91 / 92; 316 / 281; 78 / 81 |

Moderation, 522 in, 20 out, end to end ms (target ~115):

| run | split | normal |
|---|---|---|
| alone, 1 stream | 142 / 143 | 126 / 126 |
| 6 sent at once | 237 / 235 | 385 / 385 |
| 13 sent at once | 524 / 523 | 704 / 695 |
| one after another beside 5 chat streams | 197 / 196 (chat 160 tok/s) | 180 / 180 (chat 121) |
| one after another beside 12 chat streams | 239 / 237 (chat 124 tok/s) | 213 / 213 (chat 90) |

- Against the targets: first token is met for chat and tool calls at 1 / 6 / 13 streams on both (images sent 13
  at once: split 114-118 ms, normal ~500). 285 tok/s is not met (best 262-267 at 1 stream). Moderation ~115 ms
  is not met (126 normal, 142 split). 13 streams run with no errors on both.
- What split serving buys over the normal server: chat +12% / +19% tok/s at 6 / 13 streams, forced tool calls at
  13 streams +24% greedy and +20% topk_topp, image first token under load, and chat that keeps its pace beside
  moderation (124 against 90 tok/s at 12 + 1). What it costs: twice the chips; first token +6..11 ms and first
  argument +10..20 ms at 1 stream; 1 stream tok/s -2..6%; moderation +16 ms alone and +16..25 ms beside chat.
- Scripts in /tmp/trf/joblogs/q3vl-cb-scripts, logs in /tmp/trf/joblogs/q3vl-cb-logs.

## Customer asks (2026-12-19): the loop's first priority

The customer tested fork commit 92b5dac (TP16, 4 trn3 chips): greedy and topk_topp ran at 230 / 195 tok/s, about
0.1 s first token, 13 streams with no errors, images working. But every production request is a forced tool call,
and some use json_schema. Only the host sampler accepts grammars: about 95 tok/s, and at 13 streams first token p50
is about 23 s (fine at 6). Their three asks, with status:

1. **Constrained decoding on the device sampler** (tool_call, json_schema). Done, on vision behind
   SGLANG_NEURON_DEVICE_GRAMMAR=1 (default off), with SGLANG_NEURON_SAMPLER=topk_topp (or greedy) and the overlap
   schedule on (no --disable-overlap-schedule). Each step the host fills SGLang's xgrammar bitmask for the batch (as
   SamplingBatchInfo.update_regex_vocab_mask does); each rank unpacks its 9496-token vocabulary shard to a uint8 mask,
   uploads it with the step's inputs (reused while unchanged), and the sampler sets disallowed logits to -inf before
   greedy or the topk_topp pool. SGLang's grammar backend stays on (the plugin set it to none for device samplers).
   Under the overlap schedule a batch with a grammar row launches at its sample, which SGLang's worker already delays
   (delay_sample_func) until the previous result is processed, so the grammar has accepted the previous token; a batch
   without a grammar row launches at its forward, overlapped as before. The fused greedy LM head is off under the flag.
   - Gate: greedy answers token-identical to the host sampler (q3vl-trf-ghost, plain vision, batch sizes up to 7) on
     13/13 constrained requests: an enum probe the model would not follow unprompted ({"animal": "quokka", "legs":
     4}), 4 json_schema answers (491-548 tokens), 4 forced tool calls (17-372), 4 strict forced tool calls (277-800).
     Same with overlap off (q3vl-trf-gdev2) and on (q3vl-trf-gover).
   - Arguments are checked against the tool's schema only for `strict: true` tools: SGLang's qwen structural tag
     includes the parameter schema only for strict tools (OpenAI semantics). Without strict, the call's format is
     enforced but `{}` arguments or "score": "3" are legal (same on the host sampler). json_schema responses are always
     held to the schema.
   - Speed, 32k, topk_topp server, greedy forced tool calls (scripts/sglang_grammar_bench.py, ~1.2k in, up to 400 out):

     | Streams | device mask (vision d63478f) | before early inputs | overlap off | host sampler | plain chat, same server |
     |---|---|---|---|---|---|
     | 1 | 175.6 tok/s, 133 ms first token | 157-161, 138-142 ms | 130, 156 ms | 115, 176 ms | 249-250, 70-74 ms |
     | 6 | 102.5, 179 ms | 89-91.5, 191 ms | 84, 204 ms | 69, 216 ms | 131.2-131.7, 74 ms |
     | 13 | 76.4, 198 ms | 71-74.4, 200-211 ms | 63, 224 ms | crashes (below) | 97.0-97.1, 77 ms |

     The first column is the shipped path: early-built decode inputs, on with the flag
     (SGLANG_NEURON_DEVICE_GRAMMAR_EARLY_INPUTS=0 turns them off), q3vl-trf-gearly.
     No errors in any run. Plain chat with the flag on equals topk_topp without it (q3vl-trf-gsplov: 246.6 / 131.4 /
     97.1): the mask costs nothing with overlap on. Overlap off costs plain chat 46 / 35 / 26% (q3vl-trf-gsplno:
     134.2 / 85.5 / 71.8).
   - Refuted: plain decode graphs for grammar-free batches beside masked twins (SGLANG_NEURON_DEVICE_GRAMMAR_SPLIT,
     branch q3vl-device-grammar-split, not merged). Not needed, since the mask costs nothing with overlap on; and it
     cannot work as built: decode graphs compile with keep_tensor_guards_unsafe, so a call with one more kwarg reuses
     the plain graph (no NEFF recorded for any of the 21 twins; the SPMD check refused warmup, q3vl-trf-gsplit).
   - Remaining gap: a grammar step cannot overlap the next: 6.2 ms a step at 1 stream against 4.0 ms for plain chat.
     Host time split (q3vl-trf-gtrace, host trace on rank 0, merged vision; repeat 157.6 / 88.9 tok/s at 1 / 6
     streams): at 1 stream the step is the token wait 3.12 ms (the device running the previous step), the deferred
     launch 1.44 ms (input build 0.42, submit 0.66, grammar fill 0.07 of which xgrammar 0.06, mask unpack and upload
     0.06), the result 0.18 and the next forward's scheduling (run_batch 0.62, receive 0.25, select 0.21, stream
     0.10); accept_token 0.01. At 6 streams: 10.74 ms a step, fill 0.31, upload 0.15, deferred launch 1.91. The
     grammar work is about 0.15 ms of 6.2: the cost is the ordinary input build and submit moved onto the critical
     path. Next (q3vl-trf-gearly, branch q3vl-grammar-early-inputs, SGLANG_NEURON_DEVICE_GRAMMAR_EARLY_INPUTS=1):
     build the step's inputs at its forward, overlapped, and fill and upload only the mask at the launch.
     Result: greedy forced tool calls 175.6 / 102.5 / 76.4 tok/s at 1 / 6 / 13 streams, first token 133 / 179 / 198
     ms, against 157-161 / 89-91.5 / 71-74.4 on merged vision (two runs); 13/13 constrained answers token-identical to
     the host sampler; no errors. A win, merged to vision (d63478f), on by default under the flag.
   - Host time split at 11-13 rows with early inputs (same run's trace): 11.92 ms a step (plain chat at 13 streams
     about 10.3). The token wait is 7.22 ms (the device); then on the critical path the deferred launch, 1.84 ms:
     xgrammar's fill 0.62 ms (13 rows one at a time, about 48 us a row), the mask's unpack and upload 0.35 ms (13 x
     9496 bytes a rank), submit 0.68 ms; and 0.45 ms of result handling after the wait. At 1 stream the step is now
     5.70 ms (was 6.23), the deferred launch 0.99 ms. Candidates: fill the rows in parallel (xgrammar's batch matcher
     fills with a thread pool), and upload the packed int32 words (about 15 KB at 13 rows) and unpack on the device
     with constant bit tests (no shifts of negative int32).
   - Both refuted in one pod on one node (q3vl-trf-gab: control, batch fill, control, packed; branch
     q3vl-grammar-fill-pack, not merged), forced tool calls at 1 / 6 / 13 streams: controls 174.0-174.8 /
     94.4-98.3 / 76.6-77.1 tok/s (6 streams moves about 4% between controls; 1 and 13 hold within 0.5%). xgrammar's
     batch matcher (SGLANG_NEURON_DEVICE_GRAMMAR_BATCH_FILL=4): 161.8 / 93.9 / 77.0, slower at 1 stream (its thread
     pool costs more than it saves on 1-13 rows, with 16 ranks each running one). Packed words unpacked in the graph
     (SGLANG_NEURON_DEVICE_GRAMMAR_PACKED=1): 174.9 / 103.0 / 76.9, within noise. Plain chat at 13 streams 96.5-97.2
     in all four; all four token-identical to the host sampler on 13/13.
   - Offline cap for a speculative launch on the previous step's mask (xgrammar 0.2.7 replay of the 7 schema-held
     answers, re-tokenized: 4 json_schema, 3 strict tool-call arguments; 2961 steps): the next mask equals the current
     one at 87.7% of steps (inside strings). A batch can launch early only if every row's mask is unchanged: 87.7% at
     1 row, 45.6% at 6, 18.3% at 13. Upper bound, if a miss costs only today's grammar step: 238 / 111 / 80 tok/s at 1
     / 6 / 13 streams against 175 / 98 / 77. If a miss also wastes the speculative step, 13 streams gets slower. Worth
     building only for small batches, or with per-row acceptance.
   - First token of a forced tool call, 2026-12-20: 144-150 / 182-193 / 205-224 ms -> 83-88 / 90-94 / 94-95 ms at
     1 / 6 / 13 streams with QWEN3_VL_TOOL_NAME_EARLY=1 (the name chunk with the first token instead of after the
     parser's ~10-token holdback; see Progress). Time to the first argument chunk is unchanged.
   - Host sampler at 32k with a 13-row decode graph crashes in warmup: NRT 1004, a sequencer fatal on every core at
     the first run of the 13-row, 32k-context graph, on two nodes (-59, -9), on plain vision f29b4e1 and on the
     grammar branch. Batch sizes up to 7 warm clean. The customer reported 13-stream host numbers, so their host
     graph set differs (older head 92b5dac or fewer decode graphs).
2. **Smaller decode buckets at 32k.** Supported: SGLANG_NEURON_DECODE_CONTEXT_LADDER=2048,4096 with
   `--cuda-graph-bs-decode "1 2 3 4 6 7 13"`. It replaces the shorter contexts; SGLANG_NEURON_DECODE_CONTEXTS adds
   graphs, and the extra graphs crash warmup (NRT 1004), which is what the customer hit. All the 32k numbers here run
   the ladder. Re-checked 2026-12-19 on head a723652 with the customer's sampler (q3vl-trf-tk32,
   SGLANG_NEURON_SAMPLER=topk_topp, 32k, ladder 2048,4096, batch sizes up to 13): warmup clean, image gate PASS, no
   errors; 1 / 6 / 13 streams 236.2 / 124.9 / 96.8 tok/s (greedy default 306 / 154 / 108), first token 75-80 ms,
   moderation 149 ms at 1 stream. Done.
3. **A 512x288 vision grid.** Supported: QWEN3_VL_VISION_GRID=1,18,32 (16-pixel patches; h and w even for the 2x2
   merge) is exactly 512x288, 144 image tokens against 390 at 832x480. Images are resized to the grid. Gated on
   2026-12-18 (plugin 92b5dac): the cold answer at grid 1,18,32 equals the CPU fp32 reference (q3vl-trf-ref288).
   Re-gated 2026-12-19 on head a723652 (q3vl-trf-g288): 3 cold runs identical, cached prefix identical, answer
   word for word equal to the CPU fp32 reference; first image request 111 ms to first token, 307 tok/s.

From now on every speed number is taken on forced-tool-call traffic as well as plain chat: scripts/sglang_traffic_bench.py
gets a mode that sends `tools` with `tool_choice` naming a function (and one with `response_format` json_schema).
The first numbers are the host-sampler baseline on the current head at 1, 6 and 13 streams.

## Known pressure points

1. Moderation: 20 output tokens at ~3.4 ms each is ~65 ms, leaving ~50 ms for first token at 500 tokens in.
2. The 512x295 image gives about 144 image tokens instead of about 390: a new compiled bucket for the vision tower and prefill.
3. The reference deployment runs FP8 weights; this plugin runs bf16. FP8 is a possible decode lever and needs its own gate.
4. Open bug (2026-12-22, ledger 699edc73610064c8): SGLANG_NEURON_PREFILL_PACK does not work with EAGLE-3 speculative
   decode. The server dies while warming up the 3072 packed bucket with KeyError 'spec_carry_row'
   (eagle3.Eagle3PrefillExecution.forward). The packed input build (`_packed_vision_inputs`) uploads no
   spec_next_ids or spec_carry_row, and the speculative prefill step carries only one request's row. Until it is
   fixed, a speculative server runs with PACK off.

## From the text-only handoff (qwen3-vl docs/SGLANG_TEXT_HANDOFF.md)

- Already on `vision`: selective/fused/batched decode, fused gate/up, no-swap and Scalar down loads, norm DMA and bf16 gamma, the three attention flags, eager affinities, decode contexts.
- Not ported, paths `vision` doesn't run: the batched-experts tuning (GU_COLTILE, DOWN_ROWGROUP, DOWN_ROWSTORE, DOWN_LOAD_SYNC_*), because `vision` decodes 1-16 rows on the low-latency MoE kernel; the prefill ladder, CTE_HWDGE, PREFILL_AR_REAL and AFF_ONEHOT, because `vision` uses expert-parallel prefill.
- Candidates: fp8 experts (text branch: 6/13 streams 7-11% faster, no 1-stream gain); a tuned prefill size for ~500-token moderation prompts.
- Accuracy gate to add: GSM8K-500 at 8 parallel gives identical answers run to run.
- Don't redo: the handoff's "Tried and dropped" list, and n-gram speculative decoding (lost at 1 and 13 streams).

## Loop command

```
/loop Use the e2e-latency-optimization skill on trn3-dev1 for the customer traffic profile in docs/TRAFFIC_LOOP.md, Qwen3-VL-30B-A3B-Instruct on the sglang-neuron plugin, fork branch vision (current shipping defaults are the baseline). For stuck or hung nodes follow the bad-node-check skill and reboot a hung node without asking. Pick up the uncommitted handover work in ~/qwen3-vl (scripts/vision_prompt.py and scripts/qwen3_vl_hf_reference.py edits for JPEG and 512 px images, new scripts/sglang_traffic_bench.py, media/cat_512x295.jpg); no cluster jobs were launched yet. One replica = the customer's 4-chip unit; confirm what that is on trn3 (cores, TP) before the first run. Traffic: text-only, or text plus one JPEG image resized to at most 512 px on the longer side (about 512x295; use a 512x512 bucket), about 1.2k tokens in and 400 out, streaming chat completions with the qwen tool-call parser, 32k context. Moderation calls: about 500 in, 20 out. Load: about 6 requests in flight on average, 13 streams with no queueing. Targets: first token 50 to 100 ms, 285 tok/s per request, moderation call about 115 ms end to end, 13 streams per replica. First reproduce the baseline on this traffic and measure the noise floor. Then, for each phase (JPEG decode and resize, vision tower, prefill, decode at 1, 6 and 13 streams, moderation end to end), give the measured breakdown, the ceiling at hardware peak with its inputs, and the reason for the gap, comparing against the 832x480 runs already done. Rank by measured minus ceiling, test the largest gap at the smallest decisive scale, ship wins behind opt-in flags, gate every change on the answer matching eager, and re-measure end to end. Record progress in docs/TRAFFIC_LOOP.md. Commit to the vision branch on the fork. Keep every free node busy with the next experiment on the largest gap. Watch every running job with a monitor on all pods and check each artifact the moment it is made. Report in a few lines. Never stop to ask, and don't open a PR without asking. First priority: the three customer asks in "Customer asks" (constrained decoding on the device sampler, 32k decode buckets, the 512x288 grid), measured on forced-tool-call traffic; when all three are done, prepare the customer update.
```

## How the loop runs

- Self-paced /loop: a pod monitor (every job's status changes, gate, bench and crash lines) is the wake signal,
  with a ~25 min fallback wakeup. Every artifact (gate dump, bench line, profile tar, crash log) is read the moment
  the monitor reports it, and the job is deleted once its log is saved, so its devices go to the next experiment.
- Skills: e2e-latency-optimization (baseline and noise, CPU fp32 gate, breakdown and ceiling, smallest decisive
  test, opt-in flag, ledger), staged-scaling-optimization (one replica first, each phase broken into measured
  operations and compared with known-good configs: the 4k-context server and the 832x480 runs),
  neuron-3run-benchmark and neuron-profile-diagnose / neuron-nki-profile-querying (device profiles: one serving
  window per graph, engine and source-line attribution), bad-node-check (stuck nodes), no-invented-constructs
  (statuses name things in plain words).
- Gate for every candidate: 3 cold runs identical, cached prefix vs cold, and the answer scored by the CPU fp32
  model (teacher-forced top-1 and cross-entropy); the bar is the baseline's 45/48, CE 0.243 at 512x512.
- Ledger: docs/traffic_ledger.jsonl (local, gitignored), every run including crashes and refutations.
- Nodes: a node whose pods sit in Terminating, or in Error with no crash in the program's own log (a runtime that
  cannot open a device, a sandbox that cannot be created, a kill that times out), is rebooted at once with no
  question asked: cordon, force-delete its stuck pods, reboot the instance, wait for Ready, run a test pod,
  uncordon. A pod in Error from a traceback in my own program is a result, not a node fault. Other people's
  running pods are never touched.
- Storage: jobs never write to /var/mdl on the critical path (serve, warmup, bench). Weights, compile caches, gate
  dumps and profiles live under /cache (node hostPath /opt/qwen3-vl-30b-a3b); only the older 8B yamls mount
  /var/mdl.
- No step waits for permission: experiments, launches, deletes of the loop's own jobs, reboots and commits to the
  fork's vision branch go ahead and are reported after. Only a PR is asked first.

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
- Tried: an extra short decode context (SGLANG_NEURON_DECODE_CONTEXTS=2048 or 4096) in the 32k server dies at
  warmup of the first 13-row short-context graph (sequencer BAD_OPCODE MD 0xb8 block 5, or a 30 s execution
  timeout; NRT 1004). Each of these still crashes: HEADSPLIT, BLKPRE, ATTN_HWDGE, QKV_ICOL off; LOWC_OMS=vector,
  LOWC_OQ=s; LOWC_MAX_TOKENS=8; max running 16; EP prefill and hybrid HWDGE off (3.6 GB a rank freed, so not
  capacity); SGLANG_NEURON_HBM_TAIL_GUARD=1 (not instruction placement at the arena top); 9 decode graphs with the
  4096 rung swapped in for the quarter and half (not the graph count: a 4k server with 20 decode graphs runs).
  QWEN3_VL_MOE_LOWC_DECODE=0 avoids it but is slower (1 stream 234 tok/s, 13 streams 75).
- Finding: the 13x4096 program that dies is byte-for-byte the same program (hash 1fa6f99d974e11f5) that runs and
  serves when only 13-row graphs are loaded; every crash comes right after the 8-row 32768-context graph ran. The
  failure depends on the programs run before it, not on the graph. Root cause open.
- Measured: 13-row step 9.1 ms at a 4096 context vs 12.1 ms at 8192 (server's pure-decode gen throughput 1076
  tok/s at 13 rows, 8192 context).
- Win (a24ef5d, opt-in SGLANG_NEURON_DECODE_CONTEXT_LADDER=4096 with --cuda-graph-bs-decode 1 13): decode graphs
  1 and 13 rows at 4096 and 32768 only. Every batch of 2-13 rows runs the 13-row graph. Staggered traffic:
  1 stream 288.0 tok/s, first token 70 ms, moderation 120 ms; 6 streams 102.7, first token 77 ms; 13 streams 92.7,
  first token 76 ms (baseline 263.4 / 127 ms / 99 / 72.3). Gate: 3 cold runs identical, cached prefix identical,
  CPU fp32 45/48, CE 0.2431 (= baseline). Shipped default-on in the vision job above 4k context (qwen3-vl
  f03078a: LONG_DECODE_BS="1 13", LONG_DECODE_LADDER=4096). With the 4096 rung added to the ladder instead (4
  contexts) and batches 1 13 or 1 2 4 13, the 13x32768 graph dies right after 13x16384.
- Refuted: the tool-call parser (no effect at any load).
- Win (qwen3-vl 163c4f7, LONG_DECODE_LADDER=2048,4096): the 1- and 13-row graphs over 2048, 4096 and 32768. 1 stream
  296.9 tok/s, first token 69 ms, moderation 117 ms; 6 streams 109.5; 13 streams 98.5, first token 75 ms. A 2048
  ladder alone gives the same numbers. Gate: 3 cold identical, cached prefix identical; the answer is the one the
  4k-context server gives (its image row runs a 2048 graph too); CPU fp32 57/61, CE 0.256 against the baseline's
  45/48, CE 0.243 on its own answer, and both first differ from the CPU answer at the same word ('Blue' for 'A',
  logit gap 0.43). The CE is 5% above the baseline's on a different answer: shipped as a context-rounding change,
  flagged here.
- Win (qwen3-vl 29f5a5d, then b2835de): decode graphs of 1, 3, 6 and 13 rows (LONG_DECODE_BS="1 3 6 13") over
  2048, 4096 and 32768. Staggered traffic: 1 stream 297.2 tok/s, moderation 117 ms; 3 streams 170.5 (140.1 with
  1 6 13), moderation 247 ms at 3; 6 streams 134.9 (109.5 with 1 13), moderation 391 ms at 6; 9 streams 104.8;
  13 streams 98.6. First token 69-75 ms at every load. Gate answers byte-identical to the CPU-scored config (the
  gate runs one request at a time, so it checks the 1-row graph only). Crashes at warmup: 1 3 6 9 13 (the 13x2048
  graph right after 9x32768).
- Refuted: 13 rows on moe_block_tkg (LOWC_MAX_TOKENS=8): 13 streams 72.7, 6 streams 78.6 (moe_lowc_bf16 ~26%
  faster); LOWC_MIN_TOKENS=6 (the job runs every bucket on lowc at MIN 1): 1 stream 242.6.
- Profile, 6 rows at 2048 (shipped): 6.93 ms a step: experts 2.52 ms, attention 2.10 ms, collectives 0.82 ms. The
  attention costs ~2.1-2.3 ms a step at 6x2048 and at 13x4096 alike (~44 us a layer) against an estimated
  ~0.24 ms of KV reads at 6 rows: a per-layer fixed cost, the next target (attention option sweeps in test).
- Profile, 13 rows at 4096 (shipped 4096 ladder): 9.06 ms a step: experts (moe_lowc_bf16) 3.43 ms, attention
  2.34 ms + its DMA work (attn_hwdge 0.56, custom-call 0.67), collectives 0.80 ms (194 all-reduces at 14 us in a 2-step window: 98 a step),
  semaphores 0.34 ms; Tensor engine 67%. Estimate: ~73 distinct experts a layer at 13 x 8 picks, ~2.06 GB a rank
  a step, ~1.7 ms at HBM rate, but ~3.5 ms of 128x128 stationary-weight loads on the PE: the expert kernel sits at
  the PE load bound. 285 tok/s at 13 streams needs a ~3.5 ms step: below the sum of these floors' estimates
  (~3.2 ms) only by a little, so that target needs a different expert formulation (e.g. fewer, larger PE loads).
- Profile, 1 row at 8192 (32k baseline): 3.78 ms a step: attention 1.25 ms (it reads every slot of the context),
  experts (moe_lowc_t1) 1.02 ms, collectives 0.56 ms (192 all-reduces at ~10 us), semaphores 0.20 ms.

### Prefill

- Win (qwen3-vl 16156bc): a 2-row graph, LONG_DECODE_BS="1 2 3 6 13". 2 streams 193.7 tok/s a stream against
  176.5 on 1 3 6 13 (moderation at 2 streams 188 against 194 ms); 1, 3, 6 and 13 streams unchanged (297, 172.9,
  135.0, 98.6). Gate PASS.
- Refuted: SGLANG_NEURON_MOE_HYBRID_HWDGE=0: 6 streams 130.4 (134.9), 13 streams 96.7 (98.5), moderation 122 ms
  alone (117).
- Win (qwen3-vl 0b92139): a 4-row graph, LONG_DECODE_BS="1 2 3 4 6 13". 4 streams 162.9 tok/s a stream against
  137.4 (moderation at 4 streams 286 against 309 ms); 1, 5 and 6 streams unchanged (297.8, 136.6, 132.0). Gate PASS.
- Control (shipped 1 2 3 6 13, rerun): 1 stream 297.7, 6 streams 132.0, 13 streams 98.6, moderation 117 / 394 /
  712 ms. The 6-stream number reads 132.0 today against 134.9-135.0 earlier: comparisons use the same-day control.
- Refuted: QWEN3_VL_LOWC_NBUF=6 (13 streams 80.4); QWEN3_VL_PREFILL_SP=0 (6 streams 130.6, 13 streams 96.9, and
  the cached-prefix answer differs from cold at word 5).
- Crashed at warmup (NRT 1004): a graph between 6 and 13 rows in every form tried (1 2 3 6 8 13; 1 2 3 6 9 13 over
  4096 alone), and QWEN3_VL_LOWC_QMAP=sa on the shipped set: the same program-sequence-dependent crash.
- FP8 experts in the decode kernels (opt-in QWEN3_VL_MOE_LOWC_FP8=1, plugin 63a9137; default off, off is the
  old code): e4m3fn expert weights, one power-of-two scale per layer for gate/up and one for down (max over the TP
  group), the fp8 copy replaces the bf16 decode copy (~4.0 -> 2.0 GB a rank). On shipped 1 2 3 4 6 13: 1 stream
  306.0 tok/s (297.7), moderation 115 ms (117); 4 streams 175.6 (162.9); 6 streams 144.8 (132.0), moderation
  378 ms (394); 13 streams 107.2 (98.6), moderation 692 ms (712); first token unchanged. FAILS the CPU gate:
  58/64, CE 0.320 against the shipped answer's 57/61, CE 0.256 (first CPU disagreement at token 23, logit gap
  0.08; most gaps under 0.3). Not on by default; the customer's reference deployment runs FP8 weights, so it is
  a quality trade-off for them to choose.
- Refuted (expert-kernel tiling and DMA on shipped 1 2 3 4 6 13, control 297.7 / 132.0 / 98.6): TSO=8 (13 streams
  95.4), LAST=0 (6 streams 129.8), TS=12 (6 streams 96.2, 13 streams 62.7), OQ=s (1 stream 294.8, 13 streams
  97.2), OVAT=1 (13 streams 95.8); a 5-row graph (5 streams 139.3 against 136.4 but 1 stream 290.8).
- Win (qwen3-vl c843c20): a 7-row graph, LONG_DECODE_BS="1 2 3 4 6 7 13". 7 streams 126.6 tok/s a stream against
  108.1 (padded to 13), moderation at 7 streams 432 against 464 ms; 1, 6 and 13 streams unchanged (297.2, 131.9,
  98.6 against 297.7, 133.2, 98.7). Gate PASS. A 7-row graph in place of the 6-row one costs 6 streams 129.4.
  The 8- and 9-row graphs still crash warmup: with NEURON_LAUNCH_BLOCKING=1 the crash is a collective hang
  ("TOPSP missing collectives status" on every rank, 30 s execution timeout) followed by the BAD_OPCODE.
- Accuracy at concurrency: the job's batch gate (GATE_BATCH=n identical concurrent requests) gives 3/13 and 2/6
  answers identical to the 1-stream one (2/6 on an earlier commit too). The commonest 13-way answer through CPU
  fp32: 45/48, CE 0.243, the original baseline's answer word for word: the multi-row graphs cost no accuracy.
- FP8 by part (plugin fork branch q3vl-lowc-fp8-col): probes that round only one part through fp8 on the bf16
  kernels: gate/up 58/61, CE 0.239; down 57/61, CE 0.256 (the shipped answer); both (the full-fp8 kernel) 58/64,
  CE 0.320. The real gate/up-fp8 kernel (QWEN3_VL_MOE_LOWC_FP8=1 QWEN3_VL_MOE_LOWC_FP8_PART=gu, 0ca91f2; down
  bf16, ~30% fewer expert bytes): 1 stream 303.9 (297.7), 4 streams 171.0 (162.8), 6 streams 141.1 (133.2),
  13 streams 102.8 (98.7), moderation 116 ms; CPU score mixed: 59/62 (better) but CE 0.288 (worse), all three
  disagreements near-ties. Not on by default until a teacher-forced gate over several prompts decides it.
  Refuted: per-column fp8 scales (no accuracy gain on the CPU check, 6 streams 140.9 vs 144.8 per-layer) and fp8
  double-row gate/up (slower than plain fp8 at every load).
- Refuted / no change: K transposes batched in the 13-row attention (QWEN3_VL_MOE_ATTN_KBATCH, fork branch
  q3vl-attn-fixed: 13 streams 99.0 vs 98.7); QWEN3_VL_LOWC_OMS=vector (within noise).
- Measurement: a trn3 node has 16 devices and a replica uses 4, but two timed servers on one node cost ~7% at
  1 stream (277 vs 297 tok/s, moderation 124 vs 117 ms): each timed run gets a node to itself. Run-to-run noise
  alone: 6 streams 132.0-133.4, 13 streams 98.6-99.0.
- Profile, 13 rows at 2048 with full fp8 experts: 7.59 ms a step: experts 2.71 ms, attention ~3.0 ms
  (attention_tkg 1.88, custom-call 0.63, attn_hwdge 0.33, block 0.15), collectives 0.80 ms.
- Profile, 1 row at 2048 (shipped): 3.59 ms a step (server 3.37 ms at 297 tok/s): experts (moe_lowc_t1) 1.05 ms,
  attention 0.96 ms (attention_tkg 0.76, block 0.15, paged 0.06), collectives 0.72-0.79 ms (98 a step),
  semaphores 0.21 ms, output projection 0.12, QKV 0.11; compute 2.21, DMA issue 0.38, exposed wait 0.21 ms.
  Shortening the context from 8192 to 2048 cut attention 1.25 -> 0.96 ms only: the rest is per-layer fixed cost.
- Prefill buckets must be KV segment tiles (512, 1024, 2048, ...): a 522-token moderation prompt runs the 1024
  graph, a 1222-token chat the 2048 graph (--cuda-graph-bs-prefill 640/768/1280/1536 refused at launch).
- Host trace: ~40 ms launch-to-stream for ~0.5-0.8k tokens, ~53 ms for ~1.3k. Ceiling (estimate): ~3.4 TFLOP and
  ~60 GB of expert weights at 2048 tokens -> ~3 ms.
- System trace (TP0, 1 stream, 32k baseline): 2048-token prefill 54.3-54.6 ms on device, the smaller prefill
  program 38.5 ms median even for a 1-token cached prompt, vision tower 7.1 ms; image first token ~ tower 7 +
  prefill 54 + host ~9 ms. The first decode launch after a prefill blocks 57 ms on the host (run_decode's
  input_ids.to("cpu")).
- Device profile, 2048-token prefill (33.8 ms profiled): semaphore waits 8.95 ms (26.5%), collectives alone 7.2 ms
  (21.3%), MoE blockwise matmul (bwmm_shard_on_I) 6.7 ms, moe_cte_bf16 2.9 ms, QKV 1.0 ms; Tensor engine 43.9% of
  instruction time. Waits and collectives are about half the profiled execution. Coherence: the profiled
  execution (33.8 ms) is 38% shorter than the same program in the serving system trace (54.3 ms), so about 20 ms
  of each 2048-token prefill is outside the instruction stream (input copies, rank skew or launch); not yet
  attributed.
- Refuted: the prefill expert all-reduce split into 2 or 4 row blocks (SGLANG_NEURON_PREFILL_AR_PIECES): first
  token 69-73 / 77 / 83 ms and decode unchanged at every load.
- Measured (host trace of q3vl-trf-mix, plugin 4490e1b, `--stagger --mixed`): one 522-token moderation prefill
  stalls the running chat decode batch 44.5 ms (p50, 32 cases at 6 in flight and 39 at 13). A normal decode step
  is 5.8 ms at 5 rows and 7.5 ms at 12, so the stall costs 6-8 decode steps. Of the 44.5 ms, 42.2 ms is the first
  decode launch after the prefill, which blocks on the host until the device finishes the prefill. The device runs
  one program at a time, so the stall is device time, not host time. A 1222-token chat prefill stalls decode
  58.5 ms.
- Prefill time does not depend on fill. The first-decode block, which is the prefill's device time plus ~1-2 ms,
  reads ~38.7 ms after a 70-token prompt (512 graph), ~42 ms after 522 tokens (1024 graph) and ~57 ms after
  1222 tokens (2048 graph). That is ~33-35 ms of fixed cost plus ~10-15 ms per 1024 tokens.
- Fixed work in one prefill call on the shipped path (EP prefill, QWEN3_VL_PREFILL_SP=1, 48 layers):
  - Collectives: 2 all-gathers and 2 reduce-scatters a layer, plus one final all-gather, so 193 calls. Each moves
    T x 2048 bf16 (4 MB at 1024 tokens). At the decode per-call floor (98 calls in 0.72-0.79 ms, ~7.7 us each)
    that is ~1.5 ms. At the 2048 profile's bandwidth (7.2 ms for 8 MB a call), it is ~3.6 ms more at 1024 tokens.
    Collectives therefore explain about 5 ms of the ~35 ms fixed cost. With the semaphore waits they explain at
    most ~10 ms.
  - Weights read: 8 local experts a layer in bf16 (~3.6 GB a rank in all) plus attention (~0.2 GB). About 3 ms at
    ~1.2 TB/s a rank. At 522 tokens every local expert gets ~30 tokens, so the hybrid kernel's skip of empty
    blocks saves nothing.
  - Compute: ~6 TFLOP at 1024 tokens over 16 ranks, under 1 ms. The image splice (one-hot [T, 257] matmul against
    resident zero rows) and the LM head on one row are negligible.
  - Host: launch ~5 ms (submit 3.2-3.5 ms), which overlaps the device. Ceiling for the 1024 graph: ~4-5 ms against
    ~40 ms measured.
- Hypothesis (to test on the 1024 / 2048 device profile, q3vl-trf-pfprof): the ~33 ms fixed cost sits mostly
  outside the instruction stream (the ~20 ms unattributed at 2048), in per-layer semaphore waits (rank skew under
  expert parallelism), or both. It is not in bytes, FLOPs or collective bandwidth. Kill criteria:
  - If the 1024 graph's profiled execution is within 5 ms of its serving time and semaphores plus collectives are
    under 8 ms, the fixed cost is in the kernels; then rank the kernels instead.
  - If the profiled 1024 execution is ~15-20 ms while serving reads ~38 ms, the gap is outside the stream; then
    attribute it from the system trace (input copies, program switch, launch).
- Planned fix, chosen by the profile:
  - Skew-bound: run the 512 / 1024 prefill graphs' experts tensor-parallel, which is balanced across ranks by
    construction. A new opt-in flag would select this.
  - Outside the stream: remove the per-call input staging or the program-switch cost behind a new opt-in flag.
- System trace (q3vl-trf-pfprof, node 22, shipped, plugin 4d5a9f9): small prefill graph 40.7 ms on the device,
  of which collectives are 10.7 ms (195 calls, ~55 us each). The 2048 graph is 55.7 ms with collectives 19.1 ms
  (195 calls, ~98 us each). Outside collectives, 30.0 and 36.5 ms: doubling the tokens adds only 6.5 ms, so
  ~24 ms of non-collective device work is fixed. Program switch 0.05 ms, launch path well under 1 ms.
- Serve-window device profile (q3vl-trf-pfwin, plugin 98e5cc8; two 2048 prefills and one 1024 prefill among
  decodes; `neuron-explorer view -d` on the session directory with the NEFFs copied in, since repeated `-n` loads
  only one):
  - Collectives at ~100 GB/s bus: 1024 is 97 all-gathers at 38.4 us plus 96 reduce-scatters at 42.0 us (7.8 ms);
    2048 is 72.6 / 69.7 us (13.8 ms).
  - Averaged over the three prefills: expert matmul (bwmm_shard_on_I) ~6.6 ms; attention_cte ~4.2 ms;
    copy-drain waits (DRAIN) ~4.2 ms; segmented and cached attention ~1.5 ms; the expert wrapper (moe_cte_bf16)
    ~1.5 ms; the hybrid loop's COMPARE_BRANCH ~1.6 ms; qkv_cte ~1.0 ms.
- Settled: the prefill reads its own bf16 expert-parallel copy (gate_up_ep / down_ep, 75.5 MB a layer, 3.6 GB a
  rank). The FP8 copy is decode-only.
- Refuted: fp8 prefill experts (QWEN3_VL_MOE_EP_PREFILL_FP8=1, fork branch q3vl-pf-fp8 facd44b, unmerged),
  e4m3fn with per-column scales through the hybrid kernel's quant path. Weights fell 10.15 -> 8.46 GB a rank, so
  the flag took effect. Same node (59, shared with other users' pods), fix against control:
  - 1-stream first token 82 / 75 ms; moderation 147 / 143 ms.
  - Mixed 6: moderation 204 / 199 ms (p90 275 / 262); chat 106.3 / 109.5 tok/s.
  - Plain 13: 94.3 / 95.5 tok/s. Mixed 13: moderation 241 / 237 ms (p90 389 / 381); chat 81.5 / 83.8 tok/s.
  - Teacher 410 / 409 of 417.
  Slightly worse everywhere. Halving the expert bytes buys nothing, so the expert-weight reads are not the fixed
  cost (the per-tile fp8 -> bf16 upcast costs more than the bytes save).
- Host split of one prefill (mixed and 13-stream traces):
  - The prefill launch is ~5 ms (submit 3.2-3.8 ms, against 0.8 ms for a decode's; fence 0.3-2.2 ms; inputs
    0.3-0.5 ms). The next decode launch then blocks 42 ms after a moderation prompt, 55-57 ms after a chat
    prompt, which is the device prefill.
  - The "25 ms launch" seen at 13 streams is back-to-back prefills: the second launch waits for the first one's
    device time (38 ms).
- Per-prefill device split (same serve-window profile, pq_wall PQW_EACH_MS on qwen3-vl pf-gate):
  - 1024 prefill, 40.7 ms: semaphore waits 10.3, collectives alone 9.3, expert matmul 7.0, expert wrapper 2.6,
    QKV 1.8, segmented / cached attention 1.2 + 0.9, loop checks 0.6.
  - 2048 prefill, 55.5-56.2 ms: collectives alone 17.1-17.6, semaphore waits 11.3-11.4, expert matmul 7.2-7.3,
    attention 5.2, QKV 3.2-3.3, expert wrapper 2.7.
  - The experts barely grow with tokens (7.0 -> 7.3 ms), and fp8 weights did not help, so they are not
    bandwidth-bound.
  - The semaphore waits are fixed, ~55 us on each of the 193 collective calls (decode-size collectives take
    8 us). The next lever is fewer collective calls per prefill, not fewer bytes.
- Refuted: the prefill direct submit (SGLANG_NEURON_PREFILL_DIRECT_SUBMIT=1, fork branch q3vl-pf-direct cd4aafc,
  unmerged). It bound and went direct for each prefill bucket after its 64 shadow steps. Same node (9), fix
  against control:
  - Moderation alone 141 / 145 ms.
  - Mixed 6: moderation 199 / 201 ms (p90 262 / 261); chat 109.1 / 107.8 tok/s.
  - Plain 13: 95.5 / 95.6 tok/s. Mixed 13: moderation 237 / 238 ms (p90 360 / 349); chat 83.2 / 83.3 tok/s.
  - Teacher 409 / 411 of 417.
  - Host trace: the hand-off excluding the fence fell only 2.07 -> 1.55 ms (1024) and 2.06 -> 1.27 ms (2048). The
    program-switch fence inside it grew (1.9 -> 2.9 and 0 -> 1.3 ms). Most of a prefill's extra host time is that
    fence (the ranks meeting before a NEFF switch), not dynamo's call path.
- What the prefill's semaphore waits wait for (pq_semdep PQD_EXEC on the serve-window profile, one physical core,
  waits of at least 5 us):
  - 2048: Sync 4.76 ms in 492 waits, Tensor 4.74 ms in 511, Scalar 4.21 ms in 514, Vector 1.54 ms in 140.
  - 1024: Sync 4.22 ms in 485, Tensor 3.81 ms in 467, Scalar 3.14 ms in 441, Vector 1.50 ms in 182.
  - Almost every wait ends within 0.3 us of another engine's DRAIN (attention_reduce, attention_cte or an
    unlabeled boundary). The last DMA before each was a ~8 us spill reload.
  - Reading: the fixed cost is ~490 engine drain barriers a prefill, ~8-10 us each, which every engine pays
    together at each kernel or collective boundary (48 layers x ~10 boundaries). It is not rank skew and not
    bytes; it grows with the number of kernel and collective calls, not with tokens.
- Next lever: fewer boundaries a layer. Fuse the per-layer norm, residual and collectives into the neighbouring
  kernels, or use one all-reduce where SP issues an all-gather plus a reduce-scatter. The SP=0 refutation predates
  this attribution and measured throughput only. Kill line: the 1024 prefill's wall in a serve-window profile
  must drop by at least 3 ms (of 40.7), and mixed chat must beat a same-node control by more than 1%.
- Correction (pq_semrec on the same profile, both physical cores, all waits): the drain-barrier reading above
  over-counts. In the 1024 prefill (40.7 ms), each core has every engine stalled on a semaphore with nothing else
  running for only 1.1-1.7 ms. Waits overlap other engines' work for 16-17 ms, and no instruction runs at all for
  10.4 ms, which is mostly collectives running alone. pq_wall's "EVENT_SEMAPHORE 10.3 ms" was 1 us bins where a
  semaphore was the longest instruction while other engines worked. There is no ~10 ms fixed sync cost: the
  exposed pieces are ~10 ms of collectives with no compute beside them and engine work that overlaps poorly.
- Boundary ablations of the prefill graphs (test-only flag QWEN3_VL_ABL_PREFILL, fork branch q3vl-pf-abl
  d98a4fd, wrong output). Same node (59), system-trace device medians of 6 runs, controls before and after:
  - Control: 40.69 / 40.94 ms (1024), 55.61 / 55.65 ms (2048), 195 collectives (10.8 ms at 1024).
  - moe_cc (the MoE's all-gather and reduce-scatter replaced by a local repeat and a row slice): 32.84 ms
    (-7.9) / 49.76 ms (-5.9), 99 collectives. It clears the 3 ms kill line. It saves far more than the 96
    calls' own collective time (~2.3 ms), so most of the gain is the sync at the MoE's reduce-scatter, where
    every rank waits for the slowest rank's expert work. The repeated rows also change the routing spread, so
    this is an upper bound.
  - norm (both RMSNorms passed through): crashed at the image gate with NRT 1004 on every rank. The unnormalized
    hidden state overflows, so the routing reads garbage; the node ran the next job normally. Its warm-up
    executions read 39.4 ms (1024), under the kill line even if trusted. Dropped.
  - QWEN3_VL_PREFILL_SP=0 (one all-reduce where SP issues an all-gather plus a reduce-scatter; correct output):
    43.19 ms (+2.5) / 61.95 ms (+6.3), 98 collectives, 10.55 ms of collectives at 1024. Halving the calls left
    collective time unchanged, and the full-row norms and residual adds cost more. Call count is not the cost.
    Refuted again, now on device time.
- Next (sized, not built): overlap the MoE output's reduce-scatter with the expert compute inside the hybrid
  kernel, as the decode kernel's fused all-reduce does (QWEN3_VL_MOE_T1_AR), or balance the per-rank expert
  load. The MoE pair's ceiling is ~7.9 ms of the 40.7 ms 1024 prefill. This is a kernel-level change.


### 2026-12-19: gate/up fp8 ships; prefill chunk, table switch and attention options refuted

- Teacher-forced gate (qwen3-vl branch teacher-gate, scripts/gate_prompts.py: the 512x295 JPEG prompt and four
  ~1.1-1.2k-token text prompts; CPU fp32 answers of 37-128 tokens; the server scores each reference token,
  `sglang_vision_client.py teacher --top-logprobs 20` with SGLANG_NEURON_MAX_TOP_LOGPROBS=20 so every token's
  reference logprob is exact). Over 417 tokens: shipped 411/417, CE 0.1678; gate/up fp8 411/417, CE 0.1706.
  Paired per-token difference +0.0028, bootstrap 95% interval -0.0005..+0.0063: within noise. **Shipped**:
  sglang-neuron vision 376f54f (merge of q3vl-lowc-fp8-col), qwen3-vl vision f4ca829
  (QWEN3_VL_MOE_LOWC_FP8=1, QWEN3_VL_MOE_LOWC_FP8_PART=gu). Speed (alone on a node, fp8gu2): 1 stream 297.7 ->
  303.9, 4 streams 162.8 -> 171.0, 6 streams 133.2 -> 141.1, 13 streams 98.7 -> 102.8; moderation 116 ms.
- Batch accuracy at 7 streams (the 7-row graph): the commonest 7-way answer through CPU fp32 is 58/61, CE 0.239
  (single answer 57/61, CE 0.256).
- Profile, 13 rows at 2048, shipped bf16 (pbfd13): 8.39 ms a step: experts 3.52 ms (gate/up matmul
  moe_lowc_bf16.py:443 is 35% of tensor-engine time), attention ~2.37 ms, collectives 0.75 ms. Expert floor
  (estimate): ~104 active experts x 48 layers of bf16 weights over 16 ranks at ~1.2 TB/s a rank, ~2.4 ms.
- Profile, 6 rows at 2048, gate/up fp8 (pgu6): 6.49 ms a step: attention 2.11 + block 0.18 ms, experts 2.09 ms,
  collectives 0.79 ms. Attention is now the largest part; its floor (estimate, one 512 B KV head a token a layer
  a rank) is ~0.25 ms, so it is mostly a fixed per-layer cost (1 row: 0.96 ms).
- Same-day shipped control (ctl5): 297.6 / 132.0 / 98.6 tok/s at 1 / 6 / 13 streams, moderation 117 / 393 / 710 ms.
- Refuted (control in brackets):
  - CHUNK=1024: first token 94 ms (69), 6 streams 126.8 (132.0), 13 streams 91.8 (98.6); moderation unchanged.
  - CHUNK=512: first token 117 ms, 13 streams 90.6, moderation at 13 streams 1011 ms (710).
  - QWEN3_VL_MOE_LOWC_SILU_EXP + LOWC_RSQRT_POOL + ATTN_RSQRT_POOL (every Scalar activation on one table):
    291.6 / 130.0 / 95.6.
  - QWEN3_VL_MOE_ATTN_QKROW + QKVW_EARLY + WOUT_EARLY: 297.6 / 132.9 / 94.8; with ATTN_NOSPLIT=4 the same
    (297.1 / 132.8 / 94.8).
- Blocked: an LNC1 replica (4 devices, 32 ranks): the plugin fixes Qwen3-VL at LNC2 (platform.set_logical_nc_config
  refuses NEURON_LOGICAL_NC_CONFIG=1 before load). --enable-mixed-chunk: refused (one compiled graph a forward).
- New default re-measured end to end, two runs on separate nodes (ship6, ship6b): 1 stream 303.5 / 303.1 tok/s,
  first token 69-70 ms, moderation 115-116 ms; 4 streams 170.8; 6 streams 141.4 / 141.0 (moderation 380 ms);
  7 streams 133.0 / 133.1 (424 ms); 13 streams 102.9 / 102.8, first token 74 ms (moderation 700-701 ms).
- Re-profile at the new default (TP0, 2048 context):
  - 1 row: 3.38 ms a step: experts (moe_lowc_t1) 0.99 ms, attention 0.91, collectives alone 0.59 (96 all-reduces
    of 8192 bf16 at 8.2 us median: latency-bound), semaphores 0.21. Expert floor (estimate) ~0.2 ms.
  - 13 rows: 8.04 ms a step: experts 3.08, attention ~2.3, collectives alone 0.85, custom-call 0.68 (155 us of
    compute, the rest waiting after collectives). Line level: gate/up matmul 0.87 ms with its weight loads, down
    matmul 0.44, weight-DMA issue 0.38, output-buffer memset 0.15, activation-table loads ~0.24 ms. No line is
    above ~8% of the step.
- Where the targets stand: first token (69-74 ms), 1-stream speed (303 tok/s) and the 1-stream moderation call
  (115 ms) are met. 285 tok/s a stream at 6 and 13 streams is not: it needs a 3.5 ms step at 13 rows, which is
  about the sum of the estimated floors (experts ~1.9, attention ~0.5, collectives ~0.8 latency-bound) with
  nothing else; the measured step is 8.04 ms. The gaps are inside the expert and attention kernels, spread over
  many lines, plus the fixed cost of two all-reduces a layer.
- Refuted: QWEN3_VL_MOE_ATTN_NOSPLIT=13 (6 streams 119.3, 13 streams 83.2). Blocked: a 2-chip TP8 server (the
  packed expert layout needs 2I <= 128 partitions; with it off an attention kernel fails to trace at TP8).

### 2026-12-19 (later): full fp8 ships; the remaining knobs refuted

- Teacher-forced gate, full fp8 experts (QWEN3_VL_MOE_LOWC_FP8=1, PART=all): 411/417 (bf16 411), CE 0.1696
  (bf16 0.1678, paired 95% -0.0018..+0.0052; vs gate/up fp8 -0.0010, -0.0039..+0.0018): within noise. The earlier
  one-prompt free-running score that failed it (58/64, CE 0.320) does not hold on the same tokens.
  **Shipped**: qwen3-vl vision a81e9fc (PART=all). Two runs on separate nodes: 1 stream 306.2 / 305.8 tok/s,
  moderation 115 ms; 6 streams 143.4 / 143.4 (moderation 382); 7 streams 137.6 / 137.5 (420); 13 streams
  107.0 / 107.2 (moderation 690-693 ms). From the morning's bf16 default: 6 streams 132.0 -> 143.4 (+8.6%),
  13 streams 98.6 -> 107.2 (+8.7%), 1 stream 297.6 -> 306.
- Batch gate, 13 identical image requests on full fp8: 1/13 identical to the 1-stream answer (bf16 3/13); every
  split is at a known near-tie ('A' vs 'Blue' at word 6, a trailing comma at word 37).
- Profile, 6 rows at 2048 on full fp8 (pfa6): 6.19 ms a step: attention_tkg 2.18 ms wall but 0.48 ms compute,
  experts 1.83 ms; step compute 3.19, DMA issue only 0.78, collective only 1.35, exposed wait 0.87 ms. Attention
  is now the largest part and mostly KV DMA and the cores' exchange; at the 2048 bucket nkilib splits each
  128-token KV block into 16-token blocks (attention_tkg_utils: the bucket must be a multiple of 128 x 256 to keep
  128-token blocks).
- Refuted (full-fp8 default in brackets: 306.0 / 143.4 / 107.1 at 1 / 6 / 13 streams):
  - QWEN3_VL_MOE_LOWC_SILU_EXP=1 alone: 305.8 / 140.0 / 104.7.
  - QWEN3_VL_LOWC_QMAP=sp (weight DMAs alternate Sync and GpSimd): 306.0 / 140.1 / 102.8.
  - QWEN3_VL_MOE_ATTN_RESID + QKV_SB2SB (on the gate/up default 303.3 / 141.2 / 102.9): 275.4 / 135.4 / 101.8.
- Crashed: 10- and 11-row decode graphs (NRT 1004 at warmup, as 8 and 9); QWEN3_VL_MOE_LOWC_NO_OMS=1, a
  measurement-only skip of the overflow-buffer memset (fork branch q3vl-lowc-dma), died in the traffic bench.
- What is left: every switch in the plugin for this model has now been measured on this traffic. The remaining
  gap to 285 tok/s at 6 and 13 streams is inside the attention kernel (KV DMA and the LNC2 exchange, ~1.7 ms of
  non-compute at 6 rows) and the expert kernel (matmuls and weight-DMA issue), which needs kernel work rather
  than flags.

### 2026-12-19 (night): key transpose on the tensor engine up to 7 rows ships

- QWEN3_VL_MOE_ATTN_PE_KT=7 (decode attention loads K with a gather and a tensor-engine transpose instead of the
  DMA transpose for batches of at most 7 rows; it was 1): two runs on separate nodes, 6 streams 144.3 / 145.5
  tok/s against the default's 143.4 / 143.4; 1 stream 305.9 / 305.8, 7 streams 137.8 (137.6), 13 streams 107.1
  (107.1), moderation unchanged (115-116 ms at 1 stream, 377-378 at 6). Gate: the 1-request dump is
  token-identical to the default; batched at 6 requests both builds give 1/6 identical to the 1-stream answer
  with the same two answers (the trailing comma at word 37). **Shipped**: qwen3-vl vision ecf23fd.
- QWEN3_VL_MOE_ATTN_PE_KT=13 crashed at compile (a DMACopy in k_prior_block_load_indirect inside
  _attention_block_tkg_lnc0, exit 70).
- Next: the attention KV read at the 2048 bucket (nkilib resizes the 128-token cache blocks to small blocks
  because 2048 is not a multiple of 2 x 128 blocks of 128); a larger-block or flat read is in work.

### 2026-12-19 (night, later): attention rows split across the two cores ships

- Re-measure of the PE_KT=7 default (def7): 1 / 4 / 6 / 13 streams 306.0 / 179.8 / 145.6 / 107.2 tok/s,
  moderation 115 / 274 / 376 / 693 ms, first token 69-73 ms.
- Small KV blocks are not the attention cost: at 2 to 13 rows nkilib splits each row's context over the two cores,
  which shrinks the 128-token pages to 8-token loads at 2048 and 16 at 4096, yet the earlier profiles show about
  44 us a layer at both 6 x 2048 and 13 x 4096 (about 4x the bytes). The cost is a fixed per-layer chain.
- QWEN3_VL_MOE_ATTN_BSHARD=<n> (sglang_neuron/ops/attention/attn_hwdge.py): even decode batches up to n give each
  core half the rows over the whole context (nkilib's batch-split mode), so no softmax exchange between the cores
  and half the serial row loop. n=6: 6 streams 150.0 / 149.6 (and 149.8) against 145.6; 1 / 7 / 13 streams
  unchanged; moderation at 6 streams 374 ms (376). Gate: image check identical over 3 cold runs; 6 requests
  batched 1/6 identical, as the default; teacher-forced 411/417, CE 0.1703 against the default's 410/417, 0.1699 in
  the same run (batching was partial: 2-4 rows on some steps). **Shipped**: merge d616ba0, qwen3-vl vision 98c1008.
- Refuted: n=14 with a 14-row graph so 13 streams use it: 13 streams 105.9 (107.1) and 0/13 batched answers
  identical (7 distinct; default 1/13).
- Re-measure with BSHARD=6 (def8): 1 / 4 / 6 / 13 streams 305.8 / 178.4 / 151.6 / 107.1. Paired check of the split on
  and off at 2 / 4 / 6 streams (bs6c, bs0c): 231.3 vs 212.6 (+8.8%), 182.0 vs 182.8 (no change; 178.4 was noise),
  151.6 vs 145.5 (+4.2%); moderation at 2 streams 181 vs 190 ms. Batch gate at 4 requests: 0/4 identical, 2 distinct
  answers, every split at the known comma near-tie.
- Profiles of the new default: 13 rows 7.68 ms a step (experts 2.69 wall / 2.56 compute, attention_tkg 1.91 wall /
  0.58 compute, collective only 0.87, custom-call 0.63; gate/up matmul 645 us + weight loads 152, down 369, weight-DMA
  issue on Scalar/GpSimd 280, overflow memset 132, activation-table loads ~270 us); 6 rows 5.89 ms (was 6.19):
  attention_tkg 1.82 wall / 0.96 compute (each core now walks the whole context for half the rows), experts 1.72
  compute, collective only 1.07, exposed wait 0.60.
- Refuted from the docs, not built: fp8 double-row for the down matmul (double-row cannot combine with the column
  tiling the down matmul uses for four experts at once; FP8_DOUBLE_ROW on gate/up was already slower).
- Experts at 6 rows (1.85 ms of the 5.89 ms step): gate/up matmul 355 us + weight loads 88 (floor estimate ~260 us:
  fp8 bytes over four 32-column PE tiles), down 162, weight-DMA issue on Sync 203, activation-table loads ~211 us;
  per layer ~10 us of routing precede the weight loads, then weight arrival paces gate/up. Refuted: rsqrt on Vector
  (fork q3vl-lowc-rsqrt-dve: NKI allows tensor_scalar rsqrt only on GpSimd, trace fails); LOWC_RSQRT_POOL=1 alone
  305.6 / 149.8 / 107.0 (teacher 409/417, CE 0.1698; the table loads are not on the critical path); crashed:
  LOWC_QMAP=sa (Sync/Scalar alternating weight queues), NRT 1004 at decode warmup.
- Attention at 6 rows: of 0.96 ms compute, ~0.61 ms is the K transpose on PE (attention_tkg.py:2465 + the PSUM copy
  at :2478; K-read floor ~0.1 ms). Refuted: PE_KT=1 (DMA transpose; 4 / 6 streams 173.7 / 149.4 against 178.4 /
  151.6); a 1536-token context rung (1 / 6 / 13 streams 293.3 / 151.9 / 97.5) and 1536+1792 (288.4 / 139.4 / 75.9):
  a non-power-of-two page count makes nkilib shrink the cache loads to 2-4 tokens. In work: K stored pre-transposed in
  the cache so decode skips the transpose.
- Refuted by ablation, not built: K stored pre-transposed in the cache. A one-rank attention bench at the served
  shapes with nkilib patched to skip the K transposes and their copies saves only 2-3 us a layer (6 rows 37.2 -> 35.2
  and 44.7 -> 41.8 us; 2 rows 19.5 -> 17.6 and 27.1 -> 25.2): 0.10-0.14 ms of the 5.89 ms step, about 3 tok/s at 6
  streams at best. The transpose's 0.61 ms of tensor-engine time mostly overlaps the K load wait. Building it would
  change the K layout in the prefill cache write, the cached-prefix read and decode attention.

### 2026-12-19 (morning): the expert router runs off the norm path

- Expert weight loads are limited by load count, not bytes: a one-core-pair fp8 microbench (qwen3-vl branch
  moe-bench-fp8, scripts/moe_decode_bench.py; two baselines within 0.1 us a layer) puts each load at about 0.8 us of
  issue plus a small per-row cost, so fp8 loads reach about 260-300 GB/s a core against about 530 for bf16. Refuted
  (us a layer at 6 / 13 rows, default 40.6 / 59.1): Sync/Scalar alternating 40.9 / 62.4; QWEN3_VL_LOWC_WSPLIT trim
  64.9 / 96.0 (second load on Scalar 53.9 / 85.4); half 56.3 / 80.8 (two queues 52.0 / 76.3). One load reads one
  expert, so the count cannot fall; the lever is starting the loads earlier.
- QWEN3_VL_LOWC_ROUTE_EARLY=1: the router reads bf16(x * gamma), so expert selection does not wait for the norm's
  rstd (applied inside the affinity exp; top-k is unchanged by a positive scale). Microbench 1-2 us a layer less at
  2, 6 and 13 rows, error against fp32 unchanged. Serving, two runs: 1 stream 306.0 / 306.0; 6 streams 152.2 / 152.6
  (five default runs 149.6-151.6); 13 streams 108.2 / 108.0 (107.0-107.2); moderation unchanged. Gate: image check
  pass; teacher-forced 411/417, CE 0.1687 (default 411/417, 0.1703 in the same setup); 13 requests batched 1/13
  identical as the default (one new split at word 19, a near-tie in the fp32 reference too).
  **Shipped**: merge 15b2885 (fork branch q3vl-lowc-wsplit 5ea133f), qwen3-vl vision c0684c6.
- Refuted: attention batch split for odd batches with one padded row (fork branch q3vl-attn-bshard-pad de6e62b,
  QWEN3_VL_MOE_ATTN_BSHARD_PAD=1): attention alone 68.7 -> 55.0 us a layer at 13 rows and 49.0 -> 39.6 at 7, but
  serving 7 streams 131.0 / 131.1 (about 138) and 13 streams 103.9 / 103.9 (107.2): the context split overlaps the
  rest of the layer and the row split does not (hypothesis, not profiled).
- Refuted: on-demand expert overflow tiles at 13 rows (fork branch q3vl-lowc-ovfdyn 9d79378,
  QWEN3_VL_LOWC_OVF_DYN=1, overflow tiles in a runtime loop only when routing is wider than the main tiles). The
  13-row step's experts track distinct experts (about 40 at 6 rows, 71 at 13; gate/up 355 -> 645 us, down 162 ->
  369 us), and the 3 overflow tiles a layer always run (buffer clear 132 us, GpSimd load issue 86 us). Capping slots
  at 40 a core, as a measurement only, gave 13 streams 110.9 / 110.8 (108.2), so the tiles cost about 2.5%. But the
  loop's barriers cost more than the skipped tiles: 1 / 6 / 7 / 13 streams 305.5 or 296.1 / 152 / 128 / 103.6
  (306 / 154.2 / 140.1 / 108.2); one run died at 13 streams with a device execution error on every rank. The
  13-row attention custom-call is about 1.3 ms of Sync-engine waits, 0.31 ms GpSimd work and 0.26 ms GpSimd waits.

### 2026-12-19 (evening): the topk_topp decode compiles at -O2

The customer samples with topk_topp, which ran 15-20% below greedy (1 / 6 / 13 streams 246.6 / 131.4 / 97.1 against
306 / 154 / 108 tok/s). Breakdown, 6-row decode profile of topk_topp (q3vl-trf-ptk6 / anatk6, plugin c186ce1): 7.59 ms a
step against greedy's 5.89 (anapk6, an earlier build); compute 4.20 against 3.46 ms, collective-only time 1.91 against
0.97 ms. The sampler's own engine time: the XLA LM head GEMV 0.41 ms (the greedy kernel 0.05), the Gumbel noise hash
over the rank's 9496 tokens about 0.6 ms (sampling.py:95-117), the two rotational top-256 passes about 0.7 ms
(rotational_topk_utils.py), the tempered scores 0.14 ms. Engines overlap, so these sum past the step's gap. The logits
reaching the sampler are the rank's shard (the [topk] log reads vocab=9496), not a gathered full vocabulary.

The cause found first: the decode compiled at -O1 under topk_topp (and with top logprobs), from a host.py rule that
-O2 miscompiled the sampler's top-k. That top-k now runs in NKI kernels (sampling_topk), which the XLA level does not
compile. SGLANG_NEURON_SAMPLED_DECODE_O2 (fork branch q3vl-sampled-o2 1a583c3): on by default under topk_topp, 0 keeps
-O1. Each config against a control on the same node (other users' CPU jobs share the nodes):

| Config | 1 stream | 6 streams | 13 streams | Seeded answers (4) |
|---|---|---|---|---|
| control -O1, node -22 (q3vl-trf-ta) | 251.3 | 131.5 | 97.1 | reference |
| control -O1, node -137 (q3vl-trf-ta2) | 250.7 | 131.6 | 97.3 | identical |
| -O2 (q3vl-trf-tb, -137) | 268.5 | 142.1 | 102.1 | identical |
| -O2 + NKI LM head (q3vl-trf-tc, -22) | 264.0 | 142.2 | 102.9 | 3 of 4 differ |

- **Ships**: -O2, +7 / +8 / +5% at 1 / 6 / 13 streams; first token unchanged (69-76 ms); image gate PASS; the four
  seeded sampled answers (T 0.7, top_p 0.8, top_k 20) identical to both controls. Teacher-forced gate on the -O2
  topk_topp path (q3vl-trf-tt, top logprobs from the filter pool): 411/417 (61/66, 58/58, 128/128, 37/37, 127/128), CE
  0.2829 / 0.1442 / 0.0287 / 0.0003 / 0.3096 against the CPU fp32 references, against the shipped greedy -O1 409/417.
- Refuted: the NKI LM head for the sampled modes (QWEN3_VL_LM_HEAD_LOGITS=1, lm_head_greedy's weight stream storing the
  bf16 logits, fork branch q3vl-topk-pool e05b702): no gain over -O2 alone, and it changes 3 of 4 seeded answers and
  the greedy image answer (its accumulation order rounds some logits differently). Not merged.
- Refuted: a 32-token filter pool (SGLANG_NEURON_TOPK_POOL=32, fork branch q3vl-topk-pool e05b702, alone at -O1;
  q3vl-trf-td on -137 next to its control ta2): 239.9 / 134.4 / 97.8 against 250.7 / 131.6 / 97.3, so 4% slower at 1
  stream and within 2% elsewhere; seeded answers identical. Not merged. The nucleus it would cut is small on this
  traffic anyway (q3vl-trf-tn, 8 greedy requests, 3200 positions, top 256 logprobs, T 0.7, top_p 0.8): median 1
  token, p99 3, max 26; 0.03% of positions pass 20 tokens, none pass 32.
- The within-run seeded repeat mismatch is the prefix cache: after POST /flush_cache the same seeded request gives
  its first answer again (identical=True, q3vl-trf-tn); the cached prefill differs from the cold one, as the image
  gates' cached-against-cold lines show for greedy too.
- Teacher control at -O1 on topk_topp (q3vl-trf-tt0): 409/417, summed CE 0.770; -O2 411/417, summed CE 0.766.
- Measured: moderation as the customer sends it, one call among c in flight (`sglang_traffic_bench.py --mixed`,
  qwen3-vl 7261650: c - 1 chat streams decoding, one moderation call after another alongside), shipped greedy
  default, plugin 4490e1b, q3vl-trf-mix. At 6 in flight: moderation 170 ms end to end (p90 231), first token 58 ms,
  then 169 tok/s; the 5 chat streams drop from 152.5 to 131.1 tok/s. At 13: moderation 204 ms (p90 321), first token
  61 ms, 133 tok/s; the 12 chat streams drop from 111.3 to 95.7. The older moderation number (367 / 691 ms) sends
  c moderation calls at once and does not describe this traffic. The gap now sits on the chat side: every 522-token
  moderation prefill (about 55 ms) stalls the decode batch, about 14% of chat decode at one moderation call every
  0.2 s (hypothesis, not profiled). Same run, plain levels: 1 stream 305.6 tok/s, moderation 115 ms.

### 2026-12-19 (late): what the 13-row attention waits on

Per-layer critical path of the attention block in the 13-row greedy decode profile on -137 (tar
vision_8297000_20261219054854, analysis q3vl-trf-anapa1, new script qwen3-vl scripts/pq_attn.py: windows of the
attention files on one physical core, median of the middle 32 of 63 windows). The window spans qkv to the output
projection, about 73 us a layer. Inside it no engine computes for 42 us. Of that, 16 us is DMA issue with nothing else
running, 20 us is semaphore waits only and 6 us has no instruction at all. Serial engine time: Vector 8.7 us, Tensor
4.3, GpSimd 2.5, Scalar 1.5.

- The largest wait is the K load. Each layer issues 13 indirect DMA gather-transposes (attention_tkg.py:2380, 624 in
  the step). nkilib batches rows into one transpose only when the group size divides the batch, and 13 is prime. Each
  one is about 1 us of GpSimd descriptor issue, so the issue span is 12.3 us. GpSimd then waits 14.5 us at :2380
  before QK can start, and data lands about 16.6 us after the first issue. In the idle time, K issue is 10.7 us and the
  :2380 wait 14.4 us; these overlap the bare Sync semaphore.
- The bare Sync semaphore is about 14 us a layer, 48 in the step. It follows the input norm's hidden-state load
  (norm_tkg_utils.py:391 WRITE) and is followed by Sync writes. It has no collective under it: 0% overlap, and it ends
  21 us after the last collective. So it is the Sync queue waiting out the same in-kernel chain, not a separate cost.
- V is one indirect DMA a layer (attention_tkg.py:4373, all 13 rows batched at V's cap of 128): 3.3 us of issue, with
  nothing else running.
- The HWDGE weight-load waits (attn_hwdge.py:44) are 30 us a layer but almost all overlapped; only 3.6 us are exposed.
- Ceiling at 13 rows and the traffic's ~1.6k context, per rank per layer:
  - The K+V read is 13 x 1600 x 512 B, about 10.6 MB. At about 1.2 TB/s per LNC2 core that is about 8.7 us, or
    0.42 ms a step.
  - QK and PV are about 21 MFLOP, under 1 us at peak.
  - Measured attention is 40-44 us a layer (1.91 ms a step). The K part lands at about 160 GB/s against ~600 GB/s
    per physical core, which makes it a latency chain of small (8-token block) gather-transposes, not bandwidth.
- Dropped without a run: a larger K transpose cap (QWEN3_VL_MOE_ATTN_KCAP, fork branch q3vl-attn-kcap 6c5ad05, 13
  rows in one transpose). It is the KBATCH idea already refuted (q3vl-attn-fixed: 13 streams 99.0 against 98.7), and
  neuronx-cc rejects indirect transposes above 64 positions (NCC_IBIR233). Fewer, larger transposes do not remove the
  wait for the data.
- The pre-transposed K refutation (2-3 us a layer) was measured at 2 and 6 rows on the tensor-engine transpose path.
  It does not cover 13 rows, where K takes the DMA transpose.
- Inconclusive: the 13-row attention with its K transposes dropped (test-only switch QWEN3_VL_MOE_ATTN_ABL_NOKT,
  fork branch q3vl-attn-kabl edcc03c, wrong output by design; `scripts/pq_attn.py`, q3vl-trf-kabl13, one device on
  a shared node). One layer: control 155.9 us (spread 35.3), K transposes dropped 157.4 us (spread 34.6), second
  control 157.3 us; no gain visible, but the spread is larger than the 12-27 us the profile charges to K. The
  8-layer run without K transposes crashed with an NRT execution error (its garbage keys are the likely cause),
  so the per-layer slope (control 68.5 / 70.1 us) has no ablated twin. Next: a 2- or 4-layer ablation with K
  filled by a valid stand-in that reads the same bytes, before building a pre-transposed K cache.
- **Refuted: a K cache stored pre-transposed, at 13 rows.** The ablation reruns q3vl-trf-kabl2 and kabl3 ran on one
  device on -22, with qwen3-vl 7023a42 and nkilib patched in the job. The K blocks are gathered with a plain indirect
  copy straight into k_sb: the same bytes read, no transpose, finite values in the wrong layout. Each run timed 21
  windows of 50 calls, with control, stand-in, control and stand-in in turn. The device-bound slope from 4 to 8
  layers is:
  - control 75.4 and 75.6 us a layer;
  - stand-in 75.5 and 75.4 us a layer (8 layers: 625.0 / 625.6 against 626.4 / 625.5 us, spread 7-9 us).
  The gain is 0 +- 0.3 us a layer. Graphs of 1-2 layers are host-bound (147 / 165 us whatever the kernel) and say
  nothing. So the 14.5 us K wait in the profile is the indirect gather of small (8-token) blocks, not the transpose.
  A pre-transposed cache, a PE transpose or batched transposes cannot shorten it; only fewer, larger blocks (or a
  flat read) could.
- Where the 8-token blocks come from: nkilib's block-KV load puts one cache block on each of the 128 SBUF partitions
  per fold. With the context split over the two cores at 13 rows, each core needs a multiple of 128 blocks
  (resize_cache_block_len_for_attention_tkg_kernel, attention_tkg_utils.py). So the 128-token SGLang page is cut to
  bucket / 256 tokens: 8 at 2048, 16 at 4096. Each core reads 128 blocks a row at every bucket up to 32k. Blocks of 16
  or 32 tokens, or a flat read, cannot be set at 2048 without rewriting the kernel's load and QK layout for fewer than
  128 blocks a fold.
- Measured, the cost of block size at a fixed block count (q3vl-trf-kblk2, one device on -22, qwen3-vl 30dcb42,
  13 rows, 4-to-8-layer slope, 21 x 50 calls, buckets interleaved):
  - 2048 bucket, 8-token blocks: 75.6 / 76.7 us a layer;
  - 4096 bucket, 16-token blocks, twice the bytes: 78.7 / 78.9 us a layer.
  Doubling the bytes and the block size costs only 2-3 us, so the K wait scales with the number of blocks (the
  128 a row per core), not with bytes. A kernel that loads 64 blocks of 16 tokens at 2048 would roughly halve that
  per-block part. The size of that part is not measured, so no gain is claimed. It needs an nkilib change, not a flag.
  Nothing built.
- **Refuted: fewer, larger K blocks at 13 rows.** Test-only ablation q3vl-trf-kblkn: one device on -22, nkilib patched
  in the job, output wrong by design (the larger-block outputs are NaN: half of k_sb is never written),
  4-to-8-layer slope, 21 x 50 calls, two interleaved rounds. Each core's K fold is gathered by a plain indirect copy
  in three ways, all moving the same bytes:
  - 128 blocks of 8 tokens (as today): 75.7 / 75.7 us a layer;
  - 64 blocks of 16 tokens: 76.5 / 76.4 us a layer;
  - 32 blocks of 32 tokens: 76.5 / 76.8 us a layer.
  The 8-layer totals are 626.8 / 625.4 against 618.2 / 624.4 and 622.8 / 624.1 us. The larger-block variants add a
  small Vector copy from scratch, so the ablation is conservative. The saving is under 1 us a layer, so the per-block
  cost is about 0, well below the 5 us kill line. Removing the transpose gave 0 and quartering the block count gives
  0, so in this bench the K gather is not what bounds the attention layer. The 14.5 us GpSimd wait at
  attention_tkg.py:2380 in the serving profile must wait on something upstream of the gather. A KV-load rewrite is
  not worth building.
- What the 13-row attention layer spends its time on, two profiles:
  - **Bench**: device profile of the control at 4 layers (q3vl-trf-kprof, one device on -22, qwen3-vl 9f4c990,
    `scripts/engine_overlap.py`, pq_wait.py, pq_attn.py, `scripts/pq_semdep.py`). The device time is 307 us for 4
    layers, 77 us a layer, the same as the bench slope. Per layer: compute 60.5 us, DMA issue with nothing else
    running 6.5 us, exposed wait 10 us (sum 77).
    - The attention core is 30 us of compute: QK matmul and weight loads (attention_tkg.py:2742) 8.4, PV (:4616) 5.7,
      the softmax max (:2839 SELECT_REDUCE) 3.6, exp (:3417) 2.8, the activation table load (:3626) 2.7, the rest
      under 1 us each.
    - The per-layer kernel prologue is GpSimd instructions with no source line (the custom-call itself): 8.8 us a
      layer, 6 us of it serial.
    - The rest: rmsnorm 3.7, stream_shuffle_broadcast 2.8, qkv 2.6, the bench's residual add 2.3, rope 1.7, output
      projection 1.7 us.
    - In isolation the K gather is not exposed: the :2380 wait is 0.1 us and its issue with nothing else running is
      3.9 us, which is why removing the transpose or the blocks saved nothing.
  - **Serving**: in the 13-row serving profile (anaqc on -22, tar vision_2b02384, `scripts/pq_qctx.py`), each 14.5 us
    GpSimd wait at attention_tkg.py:2380 ends as the Sync engine writes model.py:269, the previous layer's final
    residual add (x + h after the experts and their all-reduce), in all 47 of 47 waits. The K gather is the
    attention kernel's first gated instruction. So the wait is the next attention kernel, already started, waiting
    for the previous layer's tail (experts, all-reduce, residual add), not attention work. The HWDGE weight-load
    wait (attn_hwdge.py:44, 14.8 us) ends at the previous kernel's output projection cast in 45 of 45 waits. Of the
    1.91 ms the step profile charges to attention_tkg.py, about 0.7 ms is this wait.
  - Ceiling of the attention core at 13 rows, per core per layer:
    - The KV read is about 8.7 us of HBM time.
    - QK and PV each stream 13 x 1024 positions through the tensor engine, about 9.5 us each at one column a cycle,
      whichever operand is stationary.
    - Measured QK + PV is 14 us, so they sit near that tensor-engine floor already.
  - The reducible parts are the softmax on Vector/Scalar (about 9 us, overlapped in part), the 8.8 us GpSimd prologue,
    and in serving the previous layer's tail. That tail is the experts plus the collective, not attention. The
    stage-by-stage stand-ins (V, QK, softmax, PV, output write, prologue) were not run: the profile already accounts
    for the 77 us within 1 us.
- Measured: the customer configuration on the current head (qwen3-vl 1098957, plugin 4d5a9f9: topk_topp, device
  grammar with early inputs, -O2, 32k ladder; q3vl-trf-gcust, node shared with two profiling jobs). Image gate: 3
  cold runs identical. Plain chat 1 / 6 / 13 streams: 267.3 / 141.6 / 101.8 tok/s, first token 70 / 77 / 75 ms,
  moderation 127 ms at 1 stream (same as the -O2 run, 268.5 / 142.1 / 102.1). Forced tool calls 1 / 6 / 13: first
  token 131 / 180 / 197 ms; 6 / 13 streams 120.5 / 78.7 tok/s (earlier 102.5 / 76.4; 6 streams move about 4% run to
  run). At 1 stream the 3 samples are too short to read (median 17 tokens; the long one 180.7 tok/s, earlier 175.6).

### 2026-12-19 (late): where the 13-stream chat step goes

At 13 streams the chat traffic gets about 102 tok/s a stream, or 9.8 ms a token. Host trace of a 13-stream run on
-22 (q3vl-trf-htr13, plugin 1001450, shipped greedy defaults; 108.3 tok/s per request, 9.82 ms a decode step over the
8.4 s window):
- 13-row decode launches follow each other every 7.50 ms (p10 7.39, p90 7.67). The host keeps up: the token wait is
  5.2 ms of each step, and input build, submit and result handling overlap the device.
- Prefills take 2.40 ms of every decode step (24.5% of the window). There are 42 prefill launches for 26 requests
  (26 of 522 new tokens after the cached prefix, 16 of 1222). Each costs about 25 ms of host launch plus a ~50 ms
  block on the next decode launch (the prefill's device run), about 79 ms a request in all. A 1.2k-in / 400-out
  stream starts a new request every 400 steps, so the 12 other streams stall 13 x 79 ms per 400 steps.
- So 7.50 (device decode) + 2.40 (prefill stalls) = 9.90 ms, against 9.82 measured.

Device decode step at 13 rows, from the serving profile (anacc13, 7.68 ms profiled), per layer over 48 layers, with
ceilings:
- Experts (moe_lowc): 2.69 ms, 56 us a layer. Ceiling 17.7 us a layer: about 71 distinct experts of 128 at 13 x 8
  picks, times 4.72 MB of fp8 gate/up/down each, is 335 MB a layer, 21 MB a rank at ~1.2 TB/s; the FLOPs are under
  1 us. Gap 1.84 ms a step. The PE stationary-weight loads were found earlier to bound this kernel above the HBM rate.
- Attention, its own work: 2.13 ms, 44 us a layer. That is attention_tkg 1.91 minus the 0.70 ms wait for the
  previous layer's tail, plus HWDGE weight loads 0.34, block 0.15, qkv 0.12, mask 0.11, output projection 0.11 and
  norm 0.09. Ceiling 11 us a layer: KV 8.7 plus qkv and output weights 2.5. Gap 1.59 ms.
- Collectives and the previous layer's tail: 1.57 ms, 33 us a layer. That is collective-only 0.87 ms plus the 0.70
  ms the next attention kernel waits on the residual add. There are 98 all-reduces a step (2 a layer, plus 2;
  the profile window held 2 steps, 194 in all) of 53 KB bf16 ([13, 2048]), at a 14.4 us median, 1.41 ms a step
  in all, 0.87 ms of it with no engine computing. Ceiling about 3 us each at link rate (estimate),
  0.6 ms a step. Gap about 1.0 ms.
- Kernel prologues with no source line (custom-call): 0.63 ms, 13 us a layer, ceiling ~0.
- Bare semaphores: 0.34 ms. Residual, norm and writes: 0.12 ms.
- LM head, sampler and gathers: about 0.13 ms, against 0.035 ms for the LM head's 39 MB a rank.
- Idle and the rest: about 0.10 ms.
- These sum to 7.71 ms against 7.68 profiled. Unprofiled, the decode launch period is 7.50 ms.

Ranked by measured minus ceiling, per decode step at 13 streams:
1. Prefill stalls: 2.40 ms, against roughly 0.2-0.3 ms if a 1.2k-token prefill ran near its compute and weight
   floor (an estimate of ~5 ms a prefill).
2. Experts: 1.84 ms.
3. Attention: 1.59 ms.
4. Collectives and the layer tail: ~1.0 ms.
5. Kernel prologues: 0.63 ms.

The earlier profiles show the same trend. At 1 row the step is 3.38-3.59 ms, with experts 1.0, attention 0.9 and
collectives 0.6-0.7. At 6 rows it is 5.89 ms, with attention 1.82 wall, experts 1.72 compute and collective-only
1.07. Prefill stalls grow with the stream count, because each stream adds a prefill per 400 steps that stalls all the
others. At 1 stream they are absent from the per-request speed.

- Hypothesis for the top row: at 13 streams the decode loses about 2.4 ms a step to prefills, 79 ms a request, of
  which only a few ms is the prefill's token work. Kill criterion: under 1 ms a step of prefill stall in the host
  trace. **Confirmed** by the host trace above (2.40 ms a step, 24.5% of the window). The lever is the prefill's
  fixed cost: 38.5 ms for even a 1-token cached prompt in the small program (system trace above), and ~54 ms for
  the 2048 program, plus the first-decode block. The prefill work is owned by the prefill profile; this ranking is
  handed to it.

### 2026-12-19 (late): what bounds the 13-row expert layer

Serving profile of the experts at 13 rows (anamoe, core 0, per layer): a 58 us window. Tensor is busy 31 us, 18.4 us
of it with no other engine computing; Vector 15.9 (4.6 alone); Scalar 10.3 (1.3 alone). For 14.1 us no engine
computes: 8.1 us only DMA issue, 1.6 us only semaphores, 4.2 us nothing. The serial time is the gate/up matmul line
(moe_lowc_bf16.py:547): 565 matmuls and 565 stationary loads a layer, 13.2 + 10.7 us; down (:594) adds 3.7 + 2.0.
Weights are about 10.5 MB a physical core a layer: about 180 GB/s over the window and 420 GB/s while the weight
queues are busy (about 25 us), against about 600 GB/s a physical core.

- Hypothesis: the gate/up tensor instruction stream, not the weight stream, bounds the layer. Kill line 0.3 ms a
  step (6.25 us a layer). Test: one-rank expert bench at 13 tokens, fp8 weights, 4-to-8-layer slope, test-only
  ablations on q3vl-moe-abl 96b68cc, each run twice with a control in between, node -9 (q3vl-trf-mabl):
  - control 61.73 / 61.69 us a layer;
  - a quarter of the gate/up matmuls (one PE column tile of four): 53.29 / 53.39, 8.4 us less, 0.40 ms a step;
  - half the weight DMA bytes: 63.26 / 63.64, no gain.
- **Confirmed.** The weight stream does not bound the layer, and three quarters of the gate/up matmuls cost 8.4 us
  a layer. So the whole gate/up matmul stream costs about 11 us a layer (0.54 ms a step), the ceiling for a gate/up
  rewrite. The lever is fewer tensor instructions and stationary loads for gate/up at 13 rows (565 a layer today),
  for example fewer, wider moving tiles. Nothing built yet.
- **Forced tool calls: first token 144-150 / 182-193 / 205-224 ms -> 83-88 / 90-94 / 94-95 ms at 1 / 6 / 13
  streams** (QWEN3_VL_TOOL_NAME_EARLY=1, plugin d959ccc, sglang_neuron/tool_stream.py; customer config, topk_topp;
  q3vl-trf-tft59 and q3vl-trf-tft59b on node -59).
  - Breakdown, 1 stream (QWEN3_VL_TFT_TRACE timeline, scripts/tft_trace_summary.py; 6 requests a kind; the parts sum
    to the client's first-token time within 2%). Forced tool call, parser timing: 118.6 ms = HTTP intake, validation,
    template and tool-grammar build, tokenize, send 5.9 ms; scheduler intake and prefill queue 1.5 ms (grammar cache
    hit on 6/6 after the first; one miss compiled in 19.8 ms); prefill, first sample and result 50.9 ms (this kind
    ran second on the same prompt, prefix-cached; cold 74.9 ms); detokenizer and stream 0.8 ms; **held output 59.0 ms:
    the qwen parser sends nothing until the function name's closing quote, 10-11 tokens**; to client 0.2 ms. Plain
    chat on the same server: 79.8 ms (prefill 70.4). So the extra ~60 ms over plain chat was the parser's holdback;
    xgrammar compile, the first mask and the delayed sample are each under 2 ms.
  - Fix: a streamed request whose tool_choice names a function, with a native-format parser, gets the call's id and
    name with the first output token (the named tool choice's grammar forces the call to open the output). The parser
    runs unchanged; its own name chunk is dropped; argument chunks are as before.
  - Same-server A/B, rid prefix noearly- keeps the parser's timing, alternating off / on / off / on, distinct prompts
    per run in tft59b: first token off 150.3, 145.6 / 192.0, 182.0 / 224.3, 204.8 ms, on 85.5, 85.0 / 90.8, 90.3 /
    94.5, 94.4 ms (tft59, prompts reused: off 150.2, 144.0 / 192.9, 189.0 / 214.8, 211.0; on 88.2, 83.3 / 93.5,
    93.1 / 94.8, 94.6). Decode tok/s unchanged within run-to-run noise.
  - Caveat: time to the first argument chunk is unchanged, 180-210 / 240-270 / 287-348 ms at 1 / 6 / 13 streams (the
    arguments' first text is about the 16th token). Moving that needs the forced prefix in the prompt (jump-forward),
    which can change tokens and needs its own gate.
  - Gate: plain-chat image gate PASS (3 cold runs identical) in both runs. Tool-call JSON with POST /flush_cache
    before every request (scripts/sglang_grammar_bench.py gate-flush, greedy, strict tool, 3 prompts): flag-off twice
    identical, flag-on equals flag-off, non-streamed equals flag-off, all 3. Without flushes, two flag-off greedy runs
    already differ (at chars 779, 595, 132: the prefix-cached prefill against the cold one, as in the seeded-repeat
    entry), so the unflushed gate is not a test of the flag; seeded topk_topp was identical on/off in 7/7 unflushed.
  - Shipped on vision, opt-in flag, on in the qwen3-vl job yaml. QWEN3_VL_TFT_TRACE stays off by default.

The gate/up rewrite (fewer, wider tensor instructions), tested before and after building, kill line 0.3 ms a step
(6.25 us a layer). Same one-rank slope bench at 13 tokens, fp8, node -9, controls interleaved (q3vl-trf-mabl2 on
ablation branch q3vl-moe-abl 3d94ec3, q3vl-trf-mgu on q3vl-moe-guwide 9d0f432):
- Control 61.67 / 61.68 us a layer.
- Every gate/up matmul kept, half its moving columns (test-only): 58.31 / 57.45, 3.8 us less. With the quarter-matmul
  result above (8.4 us), the gate/up time is about 7 us of moving columns and about 4 us of per-instruction cost.
- No overflow tiles (QWEN3_VL_LOWC_CAP=40, measurement only: their compute on skipped loads): 57.23 / 57.49, 4.3 us,
  0.21 ms a step, the whole cost of that compute.
- Fewer gate/up instructions with the same columns, larger overflow tiles (TSO=12, LAST=0: 6 tiles, 384 matmuls
  against 576): 60.08 / 58.64, 2.3 us, 0.11 ms a step.
- Built: QWEN3_VL_LOWC_GU_G=2 (q3vl-moe-guwide 9d0f432), gate/up slots over 2 PE column tiles instead of 4, half the
  matmuls and stationary loads, each twice as wide. Byte-equal output (sha256 the same at 1, 4 and 8 layers), but
  70.45 / 69.93 us against 60.37 / 61.74: about 9 us a layer slower.
- **Refuted.** The four PE column tiles run side by side, so the gate/up time is the moving-column stream per column
  tile: about 7 us a layer, close to the Tensor Engine's intake rate for the weights (26 slots x 16 H tiles x 96
  columns a core, 4 column tiles at a time). The HBM ceiling used above (17.7 us a layer for the whole layer)
  missed this intake floor. Fewer instructions can save at most the ~4 us per-instruction share (0.2 ms a step),
  under the kill line; wider instructions on fewer column tiles lose the parallelism. Flag left unmerged.

### 2026-12-19 (late): the 13-row "prologue" row is the attention core exchange; softmax and table loads

The 0.63 ms a step of kernel prologue in the 13-row serving profile has no source line. In the 4-layer attention
bench profile (q3vl-trf-kpro2, node -59) the no-source GpSimd time is two instructions a layer, SR-1 and SR-2
(sb2sb): attention_tkg's two cross-core sendrecvs (max and sum, then the partial outputs) on the GpSimd SBUF-to-SBUF
path, 3.4-5.6 us each, ~6 us a layer with no other engine computing. The activation-table loads are two a call at
1.28 us (table 0 at the start, table 1 for exp), 0.6 us a layer serial: at most 0.03 ms a step to hoist.
- Hypothesis: the cross-core exchange is worth 0.3 ms a step (6.25 us a layer) at 13 rows. Test: the 13-row
  attention slope bench (4-to-8 layers from the 1-to-4 and 1-to-8 slopes), shipped switches, test-only patches of
  the pod's nkilib, interleaved, node -22 (q3vl-trf-asr):
  - control 75.4 / 75.4 us a layer;
  - both exchanges skipped (wrong output, the ceiling of removing them): 72.6 / 72.5, 2.9 us, 0.14 ms a step;
  - the exchanges on a DMA queue instead of GpSimd sb2sb: 77.8 / 77.8, 2.4 us slower.
- **Refuted.** Most of the SR time is the two cores meeting (each waits for the other), which the rest of the
  kernel already hides; the exchange itself is under 3 us a layer. With ONEXCHG=13 (no change) and NOSPLIT=13
  (slower) already in the ledger, the exchange is closed.
- Softmax at 13 rows: the masked max (select_reduce, 2.9 us serial) and exp (activate2 + accumulator read, 3.3 us)
  run once per batch row, because each row's QK lands in its own PSUM tile. Merging them needs the QK eviction
  restructured; the per-row instruction share is under ~3 us a layer by the gate/up instruction-cost estimate
  above. Below the kill line; not built.
- Measured: the customer configuration on the current heads with the forced-tool-call name fix on (plugin vision
  720f285, qwen3-vl vision 749840f; topk_topp, device grammar with early inputs, -O2, 32k ladder,
  QWEN3_VL_TOOL_NAME_EARLY=1; q3vl-trf-gcust2 on node 22, alone). Image gate: 3 cold runs identical. Plain chat
  1 / 6 / 13 streams 267.2 / 141.7 / 101.5 tok/s, first token 71 / 73 / 76 ms, moderation 126 ms at 1 stream.
  Forced tool calls (topk_topp) 1 / 6 / 13: first token 79.0 / 87.3 / 89.6 ms (was 131 / 180 / 197 in q3vl-trf-gcust),
  first argument chunk 170 / 237 / 290 ms, decode 176.2 / 102.2 / 79.4 tok/s. Greedy: first token 79.8 / 88.2 / 91.0
  ms, 177.4 / 99.3 / 75.0 tok/s.

### 2026-12-20: the 13-row all-reduce, size and runtime method

98 all-reduces a step at 13 rows (2 a layer), [13, 2048] bf16 (53 KB), 14.4 us each on the device in serving,
1.41 ms a step, 0.87 ms of it with no engine computing. Chained-all-reduce bench at TP16 on one 4-chip unit
(scripts/ar_chain_bench.py with ARB_SHAPES, qwen3-vl 749840f; per all-reduce, the two small adds included), node -9
and -22:
- Size sweep, two passes: 4 KB 11.2 / 8.9 us, 13 KB 12.0 / 12.6, 27 KB 15.0 / 14.0, 53 KB 21.3-22.3 / 19.4-21.5,
  106 KB 24.9 / 23.4. About 6 us between 27 and 53 KB, 3 us between 53 and 106.
- Hypothesis: the 53 KB size takes a slower runtime method or buffer setting, so another setting saves 0.3 ms a
  step (3.1 us an all-reduce). The method is proven applied by the runtime log (NEURON_RT_LOG_LEVEL=INFO prints
  alg(N) for each posted all-reduce: Mesh family 2, Ring 0, Kangaring 3) and by the timings changing.
  - control 22.0 / 22.3 us at 53 KB (15.5-17.1 at 27 KB, 12.1 at 4 KB);
  - NEURON_RT_DBG_MESH_DOUBLE_BUF=1 21.5; MESH_CHANNEL_BUFFER_SIZE 64 KB 21.7, 128 KB 21.3; NEURON_RT_DBG_RDH_CC=1 21.2
    (no effect);
  - NEURON_RT_CC_ALG_TYPES (valid names are INTRA_/INTER_..._ALG): INTRA_LATENCY_OPT_MESH 22.4 (4 KB 16.6),
    INTRA_SINGLE_STEP_MESH 22.4, INTRA_BW_OPT_MESH 23.5, INTRA_RING 91.3, INTRA_KANGARING 126.8; INTRA_RDH,
    INTRA_GROUPED_MESH, INTRA_FULL_MESH and INTRA_CHIP_SB2SB_RDH_MESH alone fail at init.
- **Refuted.** The default (Mesh) is the fastest method at 53 KB and at 4 KB; no runtime setting moves it. The
  size cost (about 6 us from 27 to 53 KB) is only reachable by moving fewer bytes, which needs a numerics change
  (an fp8 or narrower all-reduce) or fewer rows. Not pursued.

### 2026-12-20: starting attention's input-independent work under the previous layer (bound test)

- Hypothesis: each 13-row attention kernel's work that does not need the previous layer's output (the KV prior
  gathers, weight loads) can start under the previous layer's tail and hide at least 0.3 ms a step (6.25 us a
  layer). In serving, the K gather waits 14.5 us a layer for the previous layer's residual add, so 0.70 ms a step
  is the most it could hide.
- Test: the 13-row attention slope bench with chained layers against independent layers (ATTNDEC_INDEP=1,
  measurement only: every layer reads the graph input; qwen3-vl 1593891), interleaved, node -22 (q3vl-trf-aind).
  Time over the first layer: chained 4 layers +167.5 / +180.3 us, 8 layers +469.1 / +479.3 (75.4 / 74.7 us a
  layer 4 to 8); independent 4 layers +604.8 / +591.6, 8 layers +824.0 / +807.2 (115-118 us a layer 1 to 8).
- **Not decisive, no saving shown.** Removing the dependency makes the graph slower, not faster: the independent
  layers compete for the same engines and their 4-layer graph loses about 420 us. So two attention kernels do not
  overlap usefully, and the bench has no idle all-reduce time to hide work in. The serving question (hiding the
  K gathers under the previous layer's all-reduce, when the compute engines are idle) needs the previous layer's
  residual add fused into the attention kernel and a serving-scale test. That is a large build, held for a decision.

### 2026-12-20: the previous residual add fused into the 13-row attention kernel (QWEN3_VL_MOE_ATTN_RESID alone)

The fusion already exists as QWEN3_VL_MOE_ATTN_RESID=1 (the kernel takes the residual stream and the previous
output and adds them on Vector with the graph add's bf16 round); it was only refuted before together with
QKV_SB2SB. Tested alone, kill line 6.25 us a layer against a 75 us control.
- 13-row chained attention slope bench, the chain run through the kernel's add (ATTNDEC_RESID=1, qwen3-vl 2b1e8fa),
  shipped switches, interleaved, node -22 (q3vl-trf-ares): control 75.3 / 75.5 us a layer (4 to 8), fused 72.7 /
  72.7: 2.7 us a layer, 0.13 ms a step.
- Byte-equal: the sha256 of the 1-, 4- and 8-layer outputs is the same in all four runs.
- **Refuted** (under the kill line). The fusion removes the graph's add and its boundary (about 2.7 us a layer);
  the KV gathers then wait on the all-reduce output instead, which arrives at the same time as before. The 14.5 us
  serving wait is the previous layer's experts and all-reduce, not the add.

### Rank skew at 13 rows: closed (2026-12-20)

- All-rank decode profile: 16 ranks, one profiled 13-row decode step, plugin 7238072 (shipped flags), node 22.
  Tar vision_7238072_20261220053723.tar. Analysis: qwen3-vl scripts/pq_rankskew.py (b33d784). Rank clocks are
  aligned on the all-reduce ends; the residual end spread is 1.2 us.
- Every rank runs the same expert work: 174158 moe_lowc instructions on each. With TP16 and no expert parallelism,
  every rank holds a 1/16 slice of every expert, so expert placement cannot unbalance the ranks.
- Expert kernel span: 56 us a layer. Slowest rank minus median: median 1.7 us a layer, about 0.16 ms a step.
- All-reduce entry skew (latest minus earliest trigger): median 3.4 us, about 2.1 us above the alignment noise,
  so about 0.2 ms a step at 97 all-reduces. That is under the 0.3 ms line.
- Tail: about 10% of layers have a stall of 76 to 312 us on one rank, which is a different rank each time. Their
  sum (about 2 ms) matches the profiled step's excess: 11.7 ms against about 8.9 ms unprofiled (113 tok/s). So the
  stalls are profiler capture, not imbalance.
- **Closed.** The decode experts are bound by their instruction stream, not by rank imbalance.

### Decode experts expert-parallel at 13 rows: closed by estimate (2026-12-20)

- No such path exists. The Qwen3-VL decode experts (moe_lowc_bf16.py) take TP slices of every expert. The
  expert-parallel copy (gate_up_ep / down_ep, bf16) feeds only the 2048-token prefill. Building it would mean a new
  decode kernel with whole experts and a second, fp8 expert-parallel weight copy.
- Dispatch and combine cost nothing extra: after the attention all-reduce every rank already holds all 13 rows, and
  the existing MoE all-reduce sums the per-rank partial outputs. So the whole question is the slowest rank's load.
- Load, uniform routing simulated (13 tokens x top-8, 20000 trials): 72.7 distinct experts a layer (the profile
  says about 71).
  - Pure expert parallelism (8 experts a rank): the mean rank hits 4.5 experts, the slowest about 6.9. The slowest
    rank streams 1.51x the weight columns of today's TP16 rank.
  - Expert parallelism across the 4 devices with TP4 inside each: the slowest device hits about 21 of its 32
    experts. That rank streams 1.16x.
  - Real routing is less uniform than this, so these are lower bounds.
- The 13-row layer is bound by the Tensor Engine's intake of weight columns: 31 us busy of a 58 us window. Gate/up
  is about 7 us of moving columns and about 4 us of per-instruction cost.
  - Scaling the busy time: pure expert parallelism is about +16 us a layer slower. The hybrid is about +5 us, against
    at most about 6 us of per-instruction savings (gate/up 4, down about 2).
  - Best case for the hybrid is about -1 us a layer, under the 6.25 us (0.3 ms a step) line.
- **Closed, nothing built.** TP16 is balanced by construction, and any expert-parallel layout adds slowest-rank
  intake that is larger than or equal to what it saves.

### Speculative decoding (n-gram) for forced tool calls: closed by estimate (2026-12-20)

- Plugin support:
  - The plugin has a seam for speculative workers (model_executor/spec_worker.py; models declare
    catalog speculative_algorithms). Only Kimi K3 (MTP) declares one.
  - Qwen3-VL declares none and has no verify graph: there is no decode graph taking k+1 rows a request.
  - A build would need an n-gram worker, a verify graph (rows = streams x (k+1)), and grammar masks for the k
    draft positions.
- Acceptance, offline:
  - Source: the saved greedy outputs (grammar dump gearly: 6 forced tool calls of about 340 tokens and 4 json; 22
    plain-chat answers from the gate benches).
  - Method: prompt rebuilt with the chat template and tools, prompt-lookup draft from prompt plus output so far,
    longest suffix up to 4 tokens. Script: qwen3-vl scripts/ngram_accept.py (vision, after 81acc69).
  - Mean tokens a verify step at k = 2 / 4 / 8: tool calls 1.19 / 1.22 / 1.22; json 1.13 / 1.14 / 1.15; chat
    1.10 / 1.11 / 1.12.
  - The model paraphrases the report rather than copying it. The bench prompts are repeated filler text, which
    favours n-gram matches, so customer traffic is likely lower.
- Expected tok/s on forced tool calls, best k:
  - Step time by rows, from measured decode: 3.27 ms at 1 row, 6.49 at 6, 9.26 at 13, then 0.39 ms a row.
  - Host and grammar time is today's tool-call step minus the device step, assumed not to grow with the draft
    (optimistic).
  - 1 stream: 176 -> 182 tok/s (+3%, k=1). 6 streams: 102 -> 94 (-7%). 13 streams: 79 -> 65 (-18%).
- **Closed, nothing built.** No stream count reaches +10%. At 1.2 tokens a step, the extra verify rows cost more
  than they return.

### Grammar decode split into a forward launch and a masked sampler launch: closed by estimate (2026-12-20)

- Idea: under device grammar, launch the forward (to the logits) at its forward, overlapped. Then launch a small
  masked sampler graph on the device logits once the host has filled the mask.
- Blocker: the program-switch fence (model_executor/program_fence.py). Every model execution whose NEFF differs from
  the rank's last one first drains this rank's submitted executions on the device, then meets the TP ranks on the
  host. The graphs share the runtime's collective buffers, and the sampler needs a collective (the cross-rank
  greedy or top-k pick).
  - Alternating forward and sampler switches programs at every launch, so at most one graph is ever queued.
  - The sampler's submit waits for the forward to finish. The next forward's submit waits for the sampler.
  - So every submit and the scheduler's launch path between the two are exposed, where plain chat hides them by
    queueing the next forward behind the running one.
- Estimate at 13 rows, from the early-inputs host trace (today 12.6 ms a step, 79 tok/s; plain chat 9.85 ms).
  - Exposed time per step:
    - device forward plus sampler: about 9.85 + 0.15 ms (the sampler graph's own collective and epilogue);
    - the sampler submit: 0.2-0.68 ms;
    - the next forward's launch path after the sampler ends: scheduling, receive and select 1.0-1.1 ms, input
      build 0.42, submit 0.68;
    - two fences: about 0.1 ms.
  - Result: about 12.0 ms optimistic, 12.8 ms with today's submit, so 83 down to 78 tok/s against the 83 line.
  - The mask fill and upload (0.97 ms) do come off the critical path. But the forward's launch path goes onto it.
- 1 stream: about 3.3 ms of device plus the same 2.3-2.8 ms of exposed launch path, against today's 5.70 ms. No
  gain.
- A sampler with no collective would avoid the fence. But then each rank holds only its shard's candidate: the
  host would need a host all-gather to learn the token before the next mask, on the critical path. Or the next
  forward would resolve it, too late for the mask.
- **Closed, nothing built.** At best it meets +5% at 13 streams, realistically it loses, and it loses at 1 stream.

### The grammar step's exposed host path: closed (2026-12-20)

- Measured from the early-inputs host trace (q3vl-trf-gearly, rank 0, customer config). The exposed path runs from
  the token wait's end to the deferred launch's submit end, the device idle in between. Median a step:
  - 1 row: 1.06 ms (submit 0.70, mask fill 0.09, mask unpack and upload 0.08, stream 0.04).
  - 6 rows: 1.59 ms (submit 0.67, fill 0.35, upload 0.21, stream 0.13).
  - 13 rows: 2.12 ms:
    - mask fill 0.71 (xgrammar 0.63, about 48 us a row);
    - submit 0.67;
    - mask unpack and upload 0.28;
    - the deferred sample's own overhead 0.17;
    - streaming the previous tokens 0.15;
    - grammar accept 0.04;
    - other 0.09.
- Scheduling is not on the critical path today: receive, select, the early input build (0.40 ms) and the result
  read all run after the submit, while the device computes. The "1.0-1.1 ms scheduling" figure was the two-launch
  design's exposure, not today's.
- Direct submit: already on. The customer config and every grammar trace run SGLANG_NEURON_DECODE_DIRECT_SUBMIT=1,
  and the 0.67-0.70 ms submit is measured with it. The prefill branch (q3vl-pf-direct cd4aafc) adds the same path
  for the prefill family only, so there is nothing more for decode.
- What could move off the path:
  - Streaming the previous tokens after the launch instead of before it: 0.15 ms.
  - Part of the deferred sample's overhead: under 0.17 ms.
  - Accept must precede the fill.
- Already refuted: the fill (batch matcher no gain at 13 rows, slower at 1) and the upload (packed words within
  noise). The submit is the runtime's own cost with direct submit.
- Best combination: about 0.3 ms a step at 13 rows, under the 0.5 ms line. **Closed, nothing built.**

### Prefill MoE collective pair (7.9 ms of the 1024 prefill): skew split, overlap and block size closed (2026-12-20)

- Split, from the node 59 control's serve-window profile of one 1024 prefill (8 of 16 ranks, even ranks; pq_moeskew
  in qwen3-vl pf-gate 54de94d). Profiled rank 0 wall 41.2 ms, matching the 40.7 ms unprofiled.
  - Expert kernel per rank: 14.3-15.2 ms a prefill over 48 layers.
  - Rank skew (slowest minus median rank, per layer): 2.63 ms summed, 2.32 ms as 48 x the median layer (48 us).
    The two agree, so profiler stalls do not inflate it.
  - The rest of the 7.9 ms, about 5.3-5.6 ms, is the all-gather and reduce-scatter transfer itself.
- Row chunks, refuted: QWEN3_VL_PREFILL_MOE_CHUNKS=2 (fork q3vl-pf-moechunk e3d7b44, opt-in, default 1).
  - The MoE runs on 2 row chunks, each with its own all-gather and reduce-scatter.
  - Node 9: the 1024 prefill took 59.3 ms against 40.7, and the 2048 prefill 71.9 against 55.6. 291 collectives.
    The image gate passed.
  - Each chunk reloads every local expert's weights, and the expert kernel's cost is those weight reads. The 4-chunk
    run was cancelled.
- Column slices of the down projection, closed by estimate:
  - Only the MoE reduce-scatter can hide behind compute (about 55 us x 48 = 2.6 ms). The all-gather must finish before
    routing starts.
  - 2 slices: hide 1.3 ms at most, minus 48 extra calls at about 10 us. Net about 0.8 ms.
  - 4 slices: net about 0.5 ms.
  - Either one also needs a rewrite of the vendor kernel.
  - Expert-group slices need a full-size reduce-scatter per group (+2.6 ms each). Under the 3 ms line.
- Smaller expert blocks, closed by estimate:
  - The hybrid kernel asserts that the block is a multiple of 256, and our 256 is its minimum. The 128-block kernel
    has no dynamic loop and runs every possible block.
  - The kernel is bound by weight intake (tensor engine 17% busy in the one-device profile). Each block reloads its
    expert's weights, at about 35-40 us a block.
  - Removing all padding would save at most the tensor engine's share, under 2.6 ms of 15.2. Smaller blocks would add
    weight reloads. Under the 3 ms line.
- Balance: the 2.3-2.6 ms skew is itself below the 3 ms line, even if fully removed. **Closed, nothing merged.**

### Grammar mask fill split across the host's ranks: refuted (2026-12-20)

- Built: SGLANG_NEURON_DEVICE_GRAMMAR_ROW_SPLIT=1 (fork branch q3vl-grammar-rowsplit e74ed1e, not merged;
  sglang_neuron/grammar_rows.py).
  - Row i of a step's xgrammar bitmask is filled by TP rank i % 16 into a two-buffer bitmask in the host's shared
    memory. The rank then publishes its step number and spins until every rank has, and unpacks its vocabulary
    shard as before.
  - Accept still runs on every rank, since rows move between ranks when the batch changes (3 us a row).
- Microbench, 16 processes on node 22, 48 us a row: barrier wait 2-3 us median (p99 10 us); split fill 58 us
  against 629 us for 13 rows alone.
- Gate: 13/13 constrained answers identical to the host sampler (grammar_ghost) in all four servers, controls and
  flag on. Image gate PASS (3 cold runs identical) in all four.
- Speed. One pod on node 22 (q3vl-trf-grs), control, flag, control, flag; customer config with
  QWEN3_VL_TOOL_NAME_EARLY=1; host trace on rank 0 in all four.
  - Forced tool calls at 1 / 6 / 13 streams: controls 161.7, 176.3 / 90.3, 96.9 / 70.0, 74.3 tok/s; flag 163.6,
    163.8 / 95.2, 97.4 / 75.7, 75.8.
  - At 13 streams: +5.0% on the means, but +2.0% against the nearer control. The two controls differ by 6%.
  - Plain chat unchanged: 13 streams 101.5 / 101.5 against 101.3 / 101.8.
- Host trace (exposed path, token wait's end to submit end, median a step):
  - 13 rows: mask fill 0.83-0.84 -> 0.37-0.38 ms; exposed path 2.37-2.43 -> 1.97-2.04 ms. That saves about 0.39 ms
    of a 13.2 ms step, about 3%. The barrier also waits for the ranks' arrival skew, so it saves less than the
    microbench's 0.57 ms.
  - 1 row: mask fill 0.10-0.12 -> 0.17-0.21 ms (+0.08 ms, the barrier with no work to share).
- **Refuted** under the +4% line at 13 streams (expected about 3% from the trace, measured +2% to +5% inside
  control noise), with a small loss at 1 row. A row threshold, for example 4 rows, would remove the 1-row cost but
  not lift 13 streams over the line. Flag left unmerged.

### Three grammar-path levers stacked: refuted (2026-12-20)

- Stack (fork branch q3vl-grammar-stack 6d5cc89, not merged):
  - QWEN3_VL_MOE_ATTN_RESID=1;
  - SGLANG_NEURON_DEVICE_GRAMMAR_ROW_SPLIT=1, with ROW_SPLIT_MIN_ROWS=2 so 1-row steps fill on every rank;
  - new SGLANG_NEURON_DEVICE_GRAMMAR_STREAM_AFTER_LAUNCH=1: a grammar batch's stream_output calls are held during
    its result and sent after launch_batch_sample_if_needed (managers/stream_after_launch.py).
- Customer config, host trace off, node 22.
- First run, control / stack (q3vl-trf-gstk), stopped after the first stack server. The stack's cold image answer
  differs from the control's after "eye-catching", and all 12 constrained answers changed length.
- Isolation (q3vl-trf-giso; qwen3-vl pf-gate for the teacher client): control, residual alone, grammar-only, control,
  grammar-only.
  - The residual alone gives the stack's changed answer, so ATTN_RESID is not byte-equal in serving. The slope
    bench's byte-equality does not carry over.
  - Its teacher gate equals the control's: 412/417 top-1 over the 5 CPU fp32 references (62/66, 127/128, 128/128,
    37/37, 58/58), agreement-token CE equal within 0.002. Top logprobs are capped at 0 in this config, so the CE
    covers agreeing tokens only.
  - The grammar-only pair keeps the control's image answer and teacher score.
- Speed, grammar-only against control (control 1 / control 2 against grammar 1 / grammar 2):
  - Forced tool calls, greedy, at 1 / 6 / 13 streams: 165.1, 170.7 / 94.6, 97.5 / 74.2, 76.0 against 165.0, 164.6
    / 92.4, 97.8 / 75.0, 78.4.
  - Forced tool calls, topk_topp: 166.2, 173.2 / 100.6, 100.2 / 82.5, 81.9 against 165.1, 184.0 / 97.5, 92.5 /
    74.3, 73.8.
  - Plain chat: 265.2, 261.8 / 141.4, 140.7 / 100.9, 101.3 against 243.4, 245.5 / 140.7, 140.4 / 101.3, 101.3.
- Plain chat at 1 stream is 7% slower, twice. The row split is not the cause: alone in q3vl-trf-grs, 1-stream plain
  chat was 265.9 / 266.1 against 266.7 / 263.0, and it never runs without grammar rows. The stream-after-launch
  hooks are the only other change. They wrap run_batch, process_batch_result, launch_batch_sample_if_needed, on_idle
  and stream_output on every batch, grammar-free ones included. Why that costs about 0.27 ms a step was not
  measured.
- **Refuted.** Greedy tool calls are +3% at 13 streams against the nearer control, topk_topp tool calls -10%, and
  plain chat loses 7% at 1 stream. The residual is teacher-equal but not byte-equal, and under its own speed line.
  Nothing merged.

### 2026-12-20: a narrower (fp8) decode all-reduce at 13 rows

- Hypothesis: moving the [13, 2048] decode all-reduce (53 KB bf16) in half-width fp8 saves at least 3.1 us an
  all-reduce (0.3 ms a step over 98). Kill line: under ~18.6 us against a bf16 control interleaved in the same pod,
  each variant measured twice.
- Test: scripts/ar_chain_bench.py with ARB_KINDS (qwen3-vl 473c336, aef619c), 48 chained reductions, TP16 on one
  4-chip unit, node -59 (q3vl-trf-arb8, q3vl-trf-arb8b). Error: one reduction of distinct per-rank partials
  (N(0, 0.05) plus 4 shared outlier columns a row, sum |max| 40) against the fp32 sum.
- Per call, two passes: bf16 control 21.7 / 22.1 / 21.6 / 22.3 us (27 KB bf16 in the same pod 18.6);
  - fp8 e4m3 all-reduce 19.8 / 21.3 (the runtime posts it narrow: dtype(14), bf16 is dtype(6)); rel-RMS 3.9%,
    max abs 2.5 (bf16 0.26%, 0.20): the sum itself accumulates in fp8. e5m2 21.7 / 21.8, rel-RMS 7.4%;
  - all-gather of fp8 partials with bf16 row scales (two gathers) 187.8 / 188.0, rel-RMS 0.64%; the one-gather
    form with the scales packed by a uint8 bitcast fails to compile (NCC_IIOT902 InsertOffloadedTransposes);
  - reduce-scatter bf16 + all-gather bf16 32.0 / 32.1 / 32.2; the reduce-scatter alone 33.7 / 33.9, the fp8
    all-gather alone 10.4 / 10.2; reduce-scatter + fp8 all-gather (scales in a second gather) 61.6 / 62.6, rel-RMS
    0.66%; with packed scales it miscompiles (1416 nonfinite) or fails to compile.
- **Refuted.** The only narrow form that is faster, the plain fp8 all-reduce, saves 0.4-1.9 us (under 3.1) and
  is 15x less exact than bf16. The reduce-scatter alone costs more than the whole bf16 all-reduce, so no split
  form can win, and the gather form moves 16x the bytes. Even a perfect halving would save only about 3.3 us on
  this node (27 KB is 18.6 us here). Not wired.

### 2026-12-20: prefill-decode disaggregated serving removes the 13-stream prefill stalls

- Hypothesis: at 13 streams a decode step is 9.82 ms, of which ~2.40 ms is prefill stalls (each prefill runs on
  the same device between decode steps: ~44 ms for a 522-token moderation prompt, ~58 ms for a 1222-token chat).
  A PD decode server never runs a prefill, so its step drops toward the 7.50 ms device decode: ~131 tok/s
  estimated. Kill line: 13-stream chat tok/s on the PD decode must beat an aggregated control, same pod and
  period, by more than 6%.
- Layout: one pod on node -72 (q3vl-pd), 8 devices with EFA (xl-lnc2-trn3-efa). PD prefill server on cores
  0-15 (`--disaggregation-mode prefill --dp-size 1`), PD decode server on cores 16-31 (`--disaggregation-mode
  decode`), both `--disaggregation-transfer-backend nixl --disaggregation-bootstrap-port 8998` on the pod's
  address, and the plugin's balancer in front. Control: the aggregated server alone on cores 0-15, before (ctl1)
  and after (ctl2) the PD pair, the node otherwise quiet in our pod (another user's pod on the other 8 devices).
  Customer config, plain vision bb02192 (topk_topp, device grammar on, tool-name early, 32k context, 512x512 image
  grid), the decode with SGLang's default stream interval like the control.
- No code change. Qwen3-VL is not refused in PD, NIXL LIBFABRIC works between two servers on one node, and the
  decode server gets M-RoPE positions from SGLang itself (the decode batch keeps each request's multimodal
  inputs, so its M-RoPE delta). The vision tower is built and run on the prefill only (its early-intake hook is
  installed with the prefill graphs).
- Gate: image gate 3 cold runs identical on every server, and the PD answer is token-identical to the aggregated
  one (65 tokens). Four greedy text prompts (16-1235 tokens in, 56-160 out, cache flushed before each): 4/4
  identical. No request errors in any run.
- Speed (traffic bench `--stagger --mixed`, 3 rounds; control 1 / control 2 against PD run 1 / PD run 2):
  - Chat at 1 / 6 / 13 streams: 267.3, 267.2 / 141.7, 142.1 / 104.2, 104.1 against 266.7, 266.1 / 159.1,
    159.2 / 124.4, 124.4 tok/s. 13 streams +19.4%, 6 streams +12.2%, 1 stream flat.
  - Chat first token at 1 / 6 / 13: 72, 70 / 74, 72 / 76, 76 ms against 86, 83 / 95, 89 / 89, 89 ms (+13-17 ms,
    the KV hand-off and the decode's admission; still under 100 ms).
  - Moderation alone (1 stream): 127, 127 against 141, 139 ms end to end.
  - Mixed 13 (12 chat + one moderation after another): moderation 214, 214 (p90 332, 333) against 231, 232 ms
    (p90 256, 239); chat 90.0, 90.1 against 124.4, 124.4 tok/s (+38%). Mixed 6: moderation 180, 180 (p90 242,
    240) against 195, 195 ms (p90 200, 200); chat 121.6, 121.7 against 161.1, 160.9.
  - 13 moderation calls at once: 702, 701 against 533, 532 ms.
- Reading: the 13-stream decode reached 124.4 tok/s (8.0 ms a token) against the 131 estimate, and PD decode at
  13 runs at its no-prefill rate even with moderation calls mixed in. The cost is ~14 ms of first token and of
  moderation end to end at low load, and twice the chips: aggregate chat 1404 tok/s on 8 devices against 1242
  on 4. At 13 streams the prefill server is busy about half the time (13 prefills of ~57 ms per 1.6 s request),
  so one prefill server could feed about two decode servers; that 1P2D layout (12 devices, 26 streams at ~124)
  was not run.
- **Confirmed** over the kill line: +19.4% at 13 streams against both controls (control spread 0.1%, PD spread
  0%). Gate pass. Logs in /tmp/trf/joblogs/q3vl-pd-*.

### 2026-12-20: one prefill server feeds two decode servers across three nodes (1P2D) at the 1P1D rate

- Hypothesis: the 1P1D prefill server is busy about half the time at 13 streams, so one prefill server can feed two
  decode servers, each still at >= 95% of the 1P1D rate. Kill line: 13-stream chat below 118 tok/s on either decode
  server (95% of 124.4).
- Layout: three pods of 4 devices each (x-lnc2-efa-4), one a node: prefill on -59, decode A on -22, decode B on -72,
  same subnet and security groups; every KV hand-off crosses EFA. Each decode pod runs its own plugin balancer (one
  prefill + its decode) and its own traffic bench, both benches started at the same second, so both decode servers
  see 13 streams at once (26 on the prefill). Normal (aggregated) control on a fourth 4-device pod on -59.
  Customer config, plain vision bb02192, the same server flags and env as the 1P1D run.
- EFA across nodes: fi_pingpong -59 to -22 (efa-direct, rdm) 8 KiB 14.75 us a transfer. A pingpong server started
  by a `kubectl exec` that then ends dies with the session (connection refused); detach it with setsid.
- Gate: image gate 3 cold runs identical on both decode servers and the control (65 tokens), both decode answers
  identical to the control's; 4/4 greedy text answers identical. No request errors in any run.
- Speed (three runs of both decode servers at once, A then B; tok/s a stream):
  - 13 streams: 124.3/124.4, 124.4/124.4, 124.0/124.3 (1P1D 124.4, control 104.1). Mixed 13 chat
    124.5/124.3, 124.5/124.5, 122.0/124.4 (control 89.9).
  - 6 streams: 158.4/158.7, 158.8/157.1, 141.8/159.4 (1P1D 159.1, control 141.3); 1 stream 264.8/266.1,
    265.8/265.3, 258.2/265.8 (control 263.4). The low run-3 numbers are all on decode A (-22, where another user's
    pods ran); its 13-stream number held.
  - First token at 13 streams 73-90 ms (p90 <= 105), as 1P1D (89); at 1 stream decode B is ~18 ms lower than A
    (63-67 vs 82-84 ms) on every run, a node difference, not load.
  - Moderation alone 127-148 ms (1P1D 139-141, control 130). Mixed 13 moderation 218-238 ms (p90 272-294) against
    1P1D 214-239 and control 214 (p90 325). Mixed 6 moderation 187-199 ms.
  - 13 moderation calls at once on each decode server (26 on the prefill): 538-932 ms against 529 ms 1P1D and
    702 ms control; the one place the shared prefill shows.
  - Prefill load: ~6.4 chat requests a second over both servers at 26 streams, ~57 ms each, so ~40% busy.
- Cross-node 1P1D (prefill -59, decode -22 alone): 1 / 6 / 13 streams 263.7 / 158.1 / 124.1 tok/s, first token
  85-90 ms, moderation 142 ms, against the same-node 1P1D 266.7 / 159.1 / 124.4, 86-89 ms, 141 ms: the EFA hop
  costs nothing measurable.
- **Confirmed**: 1P2D on 12 devices gives 26 streams at 124.0-124.4 tok/s (aggregate ~2800 tok/s), over the 118
  kill line on every run; only the 13-moderation burst gets slower. Gate pass. Logs in /tmp/trf/joblogs/q3vl-1p2d-*.

### 13-row MoE all-reduce hidden under the expert kernel: closed by estimate (2026-12-20)

- Hypothesis: issuing the MoE output's all-reduce in pieces from inside the 13-row expert kernel (moe_lowc_bf16.py),
  as column blocks of the down projection finish, or overlapping it with the next layer's attention start, hides at
  least 6.25 us a layer (0.3 ms a step). Nothing built; no branch made.
- Where a piece could start: nowhere early. Every tile's down matmul adds into one PSUM bank that holds all 2048
  columns, so no column is final until the last expert tile is done. After that the kernel only does the two-core
  sum and the store (about 2-3 us). So in today's kernel there is no compute left to hide a piece under.
- Reordered kernel (all gate/up first, then the down projection one column block at a time): the most it could hide
  under is the down matmul, about 9 us a layer (0.44 ms a step at 13 rows). But today the down matmul runs under the
  weight stream. Moved to the end, it lengthens the kernel by up to that same 9 us.
- Cost of the pieces: each all-reduce has a fixed cost of about 9-11 us (size sweep: 4 KB 8.9-11.2 us, 27 KB
  14-15, 53 KB 19.4-22.3). The calls run one after another: splitting the prefill all-reduce into 2 or 4 pieces
  made first token 69 -> 73 / 77 / 83 ms. With 2 pieces, about 10 us of extra collective time buys at most about
  4.5 us of overlap, a net loss of about 5 us a layer.
- Best case, if the pieces could run at the same time: the exposed tail drops from a 53 KB all-reduce to a 27 KB
  one. That is 6-7 us in the bench and about 4.4 us at the serving rate (14.4 us for 53 KB), before the reorder's
  cost. Under 6.25.
- The next layer's attention start: already tested (the input-independent attention work did not overlap usefully).
  In serving, about 5.5 us of each 14.4 us all-reduce already sits under other work (only 8.9 us has no engine
  computing).
- A plain in-kernel all-reduce at the end, as the 1-row kernel's opt-in QWEN3_VL_MOE_T1_AR does (whole [H] on one
  shared HBM tensor), only removes a graph boundary and the add. By the ATTN_RESID result that is about 2.7 us a
  layer. Under the line.
- **Closed by estimate.** The ceiling is under 6.25 us a layer in every form, so nothing was built or benched.

### The 1-stream gap is the topk_topp sampler (2026-12-20)

- Question: 1 stream runs 253-267 tok/s on the customer config, against 297-306 on older builds (ship6). Which
  customer setting costs the ~0.3 ms a step? One pod on -22 (q3vl-trf-s1sw, plugin vision d81222e, code equal to
  720f285), each setting toggled off in turn against the full customer config. Plain chat, 1 stream, 8 requests of
  1222 in / 400 out at temperature 0. Image gate: 3 cold runs identical in every server.
- Control (customer config): 264.3 tok/s (p10 263.1), a 3.78 ms step; first token 74 ms, moderation 129 ms.
- Greedy sampler (SGLANG_NEURON_SAMPLER=greedy, everything else the same): 291.8 tok/s (p10 289.2), a 3.43 ms step.
  That is +10.4%, or 0.36 ms a step. The image answer is the same as the control's.
- Device grammar off (SGLANG_NEURON_DEVICE_GRAMMAR=0): 266.4 tok/s (+0.8%), no effect. Its temperature-0 image
  answer differs from the grammar-on servers at word 7 ("A beach" against "Blue water"): grammar on and off compile
  different decode graphs.
- Not run: early inputs off, direct submit off, tool name early off, 4k context, and the 1-stream host trace. The
  pod was released early for the sampler A/B, since none of these is likely worth 3% alone. Already measured
  elsewhere: -O1 costs 7% (251 against 268) and overlap off costs 46%.
- The rest of the gap to ship6's 306: the fused greedy LM head (QWEN3_VL_LM_HEAD_GREEDY, worth ~6 tok/s). The device
  grammar flag turns it off, and topk_topp never uses it.
- Where the sampler time goes. This is the old 1-row topk_topp profile at -O1 (d886de1), split by line
  (q3vl-trf-anas1), in instruction time. Engines overlap, so these add up to more than the 0.36 ms wall gap:
  - the two hash passes of the Gumbel noise (_mix31) over the rank's 9496 tokens: 0.32 ms;
  - the vocab-pad mask and ids: 0.15 ms (the mask never fires, since 16 x 9496 = 151936);
  - the perturbed score: 0.10 ms;
  - the first-max: 0.09 ms;
  - the two rotational top-256 passes (shard 9496 -> 256, pool 4096 -> 256): 0.58 ms.
- **Confirmed**: the sampler is the movable piece, 0.36 ms a step. The 285 target needs ~0.27 ms of it removed. A
  fresh -O2 1-row profile is still owed.
### 2026-12-21: an 8-chip TP32 decode server in split serving: +2.5% a stream at 13 streams, refuted

- Hypothesis: a decode server on 8 chips (TP32, LNC2) halves each rank's expert columns and lifts the 13-stream
  rate well past the 4-chip TP16 decode. Kill line: TP32 must beat TP16 by more than 10% a stream at 13 streams
  (it uses twice the chips).
- Layout: prefill server TP16 on a 4-device pod on -22; decode server on an 8-device pod on -72 (cores 0-31 for
  TP32, then cores 0-15 for the TP16 control in the same pod right after, same prefill); nixl over EFA, plugin
  balancer in front. Customer config, decode plugin bb02192 (TP32 compile cache in its own directory), qwen3-vl
  aef619c.
- TP32 is accepted with no model change: headsplit attention turns itself off at one query head a rank, the KV
  head is already replicated at TP16, and the expert kernel's 2I <= 128 check passes (I = 24 a rank).
- Blocker found and fixed (opt-in): a TP16 prefill refused every TP32 decode rank at registration. Upstream's
  `_init_hetero_tp_prep_handle` counts the head groups a prefill rank feeds as decode_tp // prefill_tp //
  (decode_tp // kv_heads) = 32 // 16 // 8 = 0 and its tiling assert fails. When both servers replicate the KV
  heads, each rank holds one head and a decode rank's pages are a whole copy of one prefill rank's. Fork branch
  q3vl-tp32-kvrep (b391db6, e226119): SGLANG_NEURON_PD_REPLICATED_KV_HEADS=1 on the prefill prepares such a peer
  as one head a rank. Host-side only; the plugin's kernel-source check still forced a fresh prefill compile cache.
  Not merged (TP32 is refuted).
- All-reduce chain bench (scripts/ar_chain_bench.py, 96 chained, same pod): 32 ranks 12.8 us at 1x2048, 22.7 us
  at 13x2048; 16 ranks 12.5 and 23.3 us. Spanning 8 chips costs nothing measurable.
- Speed (traffic bench `--stagger --mixed`, 3 rounds; TP32 against the TP16 control):
  - Chat 1 / 6 / 13 streams: 260.2 / 160.6 / 127.4 against 266.7 / 159.2 / 124.3 tok/s: -2.4%, +0.9%, +2.5%.
  - Mixed 13 chat 127.3 vs 124.3; mixed 13 moderation 233 vs 232 ms; moderation alone 144 vs 136 ms.
  - First token at 13 streams 95 vs 89 ms (p90 96 vs 89).
  - Per chip (13 streams, prefill included): TP32 1P1D 1656 tok/s on 12 chips = 138 a chip; TP16 1P1D 1616 on 8
    = 202; the 1P2D layout (26 streams at ~124 on 12 chips) = ~270.
- Why so little: the per-rank expert work does not halve. The packed expert layout keeps the down projection at
  H/2 = 1024 columns a rank at any TP (only the partitions used drop from 96 to 48), so the weight columns the
  Tensor Engine takes in go from 2560 to 1792 (-30%), not -50%. Attention is a per-layer fixed cost and runs one
  query head a rank without headsplit. The measured gain (~0.2 ms of the ~8 ms step) is under even that
  estimate (~0.8 ms); no device profile was taken.
- Gate: TP32 image gate 3 cold runs identical (63 tokens), but the greedy answers differ from TP16 (65 tokens;
  text 1/4 identical), as expected from a different reduction order. The TP16 control matches the 1P2D answers
  exactly (image and 4/4 text). Teacher-forced gate not run: refuted on speed first.
- **Refuted**: +2.5% at 13 streams against a +10% line, on twice the chips. The 1P2D layout is the better use of
  12 chips. Logs in /tmp/trf/joblogs/q3vl-tp32-*.

### 2026-12-21: split serving's first token comes from the prefill server (q3vl-pdttft-early 7bbd3d9)

- Question: split serving (one prefill + one decode server) adds 13-17 ms of first token and ~14 ms of moderation end
  to end against the normal server (472f914). Where do they go, and can the largest movable part go?
- Layout: two 4-device pods, prefill on -22, decode, balancer and client on -72 (cross-node = same-node, d81222e).
  Customer config, vision bb02192. Each request named with a `tft` rid, timed by QWEN3_VL_TFT_TRACE on both servers,
  SGLang's `--enable-request-time-stats-logging` and the balancer's trace, joined per request.
- One request at 1 stream, median of 12 (control, ms from the client's send; parts add up to the client's number):
  - Chat (1222 in): client to balancer to prefill 2.2; tokenize 3.6; to the scheduler and the bootstrap 3.0 (the
    decode's destination pages had arrived at 6.5, before the prefill scheduler had the request at 6.6); batch
    build 1.5; prefill forward with its launch 66.4; KV transfer, its status and the decode's poll 6.8 (30 MB a
    rank at 4.06 GB/s, 16 ranks = 65 GB/s of the pod's 4 x 200 Gb/s EFA); decode admission and its first chunk
    2.0; balancer to client 0.4. Total 85.9 (client 85.9).
  - Moderation (522 in): 2.5 / 2.3 / 3.4 / 1.4 / 51.0 / transfer 4.3 (15 MB a rank) / 2.2 / 0.6 = 67.7.
  - The first token never waits for a decode step: the decode streams it as it merges the request.
- Ceilings: transfer floor 480 MB / 100 GB/s = 4.8 ms, so ~2 ms movable; bootstrap ~2 ms (optimistic prefill
  could hide it); HTTP hop ~1 ms. Streaming the prefill's own first token skips transfer + status + decode admission
  (~8.8 ms) for a ~0.7 ms prefill output path: the largest movable part.
- Change (opt-in, both off = today): `SGLANG_NEURON_PD_PREFILL_FIRST_TOKEN=1` on the prefill streams a streamed
  request's first token right after its result is processed and its last send queued
  (sglang_patches/pd_prefill_first_token). The balancer's `--prefill-first-token` sends the client the prefill's
  opening and first text chunk when they come before the decode's first event, then the decode's stream without
  its opening chunk and that text; both halves get one rid so every chunk has one id. Plain streamed chat only
  (no tools, stop strings, logprobs, n > 1). A request whose first token came from the prefill is not retried after
  a later failure. The env registry entry changes the kernel stamp, so the prefill compiled into a fresh cache; the
  decode ran bb02192 unchanged.
- A/B: both balancers on the same two servers (prefill with the flag), alternating, 5 bench runs each
  (`--stagger --mixed`, 3 rounds) and 4 traced pairs; the very first control (prefill without the hook) 85.9 ms.
  - Chat first token, 1 stream: 90, 85, 85, 91, 86 against 78, 78, 77, 78, 76 ms (bench); traced pairs 90.6 / 80.8,
    88.6 / 81.1, 85.2 / 79.7, 86.8 / 78.0 (-5.5 to -9.8, median -8). 6 streams 89-97 against 77-79; 13 streams
    89-99 against 77-82.
  - Decode tok/s (bench, runs 3-5, quiet node): 1 stream 266.3, 266.4, 265.9 against 263.3, 264.7, 263.1; 6 streams
    159.1-159.6 against 158.7-158.8; 13 streams 124.2-124.5 against 123.8-124.0. The bench times decode from the
    first token, which now comes ~10 ms earlier (token 1 to token 2: 6-8 ms against 13-16 ms). From the second token
    the pace is the same: 265.0-266.6 against 266.1-267.2 tok/s (median gap 3.75 ms both).
  - Moderation end to end unchanged (140-147 against 140-141 ms): its last token still waits for the KV. Its first
    token: 66-73 against 60-62 ms. Mixed 13: moderation 232-252 against 232-243 ms, chat 112.8-124.4 against
    116.2-124.1 (runs 1-2 noisy on both sides).
  - Runs 1-2 were on a busy node (one early run at 1 stream 179.7 tok/s, one control at 13 streams 115.1); runs 3-5
    are the clean ones.
- Gate: image gate 3 cold runs identical (65 tokens) on both, early identical to control; 4 greedy text prompts
  (cache flushed before each) 4/4 identical non-streamed and 4/4 streamed (one opening chunk each); 1301 of 1309
  early-balancer requests took the prefill's token, no prefix mismatch, no errors.
- **Confirmed** for chat first token: -8 ms median at 1 stream (kill line 5), -11 at 6 and 13 streams; decode pace
  unchanged, the bench's decode number -0.4 to -1.1% only from its earlier first token. Not a fix for moderation end
  to end (still ~140 against ~127 on the normal server, target ~115); left there: transfer ~2 ms, bootstrap ~2 ms,
  hop ~1 ms. Not wired for forced tool calls (the customer's), whose first chunk is a tool-call name with a
  per-server random id. Logs in /tmp/trf/joblogs/q3vl-pdt-*.

### 2026-12-21: speculative decoding with a trained draft (EAGLE-3 head, Qwen3-0.6B): clears at 1 and 6 streams, not at 13

- Question: can a trained draft lift per-stream decode toward 285 tok/s at 1 / 6 / 13 streams? Split-serving decode
  today: 266 / 159 / 124 tok/s. Kill line: under +15% at 6 or 13 streams, and under 285 at 1 stream.
- Drafts on Hugging Face:
  - AngelSlim/Qwen3-VL-30B-A3B-Instruct_eagle3: trained for this model. One layer, draft vocab 32000, uses the
    target's embedding.
  - nm-testing/Speculator-Qwen3-30B-MOE-VL-Eagle3: trained for the FP8 checkpoint.
  - EAGLE-3 heads for the text-only Qwen3-30B-A3B (RedHatAI, lmsys, Tengyunw and others): a different target, not
    tried.
  - Qwen3-0.6B as a standalone draft: same tokenizer.
- Upstream SGLang in the image has EAGLE / EAGLE3 / STANDALONE / NGRAM / DFLASH, and Qwen3-VL captures EAGLE-3
  features by default at layers 2 / 24 / 45 (AngelSlim trains on the same layers). The plugin serves speculative
  decoding only through a model's own worker (model_executor/spec_worker.py). Only Kimi K3 declares one. Qwen3.5
  has verify kernels to copy from (models/qwen35/kernels/giga/attn_verify.py, verify_stack.py).
- Acceptance, measured offline (tools/spec/spec_accept.py on fork branch q3vl-spec-eagle3 2214fa2):
  - Samples: greedy outputs from the device server (plugin bb02192, customer config, temperature 0), 1 pod on -72.
    12 chat summaries of news articles (900-1150 tokens in, 256-400 out), 12 forced submit_report tool calls on the
    same articles (400 out), and 4 + 4 of the bench's filler prompts.
  - The target runs on CPU in bf16. Its argmax agrees with the device output on 95-99% of tokens; the device runs
    fp8 experts. Drafts are chained, and each verify step emits accepted + 1 tokens.
  - Tokens a verify step at k = 1 / 2 / 3 / 4 / 8, chat then tool calls:
    - AngelSlim EAGLE-3: chat 1.53 / 1.78 / 1.90 / 1.95 / 2.01; tool calls 1.55 / 1.83 / 1.95 / 2.02 / 2.08.
      The first draft token matches 54-56% of the time. AngelSlim's own vLLM numbers at k = 4 are 2.13-2.19 on
      Alpaca and MT-bench, so the head itself is weak; this is not a bug in the simulation.
    - Feature layers 3 / 25 / 46 instead: within 0.03.
    - nm-testing EAGLE-3: 1.26-1.33 at every k.
    - Qwen3-0.6B: chat 1.63 / 2.02 / 2.26 / 2.41 / 2.67; tool calls 1.66 / 2.08 / 2.35 / 2.52 / 2.84.
  - Greedy only. With topk_topp sampling the acceptance will be lower.
- Decode step by rows, measured (q3vl-spec-rows on -72, one 4-device unit, customer config, chat 1222 in / 400 out
  at once, median of the server's 40-step decode windows with all rows running):
  - rows 1 / 2 / 4 / 6 / 8 / 13 / 16: 3.77 / 4.56 / 5.34 / 6.32 / 6.99 / 8.06 / 8.77 ms (1 row 266 tok/s, 6 rows
    158, 13 rows 124: the split-serving numbers).
  - rows 26 / 32 / 52 / 64: 18.65 / 21.73 / 33.46 / 36.92 ms.
  - Above 16 rows the experts leave moe_lowc_bf16 (the kernel asserts T <= 16) for moe_block_tkg, and the step
    doubles. Compiling the new row graphs cost ~1 min each (32k context with the 2048/4096 rungs, or 4k context).
- Draft head cost on device, measured (tools/spec/draft_head_bench.py: k chained steps in one graph, one core,
  plain torch lowered by the compiler, no NKI):
  - One TP16 rank's shard: 0.35 / 0.38 / 0.41 ms a step at 1 / 6 / 13 rows. Of that, 2048 tokens of draft KV is
    ~0.04 ms. Collectives are not included (~0.03 ms more).
  - Whole head on one core: 1.06-1.41 ms a step.
  - The shard holds ~18 MB a rank (~15 us at HBM rate), so an NKI head could be ~0.1 ms.
- Estimate: tok/s per stream = tokens a step / (verify step at streams x (k+1) rows + k draft steps). Tool calls
  (the customer's) with AngelSlim, measured draft cost (0.40 ms a step), then an NKI head (0.1 ms):
  - 1 stream: k = 1: 312 / 333; k = 2 (3 rows ~4.95 ms): 318 / 355; k = 3: 298 / 346. Against 266; clears 285.
  - 6 streams: k = 1 (12 rows on the 13-row graph, 8.06 ms): 184 / 190 tok/s, +16% / +20% over 158.3. Chat:
    +14.5% / +18%. At k >= 2 the rows go over 16, and it loses.
  - 13 streams: k = 1 (26 rows): today 81 tok/s (-35%). If more than 16 rows cost the measured 13-to-16-row slope
    (0.24 ms a row), 26 rows would take ~11.1 ms: 135-138 tok/s, +8-11%. Under the line.
  - Qwen3-0.6B accepts more tokens, but runs 28 layers a draft step (~1 ms or more a step on TP16 by the
    per-layer cost of the target). At 1 stream and k = 2 that is under 280, so it loses to the EAGLE-3 head.
- **Clears at 1 and 6 streams (not refuted); 13 streams does not clear.** The 6-stream margin is thin: +14.5..16%
  with today's compiler-lowered head, +18..20% with an NKI head.
- Open risks, not measured:
  - Forced tool calls need grammar masks for k + 1 positions a stream. The 13-row mask fill is 0.84 ms, so at 6
    streams and k = 1 this can take the whole gain.
  - Sampling acceptance under topk_topp.
  - Verify rows of the same request need causal attention among the step's new rows (the Qwen3.5 attn_verify
    pattern).
- Build plan (opt-in, fork branch q3vl-spec-eagle3), smallest killer first:
  1. Draft head as an NKI or fused graph at TP16. Kill if it costs over 0.4 ms a step at 6 rows.
  2. Verify graph at 2 rows a stream (attention with causal new rows, lowc experts up to 16 rows, k + 1 sampler
     rows). Gate: greedy output identical to the non-speculative greedy. Kill if 12 verify rows cost more than
     the 8.06 ms 13-row decode.
  3. Grammar masks for the draft position. Kill if the tool-call step at 6 streams gains under +15%.
  4. A worker under the plugin's speculative seam (catalog speculative_algorithms EAGLE3 for Qwen3-VL), on for at
    most 6 streams a server (at 13 the step is device-bound).
  - Only the tools are on the branch so far (2214fa2). Logs in /tmp/trf/joblogs/q3vl-spec-*.

### 2026-12-21: decode-server settings that were held back by prefills, measured on split serving

- Question: which settings were refuted or blocked on the normal server only because prefills ran between decode
  steps, and do they pay on a split-serving decode server (no prefill ever runs there)?
- Layout: one pod on -59 (q3vl-pdd), 8 devices. The prefill server stays up on cores 0-15. The decode server on
  cores 16-31 is restarted for each setting, with the plugin's balancer in front. Customer config, plugin vision
  bb02192 code, the same server flags as the 1P1D run. Four controls spread through the run.
- Each setting ran the same checks: image gate (3 cold runs), 4 greedy text prompts, 13 constrained requests
  (cache flushed before each, answers compared with the first control), the plain traffic bench (1 / 6 / 13
  streams, mixed) and forced tool calls, greedy and topk_topp, at 1 / 6 / 13 streams.
- Controls (tok/s a stream at 1 / 6 / 13):
  - Plain chat: 265.8-266.5 / 158.8-159.2 / 124.2-124.4.
  - Tool calls, greedy: 167.7-168.6 / 107.6-109.8 / 87.6-89.3. On the normal server: 176 / 102 / 79.
  - Tool calls, topk_topp: 168.2-169.3 / 110.3-115.3 / 89.1-90.5.
  - Split serving alone gives forced tool calls +11% at 13 streams and +7% at 6, and -4% at 1 stream.
  - At 13 streams the four controls agree within 2% (greedy) and 1.6% (topk_topp), not the 6% seen on the
    normal server.
- `--num-continuous-decode-steps`: **not measured, it does nothing.** Nothing in this SGLang build reads it. Its
  only uses are the argument definition and the field order (sglang/srt/arg_groups). The earlier "refuted" row
  (96.5 vs 101.5 at 13 streams; 205 vs 266 at 1 stream, where no prefill runs) measured noise or the node, not
  the flag.
- Forward and sampler launched separately: **still closed by estimate.** The fence that drains at every switch is
  between the forward and the sampler, not the prefill, so a decode server keeps it. No code exists for it:
  q3vl-device-grammar-split is the other idea (masked graph twins).
  - On the decode server today, a 13-row greedy tool-call step is about 11.4 ms (88 tok/s), against 8.0 ms for plain
    chat.
  - Split launches would take about 8.15 ms of device time, plus 0.2-0.68 ms for the sampler submit, plus about 2.1
    ms for the forward's launch path, plus 0.1 ms of fences: 10.6-11.1 ms.
  - That is at most +7%, and about 0 against the row split below. Both shorten the same mask fill, so they would
    not stack.
- `--scheduler-recv-interval 4` (SGLang polls for new requests every 4th step), a host-path knob. Direct submit is
  already on in the customer config.
  - Plain chat 266.5-266.6 / 159.0-159.3 / 124.4-124.5: flat.
  - Tool calls at 13 streams: greedy 87.7 / 87.1, topk_topp 95.7 / 89.0. The one high run is not repeated.
  - Stacked on the row split: 93.3 / 100.8, the same as the row split alone.
  - **Refuted.**
- Grammar mask fill split across the host's ranks (SGLANG_NEURON_DEVICE_GRAMMAR_ROW_SPLIT=1, e74ed1e; on the
  decode only):
  - Tool calls at 13 streams: greedy 93.1 / 93.5 against controls 87.6-89.3 (+4.3% over the best control, +5.9%
    over their mean). topk_topp 100.0 / 100.2 against 89.1-90.5 (+10.5% over the best, +11.5% over the mean).
  - At 6 streams: greedy 110.4 / 111.5 (+1.5%), topk_topp 114.3 / 119.4 (+4%, noisy).
  - At 1 stream: greedy 167.1 / 167.5 (-0.5%, the 1-row barrier), topk_topp flat.
  - Plain chat unchanged: 265.8-265.9 / 158.9-159.2 / 124.1-124.3.
  - Gate: image gate pass and identical to the control, 4/4 text answers and 13/13 constrained answers identical,
    in both runs.
  - Its compile cache had to be its own (the kernel-source stamp covers graph_runner.py), so it was copied from
    -22's e74ed1e cache and completed on the first start.
  - On the normal server it was +2-5% inside 6% control noise. Here the controls are tight and the step has no
    prefill stalls, so the 0.39 ms it saves is a larger share of the step.
  - **Confirmed on the decode server** for forced tool calls at 13 streams, over the 3% line against every
    control.
  - Opt-in, default off, on fork branch q3vl-pdd-rowsplit 7d171cf (e74ed1e on today's vision). It is not merged.
    Turn it on for decode servers that carry forced tool calls. It needs every TP rank on one host.
- Target (285 tok/s a stream): still far. The best measured on the decode server is 266 (plain, 1 stream), 169
  (tool calls, 1 stream), 159 / 124 (plain chat at 6 / 13 streams) and 111-119 / 93-100 (tool calls with the row
  split at 6 / 13 streams).
- Logs in /tmp/trf/joblogs/q3vl-pdd-logs and q3vl-pdd-scripts.

### 2026-12-21: the prefill's first token reaches forced tool calls (q3vl-pdttft-early fb4776d, merged 408d118)

- Ask: the customer sends forced tool calls (named tool_choice, qwen parser, QWEN3_VL_TOOL_NAME_EARLY, device
  grammar, topk_topp). With QWEN3_VL_TOOL_NAME_EARLY the first chunk is the call's opening (id and name), sent with
  the first token, so the prefill can send it as it sends a plain first text.
- Change (balancer only): a streamed request whose tools come with a tool_choice naming one function takes the
  prefill's opening chunk of the call; the decode's own opening of the call loses its name and id
  (sse.without_first_name), its arguments pass on. response_format and continuous_usage_stats no longer keep a
  request on the decode's token. tool_choice auto/required still do (the parser holds tokens back, and the
  prefill's finish could flush them). The client's call id is the prefill's.
- Layout: both pods on -72 (prefill fb4776d with SGLANG_NEURON_PD_PREFILL_FIRST_TOKEN=1, fresh cache; decode bb02192),
  control and early balancers on the same servers, alternating.
- Gate: the 13 constrained requests of `sglang_grammar_bench.py check` (enum probe, 4 json_schema, 4 forced, 4 strict
  forced), streamed, cache flushed before each: early 13/13 identical to the control (text and token counts).
  Without flushes, two runs of the same server differ (prefix-cache hits; also control against control).
  `gate-flush` on the early balancer: flushed on / off / non-streamed identical on 4/4. Image gate 3 cold runs
  identical and = control (65 tokens); greedy text 4/4 streamed and non-streamed. 442 of 480 early requests took the
  prefill's chunk (the rest non-streamed or noearly-), no mismatch, no errors.
- Forced tool calls (`sglang_grammar_bench.py bench --stagger`, 3 rounds, 3 pairs; control / early):
  - First token: 1 stream 98.4, 98.5, 97.1 / 88.0, 87.9, 88.7 ms; 6 streams 106.5, 108.4, 108.3 / 96.0, 97.2, 96.2;
    13 streams 111.8, 109.2, 109.4 / 99.7, 98.6, 92.6 (-10 to -11 ms).
  - First argument: 1 stream 205.0, 193.7, 192.4 / 191.8, 190.4, 206.8; 6 streams 276.8, 271.4, 268.7 / 271.7,
    269.6, 267.9; 13 streams 301.5, 300.2, 304.0 / 310.7, 306.0, 302.7. Unchanged: arguments come from the decode.
  - tok/s: 1 stream 170.4, 170.4, 169.6 / 168.8, 170.1, 169.0; 6 streams 103.9, 108.8, 108.0 / 107.9, 107.7, 107.9;
    13 streams 89.0, 88.6, 87.0 / 87.8, 87.1, 87.4 (-0.5% medians; the bench times from the earlier first delta).
- Plain chat again on these servers: 1 / 6 / 13 streams first token 87 / 95 / 89 against 76 / 77 / 77 ms, tok/s
  266.2 / 159.4 / 124.4 against 265.1 / 158.9 / 123.9; moderation 141 against 140 ms.
- **Confirmed**: forced tool call first token -10 to -11 ms at 1 / 6 / 13 streams, gates identical. Merged into vision
  (408d118), both flags default off; the qwen3-vl job lists them, commented, under its split-serving settings.
  Logs in /tmp/trf/joblogs/q3vl-pdt-tool-*, q3vl-pdt-gbench.log, q3vl-pdt-gate13.log.

### 2026-12-21: speculative decoding, first build pieces: the draft head and the verify attention pass their kill lines

- Plan from the section above, smallest killer first: the draft head at TP16, then the verify rows, acceptance under
  the customer's sampler, and an estimate for the expert kernel above 16 rows. Tools on fork branch
  q3vl-spec-eagle3 f6c69b1 (tools/spec). Plugin bb02192, serving switches; pods q3vl-spec-dev (4 devices, -22) and
  q3vl-spec-cpu (CPU only, -95). Logs in /tmp/trf/joblogs/q3vl-spec-dev.log and q3vl-spec-sim*.
- Draft head at TP16, measured (draft_head_tp16.py, 16 ranks, k chained steps in one graph, plain torch):
  - Each step has 2 all-reduces and an argmax all-gather.
  - 0.18 / 0.22 / 0.28 ms a step at 1 / 6 / 13 rows. Kill line 0.4 ms at 6 rows: **passes**.
  - One rank's share alone takes 0.27 ms, of which attention is 0.13. The NKI decode attention would take ~0.04,
    so ~0.1 ms more is still there to take.
- Verify attention, measured: the served decode attention kernel (attention_decode_paged) with S new tokens per
  request, causal among them (attn_verify_bench.py). Microseconds a layer on one rank:
  - S = 1 (decode): rows 1 / 2 / 4 / 6 / 12 / 13: 17.4 / 19.1 / 35.4 / 37.0 / 51.1 / 54.4.
  - S = 2: 1 / 6 / 13 requests: 18.7 / 39.0 / 63.2.
  - S = 3: 1 / 6 / 13 requests: 22.1 / 40.3 / 65.0.
  - S = 4: 1 / 13 requests: 30.6 / 60.9.
  - So 6 requests x 2 rows cost 39.0 against 54.4 for the 13-row decode: 0.74 ms less a step. Attention reads each
    request's history once, whatever S is.
  - Gate: with 6 requests x 2 tokens, both tokens' outputs are bit-identical to two 1-token decodes in a row (the
    second after the first's K/V write).
  - The decode experts kernel (moe_lowc, fp8) at 12 rows, each of 6 tokens twice, is bit-identical row for row to
    6 rows (moe_rowid_check.py). Norms, all-reduces, the LM head and the sampler work row by row. So a verify step
    returns the decode's logits for the same graph inputs. The greedy-identical gate in serving still waits for the
    worker.
- Verify step at 6 streams x 2 rows, estimated from these parts: the 13-row step 8.06 ms minus 0.74 ms of attention
  is ~7.3 ms. Kill line 8.06: **passes** (not measured as a whole graph).
- Acceptance under topk_topp, measured (spec_sample_sim.py): the full speculative loop on CPU, with HF bf16 target
  and KV cache. The AngelSlim EAGLE-3 chain draft runs from the verify's features, with rejection sampling at
  temperature 0.7, top_k 20, top_p 0.8, seeded. 12 chat + 12 tool-call prompts; 4492 + 4806 sampled tokens.
  - Tokens a verify step at k = 1 / 2 / 3 / 4: chat 1.51 / 1.76 / 1.88 / 1.95; tool calls 1.57 / 1.86 / 2.01 / 2.08.
  - That is the same as greedy: this sampler is peaked.
  - The same loop at temperature 0 gives 1.52-1.56 / 1.81-1.88 / 1.93-2.07 on 2 chat prompts, which matches the
    teacher-forced numbers.
- Estimate per stream with these parts (tool calls, chat in parentheses):
  - 1 stream, k = 2: 3-row step ~4.95 ms minus 0.24 of attention, plus 2 draft steps 0.36 = ~5.07 ms: **367 (347)
    tok/s** against 266.
  - 6 streams, k = 1: 7.32 + 0.22 = 7.54 ms: **208 (200) tok/s**, +31% (+27%) over 158.3.
  - 13 streams: k = 1 puts 26 rows over the expert kernel's 16-row cap, onto moe_block_tkg (26 rows 18.65 ms
    measured): about -35%.
- Expert kernel (moe_lowc_bf16) above 16 rows, estimated, not built:
  - What it takes:
    - The cap is the kernel's column layout: T <= CW / 2 = 16, the two down halves in one 32-column PE tile.
    - Extend it by running the tokens as groups of 16 over each expert's weights, loaded once.
    - The down projection's PSUM accumulation ([2048 columns x T] in fp32, 64*T bytes a partition) fits up to
      T = 256.
    - Routing masks and affinities grow with T. Gates: rows bit-identical to the 16-row path, and the accuracy
      check of moe_decode_bench.
    - About 2-4 days with compile and gates.
  - Cost model: the kernel is bound by expert weight loads, about 2.69 ms a step for ~71 distinct experts at 13 rows.
    - The distinct experts at 26 / 32 / 39 / 52 / 64 rows are ~104 / 112 / 118 / 124 / 126 of 128.
    - So experts cost ~3.9 / 4.2 / 4.5 / 4.7 / 4.8 ms a step.
  - Rest of the step above the 13-row 8.06 ms:
    - Verify attention: +0.42 / +0.51 / +0.31 ms at 2 / 3 / 4 rows a stream.
    - All-reduces of [26-52, 2048], extrapolated from the size sweep: +0.55 / +0.9 / +1.3 ms.
    - The sampler: +0.15 / +0.25 / +0.35 ms.
  - Verify step at 13 streams: k = 1 ~10.4 ms, k = 2 ~11.5, k = 3 ~12.0. With the draft (0.28 ms a step):
    - k = 1: 147 (141) tok/s, +18% (+14%).
    - k = 2: 154 (145), +24% (+17%).
    - k = 3: 156 (146), +26% (+18%).
    - Against 124.1. Over the +15% line on tool calls; chat sits at the line at k = 1.
  - Without speculation it gains nothing: 13 rows already fit under 16.
- **Both kill pieces pass.** Speculation now clears at 1 and 6 streams by estimate from measured parts. At 13
  streams it clears only with the expert kernel extended past 16 rows (estimate).
- Next, in order:
  - Wire S tokens a request into the Qwen3-VL decode graph: the attention call's x [B, S, H] and inputs, slots and
    positions [B, S]. Measure the whole verify step at 6 x 2 rows.
  - Add the EAGLE-3 worker under the plugin's seam, with the greedy-identical gate in serving.
  - Add grammar masks for the draft position (forced tool calls).

### 2026-12-21: time between decode steps on the split decode server: closed (device idle ~8 us a step)

- Question: the split decode server runs 124.4 / 159 / 266 tok/s a stream at 13 / 6 / 1 streams (8.04 / 6.29 / 3.76
  ms a token), against device decode steps measured earlier at ~7.5 / ~5.8 / ~3.4 ms. Is ~0.4-0.5 ms a step idle
  device time between steps (scheduling, output handling, launch, input upload)? Kill line: device idle under 0.3 ms
  a step at 13 streams.
- Layout: one pod on -95 (q3vl-dgap, 8 devices), prefill on cores 0-15, decode on 16-31, nixl, plugin balancer in
  front; customer config, plugin vision (code = bb02192), qwen3-vl aef619c, cold node (weights and compile from
  scratch, ~25 min). Two decode runs: host trace on rank 0 with spans on the split-decode loop (decode queue,
  batch selection, request intake, sample launch); then the same plus the runtime's system profile on rank 0.
- Speed unchanged by either trace: 266.0 / 158.9 / 124.3 and 265.5 / 159.1 / 124.3 tok/s at 1 / 6 / 13 streams.
  Image gate 3 cold runs identical (65 tokens, the same answer as 1P1D); 4 greedy text answers as before.
- Device (system trace, 8.13 s of the 13-stream level and its tail, both physical cores of rank 0): busy 99.66%.
  13-row program: 926 runs, 8.040 ms each (median), gap to the next run 6-7 us median, 8-9 us mean. 6-row program
  6.29 ms, 1-row program 3.75 ms, each 6-8 us gap median; the only larger gaps (1.5-2.5 ms, a few dozen) are the
  batch-size changes as streams finish.
- Host (13 rows, mean ms a step, the parts add up to 7.92 of the 7.99 ms period): the result 5.38, of which waiting
  for the device 5.02 and streaming 0.17; the launch 2.10 (submit 0.70, input build the rest); batch selection
  0.25; request intake 0.12; decode queue 0.07. No step of 1025 had a wait under 50 us; at 1 row 16 of 2044 did.
  All host work runs while the device computes the previous step.
- Reading: the step is device time. The 13-row customer-config program takes 8.04 ms on the device; the 7.5 ms
  figure was the greedy sampler on an older build, so the extra ~0.5 ms is inside the program (the topk_topp
  sampler and the grammar-on graph, by the 1-row sampler result; not split here). Idle between steps is ~0.008 ms
  at 13 rows, 1/40 of the kill line; nothing on the host is worth moving.
- **Closed**, nothing built. Next lever for this gap is the sampler inside the decode program (13-row topk_topp
  cost). Logs and scripts in /tmp/trf/joblogs/q3vl-dgap*.

### 2026-12-21: the expert kernel past 16 rows (QWEN3_VL_LOWC_WIDE, fork branch q3vl-moe32-wide b046396)

- Why the cap is 16: at 1-16 rows moe_lowc_bf16 holds the tokens twice in one 32-wide PE column tile (2T rows), so
  that the transposed h is a block-diagonal down stationary and one matmul does both down halves. 2T <= 32 means
  T <= 16 (kernel assert; sglang_model then sends the bucket to moe_block_tkg, which loads each token's 8 experts
  separately: 26 rows is 208 expert loads against ~104 distinct experts).
- Ceiling: distinct experts at random routing are 73 / 82 / 104 / 112 / 124 at 13 / 16 / 26 / 32 / 52 rows, so
  the weight stream grows 1.4x from 13 to 26 rows, not 2x. With the tokens once a column tile (up to 32 rows), the
  gate/up matmuls and weight intake per slot stay as at 13 rows; only the down matmuls double. Estimate ~75-85 us
  a layer at 26 rows.
- Built (opt-in, default off): QWEN3_VL_LOWC_WIDE=1. Above 16 rows, the tokens once in chunks of up to 32 rows,
  one PE column tile each (two chunks above 32 rows, over the same loaded weights). The down stationary is built
  as two blocks, [h; 0] and [0; h], one matmul per down half. LNC2 exchanges only the half each core stores.
  sglang_model then runs lowc buckets up to 64 rows. At 16 rows and below the code path is unchanged. Constant fp8
  scales only (the serving config), no double-row or per-column scales.
- Microbench (one rank, fp8, ROUTE_EARLY, 4-to-8-layer slope, q3vl-mw32 on -59), us a layer:
  - 13 rows: 59.97 off and 60.09 on, sha256 identical at 1, 4 and 8 layers.
  - Wide at 26 / 32 / 52 rows: 71.6 / 70.7 / 100.2.
  - moe_block_tkg at 26 / 32 rows: 256.8 / 312.0.
  - Error against fp32: 4.72e-2 at 26 rows, 4.71e-2 at 32, 4.60e-2 at 52; 13 rows gives 4.72e-2 (all fp8 rounding).
  - Slope estimate for the step: 26 rows 18.65 - 48 x (256.8 - 71.6) us = 9.8 ms, 32 rows ~10.1 ms. Kill line was 12.
- Serving, split serving: prefill server on -72 and decode server on -59 (4 devices each, KV over EFA). Buckets
  1 2 3 4 6 7 13 26, 26 running, 64k tokens. Control and wide decode servers run one after the other, same
  plugin commit:
  - Decode step at 13 rows: 8.03 control, 8.03 wide. At 26 rows: 18.66 control, **9.88 wide**.
  - Chat tok/s a stream, 13 streams: 124.6 control, 124.4 wide. Mixed 13: 124.5 both.
  - Chat tok/s a stream, 26 streams: 53.5 control, **101.0** wide (+89%). Aggregate 1312 -> ~2600 tok/s on the
    4 decode chips. First token at 26 streams p50 114 -> 91 ms. Mixed 26: moderation 473 -> 276 ms.
  - Gate: image gate passes, 3 cold runs identical, and matches the control (65 tokens). Greedy text 4/4 identical
    to the control.
  - Batched same-prompt check (not a gate): control 1/13 and 1/26 identical to the 1-stream answer; wide 3/13 and
    2/26. The 26-row bucket now runs fp8 experts like the 13-row one.
- **Confirmed**: 26 rows 18.66 -> 9.88 ms (estimate 9.8), and 13 streams unchanged. This lifts the 13-stream
  verify estimate for speculative decoding: 26 rows ~9.9 ms instead of 18.65, which beats the 11.1 ms the
  spec section assumed. Flag on branch q3vl-moe32-wide, not merged. Logs and scripts in
  /tmp/trf/joblogs/q3vl-mw32*.

### 2026-12-21: where the 1-stream decode step goes (fresh -O2 profiles, customer config)

- Profiles: q3vl-trf-s1pf on -22, plugin vision 35528ff (cache 720f285), rank 0, 2 warm decode steps at 1 stream,
  -O2. Two configs: the customer's topk_topp sampler, and the greedy sampler. Analysis pod q3vl-s1an. Tables (local) are in
  /tmp/trf/joblogs/s1an_*.txt.
- Step: topk_topp 3.94 ms profiled (3.72 on the second step), 3.78 unprofiled. Greedy 3.43 profiled (3.28),
  3.43 unprofiled.
- Sampler split (topk_topp minus greedy, both on the second step). The step tail after the last expert layer is
  510 us against 161 us, so 349 us. That matches the unprofiled 0.35 ms. The 48 layers agree within profile noise.
  - The LM head runs 45 us longer: +20..+145 us against +18..+100. The Gumbel hash (sampling.py:129-133, 268 us
    of instructions) and the vocab-pad mask and ids (:370-371) run on Vector and GpSimd at the same time and slow
    the head's PSUM copy-out.
  - From the head's end to the all-gather: 209 us against 41, so +168 us. This is the tempered score (:377), the
    rest of the hash, and the shard top-256 pass (rotational_topk_utils.py, +197..+352 us).
  - After the all-gather: 147 us against 13, so +134 us. The pool top-256 over 4096 is ~87 us; the filter cumsum
    matmul, the second Gumbel draw and the pick are ~60 us.
  - The data is tiny (38 KB a rank), so the ceiling is a few us. All of it is instruction latency. This split
    went to the sampler work (fork branch q3vl-samp-tiled).
- One layer at 1 row (greedy, median of the middle 31 layers, cut at the all-reduces):
  - attention 26.5 us, its all-reduce 8.2, experts 20.2, their all-reduce 8.5;
  - 63.6 us a layer, 3.05 ms over 48 layers; plus a 10 us head and the 161 us tail.
- Ceilings, per layer:
  - Experts: 8 experts x 4.72 MB fp8 is 2.36 MB a rank, about 2 us at ~1.2 TB/s (4 us at the measured fp8 DMA
    rate), against 20.2. The kernel is a dependent chain: routing 2.6-7.3 us, weight DMA 6.9-11.4, gate/up
    9.4-13.3, down 14.1-15.9, store 16-17, then 3 us of collective trigger.
  - Attention: QKV and output weights 3 MB a rank plus ~0.6 MB of KV, about 3-4 us, against 26.5. Also a chain:
    - 6.0 us from the all-reduce's end to the norm;
    - norm 1.5, QKV 1.5, rope and KV write ~4;
    - QK, softmax and PV ~5.5, output projection 2;
    - 3 us from the store to the next all-reduce.
  - All-reduce: 96 a step at 8.2-8.5 us (16 KB). Estimated ceiling ~3 us each. Runtime methods, fp8 and TP32 were
    already refuted.
- Ranked by measured minus ceiling, per step, outside the sampler:
  1. Attention chain ~1.0 ms.
  2. Experts ~0.8 ms (a tuned latency chain).
  3. All-reduces ~0.5 ms (latency-bound, levers refuted).
  4. Bare semaphores 0.19 ms.
- The hand-offs around each all-reduce cost ~14 us a layer (0.67 ms a step). Into the MoE kernel, the next
  compute starts 2.0 us after the all-reduce ends: that kernel loads the all-reduce output and adds the residual
  itself (T1_RESID). Into attention it is 5.95 us, because the graph does the work between them: 1.95 us to land
  the all-reduce output, the T1_NOX row add (sglang_model.py:381), the residual add (hlo add), a GpSimd core
  barrier, then the kernel's own x load.
- Lever picked: make the attention kernel take the residual the way the MoE kernel does. About 3.2 us a layer,
  ~0.15 ms a step, an estimated +4% at 1 stream. Not in the ledger: ATTN_RESID (refuted at 13 rows) never ran
  under HEADSPLIT, whose path dropped the residual.
- A/B, one pod on -95 (q3vl-s1-hsr, fork branch q3vl-s1-hsresid 71f5e8c, fresh compile cache), customer config,
  plain chat at 1 stream, 4 requests a server. Servers in order: control, candidate, control, candidate.
  - QWEN3_VL_MOE_ATTN_HS_RESID=1: 268.2 / 268.5 tok/s against controls of 265.5 / 267.0, so +0.8%. The kill
    line was +3%.
  - Image gate PASS in every server. The answers are identical to the controls'.
  - First token 74-76 ms and moderation 127-131 ms, both unchanged.
  - **Refuted, not merged.** The ~3.2 us a layer the hand-off showed did not come back as step time. The likely
    cause: the kernel's own loads of x and the two rows sit on the same chain.
- QWEN3_VL_MOE_T1_AR=1 (the 1-token MoE kernel's in-kernel all-reduce, cd33276, first measurement): 246.7 tok/s,
  so -7.4%.
  - The gate's 3 cold runs are identical, but the greedy image answer differs from the controls' near its end
    ("eye-catching and fits the theme..." against "eye-catching, fun, and clearly shows...").
  - **Refuted.**
- The sampler (0.35 ms) is still the one piece larger than the 0.27 ms the 285 target needs. Outside it, no
  single hand-off or collective lever measured above 1%.

### 2026-12-21: where the 13-row decode step's extra 0.5 ms goes (topk_topp sampler, grammar graph, greedy)

- Profiles: q3vl-s13pf on -95, plugin vision bb02192 (fresh cache), rank 0, -O2. Two warm decode steps with all
  13 rows full (13 concurrent requests, 1200 tokens each, ignore_eos, context ~320). Four servers in one pod:
  - the customer config (topk_topp, device grammar on, early inputs);
  - topk_topp with grammar off;
  - greedy with grammar off;
  - greedy with grammar on.
  Tables are in /tmp/trf/joblogs/s13_*.txt.
- Step time, profiled (second step), in that order: 8.01, 7.99, 7.46 and 7.53 ms. Unprofiled at 13 streams (400
  tokens): 8.56, 8.51, 7.98 and 8.06 ms.
- The 48 layers are the same in all four (7.32-7.35 ms):
  - attention 57-58 us a layer, experts 65-66 us, two all-reduces of 14 us each.
- Only the tail after the last expert layer changes: 660, 649, 127 and 199 us.
- The customer tail is 533 us more than greedy without grammar:
  - The LM head ends at +165 us against +60. Greedy without grammar loads the head's weights during the last
    all-reduce. Under topk_topp, the Gumbel hash and the pad mask (sampling.py:129-151, :370-371) share Vector
    and GpSimd with the head's copy-out.
  - From the head's end to the all-gather: 291 us. This is the rest of the hash on 13 x 9.5k and the shard
    top-256 pass (rotational_topk_utils.py).
  - After the all-gather: 195 us. The pool top-256 over 4096 is ~100 us; the filter cumsum, the second draw and
    the pick (sampling.py:433-448) are ~95 us.
  - Ceiling: ~0.5 MB a rank, so ~50-80 us for the whole tail. All of the gap is instruction latency.
- Device grammar graph: the mask apply (sampling.py:79, 57 us of instructions) mostly hides.
  - Under topk_topp it adds 11 us to the tail (28 us to the step).
  - Under greedy it adds 72 us: the head loses its early start and runs +40..+135 us.
- No piece outside the sampler reaches the 0.2 ms line (the head's early start is worth ~35-75 us), so nothing
  was built. The 0.5 ms belongs to the sampler work (fork branch q3vl-samp-tiled).
### 2026-12-21: the topk_topp sampler tail at 1 stream

The customer config with topk_topp ran 264.3 tok/s at 1 stream against 291.8 with the greedy sampler (q3vl-trf-s1sw),
about 0.36 ms a step; the 285 target needs 3.51 ms. The traffic bench sends temperature 0, yet the topk_topp program
still runs the whole draw.

Where the time goes, from the 1-row profile (q3vl-samp-ana1, old -O1 tar):
- The per-token work in sampling.py is ~0.14 ms of wall: the vocab-pad mask, the Gumbel hash and the tempered scores,
  run along one partition row of the 9496-token shard.
- The two top-256 kernel calls are ~0.17 ms: the shard's, and the merge over 16 x 256 candidates. Their tie order
  fixes the kept set, so they stayed unchanged.
- The all-gather (517 floats a row) is ~9 us.
- The ceiling is a few us: the data is 38 KB a rank.

Three flags, each on fork branch q3vl-samp-tiled, tested in one pod against same-pod controls on the customer config
(topk_topp, device grammar, early inputs, -O2, 32k ladder, TOOL_NAME_EARLY):
- SGLANG_NEURON_SAMPLER_TILED=1 (18905a9): the shard stage folded to [rows, 128, 75].
  - Node 95, 3 pairs at 1 stream: 273.6 / 274.0 / 273.8 against 267.3 / 267.4 / 267.4 tok/s, +2.4%.
  - 6 / 13 streams 137.4 / 99.0 against 140.9 / 101.4.
  - Profile (q3vl-samp-p2): sampling.py wall 0.077 ms; the top-k passes unchanged at 0.18 ms.
  - Gates identical. **Refuted**, under the +3% line.
- SGLANG_NEURON_SAMPLER_STATIC_PAD=1 with TILED (350716e): drop the pad mask, which never fires (151936 = 16 x 9496).
  - 1 stream 264.4 / 264.1.
  - 6 / 13 streams 88.1 / 71.4, about 30% slower; tool calls 70.7 / 57.6 against 102.8 / 73.5.
  - Same tokens. **Refuted.**
- SGLANG_NEURON_SAMPLER_GREEDY_TAIL=1 (19078e5; merged to vision 7cb793d, default off). A decode step whose rows are
  all temperature 0 runs a second program per shape whose tail is the greedy sampler.
  - Same tokens: greedy_sharded_logits is the rule topk_topp applies to temperature-0 rows.
  - The program is marked by the temperatures' shape, [rows, 1]. The compiled graph keeps only tensor guards, so the
    first build, which dropped the sampling inputs instead, ran sampled steps on the greedy program: seeded sampled
    answers came out greedy.
  - Batch buckets up to 7 rows only: a 13-row greedy-tail program failed warm-up with NRT 1004, as other extra
    programs next to the 13-row graph have.
  - q3vl-samp-a3, node 59, 3 pairs:

| | 1 stream (tok/s) | moderation (ms) | 6 streams | 13 streams |
|---|---|---|---|---|
| control | 267.2 / 267.2 / 266.7 | 126-127 | 141.6 | 101.5 |
| greedy tail | 293.5 / 276.4 / 287.4 | 117-118 | 149.2 | 101.5 |

  - +7.0% on the mean at 1 stream. The three flag-on servers differ by 6% from start to start (each run is tight:
    p10 within 1-7 tok/s of p50); the controls differ by 0.2%.
  - Half the streams greedy and half sampled (T 0.7, top_p 0.8, top_k 20), 6 / 13 streams: 141.4-141.5 / 101.3 for
    both kinds, against 141.4 / 101.4. No fence cost shows.
  - Forced tool calls at 1 stream, greedy: 190.8 against 177.9 (3 samples). Sampled tool calls unchanged.
  - Warm-up from cache 892 against 508 s (39 decode shapes against 21).
  - Gates:
    - Image gate: 3 cold runs identical, and the same answer as the control.
    - Seeded answers (top_k 20 / top_p 0.8, T 1.0, top_p 0.95, min_p 0.05): 12/12 identical to the control in all three
      runs. Seeded strict tool calls truncated at 160 tokens in both, so they test nothing.
    - Constrained answers: 13/13 identical to the control. Both are 12/13 against the host-sampler dump
      (grammar_ghost): forced tool call 0 gives 355 tokens against 17 on the current head.
  - **Win**, opt-in. In the job yaml commented (qwen3-vl vision f473e50). It does nothing for sampled requests.
- Gumbel hash off the LM head's path (sampled rows): closed by estimate. In the tiled profile the whole sampling.py wall
  is 0.077 ms, so at most ~2% at 1 stream. The two top-256 passes own the sampled tail.

### 2026-12-21: speculative decoding, the whole verify step in serving: clears at 1, 6 and 13 streams by estimate

- What ran: the Qwen3-VL decode graph with S tokens a request (QWEN3_VL_SPEC_VERIFY_ROWS=S, opt-in, default 1 = off;
  fork branch q3vl-spec-verify 3612985, then 4cca4db = that commit merged with vision bdf8fdb). Each request's token
  is repeated S times at positions p..p+S-1 as stand-in drafts, causal among them; the server returns row 0's token,
  so the run is a plain chat run whose step costs a verify step. Customer config (topk_topp, device grammar),
  1200-token prompts, 400 out, step time from the decode server's 40-step windows. Pods q3vl-spec-vfy (-72, plugin
  bb02192 against 3612985) and q3vl-spec-w72 / q3vl-spec-w59 (-72 / -59, bdf8fdb against 4cca4db, QWEN3_VL_LOWC_WIDE=1
  on every server). Logs in /tmp/trf/joblogs/q3vl-spec-vfy-* and q3vl-spec-w72-* / q3vl-spec-w59-*.
- Verify step, measured, against plain decode on the same pod:
  - 1 stream x 3 rows: 5.00 ms against 3.74.
  - 6 streams x 2 rows: 7.04 / 7.05 ms against 6.29 / 6.30 (estimate was 7.32; kill line 8.06 passes).
  - 6 streams x 3 rows (18 rows, wide expert kernel): 8.11 / 8.12 ms.
  - 13 streams x 2 rows (26 rows, wide): 8.93 / 8.94 ms against 8.05 / 8.04 (plain 13 rows, wide on, unchanged).
  - 13 streams x 3 rows (39 rows, wide): 10.53 / 10.54 ms (estimate was 12.0).
- Output gates (greedy ids, ignore_eos, 400 tokens):
  - Verify against plain: 0/12 identical at 6 streams, 0/4 at 1 stream.
  - But plain against plain differs too: 1 row against 6 rows 0/4, and two fresh 6-stream controls 0/12 (concurrent
    runs are not reproducible run to run). A second pass on the same server differs from the first (prefix cache).
  - Fresh server, first pass, 1 stream: plain 4/4 identical to plain, verify mode 4/4 identical to verify mode.
  - So identity across row counts is not a usable gate even without speculation. The gate for the worker: speculative
    greedy equal to verify-mode greedy (same S) at 1 stream on a fresh server (or the cache flushed).
- Estimate per stream with the measured steps, the TP16 draft head (0.18 / 0.22 / 0.28 ms a draft step at 1 / 6 / 13
  rows) and the topk_topp acceptance (tool calls, chat in parentheses):
  - 1 stream, k = 2: 5.00 + 0.36 = 5.36 ms: **347 (328) tok/s** against 266.
  - 6 streams, k = 1: 7.04 + 0.22 = 7.26 ms: **216 (208)**, +36% (+31%) over 159. k = 2: 8.11 + 0.44 = 8.55 ms:
    218 (206), the same.
  - 13 streams, k = 1: 8.93 + 0.28 = 9.21 ms: **170 (164)**, +37% (+32%) over 124. k = 2: 10.53 + 0.57 = 11.10 ms:
    168 (159).
  - All three clear the kill line (+15% at 6 and 13, 285 at 1 stream). The wide expert kernel turned 13 streams from
    -35% into +37%.
- Not yet measured: the worker itself (draft launch, accept, KV bookkeeping on the host each step) and the grammar
  masks on the draft rows. The host side of a plain step already overlaps the device (~2.1 ms launch at 13 rows);
  a worker that adds more than ~1 ms of exposed host time a step loses the 13-stream margin.
- Next, in order: the EAGLE-3 worker behind the plugin's speculative seam (k = 1 at 6 and 13 streams, k = 2 at
  1 stream), with the gate above; then grammar masks for the draft rows.

### 1-row expert kernel split and fixes: closed (2026-12-21)

The 1-row decode experts (moe_lowc_t1 with the customer settings: fp8 experts, OUT_BF16, NOX, RESID with the two
attention rows) were split on one LNC2 rank, 8 layers chained in one graph, each layer's output feeding the next.
Device profile, plugin vision bdf8fdb, node -72. One layer takes 16.7-17.0 us here (20.2 us in serving, which adds
the all-reduce edges). Times are from the layer's x load:

- Inputs land at 0.9 us (DMA latency). Residual adds and norm: 2.0 us, a chain of small ops.
- Router: 1.5 us, 16 accumulating matmuls of 128 columns at ~94 ns each. Top-8: 0.7 us.
- Expert ids to the first gate/up matmul: 2.4 us. That is the register loads (0.3-0.5 us each, one after another
  on each queue), the DMA issue, and the first slot's 196 KB landing.
- Gate/up: 3.4 us. Activation and transpose: 1.0 us. Down: 1.6 us, which is 8192 moving columns over 4 PE column
  tiles, at their column rate. Cast and store: 1.0 us. Store to the next layer: 1.9 us.
- Weight bytes: 1.18 MB a core. They land between 6.5 and 10.5 us, at ~300 GB/s on average and ~460 GB/s at peak,
  spread over 16 DMA engines in 1.5 KB packets. At ~600 GB/s a core the ceiling is ~2 us.
- The silu table load (1.3 us on Scalar) sits inside the Scalar queue's weight-DMA issue. Moving every DMA to Sync
  does not change the layer, so that load is not on the critical path.

Tried in the microbench (fork branch q3vl-e1-gut, unmerged). Every run was bit-identical to the control (same
sha256 over 8 layers). Layer period against the control's 16.7-16.9 us:

- Gate/up slots side by side in fewer PE tiles (QWEN3_VL_LOWC_T1_GUT, b34a9aa), so fewer and wider matmuls:
  2 tiles 17.99 us, 1 tile 20.47 us. Refuted.
- Affinity matmuls moved after gate/up in PE order (QWEN3_VL_LOWC_T1_AFFLATE): 16.80 us. Refuted.
- Timing probes with wrong output: a 1-column stationary and 96 contraction rows. Gate/up stays at ~3.3 us. So it
  is not bound by matmul count, width, stationary width or K. It is bound by weight arrival plus the column rate in
  each tile.
- Weight DMA queue maps on fp8: Q=s 16.91 us; Q=s with QD=a 16.96 and 17.62; SPLIT=0 17.05. Adding the GpSimd
  queue is slower: Q=sap 17.03, Q=sp with QD=a 17.88, Q=ps with QD=a 18.93.

**Closed.** No part of at least 3 us a layer can be moved without changing numerics. The ~0.8 ms a step over the
ceiling is spread over serial fixed costs: DMA latency, register loads and chains of small ops. The router tile
split (R4) gave no end-to-end gain before. No end-to-end A/B was run, because nothing passed the microbench.

### 2026-12-21: where the moderation call's 126 ms goes on the normal server (q3vl-mod-a)

- Question: split the moderation call (533 prompt tokens after the chat template, 20 out, streamed, temperature 0)
  into measured parts that add up, and find a non-sampler part worth at least 5 ms against the 115 ms target.
  The sampler tail is covered by its own section (SGLANG_NEURON_SAMPLER_GREEDY_TAIL, 127 -> 118 ms).
- Layout: one 4-device pod on -22 (node shared with another user's 8-device job), normal server, customer config,
  plugin 0661b6a (cache /cache/sglang/0661b6a). Each call is tagged for QWEN3_VL_TFT_TRACE (HTTP process and TP0
  scheduler rows) and SGLANG_NEURON_HOST_TRACE on TP0; the client stamps every SSE chunk. 14 calls one after
  another, medians. Traced 126.1 ms, untraced in the same server 126.3 ms: the traces cost nothing.
  Scripts in /tmp/trf/joblogs/q3vl-mod-scripts (mod_trace.py, mod_split.py), logs in q3vl-mod-logs and
  q3vl-mod-split-*.txt.
- Split, ms (parts add up to 125.9 of the client's 126.0):
  - Client and HTTP to the chat handler: 0.9. Chat template with its tokenization: 1.5. Tokenizer manager: 0.4.
    To the scheduler: 0.7.
  - Scheduler receive and batch pick (prepare_for_extend ~0.7): 0.9. No wait: the device is idle.
  - Prefill launch: 3.9 (ForwardBatch and the plugin's input build 1.4; the graph call 2.3, of which the
    program-switch fence 0.5).
  - Prefill on the device, 1024 graph, with the token read: 42.9 (40.7 in the older system trace).
  - First decode launch after the prefill (token read, inputs, fence 0.3, submit): 1.0-1.5. The first token
    reaches the client at 54.4, while that decode runs.
  - 19 decode steps: 73.4 from the first decode's start to the last token, 3.76 ms a step at the client; the first
    step carries ~0.4 ms more.
  - Last token to the end of the stream (finish, usage, [DONE]): 0.2.
- Ceilings (inputs in the Prefill and Decode sections above): prefill ~4-5 ms (3.8 GB of weights a rank at
  ~1.2 TB/s, ~3 TFLOP over 16 ranks); decode ~0.3 ms a step (6 GB of active weights over 4 x 4.9 TB/s), 5.7 ms for
  19; host path ~2-3 ms in all.
- Ranked by measured minus ceiling:
  - Decode, ~68 ms over: the sampler is ~6.8 (0.36 a step, the greedy tail's work). The rest is the per-layer fixed
    cost of attention, experts and all-reduces, already closed below 3 us a layer. The remaining lever is speculative
    decoding (its own sections).
  - Prefill device, ~38 ms over: every lever listed in the Prefill section is refuted or closed (fp8 experts,
    direct submit, SP off, row chunks, collective splits, balance). Padded rows are already masked from the expert
    blocks (padding_mask). A 512-token bucket would save ~2-3 ms, but 533 tokens do not fit it, and 640 is not a KV
    segment tile.
  - Host path, ~6-7 ms over in total, spread over about 8 pieces. None is over 1.7 ms: the graph call (1.7, prefill
    direct submit already refuted), the two program-switch fences (0.8), prepare_for_extend (0.7), the chat template
    (1.5, encode alone 0.74), the input builds (0.9), the first decode's submit (0.7), receive (0.4).
- Bound test of the HTTP layer: the same prompt's ids sent to /generate (no OpenAI layer, template or tokenizer)
  against /v1/chat/completions, alternating, 3 runs of 14 each. Chat 128.8 / 128.5 / 129.1 against generate
  128.9 / 131.0 / 129.8 ms (node busier than in the first run). **No gain**: the HTTP-process share cannot pay.
- **Closed, nothing built.** No non-sampler part of the 126 ms passes the 5 ms line at the smallest scale. With
  the greedy tail (118 ms), ~3 ms more to the 115 target can come only from several host pieces together (fences,
  prepare_for_extend, input builds, about 1 ms each), or from speculative decoding at 1 stream (19 steps at ~5.1 ms
  for ~2.9 tokens each would be ~35 ms instead of 71, an estimate).

### 2026-12-21: draft shape for speculative decoding by traffic kind: chain of 2 at 1 stream, chain of 1 at 13; trees and prompt lookup do not pay

- Question: how many drafts, and which tree shape, should the EAGLE-3 worker (fork branch q3vl-spec-eagle3) run at
  1, 6 and 13 streams on each traffic kind?
- Method (fork branch q3vl-acc-shapes 42b838f, tools/spec/shape_eval.py and shape_cost.py):
  - Target on CPU in bf16, AngelSlim EAGLE-3 head, teacher-forced on greedy outputs, as spec_accept.py.
  - For every verify start, the draft walks the true next 5 tokens. At each depth it records the true token's rank
    in its ranking. That scores any chain or tree offline (only nodes on the true path can be accepted).
  - Samples:
    - Chat and unconstrained tool calls: the 12 + 12 device samples of the earlier acceptance run.
    - Forced tool calls (5 non-strict + 5 strict, 400 out): generated on CPU under the served structural tag
      (`<tool_call>\n{"name":"submit_report", "arguments":` + JSON + `}\n</tool_call>`), replayed through
      xgrammar per position.
    - Text plus image (11 samples): COCO, ChartQA and TextVQA JPEGs at 512 px, plus a 700-token report, 216-400
      out.
    - Moderation (20 samples): a JSON classifier prompt over ~420 tokens of a report, 489 in, 20 out.
  - Greedy only. The earlier sampled run (topk_topp) matched greedy within 0.03.
  - Pod q3vl-acc-cpu (CPU only, -59). Logs in /tmp/trf/joblogs/q3vl-acc-logs.
  - Check: chains 1 / 2 / 3 on the device tool samples give 1.556 / 1.837 / 1.960, against 1.55 / 1.83 / 1.95
    from the earlier run.
- Tokens a verify step, chains 1 / 2 / 3 / 4:
  - chat 1.53 / 1.79 / 1.90 / 1.96;
  - image 1.61 / 1.93 / 2.09 / 2.17;
  - moderation 1.65 / 2.09 / 2.18 / 2.25;
  - forced tool calls 1.58 / 1.87 / 2.01 / 2.08, or 1.59 / 1.89 / 2.03 / 2.11 with the grammar mask applied to the
    draft.
- The draft is not ranked first often enough for side branches to pay:
  - First draft token ranked first 57.8%, second 11.3%, third 4.6%.
  - Branches at the first position only: 2 branches 1.64-1.74, 3 branches 1.69-1.79. That is under the chain of 2
    (1.79-2.09) at the same rows.
  - Best trees by node budget, picked from the pooled rank paths: up to 3 nodes the best tree is the chain. At 4
    nodes it is the chain of 3 plus a second choice at the first position: chat 2.03, image 2.23, tool calls 2.16
    masked.
- By output position:
  - Flat over the output for chat, image and tool calls. Chain of 3: 1.86-2.20 at 0-15, 1.85-2.11 later.
  - Two exceptions:
    - The forced call's opening, with the mask: chain of 2 2.43, chain of 4 3.60 at positions 0-15.
    - Moderation's JSON head: 2.27 at 0-15, 1.27 after.
- Grammar:
  - A draft the grammar forbids cannot match the true token, so raw drafts are already scored as rejected.
  - Masking the draft's logits gains +0.01 to +0.03 tokens a step, all in the call's opening.
  - Only 1 position per call is fully forced: the opening string can be tokenized in several ways.
- Prompt lookup (no model; longest suffix of 4 down to 2 tokens; the latest earlier match in prompt plus output):
  - Alone, 1 draft: chat 1.14, image 1.06, tool calls 1.15, moderation 1.21. With 1-token suffixes: 1.11-1.28.
  - Matches 25-47% of the time. The arguments paraphrase the report rather than copy it.
  - Alone it is at or under plain decode: 1 stream 229-262 vs 267; 13 streams 118-135 vs 124.
  - Fallback (use the lookup when the EAGLE top-1 probability is under 0.2-0.6): within ±0.02 tokens a step.
  - One more lookup branch beside the EAGLE chain: +0.02-0.05 tokens a step for one more row, a loss at every
    load.
- tok/s a stream, device-bound: tokens a step / (verify step + draft forwards).
  - Measured verify steps (QWEN3_VL_LOWC_WIDE=1): 1x3 5.00 ms, 6x2 7.04, 6x3 8.11, 13x2 8.93, 13x3 10.53; plain
    3.74 / 6.29 / 8.05.
  - Draft forward 0.18 / 0.22 / 0.28 ms at 1 / 6 / 13 rows (measured).
  - Estimates, marked *:
    - Other row counts on one stream: the plain-decode row sweep + 0.05 ms (1x2 4.61, 1x4 5.39, 1x5 5.88).
    - Above 16 rows: the wide kernel's microbench, 26 and 32 rows flat and +0.71 ms a step for each further group
      of 16 rows, plus 0.065 ms a row (fit from 13x2 to 13x3): 6x4 8.50, 6x5 8.89, 13x4 12.09, 13x5 13.65.
    - Draft forwards at other row counts are linear.
  - Results, 1 / 6 / 13 streams, against plain 267 / 159 / 124:

  | kind | chain 1 | chain 2 | chain 3 | 4-node tree |
  |---|---|---|---|---|
  | chat | 319* / 211 / 166 | 333 / 209 / 161 | 320* / 207* / 147* | 316* / 212* / 140* |
  | image | 336* / 221 / 175 | 359 / 225 / 174 | 353* / 229* / 162* | 347* / 233* / 154* |
  | moderation | 345* / 228 / 179 | 390 / 244 / 188 | 368* / 238* / 169* | 342* / 230* / 152* |
  | forced tool calls, masked draft | 331* / 218 / 172 | 353 / 221 / 171 | 342* / 222* / 157* | 337* / 226* / 149* |

- **Best shape by load (same on every kind):**
  - 1 stream: the chain of 2 (3 rows), 333-390 tok/s from measured costs. That clears 285.
  - 6 streams: the chain of 1 or 2 (measured, within 1-2% of each other). The chain of 2 is ahead on image and
    moderation (+2% / +7%), within 1% on tool calls. The 4-node tree is +1-3% on estimated costs only, inside
    the estimate's error, and not worth building first.
  - 13 streams: the chain of 1 (2 rows), 166-179. The chain of 2 is -1..-3% on chat and tool calls and +5% on
    moderation.
  - So the worker needs chains of 1 and 2 picked by batch size: 2 up to about 6 streams, 1 above. Mask the draft
    with the grammar on forced calls (+1%). No trees, and no prompt-lookup draft or fallback.
- Moderation at 1 stream (estimate): 19 decode steps of 3.74 ms (71 ms) become ~9.1 verify steps of 5.36 ms
  (~49 ms), about -22 ms end to end (normal server 126 -> ~104 ms, under the 115 target).
- Side finding: non-strict forced calls under this grammar cannot start the arguments with a space (the model's
  preferred ` {"`). In 1 of 12 CPU runs, greedy produced the string `":{"` as the arguments (18 tokens). The
  device gate dump has 2 of 4 forced calls with `{}` arguments (17 tokens). Strict calls are not affected.
- Not covered: the worker's host time a step, and the host cost of the grammar for k + 1 positions (today's
  forced calls run 166 / 110 / 93 tok/s against 267 / 159 / 124 for chat, from host grammar time).

### 2026-12-21: 1-row attention chain shortened (QWEN3_VL_MOE_ATTN_HS_FAST): bit-identical, refuted end to end

Where the 1-row headsplit attention layer goes. Sources: the serving profile (s1an tables) and a bench profile (the
headsplit attention slope bench, 4 layers, one device on -22). The bench times a layer at 18.7 us (slope from 1 to 8
layers). Its profile shows ~27 us a layer, so the profiler inflates this chain. After the input norm, the critical
path is a chain of small dependent instructions, each ~0.2-0.3 us with its semaphore hop:
- input RMSNorm 1.7 us, QKV projection and casts 2.1 (weights already in SBUF);
- q/k norm and RoPE 3.3 us from the QKV casts to Q (~14 Vector/Scalar steps a head group);
- QK 0.6 us (prior K gathered and transposed off the path in serving);
- softmax max 1.4 us: [128, 1] -> transpose -> reduce -> clamp -> transpose-broadcast -> copy;
- exp, sum and PV 1.5 us;
- 1/sum to all partitions 1.2 us: Vector transpose and four stream shuffles, after PV has ended;
- output projection 1.5 us, then four [1, 512] PSUM evictions two after two on Scalar and Vector, 1.2 us;
- store and all-reduce trigger ~2 us.
The ceiling is ~4 us: 1.5 MB QKV, 0.5 MB W_out and ~0.7 MB K/V a core. The 5.8 us before the norm is the
previous residual add, which the HS_RESID branch covers.

The lever: QWEN3_VL_MOE_ATTN_HS_FAST=1, fork branch q3vl-a1-hsfast 5cadf34
(sglang_neuron/ops/attention/attn_hs_fast.py). It shortens four of these chains and keeps nkilib's roundings:
- q/k norm and RoPE for Q and K together, with the rotate-half partner from half transposes and the gamma/RoPE
  tables built off the path (7 dependent steps instead of ~14);
- the max as clamp, one transpose of the free-dim broadcast, and one reduce;
- 1/sum as one tensor-engine transpose and one copy;
- the output projection as 16 column tiles over four PSUM bands, with two evictions at once and four strided row
  stores.

Microbench (1 row, 1400-token context, 2048 graph, 21 x 50 calls), all variants byte-equal to the control at 1, 4
and 8 layers:
- control 18.45 / 18.71 us a layer;
- all four parts 19.14;
- q/k norm and RoPE alone 18.61; max alone 18.77; 1/sum alone 18.88; output projection alone 19.13.
In the bench profile the chains did shrink: Q ready 0.7 us earlier, output stored ~2 us earlier, layer ~25 against
~27 us. The timed layer did not move.

End to end at 1 stream (qwen3-vl bench scripts on fork branch q3vl-a1-bench, in-pod runner), customer config (topk_topp, device grammar, -O2, 32k ladder), one pod (q3vl-a1-dev on -22)
with servers in turn, 4 x 400-token chat requests each:
- controls 267.3 / 267.3 / 264.9 tok/s, in turn with the candidate;
- HS_FAST 263.8 / 262.1 tok/s (a third candidate run was stopped to free the devices).
Gate: 3 cold runs identical, and the same answers as the control.

**Refuted.** The movable parts are real in the profile, but neither the bench nor serving gets faster; serving is
1-2% slower. Without the profiler, the 1-row layer is not bound by these chains. The likely bound is DMA latency
(QKV/W_out weights, the K/V gathers and the output store), with the engine chains hidden under it. Every
attention-internal chain at 1 row is now closed under the 3 us line. What is left at 1 row is the
residual/all-reduce boundary (HS_RESID) and the sampler.

### 2026-12-21: image first token on split serving: split, a batched vision tower, closed

- Question: on split serving (4 prefill + 4 decode chips, customer config, plugin vision 9a00915), where does an image
  request's first token go, and can 13 image requests sent at once get 10 ms or more off it?
- Layout: two 4-device pods on -95 (prefill q3vl-img-p, decode q3vl-img-d), the plugin balancer with
  `--prefill-first-token`, cb-run scripts. Each image request (512x295 JPEG, 1160 tokens in, 400 out) has a `tft`
  rid; QWEN3_VL_TFT_TRACE marks it on the prefill server (two new marks around the image's prefetched decode and the
  early tower call, fork branch q3vl-img-trace 905c5a7, trace only) and the client's send and first token join them.
- One request at 1 stream, median of 12, ms from the client's send (parts add up to the client's 91.5):
  - client to the prefill's handler, through the balancer: 2.7 (ceiling ~1);
  - chat template: 3.1, with the JPEG decode (0.6) beside it in the prefetch pool (ceiling ~1);
  - tokenize and the image processor (resize to 512x288, uint8 patches, hash): 5.2 (ceiling ~1);
  - to the scheduler: 5.0, against 0.75 for a text request (ceiling ~0.5);
  - scheduler intake to the prefill launch (the bootstrap with the decode): 3.7, as text;
  - prefill launch to result: 68.8. Inside it, the vision tower is 10.2-11.8 ms with a device sync (QWEN3_VL_VISION_TIMING;
    ~4 ms of it is the host call, with a ~2 ms rank meeting at the program switch). Its ceiling is ~2 ms: each rank
    reads the tower's 1.07 GB of weights under SP (~0.9 ms) and does 27 small KV all-gathers (~1 ms). The rest is
    the 2048-token prefill, ~55 ms on the device (ceiling ~5, see Prefill);
  - result to the client: 1.9 (ceiling ~0.5).
  - The KV transfer (30 MB a rank at 7.2 GB/s, ~4 ms) and the first decode step come after the first token, since the
    prefill streams it, so they cost 0 ms of it.
- 13 streams sent at once, 3 requests each (the vision bench), first token median of the 39: 103-112 ms (controls).
  That median is set by each stream's second and third requests, which arrive spread out (97-106 ms, two runs). They
  have the same parts as 1 stream, plus ~4.5 ms of scheduler wait and a median 7.5 ms on the device behind another
  request's prefill. The real burst, each stream's first request, gets its first token from 113-146 ms (first) to
  819-860 ms (last), mean 490-531, prefill after prefill:
  - each request holds the prefill device ~54 ms (2048 graph) plus its tower;
  - the scheduler runs the waiting requests' tower calls one at a time, ~8 ms of host each, because the program-switch
    fence waits for the device; requests that reached the tokenizer by 60 ms reach the scheduler at ~130 ms.
  - A cold server's first burst also spends ~650 ms in the tokenizer (its first image processing). The bench's warm-up
    request takes it.
- Ranked by measured minus ceiling: the burst's wait behind other prefills (the device is busy; only fewer device ms a
  request moves it); the 2048 prefill (~50, kernel level, closed in earlier sections); the tower on the path (~8);
  the image features to the scheduler (~4.5); the image processor (~4); the second and third requests' collisions
  (~9-12, which follow the service time).
- Tested, batching the vision tower across concurrent requests: QWEN3_VL_VISION_BATCH=4,13 (opt-in, default off), fork
  branch q3vl-img-vbatch b1255b1. It adds a 4- and a 13-image tower graph, built the SP way (each rank holds its rows
  of every image, attention stays within each image). New images taken in together run in one call, and on the
  prefill server the queue's images run right before the batch is built. A/B in one pod, in turn: candidate, control,
  candidate, control (the control is the same commit, flag off):
  - bench median at 13 streams: 111 / 111 / 105 and 109 / 113 / 112 ms against 105 / 103 / 108 and 112 / 111 / 105.
    No gain (+3 ms, inside the 9 ms control spread).
  - the burst (traced, two runs each pass): mean 465-484 against 490-531 ms, last 791-808 against 819-860 ms. That is
    40 ms better on average and ~50 ms better for the last request. The tower calls fall from 13 to 2-3 (e.g. 1, 2,
    then 10 images).
  - 1 stream: image 93 / 93 against 93 / 93 ms; chat first token 81 / 81 against 80 / 83 ms, 265 tok/s on both;
    moderation 139-141 ms on both.
  - Rows: the warm-up check (random images, batched against the one-image graph) finds 94% of the values different.
    The max difference is 0.97 on values up to 8.6 in the merged features and up to 0.22 in the deepstack features.
    The 4- and 13-image graphs agree with each other. So the batched rows are not byte-equal to today's, which fails
    the identical-answer gate under load. Unlike text, the image gates ran no batched calls, since gate requests come
    one at a time.
  - **Refuted.** No gain on the 13-stream first token (kill line: 10 ms and over the control noise), and the rows
    differ. It helps only the burst's tail. Not merged.
- Also refuted or closed:
  - uint8 features inline in the request (QWEN3_VL_PIXELS_U8_INLINE=1, already in the plugin): to the scheduler
    5.05 -> 4.4 ms, but intake to launch 3.7 -> 7.2. 1 stream 94.7 against 91.5 ms. Refuted.
  - the tower over 4-rank groups (QWEN3_VL_VISION_TP=4 with SP): 10.6-11.2 ms in serving against 10.2-11.8. No gain.
  - overlapping request N+1's tower with request N's prefill: closed. Both run on the same 16 cores, one program at a
    time, and the tower is already queued while the previous prefill runs.
  - a chunked or batched prefill of several image requests: closed by estimate. The plugin admits one request per
    prefill forward (general_plugin._one_request_per_prefill), and a 1160-token prompt pads to the 2048 graph. Packing
    two or three prompts into 2048 or 4096 tokens would serve the burst ~1.8x faster (last request ~850 -> ~480 ms),
    but the median would not move. It needs a multi-sequence prefill graph: per-sequence causal masks over the KV
    segments, two images in a chunk, M-RoPE per request, one LM-head row each, two page sets and transfers.
  - JPEG decode off the scheduler thread: closed. It already runs in the tokenizer's prefetch pool (0.6 ms, beside the
    chat template), not on the scheduler.
- What is left for the 13-stream image median: the unqueued path (~91 ms) plus collisions. Taking 10 ms off needs the
  tower and the host image path together (~17 ms over their ceilings, split ~8 / 4.5 / 4), or the prefill kernel.
- Logs in /tmp/trf/joblogs/q3vl-img-*: q3vl-img-logs (servers and A/B passes), q3vl-img-run_* (traced runs and
  joins), q3vl-img-burst-summary.txt, q3vl-img-scripts.

### 2026-12-21: mixed customer traffic replay, one replica, split serving against the normal server

- What it measures: what a customer request sees under the customer's own mix instead of one kind at a fixed
  stream count. Poisson arrivals, mix 40% chat, 20% chat with the 512x295 JPEG (a fresh image each request), 20%
  forced tool calls, 20% moderation; ~1.2k in and 400 out (tool calls end at the grammar, 309-360 tokens), moderation
  ~530 in and 20 out; streaming chat completions, qwen tool-call parser, 32k context. In flight is capped at 13: an
  arrival that finds 13 waits for a slot (counted below); first token is timed from the send, after that wait.
  Rate 1.955 requests/s, set by a 90 s calibration on the normal server so it holds ~6 in flight (5.6 sampled),
  then the same rate and the same arrival sequence on all four 10-minute runs (~1175 requests each, 0 errors).
  Sampled: temperature 0.7, top_p 0.8, top_k 20; greedy: temperature 0.
- Setups: split serving, prefill and decode servers of 4 chips each on node -9 (8 chips), the plugin balancer with
  `--prefill-first-token`, the merged flags on: prefill first token, grammar row split on the decode,
  QWEN3_VL_LOWC_WIDE=1 and SGLANG_NEURON_SAMPLER_GREEDY_TAIL=1 on both. Normal: one 4-chip server on node -72 with
  the customer config only (no greedy tail). Plugin 8385125 (code as of 7cb793d), qwen3-vl f473e50. Image gate on
  both: 3 cold runs identical, the same answer on both.
- Driver: /tmp/trf/joblogs/q3vl-mix-scripts/mix_replay.py (not in the repo). Cells are p50 / p90 / p99; for tok/s
  the p90 and p99 are the rates 90% and 99% of requests reach (the slow side).

Split serving (8 chips), sampled, 5.0 in flight on average, 10 arrivals waited for a slot:

| kind | first token ms | decode tok/s | end to end ms |
|---|---|---|---|
| chat | 84 / 104 / 146 | 120 / 98 / 94 | 3403 / 4142 / 4365 |
| chat + image | 95 / 101 / 158 | 121 / 98 / 94 | 3422 / 4209 / 4433 |
| forced tool call | 94 / 100 / 160 | 106 / 95 / 89 | 3176 / 4044 / 4430 |
| moderation | 67 / 73 / 134 | - | 259 / 289 / 326 |

Split serving, greedy, 5.4 in flight, 39 waited:

| kind | first token ms | decode tok/s | end to end ms |
|---|---|---|---|
| chat | 85 / 115 / 182 | 116 / 94 / 51 | 3533 / 4323 / 7925 |
| chat + image | 96 / 118 / 172 | 120 / 94 / 52 | 3454 / 4353 / 7889 |
| forced tool call | 95 / 110 / 185 | 107 / 94 / 55 | 3343 / 4195 / 6764 |
| moderation | 67 / 93 / 182 | - | 261 / 306 / 812 |

Normal server (4 chips), sampled, 5.6 in flight, 34 waited:

| kind | first token ms | decode tok/s | end to end ms |
|---|---|---|---|
| chat | 80 / 110 / 143 | 103 / 82 / 76 | 3971 / 4963 / 5368 |
| chat + image | 91 / 116 / 157 | 101 / 80 / 76 | 4088 / 5093 / 5399 |
| forced tool call | 92 / 104 / 148 | 94 / 78 / 64 | 3232 / 4710 / 5228 |
| moderation | 63 / 83 / 149 | - | 264 / 379 / 450 |

Normal server, greedy, 6.4 in flight, 67 waited:

| kind | first token ms | decode tok/s | end to end ms |
|---|---|---|---|
| chat | 81 / 118 / 153 | 93 / 79 / 67 | 4373 / 5160 / 6103 |
| chat + image | 91 / 111 / 157 | 94 / 78 / 67 | 4343 / 5211 / 6087 |
| forced tool call | 93 / 108 / 157 | 90 / 76 / 67 | 3969 / 4904 / 5806 |
| moderation | 63 / 81 / 131 | - | 267 / 387 / 450 |

- Against the targets, both setups, both samplings: first token 50-100 ms is met at p50 for every kind (63-96 ms)
  and missed at p90 for chat, images and tool calls (100-118 ms; split sampled closest at 100-104), met at p90 for
  moderation (73-93); 71-90% of chat, image and tool requests land under 100 ms. 285 tok/s is met by no request:
  at ~6 in flight the mix decodes at 90-121 tok/s at p50, about the closed loop's 13-stream rate (104 normal, 124
  split) rather than its 6-stream rate (142, 158). Likely why: with 20% tool calls most batches hold a grammar row,
  which stops the step from overlapping the next, and on the normal server prefills arrive between steps.
  Moderation ~115 ms is met by no call: 259-267 ms at p50 on both, the closed-loop "beside 5 chat streams" case
  (180-197 ms) plus the mix's prefills and tool-call steps.
- Split against normal at the same arrivals: decode +17% (sampled 120 vs 103) and +24% (greedy 116 vs 93) at p50,
  +20% at p90; end to end -14% (chat 3.40 vs 3.97 s sampled); moderation p90 289 vs 379 ms; first token +2..4 ms
  at p50. Twice the chips.
- Greedy is slower than sampled on the normal server (chat 93 vs 103): greedy tool calls run longer (344 vs 309
  tokens), so more requests overlap (6.4 vs 5.6 in flight). On split the greedy tail keeps p50 near sampled, but
  one ~10 s stretch (all 13 slots full after a burst of 10 arrivals in 3 s) ran the decode at 35-55 tok/s a stream
  (~450 tok/s for 13 rows against ~1600 normally) and makes the whole p99 column (38 requests of 1175). No graph was
  first used then, no error, no retraction; not seen in the sampled run or at 3 requests/s. Cause not isolated.
- Load per replica: at 1.955 requests/s (the customer's ~6 in flight) both setups hold. At 3.0 requests/s for 5
  minutes (sampled): normal 11.3 in flight, 445 of 904 arrivals waited for a slot (p50 0.23 s), decode p50 79 tok/s;
  split 9.2 in flight, 188 of 904 waited (p50 0.19 s), decode p50 99 tok/s, first token p50 66-97 ms on both. So a
  load of N requests/s needs about N / 2 replicas at the customer's ~6 in flight (4 chips each normal, 8 split);
  N / 3 is past the 13-stream cap on the normal server and at it on split. The doc's 1P2D result (one prefill feeds
  two decode servers at the same rate) brings split to ~6 chips a replica.
- Logs: /tmp/trf/joblogs/q3vl-mix-logs (replay logs and per-request JSON, server logs, balancer trace),
  scripts and pod files in /tmp/trf/joblogs/q3vl-mix-scripts.

### 2026-12-21: split serving's low-load cost, split; short requests served whole on the prefill (q3vl-pdlo-local 4345195)

- Question: on split serving (1 prefill + 1 decode server, 4 chips each) moderation alone takes 142 ms against 126 on
  the normal server, chat at 1 stream 261-262 against 267 tok/s, first token 6-11 ms later, forced tool calls at 1
  stream 166 against 176. Where does it go, and can the largest movable part go without losing the 6 / 13-stream win?
- Layout: two 4-device pods on -59 (q3vl-pdlo-p prefill, q3vl-pdlo-d decode + balancers + client), plugin vision
  7cb793d code plus trace rows (q3vl-pdlo-trace b8f4252: QWEN3_VL_TFT_TRACE now also writes, on every TP rank, the
  prefill's KV send, each KV manager's room status (Bootstrapping, WaitingForInput, Transferring, Success) and the
  decode's pop of the transferred request). Customer config as in Current best (prefill-first-token on, row split on
  the decode). The normal server ran on the prefill pod's 4 devices, same code. The node was CPU-loaded by another
  job (load 45-65 all session), so absolute numbers are slightly high; every comparison below is same-pod and
  interleaved.
- Moderation (534 in, 20 out), 42 traced calls on split serving against 28 on the normal server, median ms from the
  client's send (split 139.5 / normal 128.5 end to end):
  - Balancer hop: request reaches the server at 1.9 against 0.9 (+1.0).
  - Tokenize and scheduler intake: the same (2.9 ms both); queued at 5.0 against 3.8.
  - Bootstrap: the decode's destination pages reach the prefill at 6.0-6.3, the prefill pops the request from its
    bootstrap queue and launches at 8.55 against 4.6 (+2.8; SGLang's bootstrap_duration 1.97 ms, queue 0.75).
  - Prefill run: 49.7 against 50.2 ms; result at 58.25 against 54.75 (+3.5, all of it from the three parts above).
  - First token: the prefill streams it (client 59.7 against 55.7).
  - KV hand-off: kv_send 57.6-57.9 (all ranks), the transfer worker starts 58.0-58.4, WRITEs and status done on the
    prefill 59.7-61.9 (first to last rank), status at the decode 60.1-62.3, decode pops the request at 62.9. 15 MB a
    rank, 240 MB in all, 3.5-3.9 ms on the wire, 5.1 ms from send to pop.
  - Decode admission and first decode step: pop 62.9 -> second token at the client 71.6 (8.7 ms; steady step 3.76).
    On the normal server the second token comes 4.5 ms after the prefill result, because its first decode step is
    launched before the prefill finishes. Split: 13.3 ms after the prefill result (+8.8).
  - Steady decode, tokens 2-20: 3.77 against 3.85 ms a token (the same step; the normal one ran on the loaded host).
  - Stream back through the balancer: 0.3-0.6 ms a chunk on both.
  - Sum: +3.5 before the prefill result, +8.8 from the result to the second token, -1.4 in the steady tail = +11.0,
    the measured 139.5 - 128.5.
- Chat (1234 in, 400 out), 8 traced on split: arrive 2.3, prefill launch 12.5, result 78.6, first token 80.3; KV 30 MB a
  rank (480 MB) on the wire 4.7-6.6 ms (transfer start 78.2-78.6, Success 82.9-84.8), pop 85.7, second token 94.8 (first
  gap 14.5 ms against 3.4 on the normal server). Token 2 to 400: 3.76 ms a token.
- KV ceiling: 480 MB / 100 GB/s (4 x 200 Gb/s EFA) = 4.8 ms + ~0.3 ms fixed (post and notification) for chat, 2.4 +
  0.3 ms for moderation. Measured last rank 6.6 / 3.9 ms (74 / 62 GB/s): ~1.5 ms movable. Every KV head is held by 4
  ranks (4 KV heads, TP16), so 3/4 of the bytes are copies; sending each head once and copying on the decode node
  would cut the wire to ~1.2 / 0.6 ms (not built).
- Why the 1-stream decode looks slower: it is not. The decode server's steady step is 3.76 ms, the normal server's
  3.75-3.85. The bench's 1-stream tok/s counts from the first token, and on split serving the second token comes
  14.5 ms after the first (KV hand-off + cold first decode step, no launch overlap with a prefill), against 3.4 on the
  normal server: 1.5 s of decode at 3.76 ms plus 11 ms = -0.7%; the rest of the 261-262 vs 267 gap was the node.
  No polling or transfer thread takes host time from the decode step (closed earlier: device busy 99.66%).
- Largest movable part for moderation: the KV hand-off and the decode's cold start (8.8 ms), plus the bootstrap
  (2.8 ms) that exists only to seat the request on the decode. Both go if the prefill serves a short request whole.
- Change (opt-in, both off = today; fork branch q3vl-pdlo-local 4345195):
  - Prefill: SGLANG_NEURON_PD_PREFILL_LOCAL=1 builds the decode graphs too (as a normal server does) and registers
    sglang_patches/pd_prefill_local. A request whose bootstrap_host is `pd-local` skips the bootstrap queue; once the
    prefill has nothing in flight (no pending forward, no chunked request, empty waiting queue), the scheduler runs
    SGLang's own overlap loop with its role set to NULL (as SGLang's runtime role switch does) until those requests
    finish, then goes back to its PD loop. A PD request arriving meanwhile goes to the bootstrap queue and waits (at
    most the local request's remaining decode steps).
  - Balancer: `--local-max-tokens N` sends a request with at most N output tokens (n = 1), when no prefill is
    outstanding, to the prefill alone with that bootstrap host and passes its answer on. Everything else is unchanged.
  - Cost: the prefill holds the decode graphs (the normal server's memory) and its warm-up compiles them (fresh cache
    ~25 min on a loaded node).
- A/B (same servers, the prefill with the flag; control balancer without `--local-max-tokens`, local balancer with 32;
  order control, local, local, control, control, local; traffic bench `--stagger --mixed` 1 and 13 streams, 3 rounds;
  forced tool calls `--concurrency 1 --stagger`, 3 rounds; 14 traced moderation calls; control / local):
  - Moderation alone (14 calls): 140.8, 139.7, 139.3 / 130.3, 130.9, 130.8 ms (-9.3 against the best control; the
    controls spread 1.5). In the bench: 140, 139, 141 / 132, 132, 131. Earlier pass of 4 pairs: 138-144 / 130-132.
    Normal server, same pod: 128.4, 128.6.
  - Moderation one after another beside 12 chat streams: 239, 231, 232 / 132, 133, 133 ms (p90 247 / 235-239, the
    calls that arrive while a chat prefill is outstanding take the split path); chat beside it 124.0-124.1 on both.
  - 13 moderation calls at once: 522, 522, 524 / 525, 524, 526 ms (one runs local, the rest split).
  - Chat 1 stream: 264.4, 263.8, 263.5 / 264.5, 263.4, 264.8 tok/s, first token 80, 76, 76 / 76, 76, 77 ms (never
    local: 400 out). 13 streams: 124.1, 124.0, 124.0 / 124.1, 124.0, 124.2, first token 80, 78, 78 / 78, 78, 78.
  - Forced tool calls 1 stream: greedy 166.1, 167.7, 166.6 / 166.0, 166.7, 166.8 tok/s; topk_topp 166.7, 173.0, 167.5
    / 167.8, 175.2, 165.7 (the 173 / 175 runs had an 18-token median answer). Never local (400 out).
- Gates (cache flushed before each; control balancer = split path as reference):
  - Local-length gate, 21 answers with max_tokens 32 that all took the local path: 4 text prompts non-streamed and
    streamed, the enum probe, 4 json_schema, 4 forced and 4 strict forced tool calls: 21/21 identical to split serving.
  - Image gate with 32 tokens (local, vision tower and decode on the prefill): 3 cold runs identical to split.
  - Standard gates through the local balancer (not local, longer answers): image 3 cold runs identical (67 tokens),
    greedy text 4/4, constrained 13/13 identical. No request errors.
- **Confirmed** for moderation: -9 to -10 ms alone (kill line 5 ms) and -100 ms beside 12 chat streams, at 1.5-2 ms
  over the normal server (the balancer hop and the local loop's entry). No change to chat or tool calls at any load,
  which never take the path. Merged into vision b9aa05b, default off.
- Greedy tail on the local path (prefill also with SGLANG_NEURON_SAMPLER_GREEDY_TAIL=1, its 18 more programs warmed):
  moderation 130.9, 129.0 / control 140.3, 140.4 ms; steady step 3.86 ms, so the tail did not shorten the local decode
  step as it does on the normal server (117-118 ms there). Not explained here; local-length gate still 21/21. With it
  working, local moderation would reach ~120 against the ~115 target.
- Not fixed: chat and forced tool calls at 1 stream keep their hand-off (first token +4 ms with the prefill's first
  token, tool calls 166 against 176 tok/s). Serving them local when idle needs the local loop to run PD prefills between
  its decode steps; without that a later request waits for the whole local answer. Next: that interleave, or the KV
  hand-off itself (copies of each head, ~1.5 ms over the wire ceiling) and the decode's cold first step (~4.3 ms).
- Logs in /tmp/trf/joblogs/q3vl-pdlo-*: q3vl-pdlo-run_{mctl,mloc,mn,cctl,cn}(.txt) traced runs and joins,
  q3vl-pdlo-ab.log, q3vl-pdlo-gates.log, q3vl-pdlo-scripts.

### 2026-12-21: prefill device time split; 128-token expert blocks (q3vl-pfk-expert 6ae30f7, closed)

- Fresh serve-window profile of rank 0 at customer settings (plugin 7cb793d): 1024 prefill 41.0 ms (doc had 42.9),
  2048 prefill 56.2 ms. Collective-only time 9.6 ms at 1024 and 17.2 ms at 2048.
- One layer at 1024 (2048 in brackets), median of layers 8-40:
  - attention segment 156 us (207): QKV ~20, flash ~55, rest is out proj, norms and adds. Ceiling ~15 us.
  - MoE segment 402 us (438): router and mapping (find_nonzero, indexed_flatten, cumsum) ~100 us before the first
    block, ceiling ~10; the expert block loop ~295 us, ceiling ~45 (the hit experts' weights at 1.2 TB/s a rank).
  - collectives about 38 us per all-gather or reduce-scatter (~70 at 2048); the MoE reduce-scatter is 80 us (185),
    the extra being waits on slower ranks.
- Ranked by measured minus ceiling over a prefill: expert loop ~12 ms, attention ~6.7 ms, router and mapping ~4.5 ms.
  Collectives are larger, but their levers are already refuted.
- What changed against the earlier estimate: inside the expert loop the Tensor engine is ~85% busy, not the 17%
  assumed when smaller blocks were closed by estimate. It is busy on 256-column padded blocks that carry only 33-77
  real tokens per expert: gate/up 19.4 ms, transposes 9.8 ms and down 5.7 ms of PE time (both cores summed).
  Matmul time scales with the moving columns (256 columns ~271 ns, 512 ~377 ns), so 128-token blocks were reopened.
- Build (fork branch q3vl-pfk-expert, opt-in SGLANG_NEURON_MOE_HYBRID_B128): a private copy of nkilib's shard-on-I
  hybrid with B=128. In it, each core keeps its partial down output in bf16 and swaps H halves with the other core,
  then adds, scales by affinity and stores its own half. Mode 2 also pipelines the next block's token load, hidden
  gather and weights under the current block.
- Microbench, core 0, 8 experts, seeded routing (control / mode 1 / mode 2):
  - 1024 rows with 533 real: 474 / 413 / 413 us.
  - 2048 rows with 1232 real: 532 / 462 / 445 us.
  - Both modes byte-equal to the control. Mode 2 first gave NaN in core 1's half: the library's down-weight loader
    allocates new tiles, so the prefetch filled tiles nobody read. Fixed with its own loader (6ae30f7).
  - Per block 39.6 -> 31.7 us; fixed head ~9 us and tail ~9 us per block remain.
- Serving profile with mode 1: 1024 prefill 41.0 -> 39.3 ms, 2048 prefill 56.2 -> 58.8 ms. Rank 0's MoE segment
  went 402 -> 342 us at 1024 but its reduce-scatter wait rose 80 -> 99 us. At 2048 it went 438 -> 471 us, with the
  wait 185 -> 220 us.
  - Routing is skewed. A hot rank's full 256-token block now costs two 128-token blocks (~63 us against ~40), and
    the slowest rank sets every layer's time. Smaller blocks help cold ranks and hurt the hot one.
  - First token on the profiled servers: moderation 59-60 against 54-58 ms, chat 77-79
    against 70-77 ms.
- **Refuted** under the 5 ms line: -1.7 ms of device time at 1024, +2.6 ms at 2048. Mode 2 adds nothing at 1024
  in the microbench, so no end-to-end A/B or gates were run. Not merged.
- Left movable: the per-block fixed head and tail (~18 us a block on the hot rank) and the router and mapping
  (~90 us a layer over its ceiling). Any expert change must be judged on the hot rank, not on rank 0 or uniform
  routing.
- Logs in /tmp/trf/joblogs/q3vl-pfk-logs (seg_ctl, seg_b128, ins_ctl, blk_bench, it_bb128) and
  /tmp/trf/joblogs/q3vl-pfk-scripts.

### 2026-12-21: forced tool calls could not start their arguments with a space; fixed behind SGLANG_NEURON_TOOL_ARGS_WS=1 (q3vl-gws-ws 1655321, merged)

- Cause: the host grammar, not the device. For a named tool choice SGLang (upstream main too) builds a legacy
  structural tag: begin `<tool_call>\n{"name":"submit_report", "arguments":`, the arguments as a JSON schema (`{}`
  when the tool is not strict), end `}\n</tool_call>`. XGrammar's JSON grammar has no whitespace before the root
  value, so after `"arguments":` the token ` {"` is masked off. That is the model's own format and its top token.
  - Non-strict: the any-JSON grammar still allows 314 tokens there. Greedy and sampled calls fall into `":{"` (a
    JSON string), `{}`, or objects with wrong types.
  - Strict: only 7 tokens are allowed there, all opening an object, so the calls stay valid.
  - The device sampler masks with the host bitmask, so it inherits the bug. It is not the cause.
- Fix (sglang_neuron/sglang_patches/tool_args_whitespace.py): each legacy tag is compiled as XGrammar's own
  conversion of it, with JSON whitespace (`[ \t\n\r]*`, bounded by `--constrained-json-max-whitespace-cnt` when set)
  before the same JSON schema. On CPU along a valid path, the masks differ only at the arguments' first token, which
  now also allows whitespace.
- Behind a flag (default off) because it changes already-valid calls. Strict calls now open with ` {"` and
  continue differently: 0 of 4 streamed strict gate answers identical to control, though all are valid.
- Customer config on one 4-chip server (device grammar, topk_topp, -O2, qwen parser). Servers ran in this order:
  control, fix, control. Each call was checked for parsable JSON, an object, all 5 fields and the right types:

  | non-strict calls with bad arguments | control 1 | fix | control 2 |
  |---|---|---|---|
  | 1 stream greedy / topk_topp (8 each) | 1 / 6 | 0 / 0 | 1 / 6 |
  | 13 streams greedy / topk_topp (13 each) | 5 / 9 | 0 / 0 | 4 / 8 |
  | total of 42 | 21 | 0 | 19 |

  - Strict calls: 0 of 42 bad on every server.
  - One call per server stopped at the 800-token limit with no tool call: fix, non-strict and strict; control 2,
    strict. Streamed again with 1600 tokens, these were valid JSON of 316 and 1256 tokens.
  - Streamed constrained gate, non-strict calls: 2/4 `{}` on both controls, 4/4 valid with the fix.
- Device grammar against the host grammar: a fresh server with the fix served 16 forced calls through /generate
  with output ids. Every token of all 16 is allowed by a CPU matcher of the same grammar. The CPU matcher's
  allowed-token counts in TP rank 0's vocabulary shard equal the server's logged counts on all 40 logged steps.
  The old grammar rejects all 16 at the ` {"` token.
- Other gates with the fix, compared with control 1: image gate identical (3 cold runs, 67 tokens), plain greedy
  text 4/4 identical, json_schema and enum answers identical. Control 2 also had 12/13 constrained answers identical
  to control 1, the one difference being a non-strict call.
- Forced-call speed, tok/s a stream p50 (control 1 / fix / control 2):
  - 13 streams greedy: 76.1 / 75.8 / 76.8. 13 streams topk_topp: 87.0 / 76.8 / 75.8.
  - Control 1's topk_topp figure is high because many of its calls collapsed to 17-18 tokens.
  - 1 stream greedy 167.6 / 177.6 / 166.9, topk_topp 171.2 / 170.4 / 173.7.
  - The fix does not change decode speed.
- Note: the pod shared node -22 with other jobs.
- In the qwen3-vl job yaml the flag is listed, commented, under the device-grammar customer settings.
- Logs in /tmp/trf/joblogs/q3vl-gws-logs (run_*, gate_*, tv_*, chk*, replay*, mask_chk, scripts/).

### 2026-12-21: prefill expert load balance across ranks measured; placement, replication and packing closed

- Question: the EP prefill gives each rank 8 whole experts, and the busiest rank sets each layer's time. Is the loss
  to uneven routing worth a fix?
- Routing, measured: Hugging Face Qwen3-VL-MoE on the pod's CPU (bf16, 8 threads), each MoE layer routed as the
  device does it (fp32 softmax, top-8). Prompts as the benches send them: chat 1233 tokens, moderation 533, image chat
  1139; 3 of each, which route almost the same (the bench filler repeats).
  - Chat: the hottest expert gets a median 605 tokens a layer (up to 1026 of 1233); 17 experts get none. The busiest
    rank has 2.0x the mean rank's tokens. Moderation 1.9x, image 1.8x.
  - Blocks a layer (an expert's tokens in 256-token blocks): chat 121.6 in all, 7.60 per rank on average, 10.29 on the
    busiest rank. Moderation 6.65 / 8.15, image 8.11 / 9.54. Rank 0 sits at the mean (7.54 at chat).
- Per-rank timing: the hybrid expert kernel on one core with each rank's measured token counts, all 48 layers x 16
  ranks (one graph per bucket, the loop runs only filled blocks).
  - Cost: 38.8-40.2 us a block. Token count adds almost nothing (0.015 us a token).
  - Busiest rank minus mean, summed over 48 layers: chat 6.3 ms, moderation 3.3, image 3.1. The block model gives 5.1 /
    2.9 / 2.7; the timing run's max of 16 noisy samples reads high.
  - Check against serving: the block model predicts rank 0's wait for the slowest rank at ~109 us a layer at 2048
    (measured 115) and ~58 at 1024 (measured 42). It also predicts the refuted 128-token blocks at +2.6 ms (2048) and
    -1.3 ms (1024); serving measured +2.6 and -1.7.
- What a fix can remove. No layout can beat the block floor: at least ceil(blocks / 16) on the busiest rank, and
  never less than the largest expert.
  - Best per-prompt placement (an oracle): chat -4.4 ms, moderation -2.0, image -1.6.
  - One static placement fitted on all three kinds (8 experts a rank, greedy per layer):
    - in the block model: chat -4.2, moderation -1.8, image -1.5;
    - in the timing run: busiest-rank sum chat 33.8 -> 29.5 ms, moderation 26.3 -> 24.7, image 32.1 -> 32.7 (noise).
    - Fitted without chat, it saves chat only 1.4 ms: the gain does not carry to unseen text.
  - Replicating the hottest experts: the floor is already the rank average (chat 7.6 blocks -> 8). Splitting a hot
    expert does not reduce the total, so it adds nothing over placement.
  - Packing cold experts into one block: each expert still needs its own weights and matmuls, so this is the
    128-token block idea again. 128-token blocks plus a static placement: chat -4.3, moderation -3.2, image -2.2.
- Exactness: moving an expert to another rank changes which rank's bf16 partial carries its term before the
  all-reduce, so no placement is byte-equal by construction.
- **Closed, nothing built.** The loss is real (chat about 5-6 ms of busiest-rank time a prefill), but the most any
  layout can remove is 4.4 ms on chat and 2-3 ms on moderation and image. That is under the 5 ms line with an oracle,
  and none of it is byte-equal. The cost is in each block (~40 us against ~8 us of weight intake), not in how the
  blocks are spread.
- Logs in /tmp/trf/joblogs/q3vl-pfbal-logs (route.json, rankb.json, rankb.log, an_*.txt) and
  /tmp/trf/joblogs/q3vl-pfbal-scripts (route_stats.py, rank_bench.py, an1-4.py, pod.yaml).

### 2026-12-21: 13-row greedy-tail program blocked by the runtime (q3vl-gt13-warm 9ac7100, not merged)

Goal: SGLANG_NEURON_SAMPLER_GREEDY_TAIL up to 13 rows, so greedy traffic at 13 streams saves the ~0.53 ms the
topk_topp tail costs over the greedy tail (660 against 127 us; about +5% on 101.5 tok/s). Pod q3vl-gt13-dev, node 22,
customer config (topk_topp, device grammar, ladder 2048,4096, batches 1 2 3 4 6 7 13).

- Reproduced with MAX_ROWS=13 (plugin 09ed50d). The 13-row 2048-context greedy-tail program dies on its first warm-up
  run: a 30 s execution timeout on every core, "Failed to receive MODEL_STOP notification from all TOPSPs", then
  sequencer BAD_OPCODE (MD 0xb8, block 5), NRT 1004. No engine reports a start.
- What decides it: whether that program and the 13-row 32768-context drawing program are both loaded. The order and the
  number of programs don't matter.
  - 13-row programs warmed first, each greedy one right after its twin: the 2048 and 4096 greedy programs run, then the
    32768 drawing program dies.
  - The greedy tail only at 2048, in either order: dies.
  - The 4096 drawing program dropped too, so the only 13-row programs are drawing 2048, drawing 32768 and greedy 2048:
    dies.
  - The greedy tail at 4096 and 32768: dies at the 4096 greedy one.
  - The greedy tail only at 32768, beside all three drawing programs: warms (4 programs with 13 rows). That program
    would put 13-row steps on the 32768 context, which costs far more than it saves: with rows decoding over 8192, 13 streams
    ran 77.4 tok/s a stream against 108.5 over 2048 (Decode: the 32k context).
- Not the cause, measured: device memory (85 MB a core in use at the crash); the count of 13-row programs; NEFF
  size.
- Runtime switches that change nothing: NEURON_RT_DBG_INDIRECT_MEMCPY_BOUND_CHECK=1 (no bound error),
  NEURON_RT_DISABLE_PACK_DESCRIPTORS=1, NEURON_RT_INSTR_FETCH_ON_H2D=1 and =0,
  NEURON_RT_DBG_ENABLE_BRANCH_PREFETCH=0, NEURON_RT_DBG_BRANCH_LABEL_ALIGN_THRESH=0.
  NEURON_RT_DBG_INST_VALIDITY_CHECK=1 rejects the first prefill program (opcode 149), so it can't be used.
- Runtime logs (NEURON_RT_LOG_LEVEL=INFO):
  - Each 13-row 2048/4096 program has two spill-reload rings of ~188k descriptors a core.
  - The 13-row 32768 program gets ~53 refill rings of ~3.5k descriptors.
  - Collectives: 97 all-reduces plus one all-gather (6721 elements drawing, 39 greedy).
  - Nothing in these tells the clashing pair apart from the pairs that run. The same pairwise failure is behind the
    earlier 8-13 row and extra-context crashes (2026-12-18 / 19 above). Root cause open; it needs the Neuron runtime
    team.
- No A/B: no 13-row greedy-tail program that helps can be loaded. **Blocked**, nothing merged.
  - MAX_ROWS stays 7 on vision.
  - Fork branch q3vl-gt13-warm keeps the knobs: GREEDY_TAIL_CONTEXTS, GREEDY_TAIL_DROP_CONTEXTS, and the widening of a
    13-row step to a context that has its program.
- Logs: /tmp/trf/joblogs/q3vl-gt13-*.log (rep13.server.log is the full crash log).
### 2026-12-21: the 6-row decode step split; the expert kernel takes the residual and returns bf16 (q3vl-r6-resid 2a4b23d, refuted)

Six streams is the customer's average load. Today each stream gets 158-159 tok/s on split serving, against a
target of 285. One pod on -95 (q3vl-r6-dev), customer config (topk_topp at -O2, device grammar, ROW_SPLIT).
Profile method as for 1 row: rank 0, decode step 300, 2 steps.

- The 6-row step against the 1-row step, per layer:
  - Attention: 38.7 us against 26.5-27.4.
  - All-reduce after attention: 13.1 us against 8.0-8.2.
  - Experts: 48.3 us against 20.2-21.8.
  - All-reduce after the experts: 15.3 us against 7.9-8.5.
  - Over 48 layers that is +0.59, +0.24, +1.35 and +0.33 ms a step. The experts own over half the growth.
- Step totals at 6 rows:
  - Customer config: profiled wall 6.21 ms, timed step 6.44 ms. Sampler tail 0.58 ms (0.51 at 1 row).
  - Greedy: layers the same (experts 49.0, all-reduces 15.0 and 12.7, attention 39.4 us). Tail 0.20 ms (0.16 at
    1 row). Timed step 6.07 ms.
  - Collective-only time 1.11-1.14 ms a step; exposed waits 0.61 ms.
- Expert kernel timeline at 6 rows (moe_lowc_bf16, 48 us):
  - 0-5.3 us: graph residual add, core barrier, x load.
  - 5.3-12.7: norm and routing.
  - 12.7-27.5: 24 weight DMAs issued per core, ~0.62 us each.
  - ~14-31: the weight stream, at 480-550 GB/s per physical core. 8.44 MB per core per layer.
  - Gate/up done at 33.8, down at 36.3.
  - 35.7-41.2: cross-core sum and store.
  - 41.2-47.4: the graph's fp32 to bf16 convert, a barrier, then the all-reduce trigger.
- Distinct experts: 6 tokens of top-8 from 128 is 128 x (1 - (120/128)^6) = 41.1 expected (20.6 per core). The
  microbench routing gives 40, matching the earlier measured ~40. The kernel always fills all 24 slots per core,
  so unused slots load expert 0: ~7 wasted loads per rank. Router counts can't be read from DMA bytes for that
  reason.
- Ceilings, per layer:
  - Experts: ~21-27 us. Distinct-expert weights alone are ~13 us at 500 GB/s per core, plus minimal routing and
    the epilogue. Gap ~21-27 us.
  - Attention: ~31 us. Gap ~8 us. The earlier K ablation showed only 2-3 us of it movable.
  - All-reduces: at the size-sweep ceiling (24 KB is ~14 us; Mesh is the fastest method). Gap ~0.
  - Sampler: another helper owns it.
- Lever picked: the expert kernel's boundary work, ~10 us a layer. That covers the residual add before it, and
  the convert and barrier after it. Fork branch q3vl-r6-resid, flags default off:
  - QWEN3_VL_MOE_LOWC_OUT_BF16=1 (existing, never measured): the kernel returns bf16. In serving alone the step
    went 6.44 to 6.32-6.34 ms.
  - QWEN3_VL_LOWC_RESID=1 (2a4b23d): the 2-16 row kernel loads the all-reduce output and the residual and adds
    them itself, then writes the new residual. Exact: the output hash matches the graph add.
  - QWEN3_VL_LOWC_X16=1 (dfdbae9): x is loaded as [T*16, 128] rows and gets one PE transpose. Exact.
  - NBUF=3 (fewer weight buffers).
- Microbench, one rank, slope from 4 to 8 layers, in us a layer:
  - Base: 44.9 at T=6, 45.9 at T=7, 60.6 at T=13.
  - NBUF=3: 46.2 / 45.2 / 59.7. X16: 44.9 / 45.5 / 60.3. **Both refuted.**
  - RESID with OUT_BF16, against the graph add with an fp32 output: 30.3 vs 31.7 at T=2, 44.5 vs 48.0 at T=6,
    45.5 vs 50.2 at T=7, 60.6 vs 63.8 at T=13.
  - All four combined (OUT_BF16, RESID, NBUF=3, X16) hung the device during serving warmup, right after the
    7-row graph's program switch ("FATAL-RT-UNDEFINED-STATE ... hang after collectives op 1"). The microbench
    never hung. OUT_BF16 with RESID alone warmed up cleanly. The hang comes from NBUF=3 or X16 in serving;
    both are dropped anyway.
- A/B on a normal 4-chip server, one pod, compile cache dfdbae9. Order: control, candidate, control, candidate.
  Candidate is OUT_BF16 with RESID.
  - Decode step at 6 rows: controls 6.51 / 6.44 and 6.48 / 6.46 ms, so 154-155 tok/s a stream. Candidates
    6.30 / 6.26 and 6.31 / 6.26 ms, so 158.6-159.8. That is -0.18 ms, or +2.9%. Greedy at 6 rows: 6.45 / 6.45
    against 6.27 / 6.27.
  - Plain chat at 6 streams: controls 141.8 / 142.1 tok/s, candidates 145.9 / 145.7. That is +2.8%.
  - Plain chat at 1 stream: 266.5 / 267.4 against 267.3 / 267.4, unchanged. At 13 streams: 101.5 / 101.2
    against 103.9 / 104.0, so +2.6%. First token 71-79 ms and moderation 124-127 ms alone, both unchanged.
  - Gates in both candidates: the image gate passes and matches the controls' answer (67 tokens), plain greedy
    text is 4/4 identical, and forced tool calls are 13/13 identical to the first control. The second control
    itself matched the first on only 12/13 (one summary differs), so that gate has run-to-run noise.
  - **Refuted, not merged.** The gain is +2.8-2.9% at 6 streams, under the +5% kill line. The expert kernel's
    boundary work is not where the 6-row gap lives; the gap is the weight stream (8.44 MB per core per layer,
    bandwidth-bound) and the ~7 wasted expert-0 loads per rank. That is the next lever for the expert-kernel
    owner: skip the unused slots, or cut the buffer count without the serving hang.
- Logs in /tmp/trf/joblogs/q3vl-r6-logs (prof_*, cust_*, grg_*, obf_*, ab_*, bench_*) and the scripts in
  /tmp/trf/joblogs/q3vl-r6-scripts.

### 2026-12-21: prefill expert blocks that compute only their real rows (q3vl-pfdyn-rows 781862a, refuted by microbench)

- Question: an expert block of the 1024 and 2048 prefills holds 33-77 real tokens, padded to 256. If each block ran
  only its real rows (rounded up to 32 or 64), would its time follow the token count? Full blocks would keep the
  256 path, so the hot rank would not pay the two-block cost that sank 128-token blocks.
- NKI on trn3: no dynamic `if`, and no slice size taken from a register. A register can bound a loop or set an
  offset. To pick a variant per block, the body would run a loop of 0 or 1 iterations per variant. nkilib's
  hybrid kernel handles a partly filled block only by skipping the DMA of empty slots (`skip_token`). Its matmuls
  and transposes always cover the whole block.
- Microbench: one logical core, served EP16 shapes, T 2048 rows with 1232 real. Each expert gets exactly the fill
  in tokens. Per-block cost = (8 experts - 4 experts) / 4 blocks, 15 x 20 runs.

  | fill (tokens a block) | 32 | 64 | 128 | 256 |
  |---|---|---|---|---|
  | shipped 256 block | 39.8 | 40.7 | 40.5 | 42.2 |
  | 128 block (6ae30f7) | 31.4 | 32.4 | 32.1 | 31.9 (x2 blocks) |
  | 128 block, first 32 rows only | 31.6 | | | |
  | 128 block, first 64 rows only | 31.9 | 32.5 | | |

  - The shipped block's time does not follow the fill.
  - Build (opt-in, measurement only, SGLANG_NEURON_MOE_B128_ROWS=32|64 on the 128 block): the hidden gather, the
    transposes, the gate/up columns, the down rows, the core exchange and the store cover only the first 32 or 64
    rows. The output is byte-equal to the shipped kernel at fills 32 and 64.
  - Running fewer rows saves nothing: 31.6 us at 32 rows against 31.4 at 128.
- Why, from the profile of one block at fill 32 (core 0, 31.5 us):
  - The weight stream decides the block. The gate/up and down weights of one core (4.7 MB) load on the Sync queue
    from 4.5 to 21.3 us, about 280 GB/s a core. The doc's ~8 us weight floor assumed about 600.
  - The gate/up matmuls run from 9.7 to 19.0 us at both 32 and 128 rows, paced by the arriving weights. Their mean
    instruction time only drops from 236 to 218 ns. The transposes shrink 1.9 -> 1.7 us.
  - The down matmuls wait for the last weights and end at 23.7 us. After that come ~8 us of semaphore waits for
    the core exchange, the store and the barrier. Neither part depends on the row count.
  - The 256 block is the exception: its doubled matmul columns, transposes and down tiles do exceed the weight
    stream. That is why 256 -> 128 saved ~8 us and 128 -> 32 saves nothing.
- Kill line, using the block model from rank_bench.py with the measured costs (31.6 / 31.9 / 32.1 us at fill
  <=32 / <=64 / <=128, 39.6 for full blocks). It is the best case for per-block variants and ignores the
  selection overhead. Busiest-rank time a prefill: chat -2.3 ms, moderation -2.7, image -2.3. The line is 5 ms.
- **Refuted** by microbench and estimate. Nothing more was built, and no real-routing layer run or end-to-end A/B
  was done. Not merged.
- Left movable, measured here: a block is weight-stream bound at about half the DMA rate the floor assumed, plus
  ~8 us of fixed exchange and store tail. The next prefill expert lever is the weight DMA rate (more queues, as
  QWEN3_VL_MOE_LOAD_SPREAD does for decode) or the tail, not fewer rows.
- Logs in /tmp/trf/joblogs/q3vl-pfdyn-logs (fb_* microbench, pe_b128_f32 and pe_r32_f32 profile breakdowns,
  model_measured.txt) and /tmp/trf/joblogs/q3vl-pfdyn-scripts (fill_bench.py, fill_run.sh, fill_prof.sh, pq_pe.py,
  pfdyn_model.py, patch_rows.py, pod.yaml).

### 2026-12-21: prefill buckets between the KV tiles (640, 768, 1536) and chunked prefill for the moderation call

- Question: the 533-token moderation prompt pads to the 1024 prefill graph. Does a 640 or 768 graph, or 512 tokens
  plus a small chunk, cut the 126 ms call by 5 ms or more? Also, for the coordinator: does a 1536 graph cut the
  first token of 1.2k-token chat and image prompts, which pad to 2048?
- Layout: one 4-device pod on -22 (node shared with other users' jobs), normal server, customer config. Arms run one
  after another in the same pod: control (vision 8385125), 640 (q3vl-mpf-bucket d860734), 640+1536 (b69a777),
  second control, 1536 alone, 768+1536. Fresh compile cache per commit. Scripts in
  /tmp/trf/joblogs/q3vl-mpf-scripts, logs in q3vl-mpf-logs.
- Where the refusal is: the plugin's own checks, not a kernel. graph_runner.BucketConfig.build refuses a
  --cuda-graph-bs-prefill count outside SUPPORTED_KV_SEGMENT_SIZES (512, 1024, ... 8192), and check_prefill_tiles
  refuses a bucket whose KV segment tile is outside that set. The tile matters only for the cached prior's segments
  (the kernel computes the segment count as tokens times 1/tile, then floors it, so a tile must be a power of two).
  nkilib attention_segmented_cte itself asks only that the query rows be a multiple of 128 and of the page.
  Built (opt-in, default off): SGLANG_NEURON_PREFILL_EXTRA_BUCKETS=640 (comma list). It adds prefill buckets below
  the chunk. Each one takes the largest supported tile that divides it, or else the largest supported tile below it.
  Kernel check on one core against its torch path (segcheck.py, 2 query heads, 1 KV head, d 128, 128-token pages,
  no prior and a 512-token prior): 640, 768 and 1536 rows on the 512 tile have max errors of 0.002-0.016, the same
  as 512, 1024 and 2048 on their own tiles. The attention is correct at these sizes.
- Prefill device time by graph (TFT rows: the first decode's launch end, which waits on the prefill, minus the
  prefill's launch end; median of 14 calls): 512 38.8 ms, 640 73.1 / 74.7, 768 82.1, 1024 45.0, 1536 54.6,
  2048 60.3. The 512 graph is 6.2 ms under the 1024 one, not the 20 ms the "22-25 ms" guess needed: most of the
  prefill is a fixed cost per layer, as the earlier profiles showed (collectives at ~55 us a call, the expert
  kernel 7.0 ms at 1024 and 7.3 at 2048). A per-part device profile of the new graphs was tried
  (SGLANG_NEURON_PROFILE_RANKS=0, model mode). It recorded only the first small program, so the 512-vs-1024 split
  is only the 6.2 ms total.
- Moderation, 1 stream, 14 calls a round, 503 / 538 / 618 prompt tokens interleaved:
  - Control, two runs: 503 tokens (512 graph) 127.3 / 124.7 / 128.9 and 125.7 / 124.7 ms; 538 tokens (1024 graph)
    133.3 / 132.4 / 135.8 and 131.7 / 132.8 ms.
  - 640 graph: 538 tokens 162.6 / 162.5 / 163.5 and 154.2 / 156.3 ms, 618 tokens 163.5 / 163.8 / 162.9 ms (+30 ms).
    768 graph: 166.9 / 166.6 ms. **Refuted**: both graphs are ~30 ms slower than the 1024 graph, not faster. The
    attention is correct and no faster at these sizes, so the time goes elsewhere, with no profile to say where.
    What 640 and 768 share against 1536: 40 and 48 rows a rank under prefill SP, not a multiple of 32 (1536 has 96).
    So the rule is probably "a multiple of 512", but this is not verified. Mixed traffic at 13 streams pays for it
    too: chat 83.2 / 84.2 tok/s against 89.7 / 89.9.
  - Gates for the 640 graph: image gate, text gate 4/4 and 13/13 forced tool calls identical. Moderation answers
    9/12: the three splits are at token 12, a three-way near-tie (chosen logprob -1.1 to -1.3 in both servers).
- Chunked prefill (512 tokens, then the rest): closed by estimate. The plugin runs SGLang's chunking with one compiled
  graph per forward, and its smallest graph is 512 (a 128-token graph is under the smallest tile and would pay the
  same fixed cost). Two forwards would be at least 2 x 38.8 = 77.6 ms against 45.0. The global CHUNK=512 was already
  refuted on 2026-12-19.
- 1536 graph (SGLANG_NEURON_PREFILL_EXTRA_BUCKETS=1536, the 512 tile; no 640): it passes the speed line and fails the
  identity gates.
  - Cold 1.2k-token chat (1228 tokens, unique prompts, 3 rounds of 14): first token 65.3 / 65.7 / 66.5 ms against
    76.0 / 74.8 / 74.7 for control, -9.4 ms. Device prefill 54.6 against 60.3.
  - Image chat (1156 tokens, cold, 3 rounds of 5): 76 / 70 / 70 ms against 81 / 79 / 82.
  - 13 streams of chat: 103.1 tok/s against 101.2 / 101.4. Moderation unchanged (it stays on the 1024 graph).
  - Gates against control: the image gate repeats itself, but its answer differs from control's (47 tokens, "Brown
    sunglasses", against 67). Text gate 3/4: the 1235-token prompt flips at its first token, 'Since' -0.74 against
    'The' -0.53, a near-tie. Forced tool calls 1/13 identical; the control's own answers include two empty '{}'
    argument objects, which the 1536 graph fills.
  - Logprobs of 60 greedy tokens on four ~1.2k prompts, cache flushed: median |difference| 0.0001-0.0003 on the
    shared prefix, max 0.19-0.26. That is rounding from a different row count, not a wrong function. The kernel
    check above agrees.
  - Not merged. The rule is greedy-identical gates, and no bucket change can pass that rule, since padding changes
    rounding. The teacher-forced CPU fp32 gate (417 tokens, needs SGLANG_NEURON_MAX_TOP_LOGPROBS=20 on both arms)
    should decide it.
- Closed for moderation: the cheapest graph above 533 tokens that does not lose time is 1024. 115 ms still needs the
  greedy tail (118) plus ~3 ms, or speculative decoding.

### 2026-12-21: prefill expert weight DMA (q3vl-pfdma-load 952beef, refuted by microbench)

- Question: an expert block loads 4.7 MB of weights a core at ~280 GB/s, about half the per-core share. Would faster
  weight loads take 5 ms off the busiest rank's 1.2k chat prefill?
- Ceiling (NKI docs): trn3 HBM is 4.7 TB/s for 8 cores, ~590 GB/s a core. A core has 16 DMA engines at 38.4 GB/s
  (~614 GB/s). One dma_copy spreads over all 16 engines, 8 partitions each. Throughput rises steeply from 256 B to
  2 KiB per partition run and is flat from 4 KiB. Hardware descriptor generation costs ~0.6 us an instruction, from
  Sync or Scalar. 4.7 MB at 590 GB/s is ~8 us.
- QWEN3_VL_MOE_LOAD_SPREAD is decode only. In the batched decode experts it puts every third expert's weight loads on
  GpSimd software DGE, a third issue queue next to Sync and Scalar. The prefill hybrid kernel does not use it. All its
  weight loads go out on one Sync hardware queue (SGLANG_NEURON_MOE_HYBRID_HWDGE).
- Profile of one shipped 256-token block, core 0, fill 64 (41.0 us):
  - Weights: one queue, 16 engines, 4832 packets, 4.72 MB from 7.2 to 23.4 us, 291 GB/s. Gate/up packets are 768 B:
    16 DMAs of [128 rows, gate and up, 384 columns], one 768-byte run per partition and per half. Down packets are
    2 KiB. Sync issues 22 weight DMAs plus 22 expert-index register loads (~12 us of Sync time).
  - No prefetch: block n+1's weights start only after block n's barrier, about 7 us into the block.
  - Critical path: head 0-11.4 us, gate/up matmuls 13.9-25.9 (Tensor engine paced, ~12 us), down 23.8-31.4, tail
    31.4-41.0.
    - The head is serial software DGE on GpSimd: three index loads, then the hidden-row, old-row and affinity
      gathers, ~1.3-1.7 us each.
    - The tail: core exchange and combine 32.1-35.2, indirect store issued 35.5-36.8 and landed ~38.7, then the
      barrier and loop end to 41.0.
- Build (opt-in, SGLANG_NEURON_MOE_HYBRID_GU_CONTIG=1, needs HYBRID_HWDGE). The gate/up copy of the EP prefill is
  stored at load time as [E, core, partition, H tile, 2, I/2] (same tensor shape). A private loader issues 4 DMAs a
  block, one per 512-row H group, each a 6 KiB run per partition.
  - Byte-equal to the shipped kernel at fills 64 and 256, for 4 and 8 experts.
  - Packets 4 KiB, weights 7.1-20.7 us (348 GB/s; gate/up part ~490 GB/s).
  - The block got slower: 45.6 / 47.4 us against 40.9 / 43.0 at fill 64 / 256. The larger weight packets hold the
    shared engines, so the hidden-row gather lands later. The transposes start at 14.3 us instead of 11.4.
- Bound, measured. A measurement-only flag (SGLANG_NEURON_MOE_HYBRID_NO_WEIGHTS) issues no weight DMA at all.
  - Shipped 256 block: 38.8-39.2 / 41.9 us against 40.9 / 43.0, so -1.1 to -2.1 us a block.
  - The 128 block (q3vl-pfdyn-rows + the flag, branch q3vl-pfdma-b128nw 2157ff3): 27.9 / 28.3 against 31.9 / 32.0 at
    fill 32 / 128.
  - Block model on the measured routing (busiest rank, 48 layers):
    - infinitely fast weights on the shipped block: chat -1.0 ms, moderation -0.8, image -0.9;
    - the same with a free per-fill choice of the 128 block: chat -3.8, moderation -4.0, image -3.7.
- **Refuted** under the 5 ms line, by measurement: removing the weight stream entirely saves at most 1.0 ms on the
  shipped block. More queues, contiguous descriptors and double-buffered weights are all bounded by that. No
  real-routing layer run, no A/B, nothing merged.
  - The 280 GB/s finding was from the 128 block, where weights pace. On the 256 block the Tensor engine is the pace,
    and the weight stream hides under it.
- Left movable: the block's ~11 us head of serial software-DGE index loads and gathers on GpSimd, and the ~9.6 us
  exchange, store and barrier tail. The 128-block pipelining (q3vl-pfk-expert mode 2) tried to hide the head and
  gave nothing at 1024. Why it gave nothing is not yet known.
- Logs in /tmp/trf/joblogs/q3vl-pfdma-logs (fb_* microbench, dma_pe_* and it_* profile splits, tail_ctl.txt,
  cmp_ctl_gc.txt, model_bounds.txt) and /tmp/trf/joblogs/q3vl-pfdma-scripts (fill_bench.py, fill_run.sh,
  fill_prof.sh, pq_dma.py, pq_tail.py, cmp_out.py, pfdyn_model.py, pod.yaml).

### 2026-12-21: the 13-row decode expert kernel against its weight ceiling (q3vl-e13-dyn c6df98e, one A/B pair)

Profile of moe_lowc_bf16 at the customer settings (fp8 experts, ROUTE_EARLY), 13 rows. One-rank bench of 8 chained
layers on node -72 (scripts/moe_decode_bench.py copy), plus a rank-0 serving profile of 2 decode steps at 13 rows.

The estimate, checked:
- Each expert is 3 x 2048 x 768 fp8 = 4.72 MB, and 72.7 distinct experts at 13 x top-8 under uniform routing is 344 MB a
  layer. Real routing in serving gives the same count: 36.4 slots a core a layer from the weight bytes (p10 35.6, p90
  38.8, min 32.3), so about 70 distinct; the bench routing gives 70.
- TP16: each rank holds a 48-column slice of every expert. The packed rank slice is [128, 2560] = 328 KB, 11% of it
  zero padding in the down rows. The two physical cores of an LNC2 rank take every other slot, about 36 experts and
  11.9 MB each. Each core also reloads the 0.5 MB bf16 router every layer.
- Ceilings (profile metadata): 1.18 TB/s HBM per LNC2 rank, or about 4.7 TB/s a chip. Each physical core moves 614
  GB/s of DMA over 16 engines. HBM gives 18.3 us a layer, 20 us with the padding; the cores' DMA gives 20 us.
- Measured: 58-60 us a layer, both in the bench and in serving (from the x load to the store, 58.7 us).

Where the 60 us goes (bench, core 0, middle layers, times from the x load):
- 0-16 us, prologue: about 5.4 us of it is the bench's convert before the x load. Then come the x transposes, the
  router (it waits for its own 0.5 MB weight load), top-8 and the slot ids. The first weight trigger is at 15.8 us;
  in serving, gate/up starts at 15.9.
- 16-41 us, weight stream: 4 experts land every 2.55 us, about 513 GB/s, which is 84% of the core's 614. Packets are
  2560 B, one SBUF partition row of one expert, 73 ns each, with 14.6 of the 16 engines busy on average. Issue costs
  about 0.6 us an expert on Sync: a 0.33 us register load, then the address ALU op, a move and the trigger. Sync is
  83-86% busy across the stream, so issue and engines are both near their limit.
- Does the weight stream overlap the matmuls? Partly. The Tensor Engine is busy 29.6 us of the 60: gate/up is 576
  matmuls plus 576 stationary loads, down is 104 plus 104. Until about 28 us it waits on weights, 7.5 us in all; it
  cannot start until a whole 8-slot tile has landed (22.6 us). After that it is the bottleneck: when the last expert
  lands (about 38 us) it still has 12-14 us of work.
- Per-expert fixed costs: about 0.6 us of Sync issue. On the Tensor Engine, each gate/up matmul with its stationary
  load costs about 1.7 us per 8-slot tile; that is the moving-column rate plus one 26-column stationary load per
  matmul.
- The three overflow tiles (12 slots, worst case 52 a core) have their loads skipped in about 99% of layers (uniform
  routing passes 80 distinct experts 0.8% of the time). Their compute still runs: about 4.4 us of Tensor work.
- 41-53 us: the remaining Tensor work. 53-60 us, tail: the two cores' end times differ by 2-3 us, then come the
  sendrecv of [64, 512] fp32 (about 2.5 us), the add, and the stores (1.5 us).

Ranked by measured minus ceiling (60 - 20 = 40 us a layer, 1.9 ms a step): the Tensor Engine's work after the
stream, about 12 us; the prologue, about 10 us of the kernel's own (16 us in the bench); the tail, 7 us; the
stream's distance from the DMA rate, about 5 us. The HBM ceiling is not what binds. An earlier entry found that half
the weight bytes gave no gain.

Tried (bench, 4-to-8-layer slope; sha256 identical to the control at 1, 4 and 8 layers in every run; controls
59.76-60.61 us):
- Skipping unused tiles' compute at run time (QWEN3_VL_LOWC_DYN). The released neuronx-cc has no runtime IF
  (NCC_ICFG019), so each tile went in a 0/1-trip nl.fori_loop. Entering each loop drains every engine (DRAIN,
  semaphore clears, COMPARE_BRANCH): about 8 us a loop. Two loops a tile gave 136.2 us; one loop a tile 102.7; all
  overflow tiles in one loop at the end, never taken, 68.4. Refuted.
- Overflow tiles back to back right after the first main tile (QWEN3_VL_LOWC_OVSTEP=1): 57.12 us, about 3.3 us
  less. This moves their idle compute into the window where the Tensor Engine waits for weights.
- The first main tile split in two tiles of 4 (QWEN3_VL_LOWC_FIRST=4): 57.53. With OVSTEP=1: 56.89, so they do not
  stack. At 6 rows FIRST=4 is slower, 44.30 against 43.77.
- QWEN3_VL_LOWC_TSO=12: 58.14 alone, and 58.30 or 59.28 combined with the above.
- OVAT=1 or OVAT=-1 with OVSTEP=1: 57.01 / 57.43.
- 6 rows: no overflow tiles, so OVSTEP leaves it unchanged (sha identical, 43.77-43.89 us).

End to end, one normal 4-chip server (customer config, TP16 LNC2, node -72): control, then QWEN3_VL_LOWC_OVSTEP=1.
**One same-pod pair only.** The second control and candidate were cut short when the training run took the node.
- Decode step (drive.py, 400 tokens): 13 rows 8.54 / 8.55 ms -> 8.34 / 8.34 ms (+2.4%); greedy 13 rows 8.55 ->
  8.35. 6 rows 6.45 -> 6.45-6.51, 1 row 3.80 -> 3.77.
- Chat traffic (1.2k in, 400 out, 3 rounds, staggered): 13 streams 101.5 -> 103.5 tok/s (+2.0%), aggregate 1230 ->
  1252. 6 streams 141.5 -> 141.6; 1 stream 264.9 -> 264.5. First token and moderation unchanged.
- Serving profile: step 8.03 -> 7.83 ms, expert kernel 58.7 -> 53.9 us a layer.
- Gates: image gate identical to the control (3 cold runs, 67 tokens), greedy text 4/4, forced tool calls 13/13
  streamed identical.
- **Under the +5% kill line, refuted for this round.** The flag is not merged; it stays on branch q3vl-e13-dyn
  (default off, the default path byte-identical to vision). At about +2.4% at 13 streams it is a candidate to
  stack with the 6-row helper's residual / bf16 output (q3vl-r6-resid, +2.6% at 13).
- Padding at 13 rows: the first fill covers 32 slots a core and real routing fills 32.3-38.8, so no expert-0
  padding loads happen at 13 rows; only 6 rows pads (24 slots against about 21).
- What is left would need new work. The Tensor Engine's gate/up stream could shrink through fewer stationary loads
  or the fp8 double-row mode, but that changes numerics. The prologue's router-weight load and id chain are worth
  about 1-2 us. The tail exchange could send only the 26 rows the other core needs. None of these clears 8.4 us a
  layer alone.
- Logs: /tmp/trf/joblogs/q3vl-e13-logs (pq13_*, pqr13_ctl13, pqg13_ctl13, pqt13_*, srv_*_pq,
  ab_ctl1_cand1_from_session.txt); scripts: /tmp/trf/joblogs/q3vl-e13-scripts.
### 2026-12-21: split serving hand-off, first measurements (q3vl-pdkv-levers 12d6c97; in progress, A/B not run)

- Question: remove what is left of the split-serving hand-off (second token 14.5 ms after the first against 3.4 on
  the normal server) with three opt-in levers: each KV head sent once, the decode's cold first step, and the greedy
  tail on the prefill's local decode (SGLANG_NEURON_PD_PREFILL_LOCAL), which did not shorten its step.
- Layout: prefill pod on -22, decode pod on -95 (4 devices each, KV over EFA across nodes; -59 was taken mid-compile).
  Full stack: prefill with first token, local path, LOWC_WIDE and greedy tail; decode with row split, LOWC_WIDE,
  greedy tail, 26 rows. Plugin q3vl-pdkv-levers 12d6c97 (vision b9aa05b plus a KV probe that is off and a log of the
  greedy-tail choice). QWEN3_VL_TFT_TRACE on both, SGLANG_NEURON_HOST_TRACE on TP0 of both. Less loaded nodes than
  the 6a811f0 run, so absolute numbers are lower.
- Control, traced (medians):
  - Moderation through the split path (14 calls): 127.4 ms; second token 10.1 ms after the first; steady step 3.33 ms
    (the greedy tail runs on the decode).
  - Moderation on the local path (14 calls): 124.4 ms; steady step 3.54 ms.
  - Chat 1233 in / 400 out (8 calls): 1436 ms; second token 12.8-13.1 ms after the first.
- Chat hand-off, ms from the client's send: prefill result 80.35; KV send 79.35-79.66; WRITEs start 79.8-80.2 (when
  the prefill forward is done); prefill ranks see Success 82.3 to 86.4 (first to last rank, 4.0-6.9 ms after the send;
  480 MB over the pod's 4 EFA devices, ~72 GB/s against ~100); decode ranks see Success 0.9 ms after their prefill
  rank; pop 87.8; first decode launch 88.5-91.5; its result 95.3; second token at the client 96.05.
- Decode's first step against a steady step (host trace, 33 first steps): input build 1.26 ms and submit 0.84 before
  the device starts (steady 1.1 + 0.65, hidden behind the previous step); from the submit to its result 4.19 ms against
  3.29 for the next step (+0.9 on the device). No program-switch fence on the first step.
- Greedy tail on the local path: it does run (TP0 log: every local decode step takes the greedy-tail program). The step
  is host-bound: per decode step on TP0 the local loop spends launch 1.81, result 1.14, request receive 0.32 and
  select 0.21 ms (3.48, against the 3.33 device step), where the decode server's receive is 0.05 ms. The receive is
  SGLang's gloo broadcast of the requests to the 16 ranks, every loop iteration; the decode hands them over the
  shared-memory message queue (serving_policy.request_broadcast_shm, on for a decode only). The opt-in
  SGLANG_NEURON_REQUEST_BROADCAST_SHM=1 that turns it on in every role was missing from env_registry, so a launch that
  set it was refused; listed in 710a70b. Expected: local step to ~3.33, moderation ~4 ms lower (not measured yet).
- Each KV head once (SGLANG_NEURON_PD_KV_ONCE_PROBE, benchmark only, wrong decode answers: each prefill rank of a head
  sends only the layers l with l % 4 == its share): built, not yet run. Ceiling from the numbers above: 120 MB instead
  of 480 at ~72 GB/s cuts the last rank's Success from ~6.9 to ~2.2 ms after the send for chat (~4.5 ms), ~2 ms for
  moderation, before the decode's fan-out over the device fabric (a collective program on the decode: a launch of
  ~2 ms on the critical path unless fused into the first decode step).
- Pickup knob SGLANG_NEURON_NIXL_AWAIT_POLL_US (052855c, default 1000 as before): the prefill's transfer worker
  sleeps 1 ms between polls of its WRITE handles, so it sees the last WRITE up to 1 ms late. Not yet run.
- Stopped here: the prefill pod was moved off -22 for a training run and no node had 4 devices for it. The decode
  pod keeps compiling 052855c on -95. Logs in /tmp/trf/joblogs/q3vl-pdkv-run_{mctl,cctl,mloc}(.txt) and
  q3vl-pdkv-state-p, scripts in /tmp/trf/joblogs/q3vl-pdkv-scripts.
### 2026-12-21: fused sampled decode tail (SGLANG_NEURON_SAMPLER_FUSED): exact, +1.3%, refuted

- Goal: bring the sampled tail (topk_topp, 510 us at 1 row, 660 us at 13) toward the greedy tail (161 / 127 us).
  Branch q3vl-sfused-1 (1edf408 kernels and flag, 157ec26 noise skip); nothing merged.
- What was built, both opt-in (SGLANG_NEURON_SAMPLER_FUSED=1, or a list of shard / pool):
  - one NKI kernel per rank that does the temperature scale, the Gumbel hash noise and the first max in one pass
    (sampling_fused.shard_score_max). It runs in place of the XLA hash, score and first max.
  - one NKI kernel after the all-gather for the top-p keep mask, the second draw and the pick
    (sampling_fused.pool_filter_pick).
- Exactness, measured on device:
  - the shard kernel is bitwise equal to the XLA score and first max on every trial at 1 and 13 rows. On device,
    ScalarE log equals XLA's torch.log bit for bit, and the int32 multiply by an immediate on Vector wraps exactly.
  - the whole sampler at 13 rows with 16 simulated ranks: 0 token differences in 39 draws. The logprobs differ in the
    last bit in 12 cases, because XLA's logsumexp rounds differently in the new graph.
  - the pool kernel is exact on 20 trials each at 1 and 13 rows.
  - end to end, every fused server matched the control: image gate identical, seeded sampled answers 12/12 x 3,
    13/13 forced tool calls, text gate identical.
- Why the top-k stays: the rotational top-256 orders ties by data and layout, not by index, because
  nc_match_replace8 assigns tied indices in reverse within each max8 round. bf16 logits tie often, so any other
  top-k (or a smaller k) changes the kept set when a tie group straddles the boundary. Both top-k passes
  (~100 us each) stay as they are, and they are most of what is left.
- Microbench:
  - shard kernel: ~20 us at 1 row, ~37 us at 13 rows. The XLA hash path alone costs ~430 us.
  - shard-stage graph at 13 rows: 335-367 us down to 224-261 us. At 1 row it is about equal.
  - pool kernel: ~22 us, no faster than the XLA ops it replaces (7-24 us).
  - So the tail moves by about 110 us at 13 rows and by about nothing at 1 row.
- End to end, customer config, one pod on node 59, interleaved, sampled requests (T 0.7, top_p 0.8, top_k 20):
  - 1 stream p50: fused 276.7 / 263.9 / 268.9 / 261.4 / 260.5, shard kernel only 271.4.
    Controls: 260.7 / 267.0 / 261.3. Means 266.3 against 263.0, +1.3%, within the run-to-run spread.
  - 6 streams: fused 140.4-144.2, controls 141.2-143.3.
  - 13 streams p50: fused 102.3-102.9 (six runs), controls 101.2-101.6 (three runs). +1.3%, consistent, and in line
    with ~110 us out of a ~9.9 ms step.
  - The first control ran during a node CPU spike (198 tok/s greedy) and is left out. Node load was 15-170 through
    the other runs, and the late pair (fused 261.4, control 261.3) ran at load ~150.
- Noise skip (157ec26: skip the shard-stage noise when every sampled row is filtered, since the pool draws again)
  failed the decode warm-up in serving. The NKI dynamic loop (register_alloc plus dynamic_range on a [1,1] int32
  flag) breaks the fake-tensor trace with "Invalid attribute value for the key value ... arith.constant
  (std::bad_cast)". Closed by estimate rather than fixed: the noise is ~10-15 us of the 37 us kernel, under 0.2%
  of a step.
- **Refuted** under the +3% line at 1 and at 13 streams. The tail that is left is the two exact top-k passes, the
  all-gather and the launch. Another 3% needs a top-k that keeps the rotational tie order, which no
  index-ordered kernel does.
- Logs in /tmp/trf/joblogs/q3vl-sf-logs (servers, runs, gate dumps) and q3vl-sf-scripts.

### 2026-12-21: where a moderation call's time goes under the customer mix; short-request scheduling (q3vl-modmix-short)

- Question: under the mixed replay (219d8bd: Poisson 1.955 requests/s, chat 40 / image 20 / tool 20 / moderation 20,
  ~6 in flight, cap 13), a moderation call takes 259-267 ms at p50. Split it into measured parts, find the largest
  movable one and test it. Kill line: moderation p50 -20% under the mix, chat decode and first token p50 within 3%.
- Layout: normal server, one 4-device pod on -9 (q3vl-modmix-n). Split serving, prefill and decode pods of 4 devices
  on -72 (q3vl-modmix-p, -d), the full stack (prefill first token, grammar row split on the decode, QWEN3_VL_LOWC_WIDE,
  greedy tail on both). Split control = that stack plus the merged short-request path (SGLANG_NEURON_PD_PREFILL_LOCAL=1,
  balancer `--local-max-tokens 32`, b9aa05b). Plugin q3vl-modmix-short 5119991 / 5a16782 (vision 6a811f0 plus the
  two flags below, off in every control), caches copied from 09ed50d / c1e9a31 and re-stamped. Greedy, the same
  driver, rate and arrival seed as 219d8bd. Every request is tagged for QWEN3_VL_TFT_TRACE and TP0's host trace,
  and the client stamps every chunk. The traces cost ~1% (normal p50 270 against 264-267 untraced).
- How the parts add up: each batch owns the wall time from the previous batch's result to its own result on TP0
  (a prefill shows in the decode step after it, which waits for it). The parts partition arrival to end of stream,
  so they add up exactly. The step count checks it: 20.0 a call (the first token, then 19).

Normal server, 238 calls, 600 s (ms, mean / p50 / p90; e2e 270 at p50):

| part | mean | p50 | p90 |
|---|---|---|---|
| wait for a slot (cap 13) | 27.4 | 0.2 | 0.3 |
| client to scheduler | 13.4 | 9.0 | 16.3 |
| wait behind other prefills / other queue | 0.6 / 1.3 | 0 / 1.2 | 0 / 1.5 |
| own prefill to first token | 54.8 | 52.7 | 54.4 |
| 20 decode steps at the batch's rows | 188.0 | 201.4 | 215.1 |
| decode stalled by other prefills | 29.5 | 0 | 114.3 |
| stream end | 0.1 | 0.1 | 0.1 |

- The decode steps are the bulk: 10 ms a step. The call decodes beside 5-13 other rows. Step p50 by rows, server-wide:
  1: 3.8, 2: 5.0, 3: 5.3, 4: 7.6, 5: 8.8, 6: 8.9, 7: 9.5, 8-13: 10.5-10.8 ms (8-12 pad to the 13-row graph;
  the grammar rows of tool calls lengthen every step from 4 rows up). Alone, a step is 3.76 ms.
- Prefill stalls: 84 of 238 calls are hit (0.53 prefills a call). They cost 29.5 ms on average but 0 at p50, so
  they set p90, not p50.
- Client to scheduler: 9.0 ms against 3.5 alone. HTTP, template and tokenize take 2.5 ms. Handing the request to
  the scheduler takes 6.4 ms p50 (0.7 alone): the scheduler takes in requests only between its steps, and a step is
  ~10 ms (55 ms for a prefill). Its own prefill does not wait for others in practice (queue 1.9 ms mean).

Split serving with the short-request path, 238 calls, 600 s (e2e 136 at p50, p90 275):
- 196 calls (82%) ran whole on the prefill. Their parts at p50: client to scheduler 5.4, queue 1.6, prefill to
  first token 54.4, 20 one-row decode steps 73.2 (3.7 ms a step), end 0.1. Total 135.
- 42 calls (18%) arrived while a prefill was outstanding and took the split path, at 284 ms p50. Their parts: queue
  behind other prefills 8.1, prefill to first token 61.0, hand-off 7.7, 20 decode steps at 2-6 rows 182.0. These calls
  are the p90.
- Split before the short-request path (219d8bd): 261 ms p50. Merging that path is what moved split p50 (-48%).

- Largest movable parts. Decode steps at the batch's rows are not movable by scheduling on one server: a short call
  must step with every running row, or slow them all down. Prefill stalls (normal, 29.5 ms mean) and the 18% split
  fallbacks (split) both move p90 only. Priority for short prefills has nothing to take: queue 0.6 ms (normal),
  1.6 (split). Two changes, opt-in, default off:
  - Normal server: SGLANG_NEURON_SHORT_FIRST=32 puts requests with max_new_tokens <= 32 first in the waiting queue.
    SGLANG_NEURON_SHORT_HOLD_MS=200 holds a long prefill back while a short request decodes, for at most 200 ms a
    stretch, and never for a waiting short request or a chunked prefill
    (sglang_patches/short_request_first.py).
  - Split: balancer `--local-max-outstanding 1` sends a short request to the prefill alone when at most one prefill
    or local run is outstanding, not only when none is. It then waits there behind that one, instead of taking
    the hand-off and a 6-row decode.

A/B, 300 s runs, control and candidate alternated in the same pods (the 600 s control cut to its first 300 s
counted as control 1). Cells p50 / p90:

| run | mod e2e ms | chat first token ms | chat tok/s | tool tok/s |
|---|---|---|---|---|
| split control 1 / 2 / 3 | 135/273, 135/291, 136/289 | 84/116, 84/114, 84/119 | 116.9, 117.3, 119.0 | 114.7, 111.0, 111.4 |
| split local-max-outstanding 1, runs 1 / 2 | 134/157, 134/163 | 84/123, 85/123 | 123.0, 121.1 | 115.0, 114.0 |
| normal control 1 / 2 / 3 | 270/377, 267/327, 277/350 | 80/117, 79/109, 83/115 | 89.0, 96.8, 90.0 | 87.5, 93.9, 88.6 |
| normal short first + hold, runs 1 / 2 | 265/314, 265/321 | 81/134, 81/133 | 94.1, 92.3 | 89.9, 90.4 |

- Split, local-max-outstanding 1: 110 of 111 short requests ran local, against 91-92 in the controls.
  - Moderation p50 -1%. Below the 20% line: p50 calls were already local.
  - Moderation p90 -44% (160 against 273-291 ms). p99 223-231 against 352-362.
  - Chat decode +3-4% at p50 (fewer rows on the decode server), first token p50 +0-1 ms, chat first token p90
    +4-9 ms.
  - Split of its calls at p50: queue behind other prefills 1.6 (p90 8.6-9.9), prefill 54.0, local decode 72.0;
    total 134; p90 171.
  - Gates through the candidate balancer, compared with the control balancer: image 3 cold runs identical,
    text 4/4, constrained 13/13.
  - Moderation sent alone and right behind a chat prefill: 8/8 identical on the repeat. On the first pass, the first
    two answers sent alone (the control's path) differed from every later answer of the same prompts. That is a
    cold-start difference on the local path, not this change's waiting path.
- Normal, short first + hold:
  - Moderation p50 -1..4% (265, 265 against 267-277). p90 -2..17% (314-321 against 327-377).
  - Chat first token p90 +15-22% (133-134 against 109-117), images 128-159 against 98-100: a long prefill waits
    up to 200 ms behind a short call.
  - Decode inside control noise (89.0-96.8). Image gate and text 4/4 identical.
  - Constrained answers on each fresh start: candidate run 1 13/13 identical to controls 2 and 3. Candidate run 2
    11/13 against them, which fails the gate. The reference control, taken on the long-running server, differs
    from every fresh start by 1 of 13.
- **Refuted under the kill line.** Neither change moves moderation p50 20%: at p50 the call meets no prefill stall,
  no queue and no hand-off.
  - The split balancer change is a clean tail win (p90 -44%, chat decode +3%, gates pass) and is left on fork
    branch q3vl-modmix-short 5a16782, not merged.
  - The normal-server hold costs chat first-token p90 for a p90-only gain; not worth it.
- What is left to 115 ms at p50:
  - Split (134 ms): prefill 54 (the moderation prefill bucket, another helper's work), 20 local steps at 3.6 ms
    (sampler tail, speculative decoding), intake ~5.
  - Normal (265-270 ms): the 20 steps at 5-13 rows (~200 ms). Only fewer rows beside the call (the split path) or
    cheaper grammar rows move them.
- The ~10 s slow stretch in the 219d8bd split greedy run (35-55 tok/s a stream, 13 rows):
  - What the old logs show: the decode logged 40 steps a line about once a second at 13 rows, i.e. ~25 ms a step
    against ~11 normally, from 18:30:20 to 18:30:35 UTC.
  - It was not a recompile (no new graph), not an error and not a retraction.
  - The burst's KV transfers ran at 2.0-2.1 GB/s a rank against 4.1 in the rest of the run, with prefill forward
    durations of 100-122 ms against ~80. So the prefill and the decode slowed together.
  - That run's pods were on -9, which also hosts another session's 8-device training job.
  - The same arrival sequence on -72 (this run, burst at 376-392 s) kept every stream at 104+ tok/s (normal server
    on -9: 81+).
  - Not reproduced: a node-level stall on -9 that hit both servers at once, not a property of the arrival burst.
    The short-request path also changes what the decode carries in that burst, so this is not a clean repeat.
- Logs: /tmp/trf/joblogs/q3vl-modmix-logs (replay JSON with per-chunk stamps, TP0 host and tft traces of the traced
  controls, split joins), scripts in q3vl-modmix-scripts (mix_replay.py with rids and stamps, modsplit.py,
  abtable.py, localwait_gate.py, start/stop/sequence scripts).

### 2026-12-21: the ~10 s slow stretch on split serving was the node, not the code (closed by evidence, no fix)

- Question: in the 219d8bd split greedy replay (node -9, prefill and decode servers of 4 chips each), every stream
  fell to 35-55 tok/s for ~12 s after a burst (10 arrivals in 3 s, 5 of them images). Which side stalled, and why?
- What the saved logs show (q3vl-mix-logs):
  - Decode, 18:30:23-18:30:35 UTC: 17-35 ms a step at 10-13 rows, against ~11 ms at 13 rows elsewhere in the same run.
  - The prefill slowed at the same time: forward plus KV send 116 ms p50 for a 1232-token chat (75 elsewhere), KV
    send 0.2-2.7 GB/s a rank against ~4, bootstrap 19 ms against 6.5.
  - The balancer's own timings were normal (parse 0.1 ms, send to the prefill 0.3, to the decode 0.5).
  - No error, retraction or new graph. Program-switch fences ran at their usual rate and cost (~1 ms each).
  - Smaller slow patches at 18:29:24 and 18:29:52 in the same run, and at 18:38:57 in the sampled run on the same pods.
  - The same arrival sequence on -72 kept every stream at 104 tok/s or more (the moderation helper's run, section above).
- Node -9's root volume (xvda), from CloudWatch, 1-minute sums (/tmp/trf/joblogs/q3vl-pdstall-cloudwatch.txt):

| UTC | written MB | write ops | read MB | our slow patch |
|---|---|---|---|---|
| 18:24-18:28 | 10-11 a minute | 130-190 | 0 | none |
| 18:29 | 29 | 1742 | 35 | 18:29:24, 18:29:52 |
| 18:30 | 297 | 9139 | 0 | 18:30:23-35 (the 10 s stretch) |
| 18:31 | 298 | 10059 | 0.1 | steps back to 9-12 ms from 18:30:36 |
| 18:32 | 53 | 1204 | 0 | none |
| 18:33-18:38 | 8-12 a minute | 130-200 | 0 | none |
| 18:39 | 71 | 4106 | 37 | 18:38:57 (sampled run) |
| 18:40 | 46 | 2677 | 0 | none |

- Our servers write a few MB of logs in total, so the bursts are another process on the node: the reads followed by
  ~10 k writes a minute look like a pod setting up (image unpack, pip install, model copy). The 18:39 one lines up
  with the q3vl-spec-e3c pod starting on -9. The 18:29 one could not be named: Kubernetes events are kept for about
  an hour and the cluster has no audit logs. -9 also hosted another session's 8-device training job (its pods were
  deleted and recreated at 20:45-20:52). The 5-minute instance CPU average was 70-80% from 18:20 to 18:35, too
  coarse to show a 12 s burst. Today -9 also reports throughput warnings on that disk (20:48, 20:58) and excess
  zombie processes.
- Root cause: host contention from another pod on the same node, at the moment both servers needed host time. A
  decode step with grammar rows does not overlap the next one, so its host path is exposed. Both servers and the KV
  send slowed together, and the same arrivals on another node did not slow. Not reproduced with 8 devices (the
  coordinator's call: the evidence is enough, and the devices are better spent elsewhere). No code change and no flag.
- Ops note: keep a serving replica's host free of other pods starting up or doing setup work: no new pods, image
  pulls, pip installs or model copies on that node during timed or customer traffic. This is the one-timed-job-per-node
  rule extended from timed benches to serving.
- Ready if it recurs: /tmp/trf/joblogs/q3vl-pdstall-scripts has the full-stack split pods and servers (start.sh: prefill
  first token, local path with `--local-max-tokens 32`, scheduler host trace on TP0 and TP15), mix_replay.py with
  per-chunk stamps, a fixed prompt set and an image burst option, stall_scan.py (gaps over 1 s and slow seconds),
  ht_steps.py (per-second decode steps from the host trace) and hostmon.py (node-wide load, CPU busy, CPU pressure,
  disk writes and EFA counters a second, with our processes' CPU and involuntary switches).

### 2026-12-21: packed prefill for bursts (SGLANG_NEURON_PREFILL_PACK, q3vl-pack-a cca477d): -23% text, -18% image, not byte-equal

- Question: when 13 requests arrive together, can several of them share one prefill forward and take 20% or more
  off the burst's mean first token, with no 1-stream regression?
- Why one request per prefill today: general_plugin._one_request_per_prefill (AROUND PrefillAdder.add_one_req)
  refuses every request after a pass's first. SGLang's batch prefill is not turned off by a flag; that hook does it, and
  graph_runner.build_model_inputs asserts one request. The prefill graph takes one [1, W] block table, one [1, 1]
  prior, one LM-head row. nkilib attention_segmented_cte attends one sequence a call, with no varlen or block-diagonal
  mask. Everything else in the graph is token-wise: the embedding, QKV with its KV writes at each token's slot, norms,
  MoE routing, the SP collectives and M-RoPE.
- Built (opt-in, default off; fork branch q3vl-pack-a, cca477d): SGLANG_NEURON_PREFILL_PACK=K takes up to K waiting
  requests that each fit one segment whole. SGLANG_NEURON_PREFILL_PACK_SEGMENT=S sets the segment (default the chunk;
  1536 uses 512-token prior tiles). The graph is k x S tokens for k = 2..K. Request j sits at the start of segment j.
  The attention runs once per segment over that request's table row and prior. The MoE real-token mask comes from the
  slots (padding sits inside the token axis). Each request's image rows are joined in the graph, with its index offset
  by its block. There is one LM-head and sampler row per request. A pass with one request runs today's graphs.
- Device finding: in one graph, a torch.cat of two attention-kernel outputs gives back the first segment's rows wrong
  (rel. RMS 1.27 against 0.003; scripts/packattn_check.py). The two outputs returned separately are exact, and so is a
  cat after each segment's output projection, which the plugin now does.
- Microbench (normal 4-chip server on -95, first token after the request that ran alone): one 2048 prefill ~67 ms. A
  pack takes +94 ms for 2 x 2048, +112 for 3 x 2048, +139 for 4 x 2048 and +128 for 4 x 1536, so about 32-35 ms a
  request against ~55-60 alone.
- Rows are not byte-equal. The burst's first request runs alone and is byte-equal. Packed requests' first-token logprob
  differs by 0.008-0.33, and the answer read from the packed KV differs. Cause: the row-to-rank split of the SP
  reduce-scatter and the hybrid MoE block layout both follow the token count, so the sums round in another order.
  Against CPU fp32 (/refs, the 4 text prompts, prefill packed, answer decoded alone over its KV):
  - first-token |dlogprob|: packed 0.0015-0.22, alone 0-0.22. Same size.
  - answers: code_review, tool_call and summary agree with fp32 for as many tokens as alone does. support_chat, whose
    fp32 margin is 0.18 at its first token, diverges at token 0 or 31 instead of matching all 128.
  - 13 distinct prompts sent at once, answers identical to each alone: 5/13 and 5/13 packed, against 9, 7, 6 and 9 of
    13 on the controls, where only the batched decode differs.
- A/B, same pod, plugin cca477d (control: same commit, flag unset). Two control servers and one candidate server
  (PACK=4, SEGMENT=1536), plus an earlier candidate at 75374d6 (PACK=4, segment 2048). 4 bursts a point per pass,
  scripts burst.py and ab.sh:
  - 13 text requests at once, mean first token: control 410.4 / 413.0 / 414.1 / 413.9; 4 x 1536: 314.8 / 313.6 /
    318.7 (-23.5%); 4 x 2048: 338.6 / 341.7 (-17%). Last request 750 -> 466-477.
  - 13 image requests at once: control 494.2 / 495.9 / 498.7 / 490.2; 4 x 1536: 381.0 / 401.4 / 436.6 (-17.9%, spread
    373-486); 4 x 2048: 447.1 / 416.6. Last request 825 -> 523-581. Each image's tower still runs alone (~10 ms).
  - 2 at once: no change (the first arrives alone, so nothing packs). 4 at once: mean unchanged (157 vs 155-160), last
    185 vs 242-246.
  - 1 stream: chat first token 75-77 vs 74-77 ms at 263-265 vs 261-266 tok/s; moderation 128-137 vs 128-129 ms; image
    83-87 vs 83-87 ms. No regression.
  - Gates (sequential, so nothing packs): image gate PASS, text greedy 4/4 identical, 13/13 constrained identical.
- Verdict: text passes the 20% line; image misses it at -18% (noisy). Neither is byte-equal. **Not merged.** It waits
  for the teacher-forced CPU fp32 gate in burst mode (packed arm against the control arm). If it passes, image can still
  gain from the tower calls leaving the path, and split serving is the same prefill path. A varlen kernel (no segment
  padding) would pack 3 x 1.2k into 4096.
- Logs /tmp/trf/joblogs/q3vl-pack-logs (servers, ab_*, gate_*, bg_*, pf32_*, pc2_*), scripts in
  /tmp/trf/joblogs/q3vl-pack-scripts.

### 2026-12-21: prefill attention and router split; the token-to-expert mapping in one kernel (SGLANG_NEURON_MOE_BLOCK_MAP, merged 3cdb82c, default off)

- Microbench of one rank (TP16 shapes: 2 query heads, 1 KV head, 8 local experts), 8 layers chained, device time
  from the profile. Ceilings use the measured matmul rate (~44.5 TFLOP/s bf16 per physical core).
- Attention at 1024 tokens, 197 us a layer:
  - flash kernel (segmented 33 + attention_cte 23 + semaphore-only 51 + idle 16) ~120 us, against a ceiling of ~10;
  - QKV with norms and RoPE (already fused in qkv_cte) 32 us, against 24;
  - output projection ~9 us, against 12.
  - The flash kernel is the largest gap, ~110 us a layer. Its fix is plain attention_cte on the chunk's own K and V
    when no prior is cached: 127 against 201 us a layer at 1024, 225 against 282 at 2048. That is -3.6 / -2.7 ms a
    prefill. It is not byte-equal (rel. RMS 0.2% after 8 layers), and it needs a second prefill program per bucket
    for prefix-cached prompts; extra programs have crashed warmup before. Not built.
- Router and mapping at 1024 (2048), us a layer:
  - router matmul and softmax 9.8 (14.7), ceiling ~6 (12);
  - top-k 5.1 (7.4) and affinities 3.9 (4.9);
  - find_nonzero_indices 8.8 (22.0), cumsum, block_to_expert and conditions 28.9 (37.3), indexed_flatten 10.4 (12.2);
  - idle and semaphores between these calls 38.6 (57.3).
  - The mapping's ceiling is ~5 us: one GpSimd nonzero_with_count compacts all 8 experts at once.
- Build (fork branch q3vl-pfar-map, sglang_neuron/ops/moe/block_map.py): one NKI kernel on one core does the work.
  - One nonzero_with_count over the 8 experts.
  - Block counts and first blocks from a triangular matmul.
  - Each block's 256 token slots gathered from the experts' lists by one indirect DMA.
  - block_to_expert and the conditions computed in the same kernel.
  - An earlier form that wrote the lists in order, each over the last one's tail, spent 29 us in 8 serialized DMAs.
- Microbench: mapping byte-equal to build_blockwise_mapping on 10 routings. These cover uniform, two hot experts,
  every token on one expert, an empty rank, empty experts, and 512 / 1024 / 2048 tokens. Router and mapping
  132 -> 79 us a layer at 1024, 183 -> 108 at 2048 (about -2.5 / -3.6 ms a prefill).
- End to end, node 59, customer settings, one server at a time, first token at 1 stream (12 requests a run, medians):

  | run | chat | moderation | image |
  |---|---|---|---|
  | controls (4) | 76.8 / 77.3 / 76.0 / 76.3 | 58.8 / 59.3 / 59.0 / 58.9 | 85.8 / 83.8 / 82.8 / 83.1 |
  | candidate (3) | 72.3 / 76.8 / 70.8 | 54.3 / 57.7 / 52.4 | 77.6 / 85.2 / 76.0 |

  - Median of runs: chat -4.3 ms, moderation -4.6, image -6.6.
  - A fourth candidate run (79.3 / 64.7 / 88.6) is left out: its moderation end to end rose 126 -> 158 ms. That
    slowed decode too, which the change does not touch, while another pod started on the node.
  - Host trace, traced pair, prefill launch to result: chat 67.9 -> 64.0 ms, moderation 52.3 -> 47.4, image
    66.5 -> 61.9.
- Gates on every candidate and control: image gate identical (3 cold runs and the cached prefix), 4/4 greedy text
  answers identical, 13/13 forced tool calls identical.
- **Win** over the 3 ms line on moderation and image, and over 2 ms on chat. Merged into fork vision 3cdb82c with
  the flag default off. It is listed, commented, in the qwen3-vl job yaml (cbff270).
- Left: flash attention for fresh prefills (above), and the router's XLA top-k and affinities (~10 us a layer).
  These could move into the kernel, but the fp32 sum order of the top-8 weights would have to match XLA's to stay
  byte-equal.
- Logs in /tmp/trf/joblogs/q3vl-pfar-logs (microbench and profile logs; b/ has the A/B: ab_*, ttft_*, gate_*,
  tr_mapd and tr_ctld host traces) and /tmp/trf/joblogs/q3vl-pfar-scripts (pfar_bench.py, map_test.py, pq_own.py,
  pf_dev.py, pod_b.yaml, seq_ab.sh).

### 2026-12-21: the 13-row expert kernel stack, overflow spacing + residual add + bf16 output (merged 2ff94de, default off, +4.6% at 13 streams)

The stack: QWEN3_VL_LOWC_OVSTEP=1 (from the 13-row profile entry above) with the 6-row helper's QWEN3_VL_LOWC_RESID=1
and QWEN3_VL_MOE_LOWC_OUT_BF16=1 (q3vl-r6-resid). It ran on branch q3vl-e13-stack, one pod on node 9, beside a
training pod. Node load (1-minute loadavg) went from 22 to 600 during the runs; it is logged next to each run.

Microbench (one rank, 8 chained layers, 13 rows; sha256 of every flag identical to the control):
- control 60.46 / 60.43 us a layer; OVSTEP=1 57.67.
- Router weights on the Scalar queue (QWEN3_VL_LOWC_RWQ=a): 58.12, slower. Dropped.
- Two flags did not compile, so they were dropped and reverted:
  - exchanging only the other core's half rows (XCH26): sendrecv needs a partition start of 0/32/64/96, and this
    one starts at 13;
  - the affinity chain on GpSimd (AFFQ): scalar_tensor_tensor takes no engine argument.
- 6 rows, everything on: 44.59 vs 44.70.

End to end, one normal 4-chip server (customer config), control and candidate strictly alternating in one pod:

| run | node load at start | 13-row step | 13 streams | 6 streams | 1 stream (tok/s) |
|---|---|---|---|---|---|
| control 1 | 100 | 8.56 ms | 100.6 | 136.4 | 250.6 |
| stack 1 | 125 | 8.24 | 105.3 | 145.8 | 267.4 |
| control 2 | 28 to 600 | 8.55 | 100.4 | 141.7 | 264.6 |
| stack 2 | 115 | 8.21 | 105.0 | 144.6 | 263.5 |

- 13 streams +4.6% in both pairs, just under the +5% line. 6 streams +2% in the second pair (the first pair's +7% is
  partly load). 1 stream is flat: the first control ran while the node was busiest.
- Gates: the image gate (3 cold runs, 67 tokens) and greedy text 4/4 were identical in every run.
- Forced tool calls: the first stack run gave 12/13. One forced call ("tool" 3) diverged about 30 tokens in
  ("multiple critical" vs "key operational").
- Determinism check, one server each, all gates rerun: stack 3 more times, 13/13 each; control twice, 12/13 then 13/13.
- The control's miss is on the same call, with a byte-identical alternate answer. So this is a near-tie in the
  shared path that flips run to run without the flags: 1 run in 4 for the control, 1 in 5 for the stack. It is
  not a numeric change from the stack.
- Verdict: exact against the control on these prompts. Merged into vision 2ff94de with all three flags off, and
  listed commented in the qwen3-vl vision job yaml (09adbe7).
  - Kept on purpose although under the +5% line: about +4.6% at 13 streams, with no cost at 1 and 6.
  - QWEN3_VL_LOWC_WIDE refuses OUT_BF16, so the three flags do not go with WIDE.
- The refuted opt-ins from the profile entry also ride along, default off: DYN, FIRST, TSO and OVAT.
- Logs: /tmp/trf/joblogs/q3vl-e13-logs/stk (ab_*, gate_*, g13_*, cache/e13stk/summary.txt and det.txt).
  Scripts: /tmp/trf/joblogs/q3vl-e13-scripts (run_stack.sh, run_stack_e2e.sh, det.sh, tt.py; tt.py is an unrun
  teacher-forced scorer for the 13 constrained answers).

### 2026-12-21: teacher-forced fp32 gate for the 1536 prefill bucket and for packed multi-request prefill

- Question: the 1536 prefill graph (SGLANG_NEURON_PREFILL_EXTRA_BUCKETS=1536, q3vl-mpf-bucket b69a777) and packed
  prefill (SGLANG_NEURON_PREFILL_PACK=4, SGLANG_NEURON_PREFILL_PACK_SEGMENT=1536, q3vl-pack-a cca477d) both change
  greedy answers at near-ties. Is either one no worse than control against the CPU fp32 reference?
- Layout: one 4-device pod on -95 (moved off -22 for the training run). Every arm is compiled fresh with
  SGLANG_NEURON_MAX_TOP_LOGPROBS=20 (cache dir <commit>-tl20) and runs on the customer config with chunk 2048. The
  arms, one after another: control vision 8385125, 1536 (b69a777), packed control (cca477d, flags unset), packed
  (cca477d). Scripts in /tmp/trf/joblogs/q3vl-mpf-scripts (tg.sh, tgburst.py, paired.py, pairedb.py,
  g13valid.py, seq.sh), logs in q3vl-mpf-tg-logs.
- References: the four ~1.2k-token text prompts of the 2026-12-19 gate and a new CPU fp32 reference for the image
  prompt at the served 512x288 size. The old one was at 512x512, so it would not match the server. The new one is
  image_cat_512x295_512x288, 67 tokens; it was made on a CPU-only pod with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and
  8 threads. 418 tokens in all.
- Two ways of running the gate:
  - Alone: sglang_vision_client.py teacher, one segment at a time, cache flushed.
  - Burst (tgburst.py): each round flushes the cache, sends a blocker, then the next segment of every unfinished prompt
    together with fillers, 13 requests at once. The packed server packed them: 9 prefills of 4 requests, 2 of 3 and
    2 of 2; the packed control had none.
- Teacher-forced top-1 agreement and cross-entropy (CE) per token. "Paired" is the 1536 or packed arm's CE minus its
  control's, token by token, with a bootstrap 95% interval:

| arm | alone top-1 | alone CE | burst top-1 | burst CE |
|---|---|---|---|---|
| control 8385125 | 417/418 | 0.1547 | 415/418 | 0.1547 |
| 1536 | 414/418 | 0.1563 (paired +0.0016, -0.0032..+0.0064) | 416/418 | 0.1554 (paired +0.0008, -0.0040..+0.0052) |
| packed control cca477d | 417/418 | 0.1547 | 417/418 | 0.1538 |
| packed | 417/418 (identical: nothing packs alone) | 0.1547 | 415/418 | 0.1552 (paired +0.0014, -0.0037..+0.0063) |

  - Noise floor: the two controls under the same burst differ by -0.0009 (-0.0042..+0.0024), with top-1 at 415 and
    417. Alone they are identical.
  - 1536's three extra disagreements alone are near-ties: image token 8 '-fr' -> ' sunglasses' (server -0.86, reference
    -0.98), image token 21 ' sandy' -> ' beach' (both -0.865), code_review token 42 (-0.54 against -0.91).
- The 13 forced tool calls (gate13s, sequential, so the packed arm does not pack them). Invalid means not JSON with
  the required keys and types:
  - control 8385125: 3 invalid, 2 of them empty '{}' (non-strict tool mode);
  - packed control: 2 invalid (1 empty);
  - 1536: 1 invalid, no empty one; strict call 3 ran into the 800-token cap and closed without score and escalate;
  - packed: 4 invalid (2 empty).
  - The bad answers in control are non-strict tool calls. SGLANG_NEURON_TOOL_ARGS_WS=1 (in the job yaml, commented)
    fixes those, but it is not part of this config.
- pack_fp32.py (four text prompts, 4 at once after a blocker, against fp32), alone runs 1 and 2 against packed runs 1
  and 2:
  - first-token |dlp|: support_chat 0.22 alone, 0.009 and 0.067 packed; code_review 0.056 alone, 0.021 and 0.040
    packed;
  - code_review answer equal to fp32 for 42/128 tokens alone, 3 and 61 packed;
  - the other three answers equal fp32 to the end in every run.
- **Verdict, by the stated rule (no worse than control on both top-1 and CE, every tool call valid): neither passes.**
  - 1536: alone top-1 414 against 417 and CE +0.0016; one truncated strict tool call. Under the burst it is no worse.
  - Packed: burst top-1 415 against 417 and CE +0.0014; 4 invalid tool calls against 2.
  - Both gaps are inside the bootstrap interval and inside the control-to-control spread under the same burst. On
    accuracy they are a tie with control, not a loss.
  - Nothing merged, and nothing added to the job yaml. The decision is open: either accept "within the control's own
    spread" as the rule, or rerun with SGLANG_NEURON_TOOL_ARGS_WS=1 and more prompts to tighten the interval.

### 2026-12-21: prefill expert block head and tail; pipelined 256-token blocks (q3vl-pfgat-b128 48d9cd4, passes the kernel line, end to end inside noise)

- Question: each shipped expert block starts with ~11 us of serial index loads and gathers on GpSimd and ends with a
  ~9.6 us exchange, store and barrier tail. Can these be overlapped or removed for 3 ms off the busiest rank's chat
  prefill?
- Why the earlier prefetch of the next block (q3vl-pfk-expert mode 2, 128-token blocks) gave nothing. Profiles of
  mode 1 and mode 2 at fill 64:
  - Every iteration of the block loop ends with a DRAIN and semaphore waits on every engine. Whatever a block
    issues must land before the next block starts, so work can only overlap inside one iteration.
  - In mode 2 the head is hidden: the transposes start at 0.4 us instead of ~8.6. But the next block's weights can
    only load once this block's gate/up matmuls free the tiles. They run from 8.9 to 25.9 us at ~270 GB/s, and with
    the drain they end the block at 28.9 us.
  - Per block mode 2 saves 2.8 us (31.8 -> 29.0). It looked like nothing because the totals at 1024 include the
    loop's setup.
  - So the limit is the weight stream plus the drain at each block's end, not a queue conflict. GpSimd's serial
    chain (8 software-DGE DMAs and the exchange a block) matters only inside an iteration.
- Builds, all opt-in, on fork branch q3vl-pfgat-b128. Microbench as before (one logical core, T 2048 / 1232 real),
  per-block cost at fill 64 / 256, shipped 40.9 / 42.9 us. Every variant was byte-equal to the shipped kernel.

  | variant | us a block |
  |---|---|
  | index and expert loads on a hardware queue (SGLANG_NEURON_MOE_HYBRID_IDX_HWDGE=1 / 2 on Scalar) | 40.0 / 42.0; 37.3 / 42.0 |
  | old rows and affinities gathered for the core's own half only (SGLANG_NEURON_MOE_HYBRID_OWN_ROWS) | 40.2 / 42.6 |
  | pipelined 128-token block (mode 2); with contiguous gate/up (GU_CONTIG) | 28.7; 25.9 (no weights: 20.5) |
  | pipelined loop on 256-token blocks (SGLANG_NEURON_MOE_HYBRID_B128=3) | 35.2 / 36.4 |
  | + no per-block barrier (SGLANG_NEURON_MOE_B128_NOBAR) | 35.4 / 36.0 |
  | + index loads on Scalar | 34.5 / 33.9 |
  | + two blocks a loop iteration (SGLANG_NEURON_MOE_B128_UNROLL2) | 32.2 / 32.8 |
  | all of the above with contiguous gate/up | 29.1 / 31.0 |
  | second block of a pair in a 0/1-trip loop (skip on odd counts) | 39.0 / 39.4 |

  - Mode 3 runs the rotated loop on two 128-row tiles a block. The cores swap hidden halves, as on the 128-token
    blocks.
  - Dropping the barrier is byte-equal: each core reads and writes only its own hidden half. It saves nothing,
    because the drain still orders the blocks.
  - Two blocks in one iteration overlap block A's exchange and store with block B's compute.
  - The 0/1-trip guard drains like the loop's own end, so it was dropped. An odd count instead runs one empty block,
    which loads and stores nothing.
- Real routing: the per-rank bench of 48 layers x 16 ranks on the measured routing (rank_bench.py, every output
  fingerprinted). Final flag set: B128=3, UNROLL2, NOBAR, IDX_HWDGE=2, GU_CONTIG.
  - Outputs byte-equal in all 2304 layer-rank runs, in both runs.
  - Busiest-rank sum, two runs each: chat 34.9 -> 31.7 / 31.2 ms (-3.1 / -3.7), moderation -2.6 / -4.0, image
    -3.3 / -3.0. Control against control: +0.04 / +0.20 / -0.41.
  - The per-block slope drops 36 -> 25 us (chat). Each call's fixed part rises ~40-90 us: the loop setup and the
    empty block on odd counts.
  - **Passes** the 3 ms line on chat, at the line.
- End to end: a normal 4-chip server, customer settings, plugin q3vl-pfgat-ab 0fc3876 (vision + the branch).
  1-stream first token, cache flushed before each request, 3 x 4 runs per kind (the last two arms 5 x 4).
  Medians in ms:

  | arm (in run order) | chat | moderation | image |
  |---|---|---|---|
  | control 1 | 77.1 | 58.2 | 83.4 |
  | test 1 | 66.8 | 50.7 | 74.3 |
  | control 2 | 73.1 | 54.7 | 79.4 |
  | test 2 | 72.6 | 55.7 | 79.9 |
  | control 3 | 74.0 | 56.3 | 80.6 |
  | test 3 | 72.4 | 56.9 | 80.6 |

  - Median of the arms: chat -1.4 ms, moderation -0.6, image -0.7. Test 1 alone read -6 to -10. Same-flag arms
    spread 4-6 ms.
  - Gates:
    - image identical in every arm (67 tokens);
    - greedy text 4/4;
    - constrained answers 13/13 against the adjacent control. Control 2 and the first test arm each matched
      control 1 on 12/13, on the same strict answer: run-to-run noise.
  - A serve-window device profile of both arms was taken to pin the prefill device time. It was not read: the trace
    spans two graphs and neuron-explorer takes only one NEFF.
- **Not merged.** The kernel passes its line, but the first-token gain is not shown beyond the noise between arms.
  Before any merge, the serving prefill device time should be measured per graph (one graph a profile window).
  The code stays on fork branches q3vl-pfgat-b128 (kernel) and q3vl-pfgat-ab (merged onto vision, flags off by
  default, the flags registered in env_registry).
- Left movable: the ~11 us GpSimd head and ~10 us tail now overlap only within a pair. What remains is the drain at
  each loop end and the single-buffered weights (the next block's gate/up can only load after this block's gate/up).
- Logs in /tmp/trf/joblogs/q3vl-pfgat-logs (fb_* microbench, it_m2 / it_m3 / it_m3gc profile splits, rank_* and
  rk_cmp*.txt real routing, ab_ / gate_ / ttft_ / g13_ end to end) and /tmp/trf/joblogs/q3vl-pfgat-scripts.


#### 2026-12-22: host-traced prefill times on BLOCK_MAP (interim; cut short, 3 control and 2 test servers)

- Method as the token-to-expert mapping's traced pair: `SGLANG_NEURON_HOST_TRACE` on every server, the prefill's
  launch start to its result end per prompt, median of 8 a server (ttft_ab.py, 2 rounds of 4 a kind). One pod on node
  95, one server at a time, control and test alternating, both on SGLANG_NEURON_MOE_BLOCK_MAP=1.
  Plugin q3vl-pfgat-ab 307e820 (fork vision merged in; the block mapping kernel feeds the pipelined 256-token loop).
- Test flags: SGLANG_NEURON_MOE_HYBRID_B128=3, B128_UNROLL2=1, B128_NOBAR=1, HYBRID_IDX_HWDGE=2, HYBRID_GU_CONTIG=1.
- Traced prefill ms (chat 1236 / moderation 536 / image 1142 tokens), in run order:
  - first control 65.3 / 50.2 / 65.1; first test 62.4 / 47.8 / 61.7;
  - second control 63.0 / 46.8 / 61.4; second test 63.0 / 47.4 / 62.5;
  - third control 65.0 / 50.2 / 65.0.
  - Median of servers: chat 65.0 -> 62.7 (-2.3), moderation 50.2 -> 47.6 (-2.6), image 65.0 -> 62.1 (-2.9).
  - But the controls spread 2.3-3.7 ms, and the second control is as fast as both tests. The gap is not beyond the
    control spread with these servers.
- First token medians (client, same servers): controls chat 72.4 / 69.6 / 71.6, tests 68.9 / 70.8.
- Gates, first test against the first control: image identical (67 tokens), text 4/4, constrained 11/13. Greedy;
  the two different answers are an argument wording and a control answer of `{}`. No control-against-control
  constrained run was made this time (an earlier pair matched 12/13).
- Cut short: node 95's devices were needed for training after the third control. The other 3 control and 4 test
  servers did not run. No verdict yet; nothing merged.
- Logs in /tmp/trf/joblogs/q3vl-pfgat-logs/t (tr_* host traces, ttft_*, gate_*, g13_*, ab_*, srv_*.tail);
  scripts ab_tr.sh, seq_tr.sh, seq_tail.sh, trsplit.py in /tmp/trf/joblogs/q3vl-pfgat-scripts.


#### 2026-12-22: host-traced A/B on node 72, three arms, 6+6+4 servers (**win, merged cbc44b2, default off**)

- One pod, all 16 devices of node 72 in one claim (template q3vl-pfgat-lnc2-16, since deleted), four 4-device groups.
  Plugin q3vl-pfgat-fresh 4ba2d74: q3vl-pfgat-ab plus q3vl-pfatt-skip a27e03b. Every arm on
  SGLANG_NEURON_MOE_BLOCK_MAP=1 with its own compile cache.
- Arms: control; the rework (HYBRID_B128=3, B128_UNROLL2=1, B128_NOBAR=1, HYBRID_IDX_HWDGE=2, HYBRID_GU_CONTIG=1);
  the rework plus SGLANG_NEURON_PREFILL_ATTN_FRESH=1.
- Timing: four servers start together, then each is timed alone while the others sit idle. Arms rotate over the
  groups. Host trace, prefill launch start to result end, median of 8 a server; then a prefix-cache case: a 1336-token
  prompt, then a full hit (1280 cached, 45 new) and a partial prior (896 cached, 340 new), 4 rounds.
- Traced prefill, median of servers (min-max), ms:

  | case | control (6) | rework (6) | rework + ATTN_FRESH (4) |
  |---|---|---|---|
  | chat 1238 | 65.4 (65.2-65.6) | 61.3 (61.1-61.8) | 58.7 (58.6-58.7) |
  | moderation 538 | 49.3 (49.2-49.5) | 46.4 (46.3-46.6) | 43.8 (43.7-43.9) |
  | image 1144 | 63.7 (63.5-63.9) | 60.3 (60.1-60.5) | 57.5 (57.1-57.5) |
  | full hit, 45 new | 46.1 (45.9-46.4) | 44.5 (44.1-44.6) | 44.6 (44.5-44.9) |
  | partial prior, 340 new | 45.6 (45.2-45.8) | 43.4 (43.3-43.5) | 43.2 (43.2-43.8) |

  - Rework: chat -4.1, moderation -2.9, image -3.4 ms; no overlap with the controls, whose spread is 0.4 ms.
  - ATTN_FRESH adds -2.6 / -2.6 / -2.8 ms. The partial prior is not slower (43.2 vs 43.4): the active segment's
    second pass did not show at 340 new tokens.
  - Client first token at 1 stream, medians: chat 73.1 / 68.5 / 66.2, moderation 55.0 / 52.2 / 49.7, image
    79.1 / 75.3 / 72.5 ms.
- Gates on every arm against control: image identical (67 tokens, 3 cold runs, cached prefix), text 4/4, 13 forced
  tool calls 13/13 identical. Teacher-forced fp32 (SGLANG_NEURON_MAX_TOP_LOGPROBS=20 servers): 417/418, CE 0.1547 on
  all three, per-token difference exactly 0 over 418 tokens. Prefix-cache answers identical on all 19 servers.
- The node 95 interim above was a noisy node (load ~40, one fast control); node 72 alone gave a 0.4 ms control spread.
- **Merged** q3vl-pfgat-ab into fork vision as cbc44b2, flags default off; listed commented in the qwen3-vl job yaml
  (2500596). ATTN_FRESH is not merged here; its numbers are for its own decision.
- Logs /tmp/trf/joblogs/q3vl-pfgat-logs/f2 (tr_*/host_rank0.tsv, ttft_*, pfx_*, gate_*, g13_*, text_*, tg_*,
  teacher_*); scripts /tmp/trf/joblogs/q3vl-pfgat-scripts/f (run.sh, pfx.py, trsplit.py, pod.yaml, rct16.json).
### 2026-12-21: EAGLE-3 speculative decode in serving, with drafting on constrained rows (q3vl-spec-eagle3 2f85990): mixed replay chat +87%, tool calls +45%, all gates pass; merged default off

- Setup: AngelSlim/Qwen3-VL-30B-A3B-Instruct_eagle3 head, `--speculative-algorithm NEURON_EAGLE3`, overlap
  schedule on. Each request's length, last token and drafts stay on the device between steps. 2 drafts a step up
  to 8 rows, 1 draft above (QWEN3_VL_SPEC_K=2, QWEN3_VL_SPEC_K_ROWS=8, QWEN3_VL_SPEC_K_WIDE=1).
  - Every A/B below is in one pod, control and candidate one after the other.
- Plain chat, closed loop, per stream at 1 / 6 / 13 streams (node 9): speculative 401 / 272 / 203 tok/s against
  plain 267 / 143 / 125.
  - Requests arriving mid-run: 0 of 13, 0 of 6 and 0 of 1 came out garbled.
  - 2 drafts at 13 streams: 210.7 against 202.6 for 1 draft, inside run-to-run variation, so 1 draft stays above
    8 rows. 6 streams in that run: 283.7.
- Profile at 13 streams: the target's verify is 92% of the step; LM head, acceptance and the draft chain are 8%.
  The host clock is 6.97 ms a step with 1 draft (8.25 with 2). The host launch, 2.5 ms, is hidden. About 1.4
  tokens a step with 1 draft, 1.7 with 2.
- Sampled (topk_topp, t0.7 / k20 / p0.8), same pod on node 59: chat 402 / 208 / 136 against plain 261 / 137 / 112.
  - Seeded outputs first differ from plain at tokens 24 to 172, as expected for sampling.
  - Distribution check, 64 answers each (4 chat and 4 tool prompts, 8 seeds), scored by the plain teacher: mean
    log-prob a token -0.2922 +- 0.0061 against -0.2882 +- 0.0056; tokens outside the teacher's top 20: 0 and 0;
    length 386.8 against 381.9; EOS 24 against 26 of 64; repeated 4-grams 0.0313 against 0.0336; valid tool calls
    8 against 9 of 32 (most run past 400 tokens). Within noise.
- Greedy teacher agreement: 98.2% against 98.0% for plain.
- Constrained decoding (device grammar, SGLANG_NEURON_TOOL_ARGS_WS=1):
  - First build broke every tool call after 1 to 5 tokens ("Grammar accept_token failed"). The speculative worker
    never built the decode mask because it does not go through ForwardBatch.init_new, so sampling_info.grammars
    was None; the worker now sets it (829f3f5). platform.py allows the device grammar with NEURON_EAGLE3 (18a7e86).
  - Constrained rows verified with no drafts (bd9d0c0, b7fbfbf), node 9: forced tool calls 128 / 75 / 63 against
    plain 175 / 95 / 72; chat 377 / 196 / 139. Slower than plain on tool calls.
  - Grammar drafting (2f85990, QWEN3_VL_SPEC_GRAMMAR_DRAFTS, default 1 when speculative decode is on): the host
    reads each constrained row's drafts from the last step's output, and SGLang's generate_token_bitmask builds a
    mask for each verify position over the draft chain (it accepts the drafts and rolls them back). The graph
    applies the mask per verify row; acceptance stays draft == masked target. Rows prefilled this step (no known
    drafts) verify with none.
  - Same pod on node 9, closed loop, 1 / 6 / 13 streams, speculative with drafting against plain:
    - forced tool calls 211 / 110 / 76 against 175 / 95 / 72;
    - chat 375 / 187 / 133 against 263 / 135 / 112;
    - 80% chat, 20% tool calls: chat 373 / 152 / 109 against 227 / 104 / 82, tool calls 218 / 125 / 92 against
      164 / 100 / 80.
  - 13 of 13 constrained answers complete; tool names 13 of 13 and argument keys 13 of 13 match plain; 0 accept
    failures, 0 tracebacks. 1 of 13 is byte-identical; the summaries first differ at characters 32 to 1302, the
    same as without drafting (escalate the same in all, score the same in 10 of 12).
  - Teacher-forced top-1 on the constrained answers (plain teacher, no grammar, same server): drafting answers
    96.66% (4944 / 5115) against plain answers 96.07% (4626 / 4815). Without drafting: 96.55% against 96.10%.
- Mixed customer replay (1.955 requests a second for 300 s, 561 requests, same pod on node 9), decode p50 a
  stream, plain -> speculative with drafting:
  - greedy: chat 87.0 -> 162.8, image 86.9 -> 162.1, tool calls 86.2 -> 125.0, moderation 92.9 -> 132.6;
    end to end chat 4.70 -> 2.56 s, image 4.67 -> 2.57, tool 4.11 -> 2.97, moderation 273 -> 212 ms; first
    argument 291 -> 216 ms.
  - sampled: chat 94.5 -> 162.4, image 94.4 -> 172.7, tool calls 91.6 -> 126.9, moderation 96.7 -> 123.5;
    end to end chat 4.32 -> 2.57 s, tool 3.66 -> 2.77, moderation 265 -> 224 ms.
  - First token unchanged (chat 82 -> 84, image 94 -> 96, tool 94 -> 94, moderation 65 -> 65 ms greedy). Mean in
    flight 6.99 -> 4.07. 0 errors, 0 accept failures, 0 tracebacks.
  - Without drafting (b7fbfbf), tool calls were 77.0 greedy and 76.4 sampled, below plain.
- **Win**. Merged into fork vision 681be4a (q3vl-spec-eagle3 at 2f85990), every flag off by default.
  - Defaults unchanged, flags unset, same pod, vision b86e7ba against the merge: 13 of 13 constrained answers
    identical, 4 of 4 greedy chat and 4 of 4 tool outputs token-identical, 1 stream 266.3 against 266.1 tok/s.
  The settings are listed, commented, in the qwen3-vl job yaml.
- Still under the 285 tok/s target at 6 and 13 streams: chat 187-208 at 6 and 133-140 at 13. Next: speculative
  decode on split serving (fork branch q3vl-spec-pd: the prefill sends the head's K/V and last-row features with
  the KV pages; in test).
- Logs in /tmp/trf/joblogs: q3vl-spec-e3c-mixall (closed-loop and replay logs from node 9), q3vl-spec-e3c-m5,
  q3vl-spec-e3a-t3, e3gate (constrained answers, content compare, teacher scores), q3vl-spec-e3b-save; scripts in
  q3vl-spec-scripts; tools in /tmp/trf/spec_tools.

### 2026-12-22: the attention layer and its tail at 13 rows, split; two queue fixes refuted by microbench (q3vl-att13-a 80a04d8)

- Fresh serving profile, rank 0, 2 decode steps at 13 streams. Customer config, plugin vision (code = 3cdb82c),
  one pod on -59 shared with a training job (node load 100-180). Profiled step 8.04 ms; timed 13-row step 8.55 ms,
  6 rows 6.50, 1 row 3.80. Each layer is split by its two all-reduces (new script pq_att13.py):
  - Attention, with the residual add before it: 59.0 us (2.82 ms a step).
  - Experts: 66.4 us (3.23 ms).
  - All-reduce after attention 12.7 us, after the experts 13.7 us (1.29 ms together).
  - Tail after the last layer (LM head, sampler): 0.64 ms.
- Inside the attention segment, in us from the end of the experts' all-reduce:
  - Residual add done 0.9.
  - K gather-transpose (GpSimd, attention_tkg.py:2380): issued at -15, data lands 3-12, the instruction ends at
    19.2. About 3.3 MB a core in ~9 us, ~370 GB/s against 614.
  - x load 0.6-6.6; input norm and QKV 11-15.7.
  - Q path (q/k norm, RoPE) 23-25.4. QK 24.2-37.4; mask 22.7-30.7; softmax 31.9-38.1; V gather 22.6-28.4;
    PV 40.9-46.6.
  - Cross-core exchange 42-53; output projection 44-55; all-reduce trigger at 59.
- Ceilings, per core per layer:
  - K and V reads 6.8 MB: ~11 us at 614 GB/s.
  - QKV and output weights: ~2.5 us.
  - QK and PV: ~9.5 us each on the tensor engine.
  - All-reduce: 9-11 us of fixed cost (size sweep).
  So the layer could take ~25-30 us plus two ~10 us all-reduces, against 59 + 26 measured.
- What holds the Q path: the Sync queue waits ~14 us a layer (652 us a step). Its wait ends ~2 us after the K
  gather-transpose instruction (pq_semdep). RoPE's cos/sin, the position ids and the mask blocks sit behind it on
  that queue. So QK starts at 24 although K is in by ~19.
- Ranked by measured minus ceiling: attention ~30 us a layer; all-reduces ~6 us; experts are another helper's.
  Inside attention the two byte-exact pieces were the Q path's wait (~5 us) and the x load (~10 us to the norm).
- Lever 1, QWEN3_VL_MOE_NORM_DMA_MAX_ROWS=1: the strided x load only at 1 row, and nkilib's contiguous load plus PE
  transposes above. Kill line 6.25 us a layer at 24-32 rows.
  - Attention slope bench (attn_decode_bench.py, one logical core, two pairs, 8-layer totals in us). The 26 and
    32 rows are 26 or 32 single-token rows (two kernel calls of 13 or 16), a stand-in for verify rows.
    - 13 rows: 537.6 / 543.7 against 553.5 / 548.9 (4 layers 292.7 / 293.0 against 284.1 / 284.4), about 0.
    - 26 rows: 680.7 / 682.0 against 675.2 / 674.4, -0.9 us a layer.
    - 32 rows: 778.8 / 777.8 against 749.3 / 746.5, -3.9 us a layer.
  - sha256 identical at every size. **Refuted.** The x load waits behind the K gather's traffic, not on its own
    16-byte runs.
- Lever 2, QWEN3_VL_MOE_ATTN_SMALL_ACT=1: cos/sin, the position ids and the mask blocks on the Scalar hardware DMA
  queue, off the waiting Sync queue. Same bench, same kill line.
  - 13 rows: 539.4 / 543.5 against 534.7 / 535.4 (-0.8 us a layer).
  - 26 rows: 685.7 / 685.4 against 680.5 / 681.6 (-0.6).
  - 32 rows: 783.6 / 779.6 against 768.1 / 779.7 (~-1).
  - sha256 identical. **Refuted.** Even with the small loads off Sync, the Q path doesn't move QK earlier.
- The speculative arm (the merged settings: 2 drafts up to 8 rows, 1 above, buckets 1 8 16, wide experts, grammar
  drafts), control only, same pod:
  - Drive (topk_topp, 400 tokens) at 13 / 6 / 1 streams: 108-137 / 189 / 489 tok/s a stream.
  - Chat traffic: 143.4 / 208.4 / 380.8.
  - Gates ran: image, 4 text, 13 forced tool calls.
  - The serving profile hook did not fire under the speculative worker, so there is no 24/32-row device split yet.
  - The candidate servers were stopped after both levers failed the microbench.
- Not merged; the branch stays on the fork. Both flags would help the 24- and 32-row verify by at most ~1-4 us a
  layer (0.05-0.19 ms a step).
- Left for the next attention lever: the K gather lands at ~60% of the DMA rate, and the GpSimd instruction holds
  the queue ~7 us after the data is in. That chain (gather issue, then transpose completion, then the Sync release) is
  where the 13-row attention's remaining ~20 us above its ceiling sits. A 24/32-row profile needs the profile hook
  in the speculative worker first.
- Logs: /tmp/trf/joblogs/q3vl-att13-logs (prof_c13, pqa/pqh/dmaq/semdep tables, bench13, bench2632, bench_s,
  ab_spec_ctl1). Scripts are in q3vl-att13-scripts.

### 2026-12-22: split hand-off A/B: request broadcast over shared memory and a faster KV poll on the prefill (merged b86e7ba, f3e23a8, default off); each KV head once closed by estimate

- Follows the 2026-12-21 first measurements above. The cold first decode step is unchanged here (see the end).
- The local path's step was host-bound on SGLang's gloo request broadcast, 0.22-0.32 ms every loop iteration. The
  normal server pays it too; a PD decode already uses the shared-memory message queue.
- Normal server first, on the decode pod alone (-95, node load 35-50), control / flag / control / flag:
  - SGLANG_NEURON_REQUEST_BROADCAST_SHM=1 (listed in env_registry, b86e7ba). Before that, a launch that set it was
    refused.
  - Receive on TP0 went from 0.216 to 0.089 ms an iteration.
  - Moderation alone, 14 traced calls: 120.1, 120.4 / 117.0, 117.2 ms (-3.1).
  - Moderation beside 12 chat: 213, 214 / 213, 213.
  - Chat: 1 stream 300, 287 / 289, 300 tok/s; 13 streams 101.5 / 101.6.
  - Gates against the first control: image 3 cold runs identical (67 tokens), text 4/4, constrained 13/13.
- Split serving A/B. Prefill on -22 next to a training run (node load logged at each pass), decode on -95.
  Plugin q3vl-pdkv-levers 052855c, full stack as above.
  - Control: the prefill without the broadcast flag and with the 1 ms poll.
  - Candidate: SGLANG_NEURON_REQUEST_BROADCAST_SHM=1 and SGLANG_NEURON_NIXL_AWAIT_POLL_US=100 on the prefill.
  - Order control, candidate, control, candidate. Prefill node load 780 / 115-160 / 140-250 / 115-150.

| | control 1 | candidate 1 | control 2 | candidate 2 |
|---|---|---|---|---|
| moderation alone, local path (14 traced, ms) | 128.7 | 118.4 | 126.5 | 118.8 |
| local decode step (ms) | 3.75 | 3.33 | 3.69 | 3.33 |
| moderation beside 12 chat (p50 ms) | 127 | 119 | 128 | 122 |
| moderation, split path only (14 traced, ms) | 128.6 | 126.4 | 128.0 | 126.0 |
| second token after first, split moderation (ms) | 10.5 | 9.7 | 10.3 | 9.9 |
| second token after first, chat (ms) | 13.3 | 12.6 | 13.3 | 12.5 |
| KV send to decode pop, chat / moderation (ms) | 8.6 / 5.0 | 7.3 / 5.0 | 7.95 / 5.05 | 6.75 / 4.45 |
| chat first token, traced (ms) | 81.3 | 74.5 | 75.2 | 74.0 |
| chat 1 stream / 13 streams (tok/s) | 297.8 / 123.9 | 298.2 / 124.2 | 298.7 / 124.0 | 298.3 / 124.3 |
| forced tool calls 1 stream, greedy / topk_topp (tok/s) | 187 / 175 | 194 / 179 | 194 / 180 | 192 / 181 |

- Gates: every pass against the first control.
  - Image 3 cold runs identical (67 tokens).
  - Text 4/4.
  - Constrained 13/13.
  - The 21 short answers that take the local path: 21/21.
- **Confirmed:**
  - The broadcast flag takes 8-10 ms off moderation on the local path and 6-8 ms beside 12 chat. The local decode step
    is now device-bound at 3.33 ms, the decode server's step. That explains why the greedy tail "did not take effect"
    there: it ran, but the host loop was the bound.
  - The 100 us poll takes 0.6-1.2 ms off the hand-off and 0.6-0.8 ms off the second-token gap. That is under the 4 ms
    line, merged opt-in as asked.
  - The two flags were not separated on split serving.
  - Merged default off: vision b86e7ba (broadcast listed) and f3e23a8 (poll knob). Both are in the job yaml,
    commented.
- Moderation on the full stack is now ~118-119 ms against the ~115 target.
- Each KV head sent once: **closed by estimate**, the probe (SGLANG_NEURON_PD_KV_ONCE_PROBE, branch only) not run.
  - Inputs: chat KV 480 MB, last prefill rank's Success 6.1-7.1 ms after the send, ~72 GB/s over the pod's 4 EFA
    devices (ranks finish 4.0-6.9 ms after the send). Moderation is 240 MB in 3.4-3.9 ms.
  - Head-once is 120 / 60 MB: ~1.7 / ~1.0 ms on the wire. Gross saving ~4.5 ms for chat, ~2.5 for moderation.
  - The decode must then fan each head out to its 4 ranks over the device fabric. Qwen3-VL's decode attention has no
    context-parallel path (the kernel's DCP), so the fan-out is a collective program on the decode. On the critical
    path that costs its launch (input build ~1.3 + submit ~0.8 ms, measured for a decode step), a program-switch fence
    each way (~0.2-0.3 ms) and the copy (~0.2 ms).
  - Net: ~1.5-2 ms for chat and under 1 ms for moderation, under the 4 ms line.
  - Only a fan-out fused into the first decode step (new programs for every batch bucket) could reach ~4 ms for chat,
    and still not for moderation.
- Cold first decode step: not changed.
  - Measured parts: pop to first launch 0.7 ms; launch 2.1 ms before the device starts (input build 1.26 + submit 0.84,
    hidden behind the previous step in steady state); the first step's device time +0.9 ms over a steady step.
  - Taking these off needs the step built before the KV lands, while SGLang has not yet made the batch. That is a
    scheduler change of ~2 ms at most, under the line. Closed by estimate.
- Logs: /tmp/trf/joblogs/q3vl-pdkv-run_{pm,ps,pc}{C1,T1,C2,T2}(.txt), q3vl-pdkv-ab.log, q3vl-pdkv-normal (normal
  A/B and gates), q3vl-pdkv-logs (pod tarballs). Scripts: q3vl-pdkv-scripts (start.sh, sab.sh, pass.sh, npass.sh,
  gatepass.sh).

### 2026-12-22: current best on one normal 4-chip server (fork vision 681be4a), and split serving with speculative decode (q3vl-spec-pd 48017a3, not merged)

The best setup on one normal 4-chip server: speculative decode with grammar drafting, the mapping kernel, and the
customer config. The same pod also ran the plain customer config as control (node -59, TP16 LNC2). Best means
QWEN3_VL_SPEC_EAGLE3 with `--speculative-algorithm NEURON_EAGLE3`, QWEN3_VL_SPEC_K=2, K_ROWS=8, K_WIDE=1,
GRAMMAR_DRAFTS=1, QWEN3_VL_LOWC_WIDE=1, SGLANG_NEURON_MOE_BLOCK_MAP=1 and buckets 1 8 16. Both servers run the
customer config (device grammar, topk_topp, tool args whitespace) with `--tool-call-parser qwen`.
The 13-row stack does not apply. QWEN3_VL_LOWC_OVSTEP, QWEN3_VL_LOWC_RESID and QWEN3_VL_MOE_LOWC_OUT_BF16 cover 2..16
rows, and the bf16 output asserts fp32-only on the wide (24- and 32-row) verify buckets. It was left off.

Closed loop, tok/s a stream at 1 / 6 / 13 streams (p50), best against plain:

| kind | best | plain |
|---|---|---|
| chat | 389 / 196 / 141 | 267 / 152 / 112 |
| chat + image | 385 / 193 / 134 | 266 / 145 / 113 |
| forced tool call | 219 / 110 / 78 | 174 / 99 / 72 |
| moderation | 301 / 80 / 55 | 267 / 91 / 52 |

First token p50 at 1 / 6 / 13 streams. Best: chat 73 / 81 / 77 ms, tool 84 / 93 / 97. Plain: chat 73 / 187 / 401,
tool 82 / 89 / 92. Moderation end to end at 1 stream: 117 ms best, 127 plain.

The mixed customer replay ran 300 s at the same arrival sequence (1.955/s, 561 requests, 0 errors). Cells are tok/s
a stream at p50, then first token p50 and end to end p50:

| kind | best greedy | plain greedy | best sampled | plain sampled |
|---|---|---|---|---|
| chat | 168, 82, 2486 | 97, 78, 4239 | 166, 82, 2501 | 100, 79, 4129 |
| chat + image | 159, 93, 2599 | 99, 90, 4111 | 169, 95, 2462 | 102, 90, 3956 |
| forced tool call | 123, 93, 2986 | 95, 90, 3707 | 126, 91, 2686 | 95, 90, 3373 |
| moderation | 121, 65, 225 | 96, 62, 262 | 130, 63, 216 | 95, 62, 264 |

On average 4.1 requests were in flight with best against 6.0 with plain, because requests finish sooner.

Gates (best against plain, same pod):
- The image gate passes on both.
- The 13 constrained answers complete on both. One structured answer words its risks differently, which is expected.
- Greedy text is not token-identical (0/4 chat, 0/4 tool; the first difference is at token 103 and token 78). This is
  expected with speculative decode in bf16.
- Teacher-forced against the plain teacher: 96.83% of tokens are the teacher's argmax (4953/5115), against 96.03%
  (4624/4815) for the control.
- 0 accept failures, 0 tracebacks.

Split serving with speculative decode, on node -9: a prefill server and a speculative decode server, 4 chips each.
It used the full-stack split settings (prefill-local, prefill-first-token, `--local-max-outstanding 1`,
SGLANG_NEURON_MOE_BLOCK_MAP=1). What the build needed:
- The prefill server keeps the draft head's last-row features in a page pool.
- That pool goes over with the target KV, as d-wide entries that match upstream's MHA send layout.
- The decode seeds each new row from it (a new control code, CTRL_SEED).
- The speculative algorithm supplies the draft input for a prebuilt batch, under the overlap schedule's future
  indices.
- The prefill needs `--watchdog-timeout 3600`, because it compiles on its first request.

Results (tok/s a stream p50, at 1 / 6 / 13 streams):
- Chat 321 / 219 / 177; tool 200 / 119 / 92.
- 80/20 chat-tool mix: chat 357 / 177 / 129, tool 201 / 135 / 110.
- Mixed replay greedy: chat 177, image 188, tool 135, moderation 299 (moderation is served on the prefill). First token
  p50 85 / 98 / 95 / 59 ms. 0 errors, 3.7 in flight.
- Mixed replay sampled: chat 178, image 199, tool 137, moderation 276; moderation end to end 129 ms.
- 13 constrained answers complete. 0 accept failures, 0 tracebacks.

The same-pod plain split control did not run: the node was reclaimed while it was compiling. The nearest reference is
the earlier full-stack plain split replay above (sampled, 10 min, an older plugin without the mapping kernel): chat
120, image 121, tool 106 tok/s a stream, moderation 259 ms end to end. On that cross-run comparison, speculative split
is about +48% chat, +64% image and +29% tool. It needs the same-pod control before it is merged.

Against the targets: 285 tok/s is met at 1 stream for chat and image (389 on the normal server, 321 split). It is not
met for tool calls at 1 stream (219), or at 6 and 13 streams for any kind.

Logs: /tmp/trf/joblogs/q3vl-spec-e3a-cb, q3vl-spec-pd-spec and q3vl-spec-final-*.

### 2026-12-22: prefill attention without the dynamic loops on a fresh prefill (SGLANG_NEURON_PREFILL_ATTN_FRESH, fork q3vl-pfatt-skip a27e03b, not merged)

- One rank's attention (TP16: 2 query heads, 1 KV head), 8 layers chained, node 72 (another session's training job on
  it; load average 90-170 while timing, 400-1700 during the first profile).
- Why the flash kernel is ~12x over its ceiling (profile of the stock kernel at 1024 and 2048, no prior):
  - the real attention work is small: QK, softmax and PV ~15 us a layer at 1024;
  - the kernel's five dynamic loops (partial prior, active, stats reload, full-prior accumulate, final), their register
    loads and the prior's scalar maths each put a barrier across all five engines and both cores. That is 69
    barriers a layer at 2048, 82 us of waiting, including a ~36 us drain at entry and ~13 us after the active segment;
  - at 1024 the K load also runs one block at a time (DMA, PE transpose, copy; ~2.3 us a block, 8 blocks), since the
    DMA-transpose path needs a multiple of 16 blocks.
- Build (plugin copy of nkilib's segmented kernel, sglang_neuron/nki/segattn, selected at import by the flag):
  - the active segment runs first as straight-line code, not inside a loop;
  - every prior region sits inside one loop that runs once when a prior exists, with their trip counts loaded
    inside it. A fresh prefill pays one loop, not five;
  - every head is normalized once after that loop, from the running output and sum the last region left;
  - the 512 and 1024-bucket K load gathers 16 blocks with one DMA transpose and keeps the real ones. The extra slots
    index page 0. A first form read the block table past its end and gave NaN at a 512 bucket near the table's end;
    fixed.
- Byte-equal to the stock kernel for 27 of 27 cases (buckets 512 / 1024 / 2048, prior 0, partial, full, full plus
  partial, two full, and up to the table's end), and on both 8-layer chains.
- Microbench, per layer (two rounds each, interleaved):

  | bucket | stock | fresh | per prefill (48 layers) |
  |---|---|---|---|
  | 1024 (moderation) | 205.3-206.0 us | 152.2-152.7 | -2.5 ms |
  | 2048 (chat, image) | 288.9-290.5 | 243.0-244.2 | -2.2 ms |

  - Steps on the way, at 2048: the active segment out of its loop -13 us; prior regions in one loop -41; normalize
    after the loop -45. Floor with no prior code at all: -61. The 1024 K gather adds -10 at 1024.
  - Moving Q and the block table off the kernel's private copies: 0.
  - 1-layer graphs are host-bound: 232 -> 196 and 329 -> 282 us in one round, the second round noisy.
- Passes the 2 ms kill line in the microbench (chat bucket -2.2 ms on the rank measured).
- End to end, not finished. Control on node 72 (customer settings, SGLANG_NEURON_MOE_BLOCK_MAP=1, 12 requests a
  kind): chat 72.0 ms, moderation 54.4, image 78.3 at 1 stream; image gate and cached prefix identical. The
  candidate server was still warming when the node was handed back to the training session; it has no numbers.
  Not merged; the A/B (control, candidate, control, candidate, with the gates) is the next step.
- A cost to watch: with a partial prior (most prefix-cache hits), the active segment is computed twice. The
  partial-prior region recomputes it, so those prefills pay its compute again. That is ~25-50 us a layer by the
  floor numbers; not measured.
- Logs /tmp/trf/joblogs/q3vl-pfatt-logs (r1-r8 timing rounds, x*/y0/z1 exactness, pq*/seq* profile digests, b/ A/B
  control); scripts /tmp/trf/joblogs/q3vl-pfatt-scripts (pfar_bench.py, seg_exact.py, rounds3.sh, pq_bar.py, ab.sh,
  seq_ab.sh).

### 2026-12-22: the 1536 prefill bucket and packed multi-request prefill pass within the control's spread; merged default off (fork vision 8883fa2)

- **Verdict: PASS for both, by the noise rule.** A difference smaller than the control's own run-to-run spread counts
  as no change.
  - Control against control under the same 13-request burst moved CE by -0.0009 (95% -0.0042..+0.0024) and top-1 by
    415 to 417 of 418. Invalid tool calls ran 2 to 3 in control.
  - 1536 (CE +0.0016, top-1 414 to 416, 1 invalid) and packed (CE +0.0014, top-1 415 to 417, 4 invalid) sit inside
    that spread. The numbers are in the teacher-forced section of 2026-12-21.
- **Merged into fork vision, flags off by default.**
  - SGLANG_NEURON_PREFILL_EXTRA_BUCKETS (q3vl-mpf-bucket b69a777) and SGLANG_NEURON_PREFILL_PACK with
    SGLANG_NEURON_PREFILL_PACK_SEGMENT (q3vl-pack-a cca477d), merged with vision a40c898 and then 4e2a97b.
  - All merges were clean, and py_compile passed on every changed file.
  - With both flags unset, every prefill still runs one request on the old buckets, and the attention takes the
    single-table branch. The default graphs are the same.
- **Default path smoke, on node 95, flags unset.** The merge (330fc73) was run against current vision (a40c898),
  each twice, with the same pod and the same settings.
  - The image gate and text 4/4 are identical to vision.
  - Forced tool calls: 11/13 identical. Two calls differ at the known near-tie, about 117 characters in ("key
    operational areas" against "supply logistics" or "multiple critical areas").
  - The strict-mode call flips between vision runs too. On the other call each build was steady over its own 2
    runs, but the first merge build (27270cc, flags off) matched vision there. So the same code gives both answers,
    and it is the near-tie, not the merge.
  - Tool call validity matches control: 3 invalid, 2 of them empty.
- **Both flags on together, one quick run (27270cc).**
  - Buckets 512, 1024, 1536 and 2048 warmed, plus the packed graphs 3072, 4608 and 6144. Packing ran 22 prefills of 4.
  - Image 47 tokens matched against 67, text 3/4 and forced calls 1/13 identical. That is the same split as 1536
    alone, from the different padding, and it was already scored by the teacher-forced gate.
  - 1 tool call invalid, none empty.
  - 13-request burst first token: text first 82.9 ms and mean 307.4 ms; image first 144.4 ms and mean 410.3 ms.
  - The two flags compose with no errors.
- **The qwen3-vl job yaml lists both, commented** (qwen3-vl vision 2cfea69):
  - 1536: first token chat -9 ms (75 to 66), image -5 ms.
  - Packed: 13-request burst mean first token -23% text and -18% image.
- Logs are in /tmp/trf/joblogs/q3vl-mpf-sm-logs (first smoke) and q3vl-mpf-sm2-logs (default path against vision).

### 2026-12-22: K cache read in fewer or smaller DMA transposes (QWEN3_VL_MOE_ATTN_KDMA_CAP, fork q3vl-kread-a 65e5bf1, not merged)

- Why the K gather lands at ~60% of the DMA rate (from the 13-row serving tables and nkilib's source; the raw
  profile stayed on -59):
  - At the 2048 bucket, with the prior split over the two cores, each row is one fold of 128 sub-blocks of 8 tokens a
    core. Each sub-block is a 2 KB read that lands as 16 bytes on each of 128 partitions (indirect DMA transpose on
    software DGE).
  - nkilib caps one transpose at 64 tokens on trn3 and groups rows only by a divisor of the batch. 13 is prime, so the
    13-row decode (and the 13 x 2 verify) issues 13 calls of 256 KB, each with its own GpSimd descriptor setup. The
    16-row bucket gets 2 calls of 8 rows (2 MB).
  - The tables fit: 32 queues x 65 packets ~ 13 x 160 packets of ~1.6 KB, 3.3 MB a core.
  - Inactive blocks are read too (index -1 becomes page 0 for the transpose), so all 2048 tokens are read at ~1.4k
    positions.
  - The ~7 us hold after the data lands is most likely the last of the 13 calls completing, and then the Sync release
    ~2 us later. Not confirmed on the raw profile.
- Lever: QWEN3_VL_MOE_ATTN_KDMA_CAP=<cap> swaps nkilib's K cap (V untouched). 128 puts 13 or 16 rows in one call;
  32 / 16 put 4 / 2 rows a call at 16 rows.
- Bench: tools/spec/attn_verify_bench.py, 4->8 layer slope, one pod on -95 (node load 2-4), control in the same pod,
  two passes, us a layer:
  - 32 rows (16 requests x 2): control 63.1 / 63.1. One call does not compile (NCC_IBIR233, the transpose with a
    dynamic offset). 4 rows a call 64.3 / 64.1, 2 rows 65.0 / 64.8.
  - 26 rows (13 x 2): control 63.1 / 63.1, one call 59.0 / 59.3 (-4).
  - 13 rows: control 54.8 / 55.1, one call 55.4 / 55.4.
  - Outputs max abs 0 against the control at every size and cap. A separate simulator check was also byte-equal.
- **Refuted** under the 6 us line at 32 rows. The 13-stream verify runs the 16-row bucket, where the only working
  regroupings are slower. The -4 us at 13 x 2 would matter only with a 13-request bucket. The speculative A/B was not
  run. Left: skipping the inactive blocks needs a K read whose length depends on the context, which isn't built.
- Logs: /tmp/trf/joblogs/q3vl-kread-logs/bench.log. Scripts: /tmp/trf/joblogs/q3vl-kread-scripts.

### 2026-12-22: fp8 expert weights through trn3's MX matmul (QWEN3_VL_MOE_LOWC_MX, fork branch q3vl-fp8x-mx 630f57e): refuted

- Question: does a trn3 fp8 Tensor Engine mode cut the decode expert layer (moe_lowc_bf16) by at least 15% at 32
  rows? The shipped kernel already runs fp8 weights at one power-of-two scale a layer. The 13-row profile found the
  Tensor Engine binding after the weight stream.
- From the NKI docs and source (nki/isa/_enums.py): plain fp8 has only double_row, 2x the bf16 rate, both operands
  fp8, no column tiling (already refuted on gate/up). The 4x path is nc_matmul_mx (MXFP8: 32-value groups of 8
  partitions x 4, E8M0 scales), 512 of contraction a pass. It allows only row tiling, so the column tile stays 128.
- Ceiling: the fp8 path runs four 32-column PE tiles side by side, a different expert in each. With 26-32 token
  columns, an MX stationary must hold the tokens 4 times to fill the array. So the moving-column work is the same,
  and only the matmul and stationary-load counts can fall: estimate -8 us at 13 rows, -10 to -13 us at 26 rows,
  against an 11.5 us kill line.
- Built (opt-in, default off): QWEN3_VL_MOE_LOWC_MX=1 with LOWC_FP8=1 (layer scale, PART=all).
  - A second packed copy (quantize_packed_mx): MXFP8 gate/up with its scale bytes in the same row, so it is still
    one DMA an expert; the down rows stay the fp8 copy's.
  - x is MX-quantized in the kernel and replicated in all four PE column groups; each group keeps its own expert's
    columns, so the rest of the kernel is unchanged.
  - Buckets of QWEN3_VL_MOE_LOWC_MX_MIN_T (2) rows and up use it; the 1-row kernel keeps the fp8 copy.
  - CPU layout check: the dequantized weights and an emulated matmul match the kernel's addressing.
- The compiler needs each nc_matmul_mx's moving operand as one contiguous run. Each expert lands in its own buffer
  row, so the kernel runs one MX matmul per expert (32 a tile) instead of four experts at once.
- Microbench, one rank, 8 chained layers, 4-to-8-layer slope, fp8 control in the same pod (node -95), us a layer:

| rows | fp8 control | MX | MX error vs fp32 (fp8: 4.72e-2 / 4.72e-2 / 4.60e-2) |
|---|---|---|---|
| 13 | 60.66 | 77.15 | 6.15e-2 |
| 26 (wide) | 70.73 | 85.78 | 6.19e-2 |
| 32 (wide) | 69.44 | 86.12 | 5.90e-2 |

- 13-row profile of MX: 208 MATMUL_MX + 183 LDWEIGHTS_MX a layer, about 0.12 us a pair; gate/up Tensor union 25.0
  us against about 17.5 for the fp8 path; Tensor busy 44.7 against 29.6 us.
- Moving four experts a matmul would need the weights in 384-byte pieces (a DMA layout of small descriptors) and a
  rewritten down layout. That estimates about 17 us of gate/up, break-even with the fp8 path, before any cost from
  the smaller DMA pieces. Not built.
- Numerics are worse too: x is rounded to fp8 as well. A CPU check on real layer-24 weights gives 6.19e-2 against
  4.57e-2 shipped. Block scales do not help the weights here (2.95e-2 against 2.66e-2 for the layer scale).
- **Refuted**; the teacher, image, text, tool-call and acceptance gates and the end-to-end A/B were not run, since it
  is slower at every row count. Branch q3vl-fp8x-mx stays unmerged (flag off; the default path unchanged).
- Logs and scripts: /tmp/trf/joblogs/q3vl-fp8x-logs (log_t13d, log_w2632, log_pmx13, pmx13_pe.txt,
  mx_numeric_L24.txt, fp8xbench.py, mx_pack_check.py, mx_numeric.py, pe_union.py).

### 2026-12-22: moderation with every merged opt-in stacked, normal server (q3vl-modstk, plugin 79a06cc): 124 -> 114 ms, speculative 113 ms

- Question: does the moderation call (534 prompt tokens after the template, 20 out, streamed) meet the ~115 ms
  target with the merged opt-ins on? Three arms, one after another in one 4-chip pod on node 59 (the node to
  ourselves), one pass each. Customer config in every arm (device grammar, topk_topp, -O2, 32k ladder, tool name
  early, 512x288 grid, `--tool-call-parser qwen`). Every server traced (TFT trace and TP0 host trace).
  - Control: the customer config.
  - Stack: SGLANG_NEURON_REQUEST_BROADCAST_SHM=1, SGLANG_NEURON_MOE_BLOCK_MAP=1, SGLANG_NEURON_SAMPLER_GREEDY_TAIL=1.
  - Speculative: the stack plus EAGLE-3 (2 drafts up to 8 rows, 1 above, grammar drafting, QWEN3_VL_LOWC_WIDE=1,
    buckets 1 8 16).
  - The 13-row expert stack (2ff94de) is left out: it does not touch a 1-row moderation step.
- Temperature: the traffic profile does not say what the customer sends for moderation. Every moderation number
  here and before was sent at temperature 0. The greedy tail runs only when every row of a step is greedy, and only up
  to 7 rows. So it applies to a call alone or beside up to 6 greedy rows. It does not apply beside 12 chat streams or
  to sampled calls.

| | control | stack | speculative |
|---|---|---|---|
| moderation alone, temperature 0, 40 calls: p50 / p90 ms | 124.4 / 125.8 | **114.1 / 114.8** | **112.8** / 119.1 |
| moderation alone, sampled (T 0.7, top_p 0.8, top_k 20), 20 calls: p50 / p90 | 125.1 / 126.9 | 121.8 / 122.2 | 118.6 / 125.1 |
| moderation beside 12 chat: p50 / p90 ms | 213 / 381 | 211 / 330 | 203 / 357 |
| mixed customer replay, 107 moderation calls: p50 / p90 ms | 268 / 343 | 251 / 316 | 179 / 236 |
| replay chat tok/s p50; chat first token p50 ms | 91.9; 79 | 110.1; 74 | 169.0; 80 |
| chat 1 stream tok/s; 13 streams tok/s | 266.2; 101.4 | 300.7; 102.1 | 407.0; 145.5 |

- The mixed replay is greedy, 1.955 requests/s for 300 s, the same arrival seed as before, with 0 errors in every arm.
- Breakdown of the call alone, temperature 0, medians from the traces (ms from the client's send):

| part | control | stack | speculative |
|---|---|---|---|
| client to scheduler (HTTP 0.6, template and tokenize 1.7, hand-off) | 3.1 | 2.7 | 2.7 |
| batch pick and prefill launch (host) | 4.5 | 4.3 | 4.6 |
| prefill on the device, to the first result | 43.7 | 41.7 | 41.2 |
| first token out to the client | 1.4 | 1.5 | 1.4 |
| 19 more tokens | 71.5 (3.76 a step) | 63.8 (3.36 a step) | 62.8 (10-14 verify steps at ~5.65 ms, ~1.6 tokens a step) |
| stream end | 0.2 | 0.2 | 0.1 |
| total | 124.4 | 114.1 | 112.7 |

- Where the stack's 10 ms come from:
  - The 1-row step went from 3.76 to 3.36 ms, -7.6 ms over 19 steps. That is the greedy tail plus the shared-memory
    receive (0.21 -> 0.08 ms an iteration), and the step is now at its device time.
  - The block map takes -2.0 ms off the prefill, and the receive -0.4 ms.
- Speculative decoding:
  - The p50 is 1.3 ms lower than the stack, but the p90 is worse (119 against 115). A 20-token answer takes 10 to 14
    verify steps, depending on how many drafts are accepted.
  - It is the only arm that moves moderation under load: replay p50 268 -> 179 ms. Its decode steps took 113 ms over
    10 steps, against 200 over 20 for control, and slot waits nearly vanished (mean in flight 6.3 -> 3.8).
- Gates, each arm against the control:
  - Stack:
    - Image 3 cold runs identical (67 tokens). Greedy text 4/4. 21/21 short answers. 34/34 token-id answers
      (30 moderation and 4 text).
    - Forced tool calls 11/13. Tool 1 and strict 1 differ at character 117, the known near-tie of the 79a06cc
      smoke ("key operational areas" against "supply logistics" / "multiple critical areas").
    - Teacher-forced top-1 99.37%, the same as the control's own answers (790/795).
  - Speculative:
    - Image identical. 30/30 moderation answers token-identical.
    - Greedy text 0/4 at 128 tokens. In the 64-token id gate, 2 of 4 differ, at tokens 19 and 24.
    - Short answers 7/21, forced tool calls 0/13, as in the EAGLE-3 merge section.
    - Teacher-forced top-1 on its token-id answers: 99.50% (791/795) against control 99.37%, so no worse.
    - One non-strict forced call came out as a bare JSON string ('":{"'). Control has two empty '{}' calls.
- Answer: **at temperature 0 the stack meets the target** (114.1 p50, 114.8 p90). Speculative decoding also meets
  it at p50 but not at p90.
- Not met:
  - Sampled moderation: 121.8 ms on the stack, 118.6 with speculative decoding. The topk_topp tail is ~0.4 ms a step
    over 19 steps.
  - Moderation under load: 211 ms beside 12 chat and 251 ms p50 in the replay on the stack. 20 steps at 5-13 rows run
    ~171 ms there. Only speculative decoding (179 ms) or split serving's local path (~135 ms) move it.
- What is left above 115, with ceilings (inputs in the 126 ms section above):
  - Prefill on the device: 41.7 ms against a ~4-5 ms ceiling. The fresh-prefill attention layout
    (SGLANG_NEURON_PREFILL_ATTN_FRESH, -2.5 ms, unmerged) is the next lever.
  - Decode: 3.36 ms a step against ~0.3. That is the per-layer fixed cost, closed earlier.
  - Host: ~8 ms in all against ~2-3, spread over many pieces under 2 ms each. The largest is the prefill launch,
    3.4 ms.
- Logs: /tmp/trf/joblogs/q3vl-modstk-logs/n59 (pass_*.log; split_*.txt for the call alone; msplit_*.txt for the
  replay; mix_*, mt_*, ms_*, ids_* and gate dumps; teacher.log; tr_* traces). Scripts: /tmp/trf/joblogs/q3vl-modstk-scripts
  (arm.sh, pass.sh, seq.sh, ids_gate.py, mod_trace.py with --sampled).

### 2026-12-22: the speculative verify at 13 streams: split, ceiling, and an exact stack (+7.7% chat at 13 streams, merged default off as vision 901e69b)

- Setup: the merged speculative arm (vision 681be4a settings: 2 drafts up to 8 rows, 1 above, buckets 1 8 16, wide
  experts, grammar drafts), customer config, trn3 node ip-192-168-192-9 with the node to itself, one pod
  (q3vl-v32-dev). Compile launches were pinned to 8 CPUs; timed launches were unpinned. The node load is logged beside
  each run in /cache/v32/e2e_summary.txt.
- Shape: at 13 streams the verify is 13 requests x 2 rows = **26 rows** (control input [13, 4]). The 16 bucket is not
  padded to 32. At 8 streams it is 8 x 3 = 24 rows.
- Device split per layer, rank 0, medians over 48 layers (serving profile window under the speculative worker):
  - 26 rows, control (earlier att13 run, node 59): attention 73.4 us, experts 76.8, all-reduces 13.4 + 14.4;
    step 10.0 ms; tail 1.33 ms (LM head ~0.13, verify sampler ~0.8, draft ~0.39). The 13-row plain step for
    comparison: attention 59.0, experts 66.4, all-reduces 12.7 + 13.7, tail 0.64 ms, step 8.04 ms.
  - 24 rows, control, this pod: attention 56.9, experts 76.2, all-reduces 14.2 + 13.7, tail 1.46 ms. Attention
    follows the request count (8 KV reads), while experts barely move with rows.
  - 26 rows, stacked candidate, this pod: attention 67.6, experts 70.7, all-reduces 14.3 + 13.6, tail 1.31 ms. The
    layer is 166 us against 178, about 0.57 ms a step.
- Wide experts at 26 rows, per core:
  - First gate/up at 16.6 us, last down at 61-63 us, Tensor busy 54 us.
  - 640 gate/up matmuls and 256 down matmuls of 512 columns, ~0.39 us each. The down is about 2x the 16-row layout
    by its output (26 x 2048 a slot). That is inherent.
  - 64 slots are computed against ~39 that hold real weights (12.8 MB).
- Ceilings at 26 rows:
  - Experts ~31 us (PE ~26 + prologue ~5; HBM 21.7).
  - Attention ~25 us (K/V 6.8 MB a core is 11 us at 614 GB/s, plus weights and PE).
  - All-reduces ~20 us; tail ~0.3 ms.
  - Step floor about 3.95 ms, which is ~350 tok/s a stream at 1.4 tokens a step.
- **13-stream statement.** 285 tok/s a stream at 13 streams needs a verify step of at most 4.9 ms at 1.4 accepted
  tokens a step, or 6.0 ms at 1.7. Today's step is 10.0 ms (8.8 ms with the stack below). So 285 is physically
  reachable on one 4-chip replica only near the floor, with every part within ~25% of its ceiling at once. No single
  lever measured here or in the refuted list comes close.
- Attention finding (26-row profile):
  - Core 1 holds the active-mask half. Its mask iota is scheduled on GpSimd after the V cache-update DMA
    (attention_block_tkg.py:2555).
  - That DMA waits on Sync's v_active copy (attention_tkg.py:4450), which waits for the V gather to land (~40 us).
  - So core 1's mask, QK, softmax and PV run ~11 us late, and core 0 waits in the cross-core exchange.
- Levers, each exact in its microbench (sha of 1/4/8 chained layers equal to control):
  - QWEN3_VL_MOE_ATTN_IOTA_EARLY=1 (fork q3vl-v32-att a20bca6). It builds the mask's iota from two iotas made first
    in the kernel, with Vector ops. The CPU simulator is byte-equal at 13x2, 8x3 and 13x1. Verify bench, 4->8 layer
    slope, two passes: 13x2 62.3 / 62.9 against 62.8 / 62.5 us; 8x3 43.0 / 43.1 against 42.7 / 42.2. Alone it saves
    nothing in the bench, whose layer (63 us) does not show the serving wait.
  - QWEN3_VL_MOE_ATTN_SMALL_ACT=1 (q3vl-att13-a 80a04d8), with the early iota: 13x2 60.8 / 60.4 against 62.9 / 63.0;
    8x3 44.0 / 44.4 against 42.7 / 43.2.
  - QWEN3_VL_MOE_LOWC_OUT_BF16=1 on the wide layout (43e6763; it was refused there before): 26 rows 70.7 / 70.2 ->
    67.0 us a layer, 24 rows 71.0 -> 67.1. Overflow spacing (QWEN3_VL_LOWC_OVSTEP) on top adds nothing: 67.7.
  - QWEN3_VL_LOWC_RESID_MAX=64 with QWEN3_VL_LOWC_RESID=1 (43e6763): the wide buckets take the layer's first
    residual add into the expert kernel. Not benched alone.
- End to end, stacked (all five flags) against control, one pair (it landed more than 2 points over the +5% line):
  - Chat traffic at 13 streams: 147.3 -> 158.6 tok/s a stream p50 (**+7.7%**), p10 129.9 -> 141.8, aggregate
    1627 -> 1771.
  - 6 streams 217.7 -> 222.3 (+2%); 1 stream 387.2 -> 414.4 (+7%).
  - Decode drive at 13 streams: 139.1 / 138.4 -> 147.5 / 146.0; host step 7.19 / 7.22 -> 6.78 / 6.85 ms.
  - First token unchanged (p50 0.078 / 0.077 s).
- Gates:
  - Image identical to control in both candidate runs.
  - Greedy repeat identical over 3 cold runs; text 4/4 produced.
  - Constrained answers 12/13 identical to the first control. The odd call (tool 2) differs the same way in the second
    control.
  - Teacher-forced top-1 over each run's 13 constrained answers (teacher = the candidate server): control 0.9666 /
    0.9670, candidate 0.9685 / 0.9670.
- **Verdict: wins.** Merged into fork vision as 901e69b, every flag default off. It is commented in the qwen3-vl job
  yaml as d5a0858. Still open: the QKV weight loads on the Scalar queue on top of this stack
  (QWEN3_VL_MOE_ATTN_QKV_WQ, q3vl-att26-qkvq e958348).
- Logs: /tmp/trf/joblogs/q3vl-v32-logs. Scripts: /tmp/trf/joblogs/q3vl-v32-scripts (run_v32.sh microbenches,
  run_v32e2e.sh end to end, abv.sh one server, pq_layer.py / pq_tail.py profile split). Profiles in the pod:
  /cache/profile/v32_ctl0_*.tar (24 rows) and v32_cand0_*.tar (26 rows).

### 2026-12-22: SGLANG_NEURON_PREFILL_ATTN_FRESH merged (2a97259, default off)

- Tested end to end as the third arm of the expert block rework's pod (node 72, logs /tmp/trf/joblogs/q3vl-pfgat-logs/f2).
- On top of the rework (cbc44b2), host-traced prefill:
  - chat 58.7 ms, moderation 43.8, image 57.5 (-2.6 to -2.8 ms each);
  - a prefix-cache hit with a partial prior is not slower: 43.2 against 43.4 ms. The doubled active segment
    flagged above does not show.
- Gates identical: image, greedy text, forced tool calls, and teacher-forced with a per-token difference of 0.
- **Win.** Merged into fork vision as 2a97259 with the flag off. It is listed, commented, in the qwen3-vl vision job
  yaml (c78b4cd).

### 2026-12-22: split serving with speculative decode against the plain split, same pods (q3vl-spec-pd 48017a3): replay chat +40%, image +42%, tool calls +12% greedy; moderation +6 ms; merged default off

Setup: one prefill pod and one decode pod on node -95, 4 chips each, both servers unpinned, the same plugin
(48017a3) for both arms. Both arms use the full-stack split settings: prefill-local, prefill-first-token, balancer
`--local-max-outstanding 1`, SGLANG_NEURON_MOE_BLOCK_MAP=1, and the customer config.
- Plain control: the decode has grammar row split, greedy tail, buckets up to 26 rows.
- Speculative arm: NEURON_EAGLE3 on both servers with K 2, K_ROWS 8, K_WIDE 1, and buckets 1 8 16.
- Order: control first, then the speculative arm.
- Pinning lesson: two earlier control attempts were pinned. On 8 CPUs, chat at 1 stream did 99 tok/s. On 16 cores plus
  their siblings it did 262, but the mixed replay fell to 56 tok/s with 9.6 requests in flight; the grammar fill and the
  spinning ranks fight for CPU. Both were discarded. Split servers need to run unpinned.

Closed loop, tok/s a stream p50 at 1 / 6 / 13 streams (plain -> speculative):
- Chat: 298 / 167 / 124 -> 316 / 216 / 176.
- Forced tool calls: 195 / 120 / 98 -> 212 / 126 / 100.
- 80/20 mix, chat: 297 / 133 / 99 -> 371 / 181 / 134. Tool calls: 197 / 124 / 99 -> 225 / 138 / 114.
- First token is unchanged (73-90 ms).

The mixed customer replay ran 300 s at the same arrivals (1.955/s, 0 errors). Moderation calls are served on the
prefill. Cells are tok/s a stream p50, plain -> speculative:

| kind | greedy | sampled |
|---|---|---|
| chat | 135 -> 189 | 127 -> 181 |
| chat + image | 138 -> 196 | 131 -> 195 |
| forced tool call | 125 -> 139 | 118 -> 141 |

Moderation end to end, p50 / p90:
- Greedy: 121 / 137 -> 127 / 149 ms.
- Sampled: 126 / 152 -> 127 / 139 ms.
- Alone at 1 stream: 118 -> 122 ms.
So moderation is about 6 ms slower at p50 with speculative decode on split. A customer who cares most about
moderation may keep it off.

Gates:
- 13 constrained answers on both arms: all valid, with the same tool name and keys. The enum answer is identical; the
  free-text values differ.
- Speculative decode: 0 accept failures, 0 tracebacks. The control's tracebacks are the shared-memory cleanup warning of
  the grammar row split.
- The image gate and the teacher-forced check passed on the normal server with the same decode code (section above).

How it works:
- The prefill keeps the draft head's last-row features in a page pool. The pool goes over with the target KV, as
  d-wide entries that match upstream's MHA send layout.
- The decode seeds each new row from those features (CTRL_SEED).
- The speculative algorithm supplies the draft input of a prebuilt batch under the overlap schedule.
- The prefill needs `--watchdog-timeout 3600` when it compiles on its first request.

Logs are in /tmp/trf/joblogs/q3vl-spec-pd-n95.

### 2026-12-22: two attention levers on top of the speculative verify stack, refuted in the 26-row serving profile

- Base: the stack merged as vision 901e69b (IOTA_EARLY, SMALL_ACT, wide OUT_BF16, LOWC_RESID with RESID_MAX=64).
  13-stream speculative profile, rank 0, medians over 48 layers. Stack alone (node 9): attention 67.6 us a layer,
  experts 70.7, all-reduces 14.3 + 13.6.
- QKV weight loads on the Scalar queue (QWEN3_VL_MOE_ATTN_QKV_WQ=a, fork q3vl-att26-qkvq e958348), node 9:
  - The flag took effect: one QKV weight load a layer moved from Sync to Scalar.
  - Attention 67.7 / 67.4 us a layer. The QKV matmul still starts at 22.7 us into the segment, the same as without
    the flag. So the weights were not what held it.
  - Gates: image identical, greedy repeat identical, constrained 10/13 against the first control (the same summary
    near-tie).
  - **Refuted, no gain.** Its plain 13-row bench gain (-4.2 us, ~2.5% of the step) is under the line, so the plain pair
    was not run.
- K gather split 8 + 5 (QWEN3_VL_MOE_ATTN_KGAT=split, fork q3vl-kgat bb72c8d), node 22, which three other pods
  shared (load 35-65):
  - The flag was active (13-row gather logged as 8- and 4-row calls).
  - Attention 65.9 / 66.0 us a layer (-1.7). Experts 71.0 / 71.3 and all-reduces 14.7 + 14.1, both slightly worse
    on the busier node. Net about -1 us a layer, under 1% of the step.
  - The bench's 83.5 -> 74.7 us at 26 rows does not carry over to serving. Gates: constrained 10/13 against the
    first control.
  - **Refuted under 1%.** No timed pair was run. Nothing merged.
- Logs: /tmp/trf/joblogs/q3vl-v32-logs (n9/, n22/). Profiles: /cache/profile/v32_wq0_*.tar on node 9 and
  v32_kg0_*.tar on node 22.

### 2026-12-22: the whole best stack as split serving against vision's defaults, same pod (q3vl-pfatt-best 7744fe3)

- Setup: node ip-192-168-192-72, one pod with all 16 devices (pod q3vl-pfatt-best).
  - Candidate: fork q3vl-pfatt-best 7744fe3 (vision 59c83aa + q3vl-spec-pd), prefill on cores 0-15, decode on 16-31.
  - Control: vision 59c83aa with the job yaml's defaults, prefill on cores 32-47, decode on 48-63.
  - Both arms: the customer config (device grammar, topk_topp, tool args whitespace, qwen parser, 32k context).
  - Servers unpinned. Clients pinned to spare CPUs on the arm's own NUMA node. One arm timed at a time while the other
    sat idle (load average about 60 from idle polling). Order: control, candidate, control, candidate.
- Candidate opt-ins:
  - EAGLE-3 (2 drafts up to 8 rows, 1 above, grammar drafts, buckets 1 8 16).
  - Wide layout plus the 13-row stack (OVSTEP, RESID, OUT_BF16) and the 24-32 row stack (IOTA_EARLY, SMALL_ACT,
    RESID_MAX=64).
  - Prefill: BLOCK_MAP, the expert block rework (five flags), ATTN_FRESH, EXTRA_BUCKETS=1536.
  - REQUEST_BROADCAST_SHM on both servers. On the prefill: PD_PREFILL_LOCAL, PD_PREFILL_FIRST_TOKEN,
    NIXL_AWAIT_POLL_US=100.
  - Balancer: --prefill-first-token --local-max-tokens 32 --local-max-outstanding 1.
  - PREFILL_PACK left off; see the open bug under Known pressure points.
  - ROW_SPLIT and GREEDY_TAIL off; the speculative decode does not use them.
  - The control balancer runs on defaults.
- Pitfalls on the way:
  - Two PD pairs in one pod need --bootstrap-port on each balancer (default 8998). Without it, the control's decodes
    went to the candidate prefill and timed out after 300 s.
  - Pinned runs (16 cores plus siblings) were discarded.
- Closed loop, tok/s a stream p50, candidate pass 1 / pass 2 against control pass 1 / pass 2. Streams 1, 6, 13:
  - chat: 406/423, 243/251, 184/182 against 265/265, 159/159, 124/124.
  - image: 394/400, 243/246, 182/185 against 265/265, 158/158, 124/124.
  - forced tool call: 204/202, 120/118, 93/93 against 169/169, 106/107, 86/86.
- First token p50, ms:
  - chat 66 / 68 / 70 against 88 / 96 / 91.
  - image 81 / 85 / 94 against 102 / 112 / 116.
  - tool 79 / 82 / 85 against 101 / 111 / 110.
- Moderation end to end p50, ms: 108/114, 226/227, 414/417 against 139/140, 246/246, 437/435.
- Mixed customer replay (1.955/s, 300 s, 561 requests, 0 errors). Values are greedy / sampled, pass 1 then pass 2:
  - chat 190/193, 192/191 against 116/119, 112/115 tok/s.
  - image 191/205, 189/198 against 118/120, 115/121.
  - tool 137/140, 137/141 against 109/109, 109/110.
  - moderation end to end p50 117/113, 108/113 against 269/264, 268/264 ms; p90 123-131 against 291-293.
  - chat first token p50 73 against 96-98 ms.
- Gates:
  - Image: GATE PASS on both. The answers differ from each other (61 vs 65 tokens).
  - Greedy text: 0/4 identical. The 13 constrained answers all complete with the right tool, 0/13 identical. This is
    the expected speculative bf16 drift.
  - Teacher-forced on a plain normal server (vision 59c83aa): candidate 4715/4883 = 96.56% of tokens are the
    teacher's argmax, control 4623/4815 = 96.01%.
  - One non-streamed strict forced call (strict 2) from the candidate ran to the 800-token cap. Its risk list keeps
    growing and the JSON stays valid. The streamed run of the same call ended at 284 tokens.
  - 0 tracebacks and 0 accept failures on every server.
- Against the targets:
  - Met: first token 50-100 ms everywhere; moderation ~115 ms alone (108-114) and in the replay (108-117 p50).
  - 285 tok/s: met at 1 stream for chat and image (406-423, 394-400). Not met for tool calls at 1 stream (203), or at
    6 and 13 streams.
- Ledger row ad946a117997af9b. Scripts: /tmp/trf/joblogs/q3vl-pfatt-best-scripts. Logs:
  /tmp/trf/joblogs/q3vl-pfatt-best-logs.

### 2026-12-22: the best stack's 13-stream decode re-profiled (chat and tool calls), and the speculative grammar fill split across host ranks (+22% tool calls at 13 streams, exact; QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT, default off)

Setup: node ip-192-168-192-72, one pod (q3vl-v13prof), the best stack split as in the section above (fork
q3vl-pfatt-best 7744fe3, PACK off, customer config), prefill on cores 0-15, decode on 16-31, servers unpinned. Rank 0
of the decode had the host trace on, and a device profile of 2 decode steps taken at steady 13 streams. Each load ran
196 requests at 13 in flight. Speeds with the trace on match the section above (chat 183.4 tok/s a stream, tool calls
89.9).

**Chat at 13 streams (26 verify rows), one decode step:**
- Host period: median 9.57 ms. Rank 0 waits 6.3 ms of it for the device, so the device sets the pace. The device is
  idle about 0.04 ms between steps.
- Device step: 9.53 ms. Per layer (median over 48 layers): attention 70.4 us, experts 68.4, two all-reduces 14.7 +
  14.9. That is 3.38 + 3.28 + 1.43 ms.
- Tail: 1.32 ms. Final norm and LM head ~0.16, verify sampler ~0.75, draft head ~0.41. Layer spread and head: 0.12.
- The rows add up to 9.57 ms (bottleneck tables in the logs directory, tables_chat.md and tables_tool.md).
- Ceilings (estimates from the 26-row section above): attention ~25 us a layer (1.20 ms), experts ~31 (1.49),
  all-reduces ~20 (0.96), tail ~0.3. That is a 3.95 ms floor.
- Ranked by measured minus ceiling: attention 2.18 ms, experts 1.79, tail 1.0, all-reduces 0.47.
- Accept length: 1.72 tokens a step (78,204 decoded tokens over 45,393 request-steps). 285 tok/s a stream needs a step
  of 6.0 ms or less at this accept length.

**Forced tool calls at 13 streams, one decode step:**
- Host period: median 16.42 ms.
- Device step: 9.45 ms. It is the same NEFF as chat, with the same layer medians (70.0 / 67.4 / 15.0 + 15.0 us) and the
  same tail (1.32 ms).
- About 7 ms of each step is exposed host time. The mask for step n+1 needs step n's tokens. So after rank 0's device
  finishes, the host does this before the next submit:
  - grammar advance ~0.1 ms;
  - the mask fill over the drafts, 2.58 ms (SGLang's generate_token_bitmask: 13 requests x fill, accept draft, fill,
    roll back), inside _note_spec_grammar 2.87;
  - mask shard and upload ~0.5;
  - submit 0.83.
  - The remaining ~2.7 ms is rank skew and launch. In the profiled step, rank 0's device waited 2.1 ms at the start
    barrier for the slowest rank. Every one of the 16 ranks fills all 26 rows itself.
- Ceiling of the host part: ~0.5 ms (one request's fill on each rank, plus a meeting), an estimate. The gap is ~6.4 ms,
  the largest of either kind.
- Accept length: 1.46 tokens a step (69,939 over 47,927). 285 tok/s needs a step of 5.1 ms or less.
- Not refuted before. The plain-decode row split (the ledger's grammar mask fill split across host TP ranks) was
  measured at a 0.84 ms fill. The speculative fill is 3x that, and the speculative decode did not use the row split.

| step | chat | tool calls |
|---|---|---|
| device (layers + tail) | 9.53 ms | 9.45 ms |
| exposed host + rank skew | 0.04 | ~6.9 |
| period (median) | 9.57 | 16.42 |
| tokens a step | 1.72 | 1.46 |

**Lever: QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT=1** (fork q3vl-spec-gsplit 371c6e9; test mode `check` in d030a6d).
- What it does: the host's TP ranks fill a speculative grammar step's verify-row masks together. Request j is filled
  by rank j % 16, with SGLang's own traverse_tree, into one shared-memory bitmask (SharedGrammarRows.fill_groups). The
  ranks then meet and every rank reads the whole mask.
- It is exact: the same rows are filled the same way, and the grammar rolls back after its drafts.
- Host-only. Its compile cache is a copy of 7744fe3's, restamped with the new kernel-source digest. No graph changed:
  no compile ran.
- Kill line: +5% tool tok/s a stream at 13 streams over both controls.
- Same pod. Control on cores 0-31, candidate on 32-63. Order: control, candidate, control, candidate. Tool calls
  greedy, tok/s a stream p50:
  - 13 streams: **93.9 / 96.3 -> 116.3 / 116.6 (+22%)**.
  - 6 streams: 116.5 / 123.5 -> 136.5 / 138.9 (+15%).
  - 1 stream: 196.4 / 210.7 -> 199.3 / 211.0 (flat).
  - Chat at 13 streams: 183.0 / 184.3 against 179.1 / 179.1. Chat has no grammar, so this is the second pair's own
    speed (the flag-off run on that pair is below).
  - First token unchanged (77-84 ms).
- Host trace at 13 streams (tool calls):
  - step 16.45 -> 12.94 ms;
  - mask fill 2.96 -> 0.96 ms (0.63 of it in the shared fill, of which 0.37 is the wait for the slowest rank);
  - device done to submit 3.48 -> 1.53 ms;
  - rank 0's wait for the device 9.42 -> 7.56 ms (less skew).
- Gates:
  - In check mode, SGLang's own fill ran beside the split one on every rank: **0 of 7,000 steps differed on each of the
    16 decode ranks**. That run was 196 tool calls at 13 streams plus the 13 constrained answers.
  - CPU test with 4 gloo ranks, xgrammar on the tool schema, 40 steps of valid, refused, absent and out-of-range drafts:
    byte-equal, and the grammar state was equal across ranks after.
  - Constrained answers (13, streamed, one at a time) are not byte-stable from run to run even on the control: control
    2 matched control 1 on 2/13. Every candidate run completes 13/13 with the right tool. The enum answer flips between
    two whitespace forms on both arms (candidate run 1 one form, run 2 the other).
  - Cross-pair control, the candidate pair with the flag off (d030a6d, flag 0): tool calls at 13 streams 91.4 tok/s, so
    the flag is +27% on its own pair. Its constrained answers match control 1 on 1/13, as the controls match each other.
  - 0 tracebacks besides the shared-memory cleanup warning of the row split (resource_tracker KeyError at shutdown).
    0 accept failures.
- **Verdict: wins (exact, +22% tool calls at 13 streams, +15% at 6).** Tool calls at 13 streams go 93 -> 116 against
  the 285 target. Not merged into vision in this run; the flag stays default off on q3vl-spec-gsplit.
- Next for tool calls:
  - The step is now 12.9 ms against a 9.45 ms device step. Still exposed: 1.5 ms after the device finishes, of which
    0.37 is the wait for the slowest rank's fill, plus 0.84 of submit and the remaining skew.
  - The chat step's largest gaps are attention (2.18 ms over its ceiling) and experts (1.79). The levers there are in
    the refuted list.
  - Accept length is the other lever: 1.72 chat and 1.46 tool calls of a possible 2 at one draft.
- Ledger rows: ed276ac96e36484a (profile) and d11d691373516495 (the row split). Scripts: /tmp/trf/joblogs/q3vl-v13prof-scripts (prof.sh profile run, ht.py host-trace step
  split, pq_layer.py / pq_tail.py device split, go2.sh / ab.sh the A/B, go3.sh check and flag-off runs, test_gsplit.py
  CPU test). Logs and tables: /tmp/trf/joblogs/q3vl-v13prof-logs. Profiles: /cache/v13prof/prof_chat1.tar and
  prof_tool1.tar on node 72.

### 2026-12-22: a longer EAGLE-3 draft at 13 streams (2 and 3 drafts against 1, fork vision a8c92f6): refuted

Question: do 2 or 3 drafts a step raise the per-stream speed at 13 streams, where the best stack drafts 1 (26 verify
rows)? Kill line: tokens a step x 1000 / step ms must beat draft 1 by more than the control's spread, for chat and for
forced tool calls.

- Setup: node ip-192-168-192-72, one pod (q3vl-draftlen), fork vision a8c92f6, the best split stack (all winning
  opt-ins, PREFILL_PACK off) plus QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT=1, customer config. Servers unpinned.
  - One prefill (cores 0-15) served every decode. Its settings are the control's (QWEN3_VL_SPEC_K=2).
  - Draft 1, the control: QWEN3_VL_SPEC_K=2 up to 8 rows, 1 above (cores 16-31). Its cache was a copy of d030a6d's,
    which has the same kernel-source digest.
  - Draft 2: QWEN3_VL_SPEC_K=2 in every bucket, so 39 verify rows at 13 requests (cores 32-47). Clean cache. Only the
    13-request bucket was compiled (the top bucket is 13, the server's max running, not 16).
  - Draft 3: QWEN3_VL_SPEC_K=3, 52 rows (cores 48-63). Clean cache.
  - No code change was needed: the plugin already takes 1 to 4 drafts.
- Method: one arm timed at a time, order draft 1, draft 2, draft 1, draft 2. Each pass ran 196 forced tool calls, then
  196 chat requests, at 13 in flight. Step time and request-steps come from the decode's rank-0 host trace (13-request
  steps only). Tokens a step = completion tokens / request-steps.
- Results (two passes each):

| arm | chat tokens a step | chat step ms | chat rate | tool tokens a step | tool step ms | tool rate |
|---|---|---|---|---|---|---|
| draft 1 | 1.771 / 1.756 | 9.57 / 9.58 | 185.0 / 183.3 | 1.483 / 1.511 | 12.94 / 12.93 | 114.7 / 116.9 |
| draft 2 | 2.155 / 2.152 | 11.85 / 11.85 | 181.8 / 181.6 | 1.677 / 1.724 | 14.84 / 14.81 | 113.0 / 116.4 |

- The second draft adds 0.39 tokens a step on chat and 0.20 on tool calls. It costs 2.28 ms of chat step (draft head
  plus 13 more verify rows) and 1.89 ms of tool step. The rate is -1.5% on chat and -0.9% on tool calls, inside or
  under the control's spread (1-2%).
- Client tok/s a stream p50: chat 185.3 / 183.4 against 186.2 / 187.1; tool calls 114.4 / 116.5 against
  112.4 / 115.6. Chat p90 is worse with 2 drafts (174 / 174 against 163 / 162).
- Draft 3 did not start. The decode's warm-up compile failed twice on a clean cache, the second time with
  QWEN3_VL_MOE_ATTN_IOTA_EARLY=0 and SMALL_ACT=0. The error is neuronx-cc NCC_IGCA108 ("tensor with loop-carried
  dependency has to be defined outside of loop") in nkilib attention_tkg.py's _tile_sum_reduction, under the plugin's
  _attention_block_tkg_lnc0, at B*S_tkg = 52.
- Draft 3 is closed by estimate. About 2 ms more step (14.1 ms chat, 16.7 tool) would need about 2.6 tokens a step on
  chat and 1.9 on tool calls just to tie. Each later draft is accepted less often (the second added 0.39 / 0.20), so a
  third draft reaches about 2.4 and 1.8 at best. That does not justify working around the compiler error.
- Gates: 13/13 constrained answers complete with the right tool on both arms, 0 accept failures. The only tracebacks
  are the row split's known resource_tracker shutdown warning.
- **Verdict: refuted.** At 13 streams the verify step is device-bound. Each extra draft costs about as much step time
  as it returns in tokens. Draft 1 stays.
- Ledger rows 6fbf50906f9452c5 (2 drafts) and b4831c3889098593 (3 drafts). Scripts:
  /tmp/trf/joblogs/q3vl-draftlen-scripts (srv.sh, bal.sh, run.sh, one.sh, acc.py). Logs:
  /tmp/trf/joblogs/q3vl-draftlen-logs.

### 2026-12-22: forced tool calls at 13 streams split per host rank, and the grammar host path in plain Python (QWEN3_VL_SPEC_GRAMMAR_LEAN, +4.3% tool calls at 13 streams, exact, merged default off)

Setup: node ip-192-168-192-72, one pod (q3vl-toolhost), fork vision 9eb6d13, the best split stack (all winning
opt-ins, PREFILL_PACK off) plus QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT=1, customer config. One prefill (cores 0-15) served
every decode. Servers unpinned. Every one of the 16 decode ranks wrote a host trace. A step's rows were aligned across
ranks by the row split's meeting, which ends within microseconds on every rank (scripts xr.py and seg.py).

**The tool-call step at 13 streams, control (12.94 ms, client 113.7 tok/s a stream with every rank traced):**
- Device done to the end of the meeting: 1.18 ms.
  - The ranks see the device finish within 0.16 ms of each other.
  - Grammar advance (SGLang's barrier, over all 13 requests on every rank): 0.10.
  - Draft and chain setup in torch: 0.29. Its readback is only 0.05 of that; the rest is small torch ops.
  - Fill of the slowest rank's request: 0.42 (the median rank's is 0.27). Then the meeting.
- Meeting end to the last rank's submit: 1.55 ms.
  - Mask shard and upload: 0.41. Of that, the staged compare and copy is 0.14 and the unpack 0.04.
  - Submit: 0.80 (chat's is the same; queueing hides it there).
  - Spread of submit ends over the ranks: 0.51.
- Last submit to the next device done: 10.31 ms. That is the 9.45 ms device step plus 0.86 of launch and completion
  latency, which only a queued step hides. The host cannot move it.
- The pieces add up to 13.03 ms against a 12.96 ms period.
- Ceilings (estimates): before the meeting ~0.45 (the spread, the advance and one request's fill); after it ~0.95
  (submit, ~0.1 of upload, ~0.1 of spread); then the device step and its latency.
- Ranked by measured minus ceiling: after the meeting ~0.6 ms, before it ~0.7, device side ~0.86 (not a host lever).

**Checked against the list first:**
- Reading the drafts with the step's tokens: refuted by the trace. That readback is 0.05 ms. The code was built and
  dropped.
- Filling the next step's mask ahead, while the device runs: closed. Row 0 of step n+1 needs the grammar after step
  n's accepted tokens (the target's token, any of the vocabulary) and row 1 needs step n's new draft. Both come out at
  the end of step n.
- Moving the grammar advance off the path: 0.10 ms, under any kill line.
- The rank skew: the ranks finish within 0.16 ms of each other. What looked like skew is each rank's host path after
  device done and the 0.5 ms spread of their submits.

**Lever: QWEN3_VL_SPEC_GRAMMAR_LEAN=1** (with ROW_SPLIT; vision, default off):
- Each request's draft chain is read as ints, not torch tensors.
- Each rank's requests are filled by eagle3.fill_chain. It does SGLang's traverse_tree walk of a chain, with ints for
  its scalar tests: the same fill_vocab_mask, accept_token and rollback calls in the same order.
- The mask shard goes into one of 3 fixed device buffers of its shape (device_io.UploadRing). This replaces the staged
  compare, the copy and a new device tensor each step.
- It is host-only. The compile cache is the control's, restamped for the new kernel-source digest. No graph changed.
- Test modes: `QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT=check` compares SGLang's fill with the lean one every step.
  `QWEN3_VL_SPEC_GRAMMAR_LEAN=switch:<path>` is on while the file exists, so one server can time both arms. The ranks
  need not switch on the same step, because both arms fill alike.
- Kill line: +3% tool tok/s a stream at 13 streams over both controls on the same server.

**A/B on one server** (cores 32-47, every rank traced on both arms). The flag was switched between passes. Order:
off, on, off, on. Tool calls greedy, client tok/s a stream p50:
- 13 streams: **121.8 / 122.1 -> 127.0 / 127.5 (+4.3%)**. Step 12.26 / 12.24 -> 11.80 / 11.80 ms (-3.7%), at the same
  1.51 tokens a step.
- 6 streams: 146.6 / 148.0 -> 152.7 / 152.2 (+3.5%).
- 1 stream: 228.3 / 229.0 -> 236.9 / 236.3 (+3.4%).
- Chat (no grammar, so no changed code runs):
  - 13 streams 185.0 / 187.2 against 189.9 / 186.1, step 9.56 / 9.57 against 9.58 / 9.57;
  - 6 streams 242.2 / 229.7 against 225.0 / 224.4, and 1 stream 438.6 / 409.4 against 378.8 / 382.8. That is chat's
    own run-to-run spread at 1 and 6 streams (5-7%).
- Step split, off -> on:
  - device done to meeting end 0.78 -> 0.51 (setup 0.30 -> 0.12, slowest fill 0.27 -> 0.20);
  - meeting end to last submit 1.29 -> 1.13 (upload 0.38 -> 0.26);
  - device side 10.21 ms, unchanged.

**Gates:**
- Check mode on its own server, 196 tool calls plus 196 chat plus the 13 constrained answers: **0 of 7,000 steps
  differ on each of the 16 decode ranks**.
- CPU test (test_lean.py), xgrammar on the tool schema, chains of 1 and 2 drafts (valid, refused, past the
  vocabulary, none), 60 steps: masks byte-equal, and the grammar state equal after. The fill of 13 requests drops from
  1.12 to 0.32 ms.
- 13 of 13 constrained answers complete with the right tool on every arm. They are not byte-stable from run to run on
  either arm (0/13 between passes), as known.
- 0 accept failures. The only tracebacks are the row split's resource_tracker KeyError.

**Slot caution.** A first A/B put the control on cores 16-31 and the candidate on 32-47. It showed 12.97 / 12.97 against
12.34 / 12.35 ms. But the flag off on cores 32-47 ran 12.21-12.26 ms, with its host pieces 10-20% faster (submit 0.71
against 0.80). Part of that may be the load: that run had three servers up instead of four. A cross-slot A/B of a
host-bound change needs a flag-off run on the candidate's own slot, under the same load.

- **Verdict: wins (exact, +4.3% tool calls at 13 streams, +3.5% at 6, +3.4% at 1).** Merged into vision default off.
  Tool calls at 13 streams are at about 127 tok/s a stream against the 285 target.
- Next for tool calls: after the meeting, the submit (0.72 ms) and its spread over the ranks (0.23). On the device
  side, 0.76 ms of launch and completion latency. A grammar step cannot queue behind the one before it, so neither is
  hidden.
- Ledger rows: 358c929498d282eb (the split), 2fe8dfb1770794de (the lever), 1f6cb05e23a24cb1 (the one readback),
  0df2af2a53f66c97 (fill-ahead closed), 80f9c382a6daf20b (a crashed start: cores held by a killed launcher's scheduler
  processes). Scripts: /tmp/trf/joblogs/q3vl-toolhost-scripts (srv.sh, go.sh, off.sh, sw.sh, ab.sh, xr.py, seg.py,
  test_lean.py, mb.py). Logs and splits: /tmp/trf/joblogs/q3vl-toolhost-logs (splits.txt). Traces:
  /cache/toolhost/ht_* on node 72.

### 2026-12-22: the 26-row verify attention's serial path by engine; the norm and QKV whole on each core (QWEN3_VL_MOE_ATTN_QKV_NOSHARD, +3.8% chat at 13 streams with LOWC_OMS=vector, merged default off)

Setup: node ip-192-168-192-72, pod q3vl-att26, fork vision 51b9958 plus this branch. Split serving as in the tool-call
section above: one prefill (cores 0-15), the control decode (16-31) and two candidate decodes (32-47, 48-63), each with
its own balancer. Timed one arm at a time: control, candidate, second candidate, then the same again. Chat at 13
streams is 196 requests, greedy.

**Ideas already measured at 13 or 26 rows.** None was repeated here.
- Attention:
  - x load (NORM_DMA_MAX_ROWS), small loads off Sync (SMALL_ACT), QKV weights on Scalar (QKV_WQ), the mask iota
    (IOTA_EARLY).
  - The K read: cap, KDMA_CAP, KGAT split, page and PE transposes; pre-transposed K; bigger blocks; skipping unused
    blocks.
  - The residual add fused in (ATTN_RESID), NOSPLIT, BSHARD and its pad, the 13-row exchange.
- Experts: slot skip, slot cap, runtime loops, MX and double-row fp8, two slots a matmul, OUT_BF16, OVSTEP, RESID,
  QMAP, WSPLIT and RWQ.

**Where the 70 us of attention go.** Serving profile from the section above (prof_chat1), layer 24, rank 0, both
physical cores. Times are in us from the end of the experts' all-reduce.
- 0-14.4: x lands at ~12 and the norm runs 12.2-14.4. Each core normalizes 13 of the 26 rows: nkilib's rmsnorm_tkg
  splits the rows over the cores above 18 rows.
- 14.4-26.9, the first gap. The norm's halves are traded with a sendrecv (rmsnorm_tkg.py:244), and the QKV matmul
  (qkv_tkg.py:1631) waits for it.
  - On core 0, the sendrecv's Sync trigger waits for the GpSimd queue's K gather-transposes (attention_tkg.py:2380):
    19.8-25.2 us.
  - Its GpSimd control sits behind the same gathers.
  - So the QKV matmul starts at 26.9, against ~15 at 13 rows, where there is no split.
- 28.8-33.9, the second gap: the QKV partial-sum sendrecv (qkv_tkg.py:1224) and its bf16 add (qkv_tkg.py:1231).
- 34-38: q/k norm and RoPE. 38.9-43.2: QK. ~42-44: softmax. 48.2-53.2: PV, waiting for the V gather on GpSimd
  (DMA_INDIRECT, 23.6-26.9 and later) and for the softmax exchange.
- 54.6-63.5, the third gap. The expert kernel's prologue sits on GpSimd ahead of the attention's last exchange (the
  sb2sb at 59.2-62.7).
  - It is two overflow-buffer memsets of 2.3 us each (moe_lowc_bf16.py:624) and the routing iotas.
  - On core 1, two Vector ops (moe_lowc_bf16.py:359 / 363) wait behind them until 62.
  - The output projection starts at 63.5. The all-reduce trigger is at 68.4.
- None of the refuted ideas addressed these gaps. QKV_WQ and SMALL_ACT moved loads that were not what held the QKV.

**Where the 68 us of experts go** (same layer; nothing was tested on them in this run):
- 0-12.2: the prologue. Residual add, norm, router, route slots; the first weight DMA is at 12.2.
- 12.2-50.3: the weight stream on Sync (moe_lowc_bf16.py:140, 256 DMAs).
- 15.6-60.4: the Tensor engine (gate/up :678, down :727).
- 60.4-70.2: the tail. PSUM copies :903/904, the cross-core partial exchange, add :907, cast :886, store :890, then the
  graph's model.py:278 and the barrier.
- Ceiling ~31 us. The tail (~10 us against ~3) and the prologue (~12 against ~5) are the parts not yet tried at 26
  rows.

**Hypotheses and kill lines:**
1. QWEN3_VL_MOE_ATTN_NORM_NOSHARD=1: the norm on all rows on each core (no row split, no exchange). Exact. Kill line:
   chat +3% at 13 streams.
2. QWEN3_VL_LOWC_OMS=vector (an existing knob): the overflow memsets on Vector, off GpSimd. Exact. Kill line: -3 us
   a layer.
3. QWEN3_VL_MOE_ATTN_QKV_NOSHARD=1: the norm and the QKV both whole on each core, so there is no exchange before QK.
   nkilib's rmsnorm_tkg and qkv_tkg see one program. It costs the other half of the QKV matmuls and 1 MB of QKV
   weights a core. Not byte-equal: one fp32 QKV sum instead of two bf16 partials. Kill line: chat +3% at 13 streams
   over both controls, teacher-forced no worse than the control.

**Microbench** (attn_verify_bench, one logical core, 4->8 layer slope, two passes, us a layer):
- NORM_NOSHARD: 13x2 70.75 / 70.7 against 69.4 / 69.6; 8x3 56.3 against 56.1. sha256 identical at 1/4/8 layers. The
  bench has no serving-style K prefetch, so the stall does not show.
- QKV_NOSHARD: 13x2 63.75 / 63.95 against 69.4 / 69.6 (**-5.7**); 8x3 50.1 / 50.0 against 56.2 / 56.1 (-6.1).
  Against the control at 1 layer, 13x2: max abs 3.7e-4, mean abs 5.6e-5, max |ref| 6.4e-2. That is the size of the
  kernel's bf16 error against torch (3.1e-4 at 13x1).
- OMS (moe bench, 26 rows wide, stack flags): vector 69.9 against 67.6 / 67.6, sha256 identical. scalar does not
  build (fake-tensor RuntimeError).

**Serving, first pair:** control vs NORM_NOSHARD vs NORM_NOSHARD + OMS=vector (exact).
- Chat at 13 streams, tok/s a stream p50 (host step median, ms):
  - control 184.9 / 182.4 (9.571 / 9.570);
  - norm 183.5 / 182.6 (9.435 / 9.425, -1.5%);
  - norm + OMS 182.4 / 185.0 (9.368 / 9.370, -2.1%).
- Device profile of the norm + OMS arm: attention 62.8 us a layer, against 68.4 in prof_chat1. Experts 70.0.
  - With the norm's exchange gone, the QKV exchange became the gate. Its trigger now waits on the K gather at
    26.3-29.1, and the QKV result is held to ~36.
  - The tail moved: the output projection at 51.0 against 54.3, the memsets on Vector at 1.2 us each.
- **Both refuted** under their lines: step -1.5% / -2.1%, chat tok/s flat. Each was exact.

**Serving, second pair:** control vs QKV_NOSHARD vs QKV_NOSHARD + OMS=vector. Profile pass first, then timed.

| arm | chat 13 tok/s | step ms | chat 6 | chat 1 | tool 13 (step ms) |
|---|---|---|---|---|---|
| control | 181.9 / 182.0 | 9.569 / 9.574 | 228.8 / 230.2 | 382.0 / 382.3 | 117.2 / 120.1 (13.00 / 12.94) |
| QKV_NOSHARD | 186.4 / 187.8 | 9.255 / 9.252 | 260.5 / 257.9 | 436.4 / 401.4 | 118.2 / 118.2 (12.65 / 12.67) |
| + OMS=vector | **189.1 / 188.8** | **9.146 / 9.142** | 246.8 / 257.9 | 384.9 / 393.9 | 118.5 / 119.3 (12.57 / 12.56) |

- Tokens a step at 13 streams, chat: 1.73 / 1.73 control, 1.71 / 1.74 and 1.71 / 1.72 for the candidates.
- Tool calls run 1.50-1.51 tokens a step on both candidate slots against 1.53 / 1.55 on the control slot. Their greedy
  outputs are longer there too (out 345-363 against 335). The exact candidates of the first pair show the same on
  those slots, so this is the slot, not the change.
- Device profile, rank 0, 26 rows, us a layer (attention / experts / the two all-reduces), and device step:
  - control 69.0 / 70.2 / 15.3 + 14.9, 9.567 ms;
  - QKV_NOSHARD 62.6 / 70.0 / 14.3 + 15.4, 9.219 ms;
  - with OMS 60.2 / 70.5 / 14.4 + 14.8, 9.140 ms.
- What moved, in us from the experts' all-reduce:
  - the QKV is done at 17.7 instead of 23.9;
  - QK starts at 18.8 instead of 29.6;
  - PV is at 37-45 instead of 42-54;
  - the output projection is at 46.5-55.6 instead of 54.9-64.4.
- Teacher-forced top-1 of the 13 constrained answers. The teacher is the control's balancer; its one-token
  /generate is answered by the plain prefill.
  - control 0.9671 / 0.9665; QKV_NOSHARD 0.9658 / 0.9676; with OMS 0.9636 (one set).
  - The OMS arm's attention numerics are the QKV arm's, and its expert change is exact. So 0.9636-0.9676 is the spread
    of identical numerics, and the candidate's mean (0.9667) equals the control's (0.9668).
- All 13 constrained answers complete with the right tool on every arm. 0 accept failures. The only tracebacks are
  the row split's resource_tracker KeyError.
- **Verdict:**
  - QKV_NOSHARD + LOWC_OMS=vector **wins**: chat at 13 streams 182.0 -> 189.0 tok/s a stream (+3.8%, both runs over
    the +3% line), step -4.5%, 6 streams +7-12%. Merged into vision default off.
  - QKV_NOSHARD alone: +2.5% / +3.2%, step -3.3%. One run is under the line. It is kept as the stack's base.
  - The 285 target needs a 6.2 ms step; this is 9.14.

**What is left on the attention path, at 60 us a layer:**
- With the QKV exchange gone, the V gather is the gate. It runs on GpSimd's software DGE after the K gather
  (24.2-36.6 us, ~2.1 MB at ~170 GB/s), and PV waits for it.
- Then the softmax/output exchange (sb2sb, 38.9-44.4, which waits for the other core) and the tail to the output
  projection at 55.5 (a 13-row DMA_INDIRECT and a second sb2sb).
- The V gather on a hardware queue would need one register-addressed DMA per page. The K version of that (KGAT=page)
  was 152 against 83 us a layer, so it is closed by estimate.
- What remains is a layout or allocation change: the KV cache laid out so one request's K and V for a core are one
  contiguous run (one DMA each, ~11 us at 614 GB/s for both), or the V read on the second core's queue in parallel
  with K. Neither is built.

**Next for experts:**
- The tail (~10 us) and the prologue (~12 us) are the movable parts.
- Removing the tail's cross-core partial exchange, like T1_NOX at one row, would save ~3 us a layer (~1.5%) and is not
  exact.

Ledger rows: 8194dbb3c456c691 a43aed36bccf47da e8b18eb059b09867 ac28d8b7386c61d8 bccddedc6dfb7004 de9e6f7292aa6ee2 40ed2f7cc369b77b f23fbe768d7e6c0c. Scripts: /tmp/trf/joblogs/q3vl-att26-scripts (pod.yaml, prep.sh, srv.sh, go.sh / go2.sh,
ab.sh, vb.sh, ana.sh, conv2.sh, pq_a26.py, pq_seg26.py, pq_ops.py, pq_dmaw.py, pq_pkt.py). Logs:
/tmp/trf/joblogs/q3vl-att26-logs/d1222 (layer dumps, bench logs, run1_norm_ab.tgz, run2_qkv_ab.tgz,
run2_profile_tables.tgz). Profiles: /cache/att26/prof_{ctl,cand,chk}.tar on node 72 (second pair).

### 2026-12-22: the 26-row verify V gather's index table from the host (QWEN3_VL_MOE_ATTN_VIDX_PRE, exact; chat at 13 streams refuted under its line, tool calls at 13 streams +3.5%, merged default off)

Setup: node ip-192-168-192-72, pod q3vl-vgather, fork vision 1c04490 plus this branch (b09a052). Split serving: one
prefill (cores 0-15), the control decode (16-31) and the candidate decode (32-47), each with its own balancer. Both
arms run the best stack with ROW_SPLIT, LEAN, QKV_NOSHARD and LOWC_OMS=vector. Timed one arm at a time: control,
candidate, control, candidate.

**What holds the V gather.** In the QKV_NOSHARD + OMS profile of the section above, GpSimd finishes issuing the K
gather at 19.5 us, but the V gather (DMA_INDIRECT) starts only at 24.4.
- Its wait is the V index table. nkilib's `_rearrange_indices_for_batched_dma` (attention_tkg.py:6004/6021) builds the
  "snake" order the batched V dma_copy reads, in every layer: an SBUF -> HBM copy, then a DMA transpose back.
- The transpose's trigger on Sync waits for the K gather's completion. The table lands at ~23.1.
- Then the V transfer runs to 36.6, and PV waits for it. The softmax is done at 30.5.
- So the gap is neither the queue nor the DMA rate.

**Hypotheses and kill lines** (set before the runs):
1. QWEN3_VL_MOE_ATTN_VIDX_PRE=1 (with BLKPRE): block_table_prep builds the same snake-ordered table on the host as a
   third plane. The kernel loads it with the other block tables, and the rearrange returns it. Exact: the same
   integers. Kill lines: microbench -2 us a layer at 13x2; serving host step -2% and chat at 13 streams above both
   controls.
2. The V gather on a second DMA queue, or split over the two cores. Closed by the profile:
   - indirect gathers go only through GpSimd's software DMA;
   - each core already gathers its own half of the prior;
   - the gap is the index table.
3. A KV layout with each request's K and V contiguous per core. It needs an allocator change and was not built.

The host table was checked in the pod against the kernel's rearrange at 13, 16, 8 and 12 rows on the 2048 context, and
at 13 rows on the 4096 context (batch 1 there, so the table is unused).

**Microbench** (attn_verify_bench, 4 -> 8 layer slope, control QKV_NOSHARD=1 + LOWC_OMS=vector, us a layer):
- 13x2: 63.83 / 63.65 -> **54.53 / 54.40** (-9.3).
- 8x3: 50.10 / 50.25 -> 48.90 / 48.45.
- sha256 identical at 1, 4 and 8 layers on both shapes. Passes.

**Serving, 13 streams, 196 requests each, greedy:**

| arm | chat tok/s a stream | chat step ms | tool tok/s a stream | tool step ms |
|---|---|---|---|---|
| control | 188.9 / 188.4 | 9.139 / 9.144 | 128.6 / 130.1 | 11.937 / 11.939 |
| VIDX_PRE | 193.2 / 188.5 | 9.041 / 9.040 | **133.6 / 134.1** | **11.290 / 11.277** |

- Chat tokens a step: 1.726 / 1.723 control, 1.747 / 1.704 candidate.
- Device profile, rank 0, layer 24 (us from the experts' all-reduce):
  - attention 60.8 -> 55.9 us; experts 69.9 -> 70.6;
  - V gather 24.45 -> 19.06; PV 37.0-40.8 -> 32.3-36.1; the output projection 55.2 -> ~51.
  - QK now runs in two parts (20.7-22.7 and 24.6-26.3) around the V issue on GpSimd.
- The -4.9 us of attention a layer (~235 us a step over 48 layers) shows as only -0.1 ms of host step in chat. In tool
  calls the step drops by 0.65 ms.

**Gate.**
- The kernel is exact: bench outputs are byte-identical.
- Serving outputs differ between the two decode slots, as with the earlier exact arms. 2 of the 13 constrained answers
  are identical, and token counts differ.
- Teacher-forced top-1 of the 13 constrained answers against the control's server: control 0.9645, candidate 0.9644,
  inside the earlier spread of identical numerics (0.9636-0.9676).
- All 13 constrained answers complete as valid JSON with the right tool on both arms. 0 accept failures. The only
  tracebacks are the row split's resource_tracker KeyError.

**Verdict.**
- Chat at 13 streams is **refuted** under its line: step -1.1%, and one of the two runs is inside the control.
- Tool calls at 13 streams: +3.5% tok/s and step -5.5% on both runs. No line was set for tool calls before the run, so
  this needs its own confirming pair.
- Exact, so merged into vision default off.
- The 6.2 ms target is still far: chat step 9.04 ms.

**Next.**
- Why the attention saving does not reach the chat step: profile more than rank 0, to see whether the all-reduce
  absorbs it as rank skew.
- QK's split around the V issue on GpSimd.

Ledger rows: 9b4b535295f32be6 597486879b377b61 17eabb3a32e44002 and the closed second-queue / two-core / layout row (no config id). Scripts:
/tmp/trf/joblogs/q3vl-vgather-scripts (pod.yaml, prep3.sh, srv.sh, go3.sh, ab.sh, vb.sh, ana.sh). Logs:
/tmp/trf/joblogs/q3vl-vgather-logs/vg_logs.tgz. Profiles: /cache/vgather/prof_{ctl,cand}.tar on node 72.

### 2026-12-22/23: the 26-row verify expert layer's serial path; overflow tiles with their own buffers (QWEN3_VL_LOWC_WIDE_OVNOB, bench -5.3 us a layer, refuted in serving, default off)

Setup: node ip-192-168-192-72, pod q3vl-moe26, fork vision 415b405 plus this branch. Split serving: one prefill
(cores 0-15), control decode (16-31), candidate decode (32-47) and a check decode (48-63), each with its own balancer.
All arms run the best stack with ROW_SPLIT, LEAN, QKV_NOSHARD, LOWC_OMS=vector and VIDX_PRE=1. Timed one arm at a
time: control, candidate, control, candidate.

**Where the 70 us go** (layer 24, rank 0, best stack; engine_overlap over the expert window):
- Prologue 0-12.2 us is one dependent chain: x and h land at ~2.9, the add takes 1.1 on 26 partitions, the PE
  transposes 1.8, then the router matmuls, max8 and the count matmul. Vector work off the routing path (xr :575,
  xT :579, the acc memset :638) delays the routing ids by ~1-2 us. The first weight DMA goes out at 12.2.
- Weights: 11.6-12.6 MB a core land at ~500 GB/s from 12 to 40 us, near the DMA ceiling.
- Sync issues every main slot's weight DMA, even the ones routing leaves unused (skipped by oob, but still issued,
  0.7-0.86 us a slot), until 50.7 us on core 0 and 51.9 on core 1. The last tiles' gate/up waits ~6 us for those
  skipped DMAs to complete; the last tile's chain then runs to 58-61.
- Tail 8.5-10 us: PSUM copies 1.2, the cross-core sendrecv 2-4.6 (core 1 runs ~2.7 us later), add and cast 1.1,
  store ~1, barrier and collective launch ~3.
- Tensor is busy 39-40 of 69.6 us.

Why: real routing at 26 rows fills ~39 slots a core, but the uniform-routing static plan puts slots up to 55 in main
tiles (7 of 8 plus overflow 56-63), so Sync spends ~10 us issuing skipped loads behind the real ones.

**Hypotheses and kill lines** (bench -3 us a layer at 26 rows, ACTIVE=84 for ~39 slots a core as in serving; serving
chat at 13 streams +3% over both controls and step -2%):
1. Fewer static main tiles (LOWC_STATIC=5/6): control 69.3-69.7; 76.3/76.4 and 73.5/73.9; STATIC=5 with OVSTEP=2
   82.5. Refuted: the extra overflow tiles share one or two buffers and serialize.
2. Issue the high slots' DMAs on another queue (an experimental WIDE_HIQ, not kept): best 67.7-67.95 (slots past 48 on
   GpSimd). Refuted under the line.
3. The last main tile unsplit (LOWC_LAST=0): 71.8/71.9. Refuted.
4. More main buffers (NBUF): 26 rows NBUF=5 66.1 (four runs), 6 68.2, 7 68.4; NBUF=5 with HIQ 48 65.2-65.55. 13 rows
   54.7 against 55.7-55.8; 16 rows 60.5-60.9 against 64.2-64.5. Byte-equal. A bench-only exact gain; not served here.
5. Overflow tiles with one buffer each, so every (usually skipped) overflow load goes out at the start
   (QWEN3_VL_LOWC_WIDE_OVNOB=<main tiles>:<step>):
   - STATIC 5, step 1 65.75, step 2 65.83, at the end 70.0; STATIC 6 at the end 69.5; step 3 66.3/66.4.
   - **6:2: 64.27 / 63.96 against 69.37 / 69.46 (-5.3)**; with NBUF=5 64.2 (no stack).
   - Byte-equal at 26 rows (ACTIVE=84), and no change at 13 and 16 rows (the flag is wide-only). With ACTIVE=128
     (101 experts, more than 48 slots a core) 68.09 against 69.88 and not byte-equal: wider routing moves slots into
     overflow tiles and changes the fp32 sum order.
   - Passed the bench line, so served.

**Serving, 13 streams, greedy** (tok/s a stream, host step ms):

| arm | chat | chat step | tool calls | tool step |
|---|---|---|---|---|
| control | 196.6 / 192.9 | 9.037 / 9.035 | 129.4 / 131.3 | 11.833 / 11.846 |
| OVNOB 6:2 | 189.9 / 189.0 | 9.162 / 9.167 | 126.2 / 126.5 | 11.924 / 11.911 |

- Device profile: experts median 70.7 -> 73.8 us. Sync still issues the 48 main slots to ~51 us (the bench's skipped
  DMAs complete faster than serving's ~6 us), and the overflow compute pushes the Tensor end from ~60 to ~65.6. The
  4 overflow memsets land on Vector at ~-25 us, inside the attention window (attention median 55.9 -> 56.7).

**VIDX_PRE confirming pair** (tool calls at 13 streams, line +3% set before the run, check decode against the control):
VIDX_PRE=0 125.0 tok/s, step 11.947, 1.489 tokens a step; VIDX_PRE=1 131.5, step 11.856, 1.554 tokens a step.
+5.2% passes the line, but the step moves only -0.8%: most of the gain is tokens a step, which differs by decode slot.
The earlier step drop 11.94 -> 11.28 did not reproduce (VIDX_PRE=1 steps 11.83-11.86 here). It stays default off.

**Gate.** All 13 constrained answers complete with tool submit_report on control, candidate and check. 0 accept
failures; only the row split's resource_tracker tracebacks. Teacher-forced top-1 against the control server: control
0.9690, candidate 0.9646, check (VIDX_PRE=0) 0.9647.

**Verdict.**
- OVNOB 6:2 is **refuted** in serving: step +1.4%, chat -2.7%. Kept in the kernel default off.
- Closed by estimate under the 3 us line: the prologue's Vector work moved behind the routing ids (~1-2 us, exact);
  the tail has no exact overlap (NOX is not exact), ~3 us at best.
- Open: NBUF=5 (exact, -3.3 us at 26 rows, -1 at 13, -3.7 at 16) has not been served; the issue cost of skipped
  slots on Sync in serving (~6 us completions) is what a runtime-count loop would remove, and DYN was refuted before.

Ledger rows: a92e55fc9c806772 62fde8d8fd306836 2d31b8cde5454143 b60575f95684c6cc c8e5a2493708aacc 1654222e344d280c
9f266731ab4a356b df60fb35281097d1. Scripts: /tmp/trf/joblogs/q3vl-moe26-scripts (pod.yaml, runb.sh, moebench.py,
wave1-8.sh, profb.sh, pq_moe.py, pq_bench.py, prep.sh, srv.sh, go.sh, ana.sh). Logs:
/tmp/trf/joblogs/q3vl-moe26-logs (logs.tgz, eo_L24.txt). Profiles: /cache/moe26/prof_{ctl,cand}.tar on node 72.

### 2026-12-23: five main weight buffers in the 26-row verify expert layer, served (QWEN3_VL_LOWC_NBUF=5): refuted

Setup: node ip-192-168-192-72, pod q3vl-moe5buf, fork vision 2c035e3 for both arms. Split serving: one prefill (cores
0-15), control decode (16-31) and candidate decode (32-47), each with its own balancer. Both on the best stack without
PREFILL_PACK, with ROW_SPLIT, LEAN, QKV_NOSHARD and LOWC_OMS=vector (no VIDX_PRE). The candidate adds only
QWEN3_VL_LOWC_NBUF=5; the flag already existed (default 4), so no code change. Timed one arm at a time: control,
candidate, control, candidate. Kill line, set before the run: step at least 2% shorter and chat at 13 streams above
both controls.

**The flag changes the compiled graph.** Both decodes started from copies of one cache. Each compiled 10 new NEFFs,
and none of the candidate's 10 match the control's. The candidate's profile also carries the current kernel's line
numbers, so it did not reuse a cached default-NBUF graph.

**Serving, 13 streams, greedy** (tok/s a stream, host step ms; first / second pass):

| arm | chat | chat step | tool calls | tool step |
|---|---|---|---|---|
| control | 192.9 / 183.1 | 9.148 / 9.144 | 128.9 / 130.7 | 11.928 / 11.936 |
| NBUF=5 | 191.9 / 191.5 | 9.114 / 9.114 | 131.9 / 132.3 | 11.367 / 11.356 |

- Chat step -0.4%, and chat is below the first control: refuted on both parts of the line.
- Tool calls: the step drops 4.8% on both passes, but tokens a step fall from 1.54-1.56 to 1.51, so tok/s gains only
  1.2-2.3%. The profile was taken on chat only, so this tool-call step drop is not explained here.

**Rank-0 profile of the expert layer** (chat at 13 streams, 26 verify rows):
- Expert median 69.8 us on the control against 70.6 on the candidate; layer 24 69.2 against 69.5.
- Weight bytes a core rise from 11.59 to 14.22 MB. The first fill of every main buffer is loaded with no routing
  check, so the fifth buffer adds 8 slots that always load. Serving's real routing leaves many of them unused (the
  bench assumed ~39 slots a core).
- Sync's last weight issue moves about 1 us earlier (50.8 / 51.5 -> 49.7 / 50.4 us on the two cores). The extra
  bytes keep the DMA busy longer, so the Tensor end does not move (60.0 / 58.7 -> 59.7 / 60.3).
- Attention median 60.2 -> 58.5 us (not caused by this flag; attention varies from run to run).

**Gate.**
- All 13 constrained answers complete with tool submit_report on both arms, with 0 accept failures. The only
  tracebacks are the row split's resource_tracker ones.
- Byte-equal can't be tested in serving: the control's 13 answers match its own rerun on only 1 of 13, and the text
  answers on 3 of 4. The candidate matches the control on 1 of 13 and 0 of 4.
- Teacher-forced top-1 against the control server: control 0.9685 / 0.9638, candidate 0.9647 / 0.9602, inside the
  control's own spread. The bench's byte-equality (26, 13 and 16 rows) is still the evidence that the change is exact.

**Verdict.** NBUF=5 is **refuted** in serving and stays default 4. It wins in the microbench because the bench routes
~39 slots a core. In serving, the fifth buffer's unconditional first fill adds dead bytes, which use up the issue time
it saves. Still open: why the tool-call step drops 4.8% (it needs a tool-call profile).

Ledger row: e1d48dda9276a0cb. Scripts: /tmp/trf/joblogs/q3vl-moe5buf-scripts (pod.yaml, prep.sh, srv.sh, go.sh,
cachediff.sh, ab.sh, ana.sh). Logs: /tmp/trf/joblogs/q3vl-moe5buf-logs/logs.tgz. Profiles: /cache/moe5buf/prof_{ctl,cand}.tar
on node 72.

### 2026-12-23: another layout on the same 4 chips (two TP8 replicas, or LNC1 TP32): both closed by estimate on measured TP16 and TP8 numbers

Question: does a different split of the customer's 4-chip unit give more chat speed a stream at 13 streams in total,
with the best stack and speculative decode? Kill line, set before any run: chat a stream at 13 total streams above 192
by more than the control's noise (~4%, so about 200), and tool calls not worse.

Setup: node ip-192-168-192-72, one pod (q3vl-layout), fork vision d8fcad1. The TP16 control is split serving as in the
section above: prefill on cores 0-15, decode on 16-31, the best stack without PREFILL_PACK, with ROW_SPLIT, LEAN,
QKV_NOSHARD and LOWC_OMS=vector. Servers unpinned. Two timed passes, then one untimed 7-stream pass with a rank-0
device profile.

**TP16 step against load** (decode host trace, step median; client tok/s a stream p50, two passes):

| streams | chat | chat step | tokens a step | tool calls | tool step |
|---|---|---|---|---|---|
| 13 | 191.5 / 191.6 | 9.145 / 9.141 ms | 1.71 / 1.73 | 126.0 / 126.7 | 11.95 / 11.94 ms |
| 7 | 252.4 / 249.7 | 8.844 / 8.843 | 2.13 / 2.18 | 146.6 / 148.0 | 11.65 / 11.67 |
| 6 | 237.9 / 234.3 | 8.838 / 8.842 | 2.09 / 2.08 | 147.5 / 148.7 | 11.62 / 11.62 |

- The 6 and 7-stream rows ran on 113 and 103 requests. On the same 196 requests as the 13-stream row, 7 streams gives
  219.6 tok/s a stream, step 8.845 ms, 1.888 tokens a step.
- 6 and 7 streams both run the 8-request bucket with 2 drafts (24 rows). The step is almost flat in load: 6 or 7 streams
  save only 0.3 ms against 13.
- 7-stream profile (24 rows), per layer: experts 70.7 us, attention 48.9, all-reduces 15.4 + 14.1; tail after the last
  layer 1.61 ms.

**Two TP8 replicas (2 chips each, 6 and 7 streams).**
- The packed expert layout refuses TP8. The server stops in pack_expert_weights: at TP8, I = 96 a rank, and 2I = 192
  is more than 128 partitions. moe_lowc_bf16, moe_lowc_t1 and fused_gate_up all need 2I <= 128. The real candidate
  needs a new expert layout; it was not built.
- With those kernels off (bf16 moe_block_tkg experts), a TP8 server starts on 2 chips. Attention and the EAGLE-3 draft
  now trace at TP8 (the old note said attention failed), with 4 query heads a rank.
- Memory: 15.1 GB a rank with bf16 experts (fp8 would be about half), of 36 GB. 18.9 GB is free after the 32k-token KV
  and the 1 / 7 buckets. It fits.
- Measured on that server at 7 streams (21 rows), rank-0 profile:
  - attention 52.9 us a layer against TP16's 48.9;
  - all-reduces 16.2 + 13.3, the same as TP16;
  - tail 2.65 ms against 1.61. The LM head, the sampler's vocabulary shard and the draft head all double a rank.
  - Experts with the fallback kernel take 745 us, so this server's 41.7 ms step says nothing about the experts.
- Expert estimate at TP8: 2x the weight bytes a core (about 23 MB against 11.4), and two matmuls a slot for gate/up
  and down. That is 80-100 us against 70.7. The bound at the DMA ceiling is ~72.
- TP8 step = 8.84 + 48 x (4.0 + 1.3..29) us + 1.04 ms = 10.1-11.5 ms.
- Chat at 7 streams on the 196 requests: 219.6 x 8.845 / step.
  - At the bound: 192.
  - Realistic: 169-185.
  - The 6-stream replica has the same step.
- Tool calls: 147 x 11.65 / (12.9..14.3) = 120-132, against 126-127 at 13 streams on TP16.
- **Refuted by estimate.** Even with free experts, TP8 only ties 192. Halving the streams a replica saves 0.3 ms of
  step; halving the ranks adds at least 1.3 ms.

**One LNC1 TP32 replica.**
- Blocked: the plugin fixes Qwen3-VL at LNC2 (catalog logical_nc=2, platform.set_logical_nc_config), and every decode
  kernel is built for an LNC2 grid.
- Estimate, per physical core:
  - Experts: the 26-row expert layer takes I = 24 of all ~78 routed experts. That is twice the slots of today at the
    same bytes. The layer is limited by slot issue (~0.8 us a slot, to 51 of 70 us) and PE instruction count, so
    ~110-130 us.
  - Attention: each core reads one KV head for all 13 requests (8x KV replication against 4x).
  - The cross-core exchanges go (-3 to -8 us a layer).
  - 32-rank all-reduces cost the same as 16-rank ones (22.7 vs 23.3 us, the TP32 section).
- That is +35 to +60 us a layer, a 10.8-12 ms step, ~145-160 tok/s a stream. **Refuted by estimate.** This matches the
  8-chip TP32 LNC2 decode (+2.5% on twice the chips): at this load, per-rank work does not shrink with more ranks.

**Found on the way: draft acceptance** (TP16, 7 streams, the same 196 chat requests, greedy, 2 drafts):

| server | tokens a step | step | rate | client p50 |
|---|---|---|---|---|
| split decode, fp8 experts | 1.888 | 8.845 ms | 213.4 | 219.6 |
| normal server, fp8 experts | 2.064 | 8.792 | 234.7 | 204.6 |
| normal server, bf16 experts (QWEN3_VL_MOE_LOWC_FP8=0) | 2.314 | 9.955 | 232.5 | 209.7 |

- fp8 experts cost 11% of acceptance and save 12% of step: even at 7 streams. This is why the bf16-expert TP8 server
  accepted 2.30. It does not depend on the layout.
- The split decode accepts 8.5% less than a normal server on the same requests and stack (server accept rate
  0.38-0.42 against 0.46-0.71). Open. One lead is the draft's prompt state: split serving sends only the last row's
  draft features. If the split decode matched the normal server, chat at 13 streams would gain up to ~9%.

Gate: no candidate layout was served. The TP16 control's 13 streamed constrained answers all complete with tool
submit_report, 0 accept failures, and the only tracebacks are the row split's resource_tracker ones.

Ledger rows: 8a61e0a468b4879a (TP8), c42bc2a1eeb0e8fc (LNC1 TP32), 3c89c0580c819761 (acceptance). Scripts:
/tmp/trf/joblogs/q3vl-layout-scripts (pod.yaml, prep16.sh, srv.sh, go16.sh the TP16 control; srv8.sh, go8.sh the TP8
server; gon.sh, gonbf.sh the normal TP16 servers; pq_layer.py, pq_ht.py profile split). Logs:
/tmp/trf/joblogs/q3vl-layout-logs/logs.tgz. Profiles: /cache/layout/prof_ctl7.tar and prof_tp8b.tar on node 72.

### 2026-12-23: split decode's lower acceptance: the prefill sent no draft state; QWEN3_VL_SPEC_PD_EARLY_BIND (chat +8% at 13 streams, tool calls +3-5%, merged default off)

Question: on the same chat requests at 7 streams, the split decode accepted 1.89 tokens a step against 2.06 on a normal
server with the same stack. Why?

**Cause, from the code, then a dump.** A PD prefill builds its NIXL KV manager, and asks the worker for its draft pool,
before the model binds its caches (`_build_runtimes`, at the first warm-up). `Eagle3Draft.pd_pool()` then returns None,
so the prefill registers 96 target entries and no draft ones. The decode registers its draft entries later, after its
bind (114 entries). Upstream pairs entries by layer id, finds every prefill entry on the decode and sends only those, so
nothing fails. The decode's draft K/V of every prompt row and the seeded pending row's feature are never written: they
stay zero, or hold whatever the page's last request left there.
- Test dump (QWEN3_VL_SPEC_PD_DUMP, rank 0, node 72): at each request's first decode step, the draft K/V at the
  prompt's slots and the pending feature, against the prefill's after its forward.
  - Normal server: K nonzero on every prompt row but the last (which the first step writes), feature nonzero.
  - Split decode: 0 of 56 requests had any prompt row equal to the prefill's. The first 21 were all zeros; later ones
    had 48-1232 rows of stale data from reused pages. The pending feature was zero every time. The prefill's own copy
    was right.
  - The prefill's log has no `pd_pool` line at all.
- Acceptance by output position (MIX_USAGE per-chunk usage, pos.py), first requests after start (5 requests, 1
  stream): tokens 1-10 1.11 a step split against 1.83 normal; tokens 151-400 2.00 against 2.28. In the 196-request
  7-stream pass the gap is spread over the whole output (1.75 / 2.03 / 1.98 / 2.26 against 1.81 / 2.12 / 2.06 / 2.38
  for tokens 1-10 / 11-50 / 51-150 / 151-400). The draft attends to the prompt for the whole answer, not only its first
  tokens.

**Hypothesis, set before the timed run:** with the draft entries registered, the decode's first-step draft state
equals the prefill's, and split acceptance rises at 7 and 13 streams. Kill line: 7-stream chat acceptance at least 2.0
tokens a step, and 13-stream chat not below the control's spread.

**Fix: QWEN3_VL_SPEC_PD_EARLY_BIND=1** (plugin, default off). The worker binds the head's buffers when the PD transfer
asks for them, and the model's later bind keeps them. Off: unchanged, but a split server that registers no draft
entries now logs a warning. Needed on the prefill; harmless on the decode.
- Check: with the flag the candidate prefill logs the early bind. The decode's dumped request had all 1231 prompt rows
  and the pending feature equal to the prefill's.

**Timed A/B, node 59** (node 72 hung mid-run; caches recompiled on 59). One pod, two split pairs: control on cores
0-15 (prefill) + 16-31 (decode), candidate on 32-47 + 48-63, each with its own balancer and bootstrap port. Both run
plugin vision c8b2c63 plus this branch's code. Stack: every winning opt-in of the job yaml except PREFILL_PACK, plus
ROW_SPLIT=1, LEAN=1, QKV_NOSHARD=1 and LOWC_OMS=vector. The candidate adds the flag on both servers. Servers unpinned.
One arm timed at a time, order control, candidate, control, candidate. Greedy closed loop; 196 requests at 13 streams,
182 chat / 113 tool at 7. Tokens a step and step from the decode's rank-0 host trace; tok/s is client p50.

| kind, streams | tokens a step, control | candidate | tok/s a stream, control | candidate | step ms |
|---|---|---|---|---|---|
| chat, 13 | 1.624 / 1.657 | 1.701 / 1.834 | 173.1 / 186.4 | 190.3 / 199.2 | 9.14 both |
| chat, 7 | 2.111 / 1.941 | 2.037 / 1.957 | 243.9 / 229.2 | 224.3 / 222.4 | 8.85 both |
| forced tool call, 13 | 1.503 / 1.520 | 1.554 / 1.568 | 125.6 / 126.8 | 129.8 / 130.9 | 11.95 / 11.97 |
| forced tool call, 7 | 1.731 / 1.737 | 1.810 / 1.817 | 148.6 / 148.5 | 155.0 / 155.7 | 11.68 / 11.69 |

- Chat at 13 streams: +7.8% tokens a step (both candidate passes above both control passes), +8.3% tok/s.
- Tool calls: +3.2% at 13 streams and +4.6% at 7, in both pairs; tok/s +3.3% and +4.5%.
- Chat at 7 streams: no gain. The candidate (2.037 / 1.957) lies inside the control's own spread (2.111 / 1.941). The
  kill line of 2.0 is not met (mean 1.997), and the control also averaged above 2.0 on this node. The 7-stream gap
  from the layout section is not resolved by this A/B. Greedy chat with ignore_eos runs on a few repeated prompts, so
  one pass swings 8% at 7 streams.
- By output position, chat at 13 streams, tokens 51-150 / 151-400: 1.69 / 1.84 and 1.76 / 2.00 against 1.60 / 1.70 and
  1.62 / 1.80. Tokens 1-10 are flat (1.44 against 1.42-1.46).
- First token unchanged (66-68 ms chat, 77-84 tool).

Gates:
- 13 streamed constrained answers on each arm's first pass: all complete with tool submit_report.
- The 13 non-streamed constrained answers with token ids, twice on each arm. The candidate's two runs were
  token-identical. The control's were not, because its draft read stale pages. The control hit the 800-token cap 3 times
  and then once; the candidate never did (longest 560).
- Teacher-forced on a plain normal server (vision c8b2c63, job defaults): candidate 4534/4696 = 96.55% of tokens
  are the teacher's argmax (both runs), control 5637/5837 = 96.57% and 4689/4867 = 96.34%. Inside the control's
  spread: **PASS**.
- 0 accept failures; the only tracebacks are the row split's resource_tracker ones (10 and 11).

Verdict: **cause found and fixed.** Chat at 13 streams goes 180 -> 195 tok/s a stream (mean of two passes); tool calls
gain +3-5%. The 7-stream chat kill line is not met (inside noise), so this is a 13-stream and tool-call win, not the
closing of the 7-stream gap. Merged default off (vision 416be55).

Logs: /tmp/trf/joblogs/q3vl-pdaccept-logs (run_all.log, ab_c1/k1/c2/k2.log, the diag runs from node 72); scripts:
/tmp/trf/joblogs/q3vl-pdaccept-scripts (pod.yaml, srv2.sh, bal2.sh, run_all.sh, compile.sh, teach.sh, pos.py,
rows.py, zstat.py, cmpdump.py).
- Ledger rows 707433d99fef8797 (cause) and 9cb2071393fe1aaf (A/B).

### 2026-12-23: 2 EAGLE-3 drafts at 13 streams again, now with QWEN3_VL_SPEC_PD_EARLY_BIND=1 (chat +4.7%, tool calls +2.2%, exact; 3 drafts still do not compile)

Question: the draft-length study (2026-12-22) ran before the early-bind fix, when the split decode's draft never got
the prompt's draft state. With that state sent, the draft is more accurate. Does a second draft now pay at 13 streams?
Kill line: chat at 13 streams with 2 drafts beats 1 draft by more than the control's spread (tokens a step x 1000 /
step ms, and client tok/s a stream p50), and tool calls are not worse.

- Setup: node ip-192-168-192-59, one pod (q3vl-draft2b), fork vision 517799e (same kernel-source digest as 416be55).
  Stack: every winning opt-in of the job yaml except PREFILL_PACK, plus ROW_SPLIT=1, LEAN=1, QKV_NOSHARD=1,
  LOWC_OMS=vector and QWEN3_VL_SPEC_PD_EARLY_BIND=1. Customer config. Servers unpinned.
  - One prefill (cores 0-15) served both decodes. It logged the early bind.
  - 1 draft, the control (cores 16-31): QWEN3_VL_SPEC_K=2, K_ROWS=8, K_WIDE=1, buckets 1 8 16. So 1 draft only in the
    16 bucket, 26 verify rows at 13 requests.
  - 2 drafts (cores 32-47): QWEN3_VL_SPEC_K=2, K_ROWS=0, buckets 1 8 16. 39 verify rows at 13 requests.
  - Caches: both decodes started from a copy of the last run's candidate cache. Only the 2-draft 16 bucket was new.
- Method: one arm timed at a time, order control, candidate, five times (chat at 13 streams on all five, forced tool
  calls on the first three). 196 requests a pass, greedy, rate 50, 13 in flight. Tokens a step and step ms come from
  the decode's rank-0 host trace (13-request steps only).

| arm | chat tokens a step | chat step ms | chat rate | chat client p50 |
|---|---|---|---|---|
| 1 draft | 1.673 / 1.695 / 1.729 / 1.685 / 1.676 | 9.14 | 183.0 / 185.3 / 189.1 / 184.4 / 183.3 | 177.1 / 193.1 / 192.3 / 178.9 / 177.5 |
| 2 drafts | 2.204 / 2.067 / 2.189 / 2.121 / 2.150 | 11.08 | 199.0 / 186.6 / 197.6 / 191.5 / 194.1 | 203.0 / 181.7 / 193.6 / 189.1 / 190.3 |

| arm | tool tokens a step | tool step ms | tool rate | tool client p50 |
|---|---|---|---|---|
| 1 draft | 1.553 / 1.559 / 1.559 | 11.95 | 130.0 / 130.5 / 130.5 | 129.5 / 130.3 / 130.6 |
| 2 drafts | 1.805 / 1.812 / 1.801 | 13.56-13.60 | 133.2 / 133.2 / 132.8 | 132.0 / 132.6 / 132.1 |

- Chat: the second draft adds 0.45 tokens a step (2.146 against 1.692 mean). The old study, without the draft state,
  got 0.39. It costs 1.93 ms of step (11.08 against 9.14; the old study's cost was 2.28 ms). Rate 193.8 against 185.0
  (+4.7%). The difference of the means, 8.8, is above the control's spread of 6.1. Four of the five candidate passes
  are above every control pass; the fifth (186.6) is inside it.
- Chat client p50: 191.5 against 183.8 mean (+4.2%), 4 of 5 pairs up. The control's client spread is wide (177-193),
  so on this measure alone the gain is inside the noise.
- Tool calls: +0.25 tokens a step for +1.63 ms. Rate +2.2% (133.1 against 130.3) with a control spread of 0.5. Client
  p50 +1.6%. Every candidate pass is above every control pass.
- First token unchanged (chat 66 ms, tool 76-82 ms).
- 6 and 1 streams (one pass each, pair 4): both arms run 2 drafts in buckets 1 and 8, so the graphs are the same.
  - 6 streams chat: 2.079 against 2.285 tokens a step, both at 8.85 ms; client 235.4 against 270.0. Inside the known
    8% swing of greedy chat at 6-7 streams.
  - 6 streams tool calls: 1.812 against 1.804 tokens a step; step 11.63 against 11.14 ms; client 156.1 against 161.4.
    The 0.5 ms step gap on the same graphs is not explained (one pass).
  - 1 stream client p50: chat 362.6 against 368.2, tool calls 238.1 against 250.0.
- 3 drafts (K=3, K_ROWS=0, bucket 16 only, cores 48-63, clean): the decode's warm-up compile failed again at 52 rows
  with neuronx-cc NCC_IGCA108, in nkilib attention_tkg.py line 378 under the plugin's _attention_block_tkg_lnc0. Not
  worked around.
- Gates:
  - 13 streamed constrained answers on each arm's first pass: all complete with tool submit_report.
  - 13 non-streamed constrained answers with token ids, twice on each arm: all four runs token-identical (13/13), so 2
    drafts give exactly the 1-draft answers.
  - Teacher-forced on a plain normal server (vision 517799e, job defaults, a restamped copy of the last teacher cache):
    4534/4696 = 96.55% of tokens are the teacher's argmax on all four runs, the same as the last run's
    EARLY_BIND candidate: **PASS**.
  - 0 accept failures on either decode. The only tracebacks are the row split's resource_tracker ones (9 and 11).
- **Verdict: win on the step rate (chat +4.7%, tool calls +2.2%, exact).** Chat's client p50 gain (+4.2%) is
  inside the control's wide client spread, so the chat half of the kill line is met on the rate only.
  The setting lives in the job (QWEN3_VL_SPEC_K_ROWS=0, or no K_ROWS, with QWEN3_VL_SPEC_K=2). The plugin's default is already 2 drafts in every bucket, so no plugin change.
- Ledger rows c8377fab6566cacc (2 drafts) and d2a504c2dec45469 (3 drafts, compile failure).
  Scripts: /tmp/trf/joblogs/q3vl-draft2b-scripts (pod.yaml, prep.sh, srv.sh, bal.sh, run.sh, more.sh, ab.sh, acc.py, pos.py, phase2.sh, tgrun.sh, stop1.sh). Logs: /tmp/trf/joblogs/q3vl-draft2b-logs.

### 2026-12-23: why tool calls decode slower than chat at 13 streams; 3 drafts closed by estimate

Same split servers, best stack plus QWEN3_VL_SPEC_PD_EARLY_BIND=1, two passes each, alternating. Chat 1.67 / 1.73 tokens a
step at 9.07 ms (about 187 tok/s a stream); tool calls 1.55 / 1.56 at 11.89 ms (about 131).

- Tool step 11.89 ms = device 9.18 (layers 7.86, tail 1.31 with the sampler about 0.65) + exposed launch and completion
  0.65 + host path 2.14 (device done to the ranks meeting 0.77: grammar advance 0.10, draft setup 0.12, slowest rank's
  fill about 0.2, the rest waiting for it; mask upload 0.27; submit 0.79 and the spread across ranks). Sum 11.97 ms.
  Chat's step is device-bound, so its host time stays hidden.
- Of the gap, step time is about three quarters (host path 55%, launch 17%, device +0.11 ms 3%) and acceptance one
  quarter. Acceptance is the draft model, not the grammar: the grammar refused a draft on 1.5% of steps; the target
  matched 57% of allowed drafts against about 70% on chat (argument text 86% of steps at 55%, keys 84%, structure 65%).
- Ceilings (estimates): argument text at chat's acceptance +9%; host path floor about 1.4 ms with today's launch order,
  near 0 if the mask is written after launch; grammar refusals at most +0.5%.
- Next lever: queue each grammar step behind the previous one and write the mask into its device buffer after launch,
  before the sampler reads it about 7.9 ms into the step: about 169 tok/s, +30% (estimate). A microtest decides it.
- Test-only draft log on fork branch q3vl-toolsplit (801852f, default off, not merged; step 11.88 vs 11.90 ms).
  Ledger row ae00d1855038eefc. Logs and scripts: /tmp/trf/joblogs/q3vl-toolsplit-{logs,scripts}.

3 drafts closed by estimate from the 2-draft run (the second draft accepted 0.656 of the time after the first on chat,
0.450 on tool calls, costing 1.94 / 1.63 ms): chat 2.44 tokens a step at about 13.0 ms = 187.7 tok/s against 193.8
with 2 drafts; tool calls 126.1 against 133.1. Chat would need the third draft accepted 80% of the time at no more than
1.45 ms. The NCC_IGCA108 compile error is not worth fixing for speed. Ledger row abde1a57c59c42e5.

### 2026-12-23: grammar mask written after launch (QWEN3_VL_SPEC_GRAMMAR_LATE_MASK, merged default off, vision b5fe962)

The tool-call breakdown above put 2.79 ms of the 11.89 ms step in the host path and the exposed launch. With the flag,
a speculative grammar step launches at its forward, behind the step in flight, on a poisoned mask buffer (only the
unused token 151935 allowed). The host writes the filled mask after launch, while the step runs.

- Microtest first (/tmp/trf/joblogs/q3vl-latemask-logs/microtest.txt): a host write into a buffer the next graph reads
  lands while the previous graph runs, or as late as 97% into the reading graph. It returns in 0.07-0.1 ms without
  waiting for the queue. This is not the refuted program switch: there is one graph and no fence.
- Late writes: each rank times its write against the earliest its step could start, and one all-reduce agrees. A late
  step is redone after it finishes, with its mask uploaded first; its tokens never reach SGLang. The safe offsets are
  2.5 / 4.5 / 5.5 ms for 1 / 6-8 / 16-row buckets (1-stream steps read the mask from about 4.1 ms). Each shape's
  first 64 steps take the usual path. At 13 streams about 25 steps in 10,000 are late, all redone. Cause: grammar
  fills of 5-85 ms when requests join a batch, plus rare slow submits and writes. Not Python GC (no collection in any
  of 184 late windows).
- Forced tool calls, control -> flag, tok/s a stream: 13 streams 128.8 / 128.2 / 127.9 -> 162.3 / 162.2 / 161.1
  (+26%), step 14.1 -> 11.2 ms at the same 1.80 tokens a step; 6 streams 154.7 -> 203.6 (+32%); 1 stream
  243.4 -> 329.4 (+35%).
- Chat 13 streams 188.7 / 189.6 / 186.8 against 188.5 / 190.4 / 189.6, with the same 11.07 ms step.
- Gate: the 13 constrained answers' token ids equal the control's and the 2-draft run's. With forced 0 / 3 / 5 ms
  late writes (6,000 steps redone): ids equal, 0 poison tokens, 0 wrong-token warnings. Teacher-forced on the plain
  teacher server: control 4534/4696, flag 4534/4696.

Logs: /tmp/trf/joblogs/q3vl-latemask2-logs/logs.tgz; scripts: /tmp/trf/joblogs/q3vl-latemask2-scripts.

### 2026-12-24: 13-stream chat step with 2 drafts (39 rows) re-profiled; wider expert chunk and prefill draft setting refuted

Best stack plus QWEN3_VL_SPEC_GRAMMAR_LATE_MASK, split serving, node 59 (tables: /tmp/trf/joblogs/q3vl-prof39-logs/tables.md).
Step 11.075 ms, device-bound (device 11.04 ms): attention 2.77 (57.8 us a layer), experts 4.80 (99.9 us), all-reduces
1.46, tail 1.88 (LM head 0.16, verify sampler 0.92, draft 0.80), head and layer spread 0.13, host gap 0.03. Same-stack
1 draft (26 rows): 9.14 ms, experts 3.37, sampler 0.64, draft 0.50. From 26 to 39 rows experts grow +1.43 ms; the wide
layout runs 32 + 7 row chunks, so every expert matmul runs twice. Ceilings (estimates): attention ~25 us a layer,
experts ~30 us, all-reduce ~10 us each, tail ~0.5 ms; floor ~4.2 ms. 285 tok/s at 2.24 tokens a step needs <= 7.86 ms.
Ledger 0872a43bfdd3a49f.

- One 39-row pass in the expert kernel: refuted (ledger 0ed0d679b3faef0e). Legal tile widths are 32, 64 and 128; the
  four 32-column tiles already run side by side, so 39 rows take two tiles a slot either way. PE bench at 39 rows:
  6.24 us a tile today, 64-wide 6.07, 128-wide 12.04 (bf16 the same); outputs byte-identical. Real kernel 96.85 us a
  layer at 39 rows, of which PE work is only ~34 us. Next lever there: each slot computes only its routed rows (new kernel).
- Prefill at 2 drafts in every bucket against K_ROWS=8 / K_WIDE=1: refuted. Chat 13 streams tokens a step A 2.166 /
  2.184 / 2.310, B 2.084 / 2.142 / 2.192, step 11.07 ms in every pass; tool calls flat (~161 tok/s). Fresh prompts move
  acceptance 0.08-0.14 tokens a step pass to pass, which covers the earlier 2.07-2.20 against 2.23-2.25. 13 constrained
  answers identical. Logs /tmp/trf/joblogs/q3vl-pfdraft-logs.

### 2026-12-24: 39-row expert layer, second chunk's experts first (QWEN3_VL_LOWC_C2FIRST, merged default off, vision 1172fcd)

The 39-row expert layer (96.9 us; PE work ~34 us) split by engine against 26 rows: Tensor busy 70 against 40 us, 29 of
them with no other engine running; down matmuls 25 against 15 us, gate/up 18 against 10.5. The tile plan gives each
core 64 slots (sized for uniform routing) while real routing fills ~43, and every slot runs twice (rows 0-31, then
32-38), so the 7-row pass costs as much as the 32-row one. The existing unused-slot skip (QWEN3_VL_LOWC_STATIC=6 with
DYN=3) was refuted: 95.6-96.2 against 97.0 us, because the loop that never runs still costs ~13 us (ledger
f88392897bdef8a1).

With the flag, the experts picked by rows 32-38 go first in slot order; seven rows pick at most 56 experts, so that
pass needs only 28 slots a core (4 of 8 tiles). No runtime loop.
- One layer at 39 rows: 83.86 / 83.09 us against 96.84 / 96.98 (cores swapped), 83.7 / 83.2 against 97.2 / 97.8 with
  wider routing. At 32 rows or fewer the flag does nothing (26 rows byte-identical).
- Split serving, best stack, 13 streams, one arm timed at a time: chat step 10.489 / 10.487 / 10.488 ms against
  11.070 / 11.075 / 11.074 (-5.3% every pass), 225.6 / 226.5 / 225.5 tok/s a stream against 192.7 / 193.7 / 195.5;
  tool calls step 10.57 against 11.16 ms, 170.1-171.2 against 163.4-165.2. 6 streams 8.851 against 8.847 ms,
  1 stream 5.308 against 5.308.
- Not byte-exact: slots are summed in another fp32 order. On 40 real 39-row cases (HF bf16 CPU captures of the
  served answers at layers 0 / 12 / 24 / 36 / 47) at most 5 of 79,872 elements differ per case; error against fp32
  CPU unchanged. Rows 32-38 picked at most 49 experts (25 slots a core against 28); every row has 8 picks; the
  smallest 8th-9th router logit gap is 3.2e-6 (no ties).
- Teacher-forced on batched answers, 8 runs per arm interleaved: control 0.9649 (sd 0.0017, 0.9615-0.9666), flag
  0.9644 (sd 0.0019), p 0.58. Control against control over all 4+4 splits: median gap 0.0010, max 0.0023. The first
  5-run gap (-0.0045) was noise. 13 constrained answers sent one at a time identical (they run at 3 rows).

Ledger rows 0ba924429e594842 (bench), 62100e34bc790f11 (serving), b7086762e08e411e (accuracy). Logs:
/tmp/trf/joblogs/q3vl-{moe39,c2first,c2chk}-logs; scripts beside them.

### 2026-12-24: fused verify sampler at 39 rows (SGLANG_NEURON_SAMPLER_FUSED, merged default off, vision d2746a3)

- Not yet with SGLANG_NEURON_SAMPLER=topk_topp plus the device grammar: the split decode crashed on forced tool calls above 1 stream (NRT 1006, indirect memcopy out of bound), twice, in the end-to-end run on node 59. The serving checks above never ran sampled forced tool calls above 1 stream.
- Root cause (2026-12-24, fix helper): not the fused sampler. With QWEN3_VL_SPEC_GRAMMAR_LATE_MASK, a late mask redoes the step, and the redo copies the step state back into the control, putting a draft token id in the seed-slot column. The decode then reads the draft carry slot at that id (eagle3.py:419), out of bounds once the id exceeds the KV pool (about 33k slots). Late mask with the fused sampler off logged 3312 such notices without crashing; without late mask, 0. The late mask is on hold until fixed; its tool-call gain is not valid until re-measured.

The 39-row verify sampler took 0.92 ms of the 13-stream step: the random-noise hash over the vocabulary shard ~310 us
(with its log), the first max 63 us, the two exact top-256 passes ~270 us, waits ~77 us, the rest ~110 us. Hash, log and
max scale with rows (277 us at 26 rows, 366 us at 39). Estimated ceilings: hash ~15 us (about 4.4 M integer ops a rank
on the vector engine), max ~3 us; the top-k passes stay as they are to keep the tie order. The flag runs the earlier
fused kernels (shard score + first max in one NKI kernel; pool filter and pick in another), refuted at 26 rows for
0.16-0.23 ms, now at 39 rows where their stage is larger.

- Microbench at 39 rows: whole sampler 868 -> 583 us, shard stage 366 -> 134 us; 0 token differences over 780 mixed
  draws (logprobs differ in the last bits).
- Serving profile: verify sampler 939 -> 572 us; device step 10.443 -> 10.067 ms.
- Timed, one arm at a time, best stack with QWEN3_VL_LOWC_C2FIRST: 13-stream chat step 10.485 / 10.486 / 10.488 ->
  10.126 / 10.136 / 10.129 ms (-3.4% every pass); tool calls 10.553-10.560 -> 10.213-10.228 ms (-3.2%); 6 streams
  8.844 -> 8.612 ms; 1 stream 5.308 -> 5.198.
- Gate: 13 constrained answers sent one at a time identical. Direct token check on HF CPU logits of 26 served answers
  in 39-row batches through the verify sampler on 16 simulated ranks: 10,452 rows (3,484 verify groups), greedy and
  sampled (temperature 0.7, top-k 20, top-p 0.8), 0 token and 0 accept differences. Teacher-forced on batched answers,
  8 runs per arm interleaved: control 0.9671 (sd 0.0019, 0.9641-0.9698), flag 0.9663 (sd 0.0018), p 0.35; control
  against control over all 4+4 splits median 0.0010, max 0.0030.

Logs: /tmp/trf/joblogs/q3vl-samp39{,b}-logs; scripts beside them.

### 2026-12-24: end to end, shipping defaults (OLD) vs every merged opt-in (NEW), one replica, node 59

- NEW = 2 drafts, early bind, row split, lean, QKV no-shard + OMS, late mask, C2FIRST; the fused sampler was on for the prefill and off for the decode (it crashed the decode, see the root cause above). Sampler topk_topp, TOOL_ARGS_WS=1, device grammar. Two passes per arm; scripts and logs from the q3vl-e2efull job (ab.sh, summ.py, mix_replay.py).
- Tok/s per stream p50, OLD -> NEW, at 1 / 6 / 13 streams: chat 367-418 -> 391-463, 242-251 -> 251-252, 193-194 -> 198-203; image 389-391 -> 406-408, 241-246 -> 250-254, 188 -> 209; forced tool calls 210-214 -> 325-333, 146-149 -> 201-203, 125-127 -> 170.
- First token p50 unchanged: chat 66-69 ms, image 80-97, tool calls 77-89.
- Moderation end to end p50/p90, OLD -> NEW: 1 stream 108/113-119 -> 101-106/107 ms; 6 streams 257-274/347-355 -> 195/213; 13 streams 391-399/452 -> 382/444.
- 13-stream decode step, OLD -> NEW: chat 9.15 ms at 1.75 tokens a step -> 10.49 ms at 2.06-2.18; image 9.15 -> 10.48 at 2.21; tool calls 11.97 at 1.50 -> 10.55 at 1.80. The 10.49 ms chat step is the 10.13 ms of the step tests plus about 0.35 ms from the fused sampler being off on the decode.
- Mixed replay at 1.955 req/s, p50 OLD -> NEW: chat 214-219 -> 277 tok/s (end to end 1.9 -> 1.5 s), image 212 -> 250, tool calls 152 -> 206 (2.4 -> 1.8 s), moderation 106 -> 100-108 ms, 0 errors. The mean in flight at that rate is 3.1 (OLD) and 2.5 (NEW), not the profile's 6; a rate that gives 6 in flight was not run.
- Gate: the image answer is identical on all runs. The 13 constrained answers are identical 13/13 on NEW across restarts, fused on or off. OLD matches itself only 1/13 between runs: without early bind its draft reads stale pages.
- Caveat: the NEW decode logged out-of-bound reads only in tool-call windows (16 lines per event; tool runs 0-48 lines, replay 352-1120). This is the late-mask redo bug, so NEW tool-call numbers are not valid until the fix is re-measured. Chat, image and moderation windows logged none.

### 2026-12-24: late-mask redo out-of-bound read fixed (vision 54c2f4d, behind QWEN3_VL_SPEC_GRAMMAR_LATE_MASK)

- Fix: with late mask on, rows that are not seeded read carry slot 0 instead of the control's draft column (eagle3.py:419), so a draft token id above the 32,896-slot pool is never used as an index. The value read for those rows was already discarded, so outputs are unchanged; graphs without late mask are unchanged.
- Repro: a one-core microbench of the carry-slot read with a redo's control (batch 1 and 16) gave NRT 1006 at eagle3.py:419 on the old code, and CPU-matching values on the fix.
- Fused sampler: no change needed. topk_topp with forced-tool-call masks at 48 rows (39 real), 16 shards, rows allowing 0/1/2/5/40/300 tokens: fused vs unfused identical tokens 3/3, logprobs within 2e-6, no disallowed tokens.
- Serving gate, split prefill + decode on node 72, late mask on, sampled forced tool calls: 0 errors at 1/6/13 streams, 270/270 valid tool-call JSON, chat at 13 streams 107 requests 0 errors, 0 out-of-bound notices on both servers, fused on and off. Late-mask redos 45-66 per 6,000 steps.
- 13-stream decode step, fused on vs off: tool calls 10.11-10.14 vs 10.51-10.54 ms; chat 10.04 vs 10.46 ms. Tool calls 181 vs 174 tok/s per stream. First fused-on runs had p99 stalls of about 9 s (hypothesis: lazy compiles on a fresh decode server); the rerun was clean.
- Not yet measured: tool calls with late mask on vs off on the fixed code (node 72 rebooted at 12:56 UTC during that compile). The earlier +26-35% late-mask gain was measured with the bug present and stands only after that rerun.

### 2026-12-24: tool-call draft acceptance by token class; grammar-side draft levers closed by estimate

- Source: the older grammar draft log, 196 forced calls at 13 streams, first draft only. Free-form argument text is 86% of steps and accepts 55%; keys 84%, structure 65%, closing quotes 67%, literals 33%. Misses are mostly synonyms (" report" vs " quarterly"), so the loss is the draft model on argument text, not the grammar.
- Masking the drafts with the grammar: the grammar refused a first draft on only 1.5% of steps, at most +0.03 to +0.045 tokens a step. Closed under the +0.1 line.
- Grammar-forced token as the draft: the test tool is not strict, so only the fixed begin and end tags have one allowed token (about 15 of ~400), and those drafts are already accepted. Nothing beyond the refused steps. Closed.
- The one lever left on tool calls: argument-text acceptance from 55% to chat's ~70%, about +9% tok/s (estimate), which needs a draft head trained on tool-call outputs.

### 2026-12-24: 39-row all-reduces split per call site; closed under the 0.15 ms line

- Per step, rank 0: attention output 48 x 160 KB at 15.2 us (0.73 ms), MoE output 48 x 160 KB at 15.5 us (0.74 ms), embedding 1 call 34.7 us (mostly waiting for step start), verify sampler one 80 KB all-gather (18.1 us) and one 213 KB all-reduce (14.9 us), draft 7 calls about 86 us, LM head none.
- Ceiling per 160 KB call about 10.5 us (estimate: 7.4 us fixed from a 4 KB call plus about 3.1 us of bytes from the 160-320 KB slope), so the 96 layer calls have a 1.00 ms floor against 1.47 ms measured. Refined with a 320 KB profile (17.2 us on the device): about 9.6 us a call, 0.46 ms per layer site, 0.92 ms floor; rank 15 14.7 us vs rank 0 14.9 us, ranks in step.
- A standalone 160 KB all-reduce with all 16 ranks in step takes 14.9 us, the same as in serving: no rank-skew wait to hide. The extra ~4.5 us a call is a cost step between 27 and 53 KB; only fewer bytes avoid it, and fp8 is already refuted on accuracy.
- Refuted: other runtime algorithms at 160 KB (default 22.0-22.3 us with the two adds, bandwidth mesh 23.3, latency mesh 22.0, single-step mesh 35.4); reduce-scatter + all-gather (the reduce-scatter alone is slower than the all-reduce); smaller row pieces (each pays the fixed cost). Closed by estimate: fusing adjacent calls (each layer's two calls depend on each other; only the draft has back-to-back pairs, at most 0.03 ms) and overlap (no independent compute beside either call).

### 2026-12-24: mixed replay at the customer's load (about 6 in flight) and at about 13, OLD vs NEW

- NEW here = the merged opt-ins without late mask (then still unfixed), fused sampler on the prefill only. Same mix of chat, image, forced tool calls and moderation as the earlier replay; scripts mix_replay.py / mix6summ.py from the q3vl-mix6 job. 0 errors and 0 out-of-bound notices on all four servers.
- Rate for about 6 in flight on NEW: 3.444 req/s; about 13: 5.667 req/s. Load climbs steeply between 5.4 and 6.5 req/s (6.54 gave 19 in flight).
- 3.444 req/s, two 300 s runs per arm, OLD -> NEW: mean in flight 6.48-6.56 -> 5.91-5.99 (max 13). Chat tok/s per stream p50/p90 180/142, 175/136 -> 206/171, 207/170; first token p50 73 -> 71-72 ms; end to end p50 2.3 -> 2.0 s. Image 187-190 -> 197-200 tok/s, first token 87 -> 84-87 ms. Forced tool calls 144-145 -> 154 tok/s, first token 83 -> 81-82 ms, end to end 2.54 -> 2.39-2.49 s. Moderation end to end p50/p90 109-112/165-172 -> 109-113/156-158 ms.
- 5.667 req/s, one run per arm (client cap 32): NEW mean in flight 12.5 (max 27), chat 170/127 tok/s, first token 77/500 ms, image 168 tok/s, tool calls 136 tok/s, moderation end to end 135/1226 ms. OLD cannot keep up and queues (mean 19.6, max 32): chat 127 tok/s with first token 576/2341 ms, tool calls 118, moderation 1414/3226 ms.
- Against the targets at the customer's load: first token met (71-87 ms p50), moderation met at p50 (109-113 ms) but p90 156-158 ms; 285 tok/s per stream not met (chat 206, tool calls 154).

### 2026-12-24: EAGLE-3 draft at 39 rows split; three draft flags refuted (fork branch q3vl-draftgap, not merged)

- Draft is about 0.64 ms of the 13-stream step against a ~0.30 ms ceiling (the earlier 0.80 ms included ~125 us of the verify sampler tail). First draft step (52 rows) ~330 us: embedding + all-reduce 45, hidden-input matmul 30 + 50 prep, attention 70, two all-reduces 31, MLP 27, LM head 45, accepted-row pick + next embedding 53, embedding all-reduce 14. Second step (13 rows) ~280 us: prep 48, attention 90, two all-reduces 26, MLP 19, LM head 45, argmax + all-gather 22, end wait 31. Nine collectives total 115 us (~10 us ceiling each).
- The draft costs 0.60 ms even at 3 rows (1-stream profile): fixed serial latency, not row count. The lever is fewer serial steps (fused kernels), not fewer rows.
- 13-stream chat step, one aggregated TP16 server on node 22, control 10.031-10.039 ms over 9 passes:
  - QWEN3_VL_SPEC_DRAFT_SELECT (only accepted rows after the first step's attention): 10.146-10.150 ms, 0.11 ms slower; not exact (11/13 one-at-a-time answers vs 13/13 control). Refuted.
  - QWEN3_VL_SPEC_DRAFT_EMBED_LOCAL (second step's embedding from a local draft-vocab table, one all-reduce fewer): 10.033-10.115 ms, no gain; 13/13 identical. Refuted.
  - QWEN3_VL_SPEC_CARRY_DENSE (carry write as one dense rewrite instead of 8 serial indirect DMAs): 10.024-10.026 ms, -0.01 ms; 13/13 identical. At 1 stream the scatter is ~100 us at the step end, but at 13 streams it is already overlapped. Refuted under the 0.15 ms line (1-stream timing not taken).
- Gate note: with 13 in flight, answers differ control vs control (1-2/13 match), so one-at-a-time answers are the gate there.

### 2026-12-24: expert layer at 39 rows: QWEN3_VL_LOWC_TRIM + QWEN3_VL_LOWC_C2BD (vision 8e29419, default off): 13-stream step -0.25 ms (-2.5%)

- Breakdown of one serving expert layer at 39 rows (87.3 us, rank 0, median of 48 layers; ceilings estimates): start to first weight load 15 us (ceiling ~6: x/residual load, norm, router, top-8, C2FIRST compaction as a chain of small ops); weight stream 13.2 MB a core, >= 27 us at ~500 GB/s; compute after the last weight byte ~27 us; handoff to the all-reduce 11-12 us (ceiling ~4). Tensor engine busy 55.6 us, so after the first tile the layer is tensor-bound; ~30% of the computed slots are empty (68 of 96 slot-chunks a core used), floor with used slots only ~39 us.
- QWEN3_VL_LOWC_TRIM (exact; output hash equal at 1/4/8 layers): scaled x^T made after routing so the expert ids no longer wait behind it, routing compaction in 3 matmuls instead of 5, exchange copy split over two engines, received partial added from PSUM straight into bf16.
- QWEN3_VL_LOWC_C2BD (sum order only): rows 32-38 run like the 16-row path, each token twice in one tile, so their slots need 2 down matmuls instead of 4 and half the h transposes. fp32 sums for rows 32-38 add in another order: byte-equal at 1 and 4 chained layers, differs at 8; with 128 routable experts 3 of 79,872 values differ by <= 0.59 bf16 ulp, error against fp32 unchanged. Rows 0-31 untouched.
- One-layer bench (4-to-8 chained-layer slope, one LNC2 core pair, 90 routable experts), 39 rows: control 83.2-83.9 us, TRIM 81.4, C2BD 78.3-79.2, both 77.0; 26 rows both 68.5 vs 70.1. Refuted knobs: tile 12 93.7, tile 16 with 3 buffers 103.4, 3 buffers 87.5, last tile unsplit 82.5.
- Serving, one aggregated TP16 server per arm in one pod (C2FIRST + fused sampler, no late mask): 13-stream chat step 9.960/9.963/9.961 -> 9.708/9.709/9.710 ms; about 230 -> 237-242 tok/s per stream; 1-stream step unchanged (5.131 vs 5.133 ms).
- Gate: 13 constrained answers one at a time identical 13/13. Teacher-forced score 0.9657 off vs 0.9642 on (gap 0.0016, inside the ~0.003 control spread), but one flags-on run (0.9610) fell below the lowest control run. TRIM alone is exact; C2BD needs more teacher-forced runs before it is turned on for the customer. Both arms show the same NRT 1006 on all ranks after server stop (shutdown only).

### 2026-12-24: late mask on vs off on the fixed code; fused sampler guard for rows without a maximum (vision db72bd8)

- Setup: one pod on node 22, split prefill + decode (TP8 each), EAGLE-3 2 drafts, topk_topp, TOOL_ARGS_WS, device grammar, fused sampler on in both arms, sampled forced tool calls. Both arms with the guard below; 0 errors, all tool-call JSON valid, 0 out-of-bound notices.
- Late mask on: 1 stream 315 tok/s; 6 streams step 8.65 ms, 212 tok/s; 13 streams step 10.24 / 10.22 ms, 179 tok/s a stream. Redos 111 per 6,000 steps.
- Late mask off: 1 stream 239 tok/s; 6 streams step 11.50 ms, 159 tok/s; 13 streams step 13.21 / 13.19 ms, 139-140 tok/s a stream.
- So late mask is +28% tok/s and -22% step at 13 streams on the fixed code (the earlier +26-35% stands). Fused off, late off: 13 streams 13.59 ms, 135-136 tok/s.
- New bug, found by the late-off arm: without the guard, late off + fused on failed at 13 streams every pass (91-94 of 107 requests, steps refused for a token of -2147483647). A one-core microbench with NaN logit rows reproduces it: the fused shard kernel returns an index outside the shard and the next gather is an out-of-bound read (NRT 1006, sampling.py:502).
- Fix (behind SGLANG_NEURON_SAMPLER_FUSED): where a fused kernel's index is out of range or its maximum is NaN, take the XLA path's answer (the last column, the last vocabulary id). Other rows unchanged; the microbench matches unfused except the all-NaN greedy row (both are arbitrary).
- Open, not from the fused sampler: in the microbench, NaN rows also make other rows pick tokens outside their mask, fused and unfused alike. Where the NaN logits come from in serving is not known.

### 2026-12-24: end to end with every win (vision 0f45b98: + late mask fixed, fused sampler on both servers, LOWC_TRIM + LOWC_C2BD) vs shipping defaults

- One replica, split prefill/decode on node 59, one pod; topk_topp, TOOL_ARGS_WS=1, device grammar. Scripts in the q3vl-e2eall job (allsumm.py). 0 errors and 0 out-of-bound lines on all four servers, NEW also after a restart. (The fused-sampler NaN-row fix db72bd8 came after this run.)
- Tok/s per stream p50, OLD -> NEW, two passes, at 1 / 6 / 13 streams: chat 394-432 -> 407-471, 251-252 -> 266-269, 194-196 -> 220-224; image 373-395 -> 407-422, 238-250 -> 257-264, 184-192 -> 222-226; forced tool calls 220-222 -> 297-327, 147-148 -> 211-212, 125-126 -> 182-183.
- First token p50 unchanged: chat 65-97 ms, image 77-101, tool calls 77-92.
- Moderation end to end p50/p90: 1 stream 109/119 -> 105/107 ms; 6 streams 266/335-356 -> 193/219; 13 streams 391-398/452 -> 387/446.
- 13-stream decode step: chat 9.14 ms at 1.74-1.77 tokens a step -> 9.74 ms at 2.09-2.17; image 9.15 -> 9.75 at 2.19-2.24; tool calls 11.97 at 1.51 -> 9.80 at 1.80.
- Mixed replay at the customer's 3.444 req/s, two runs each: mean in flight 6.41-6.46 -> 4.51-4.54 (max 13); chat 188-193 -> 285-287 tok/s p50 (end to end 2.18-2.22 -> 1.49-1.51 s), image 185-190 -> 261-268, tool calls 145 -> 211; moderation p50/p90 106-114/158-166 -> 111/158 ms.
- 5.667 req/s (cap 32): OLD queues (mean 21.4, max 32, 332 requests held at the cap; first token 1.1-1.3 s, moderation 2.0/3.5 s). NEW keeps up (mean 8.25, max 21, none held): chat 246 tok/s, first token 73-88 ms, moderation 109/235 ms.
- Gate: image answer identical on every arm and run; 13 constrained answers 13/13 identical on NEW across a restart of both servers; 60/60 constrained answers valid JSON. OLD matches its own earlier answers only 1/13 (no early bind), so NEW vs OLD is 1/13.
- Against the targets at the customer's arrival rate: chat 285-287 tok/s p50 (target 285) met; first token met; moderation p50 met (111 ms), p90 158 ms. At a fixed 13 streams chat is 220-224 tok/s, still under 285.

### 2026-12-24: expert layer entry/exit ideas checked offline (no node free; nothing measured)

- Prefetch first expert weights before routing: not possible as stated, since the expert in each slot depends on routing. Variant: load a fixed set of 8 experts per core at kernel start and run their gate/up while routing finishes. At 39 rows about 86 of 128 experts are picked, so about a third of those loads are wasted; the sums add in another order, so it needs the teacher-forced gate. Estimate 5-8 us a layer (0.25-0.4 ms a step), the only idea over the 0.2 ms line; risk: in-order tensor-engine issue can delay the routing matmuls unless interleaved. First to microbench.
- Overlap layer N+1's norm and router with layer N's tail: closed (N+1's expert input needs N's all-reduce and N+1's attention).
- All-reduce on partial results: closed by estimate (each extra all-reduce ~12 us fixed against ~8 us of exit over its ceiling; all-reducing both cores' partials instead of the exchange doubles the bytes, about +35 us a layer).
- Router small ops on an idle engine: probably small; the pre-TRIM profile shows a dependency chain of ~10 ops at 0.4-0.7 us, not a busy engine; the visible pieces are two 1.28 us Scalar activation-table loads (exp, silu), and silu-from-exp is already refuted.
- Exit levers to check in the next profile: the cross-core exchange sends 256 KB of fp32, and with C2BD only 28 of 128 rows of the second chunk's 64-partition half carry data (about 128 KB could be cut exactly); the four store copies share one queue and could be split.

### 2026-12-24: fused-sampler late-off failures: no NaN in serving; not reproduced on b3c7849

- Correction to the db72bd8 entry: serving never produced NaN scores. A per-step hook reading back the first verify row's logprob and tokens for every row, padding included, saw no NaN, no infinite logprob and no bad token over 7,000 steps (late off, fused on) and 6,000 steps (late on, fused on); 0 errors and all tool-call JSON valid at 1/6/13 streams. NaN was only the microbench input found to trigger the same out-of-range index.
- A debug build returning each fused kernel's raw answer next to the non-fused one, late off with fused on: 115,578 real rows over 6,000 steps matched exactly, never out of range, 0 errors (13-stream step 14.4 ms from the debug work).
- The late-off failures (91-94 of 107 requests at 13 streams) were on 54c2f4d and do not reproduce on b3c7849, which also has the newer MoE commits. Cause unknown (the MoE change, or a timing-dependent kernel fault); next run: the debug build on 54c2f4d. db72bd8 stays as a guard.
- Latent: with NaN logits, other rows can pick forbidden tokens in both sampler paths (microbench only; never seen in serving).
- Repeat numbers, fused on: late on 13 streams step 10.23 ms, ~180 tok/s; 6 streams 8.66 ms; late off 13 streams 13.52 ms, ~137 tok/s.

### 2026-12-24: expert layer entry/exit measured (TRIM + C2BD on, one-layer bench, 39 rows): refuted

- Control 76.7 us a layer. Entry ~17 us from the previous store to the first weight DMA: x load 2.9, x transposes 1.9, router 2.4, top-8 to expert ids ~7, first weight DMA start ~1; ~2.7 us of it is the id chain waiting behind normed-x (1.7) and affinity ops (~1) on the Vector engine. Exit 5.7 us after the last down matmul (send-buffer copy 0.6, cross-core exchange 2.5 for 256 KB fp32, two adds 1.1, stores 1.5 on one queue); ceiling ~3 us.
- Fixed-expert prefetch, upper bound (first 8 slots fixed and loaded at kernel start, timing only): 72.8 us, at most -3.9 us a layer (~0.19 ms a step) before counting wasted loads. Refuted.
- Exact variants, all hash-equal at 1/4/8 layers, branch q3vl-expio f77d74a (not merged): QWEN3_VL_LOWC_IDFIRST (ids on Scalar) 74.0-76.1 us; exit add on GpSimd + stores on two queues 76.3-76.5; both 73.7-77.4 (mean -1.1 us, ~0.05 ms a step); QWEN3_VL_LOWC_NXTOK (normed x per token on GpSimd) 94.7 us. All refuted under the 0.2 ms line.
- Exchange trim to the rows the other core reads: at most ~1 of its 2.5 us. Closed by estimate.
- The remaining expert lever is tensor-engine work on empty slots: busy 55.6 us against a ~39 us used-slots floor.

### 2026-12-25: expert TRIM and C2BD scored separately (plugin 8e29419, node 22, 4 answer sets per arm; pooled with node 95)
- Teacher-forced agreement, same teacher for all sets: control 0.9669 (spread 0.0010), TRIM alone 0.9675 (0.0016, p 0.60 vs control), TRIM+C2BD 0.9651 (0.0021, p 0.20).
- Pooled 8 sets per arm: control 0.9663, TRIM+C2BD 0.9646, difference -0.0017, exact permutation p 0.06. Lower in both batches, so the loss is taken as real (C2BD's changed summing order).
- Decision: TRIM alone kept (exact, passes the gate); C2BD stays off: it is not at least as close to the teacher as the baseline.
- TRIM alone at the one-layer bench: 81.4 vs 83.5 us per layer (both flags 77.0). Step estimate with TRIM alone: about -0.1 ms at 13 streams (48 layers x ~2 us, estimate, not measured end to end).
- Crash (correction of the first read): NRT 1006 (out-of-bound indirect copy, vector DGE) on the full opt-in stack (fused sampler, late mask, row split, TRIM, C2BD; vision bc168ca, TP16, decode bucket 13). Twice on profiled steps and once unprofiled, at the start of a timed 13-stream chat pass after a clean warm-up (129 requests) and a 13/13 identical constrained gate; all ranks logged late-mask redos (offset ~9.9 ms vs 5.5 ms limit) just before it. It is a serving bug in the opt-in stack, not the profiler; bisect running. Logs on node 72: /cache/draftfuse/srv_ctl_a*_crash.log.
- Ledger 514843f28c70d473. Logs: q3vl-expertgap-logs (srv2.tgz, pv.txt).

### 2026-12-25: attention at 13 streams re-profiled; K-gather ordering refuted (fork q3vl-attngap e04d1e9, 8294172)
- Step 9.80 ms; attention 57.9 us/layer (2.77 ms/step) vs ~20-25 us ceiling. Per piece measured vs ceiling (us): layer front 15 vs 3 (residual-add barrier waits on GpSimd behind the K gather-transposes; strided x load); K read 20 vs 5.5 (software DGE ~170 GB/s vs 614); QKV 4.6 vs 1.8; rope + KV write 5 vs 1; softmax 5 vs 2; tensor engine waiting for V 4.3 vs 0; combine + out projection ~6 vs 2.5; store and hand-off ~5 vs 1.5. No engine saturated (GpSimd busiest at 58%): a chain of waits.
- QWEN3_VL_MOE_ATTN_KGAT_AFTER_X=1 (K gathers after the x load, schedule-only): bench -2.0 us/layer, byte-exact; serving 13 streams 9.63 vs 9.80 ms (-0.17, under the 0.2 line); the scheduler moved the V gather ahead, so QK waits on K. Value 2 (V also after K): 10.05 vs 9.80, worse. Both refuted, not merged.
- Largest attention gap left: the K gather rate itself (software DGE at ~28% of HBM rate).
- The NRT 1006 crash also hit this pod on node 22 (both arms, control included), so it is not node 72.

### 2026-12-25: LOWC_TRIM alone, serving step (plugin 8e29419, node 22, unprofiled, 2 runs per arm)
- Step median 1 / 6 / 13 streams (ms): control 5.187 / 8.604 / 10.034 and 5.188 / 8.603 / 10.032; TRIM 5.191 / 8.440 / 9.979 and 5.189 / 8.439 / 9.981; TRIM+C2BD 5.192 / 8.439 / 9.785.
- TRIM alone: 13 streams -0.053 ms (-0.5%, control spread 0.002), 6 streams -0.16 ms (-1.9%), 1 stream flat. Most of the 13-stream gain of the pair is C2BD, which stays off for accuracy.
- Gate: 13/13 constrained answers identical one at a time in all five runs. Kept behind QWEN3_VL_LOWC_TRIM (exact), recommended on.

### 2026-12-25: NRT 1006 serving crash: root cause and fix (vision 89e200d, under SGLANG_NEURON_DEVICE_GRAMMAR)
- Crashing set: EAGLE-3 + SGLANG_NEURON_DEVICE_GRAMMAR + topk_topp sampler. Stops with the greedy sampler or without EAGLE-3. Crashes with any of late mask, row split, fused sampler, TRIM+C2BD, the 1536 prefill bucket, PREFILL_ATTN_FRESH or grammar drafts turned off. Happens on nodes 72 and 22.
- Cause: sampling.py _filtered_pick pool gather (pool_tokens = per_rank[...].gather(1, order)). On grammar-masked rows (-inf) the NKI top-k returns NaN values, and on rows with fewer than k entries above a tie it returns indices past the row (9497 in a 9496 row). Every decode step of a grammar request read out of bounds from the first forced tool call on; the server died later at a sync point. Reproduced on one core (39 verify rows, a third masked).
- Fix: _masked_pool_topk: the kernel sees masked entries as the dtype's lowest finite value; entries returned at about that value or outside the row come back as (-inf, index 0). Rows without a mask are unchanged; flag-off path unchanged.
- Gate: full crashing order (warm-up, 13 constrained answers one at a time, 3 timed 13-stream chat passes) three times: no out-of-bounds read, no NRT error; 13/13 answers and token ids identical to pre-fix in two runs. The third (two servers on one node, host stalls 20-40 ms) had one HTTP 500 from the late mask's poison token reaching the grammar; a pre-fix shared-node run showed the same, so that is a separate late-mask timing hole under host load (open).
- Earlier entries that called this profiler-only or node 72 were wrong. Ledger: 10 rows (q3vl-oobbisect). Logs: q3vl-oobbisect-logs.

### 2026-12-25: EAGLE-3 draft head fine-tuned on served tool-call and chat outputs: refuted (tools fork q3vl-drafttune 8f8a0c7)
- Data: 2459 of 4300 served prompts (1.82M tokens; tool calls with 20 document tools and glaive tools, chat), target hidden states on CPU at ~400 tok/s; 2 passes from the AngelSlim head, same shape (serving graphs unchanged).
- Offline first-draft acceptance on 300 held-out prompts, old -> new: argument text 0.567 -> 0.603, keys 0.56 -> 0.76, structure 0.79 -> 0.91, closing quotes 0.66 -> 0.79, literals 0.82 -> 0.88, chat 0.551 -> 0.580.
- Serving tool calls, tokens a step (tok/s): 1 stream 1.83 -> 1.88 (331 -> 344), 6 streams 1.81 -> 1.88 (214 -> 222), 13 streams 1.81 -> 1.88 (185 -> 192, +4%). Chat 13 streams 2.19 -> 2.13 (225 -> 218, inside noise, wrong way).
- Kill line +0.1 tokens a step at 13 streams: +0.072, refuted. Gate: each head self-consistent 13/13; old vs new 1/13, every split at near-tie wordings (accepted-length changes alter verify shapes and bf16 rounding). No flag added.
- Lever left: prompts closer to the customer's report traffic; more of the same data is not expected to reach +0.1 (gains flattened by the second pass). Ledger dfd3bc25d1fc7529.

### 2026-12-25: grammar shared-memory KeyError explained (row split only; fix on fork q3vl-gshm f32123d, not merged)
- Fires once per server run at the first grammar request, when ranks 1-15 attach to the row-split bitmask segment: all 16 ranks share one resource tracker, and grammar_rows.py:59 unregisters the name per rank, so all but the first hit a missing name (resource_tracker.py:453, 9-11 tracebacks).
- Effect: no mask is dropped; the segment (~2.4 MB) is left in /dev/shm after every server exit (leak).
- Fix: ranks map untracked and rank 0 unlinks once all ranks have mapped (as node_shm_min.py does). Local 8-process check: no KeyError, no leftover segment, identical masks. Needs one short server run to confirm; low priority since QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT is refuted and off.

### 2026-12-25: draft head fusion in serving (QWEN3_VL_SPEC_DRAFT_FUSE, vision 4cccb62, default off)
- 13 streams, full stack (C2BD off), two runs per arm, node 9: control step 10.041-10.046 ms, fused 9.925-9.927 ms: -0.116 ms (-1.2%), control spread 0.005. Tokens a step 2.142 vs 2.128.
- Gate: fused answers differ from control (2/13 identical, splits between tokens 88 and 357; deterministic across runs). Teacher-forced (control's unconstrained greedy): control 0.9634 / 0.9636, fused 0.9673 / 0.9673: no accuracy loss.
- Missed the pre-set 0.15 ms line but is ~25x the noise and gated; kept as an opt-in, not recommended by default yet.
- Profile (bucket-13 control step, no crash): the two draft steps take 643 us: 400 busy, 243 idle waiting on collectives. Busy: attention 135, untagged 150, draft glue 79; the fused pieces (LM head, norms, MLP, argmax) were 158 us, so at most ~40 us is left there. Next draft lever: the collective waits (243 us) and the draft attention.
- Needs its own compile cache (kernel sources differ). Logs: q3vl-draftfuse2-logs.

### 2026-12-25: late mask correctness holes fixed (vision e700c6c; QWEN3_VL_SPEC_GRAMMAR_LATE_MASK only)
- Hole 1 (host load): _late_mask_start (sglang_model.py ~1124) took the last time the previous graph was seen unfinished as the step's earliest start; under host CPU load the host sees a graph finish up to ~10 ms late, so poisoned steps showed write offsets of 1.7-2.2 ms (under the 5.5 ms line) and were not redone. Fix: on the late path a step launches only once the previous graph is seen finished, and the offset counts from the step's own launch start.
- Hole 2 (no load needed): a late-mask redo on a request's first decode step restored the previous request's draft state, so answers drifted from flag-off. Fix: such a step takes the usual path.
- Gate (36 unpinned busy loops in the pod): 3 passes, 13/13 identical to flag off, 0 WRONG TOKENS, 0 HTTP 500, 55/55 forced tool calls at 13 streams. Before: 5-12 of 13 broken per pass. No load: 13/13 identical.
- Cost: forced tool calls 13 streams, no load: 125 tok/s fixed vs 139 unfixed (-10%); the device idles for the finish check and launch. The earlier late-mask gains (13 streams 139 -> 179) were measured with the holes and must be re-measured against late mask off.
- Ledger: 4 rows (q3vl-latefix). Logs: q3vl-latefix-logs.

### 2026-12-25: draft step collectives at 13 streams (fusion on): closed (fork q3vl-draftcoll 145845e)
- 8 collectives, 98 us vs ~68 us ceiling (7.4 us a call + ~3.1 us per 160 KB). First step: embedding all-reduce 213 KB 16.1 us (ceiling 11.5), attention all-reduce 213 KB 17.0 (11.5), MLP all-reduce 53 KB 14.0 (8.4), argmax all-gather 104 B 5.6 (~6). Second step: three 53 KB all-reduces 13.6/12.5/13.5 (8.4 each) + all-gather 5.7. No rank skew or transfer wait: every call starts 1.47 us after its input is ready. The "idle" in the draft steps is dependency waits, the largest ~44 us inside the 52-row attention.
- Closed by estimate: merging the two all-reduces of a step (the MLP needs the attention sum); the all-gather already carries argmax pairs only; embedding all-reduce removal was refuted earlier (DRAFT_EMBED_LOCAL).
- Tested QWEN3_VL_SPEC_DRAFT_BONUS (first draft step on the 13 next-token rows; the 39 earlier rows only write draft K/V; CPU-exact): 13 streams 10.107 vs 9.925 ms (+0.18, slower): the draft features matmul (~76 us) lost its overlap with the verify sampler and ~70 us of K/V copies landed on the path. Teacher-forced 0.9666 vs 0.9675. Refuted. Upper bound if both were hidden: ~64 us.

### 2026-12-25: late mask after the fixes: no gain; real tool-call throughput with correct constraints (vision 3ce3832, node 22, 2 runs per arm)
- Forced tool calls, step median 1 / 6 / 13 streams (ms): late off 12.52 / 13.99 / 15.83 and 12.54 / 13.99 / 15.88; late fixed 12.56 / 14.16 / 16.01 and 12.52 / 13.97 / 15.72. Equal within spread; 0 redos, 0 wrong tokens, 0 HTTP 500; gate 13/13 identical. Late mask refuted; leave it off.
- Tool calls tok/s per stream (late off): 145.6 / 119.6 / 96.6 at 1 / 6 / 13 streams, ~1.8 tokens a step. Chat 13 streams on the same server: 10.05 ms, 187.5 tok/s.
- Correction: earlier tool-call numbers (13 streams 139 -> 179, and 183-211 in the end-to-end tables) were measured with the late-mask holes, which let the mask fill overlap the forward unsafely. They are not valid.
- Largest gap for tool-call traffic: the constraint path costs ~7.3 ms a step at 1 stream (12.5 vs ~5.2) and ~5.8 ms at 13 (15.8 vs 10.05), against 2.1 ms of host path measured before. Breakdown running (q3vl-gstep).

### 2026-12-25: forced tool call step breakdown (late mask off); row split is the win (fork q3vl-gstep 9540a0e for LEAN_LOCAL)
- Servers run every decode in bucket 13, so chat is 10.14 ms at 1 stream and 10.05 at 13; the constraint costs ~2.45 ms a step at 1 stream and ~6.2 at 13, all host time. The device step for tool calls equals chat (10.0-10.15 ms, same program; program-switch fences only at prefill/decode alternation).
- 1 stream, 12.585 ms: device 10.13; completion seen late ~0.7 (ceiling 0.13); mask fill 0.57 incl. 0.07 draft readback (~0.03); shard + upload 0.19 (~0.05); submit 0.71 + ~0.4 launch hand-off (~0.2).
- 13 streams, 16.24 ms: device 10.05; mask fill 3.48 (SGLang's fill on every one of 16 ranks; ~0.4); submit + hand-off + late completion ~1.1 (~0.3); rank skew at the start barrier ~0.5 median, ~2 p90; shard + upload 0.31; wait to fill 0.12.
- Tested: QWEN3_VL_SPEC_GRAMMAR_LEAN_LOCAL (lean fill on plain ints on every rank): 13 streams 16.28/16.12 -> 14.63/14.76 ms, check mode 0/12,000 steps differ; confirmed but not merged, because QWEN3_VL_SPEC_GRAMMAR_ROW_SPLIT=1 (fill split across ranks) gives 12.59/12.54 ms: tool calls 13 streams 111 -> 144-146 tok/s (+29%), 1 stream 12.28 ms; gate 13/13 identical. Row split was refuted earlier only because the (unsafe) late mask hid the fill; it is now recommended.
- Row split leaked its shared-memory segment (KeyError at first grammar request); fix merged: vision aa9a679 (ranks map untracked, rank 0 unlinks once all mapped).
- Left after row split: ~2.5 ms a step: submit + launch ~1.1, late completion ~0.7, upload ~0.2, one request's fill ~0.5. Node 9 shared with another job (load 10-25), so host times may be slightly high.

### 2026-12-25: end to end with the final settings (one replica, split prefill/decode, node 22; plugin e46f849, row-split arm a221cbd)
- Final set: EAGLE-3 K=2, device grammar + topk_topp (89e200d fix), fused sampler, LOWC_TRIM, grammar drafts + lean; late mask, C2BD, draft fuse off. Tok/s per stream p50, shipping defaults -> final -> final + ROW_SPLIT:
  - 3.44 req/s: chat 178-188 -> 191-196 -> 200-201; image 191-192 -> 187 -> 196-199; tool calls 147 -> 140-141 -> 158-160. First token p50 unchanged (chat 72-74, image 86-89, tool calls 83-85 ms). Moderation p50/p90 ~110-116 / 161-166 ms on all.
  - 5.67 req/s: defaults queue (19 in flight, chat first token p50 593 ms, moderation 1418/3271 ms); final still queues (16 in flight, moderation 753/2367); final + row split keeps up (11 in flight; chat 181, image 183, tool calls 142; first token p50 76 ms; moderation 105/946).
  - 13 streams: chat 195-199 -> 210 -> 220-223; image 184-191 -> 215-223 -> 207-223; tool calls 126 -> 96 -> 139-140 (tool step 11.9 -> 19.2 -> 13.1 ms). Moderation at 13 streams 383-398 / 443-450 ms on all.
- Gate: 0 errors, 0 NRT 1006, 0 WRONG TOKENS, 0 HTTP 500; image answer identical; 13/13 repeat for final and row split; row split = final 13/13; 96/96 constrained answers valid JSON. Defaults 1/13 repeat (no early bind). Leak fix: 0 KeyError, /dev/shm clean (defaults without the fix: 21, 2 segments left).
- Draft fuse in split serving: 13-stream step 10.01 vs 10.02 ms, refuted there.
- Correction: the earlier 286 tok/s chat at 3.44 req/s depended on the unsafe late mask; the valid figure is ~200. Ledger 3a1a92315f1ae03a, c2b4f2782b6a4440, 6fa92dbafe4691b6. Logs: q3vl-e2efinal-logs.
- Gaps to targets: chat 285 tok/s per stream (at ~200-223); moderation ~115 ms met at the customer's load, not at 13 streams.

### 2026-12-25: tool-call step host path after row split: submit and completion split; lean submit refuted (fork q3vl-gsubmit 8fdd105)
- Submit 0.73-0.81 ms: input list 0.07; torch-neuronx Python executor 0.31-0.33 (output allocation 0.10); torch-neuronx C++ enqueue 0.30 (converts and registers all 509 graph inputs under the GIL). Hand-off ~0.4 ms: waking the runtime thread, then the runtime schedule call 0.17-0.24 ms. Completion seen ~0.7 ms late: runtime sees the end after 0.12 (ceiling), then ~0.26 ms of two blocking thread wake-ups in torch-neuronx before the copy thread reads tokens; copy thread -> scheduler 0.05-0.07. Not GIL contention with the fill (fill starts after the wait).
- SGLANG_NEURON_DIRECT_SUBMIT_LEAN=1 (only changing inputs, executor parts called directly): 13 streams 12.47-12.66 vs 12.50-12.66 ms control, 1 stream 12.16-12.26 vs 12.22-12.30; submit 0.73-0.78 -> 0.65-0.73. Refuted. SGLANG_NEURON_INLINE_RESULTS=1 stopped by estimate (removes 0.06 ms).
- What is left (C++ enqueue, output allocation, runtime wake/schedule, completion wake-ups) is inside torch-neuronx; the one lever is queueing the step ahead, which the mask dependency blocks.
- Experiment cost: the compile-cache source check covers every plugin file, so any host-only change forces an ~11-minute recompile.

## Moderation at 13 streams, split (2026-12-25)

- The 383 ms figure was 13 moderation calls sent at once with no chat. One moderation call next to 13 decoding chat
  streams is 115-116 ms p50 on the final settings (two runs), so moderation beside 13 streams meets the target.
- 13 moderation calls at once (three runs alike, parts add to 397 against a client mean of 396.5 ms): waiting at the
  prefill server 206, prefill plus KV hand-off 88, waiting at the decode server under 1, 20 tokens of decode 96
  (11 steps of about 8.5 ms at 13 rows), client and streaming about 9. The prefill server runs one request a forward
  (about 30 ms each), so the calls queue. With no queueing the floor is still about 127 ms; only multi-request
  prefill removes the wait, and it crashes under EAGLE-3 and measured about 32 ms a request at this prompt size.
- Refuted: a 14-row decode bucket with 14 requests allowed. Moderation beside 13 chat p50 128 / 159 ms against
  115 / 116, chat beside it 205-210 against 218-222 tok/s (5-7% worse). Gate identical. Nothing merged.
- Logs: /tmp/trf/joblogs/q3vl-modq-logs.

## Decode graph sizes at the customer load (2026-12-25, plugin d275cd0, node 22)
- Graphs 1 2 3 4 6 7 13 (the job yaml's LONG_DECODE_BS) with EAGLE-3 K=2: crashed in decode warmup (sequencer bad
  opcode, NRT 1004 class, all 16 cores) at a 32k graph after a 6-row graph; "1 6 13" crashed the same way at the
  13-row 32k graph, which warms clean without the 6-row graph. The job yaml now says to use 1 8 13 with EAGLE-3.
- Control "1 8 16" builds graphs 1, 8 and 13 (16 is capped at max running 13). Two same-graph servers, 4 replays at
  3.44 req/s: chat p50 203-210 tok/s (spread ~3%), image 196-209, tool calls 158-160, first token chat 72-73 ms,
  moderation p50 106-115 ms. 13 streams: chat 213-223, image 215-225, tool calls 140. Gate identical, 0 errors.
- Steps at the customer load by requests in flight: mean 5.13; 2-7 requests are 83% of steps and all pad to the
  8 graph (10.97 ms) against 5.27 ms for one request; 37% of the computed rows are padding. Next: graphs 1 2 4 8 13
  (no 6-row graph), node 59.
- Graphs 1 2 4 8 13 (node 59, pod q3vl-ladder2, ledger cbe66ecc05d44bdf): all 15 graphs warm clean. At 3.44 req/s
  chat p50 200.8 / 200.1 -> 212.7 / 220.9 tok/s (+6 / +10%, control spread 0.35%), image 203-206 -> 209-213, tool
  calls 160 both, first token unchanged, moderation p50 115 -> 108-109 ms. Step ms: 1 row 5.27, 2 rows 6.4, 4 rows 9.8,
  8 rows 11.1, 13 rows 12.8; padded share 0.36 -> 0.19. 13 streams: chat and image inside the control range, tool
  calls -1.2% (fewer tokens accepted a step). Gate (one at a time) identical, 0 errors.
- Not shipped yet (MIXED): under load the candidate's tool answers are ~6% longer (mean 354-358 vs 333-336 tokens)
  and hit the 400 cap more often (46-53 vs 17-34 of 201). The one-at-a-time gate runs on the 1-row graph in both arms,
  so a batched answer check (validity, length, teacher-forced agreement at 2 and 4 requests) is running, node 59.
- Warmup crash cause and fix (fork vision 0ac550d, from q3vl-ladfix 850584f; logs q3vl-ladfix-logs): the decode MoE
  kernel (moe_lowc_bf16) loads expert weights by runtime index, and unused slots carry an out-of-range id so their
  loads are skipped. Skipped loads on the Sync hardware DMA queue leave the next program's first run hanging on a
  sequencer BAD_OPCODE, depending on which programs ran before (why 1 8 13 is clean). Launch-blocking puts the hung
  core at that load in layer 0. QWEN3_VL_LOWC_SKIPQ=p issues only the skippable loads on GpSimd: the full
  1 2 3 4 6 7 13 ladder (21 graphs) warms and serves, exact (kernel bit-identical at 3-39 rows), gate identical,
  step unchanged (1 row 5.26 ms, 13 rows 10.0 chat / 13.1 tool calls; 6-row graph 8.40 ms vs 8.50 on the 8 graph).
  QWEN3_VL_LOWC_NOSKIP=1 (diagnostic) also fixes it but is ~9% slower at 6 rows.
- Batched tool-answer check of graphs 1 2 4 8 13 (node 59, q3vl-batchgate, ledger cd4868b9b0b9414d): ~200 forced tool
  calls, greedy, in groups of 2 and 4, two runs per arm. Groups of 4: valid JSON with the right tool 162 / 172 vs
  control 182 / 175, 400-cap hits 39 / 29 vs 19 / 25 (pooled p 0.02), mean 348 vs 340 tokens. Groups of 2: equal
  (valid 177 / 182 vs 182 / 182, cap hits 23 / 18 vs 19 / 19). One at a time both arms identical (valid 169, 32 cap
  hits). Every invalid answer in both arms is cut at the 400 cap; no other JSON errors or loops. Teacher-forced
  agreement against the plain server: top-1 never worse (4-groups 0.9699 / 0.9694 vs 0.9690 / 0.9691), CE inside
  control's spread except one run +0.0011. Batched answers leave the one-at-a-time answer near token 70 in both arms
  at near-tie wordings; the candidate's summaries run a few tokens longer, so more pass 400.
- Verdict as written: REFUTED on validity at groups of 4 (cap hits). The model-closeness gate passes; the loss is
  answers crossing the bench's 400-token cap. Not recommended in the job yaml; the full ladder with SKIPQ is being
  measured end to end (node 22).
- Full ladder 1 2 3 4 6 7 13 with QWEN3_VL_LOWC_SKIPQ=p, first replay pair at 3.44 req/s (node 22, q3vl-ladder3,
  stopped early: the GRPO runs took every trn3 node): chat p50 199.5 control vs 199.7, no gain. Step ms by graph:
  1 5.28, 2 6.57, 3 7.08, 4 10.08, 6 11.29, 7 12.44, 13 12.87; control 1 5.28, 8 10.98, 13 12.82. The 6- and 7-row
  32k graphs are slower than the 8-row graph, and 8-12 requests now pad to 13. 1 2 4 8 13 stays the better set.
- Uncapped batched tool answers, graphs 1 2 4 8 13 vs control (node 59, groups of 4, max_tokens 1024, one run per arm,
  ledger ea13230ae4ac639c, inconclusive: the second run was lost to the GRPO node request): valid with the right
  tool 196 vs 197 of 200; cut at 1024 4 vs 3, all token loops; mean 368.5 vs 357.3 tokens. The 400-cap gap (68 vs 44
  cut) mostly closes once answers may finish. One more run per arm decides it.
