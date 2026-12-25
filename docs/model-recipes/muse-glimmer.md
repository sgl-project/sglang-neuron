# Muse-Glimmer on Neuron

`MuseGlimmerForConditionalGeneration` (Muse-Glimmer-30B) runs text, one image or one video a request on the
[runtime](../design/runtime.md) in bf16, as an aggregated server. The host is
`sglang_neuron/models/muse_glimmer/sglang_model.py`, the text graphs are `graph.py`, the vision tower is `vision.py`
and the media preprocessing is `media.py` (with `sglang_patches/muse_glimmer_media.py`). `--language-model-only`
still works: the host then skips the vision weights and SGLang refuses media.

## The model

52 layers, hidden 6656, 32 query and 2 KV heads of 128, a SwiGLU MLP of 19968 and a vocabulary of 202048. The layers
repeat [sliding, sliding, sliding, full]: a sliding layer attends a window of 2048 with RoPE, a full layer attends the
whole context without RoPE. What differs from the dense transformer:

| Difference | What the graphs do |
| --- | --- |
| Gated attention | `o_proj(attn * sigmoid(gate_proj(x)))` |
| Q/K norm without weights | an RMSNorm on each query and key head; the query's gain is the whole softmax scale |
| Four norms a layer | centered RMSNorms (`x * (1 + w)`) before and after the attention and the MLP |
| Logit soft cap | `cap * tanh(logits * output_multiplier / cap)` on each rank's vocabulary shard |

The prefill and the decode are PyTorch over the runtime's paged pool. With `SGLANG_NEURON_MUSE_GLIMMER_TKG_ATTN=1` the
decode's attention runs nkilib's `attention_block_tkg` (QKV projection, Q/K norm, RoPE, paged attention and the K/V
write); the gate and `o_proj` stay in PyTorch. The kernel reads one KV head a rank, so it needs an attention TP of at
least 2.

## Image and video

Media runs at fixed shapes, so each one is one compiled vision graph (fullgraph, static shapes):

- an image is resized to the closest of 448x448, 644x476 and 476x672 by aspect ratio
  (`MUSE_GLIMMER_IMAGE_SHAPES=644x476` serves only that one);
- a video is cut to 8 frames (`np.linspace(0, n-1, 8).round()`), resized to 480x368: grid [4, 20, 26], 520 tokens,
  with the real timestamps.

The tower runs once per item (rows cached by the item's hash) and its rows replace the media tokens in the prefill's
embedding. With `MUSE_GLIMMER_VISION_TP=1` the tower's layers are split over the attention TP group (one head a rank
at TP16); otherwise every rank runs it whole. `MUSE_GLIMMER_VISION_EARLY=1` runs the tower when a request arrives,
before its prefill. `MUSE_GLIMMER_VISION_TIMING=1` logs each tower run. A media prefill runs one request a forward.

## Serving

Aggregated, on four Trn3 devices (`--tp-size 16`, LNC2), with the flags it was tested with:

```bash
MUSE_GLIMMER_TKG_ATTN=1 MUSE_GLIMMER_NEURON_MODEL_TYPE=transformer SGLANG_NEURON_DECODE_CONTEXTS=256,512 \
MUSE_GLIMMER_IMAGE_SHAPES=644x476 MUSE_GLIMMER_VISION_TP=1 \
python3 -m sglang.launch_server --model-path /models/Muse-Glimmer-30B --served-model-name Muse-Glimmer-30B \
  --tp-size 16 --context-length 2048 --chunked-prefill-size 1024 --max-running-requests 1 \
  --max-total-tokens 16384 --mem-fraction-static 0.6 --disable-radix-cache --reasoning-parser muse \
  --host 127.0.0.1 --port 30000
```

`SGLANG_NEURON_MUSE_GLIMMER_TKG_ATTN` is accepted as another name for `MUSE_GLIMMER_TKG_ATTN`.

For 13 concurrent requests, add `--max-running-requests 13 --cuda-graph-bs-decode 1 6 13` (16384 tokens hold 13
clips of 856 tokens). The decode step does not depend on the KV pool size: one stream decodes 117.5 tok/s with
16384 tokens and with 32768, and the decode graph's device time is 8.61 / 8.48 ms on both. An earlier 72.4 tok/s at
32768 did not reproduce.

`MUSE_GLIMMER_LM_HEAD_IN_OUT=1` (opt-in) holds the LM head shard as [H, V / tp]. Off, the compiler transposes the
whole shard on the PE every step: the decode graph's tail falls from 487 to 291 us, and one stream decodes 119.3
tok/s instead of 117.4. `MUSE_GLIMMER_TKG_FUSED_NORM=1` (opt-in, with the TKG attention) applies each layer's input
RMSNorm inside the decode attention kernel: 120.6 tok/s with both. `MUSE_GLIMMER_TKG_SB_OUT=1` (opt-in, with
`MUSE_GLIMMER_TKG_FUSED_NORM`) keeps the kernel's attention output in SBUF and stores it as whole rows, instead of
one 4-byte DMA descriptor per element (about 11.5 us a layer): the device step goes from 8.27 to 7.76 ms, and one
stream decodes 128.3 tok/s with all three. `MUSE_GLIMMER_MLP_SPLIT=1` (opt-in, with the TKG attention) computes
the decode MLP's gate and up projections as two matmuls on the two column halves of the fused weight, so each
physical core holds the gate and up columns it multiplies; one matmul over both put gate on one core and up on the
other, and silu(gate) * up waited about 10 us a layer for a core-to-core copy. Device step 7.76 -> 7.51 ms; 13-sequence
server, per stream / total: text 1 stream 132.6, 6 streams 97.4 / 567, 13 streams 84.7 / 1048 tok/s (128.8, 92.2 / 538,
76.5 / 951 without it); image 13 streams 74.9 / 831, clip 13 streams 68.2 / 699.
`MUSE_GLIMMER_NORM_ADD=1` (opt-in, with `MUSE_GLIMMER_TKG_FUSED_NORM`; one-row decode graphs only) runs, after
each all-reduce, one NKI kernel on one physical core for the norm of the reduced row, the residual add and the norm of
the sum (the graph's norms split the row over both physical cores and exchange each sum between them). Device step
7.51 -> 7.41 ms; one stream: text 132.6 -> 135.2, image 129.0 -> 134.1, clip 127.8 -> 133.6 tok/s. The 6-row graph
lost 4-7% with it, so graphs of more rows keep the graph's norms. With it the norm scales are fp32 and precomputed at
load, and the attention kernel takes the already-normed row.
`MUSE_GLIMMER_NORM_ATTN=1` (opt-in, with `MUSE_GLIMMER_NORM_ADD` and `MUSE_GLIMMER_TKG_SB_OUT`; one-row decode graphs)
runs the norm-add after each MLP all-reduce and the next layer's attention as one NKI kernel. One stream: text 135.3,
image 131.4, clip 131.4 tok/s, within 1% of NORM_ADD alone; the kernel's input load still waits behind the weight
prefetch DMAs.
`MUSE_GLIMMER_TKG_HEADSPLIT=1` (opt-in, with `MUSE_GLIMMER_TKG_SB_OUT`; LNC2 with 2 query heads and 1 KV head a rank,
as at TP16) splits the decode attention kernel between the two physical cores by query head instead of by the prior:
each core runs attention_block_tkg as a one-core program on its head and the shared KV head, with its own QKV columns
over the whole hidden size (two load-time [H, 3 d] parameters a layer, ~0.5 GB a rank), so the cores no longer
exchange QKV partial sums or softmax halves. With `MUSE_GLIMMER_NORM_ATTN` each core also does the whole norm-add. Every
decode graph uses it. Device step 7.41 -> 7.26 ms (layer 133 -> 126 us). 13-sequence server with all the flags above,
per stream / total (without it in brackets): text 1 stream 137.4 (135.1), 6 streams 102.1 / 594 (97.3 / 567),
13 streams 86.8 / 1073 (84.7 / 1048); image 136.0 (134.1), 93.4 / 505 (92.1 / 498), 75.6 / 836 (74.9 / 829); clip
135.2 (133.7), 87.7 / 447 (87.7 / 445), 68.7 / 703 (68.2 / 699).
With head-split, also setting the platform's `QWEN3_VL_MOE_ATTN_IOTA_EARLY=1` (the mask's position iota on Vector,
early, instead of on GpSimd behind the weight-prefetch DMAs) adds a little at one stream: text 137.9, image 137.3, clip
137.3; 6 and 13 streams unchanged within noise (text 102.0 / 593, 86.4 / 1066; image 93.5 / 505, 75.8 / 839; clip
88.0 / 448, 68.9 / 704). Its other attention patches do not help here: HWDGE and QKV_ICOL are slower, SMALL_ACT and
PE_KT change nothing.

`MUSE_GLIMMER_PREFILL_BUCKETS=128,512` (opt-in) adds prefill graphs below the chunk, so a short prompt does not run
padded to the chunk's graph: text first token 0.099 -> 0.053 s at one stream. The answers stay correct but are no
longer token for token the 1024-graph ones (the bf16 sums change).

## What a launch refuses

- image or video input on a `--language-model-only` launch, more than one media request in a prefill, or a media
  shape outside the served ones;
- a dtype other than bf16, a quantized checkpoint, tied word embeddings, expert parallelism;
- layer kinds other than sliding and full attention, or more than one RoPE theta;
- `SGLANG_NEURON_MUSE_GLIMMER_TKG_ATTN=1` with more than one KV head a rank.
