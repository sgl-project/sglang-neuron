# Qwen3-VL-30B-A3B video input (QWEN3_VL_VIDEO=1)

Branch `video` of yahavb/sglang-neuron, on top of `vision` (PR 41: text and one image grid). Jobs and gate:
yahavb/qwen3-vl branch `mg-video` (qwen3-vl-30b-a3b-sglang-trn3-video-job.yaml, qwen3-vl-30b-a3b-video-reference-job.yaml).

## What is served

- One clip shape: what lbw-web's /api/describe sends. An mp4 of exactly 12 frames at 16 fps, 352x208, given as a
  `video_url` with a `data:video/mp4;base64,` URL. Anything else gets a 400 naming that shape. With the flag off, a
  video request gets a 400 saying video is off.
- The Neuron image has neither torchcodec nor decord, so SGLang's own video loader cannot decode. The processor patch
  (sglang_patches/qwen3_vl_video.py) decodes with PyAV (RGB24) and keeps all 12 frames. SGLang's default would sample
  2 fps, which is 4 of the 12 frames.
- The HF video processor resizes to multiples of 32 within its pixel bounds. For this clip that is 352x192, grid t 6,
  h 12, w 22: 1584 patches and 396 tokens, in 6 groups of 66. The server derives the grid from the checkpoint's
  video_preprocessor_config.json at startup and logs it.
- The prompt has 6 token runs, one per temporal group. A timestamp ("<0.4 seconds>") and the vision start and end
  tokens sit between them. SGLang computes the M-RoPE positions (Qwen3-VL: each group is a t=1 image, and text
  positions advance between groups). The prefill already takes them as they are.

## How it runs

- A second tower graph for the video grid, using the image graph's weights. It is fullgraph and static shape, and it
  compiles at warmup next to the image graph.
- Attention follows HF's cu_seqlens, so each temporal group of h*w patches is its own segment:
  - In the sequence-parallel tower (QWEN3_VL_VISION_SP=1, the shipped setting), each rank's query rows are masked to
    the keys of their own group. The group ids are an uploaded input, so every rank traces the same graph.
  - In the tensor-parallel tower, the groups are folded into the flash attention's batch next to the heads.
    This path is untested on hardware.
- Both tower graphs emit the same row count, the larger of the two grids (396 video against 390 image), with zero rows
  after a grid's own. So one prefill graph serves text, image and video. Token run k reads tower rows
  66k to 66k+65, and the deepstack adds use the same rows.
- With the flag off nothing changes: same graphs and same row count.

## Results (trn3, TP16 on 4 devices, LNC2, 2026-12-25)

The clip is media/cat_sunglasses_12f_352x208.mp4 in qwen3-vl `mg-video`: 12 frames of the Muse-Glimmer cat clip,
cropped and scaled to 352x208, H.264, 16 fps. The prompt asks for a detailed description of the clip. Greedy decoding,
128 tokens.

Inputs match the CPU reference exactly:
- The RGB frames from PyAV have the same sha256 on the server and in the reference.
- The fp32 patches the tower gets have the same sha256 (abe2a41b...) on both.
- Both have 481 prompt tokens and grid 6 x 12 x 22.
- The server logs the 6 token runs at 11-76, 85-150, 159-224, 233-298, 307-372 and 381-446. Each run is 66 tokens,
  with a timestamp and the vision start and end tokens between runs.

Tower check: the server's video tower rows against HF's tower on the same patches, on the CPU, script
video_tower_check.py. Relative RMS error by output block (merged, then deepstack 0, 1 and 2):
- Server against HF fp32: 3.8%, 2.2%, 3.3%, 3.6%. Median row cosine 0.9998.
- HF bf16 against HF fp32, the rounding scale: 2.6%, 1.5%, 2.5%, 3.0%.
- HF with one attention segment over the whole clip, against HF fp32: 53%, 31%, 44%, 44%. This is what a missing
  group mask gives.
- So the server's tower matches HF within bf16 rounding, and the per-group mask is doing its job.

Answer:
- The server's greedy answer is the same on 3 cold runs. It is also the same on 4 servers on two nodes, at two
  plugin commits.
- The CPU bf16 greedy answer starts the same and first differs at word 21. The server says "brown-tinted lenses and a
  tortoiseshell frame", the CPU says "brown frames and dark lenses".
- Teacher-forced score of the server's 128 tokens through the CPU model (qwen3_vl_hf_reference.py --score-only):
  - fp32: top-1 agreement 125 of 128, cross-entropy 0.322. The server's three other picks trail the CPU's top-1 by
    0.63, 0.06 and 0.04 logits.
  - bf16: 123 of 128, cross-entropy 0.324. The gaps are 0.75, then four of 0.125 or less.
  - The image gate on PR 41 is of the same kind (60 of 61 against fp32). The answer is the eager model's up to
    near-ties.

Timing comes from paired runs on node 192-72: video off, then video on, back to back from the same compile cache,
8 requests a stream, 256 tokens with ignore_eos, cold (unique system line and unique pixels per request).

| | video off | video on |
|---|---|---|
| video first token, 1 stream | refused (400) | 110 ms (515 prompt tokens) |
| video 1 / 6 / 13 streams, tok/s a stream | - | 281.6 / 152.6 / 123.8 |
| video 6 / 13 streams, total tok/s | - | 748 / 1276 |
| video first token at 6 / 13 streams (median) | - | 310 / 540 ms |
| image first token, 1 stream | 88 ms | 90 ms |
| image 1 / 6 / 13 streams, tok/s a stream | 291.4 / 142.1 / 114.5 | 308.5 / 142.5 / 114.4 |
| image first token at 6 / 13 streams | 322 / 570 ms | 296 / 570 ms |
| text first token / tok/s, 1 stream | 73 ms / 279.7 | 71 ms / 309.2 |

- Video tower, with QWEN3_VL_VISION_TIMING=1 (upload plus graph, a device sync): median 12.9 ms, min 11.9 ms, over
  72 calls. The image tower on the same server: 11.75 ms.
- Image and text did not regress. The 1-stream decode varies by plus or minus 6% between runs on this node with
  either setting (an earlier video-off run gave 310), so the off/on decode gap is noise. The image gate answer is
  identical with video on and off.
- An earlier video-on run on node 192-9 is discarded. A CPU reference job and another agent's CPU jobs held 93% of
  that node's CPUs, and every number was 3x slower, text included. Host-bound decode needs a quiet node.

## Open items

- Asking about the same clip twice gives another answer from word 36 on ("pristine" against "appears"). That token is
  a near-tie in the CPU fp32 model too, with a 0.035 logit gap, so a different prefill split can flip it. But the
  repeat's first token is no faster than a cold one (99 against 97 ms), while an image's repeat is (67 against 85
  ms). So the video prompt's prefix cache may not hit whole. The cause is not found.
- The tensor-parallel tower path for video (QWEN3_VL_VISION_SP unset) is written but has not run on hardware.
- Video features travel as fp32 patches (9.7 MB a clip; bf16 with QWEN3_VL_PIXELS_BF16). There is no uint8 path like
  the image's.
- Every plugin file counts toward the compile cache's kernel stamp, so a change to vision.py or to the patches needs
  a new cache (CACHE_TAG).
