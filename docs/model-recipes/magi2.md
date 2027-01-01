# MAGI-2 on Neuron

With this plugin, SGLang Diffusion serves MAGI-2 Base (`sand-ai/MAGI-2`) audio-video generation on a trn2.48xlarge
with BF16 weights, on torch-neuronx: from text, optionally with a first frame.
MAGI-2 is a 482B mixture-of-experts diffusion transformer: 40 blocks, hidden size 6144, 4-stream mHC, 64 query / 8
KV heads with attention sinks, and on blocks 2-37 a MoE of 16 heads x 256 experts (top 8). It produces a video and a
44.1 kHz stereo soundtrack in one 16-step Euler trajectory, without classifier-free guidance.

The model runs 8-way tensor parallel (TP8) x 8-way Ulysses sequence parallel (SP8) on the 64 logical NeuronCores
(LNC=2). The pipeline is `sglang_neuron/diffusion/magi2_pipeline.py`; the model is in
`sglang_neuron/diffusion/models/magi2/`, its NKI kernels in `sglang_neuron/diffusion/kernels/magi2*.py`.

## The model

One SGLang stage (`NeuronMagi2Stage`) runs the whole request on every rank in lockstep
(`NeuronMagi2Model.generate`):

- the first frame and the references, encoded on the device by the Wan2.2 VAE encoder (images, videos) and the EAR
  VAE encoder (audios), as SGLang's `Magi2BaseReferenceStage` does (`encoders.py`);
- the Qwen3.5-27B text encoder on the device with FP8 experts (with BF16 experts on rank 0's host: its ~0.84 GB a
  rank leaves no room for the decoders' graphs), TP8 x PP8 over the DiT's groups (`text_encoder.py`; the vision tower and
  the embedding stay on rank 0's host); an encoded prompt is cached, so a repeated prompt skips it;
- the denoise loop: one compiled graph per layer kind and sequence length. The rows (video, audio, references, text)
  are split over the 64 ranks, 912 a rank at 540p; the first frame and the references are clean rows;
- the TurboVAE video decode, spatially sharded over the same 64 ranks (an 8 x 8 grid of blocks, a one-pixel halo
  exchanged before every 3 x 3 convolution); it gives the same pixels as the host decode, up to the device's float
  rounding;
- each rank's decoded block copied to the host and handed to rank 0 through shared memory, where the frames are
  assembled (no device-side gather of the whole video);
- the EAR audio VAE decode on rank 16's cores (no encoder there, off device 0), while rank 0 assembles the frames;
  its transposed convolutions run as polyphase convolutions.

The DiT is BF16 with FP32 accumulation, and its hot spots are NKI kernels:

| Part | Implementation |
| --- | --- |
| attention | a blocked kernel with the sinks, Ulysses all-to-all over the SP group (`magi2_blocked_attention`): the key / value head in the fewest blocks that fit in SBUF (2 at 540p, 8 at 720p), the query rows streaming through each in a rolled loop, a per-row constant offset instead of a running max, and two key tiles sharing one subtract and one exp; the number of valid keys is a runtime input, so prompts of any length share the graphs. Against FP32 its error is a quarter of nkilib flash attention's (8.1e-4 vs 3.7e-3 on a 540p layer) and it is faster (18.6 vs 22.4 ms a 540p layer); `MAGI2_NKILIB_ATTENTION_ROWS=<rows>` puts nkilib back below that many rows |
| Sol sparse attention (`MAGI2_SOL=1`, 720p) | SGLang's MAGI-2 Sol rules (512-row query blocks, 128-key tiles, tau 1.0, the first 4 steps dense, from 65536 valid rows): the selected tiles gathered by the DGE into SBUF two 32-tile chunks at a time, the unselected ones as a coarse mean term; query blocks sorted by their tile count so a core pair runs equal trip counts (`magi2_sol_attention`) |
| QKV+gate, output projection, MoE input / output projections | FGCC: the TP all-gather / reduce-scatter fused with the matmul (`kernels/fgcc.py`) |
| router | one kernel: sigmoid scores, exactly top 8 (the vector engine's max8, ties by expert index as `torch.topk`), the rank's quarter of the experts (`magi2_router`) |
| routed experts | expert-major: each expert's weights loaded once by the hardware DGE and kept in SBUF while its token blocks stream through; a block's scatter-add and the next block's gather overlap its matmuls (`magi2_routed_experts`) |
| MoE token exchange | one all-to-all over the SP group each way (a rank's MoE head over every row) |
| mHC pre | RMS norm, projection, modality blend and the pre-weighted stream sum in one pass over the streams (`magi2_mhc_pre`) |
| mHC post | the n x n stream mix and the branch output in one pass (`magi2_mhc_post`) |

A rank holds MoE head `2t + s // 4` (TP shard `t`, SP index `s`) and a quarter of its 256 experts.

## Setup

MAGI-2 needs an SGLang with MAGI-2 Base: [sgl-project/sglang#62561](https://github.com/sgl-project/sglang/pull/62561),
validated at `0cf5f4c3`. Start the Neuron container as the [setup guide](../getting-started/setup-guide.md) says,
with all 16 Neuron devices visible, and check that SGLang out at `/work/sglang`:

```bash
git clone https://github.com/sgl-project/sglang /work/sglang
git -C /work/sglang fetch origin pull/62561/head && git -C /work/sglang checkout 0cf5f4c3
NEURON_RT_VISIBLE_CORES=0 scripts/setup_sglang_diffusion_env.sh /work/venv /work/sglang
source /work/venv/bin/activate
export PYTHONPATH=/work/sglang/python
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

Validated with torch 2.14.0, torch-neuronx 2.14.3, neuronx-cc 2.29 and transformers 5.19.0.

The pipeline reads five components of the checkpoint (`base`, `text_encoder`, `turbo_vae`, `ear_vae`, and `vae`, the
Wan2.2 encoder of first frames). Pass the Hub ID, or a directory holding them, as
`--model-path`:

```bash
hf download sand-ai/MAGI-2 --include "base/*" "text_encoder/*" "turbo_vae/*" "ear_vae/*" "vae/*" \
  --local-dir /work/models/MAGI-2
```

### FP8 experts

The routed experts are 13.5 of a rank's 18 GiB of weights. Converted to FP8 once, offline, they take half (a rank's
tensors 18.26 → 12.84 GB), which is what makes room for references:

```bash
python -m sglang_neuron.diffusion.models.magi2.convert_fp8 /work/models/MAGI-2 /work/models/MAGI-2-FP8 --workers 8
```

The FP8 directory holds `base/` with each MoE layer's `W_gate_up` / `W_down` in e4m3 (at most 240, Trn2's e4m3) and an
fp32 scale per output channel, and links every other file to the original (7 minutes, 464 GB written). Serve it with
`--model-path /work/models/MAGI-2-FP8`; the loader reads the scales, nothing converts at load. The FP8 weights
multiply BF16 rows (weight-only): the experts run at the BF16 rate, the step time is the BF16 one.

## Serving

```bash
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_RT_MAP_HBM=1
sglang serve --model-path /work/models/MAGI-2-FP8 --num-gpus 64 --tp-size 8 --ulysses-degree 8 \
  --warmup-mode off --host 127.0.0.1 --port 30000
```

The DiT builds its own TP8 x SP8 groups (any other `--tp-size` / `--ulysses-degree` is refused). `--warmup-mode off`:
SGLang's server warmup request is another resolution (832 x 464); the model warms itself up instead.

**Warmup.** Before the server takes requests, the model runs one text-to-audio-video request of each shape in
`MAGI2_WARMUP` (default `540p`: 896 x 512, 125 frames at 12.5 fps), with Cache-DiT on, so every graph of that shape
is compiled and loaded: the text encoder's, the DiT's (its full layers and Cache-DiT's), the video and audio
decoders'. Then the server is frozen: a request that needs a graph the warmup did not build is refused with a message
naming it, instead of compiling for minutes while it serves. The NEFF cache keeps the graphs: the first start compiles
them (17.5 minutes), a later start loads them (6.3 minutes: 1.4 minutes of weights, then a 4.9-minute warmup).

The warmed graphs serve every text prompt that fits them: up to 1024 tokens into the text encoder, and up to about 590
text rows in the DiT's 540p bucket (58368 rows, the 57775 of the video and audio included; the text's padding keys are
masked by a runtime input). `MAGI2_WARMUP=` (empty) disables the warmup and the freeze: every graph then compiles on the
first request that needs it, which is what requests with references take today (below).

A request is SGLang's MAGI-2 Base request, for example the cookbook's 540p clip:

```bash
curl -sS http://127.0.0.1:30000/v1/videos -H 'Content-Type: application/json' -d '{
  "prompt": "A ferry crosses a quiet harbor. Waves lap against the hull.",
  "target": {"resolution": "540p", "aspect_ratio": "16:9", "fps": 12.5, "duration_seconds": 10},
  "seed": 42, "num_inference_steps": 16, "guidance_scale": 1, "enable_cache_dit": false
}'
```

A first frame is the request's `input_reference` (a path on the server or a URL):

```bash
curl -sS http://127.0.0.1:30000/v1/videos -H 'Content-Type: application/json' -d '{
  "input_reference": "/data/first_frame.png",
  "prompt": "A ferry crosses a quiet harbor. Waves lap against the hull.",
  "target": {"resolution": "540p", "aspect_ratio": "16:9", "fps": 12.5, "duration_seconds": 10},
  "seed": 42, "num_inference_steps": 16, "guidance_scale": 1
}'
```

References (`reference_groups`, SGLang's MAGI-2 Base field: images, videos with an optional audio track, standalone
audios) are encoded on the device and join the sequence as clean rows. A request runs when its rows (video, audio, text
and references) fit: 58368 with BF16 experts (540p, no reference), 62464 with FP8 (540p and one reference image of up
to 1 megapixel). The warmup builds text-to-audio-video graphs only, so a warmed server refuses references; serve them
with `MAGI2_WARMUP=`:

```bash
curl -sS http://127.0.0.1:30000/v1/videos -H 'Content-Type: application/json' -d '{
  "prompt": "A ferry crosses a quiet harbor. Waves lap against the hull.",
  "reference_groups": [{"image_path": "/data/reference.png"}],
  "target": {"resolution": "540p", "aspect_ratio": "16:9", "fps": 12.5, "duration_seconds": 10},
  "seed": 42, "num_inference_steps": 16, "guidance_scale": 1
}'
```

## Performance

**Summary** (2027-01-01, cookbook method below, the second request after loading; 16 steps; Cache-DiT S5 is
`magi2_base_16step`; 720p runs FP8 experts):

| Workload | trn2.48xlarge | 8 x H200 (cookbook) | Trn2 / H200 |
| --- | --- | --- | --- |
| 540p BF16 | **40.13 s** (2.416 s a step) | 34.12 s (BF16) | 85% |
| 540p FP8 experts | **38.36 s** (2.308 s a step) | 34.12 s (BF16) | 89% |
| 540p FP8 + Cache-DiT S5 | **28.24 s** | 18.43 s (FP8 + W8-S5) | 65% |
| 540p BF16 + Cache-DiT S5 | **29.45 s** | | |
| 720p FP8 experts, dense | **322.37 s** (19.97 s a step) | 269.03 s (BF16) | 83% |
| 720p FP8 + Cache-DiT S5 | **233.85 s** | 178.96 s (FP8 + W8-S5) | 77% |
| 720p FP8 + Sol | **217.90 s** | | |
| 720p FP8 + Sol + Cache-DiT S5 | **167.14 s** | 115.54 s (FP8 + Sol + W8-S5) | 69% |

At 720p a step climbs from ~18 s to 21-22 s within the first 100-200 s under load: the devices hit their power limit
(sysfs `power/utilization` averages 100-114% then drops to ~89%), so the 720p numbers are power-bound, not kernel-bound
(the attention kernel alone, under the same load for 5 minutes, holds its speed). Sol against dense 720p: SSIM 0.917.

The sections below are earlier measurements (before the blocked attention at 540p and the paired key tiles).

The [SGLang cookbook](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2)'s 540p workload: the prompt above,
896 x 512, 12.5 fps, 125 frames (10 s), 16 steps, seed 42, Cache-DiT off; a request after loading.

| Platform | Precision | Time | DiT step |
| --- | --- | --- | --- |
| 8 x H200 (cookbook) | BF16 | 34.12 s | |
| trn2.48xlarge (this plugin) | BF16 | **42.51 s** (the MAGI-2 stage on the server; 43.0 s at the client) | 2.53 s |

That is 80% of 8 x H200's speed. Of the 42.5 s, the denoise loop is 40.6 s, the video decode 1.7 s and the audio
decode 0.2 s. Two identical requests give byte-identical MP4s. With the first frame above, the same request takes
43.84 s (encoding the frame: 2.1 s). With FP8 experts the workload takes 42.43 s (2.53 s a step); on a warmed-up FP8
server, 43.1-43.4 s at the client for any prompt that fits the graphs (a ~300-word prompt included), with no compile.

Measured as the cookbook measures GPUs (its "GPU measurement method and warmup"): the slowest rank's time from the
pipeline's entry through the audio and video decodes (no loading, HTTP or MP4 encoding), on a request that follows
another. With the current video decode (each rank's block through shared memory), the FP8 540p request takes
**42.08 s** (video decode 1.25 s, was 1.7 s; the audio decode overlaps the frame assembly). BF16 (text encoder on
the host): **43.33 s**. FP8 against BF16 on Trn2 (the cookbook's quality method): PSNR 18.68 dB, LPIPS 0.287, PCM
cosine 0.976.

**720p.** The cookbook's 720p text-to-audio-video workload: 1280 x 720, 25 fps, 250 frames (10 s), 16 steps, seed 42,
227328 rows; it runs with FP8 experts (BF16 does not fit: device 0 holds 74.5 GB of its 96 GB with FP8, and BF16 adds
5.4 GB on each of its 4 ranks).

| Platform | Precision | Time |
| --- | --- | --- |
| 8 x H200 (cookbook) | BF16 | 269.03 s |
| 8 x H200 (cookbook) | FP8 + Cache-DiT S5 (`W8-S5`) | 178.96 s |
| 8 x H200 (cookbook) | FP8 + Sol sparse attention (4 dense steps) + Cache-DiT S5 | 115.54 s |
| trn2.48xlarge (this plugin) | FP8 experts, dense attention | **315.58 s** (19.28 s a step) |
| trn2.48xlarge (this plugin) | FP8 experts + Cache-DiT S5 | **255.57 s** (15.40 s a step; a power-capped box, where dense is 349.24 s) |

The cookbook's FP8 rows run with Cache-DiT S5, so like for like: without a cache Trn2 is 85% of 8 x H200 BF16
(269.03 s); with S5 it is 70% of 8 x H200 FP8 + W8-S5 (178.96 s) on the power-capped box, about 77% scaled to the box
that ran dense in 315.58 s. Cache-DiT S5 against dense on Trn2: PSNR 40.69 dB, LPIPS 0.0128, PCM cosine 0.9855. Of a step, the
attention is about 13 s (328 ms a layer): at 720p it dominates, which is what a sparse attention would cut. The
cookbook's 720p prompt is not published; this one is its waterfall prompt. With a first frame (the dense run's own
first frame) 720p FP8 takes 380.77 s (23.57 s a step) against 8 x H200 BF16's 269.25 s, measured beside a CPU-bound
host job and on a power-capped box, so an upper bound.

| FP8 experts | Time | of which |
| --- | --- | --- |
| text only, Cache-DiT on (`enable_cache_dit`) | **31.29 s** (31.9-32.0 s at the client) | 1.36x; PSNR 35.06 dB against Cache-DiT off |
| text only, Cache-DiT on, current decode (cookbook method) | **30.72 s** (1.787 s a step; dense 41.94 s on the same box) | 60% of 8 x H200 FP8 + W8-S5 (18.43 s); against Cache-DiT off PSNR 36.37 dB, LPIPS 0.024, PCM 0.990 |
| one reference image | 47.75 s | text encoding 1.06 s, reference encoding 0.69 s, denoise 44.11 s (2.753 s a step over 62464 rows) |

Cache-DiT is SGLang's per-request `enable_cache_dit` with the `magi2_base_16step` preset: steps 8, 10, 11, 13 and 14
reuse the middle layers (the first and last 2 layers always run) through a second-order TaylorSeer estimate. With the
encoders on the host, the reference request took 63.3 s (text encoding 14.2 s, reference encoding 3.1 s).

The DiT's error against MAGI-2's released inference code run in FP32 on the CPU is that of the released code's own
BF16 run, on a 1024-row sequence (441 valid rows of text, video and audio):

| Layers | Neuron, video / audio (relative error) | released code in BF16, video / audio |
| --- | --- | --- |
| first 4 | 2.6e-3 / 3.1e-3 | 2.3e-3 / 2.9e-3 |
| all 40 | 0.164 / 0.044 | 0.148 / 0.042 |

(BF16 rounding grows with depth in both.)

## What is refused

- a request of more rows than fit (above): with BF16 experts, any reference at 540p;
- more than one chunk (`magi2_chunk_count`) or one output per prompt;
- `quality="exact"` (the TP8 BF16 path is not bit-identical to the reference);
- on a warmed-up server, a request needing a graph the warmup did not build: another resolution, a prompt past the
  budget above, references;
- a launch other than 64 ranks at `--tp-size 8 --ulysses-degree 8`, CFG parallel, DP or ring attention.

## Limitations

- FP8 is weight-only (FP8 rows on the PE's double-row mode measured 1.5% faster at 1.5x the error: the expert kernel
  is bound by its gathers and scatter-adds).
- 720p runs with FP8 experts only (BF16 does not fit, above). Its blocked attention takes at most 32768 query rows a
  core a launch (longer launches gave wrong rows, from about 48k rows a core), so 720p takes 4 launches a layer.
- Validated at 540p (896 x 512, 12.5 fps) and 720p (1280 x 720, 25 fps). Other resolutions need `MAGI2_WARMUP=` and compile on their first request; the
  video decode takes any latent size (one the 8 x 8 grid does not divide is padded and the padding zeroed before every
  halo exchange: 832 x 464 decodes within one 8-bit level of the host decode).
- A server holds the graphs of one resolution: a request at a second resolution loads a second set beside the first,
  and the device runs out of memory (`Failed to allocate resource`). Restart the server to change resolution.
- The warmup covers text-to-audio-video only; the graphs for references (one image count and size per graph) are
  built on demand.

<details><summary>中文</summary>

# MAGI-2 on Neuron

本插件让 SGLang Diffusion 在 trn2.48xlarge 上以 BF16 权重服务 MAGI-2 Base（`sand-ai/MAGI-2`）音视频生成（torch-neuronx）：文本输入，可选首帧。MAGI-2 是 482B MoE 扩散 Transformer：40 层、hidden 6144、4 路 mHC、64Q/8KV 带 sink 的注意力，第 2–37 层是 16 头 × 256 专家（top-8）的 MoE；一条 16 步 Euler 轨迹同时生成视频和 44.1 kHz 立体声，无 CFG。

模型在 64 个逻辑 NeuronCore（LNC=2）上跑 TP8 × Ulysses SP8。流水线在 `sglang_neuron/diffusion/magi2_pipeline.py`，模型在 `sglang_neuron/diffusion/models/magi2/`，NKI kernel 在 `sglang_neuron/diffusion/kernels/magi2*.py`。

## 模型

一个 SGLang stage（`NeuronMagi2Stage`）在所有 rank 上同步跑完整个请求：

- 首帧和参考输入在设备上编码：图片 / 视频用 Wan2.2 VAE encoder，音频用 EAR VAE encoder，做法同 SGLang 的 `Magi2BaseReferenceStage`（`encoders.py`）；
- Qwen3.5-27B 文本编码：FP8 专家时在设备上（BF16 专家时在 rank 0 的 host 上：它每 rank 约 0.84 GB，会挤掉解码器的图），沿用 DiT 的通信组做 TP8 × PP8（`text_encoder.py`；vision tower 和 embedding 留在 rank 0 的 host），同 prompt 有缓存；
- 去噪循环：按层类型和序列长度各编一张图，行（视频、音频、参考、文本）切到 64 个 rank 上（540p 每 rank 912 行），首帧和参考是干净行；
- TurboVAE 视频解码在同样 64 个 rank 上按 8×8 空间网格切分（每个 3×3 卷积前交换 1 像素 halo），与 host 解码结果在设备浮点舍入范围内一致；
- 每个 rank 把解码出的块拷到 host，经共享内存交给 rank 0 拼帧（不在设备上 gather 整段视频）；
- EAR 音频 VAE 在 rank 16 上解码（那里没有 encoder，也不在 device 0 上），与 rank 0 拼帧重叠（转置卷积改写为 polyphase 卷积）。

DiT 是 BF16 + FP32 累加，热点全是 NKI kernel：

- attention 用 blocked kernel（带 sink）+ SP 组内 Ulysses all-to-all（`magi2_blocked_attention`）：key/value head 按 SBUF 放得下的最少块数驻留（540p 2 块、720p 8 块），query 行在 rolled loop 中流过每一块，用每行常数 offset 代替 running max，两个 key tile 共用一次减法和一次 exp；有效 key 数是运行时输入，不同长度的 prompt 共用一套图。对 FP32 的误差是 nkilib flash attention 的四分之一（540p 一层 8.1e-4 vs 3.7e-3），也更快（540p 每层 18.6 vs 22.4 ms）；`MAGI2_NKILIB_ATTENTION_ROWS=<行数>` 可让该行数以下回到 nkilib；
- Sol 稀疏 attention（`MAGI2_SOL=1`，720p）：沿用 SGLang 的 MAGI-2 Sol 规则（512 行 query block、128 key tile、tau 1.0、前 4 步 dense、有效行数 ≥65536 才启用）；选中的 tile 由 DGE 每次两段 32 tile gather 进 SBUF，未选中的用粗粒度均值项；query block 按 tile 数排序，使一对核的循环次数相等（`magi2_sol_attention`）；
- QKV+gate、输出投影、MoE 输入/输出投影用 FGCC（TP all-gather / reduce-scatter 与 matmul 融合）；
- router 单 kernel：sigmoid，用 max8 严格取 top-8（并列按专家序号，同 `torch.topk`），只算本 rank 的四分之一专家；
- routed experts 按专家主序：每个专家权重经硬件 DGE 只加载一次并驻留 SBUF，token block 流过，每个 block 的 scatter-add 和下一个 block 的 gather 与本 block 的 matmul 重叠；
- MoE token 交换每个方向一次 all-to-all；
- mHC pre（RMS norm、投影、模态混合、加权求和）和 mHC post 各一遍完成。

## 部署与服务

需要带 MAGI-2 Base 的 SGLang：[sgl-project/sglang#62561](https://github.com/sgl-project/sglang/pull/62561)，在 `0cf5f4c3` 验证（checkout 方法见上文 Setup）。checkpoint 需要 `base`、`text_encoder`、`turbo_vae`、`ear_vae`、`vae` 五个目录（`vae` 是首帧用的 Wan2.2 encoder）。

`--warmup-mode off`：SGLang 自带的 warmup 请求是另一种分辨率（832×464），改由模型自己 warmup。

**Warmup**：server 接请求前，按 `MAGI2_WARMUP`（默认 `540p`：896×512、125 帧、12.5 fps）里的每种形状、开着 Cache-DiT 跑一个文生音视频请求，把这种形状的所有图（文本编码、DiT 全层和 Cache-DiT、视频和音频解码）都编译并加载好，然后冻结：之后需要 warmup 没建过的图的请求会被拒绝并给出图名，不会在服务中途编译几分钟。图存在 NEFF cache：首次启动编译 17.5 分钟，之后启动直接加载 6.3 分钟（权重 1.4 分钟 + warmup 4.9 分钟）。

warmup 出的图覆盖所有放得下的文本 prompt：文本编码最多 1024 token，DiT 的 540p bucket（58368 行，其中视频 + 音频 57775 行）里文本最多约 590 行（文本的 padding key 由运行时输入屏蔽）。`MAGI2_WARMUP=`（空）关闭 warmup 和冻结，所有图在首个需要的请求时编译；带参考输入的请求目前就这样跑（见下）。首帧通过请求的 `input_reference` 传（server 上的路径或 URL）。

FP8 专家：路由专家占每 rank 18 GiB 权重中的 13.5 GiB。离线转换一次（`python -m sglang_neuron.diffusion.models.magi2.convert_fp8 <MAGI-2> <MAGI-2-FP8>`，7 分钟，写 464 GB）：`base/` 里每个 MoE 层的 `W_gate_up` / `W_down` 为 e4m3（≤240，即 Trn2 的 e4m3）加逐输出通道 fp32 scale，其余文件链接到原目录；`--model-path` 指向 FP8 目录即可，加载时不做转换。每 rank tensors 18.26 → 12.84 GB。weight-only：FP8 权重直接乘 BF16 行，步时与 BF16 相同。

参考输入（`reference_groups`，SGLang MAGI-2 Base 的字段：图片、可带音轨的视频、独立音频）在设备上编码，作为干净行加入序列。请求的总行数（视频、音频、文本、参考）不超过上限才运行：BF16 专家 58368（540p 无参考），FP8 62464（540p 加一张不超过 100 万像素的参考图）。warmup 只建文生音视频的图，warmup 过的 server 拒绝参考输入，要用 `MAGI2_WARMUP=` 启动。

## 性能

**汇总**（2027-01-01，cookbook 口径见下，加载后第二个请求；16 步；Cache-DiT S5 即 `magi2_base_16step`；720p 用 FP8 专家）：

| 负载 | trn2.48xlarge | 8×H200（cookbook） | Trn2 / H200 |
| --- | --- | --- | --- |
| 540p BF16 | **40.13 s**（每步 2.416 s） | 34.12 s（BF16） | 85% |
| 540p FP8 专家 | **38.36 s**（每步 2.308 s） | 34.12 s（BF16） | 89% |
| 540p FP8 + Cache-DiT S5 | **28.24 s** | 18.43 s（FP8 + W8-S5） | 65% |
| 540p BF16 + Cache-DiT S5 | **29.45 s** | | |
| 720p FP8 专家，dense | **322.37 s**（每步 19.97 s） | 269.03 s（BF16） | 83% |
| 720p FP8 + Cache-DiT S5 | **233.85 s** | 178.96 s（FP8 + W8-S5） | 77% |
| 720p FP8 + Sol | **217.90 s** | | |
| 720p FP8 + Sol + Cache-DiT S5 | **167.14 s** | 115.54 s（FP8 + Sol + W8-S5） | 69% |

720p 满载 100–200 s 内每步从约 18 s 涨到 21–22 s：设备触到功耗上限（sysfs `power/utilization` 平均 100–114% 后降到约 89%），所以 720p 的数字受功耗限制而非 kernel（attention kernel 单独在同样负载下跑 5 分钟不掉速）。Sol 对 720p dense：SSIM 0.917。

下面各节是更早的测量（540p 改用 blocked attention、key tile 配对之前）。

SGLang cookbook 的 540p 负载（上面的 prompt，896×512，12.5 fps，125 帧 / 10 秒，16 步，seed 42，Cache-DiT 关，加载后的请求）：

- 8×H200 BF16：34.12 s；
- trn2.48xlarge 本插件 BF16：**42.51 s**（server 上 MAGI-2 stage 的时间；客户端 43.0 s），每步 2.53 s，即 8×H200 的 80%。其中去噪 40.6 s、视频解码 1.7 s、音频解码 0.2 s。
- 两个相同请求输出的 MP4 逐字节相同。
- 带首帧的同一请求 43.84 s（首帧编码 2.1 s）。
- FP8 专家：42.43 s（每步 2.53 s）；warmup 过的 FP8 server 上，任何放得下的 prompt（包括约 300 词的长 prompt）客户端 43.1–43.4 s，不编译。
- FP8 + Cache-DiT（请求的 `enable_cache_dit`，`magi2_base_16step` preset：第 8、10、11、13、14 步中间层复用二阶 TaylorSeer 估计，首尾各 2 层每步都跑）：**31.29 s**（客户端 31.9–32.0 s），1.36×，与关 Cache-DiT 的 PSNR 35.06 dB。当前视频解码、cookbook 口径下 **30.72 s**（每步 1.787 s；同机 dense 41.94 s），是 8×H200 FP8 + W8-S5（18.43 s）的 60%；对关 Cache-DiT：PSNR 36.37 dB、LPIPS 0.024、PCM 0.990。
- FP8 + 一张参考图：47.75 s（文本编码 1.06 s、参考编码 0.69 s、去噪 44.11 s，62464 行每步 2.753 s）；encoder 在 host 上时是 63.3 s（文本编码 14.2 s、参考编码 3.1 s）。

测量口径与 cookbook 的 GPU 测量方法一致：最慢 rank 从 pipeline 入口到音频、视频解码完成的时间（不含加载、HTTP、MP4 编码），取前一个请求之后的请求。当前视频解码（每 rank 的块经共享内存交给 rank 0）下，FP8 540p 请求 **42.08 s**（视频解码 1.25 s，原 1.7 s；音频解码与拼帧重叠）。BF16（text encoder 在 host）：**43.33 s**。Trn2 上 FP8 对 BF16（cookbook 的画质口径）：PSNR 18.68 dB、LPIPS 0.287、PCM cosine 0.976。

**720p**：cookbook 的 720p 文生音视频负载（1280×720，25 fps，250 帧 / 10 秒，16 步，seed 42，227328 行），FP8 专家（BF16 放不下：FP8 时 device 0 已用 96 GB 中的 74.5 GB，BF16 每个 rank 再多 5.4 GB，一个 device 4 个 rank）。

| 平台 | 精度 | 时间 |
| --- | --- | --- |
| 8×H200（cookbook） | BF16 | 269.03 s |
| 8×H200（cookbook） | FP8 + Cache-DiT S5（`W8-S5`） | 178.96 s |
| 8×H200（cookbook） | FP8 + Sol 稀疏 attention（前 4 步 dense）+ Cache-DiT S5 | 115.54 s |
| trn2.48xlarge（本插件） | FP8 专家，dense attention | **315.58 s**（每步 19.28 s） |
| trn2.48xlarge（本插件） | FP8 专家 + Cache-DiT S5 | **255.57 s**（每步 15.40 s；功耗受限的机器，同机 dense 349.24 s） |

cookbook 的 FP8 行都开了 Cache-DiT S5，对等比较：不开缓存时 Trn2 是 8×H200 BF16（269.03 s）的 85%；都开 S5 时是 8×H200 FP8 + W8-S5（178.96 s）的 70%（功耗受限机器），换算到跑出 dense 315.58 s 的机器约 77%。Trn2 上 Cache-DiT S5 对 dense：PSNR 40.69 dB，LPIPS 0.0128，PCM cosine 0.9855。每步中 attention 约 13 s（每层 328 ms），720p 下占主导，稀疏 attention 正是要砍这一块。cookbook 的 720p prompt 未公开，这里用其瀑布 prompt。带首帧（dense 结果自己的首帧）时 720p FP8 为 380.77 s（每步 23.57 s），8×H200 BF16 为 269.25 s；测量时同机有 CPU 满载的 host 任务且机器受功耗墙限制，属于上界。

精度：以 MAGI-2 官方推理代码在 CPU 上的 FP32 结果为基准（1024 行序列，其中 441 行有效），Neuron 的误差与官方代码自己的 BF16 误差相当：

| 层数 | Neuron 视频 / 音频相对误差 | 官方代码 BF16 视频 / 音频 |
| --- | --- | --- |
| 前 4 层 | 2.6e-3 / 3.1e-3 | 2.3e-3 / 2.9e-3 |
| 全部 40 层 | 0.164 / 0.044 | 0.148 / 0.042 |

两者的 BF16 舍入误差都随层数增长。

## 拒绝项与限制

拒绝：

- 行数超过上限的请求（见上）：BF16 专家下 540p 任何参考输入；
- 多 chunk（`magi2_chunk_count`）/ 每个 prompt 多个输出；
- `quality="exact"`（TP8 BF16 与参考不逐位一致）；
- warmup 过的 server 上需要未建图的请求：其他分辨率、超出上述预算的 prompt、参考输入；
- 除 64 rank + `--tp-size 8 --ulysses-degree 8` 之外的启动方式、CFG 并行、DP、ring attention。

限制：

- FP8 为 weight-only（double-row 的 FP8 行实测只快 1.5%、误差 1.5 倍：expert kernel 受 gather / scatter-add 限制）。
- 720p 只支持 FP8 专家（BF16 放不下，见性能一节）。blocked attention 每次 launch 每核最多 32768 行 query（更长的 launch 约 4.8 万行/核起结果错误），720p 每层 4 次 launch。
- 在 540p（896×512，12.5 fps）和 720p（1280×720，25 fps）验证。其他分辨率要用 `MAGI2_WARMUP=`，在首个请求时编译自己的图；视频解码支持任意 latent 尺寸（8×8 网格除不尽时补边，并在每次 halo 交换前清零，832×464 与 host 解码差不超过 1 个 8-bit 级）。
- 一个 server 只能容纳一种分辨率的图：第二种分辨率会在设备上再加载一套图导致显存不足（`Failed to allocate resource`），换分辨率需重启 server。
- warmup 只覆盖文生音视频；参考输入的图（每张图对应一种图片数量和尺寸）按需编译。

</details>
