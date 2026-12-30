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

- the first frame, encoded on rank 0's host by the Wan2.2 VAE encoder as SGLang's `Magi2BaseReferenceStage` does;
- the Qwen3.5 text encoder on the host (an encoded prompt is cached, so a repeated prompt skips it);
- the denoise loop: one compiled graph per layer kind and sequence length. The rows (video, audio, references, text)
  are split over the 64 ranks, 912 a rank at 540p; the first frame and the references are clean rows;
- the TurboVAE video decode, spatially sharded over the same 64 ranks (an 8 x 8 grid of blocks, a one-pixel halo
  exchanged before every 3 x 3 convolution); it gives the same pixels as the host decode, up to the device's float
  rounding;
- the EAR audio VAE decode on rank 0's cores, its transposed convolutions run as polyphase convolutions.

The DiT is BF16 with FP32 accumulation, and its hot spots are NKI kernels:

| Part | Implementation |
| --- | --- |
| attention | nkilib flash attention with the sinks, Ulysses all-to-all over the SP group; the number of valid keys is a runtime input (nkilib's `prior_used_len` on the last 1024 keys), so prompts of any length share the graphs |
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

## Serving

```bash
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_RT_MAP_HBM=1
sglang serve --model-path /work/models/MAGI-2 --num-gpus 64 --tp-size 8 --ulysses-degree 8 \
  --warmup-mode off --host 127.0.0.1 --port 30000
```

The DiT builds its own TP8 x SP8 groups (any other `--tp-size` / `--ulysses-degree` is refused). `--warmup-mode off`:
SGLang's server warmup request is another resolution (832 x 464), and a server holds the graphs of one resolution
(below). With `--warmup-mode off`, the server compiles nothing at load: the first request compiles every graph into
the NEFF cache, and later servers read it.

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

## Performance

The [SGLang cookbook](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2)'s 540p workload: the prompt above,
896 x 512, 12.5 fps, 125 frames (10 s), 16 steps, seed 42, Cache-DiT off; the second identical request after loading.

| Platform | Precision | Time | DiT step |
| --- | --- | --- | --- |
| 8 x H200 (cookbook) | BF16 | 34.12 s | |
| trn2.48xlarge (this plugin) | BF16 | **42.51 s** (the MAGI-2 stage on the server; 43.0 s at the client) | 2.53 s |

That is 80% of 8 x H200's speed. Of the 42.5 s, the denoise loop is 40.6 s, the video decode 1.7 s and the audio
decode 0.2 s. Two identical requests give byte-identical MP4s. With the first frame above, the same request takes
43.84 s (encoding the frame: 2.1 s).

The DiT's error against MAGI-2's released inference code run in FP32 on the CPU is that of the released code's own
BF16 run, on a 1024-row sequence (441 valid rows of text, video and audio):

| Layers | Neuron, video / audio (relative error) | released code in BF16, video / audio |
| --- | --- | --- |
| first 4 | 2.6e-3 / 3.1e-3 | 2.3e-3 / 2.9e-3 |
| all 40 | 0.164 / 0.044 | 0.148 / 0.042 |

(BF16 rounding grows with depth in both.)

## What is refused

- references (`reference_groups`): the model encodes them (`NeuronMagi2Model`), but at 540p one reference image
  already takes rank 0 past its HBM;
- more than one chunk (`magi2_chunk_count`) or one output per prompt;
- `quality="exact"` (the TP8 BF16 path is not bit-identical to the reference) and `enable_cache_dit`;
- a launch other than 64 ranks at `--tp-size 8 --ulysses-degree 8`, CFG parallel, DP or ring attention.

## Limitations

- BF16 only; no FP8 and no Cache-DiT yet.
- Validated at 540p (896 x 512, 12.5 fps). Other resolutions compile their own graphs on their first request; the
  video decode takes any latent size (one the 8 x 8 grid does not divide is padded and the padding zeroed before every
  halo exchange: 832 x 464 decodes within one 8-bit level of the host decode).
- A server holds the graphs of one resolution: a request at a second resolution loads a second set beside the first,
  and the device runs out of memory (`Failed to allocate resource`). Restart the server to change resolution.
- The text encoder and the first-frame encoder run on rank 0's host: a new prompt costs about 8 s of Qwen3.5 (a
  repeated prompt is cached).

<details><summary>中文</summary>

# MAGI-2 on Neuron

本插件让 SGLang Diffusion 在 trn2.48xlarge 上以 BF16 权重服务 MAGI-2 Base（`sand-ai/MAGI-2`）音视频生成（torch-neuronx）：文本输入，可选首帧。MAGI-2 是 482B MoE 扩散 Transformer：40 层、hidden 6144、4 路 mHC、64Q/8KV 带 sink 的注意力，第 2–37 层是 16 头 × 256 专家（top-8）的 MoE；一条 16 步 Euler 轨迹同时生成视频和 44.1 kHz 立体声，无 CFG。

模型在 64 个逻辑 NeuronCore（LNC=2）上跑 TP8 × Ulysses SP8。流水线在 `sglang_neuron/diffusion/magi2_pipeline.py`，模型在 `sglang_neuron/diffusion/models/magi2/`，NKI kernel 在 `sglang_neuron/diffusion/kernels/magi2*.py`。

## 模型

一个 SGLang stage（`NeuronMagi2Stage`）在所有 rank 上同步跑完整个请求：

- 首帧在 rank 0 的 host 上用 Wan2.2 VAE encoder 编码，做法同 SGLang 的 `Magi2BaseReferenceStage`；
- host 上的 Qwen3.5 文本编码（同 prompt 有缓存）；
- 去噪循环：按层类型和序列长度各编一张图，行（视频、音频、参考、文本）切到 64 个 rank 上（540p 每 rank 912 行），首帧和参考是干净行；
- TurboVAE 视频解码在同样 64 个 rank 上按 8×8 空间网格切分（每个 3×3 卷积前交换 1 像素 halo），与 host 解码结果在设备浮点舍入范围内一致；
- EAR 音频 VAE 在 rank 0 上解码（转置卷积改写为 polyphase 卷积）。

DiT 是 BF16 + FP32 累加，热点全是 NKI kernel：

- attention 用 nkilib flash attention（带 sink）+ SP 组内 Ulysses all-to-all；有效 key 数是运行时输入（最后 1024 个 key 走 nkilib 的 `prior_used_len`），不同长度的 prompt 共用一套图；
- QKV+gate、输出投影、MoE 输入/输出投影用 FGCC（TP all-gather / reduce-scatter 与 matmul 融合）；
- router 单 kernel：sigmoid，用 max8 严格取 top-8（并列按专家序号，同 `torch.topk`），只算本 rank 的四分之一专家；
- routed experts 按专家主序：每个专家权重经硬件 DGE 只加载一次并驻留 SBUF，token block 流过，每个 block 的 scatter-add 和下一个 block 的 gather 与本 block 的 matmul 重叠；
- MoE token 交换每个方向一次 all-to-all；
- mHC pre（RMS norm、投影、模态混合、加权求和）和 mHC post 各一遍完成。

## 部署与服务

需要带 MAGI-2 Base 的 SGLang：[sgl-project/sglang#62561](https://github.com/sgl-project/sglang/pull/62561)，在 `0cf5f4c3` 验证（checkout 方法见上文 Setup）。checkpoint 需要 `base`、`text_encoder`、`turbo_vae`、`ear_vae`、`vae` 五个目录（`vae` 是首帧用的 Wan2.2 encoder）。

使用 `--warmup-mode off` 时，server 加载阶段不编译任何图：第一个请求把所有图编译进 NEFF cache，之后启动的 server 直接读取。首帧通过请求的 `input_reference` 传（server 上的路径或 URL）。

## 性能

SGLang cookbook 的 540p 负载（上面的 prompt，896×512，12.5 fps，125 帧 / 10 秒，16 步，seed 42，Cache-DiT 关，加载后第二个相同请求）：

- 8×H200 BF16：34.12 s；
- trn2.48xlarge 本插件 BF16：**42.51 s**（server 上 MAGI-2 stage 的时间；客户端 43.0 s），每步 2.53 s，即 8×H200 的 80%。其中去噪 40.6 s、视频解码 1.7 s、音频解码 0.2 s。
- 两个相同请求输出的 MP4 逐字节相同。
- 带首帧的同一请求 43.84 s（首帧编码 2.1 s）。

精度：以 MAGI-2 官方推理代码在 CPU 上的 FP32 结果为基准（1024 行序列，其中 441 行有效），Neuron 的误差与官方代码自己的 BF16 误差相当：

| 层数 | Neuron 视频 / 音频相对误差 | 官方代码 BF16 视频 / 音频 |
| --- | --- | --- |
| 前 4 层 | 2.6e-3 / 3.1e-3 | 2.3e-3 / 2.9e-3 |
| 全部 40 层 | 0.164 / 0.044 | 0.148 / 0.042 |

两者的 BF16 舍入误差都随层数增长。

## 拒绝项与限制

拒绝：

- 参考输入（`reference_groups`）：模型代码已支持编码，但 540p 下加一张参考图 rank 0 的 HBM 就不够；
- 多 chunk（`magi2_chunk_count`）/ 每个 prompt 多个输出；
- `quality="exact"`（TP8 BF16 与参考不逐位一致）和 `enable_cache_dit`；
- 除 64 rank + `--tp-size 8 --ulysses-degree 8` 之外的启动方式、CFG 并行、DP、ring attention。

限制：

- 只有 BF16，暂无 FP8 和 Cache-DiT。
- 在 540p（896×512，12.5 fps）验证。其他分辨率在首个请求时编译自己的图；视频解码支持任意 latent 尺寸（8×8 网格除不尽时补边，并在每次 halo 交换前清零，832×464 与 host 解码差不超过 1 个 8-bit 级）。
- 一个 server 只能容纳一种分辨率的图：第二种分辨率会在设备上再加载一套图导致显存不足（`Failed to allocate resource`），换分辨率需重启 server。
- 文本编码和首帧编码在 rank 0 的 host 上：新 prompt 约多 8 s 的 Qwen3.5（重复 prompt 走缓存）。

</details>
