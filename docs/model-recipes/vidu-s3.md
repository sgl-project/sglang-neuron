# Vidu S3 on Neuron (SGLang Diffusion)

With this plugin, SGLang Diffusion serves the two Mini variants of `GensPI/Vidu-S3` on a trn2.48xlarge, in BF16, on
torch-neuronx, 32 NeuronCores (TP8 x Ulysses4, the counterpart of SGLang's four-GPU default) per request:

- **editing-mini**: a source video, reference images and a prompt to an edited video (2 denoising steps);
- **avatar-mini**: a portrait, a driving audio track and a prompt to a talking video (3 denoising steps).

The model is SGLang's own Vidu S3 implementation (sgl-project/sglang#55987): its `ViduS3Pipeline`, stages, Mini
backbone, refiner and video VAE. The plugin registers that pipeline with a Neuron config
(`sglang_neuron/diffusion/models/vidu_s3/pipeline.py`) and patches the CUDA-only parts at import
(`patches.py`). The Pro (MoE) variants are not ported.

## The model

Generation is chunked and autoregressive: the backbone prefills the references and the caption, then denoises one chunk
at a time over a sink + rolling K/V history (Editing: 1 latent frame per chunk; Avatar: 3). Each finished chunk goes
through the refiner, a single-step 2x latent upscaler, and the LightVAE decoder. T5Gemma-9B encodes the prompt, the
Wan2.2 VAE encoder the source video and the references; Avatar adds wav2vec2 and the DAC audio VAE.

On Neuron the ranks form TP groups of `--tp-size T` (T in 1, 2, 4, 8), and `--num-gpus N` with `--ulysses-degree
N / T` runs SGLang's Ulysses sequence parallelism across them (`32 / T` heads must divide by the Ulysses degree):

- **Backbone and refiner** load in BF16: the checkpoint's INT8 projections are dequantized on the host at load (SGLang's
  INT8 GEMM is a CUDA kernel; `--component-precisions` bf16 does the same on GPU). The gated MLPs are split over TP as in
  SGLang; the plugin also splits the attention by head (`tp_attention.py`): each QKV projection keeps its heads' output
  rows and each output projection the matching input columns, followed by an all-reduce. Without it every rank holds the
  full attention of both DiTs and an 8-way Editing Mini does not fit 24 GB per NeuronCore.
- **Static graphs** (`graphs.py`): each backbone block's Editing and Avatar step and its condition prefill, and the
  refiner DiT, compile once per chunk shape into Neuron graphs (`torch.compile`, the plugin's `sglang_neuron` backend);
  the 24 backbone blocks share one graph per shape. Their attention is the plugin's NKI flash attention
  (`flash_attention.py`); left to SGLang's SDPA backend it lowers to an explicit score matrix, 72% of the refiner's
  device time. The convolution networks (the video VAE and the refiner's latent upscaler) stay eager: as neuronx-cc
  graphs they run about 2x slower (a one-frame VAE encode 107 vs 57 ms, the upscaler 25.7 vs 14.6 ms).
- **The video VAE** shards each encode and decode into one strip per rank, with a halo of neighboring latents (1 to
  encode, 4 to decode). SGLang shards it over every rank: over 32, a 512-pixel-wide encode strip is one latent column and
  its halo no longer covers the encoder (the 512 x 288 Editing example drops to 22.2 dB from the CPU run). The plugin
  shards the encoder over the Ulysses group, 4 ranks as on SGLang's four GPUs; the decoder stays on all 32.
- **Sequence parallelism** is SGLang's Ulysses exchange, as equal-split `all_to_all`s (`sequence_exchange.py`: the
  refiner's token counts do not divide over the group, and torch-neuronx cannot lower the uneven 5-D `all_to_all_v`).
  The Neuron runtime runs an `all_to_all` only over replica groups of consecutive ranks starting at a multiple of the
  group size, so the plugin reorders SGLang's ranks (`diffusion_mesh_rank_order.use_ulysses_blocks`): each Ulysses group
  is the 4 cores of one device and each TP group one core of 8 devices.
- **T5Gemma** is folded over the TP group, so T divides its 8 KV heads.
- **RoPE** is a torch implementation of SGLang's Triton kernels (`torch_ops.py`,
  `tests/vidu_s3/rope_vs_triton_interpreter.py`), its tables cached per chunk shape.
- **Host work**: the refiner's per-frame noise is drawn on the host from the same seeded generator, and the Avatar audio
  encoders run on the host; a request's audio features are uploaded to the device once rather than per chunk (each
  host-to-device copy waits for the device queue). The Editing source video is decoded once per host and resized by all
  ranks together (`shared_media.py`; SGLang decodes it on every rank, which at 32 workers takes 15.6 s for 720 frames).
- **Encode while decoding**: SGLang streams each decoded window to its MP4 encoder, which only takes CUDA frames; off
  CUDA it fails at the first window and every rank then decodes the video a second time. `host_video_encoder.py` brings
  each window to the host and converts it there, with the same x264 command and audio track, so the MP4 is done when
  the last window is.

## Setup

Vidu S3 needs an SGLang with #55987 (`fba287ba` or later), newer than the `43881a7` the other models are pinned to, so it
gets its own venv. Start the Neuron SDK 2.34 container and build the SGLang Diffusion venv as in the
[setup guide](../getting-started/setup-guide.md), on SGLang `fba287ba`:

```bash
git clone https://github.com/sgl-project/sglang /work/sglang
git -C /work/sglang checkout fba287ba36
# from this repository's checkout under /work
NEURON_RT_VISIBLE_CORES=0 scripts/setup_sglang_diffusion_env.sh /work/venv-vidu /work/sglang
/work/venv-vidu/bin/pip install triton==3.8.0 python-dateutil==2.9.0.post0
# the SDK 2.34 image's torchao-neuron starts the Neuron runtime when transformers imports torchao
pip uninstall -y torchao-neuron
export PYTHONPATH=/work/sglang/python
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export SGLANG_NEURON_DIFFUSION_PIPELINES=vidu_s3   # register only the Vidu S3 pipeline in this venv
export NEURON_PLATFORM_TARGET_OVERRIDE=trn2
```

Download the Mini partitions, the refiners, the decoders and the model index, and the shared encoders; T5Gemma is gated
(accept its license on the Hub first):

```bash
hf download GensPI/Vidu-S3 --local-dir /work/models/Vidu-S3 --include model_index.json \
  --include "editing-mini/*" --include "avatar-mini/*" --include "refiner/*" --include "lightvae/*" --include "audio_vae/*"
hf download google/t5gemma-9b-9b-prefixlm-it --local-dir /work/models/Vidu-S3/local/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir /work/models/Vidu-S3/local/video_vae
hf download facebook/wav2vec2-base-960h --local-dir /work/models/Vidu-S3/local/wav2vec
```

## Generating

`sglang generate` resolves the model's config before it loads the plugins, so it would take SGLang's GPU config.
`tools/vidu_s3/generate.py` loads the plugins first and runs `DiffGenerator`:

```bash
# Editing: the source video, one --reference per reference image, in the order the prompt numbers them
/work/venv-vidu/bin/python tools/vidu_s3/generate.py --model-path /work/models/Vidu-S3 \
  --variant editing-mini --num-gpus 32 --tp-size 8 --ulysses-degree 4 \
  --video source.mp4 --reference subject.webp --reference background.png \
  --prompt-file prompt.txt --width 512 --height 288 --num-frames 25 --output edited.mp4

# Avatar: the portrait and the driving audio
/work/venv-vidu/bin/python tools/vidu_s3/generate.py --model-path /work/models/Vidu-S3 \
  --variant avatar-mini --num-gpus 32 --tp-size 8 --ulysses-degree 4 \
  --image portrait.png --audio speech.wav --prompt-file prompt.json --num-frames 25 --output avatar.mp4
```

`--repeat 2` runs the request twice: the first compiles the graphs and every eager op into the NEFF cache. The script
exits non-zero when a request writes no video. `--master-port` separates two servers on one host (each on its own
`NEURON_RT_VISIBLE_CORES`).

## Accuracy and speed

On 32 NeuronCores (TP8 x Ulysses4, half a trn2.48xlarge) against SGLang's
[Vidu S3 cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/GensPI/Vidu-S3.mdx) on four
H200s (FlashAttention 3, warm HTTP latency at the default quality), on the cookbook's inputs (Editing: the example's
30 s source at 24 fps, 720 frames at 832 x 1248; Avatar: 10 s of audio, 241 frames at 768 x 1376). The Neuron numbers
are the second request of a `tools/vidu_s3/generate.py --repeat 2` run (offline, MP4 written), with the device to
itself:

| Variant | 4x H200 | 32 NeuronCores | Ratio |
|---|---|---|---|
| editing-mini, 30 s | 29.0 s | 71.8 s | 2.48x |
| avatar-mini, 10 s | 7.1 s | 19.0 s | 2.68x |

The stages of those requests:

| Stage | Editing | Avatar |
|---|---|---|
| Media (decode the source) | 3.5 s | 0.1 s |
| Visual encoding | 0.6 s | 0.0 s |
| Backbone (180 / 20 chunks) | 20.9 s | 4.2 s |
| Refine + decode + MP4 | 45.9 s | 14.6 s |

An Editing chunk is about 100 ms of backbone (two denoising steps), then 100 ms of refiner, 90 ms of VAE decode and
67 ms re-encoding its last frame as the next chunk's reference: the refiner, decode and encode of each chunk wait on the
previous one. The refiner runs at about a quarter of the NeuronCores' BF16 peak (it takes 3.1x longer on 8 cores);
its attention is 12.5 ms and its gated MLP 33.6 ms of the 83 ms graph. The first request compiles the graphs (or
loads them from the NEFF cache): 200 s for Editing and 253 s for Avatar with a warm cache.

Against SGLang's CPU run of the same request (BF16 dequantized DiTs, one rank), at 32 NeuronCores:

| Variant | Size, frames | PSNR vs CPU |
|---|---|---|
| editing-mini | 512 x 288, 25 | 28.3 dB |
| avatar-mini | 768 x 1376 (the portrait's), 25 | 32.8 dB |

The chunked denoise carries BF16 rounding from chunk to chunk: Editing at TP4 and TP8 on 4 and 8 NeuronCores differ by
27.9 dB, about as much as either differs from the CPU, and TP2 x Ulysses2 on the host is 27.4 dB from the one-rank run.
Two Neuron runs of a request are bit-identical.

<details><summary>中文</summary>

本插件让 SGLang Diffusion 在 trn2.48xlarge 上以 BF16 运行 `GensPI/Vidu-S3` 的两个 Mini 变体（editing-mini、avatar-mini），每个请求用 32 个 NeuronCore（TP8 × Ulysses4，对应 SGLang 默认的四卡）。模型代码是 SGLang 自己的 Vidu S3 实现（sgl-project/sglang#55987），插件只注册 Neuron 配置并在 import 时替换 CUDA 专用部分；Pro（MoE）未移植。

主要改动：
- backbone 和 refiner 在加载时把 INT8 投影反量化为 BF16，attention 按 head 做 TP 切分（`tp_attention.py`）；
- backbone 每个 block 的 step 和 refiner DiT 按 chunk 形状编成 Neuron 静态图，attention 用插件的 NKI flash attention；卷积网络（视频 VAE、refiner 的 latent upscaler）保持 eager，因为编成图后约慢 2 倍；
- Ulysses 交换改为等长 all_to_all（`sequence_exchange.py`），并重排 rank，使每个 Ulysses 组是同一 device 的 4 个核；
- 视频 VAE 的 encoder 只在 Ulysses 组（4 核）内切条，decoder 仍在 32 核上切条：上游按全部 rank 切条，32 路时 encode 的 halo 盖不住感受野，Editing 精度会从 28.3 dB 掉到 22.2 dB；
- 源视频每台机器只解码一次（`shared_media.py`），MP4 通过 host 边解码边编码（`host_video_encoder.py`）。

性能（第二次请求，独占设备）：Editing 30 s 源视频 71.8 s（4×H200 为 29.0 s，2.48×）；Avatar 10 s 音频 19.0 s（4×H200 为 7.1 s，2.68×）。精度（与 SGLang 单 rank CPU 运行对比）：Editing 28.3 dB、Avatar 32.8 dB；两次 Neuron 运行逐位相同。

</details>
