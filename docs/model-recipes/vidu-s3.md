# Vidu S3 on Neuron (SGLang Diffusion)

With this plugin, SGLang Diffusion serves the two Mini variants of `GensPI/Vidu-S3` on a trn2.48xlarge, in BF16, on
torch-neuronx eager:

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
- **T5Gemma** is folded over the TP group, so N divides its 8 KV heads.
- **RoPE** is a torch implementation of SGLang's Triton kernels (`torch_ops.py`,
  `tests/vidu_s3/rope_vs_triton_interpreter.py`).
- **The refiner's per-frame noise** is drawn on the host from the same seeded generator, and the Avatar audio encoders run
  on the host.

- **Sequence parallelism** is SGLang's own (`all_to_all_single` over the Ulysses group); the plugin only drops the
  refiner's NCCL-only check. TP2 x Ulysses2 on the host matches the one-rank run at 27.4 dB, the BF16 floor below.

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
  --variant editing-mini --num-gpus 8 --tp-size 8 \
  --video source.mp4 --reference subject.webp --reference background.png \
  --prompt-file prompt.txt --width 512 --height 288 --num-frames 25 --output edited.mp4

# Avatar: the portrait and the driving audio
/work/venv-vidu/bin/python tools/vidu_s3/generate.py --model-path /work/models/Vidu-S3 \
  --variant avatar-mini --num-gpus 8 --tp-size 8 \
  --image portrait.png --audio speech.wav --prompt-file prompt.json --num-frames 25 --output avatar.mp4
```

`--repeat 2` runs the request twice: the first compiles every eager op into the NEFF cache. The script exits non-zero
when a request writes no video.

## Accuracy and speed

Against SGLang's CPU run of the same request (BF16 dequantized DiTs, one rank), on 8 NeuronCores (TP8), 25 frames:

| Variant | Size | PSNR vs CPU | First request | Second request |
|---|---|---|---|---|
| editing-mini | 512 x 288 | 27.5 dB | 57.1 s | 8.1 s |
| avatar-mini | 768 x 1376 (the portrait's) | 32.3 dB | 168.4 s | 13.6 s |

Two Neuron runs of a request are bit-identical. Editing at TP4 and TP8 differ by 27.9 dB, about as much as either differs
from the CPU: the two-step chunked denoise carries BF16 rounding from chunk to chunk.

The ops run eagerly, one NEFF per op; static chunk graphs and a layout over 32 NeuronCores (the counterpart of SGLang's
four-GPU default) are future work.
