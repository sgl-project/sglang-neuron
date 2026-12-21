# Vidu S3 on Neuron (SGLang Diffusion)

With this plugin, SGLang Diffusion serves `GensPI/Vidu-S3` on a trn2.48xlarge (Neuron SDK 2.34.1, torch-neuronx), on 32
NeuronCores (TP8 x Ulysses4, the counterpart of SGLang's four-GPU default) per request, or on one device; the DiTs in
BF16, with FP8 NKI kernels where they measured faster (below):

- **editing-mini / editing-pro**: a source video, reference images and a prompt to an edited video (2 denoising steps);
- **avatar-mini / avatar-pro**: a portrait, a driving audio track and a prompt to a talking video (3 denoising steps).

The model is SGLang's own Vidu S3 implementation (sgl-project/sglang#55987): its `ViduS3Pipeline`, stages, Mini
backbone, refiner and video VAE. The plugin registers that pipeline with a Neuron config
(`sglang_neuron/diffusion/models/vidu_s3/pipeline.py`) and patches the CUDA-only parts at import
(`patches.py`). Avatar also streams in real time over `sglang serve`'s WebSocket; the Pro (MoE) variants run from
their BF16 export (see Pro below).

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
- **Static graphs** (`graphs.py`, `whole_step.py`): the refiner DiT, and each backbone block's condition prefill,
  compile once per chunk shape into Neuron graphs (`torch.compile`, the plugin's `sglang_neuron` backend). Once the
  rolling window is full every chunk has the same shapes, and each backbone step (Editing and Avatar: patch embedding,
  24 blocks, final layer) is one graph, and so is an Avatar chunk's condition prefill (the 24 blocks'
  `prepare_conditions`, `VIDU_AVATAR_PREPARE_GRAPH`); the chunks before it run one graph per block, shared by the 24 blocks. Their
  attention is the plugin's NKI flash attention (`flash_attention.py`); left to SGLang's SDPA backend it lowers to an
  explicit score matrix, 72% of the refiner's device time.
- **The refiner's mesh** (`VIDU_REFINER_TP`, default 4 on the measured mesh, 32 ranks with the backbone at TP 8): TP 4
  over one device's cores x Ulysses 8, not the backbone's TP 8 x Ulysses 4. At TP 8 an Editing window's two TP
  all-reduces a block cross two devices and took 37 of the graph's 78 ms; TP 4 keeps them in a device (62 ms a window).
  Its Ulysses groups `[r, r + 4, ..., r + 28]` take one core on each of the 8 devices, a replica-group shape the LNC=2
  runtime accepts. `VIDU_BACKBONE_TP=4` gives the backbone the same mesh: a realtime chunk 7% faster (below), but each
  rank holds twice the backbone, and an offline Avatar request then runs out of device memory in its refine stage
  (Editing offline: 35.01 vs 32.83 s), so it is for a server that only streams. TP 2 x Ulysses 16 (one core on each
  of 16 devices) fails in the runtime, for the backbone and the refiner alike.
- **Sequence-parallel refiner blocks** (`sp_refiner.py`, `VIDU_REFINER_SP`, default on for both Minis): each block's
  TP projections run on the rank's own rows, an all-gather before the column-parallel matmuls and a reduce-scatter
  after the row-parallel ones, instead of every TP rank computing every row and all-reducing them. The collectives are
  the compiler's (`VIDU_REFINER_SP_KERNEL=compiler`) on 32 ranks; `fgcc` runs them as the fused all-gather + matmul
  NKI kernels (`kernels/fgcc.py`, [FGCC](../design/fgcc.md)), slower there, and the default on up to 8 ranks with at
  most `VIDU_REFINER_FGCC_MAX_ROWS` (1536) video rows a rank (Editing Mini on 2 chips: 203 → 171 ms a window).
- **FP8 refiner projections** (Trainium2's e4m3 double-row matmul, about twice the BF16 rate; the compiler's own FP8
  dot does not use it, so these are NKI kernels): the refiner's video MLP runs as FLUX.3's ROW FP8 MLP
  (`fp8_mlp.py` on `kernels/flux3`'s `fp8_mlp`: e4m3 rows with a scale each, e4m3 weights with a scale a column;
  `VIDU_REFINER_MLP_KERNEL`, default `fp8`, `bf16` the BF16 projections), and its video Q/K/V projection as an FGCC
  all-gather + e4m3 matmul (`kernels/fgcc_f8.py`: each rank quantizes and transposes the rows it sends, so the
  gather moves half the bytes and every row is transposed once; `VIDU_REFINER_QKV_KERNEL`, default `fp8`). The
  weights are quantized from the dequantized checkpoint at load. A refine window: one device 337 → 259 ms, 32 cores
  164.5 → 153.2 ms; the MP4s are 38.8-39.5 dB from the BF16 refiner's, as close as the compiler's and the FGCC BF16
  projections are to each other (39.3 dB). On one device the backbone's video and condition MLPs run the same FP8 MLP
  too (`VIDU_BACKBONE_MLP_KERNEL`, default on for a Mini on at most 4 ranks), which frees the HBM an Avatar request
  needs; at TP 8 it is no faster. On one device both run on `kernels/swiglu_fp8.py` instead (`VIDU_FP8_MLP_KERNEL`,
  default `swiglu` on at most 4 ranks, `nkilib` the FLUX.3 kernel): one launch whose gate / up projections keep the
  weight stationary, so their PSUM is already the down projection's contraction layout, with the row scales from L2
  norms. A refiner MLP shard ([8112, 4096] x 2720 a core) takes 2.12 ms against 2.65 ms (76.5% / 61.3% of the FP8
  peak); one call holds at most 12288 rows (above, one call falls into PE throttling), longer windows are split.
  One-device Editing Mini 7.50 -> 7.30 s, Avatar Mini 6.97 s either way. Its videos are as far from the BF16 MLPs'
  as nkilib's (Editing 29.9 / 29.6 dB, Avatar 21.5 / 23.5 dB).
- **Compiler optimization levels**: backbone graphs `-O3` (`VIDU_CC_OPT`), refiner `-O2` (`VIDU_REFINER_CC_OPT`), VAE
  `-O1` (`VIDU_VAE_CC_OPT`); the other combinations measured were slower.
- **The video VAE** (`vae_shard.py`): each decode (and each encode) is split into one block of the latent per rank on a
  2-D grid, padded to the grid and masked outside the frame, and each 3x3 convolution exchanges a one-pixel halo
  first (`VIDU_VAE_DECODE_HALO` / `VIDU_VAE_ENCODE_HALO`, default `line`: over the rank's grid row and column only,
  at 4 columns; `mask` gathers over the whole grid), and the mid block's whole-frame attention gathers the frame, so
  the result is the unsplit network's (no seam, BF16 noise only; the convolutions accumulate in FP32,
  `VIDU_CONV_ACC`). `tests/vidu_s3/test_vae_shard_window.py` checks one sharded window against the unsplit decoder. The convolutions are one NKI kernel each
  (`nki_conv.py`, `VIDU_CONV_NKI`, default on), split over the two physical cores of a logical NeuronCore; aten
  `conv3d` in a graph does not compile at these sizes. SGLang's own split is one strip per rank with a 1-latent encode
  halo: over 32 ranks a 512-pixel-wide strip is one latent column and the halo no longer covers the encoder (the
  512 x 288 Editing example drops to 22.2 dB from the CPU run).
- **The refiner's latent upscaler** (`upscaler_graph.py`, `VIDU_UPSCALER_NKI`, default `auto`): one graph of the same
  NKI convolutions (BF16 operands, FP32 accumulation; GroupNorm, SiLU and the skip in FP32) for a one-sample input, an
  Avatar window: 25.4 to 12.7 ms on every rank. An Editing window is 6 samples, one kernel call each, and measured no
  faster end to end, so `auto` leaves it eager (`1` forces the graph, `0` turns it off); as a neuronx-cc graph of aten
  convolutions it is slower than eager (25.7 vs 14.6 ms an Editing window). With `VIDU_UPSCALE_AHEAD` (default on) an
  offline request upscales every window up front, split over the ranks.
- **Sequence parallelism** is SGLang's Ulysses exchange, as equal-split `all_to_all`s (`sequence_exchange.py`: the
  refiner's token counts do not divide over the group, and torch-neuronx cannot lower the uneven 5-D `all_to_all_v`).
  The Neuron runtime runs an `all_to_all` only over replica groups of consecutive ranks starting at a multiple of the
  group size, so the plugin reorders SGLang's ranks (`diffusion_mesh_rank_order.use_ulysses_blocks`): each Ulysses group
  is the 4 cores of one device and each TP group one core of 8 devices.
- **T5Gemma** is folded over the TP group, so T divides its 8 KV heads; its 256000-token embedding table, whole on
  every core otherwise (1.8 GB), stays on the host (`VIDU_TEXT_EMBEDDING_HOST`, default on), and a prompt's rows are
  looked up there. On one device Avatar Mini holds it only with its MLP weights in e4m3 (`text_fp8.py`,
  `VIDU_TEXT_FP8`, default `mlp` there; `kernels/fp8_weight_matmul.py`, BF16 rows on the weight dequantized in SBUF)
  and the refiner as block graphs (`VIDU_REFINER_BLOCK_GRAPH`, default on there: three graphs, the 24 blocks sharing
  one, 23.73 -> 20.69 GB a core). On a 675-token prompt the FP8 encoder's last hidden state is 9.3% off BF16's (FP32
  and BF16 are 5.4% apart). `VIDU_TEXT_ENCODER_HOST=1` runs it on the host instead, about 1.9 s a new prompt.
- **Caption buckets** (`caption_pad.py`, `VIDU_CAPTION_PAD`, default on): SGLang trims T5Gemma's output to the prompt's
  own token count, a dimension of every backbone graph, so each new prompt length compiled the backbone again (one
  device: 445-520 s a request). Mini's caption is padded to the next of `VIDU_CAPTION_BUCKETS` (32, 128, 256, 768, 2048,
  4096 tokens: the cookbook's one-device prompts are 6-27 tokens, its 4x H200 ones 567-693; the checkpoint holds
  4096), and the padding is exact: each block's `c_qkv` zeroes the padding's rows through a device mask updated in place,
  the caption's K/V go last in every attention's keys (an Editing step's are reordered), and the NKI attention
  (`nki_attention_trailing_zero_keys_masked`) attends only the keys before that zero tail (`kv_used_len`, a runtime
  length, as fast as the unpadded kernel). T5Gemma's tokens on the device are padded to the same bucket with their
  attention mask. `tests/vidu_s3/test_caption_pad.py` checks the masked attention against the unpadded caption. Pro's
  caption is not padded yet.
- **RoPE** is a torch implementation of SGLang's Triton kernels (`torch_ops.py`,
  `tests/vidu_s3/test_rope_vs_triton_interpreter.py`), its tables cached per chunk shape.
- **Host work**: the refiner's per-frame noise is drawn on the host from the same seeded generator, and the Avatar audio
  encoders run on the host; a request's audio features are uploaded to the device once rather than per chunk (each
  host-to-device copy waits for the device queue). Each rank's torch threads are capped at its share of the host's
  CPUs while encoding audio, and a realtime chunk's audio is encoded once, DAC on the first rank and wav2vec2 on the
  second at the same time, then broadcast (`VIDU_AUDIO_SHARED`): SGLang encodes it on every rank, and 32 copies on
  one host took 1.39 s a chunk. The Editing source video is decoded by every rank but converted and
  resized only for its own groups of 8 frames, into one shared `/dev/shm` buffer every rank maps (`shared_media.py`,
  `VIDU_MEDIA_SPLIT_DECODE`; SGLang decodes and resizes all of it on every rank, which at 32 workers takes 15.6 s for
  720 frames). Each frame is the same decoder output through the same resize, so the pixels are upstream's. The
  refiner's per-frame noise is uploaded once a request (`VIDU_REFINER_NOISE_SPLIT`).
- **Encode while decoding**: SGLang streams each decoded window to its MP4 encoder, which only takes CUDA frames; off
  CUDA it fails at the first window and every rank then decodes the video a second time. `host_video_encoder.py` brings
  each window to the host and converts it there, with the same x264 command and audio track, so the MP4 is done when
  the last window is.

## Setup

Vidu S3 needs an SGLang with #55987 (`fba287ba` or later), newer than the `43881a7` the other models are pinned to, so it
does not run in the SGLang-Neuron image (whose SGLang is `43881a7`). It runs in the torch-neuronx container that
`docker/Dockerfile` builds that image on (`BASE`; torch 2.14.0, Python 3.14, Ubuntu 26.04), with its Neuron packages
moved to the release `sglang_neuron/release/neuron_sdk.toml` pins (Neuron SDK 2.34.1: neuronx-cc 2.29.40821, nki 0.8.1,
torch-neuronx 2.14.3.1.63833, runtime 2.36.47; that release's own container is not published yet), and its own venv on
a mounted disk. Pull the container by digest, since a tag can be moved, and mount a disk with room for the weights
(both Minis, the refiners and the shared encoders ~170 GB; the two Pro backbones another ~480 GB) and the compile cache
(~13 GB):

```bash
docker run -d --name vidu --privileged --network host --ipc host --shm-size 64g -v /path/to/disk:/work \
  public.ecr.aws/neuron/torch-neuronx@sha256:b348b5ff5df62eba946f671e7ffd298fd0fd5ae34862529208854aeb4b5a12a8 \
  sleep infinity
docker exec -it vidu bash
```

Inside it, the release's packages, then `tools/neuron_release.py check` (every line `ok`):

```bash
export PIP_CONSTRAINT=
pip uninstall -y torch-neuronx
pip install --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com \
  "neuronx-cc==2.29.40821.0+49bd17bc" "nki==0.8.1+48175565016.gc1567cff" "torch-neuronx==2.14.3.1.63833+0992ca3"
APT=https://apt.repos.neuron.amazonaws.com/pool/main/a
for deb in aws-neuronx-runtime-lib/aws-neuronx-runtime-lib_2.36.47.0-16ab5d80c_amd64.deb \
           aws-neuronx-collectives/aws-neuronx-collectives_2.36.15.0-8875d385c_amd64.deb \
           aws-neuronx-tools/aws-neuronx-tools_2.34.58.0-e55ceef94_amd64.deb; do
  curl -fsSLO $APT/$deb
done
dpkg -i aws-neuronx-*.deb
python3 tools/neuron_release.py check   # from this repository's checkout
```

`--privileged` exposes the Neuron devices. The Editing source is decoded once into a `/dev/shm` file that every worker
reads (`shared_media.py`), hence the large `--shm-size`; with `--ipc host` a container removed mid-request can leave such
files behind, so check `df /dev/shm` after a crash. Everything below lives
under `/work`, so the container can be removed and started again without rebuilding. Inside it, build the SGLang
Diffusion venv as in the [setup guide](../getting-started/setup-guide.md), on SGLang `fba287ba`:

```bash
git clone https://github.com/sgl-project/sglang /work/sglang
git -C /work/sglang checkout fba287ba36
# from this repository's checkout under /work
NEURON_RT_VISIBLE_CORES=0 scripts/setup_sglang_diffusion_env.sh /work/venv-vidu /work/sglang
/work/venv-vidu/bin/pip install triton==3.8.0 python-dateutil==2.9.0.post0
# the SDK 2.34 container's torchao-neuron starts the Neuron runtime when transformers imports torchao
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
# Pro: the BF16 exports only, not the W4A8 ones SGLang's GPU path loads
hf download GensPI/Vidu-S3 --local-dir /work/models/Vidu-S3 \
  --include "editing-pro/model_index.json" --include "editing-pro/backbone/bf16/*" \
  --include "avatar-pro/model_index.json" --include "avatar-pro/backbone/bf16/*"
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

### Realtime Avatar

The cookbook's "Stream Avatar in real time" runs over `sglang serve`'s WebSocket, `/v1/realtime_video/generate`: the
client sends the portrait, then 0.5 s PCM chunks, and gets 12 frames back per chunk. `tools/vidu_s3/serve.py` is
`sglang serve` with two imports the Neuron venv cannot satisfy stood in for (the web UI and other models' Triton norm
kernels, neither used by Vidu S3); `tools/vidu_s3/realtime_client.py` streams a WAV and times the chunks:

```bash
/work/venv-vidu/bin/python tools/vidu_s3/serve.py --model-type diffusion --model-path /work/models/Vidu-S3 \
  --model-variant avatar-mini --num-gpus 32 --tp-size 8 --sp-degree 4 --ulysses-degree 4 --port 30000
# once it logs "Uvicorn running"; the first session compiles (about 2.5 min with a warm NEFF cache)
/work/venv-vidu/bin/python tools/vidu_s3/realtime_client.py portrait.png speech_24k_mono.wav prompt.json --paced
```

A realtime session's audio is the chunk's 0.5 s, so its video is not the offline request's frame for frame. A server
that only streams can start with `VIDU_BACKBONE_TP=4` (the backbone at TP 4 x Ulysses 8, as the refiner): faster per
chunk, but it cannot hold an offline Avatar request (see the refiner's mesh above).

What runs where in a realtime chunk: the backbone stage queues its graphs and returns, so the next chunk's audio
encoding (host) and the refine of the previous one overlap the device work (`VIDU_RT_OVERLAP`, default on): the
session's reference latent and the chunk's DAC tokens are uploaded next to the backbone's own audio upload rather
than behind its graphs, the frames are converted to RGB24 on the device, and the GPU worker's async output copy, CUDA-only
upstream, runs on Neuron too. Vidu turns on `--async-output-save`, which that copy follows and SGLang leaves off
(`VIDU_ASYNC_OUTPUT_SAVE=0` keeps it off): without it the 64-core two-stage pipeline runs its halves one after the
other, 965.5 ms a chunk instead of 503.0. Offline requests take the same time either way (within 0.1 s).

Realtime Avatar Pro can take the whole trn2.48xlarge as a two-stage pipeline (`stage_split.py`, with
`--num-gpus 64 --tp-size 8 --sp-degree 8 --ulysses-degree 8`: the default for Pro on twice a mesh it fits, the only
way it runs there; `VIDU_RT_STAGES=0` refuses such a launch, `1` forces the split). Pro's backbone splits its 32
heads over at most 32 ranks, so on 32 cores a chunk is the backbone then the refine and decode, one after the other.
Here each half of the world builds the 32-rank mesh (SGLang's groups as if `--dp-size 2`) and every rank gets every
request: ranks 0-31 run the backbone and hand each window to ranks 32-63 (rank `r` to the same core of a directly
linked device, a two-rank `all_reduce`), which refine, decode and send the RGB24 frames to rank 0 over gloo; chunk
`k + 1`'s backbone runs while chunk `k` is refined. Nothing in a chunk may hold one half to the other: the requests
reach the back half from a rank-0 thread, each half encodes its own audio, the back half copies its frames to the host
before it queues the next handoff (a copy waits for all that is queued), and a session keeps 3 chunks in flight
(`VIDU_RT_INFLIGHT`, SGLang's 2 left the pipeline waiting on round trips). `VIDU_STAGES_TRACE=1` prints both halves'
per-chunk host timeline. Offline requests run whole on each half.

### Pro

`editing-pro` and `avatar-pro` load the BF16 export (`pro_bf16.py`; SGLang runs Pro's W4A8 export only, with CUDA
kernels): every linear layer is a BF16 band of the export's four TP slices, and the 256 experts are split whole over
the ranks, `256 / N` each, run by nkilib's blockwise MoE kernel (`moe_kernel.py`) inside the block graphs.
`--num-gpus` must divide Pro's 32 heads. The Avatar blocks hand their streams on at the padded per-rank width
(`VIDU_PRO_KEEP_PADDED`, default on), so no eager pad / unpad runs between blocks.

For realtime Avatar Pro on 32 cores, all default on:

- each rank routes its own rows and the experts' all-gather / reduce-scatter carry only those rows (the local router),
  and the rolling K/V history is kept normed, so a block graph does not renormalize it every step;
- `pro_prelude.py` (`VIDU_PRO_PRELUDE`): a chunk's host-to-device copies (DAC and wav2vec2 tokens, both stages'
  noise) go up as one copy, and the patch / audio embeddings are one graph a shape instead of ~10 eager launches;
- the refiner's noise for the next chunk is drawn while this one runs (`VIDU_RT_REFINER_NOISE_AHEAD`);
- the reply to the previous chunk waits until 16 of this chunk's block graphs are queued, at most 0.1 s
  (`VIDU_RT_REPLY_AFTER_SUBMIT`): the reply holds the GIL for 30-40 ms, and woken by the same device event as the
  backbone it stalled the block submission by ~26 ms a step.

A chunk then runs about 4.4 ms per block graph on the device, ~1.1 ms of it the 32-rank collectives, which run serially
with the compute (~96 ms a chunk); attention is ~1.1 ms a block. The refine and decode take ~147 ms. Tried and not
kept: 128-row MoE blocks (the cost is the expert weights' reload, ~0.1 ms a block whatever the rows), FP8 experts
(3.1 vs 1.5 ms), int8 all-gathers (the dequant of the gathered rows costs more: 820 ms a chunk).

The reduce-scatter after the experts pads each rank's rows out of place (`torch.split` + `torch.cat`): with the
in-place form (rows assigned into a zero buffer) neuronx-cc compiles the block graph wrong next to the MoE kernel, and
Avatar Pro drifted to 14-16 dB of its eager run from the second chunk on, with visible artifacts, although every
graph call's output matched op-by-op execution. It is now 23.2 dB from its eager run, as two correct BF16 runs are.
`VIDU_PRO_ISOLATE` with `compile_backend.py`'s `VIDU_ISOLATE_EAGER_PARTS` /
`VIDU_ISOLATE_CHECK` (run a part of a split graph op by op, or compare it with op-by-op execution) is how it was found.

## Accuracy and speed

Each GPU reference has two columns: the
[cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/GensPI/Vidu-S3.mdx)'s number and
ours, measured with the same SGLang commit (`fba287ba`) on the same inputs; the measured column is SGLang's fastest
upstream setting on that GPU, and the ratio is Neuron against it. Inputs: the cookbook's (Editing: the example's 30 s
source at 24 fps, 720 frames at 832 x 1248, with its two references; Avatar: 10 s of audio, 241 frames at
768 x 1376). Neuron: 32 NeuronCores (TP8 x Ulysses4, half a trn2.48xlarge), `sglang serve` with the plugin's defaults, the median of three warm HTTP requests
(`tools/vidu_s3/bench_serve.py`, POST to the last byte of the MP4), the host to itself, re-measured on 12-19 with the
FP8 refiner defaults (refiner in BF16: 31.34 / 9.13 / 63.46 / 17.57 s). 4x H200: GPUs 0-3 of a p5en, FlashAttention 3,
the same client (median of five); Mini with BF16 DiTs (`--component-precisions`, faster than its INT8 default), Pro
W4A8 (SGLang's only GPU path for it).

| Variant | 4x H200, cookbook | 4x H200, measured | 32 NeuronCores | Ratio to measured |
|---|---|---|---|---|
| editing-mini, 30 s | 29.0 s (INT8) | 29.45 s (BF16) | 30.51 s | 1.04x |
| avatar-mini, 10 s | 7.1 s (INT8) | 6.51 s (BF16) | 8.82 s | 1.35x |
| editing-pro, 30 s | 47.5 s (W4A8) | 54.04 s (W4A8) | 63.99 s | 1.18x |
| avatar-pro, 10 s | 10.4 s (W4A8) | 12.05 s (W4A8) | 16.97 s | 1.41x |

Measured at its INT8 default, H200 Mini takes 32.69 / 7.51 s; Pro in BF16 outside SGLang's own path (TP4, BF16
grouped GEMMs) 10.07 s (Avatar) / 46.51 s (Editing), in one process. At the cookbook's own precision our H200 runs are
6-13% (Mini INT8) and 14-16% (Pro W4A8) slower than its numbers. `VIDU_RT_SYNC=1` and `VIDU_WINDOW_SYNC=1` print each
stage's and each refine window's device time; without them a stage's logged time is its host time, as the device runs
behind.

**One device** (4 NeuronCores, `--num-gpus 4 --tp-size 4`), the cookbook's short inputs (Editing: 48 frames at
832 x 1248; Avatar: 49 frames at 768 x 1376; seed 42), a new prompt every request (`bench_serve.py`'s default rewrite),
the median of five warm HTTP requests, the host to itself. RTX PRO 6000 measured: a g7e.4xlarge, SDPA, the second to
fourth requests in one process, at INT8, its fastest setting (BF16: 6.88 s Editing, 6.19 s Avatar):

| Variant | RTX PRO 6000, cookbook | RTX PRO 6000, measured | One device | Ratio to measured |
|---|---|---|---|---|
| editing-mini | 5.57 s (INT8) | 5.14 s (INT8) | 7.30 s | 1.42x |
| avatar-mini | 5.26 s (INT8) | 4.81 s (INT8) | 6.97 s | 1.45x |

Avatar runs its T5Gemma FP8 on the device (above; 8.90 s with it on the host); the swiglu FP8 MLP took Editing 7.50 -> 7.30 s and left Avatar at 6.97 s. These inputs are
synthetic (color bars), on which even the GPU's INT8 and BF16 videos are 28.9 dB (Editing) and 16.9 dB (Avatar)
apart, so their PSNR does not grade accuracy; the padded and unpadded one-device videos look the same.

PSNR of the same requests' MP4s against the H200 BF16 run, mean / minimum over the frames:

| Variant | 32 NeuronCores BF16 | for scale: H200 INT8 (its default) |
|---|---|---|
| editing-mini, 720 frames | 36.20 / 28.62 dB | 34.34 / 19.16 dB |
| avatar-mini, 241 frames | 26.27 / 18.83 dB | 29.19 / 20.91 dB |

The chunked denoise carries rounding from chunk to chunk, so two correct BF16 runs drift apart over a long video: the
Avatar frames start at 35 dB and fall with the chunk index, as H200's INT8 run does against its BF16 one. Repeated
Neuron requests are bit-identical.

**Realtime Avatar** (`tools/vidu_s3/realtime_client.py`, the 10 s example in 20 chunks; real time needs 500 ms a
chunk, 2 chunks/s), the first chunk 1.3 s after a warm session opens. 4x H200 measured with the same client and
`--async-output-save`; "sent at once" is the steady time per chunk:

| Server | 4x H200, cookbook | 4x H200, measured | Sent at once | Paced at the audio's rate | Frames behind the audio, paced |
|---|---|---|---|---|---|
| defaults (TP 8 x Ulysses 4 backbone) | 377 ms (INT8) | 364.3 ms (BF16) | 489.8 ms (2.04 chunks/s) | 490.0 ms | 1.20 s falling to 0.95 s |
| `VIDU_BACKBONE_TP=4` (stream-only) | | | 464.5 ms (2.15 chunks/s) | 486.6 ms | 1.30 s falling to 0.9 s |
| avatar-pro, defaults | 541 ms (W4A8) | 638.1 ms (W4A8) | 629.3 ms (1.59 chunks/s) | 630.8 ms | 1.50 s growing to 3.79 s |
| avatar-pro, 64 NeuronCores (two-stage pipeline) | | | 498.5 ms (2.01 chunks/s) | 497.1 ms | 1.40-1.70 s, flat |

On H200 Mini at INT8 takes 412.2 ms a chunk and Pro in BF16 (outside SGLang's own path) 534.6 ms; paced, its Mini
frames trail the audio by 0.6 s and its W4A8 Pro falls from 1.3 to 3.8 s behind. Avatar Pro on 32 cores matches the
measured 4x H200 W4A8 (and is 1.18x its BF16), its device time per chunk being the block graphs above; the whole
host's 64 cores stream it in real time, though they are twice the hardware of four H200s (half a p5en); there the
front half's backbone (~500 ms a chunk) is what is left. A 64-core server's third session stalls once, ~2.7 s after
its fifth chunk (655 ms a chunk over that session, the lag then flat); the sessions before and after it do not. The 64-core frames are 90 dB from the 32-core ones on average (55.9 dB at the
worst frame, 94 of 241 frames bit-identical): the halves' collectives reduce in another order.

Repeated sessions are bit-identical; the two meshes' videos differ by the chunk-to-chunk drift above (the first chunk
50 dB apart).

<details><summary>中文</summary>

本插件让 SGLang Diffusion 在 trn2.48xlarge（Neuron SDK 2.34.1）上运行 `GensPI/Vidu-S3`（editing-mini/pro、avatar-mini/pro），每个请求用 32 个 NeuronCore（TP8 × Ulysses4，对应 SGLang 默认的四卡）或单芯片；DiT 为 BF16，实测更快的地方用 FP8 NKI kernel。对标 4×H200（32 核）与单卡 RTX PRO 6000（单芯片）。模型代码是 SGLang 自己的 Vidu S3 实现（sgl-project/sglang#55987），插件只注册 Neuron 配置并在 import 时替换 CUDA 专用部分。Avatar 支持 `sglang serve` WebSocket 实时流式；Pro（MoE）从 BF16 export 运行（见下文 Pro）。

运行环境：Vidu S3 需要比其他模型更新的 SGLang（`fba287ba`），所以不用 SGLang-Neuron 镜像，而是直接用该镜像的底座 torch-neuronx 容器（按 digest 拉取：`public.ecr.aws/neuron/torch-neuronx@sha256:b348b5ff…`，与 `docker/Dockerfile` 的 `BASE` 相同），把其中的 Neuron 包升级到 `sglang_neuron/release/neuron_sdk.toml` 钉住的 Neuron SDK 2.34.1 版本（neuronx-cc 2.29.40821、nki 0.8.1、torch-neuronx 2.14.3.1.63833、runtime 2.36.47；2.34.1 自己的容器尚未发布），用 `tools/neuron_release.py check` 核对，再在挂载盘上自建 venv。权重、venv 和编译缓存都在挂载盘上，删掉容器后重建也不用重装。

主要改动：
- backbone 和 refiner 在加载时把 INT8 投影反量化为 BF16，attention 按 head 做 TP 切分（`tp_attention.py`）；
- refiner DiT 和 backbone 每个 block 的条件 prefill 按 chunk 形状编成 Neuron 静态图；滑窗填满后 backbone 每一步（Editing 和 Avatar）整步一张图，Avatar 每 chunk 的条件 prefill（24 个 block 的 `prepare_conditions`）也合成一张图（`whole_step.py`）；attention 用插件的 NKI flash attention；
- refiner 在实测过的 mesh（32 rank、backbone TP8）上默认改用 TP4（同一 device 的 4 核）× Ulysses8（`VIDU_REFINER_TP`），TP all-reduce 不再跨 device；Ulysses 组 `[r, r+4, …, r+28]` 在 8 个 device 上各占 1 核，是 LNC=2 runtime 接受的形状；
- 两个 Mini 的 refiner block 默认做序列并行（`sp_refiner.py`，`VIDU_REFINER_SP`）：每 rank 只算自己的行，列并行 matmul 前 all-gather、行并行之后 reduce-scatter，代替每个 TP rank 算全部行再 all-reduce；默认用编译器的 collective，`VIDU_REFINER_SP_KERNEL=fgcc` 改用融合 all-gather+matmul 的 NKI kernel（`kernels/fgcc.py`；32 rank 实测更慢，≤8 rank 且每 rank 视频行数 ≤1536 时为默认，2 芯片 Editing Mini 每 window 203→171 ms）；
- 编译优化级别：backbone `-O3`、refiner `-O2`、VAE `-O1`（`VIDU_CC_OPT` / `VIDU_REFINER_CC_OPT` / `VIDU_VAE_CC_OPT`），其他组合实测更慢；
- 视频 VAE 按 2-D 网格每 rank 一块，每个 3×3 卷积前图内交换 1 像素 halo（默认 `line`：只在本 rank 的网格行、列内交换），mid block 的整帧 attention 先 gather 整帧，卷积 FP32 累加，结果与不切分一致（`vae_shard.py`，`tests/vidu_s3/test_vae_shard_window.py` 验证）；卷积是 NKI kernel（`nki_conv.py`，默认开）。上游按全部 rank 切条、encode halo 只有 1 列，32 路时 Editing 会掉到 22.2 dB；
- Ulysses 交换改为等长 all_to_all（`sequence_exchange.py`），并重排 rank，使每个 Ulysses 组是同一 device 的 4 个核；
- 源视频每个 rank 各自解码，但只转换、缩放自己那几组 8 帧，写进所有 rank 共享映射的 `/dev/shm` 缓冲（`shared_media.py`，像素与上游逐位相同）；refiner 每帧噪声每请求只上传一次；MP4 通过 host 边解码边编码（`host_video_encoder.py`）；
- refiner 的 latent upscaler 对单样本输入（Avatar 的 window）编成一张 NKI 卷积图（`upscaler_graph.py`，`VIDU_UPSCALER_NKI` 默认 `auto`），每 rank 25.4→12.7 ms；Editing 的 window 有 6 个样本、每个一次 kernel 调用，端到端无收益，`auto` 下仍走 eager；
- 实时 Avatar：每 chunk 的音频只编码一次（DAC 在第一个 rank、wav2vec2 在第二个 rank 并行，然后广播），每 rank 的 torch 线程限在本机 CPU 的份额内；输出 RGB24 由 NKI kernel 在设备上转换（`nki_rgb.py`，逐字节相同），只把 uint8 拷回 host；backbone 阶段排队图后即返回，下一 chunk 的 host 音频编码和上一 chunk 的 refine 与设备计算重叠（`VIDU_RT_OVERLAP`），参考 latent 与 DAC token 提前上传；Vidu 默认打开 `--async-output-save`（SGLang 默认关，`VIDU_ASYNC_OUTPUT_SAVE=0` 保持关闭），GPU worker 的异步输出拷贝依赖它，不开时 64 核两段流水的前后两半串行执行（965.5 ms/chunk，开了 503.0 ms），离线请求开不开耗时相同（差 0.1 s 以内）；
- 按模式选 mesh：只做流式的服务可设 `VIDU_BACKBONE_TP=4`（backbone 与 refiner 同为 TP4×Ulysses8），实时每 chunk 快 7%；但每 rank 存两倍 backbone，离线 Avatar 在 refine 阶段显存不足、离线 Editing 也更慢（35.01 vs 32.83 s），所以离线保持默认 TP8×Ulysses4。TP2×Ulysses16（16 个 device 各 1 核）在 runtime 报错。

性能：每个 GPU 对照分两列，cookbook 的数字与我们用同一 SGLang commit（`fba287ba`）、同样输入的实测；实测取 SGLang 上游在该 GPU 上最快的设置（H200 上 Mini 为 BF16 DiT、比其 INT8 默认快，Pro 为 W4A8、这是它唯一的 GPU 路径），倍数是 Neuron 对实测。Neuron：cookbook 输入，插件默认配置，`sglang serve` 三次热 HTTP 请求取中位数，独占整机，12-19 在 FP8 refiner 默认配置下重测；4×H200：p5en 的 0–3 号 GPU，FA3，同一客户端五次取中位数。

| 变体 | 4×H200，cookbook | 4×H200，实测 | 32 NeuronCore | 对实测的倍数 |
|---|---|---|---|---|
| editing-mini，30 s | 29.0 s（INT8） | 29.45 s（BF16） | 30.51 s | 1.04× |
| avatar-mini，10 s | 7.1 s（INT8） | 6.51 s（BF16） | 8.82 s | 1.35× |
| editing-pro，30 s | 47.5 s（W4A8） | 54.04 s（W4A8） | 63.99 s | 1.18× |
| avatar-pro，10 s | 10.4 s（W4A8） | 12.05 s（W4A8） | 16.97 s | 1.41× |
| avatar-mini 实时，每 chunk（实时线 500 ms） | 377 ms（INT8） | 364.3 ms（BF16） | 489.8 ms | 1.34× |
| 同上，`VIDU_BACKBONE_TP=4`（只做流式） | | | 464.5 ms | 1.28× |
| avatar-pro 实时 | 541 ms（W4A8） | 638.1 ms（W4A8） | 629.3 ms | 0.99× |
| 同上，整机 64 核两段流水 | | | 498.5 ms | 0.78× |

H200 其他设置实测：Mini 用 INT8 默认离线 32.69 / 7.51 s、实时 412.2 ms；Pro 用 BF16（不走 SGLang 自带路径，TP4 + BF16 grouped GEMM）离线（同一进程）Avatar 10.07 s / Editing 46.51 s、实时 534.6 ms（Neuron 32 核为其 1.18×）。在 cookbook 自己的精度下，我们实测都比它的数字慢：INT8 Mini 慢 6–13%，W4A8 Pro 慢 14–18%。实时按语速送：Neuron Mini 490.0 ms，画面落后音频从 1.20 s 降到 0.95 s（`VIDU_BACKBONE_TP=4`：486.6 ms，1.30 s 降到 0.9 s）；H200 Mini 落后 0.6 s。Neuron 32 核 Pro 630.8 ms，落后从 1.50 s 涨到 3.79 s，与 H200 W4A8（1.3 s 涨到 3.8 s）相当。64 核两段流水（Pro 在 `--num-gpus 64` 时默认开启，也是这个规模唯一能跑的方式，`VIDU_RT_STAGES=0` 则拒绝启动；前 32 核跑 backbone、后 32 核跑 refine+decode，相邻 chunk 重叠）按语速 497.1 ms，落后稳定在 1.40–1.70 s，达到实时（注意 64 核是整台 trn2，4×H200 是半台 p5en；同一服务的第三个会话会在第 5 个 chunk 后卡一次约 2.7 s，该会话平均 655 ms，前后会话都没有），画面与 32 核平均 PSNR 90 dB。

32 核实时 Avatar Pro 默认开启：每 rank 只路由自己的行（专家的 all-gather/reduce-scatter 只带本 rank 的行），滚动 K/V 历史存归一化后的值；`pro_prelude.py`（`VIDU_PRO_PRELUDE`）把每 chunk 的 host→device 拷贝合成一次、patch/音频 embedding 编成图；下一 chunk 的 refiner 噪声提前生成；上一 chunk 的回复等到本 chunk 排进 16 张 block 图后再发（最多 0.1 s，`VIDU_RT_REPLY_AFTER_SUBMIT`），避免回复线程持有 GIL 30–40 ms 卡住 block 提交。剩下的是设备时间：每 block 约 4.4 ms，其中 32 rank collective 约 1.1 ms 与计算串行（每 chunk 约 96 ms），refine+decode 约 147 ms。试过未采用：MoE 128 行分块、FP8 专家、int8 all-gather（820 ms）。

Pro 的 MoE 在 block 图内跑 nkilib blockwise kernel。专家之后的 reduce-scatter 改为 out-of-place 补零（`torch.split` + `torch.cat`）：原来往零 buffer 切片赋值的写法与 MoE kernel 同图时被 neuronx-cc 编译错，Avatar Pro 从第二个 chunk 起漂到与 eager 只有 14–16 dB、画面崩坏，尽管每次图调用的输出都与逐算子执行一致；改后与 eager 23.2 dB，与两次正确 BF16 运行之间的差距相当。

单芯片（4 个 NeuronCore，`--num-gpus 4 --tp-size 4`，cookbook 短输入：Editing 48 帧 832×1248、Avatar 49 帧 768×1376，seed 42；每个请求换新 prompt，五次热 HTTP 请求中位数，独占整机）：Editing 7.30 s、Avatar 6.97 s。RTX PRO 6000：cookbook 为 INT8 5.57 / 5.26 s；实测（g7e.4xlarge，SGLang `fba287ba`，SDPA，同一进程）INT8 是最快设置，5.14 / 4.81 s（BF16 6.88 / 6.19 s），单芯片对实测为 1.42× / 1.45×。Avatar 的 T5Gemma 在 device 上、MLP 权重为 e4m3（`text_fp8.py`，`VIDU_TEXT_FP8` 单芯片 Avatar Mini 默认 `mlp`；`kernels/fp8_weight_matmul.py`，BF16 行乘 SBUF 里反量化的权重），refiner 走 block graph（`VIDU_REFINER_BLOCK_GRAPH` 同样默认开，24 个 block 共用一张图，每核 23.73→20.69 GB）；675 token prompt 上 FP8 编码器最后一层与 BF16 差 9.3%（FP32 与 BF16 自身差 5.4%）。`VIDU_TEXT_ENCODER_HOST=1` 改回 host，为 8.90 s。单芯片上 backbone 与 refiner 的 FP8 MLP 走 `kernels/swiglu_fp8.py`（`VIDU_FP8_MLP_KERNEL` 默认 `swiglu`，`nkilib` 为 FLUX.3 原 kernel）：gate/up 权重做 stationary，PSUM 直接就是 down 的收缩布局，行 scale 取 L2 范数；refiner 每核 [8112, 4096]×2720 由 2.65 ms 降到 2.12 ms（FP8 峰值 61.3%→76.5%），单次调用最多 12288 行（再多会触发 PE 降频），更长的 window 自动切分。Editing 7.50→7.30 s，Avatar 不变；与 BF16 MLP 的视频距离与 nkilib 相当（Editing 29.9/29.6 dB，Avatar 21.5/23.5 dB）。这组输入是合成彩条，GPU 自己 INT8 与 BF16 都只差 28.9 dB（Editing）/ 16.9 dB（Avatar），PSNR 不能评画质；补齐与未补齐的单芯片视频看起来相同。

Caption 分桶（`caption_pad.py`，`VIDU_CAPTION_PAD` 默认开）：SGLang 把 T5Gemma 输出截到 prompt 自己的 token 数，这个长度是每张 backbone 图的维度，每个新长度都要重编 backbone（单芯片每请求 445–520 s）。Mini 的 caption 补到 `VIDU_CAPTION_BUCKETS`（32/128/256/768/2048/4096；cookbook 单芯片 prompt 6–27 token、4×H200 的 567–693，checkpoint 上限 4096）中下一个桶，补齐是精确的：每个 block 的 `c_qkv` 用原地更新的设备 mask 把补齐行置零，caption 的 K/V 放在每个 attention 的 key 最后（Editing 每步的 key 顺序重排），NKI attention（`nki_attention_trailing_zero_keys_masked`）只看零尾之前的 key（`kv_used_len` 运行时长度，与不补齐的 kernel 一样快）；T5Gemma 在 device 上时 token 也补到同一桶并带 attention mask。`tests/vidu_s3/test_caption_pad.py` 对照未补齐的 caption 验证。Pro 的 caption 尚未补齐。

精度（与 H200 BF16 输出比，均值/最小 PSNR）：Editing 36.20/28.62 dB，Avatar 26.27/18.83 dB；作为参照，H200 自己的 INT8 对 BF16 是 34.34/19.16 与 29.19/20.91 dB。逐 chunk 自回归会累积舍入，长视频两次正确的 BF16 运行也会逐渐分开。两次 Neuron 运行逐位相同。

</details>
