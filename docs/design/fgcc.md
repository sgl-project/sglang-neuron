<!-- meta: description: How the diffusion DiT's sequence-parallel projections hide their TP all-gather and reduce-scatter behind the matmuls next to them (fine-grained collective compute), on BF16 and MXFP8 -->
# Fine-grained collective compute (FGCC)

## Overview

Sequence parallelism (SP) here is the Megatron-style split that upstream SGLang runs in LLM prefill as LayerNorm SP
(`--enable-layernorm-sp`): between projections, each rank of a tensor-parallel (TP) group keeps only its share of the
sequence. The DiT turns it on with its `tp_sequence_parallel` config. It is not SGLang's `--sp-degree`, which
MiniMax-H3 runs as context parallelism (CP) across the TP groups.

A column-parallel projection (Q/K/V, the FFN's gate and up) first all-gathers the sequence from the group. A
row-parallel projection (the attention output, the FFN's down) ends with a reduce-scatter that sums the partial results
and gives each rank its share back.

Run one after the other, the collective and the matmul take turns: the NeuronCore waits for the gather before it can
multiply, and the reduce-scatter waits for the whole matmul. Fine-grained collective compute (FGCC) merges each
collective and its matmul into one NKI kernel. The collective moves in small row chunks, and while one chunk is in
flight the core multiplies the rows it already has:

```
separate ops:   [ all-gather ............ ][ matmul ............ ]
FGCC kernel:    [ gather 0 ][ gather 1 ][ gather 2 ]
                [ own rows ][ matmul 0 ][ matmul 1 ][ matmul 2 ]
```

The kernels also take in the small ops next to the projections: the Q/K norm and RoPE after the Q/K/V gather, and the
AdaLN step after each reduce-scatter. Their inputs and outputs then make no extra trip through device memory.

MiniMax-H3's DiT uses them. Under SP every transformer block runs its four projections on FGCC kernels, in BF16 or, with
FP8 weights on Trn3, in MXFP8. Each projection checks that its kernel fits the core before using it and otherwise falls
back to the plain collective and matmul.

## Key concepts

- **SP rows.** Each rank keeps `1 / TP` of its context-parallel (CP) slice of the sequence. The slice is padded so
  that every rank's rows split evenly over the two programs of its logical core. Pad rows are dropped before attention
  and never become keys.
- **Row chunk.** The unit a collective moves: up to 128 rows per program. A chunk's collective runs while the core
  works on other chunks. A partial chunk comes last, so the transfer that nothing after it hides is the smallest.
- **Programs.** At LNC 2 a logical core runs a kernel as two programs on two physical cores. Each program keeps half of
  the projection's weight columns in on-chip memory (SBUF) for the whole call and computes those output columns for
  every row.
- **Ring order.** A rank reads the other ranks' gathered rows in ring order, starting with the rank after its own.
  The caller passes the order in as a small input tensor.
- **Epilogue.** The work a reduce-scatter kernel does on its result rows before writing them out. In a DiT block it is
  the AdaLN step that follows the projection: the gated residual add, and after the attention also the next norm and
  its modulation.
- **MXFP8.** FP8 weights with one scale per output column. The kernel quantizes the BF16 activations to MXFP8 itself,
  one scale per 32 values, and multiplies on the core's MX matmul. Gathers then move FP8 rows, about half the bytes.

## How it works

### A transformer block under SP

Each rank runs its block on its own SP rows:

1. **norm1** and its modulation, on the rank's rows.
2. **Q/K/V gather.** The kernel gathers the sequence and multiplies it by the rank's Q/K/V columns. When it fits,
   its eviction also runs the per-head Q/K RMSNorm and RoPE, so Q and K come out ready for attention.
3. **Attention** over the CP ring, as without SP.
4. **Output projection and reduce-scatter.** The epilogue adds the gated attention output to the residual, then runs
   norm2 and its modulation. The kernel returns both the new hidden states and the FFN's input.
5. **FFN.** A gather kernel computes the SwiGLU of the gate and up projections. A reduce-scatter kernel then runs the
   down projection, with the second gated residual add as its epilogue. With FP8 weights the whole FFN is one kernel
   ([below](#the-single-kernel-ffn)).

The block's AdaLN modulation has one row per timestep and modality, not one per token. The kernels look up each token's
row as they go, so the modulation is never expanded to the full sequence in device memory.

### The gather kernels

A gather kernel turns `all_gather(x) @ w` into a pipeline:

1. **Send.** Each program prepares its share of the rank's rows for the matmul (transposed, or quantized to MXFP8) and
   starts one all-gather per row chunk. Every chunk's gather starts before the first matmul.
2. **Start on local rows.** The core first multiplies the rank's own rows, which need no transfer, while the first
   gather is in flight.
3. **Consume as rows arrive.** Then it takes the other ranks' rows of the first chunk in ring order, then the later
   chunks. Each later chunk arrives behind the matmuls of the earlier ones.
4. **Overlap loads.** Three row tiles are in flight at a time: one multiplies while the next two load from device
   memory.

For Q/K/V each program owns whole heads (one program Q, the other K, and each half of V), so it can normalize and rope
its heads on its own before writing them out. The norm and RoPE run in FP32 and round to BF16 once.

### The reduce-scatter kernel

A reduce-scatter kernel turns `reduce_scatter(a @ w)` into the mirror of the gather:

1. For each row chunk, the core multiplies the rows bound for every destination rank into a send buffer. Pad rows
   are sent as zeros.
2. The chunk's reduce-scatter starts as soon as both programs have written their columns, and runs while the core
   multiplies the next chunk.
3. Once every reduce-scatter has started, the kernel runs the epilogue on each chunk it receives. Only the last
   chunk's transfer is left uncovered, and it overlaps the epilogue of the chunks before it.

Each program holds only half of every row's columns, but RMSNorm needs the whole row. The two programs exchange their
per-row sums of squares, so both scale each row by the same statistic. Only RMSNorm (or no norm) can run this way.

### The single-kernel FFN

With FP8 weights the FFN runs as one kernel from the gather to the reduce-scatter. Each SwiGLU row tile goes straight
into the down projection and never leaves on-chip memory. Each program computes half of the intermediate columns of a
tile. The two programs swap halves, and each multiplies the whole tile into its own output columns. Each chunk's
rows return through their reduce-scatter while the next chunk is computed.

### Choosing the kernel

Before tracing, each projection checks its kernel's limits:

- a Neuron device (trn2 or Trn3), batch 1 and LNC 2;
- rows and weight columns that split evenly over the two programs;
- the program's share of the weights, the row tiles in flight and any fused work fit in SBUF, and its accumulators in
  PSUM. The sizes come from `fgcc.py`;
- for the single-kernel FFN, FP8 weights and an intermediate width whose last MX tile the matmul can run.

A projection that fails a check uses the plain all-gather or reduce-scatter and matmul. Every choice is logged once
per site at INFO, as `[nki_kernel] <site> path=nki|torch reason=...`.

## Using the kernels in another DiT

The kernels take plain tensors and know nothing of the model. A DiT that calls them provides:

- **SP rows** padded to a multiple of TP x LNC, so every rank's rows split over its two programs.
- **The TP replica groups** (`get_replica_groups`) and **the ring order** as a `[1, TP]` int32 tensor, built from the
  TP group's on-device rank as MiniMax-H3's `_tp_ring_ranks` builds it.
- **Weight shards** in BF16 `[K, N]`, or in FP8 `[K / 4, N, 4]` with a `[1, N]` FP32 scale per column
  (`quantize_columns`). The kernels take no bias; a biased projection adds its bias to the kernel's output.
- **A Trn3 check** before FP8 weights reach a gate. The gates choose MXFP8 from the weights' FP8 layout alone;
  MiniMax-H3 refuses FP8 on any other platform when it builds the transformer (`_validate_quantization`).
- **A gate** at each call site that checks the limits in [Choosing the kernel](#choosing-the-kernel) before tracing and
  otherwise runs the plain path.

The gates and launchers are private to `minimax_h3_transformer.py`, and a new call site starts from them:

- `_can_use_sp_gather_kernel`, `_can_use_sp_scatter_kernel` and `_can_use_sp_mlp_kernel`, against the SBUF budget
  `_FGCC_SBUF_BYTES` defined beside them;
- `MiniMaxH3Attention._fuses_qk_prologue`, which adds the prologue's SBUF to the Q/K/V gather's;
- `_sp_gather_matmul`, `_sp_gather_qkv_norm_rope`, `_sp_matmul_reduce_scatter` and `_sp_mlp_reduce_scatter_mx`, which
  launch the kernels, and `_tp_ring_ranks`, which builds the ring order.

The fused steps fit only some models:

- **Q/K prologue**: a bias-free fused `[Q | K | V]` of equal widths, per-head RMSNorm and rotate-half RoPE on the first
  channels of each head. FLUX.1's Q/K/V has that layout but adds its bias before the Q/K norm, and Wan2.2's norm spans
  every head; both can run `allgather_matmul` and then their own bias, norm and RoPE.
- **FFN**: `allgather_swiglu` and the single-kernel FFN compute SwiGLU only. The GELU FFNs of FLUX.1 and Wan2.2 can
  run their up projection on `allgather_matmul` and their down on `matmul_reduce_scatter`, with the bias and GELU
  outside the kernels.
- **Epilogue**: RMSNorm or no norm, with the modulation as one row per token or as small tables it gathers by row
  index. A projection's bias comes before the gated residual add, so a biased projection runs without the epilogue.

## Configuration

| Setting | Value |
| --- | --- |
| `--tp-size`, `--num-gpus` | SP runs at TP > 1; MiniMax-H3 launches TP8 x CP8 on 64 logical cores |
| LNC | 2, as the MiniMax-H3 environment profile sets it; at any other LNC the plain path runs |
| `tp_sequence_parallel` | on by default; `false` in the pipeline config's `transformer_overrides` turns SP, and with it the kernels, off |
| `fgcc` | on by default; `false` in `transformer_overrides` keeps every SP projection on the plain path |
| `--quantization fp8` (or `--transformer-quantization fp8`) | the MXFP8 kernels and the single-kernel FFN, on Trn3 |
| `SGLANG_NEURON_REQUIRE_NKI_KERNELS=1` | a fallback raises an error instead of running the plain path (a by-design one, such as a non-Neuron platform, does not) |

## Supported configurations

- MiniMax-H3 at TP8 x CP8 and LNC 2: every rank holds 7 attention heads and 1/8 of the FFN.
- The gates take trn2 and Trn3 in BF16, and Trn3 in MXFP8.
- The DiT's transformer blocks. The token refiner runs before the sequence is split, without SP.

## Limitations

- **LNC 2 only.** The kernels split the work over exactly two programs.
- **Weights stay on chip.** A program's share of the weights must fit SBUF for the whole call. Running a larger weight
  in pieces would hide only the first piece behind the gather, so such a projection uses the plain path instead.
- **RMSNorm or no norm in the epilogue.** LayerNorm would need more than the per-row sum of squares the programs
  exchange.
- **Batch 1.** The kernels treat a rank's rows as one sequence, so a batch of several sequences would mix their rows.

## Upstream SGLang interactions

Upstream SGLang's LayerNorm SP (`sglang/srt/layers/layernorm_sp.py`) overlaps the same collectives on CUDA for the
prefill of Qwen3 and Muse Spark. Its column- and row-parallel linears run Torch symmetric memory's
`fused_all_gather_matmul` and `fused_matmul_reduce_scatter`, or for Muse Spark on Blackwell the CUTLASS
`all_gather_matmul` and `matmul_reduce_scatter` in `sglang/kernels/ops/communication/sp_collective_gemm.py`. The FGCC
kernels are their Neuron counterpart. Upstream's fused paths take only unquantized, bias-free BF16 or FP16 linears and
fuse no neighboring op; the FGCC kernels also run MXFP8 and take in the Q/K norm, RoPE and AdaLN.

The plugin uses neither. `--enable-layernorm-sp` belongs to SGLang's LLM runtime and does not reach the diffusion DiT,
where `tp_sequence_parallel` turns SP on. The launch arguments above are SGLang's.

## Implementation

| Module | Role |
| --- | --- |
| `diffusion/kernels/fgcc.py` | the gather, reduce-scatter and single-kernel FFN kernels, BF16 and MXFP8, and their SBUF sizing |
| `diffusion/kernels/flux/adaln_quant.py` | the AdaLN step the reduce-scatter runs as its epilogue |
| `diffusion/models/minimax_h3/minimax_h3_transformer.py` | the DiT block's SP projections, their kernel checks and the fallback |
| `diffusion/models/minimax_h3/sequence_parallel.py` | the plain SP gather and reduce-scatter, and the SP padding |

## Validation

- On CPU: the kernels' planning (the row chunks and tiles of a gather, each program's Q/K/V columns, the MXFP8
  contraction tiles and gathered-slice layout, and the SBUF and PSUM fits), and each rank's SP rows and padding against
  upstream's sequence packing.
- On hardware, every kernel on a TP8 group at LNC 2, BF16 and MXFP8 (Trn3), the reduce-scatter with SP pad rows and
  both epilogues, against the kernel's arithmetic on CPU: a gather must match its error distribution, and a
  reduce-scatter, whose collective adds the ranks' partial sums in its own order, must stay within 1.25x of its error.
  Each graph runs twice and must repeat bit for bit.
- On hardware, an 8-layer DiT under SP, in BF16 (`tiny_sp`) against diffusers' transformer on CPU, and in FP8
  (`tiny_sp_fp8`, the MXFP8 kernels and the single-kernel FFN) against the same transformer with the FP8 emulated, run
  three times and repeating bit for bit; `768p_sp`, all layers in BF16.
- On hardware, `768p_fp8`, the whole pipeline in FP8 against its CPU emulation, and 768p requests end to end, BF16 and
  FP8.
