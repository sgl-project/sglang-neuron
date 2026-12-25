# Muse-Glimmer on Neuron

`MuseGlimmerForConditionalGeneration` (Muse-Glimmer-30B) runs text only on the [runtime](../design/runtime.md) in
bf16, as an aggregated server. The host is `sglang_neuron/models/muse_glimmer/sglang_model.py` and the graphs are
`sglang_neuron/models/muse_glimmer/graph.py`. The host reads none of the vision tower's weights, so a launch takes
`--language-model-only`, which makes SGLang refuse image and video input.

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

## Serving

Aggregated, on two Trn3 chips (`--tp-size 8`), with the flags it was tested with:

```bash
SGLANG_NEURON_MUSE_GLIMMER_TKG_ATTN=1 SGLANG_NEURON_MULTI_REQ_PREFILL=1 SGLANG_NEURON_FRESH_PREFILL_TABLE=1 \
SGLANG_NEURON_DECODE_CONTEXTS=512 \
python3 -m sglang.launch_server --model-path /models/Muse-Glimmer-30B --language-model-only --tp-size 8 \
  --context-length 4096 --chunked-prefill-size 1024 --max-running-requests 40 --cuda-graph-bs-decode 40 \
  --max-total-tokens 16384 --mem-fraction-static 0.6 --disable-radix-cache \
  --host 127.0.0.1 --port 30000
```

## What a launch refuses

- a launch without `--language-model-only`;
- a dtype other than bf16, a quantized checkpoint, tied word embeddings, expert parallelism;
- layer kinds other than sliding and full attention, or more than one RoPE theta;
- `SGLANG_NEURON_MUSE_GLIMMER_TKG_ATTN=1` with more than one KV head a rank.
