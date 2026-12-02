#!/bin/bash
# Ergo on one trn3.48xlarge, aggregated (prefill and decode in one server): 128 ranks at one rank per physical
# NeuronCore, 4 cache slots of 128K tokens, the chunk-keyed prefix cache. The weights come from the pack
# (prepare_checkpoint.sh); the checkpoint gives the config and the tokenizer.
set -euo pipefail

MODEL_PATH=${MODEL_PATH:-/models/Ergo}
PACK=${PACK:-/models/ergo-pack}
# 127.0.0.1: clients in this container only. For clients elsewhere, publish the port (docker run -p
# 127.0.0.1:30000:30000, or an address only they reach) and set HOST=0.0.0.0, as the container guide does.
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-30000}
# a persistent compile cache: the same path on every start, one directory per image version and node role
CACHE_DIR=${CACHE_DIR:-/cache}
export TORCH_NEURONX_NEFF_CACHE_DIR=$CACHE_DIR/neff TORCH_NEURONX_HLO_CACHE_DIR=$CACHE_DIR/hlo \
    NKI_COMPILE_CACHE_URL=$CACHE_DIR/nki
export SGLANG_NEURON_ERGO_PACK=$PACK

exec python3 -m sglang.launch_server --model-path "$MODEL_PATH" \
    --tp-size 128 --chunked-prefill-size 16384 --radix-cache-backend neuron-chunk \
    --max-running-requests 4 --context-length 131072 \
    --host "$HOST" --port "$PORT" "$@"
