#!/bin/bash
# Ergo, prefill/decode on two trn3 nodes: the DECODE server, 128 ranks, 8 cache slots of 128K tokens, its routed
# experts expert-TP from the decode pack (prepare_checkpoint.sh). Run it inside the image on the decode node.
set -euo pipefail

MODEL_PATH=${MODEL_PATH:-/models/Ergo}
PACK=${PACK:-/models/ergo-pack}
DECODE_PACK=${DECODE_PACK:-/models/ergo-pack-dec}
HOST=${HOST:?set HOST to an address of this node that the other node and the balancer reach}
PORT=${PORT:-30000}
# a persistent compile cache: the same path on every start, one directory per image version and node role
CACHE_DIR=${CACHE_DIR:-/cache}
export TORCH_NEURONX_NEFF_CACHE_DIR=$CACHE_DIR/neff TORCH_NEURONX_HLO_CACHE_DIR=$CACHE_DIR/hlo \
    NKI_COMPILE_CACHE_URL=$CACHE_DIR/nki
export SGLANG_NEURON_ERGO_PACK=$PACK SGLANG_NEURON_ERGO_DECODE_PACK=$DECODE_PACK
# the KV moves over EFA with LIBFABRIC; the patched NIXL's unsolicited write receive keeps long transfers alive
export SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC NIXL_LIBFABRIC_EFA_UNSOLICITED_WRITE_RECV=1
# 128 ranks x 16 EFA rails would drain the huge pages; one host thread a rank keeps the launches fast
export FI_EFA_USE_HUGE_PAGE=0 FI_EFA_USE_DEVICE_RDMA=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

exec python3 -m sglang.launch_server --model-path "$MODEL_PATH" \
    --disaggregation-mode decode --disaggregation-transfer-backend nixl \
    --tp-size 128 --max-running-requests 8 --context-length 131072 \
    --host "$HOST" --port "$PORT" "$@"
