#!/bin/bash
# Ergo's inputs, once: the checkpoint from Hugging Face, the weight pack every server loads (pack_model) and, for a
# P/D decode, the expert-TP decode pack (pack_dec). Run it in the image with the models directory mounted. The pack's
# expert workers pass tensors through /dev/shm: start the container with --ipc=host (as examples/README.md does), not
# Docker's default 64 MB /dev/shm.
set -euo pipefail

MODEL_PATH=${MODEL_PATH:-/models/Ergo}
PACK=${PACK:-/models/ergo-pack}
DECODE_PACK=${DECODE_PACK:-/models/ergo-pack-dec}
WORKERS=${WORKERS:-64}

# the MXFP4 checkpoint (~626 GB); Amazon-FMR/Ergo-bf16 packs MXFP8 experts instead
if [ ! -f "$MODEL_PATH/config.json" ]; then
    if command -v hf > /dev/null; then
        hf download Amazon-FMR/Ergo --local-dir "$MODEL_PATH"
    else
        huggingface-cli download Amazon-FMR/Ergo --local-dir "$MODEL_PATH"
    fi
fi
# about 50 s a layer at 64 workers
python3 -m sglang_neuron.models.ergo.pack_model --ckpt "$MODEL_PATH" --out "$PACK" --workers "$WORKERS"
# a byte permutation of the pack that hard-links every unchanged file: only a P/D decode reads it
if [ "${SKIP_DECODE_PACK:-0}" != "1" ]; then
    python3 -m sglang_neuron.models.ergo.pack_dec --src "$PACK" --dst "$DECODE_PACK"
fi
