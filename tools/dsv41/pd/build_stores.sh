#!/bin/bash
# build_stores.sh [store dir] (decode node): build the decode GK's weight stores from the checkpoint, node-local:
# attn (+ the FP8 attention codes and scales the release reads, attn_fp8), moe, dspark. Weights and everything derived
# from them stay on the node. ~10 min; ~550 GB.
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/node_env.sh decode || exit 1
mkdir -p $TMPDIR
[ -n "${1:-}" ] || pd_require DSV41_STORE || exit 1
S=${1:-$DSV41_STORE}
mkdir -p $S
set -o pipefail
echo "START $(date)"
python -m dsv41gk.store_attn $S/attn --workers 10 || { echo "EXIT=1 attn"; exit 1; }
echo "ATTN_DONE $(date)"
python -m dsv41gk.store_attn_fp8 --store $S || { echo "EXIT=1 attn_fp8"; exit 1; }
echo "ATTN_FP8_DONE $(date)"
python -m dsv41gk.store_moe $S/moe $(seq 0 39) --workers 48 || { echo "EXIT=1 moe"; exit 1; }
echo "MOE_DONE $(date)"
python -m dsv41gk.store_dspark $S/dspark --workers 16 || { echo "EXIT=1 dspark"; exit 1; }
echo "DSPARK_DONE $(date)"
du -sh $S/*
echo "EXIT=0"
