#!/bin/bash
# build_token_map.sh (prefill node, once): the Engram compressed-token map, derived from the tokenizer (not from the
# weights), written to $DSV41CP_ENGRAM_TOKEN_MAP (pd.env). ~1 min. Expected: 129280 entries, compressed vocabulary 99092.
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/node_env.sh prefill || exit 1
mkdir -p $TMPDIR
pd_require DSV41CP_ENGRAM_TOKEN_MAP MODEL_DIR || exit 1
mkdir -p $(dirname $DSV41CP_ENGRAM_TOKEN_MAP)
python $HERE/../tests_cp/build_token_map.py && md5sum $DSV41CP_ENGRAM_TOKEN_MAP
