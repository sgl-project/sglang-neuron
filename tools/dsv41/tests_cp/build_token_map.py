"""Build the Engram compressed token map once on a node (tokenizer-derived, not weights): writes
$DSV41CP_ENGRAM_TOKEN_MAP (required). Needs DSV41_HF_INFERENCE (the checkpoint repository's inference/ directory) and
MODEL_DIR (the tokenizer); tools/dsv41/pd/build_token_map.sh sets them from pd.env."""
import os, sys
import numpy as np
sys.path.insert(0, os.environ["DSV41_HF_INFERENCE"])
import engram as E  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
out = os.environ["DSV41CP_ENGRAM_TOKEN_MAP"]
tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"])
tm, n = E.build_compressed_token_map(tok)
os.makedirs(os.path.dirname(out), exist_ok=True)
np.save(out + ".tmp.npy", np.asarray(tm, dtype=np.int64)); os.replace(out + ".tmp.npy", out)
print(f"TOKEN_MAP_OK {out} entries {len(tm)} compressed vocab {n}")
