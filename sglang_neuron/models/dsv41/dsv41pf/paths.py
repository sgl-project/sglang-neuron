"""paths.py: where a node keeps what the DeepSeek-V4.1 engines read. Every location comes from the environment
(tools/dsv41/pd/pd.env exports them); there is no built-in machine path, an unset variable is an error that names it.

  MODEL_DIR (or DSV41_MODEL)  the checkpoint directory
  DSV41_STORE                 the decode GK's weight stores (attn, attn_fp8, moe, dspark) and the Engram token map
  DSV41_HF_INFERENCE          the checkpoint repository's inference/ directory (config.json, model.py, engram.py)
  DSV41_REF                   the directory of the pure-torch kernel.py that inference/model.py imports on the host

The same file is in each of the four packages (dsv41gk, dsv41cp, dsv41pf, dsv41serve), so none needs another."""
import os


def env_path(name: str, *alternatives: str) -> str:
    """The value of the first set variable of ``name`` / ``alternatives``; RuntimeError naming them when none is."""
    names = (name,) + alternatives
    for n in names:
        value = os.environ.get(n, "")
        if value:
            return value
    raise RuntimeError(f"DSv4.1: the environment variable {' or '.join(names)} is not set (tools/dsv41/pd/pd.env; "
                       "tools/dsv41/README.md, Prerequisites)")


def model_dir() -> str:
    return env_path("DSV41_MODEL", "MODEL_DIR")


def store() -> str:
    return env_path("DSV41_STORE")


def hf_inference() -> str:
    return env_path("DSV41_HF_INFERENCE")


def ref_dir() -> str:
    return env_path("DSV41_REF")
