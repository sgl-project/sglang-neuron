"""The checkpoint directory SGLang serves DeepSeek-V4.1-Flash from on the GK (python -m dsv41serve.shim <dir>).

SGLang reads only configs and the tokenizer from it; the weights come from the dsv41 store (model.py). It holds:
- config.json: a small Llama-type config naming the architecture DSV41GKForCausalLM (the sglang-neuron catalog entry
  that builds dsv41serve's host), the model's vocabulary, special ids and context; one layer of one KV head, so the
  pool SGLang builds (and nothing reads) is a few MB. SGLang's own V4.1 path is never entered;
- the model repo's tokenizer files (symlinks);
- chat_template.jinja: the model repo's template with thinking OFF unless the request asks for it
  (chat_template_kwargs thinking_mode="thinking" or enable_thinking=true);
- model.safetensors: one placeholder tensor, so SGLang's loader finds a checkpoint (its iterator is left unread).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dsv41serve import paths as _paths

MODEL = _paths.model_dir()
THINKING_OFF = ("{#- dsv41serve: thinking off by default (the request turns it on: thinking_mode=\"thinking\" or "
                "enable_thinking=true) -#}\n"
                "{%- if thinking_mode is not defined and (enable_thinking is not defined or enable_thinking is none) -%}"
                "{%- set thinking_mode = \"chat\" -%}{%- endif -%}\n")


def chat_template(model: str = MODEL) -> str:
    return THINKING_OFF + Path(model, "chat_template.jinja").read_text()


def build(out: str, model: str = MODEL, ctx: int = 16384) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src = json.loads(Path(model, "config.json").read_text())
    text = src.get("text_config", src)
    config = {
        "architectures": ["DSV41GKForCausalLM"],
        "model_type": "llama",
        "torch_dtype": "bfloat16",
        "vocab_size": int(text["vocab_size"]),
        "hidden_size": 4096,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "max_position_embeddings": int(ctx),
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "bos_token_id": src.get("bos_token_id", 0),
        "eos_token_id": src.get("eos_token_id", 1),
        "pad_token_id": src.get("pad_token_id", 2),
        # SGLang's DSPARK resolution reads these from the draft config (--speculative-draft-model-path = this dir): the
        # block of 5 drafts, the Markov head's rank, the noise token. The capture layer (0, the shim's one layer) is
        # unused: the GK feeds its drafter from target layers 37-39 itself
        "dspark_block_size": int(text.get("dspark_block_size", 5)),
        "dspark_markov_rank": int(text.get("dspark_markov_rank", 256)),
        "dspark_noise_token_id": int(text.get("dspark_noise_token_id", 128799)),
        "dspark_target_layer_ids": [0],
        "dsv41_source_model": str(model),
        "dsv41_slot_positions": int(ctx),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        link = out / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path(model, name))
    (out / "chat_template.jinja").write_text(chat_template(model))
    weights = out / "model.safetensors"
    if not weights.exists():
        import torch
        from safetensors.torch import save_file

        save_file({"dsv41_placeholder": torch.zeros(1, dtype=torch.bfloat16)}, str(weights))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--ctx", type=int, default=int(os.environ.get("DSV41_CTX", "16384")))
    a = ap.parse_args()
    print(build(a.out, a.model, a.ctx))
