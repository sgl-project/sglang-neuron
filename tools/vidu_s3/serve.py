# SPDX-License-Identifier: Apache-2.0
"""``sglang serve`` for Vidu S3 on Neuron (the realtime Avatar WebSocket among its endpoints).

Two imports of the server fail in the Neuron venv, for code Vidu S3 never runs: the web UI package pulls in another
model's Triton norm kernel (``ImportError: norm_infer``), and other models' realtime adapters, imported by the server
warmup, import Triton norm kernels too. This script stands in for both, then runs ``sglang serve`` with its arguments:

    python tools/vidu_s3/serve.py --model-type diffusion --model-path /models/Vidu-S3 --model-variant avatar-mini \
        --num-gpus 32 --tp-size 8 --sp-degree 4 --ulysses-degree 4 --port 30000
"""

import sys
import types

_webui = types.ModuleType("sglang.multimodal_gen.apps.webui")
_webui.run_sgl_diffusion_webui = lambda *args, **kwargs: None
sys.modules["sglang.multimodal_gen.apps.webui"] = _webui

import sglang.kernels.ops.diffusion as _diffusion_ops  # noqa: E402


def _no_triton(*args, **kwargs):
    raise RuntimeError("Triton diffusion norm kernels are not available on Neuron")


for _name in ("norm_infer", "rms_norm_fn"):
    try:
        getattr(_diffusion_ops, _name)
    except Exception:
        setattr(_diffusion_ops, _name, _no_triton)

if __name__ == "__main__":  # the spawned workers import this module again
    from sglang.cli.main import main

    sys.argv = ["sglang", "serve", *sys.argv[1:]]
    sys.exit(main())
