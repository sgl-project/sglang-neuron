# SPDX-License-Identifier: Apache-2.0
"""Put this directory on PYTHONPATH to run SGLang's Vidu S3 Mini on GPU from the BF16 export (``backbone/bf16``).

SGLang loads Mini only from its INT8 export (``--component-precisions ... bf16`` dequantizes that one); the Hub
repository also ships the unquantized backbone. With ``VIDU_MINI_BACKBONE=bf16`` this resolves that export, accepts
it, and builds the backbone with its ``gemm_backend: bf16`` (``ViduS3DenseBackbone`` takes it; SGLang's loader does
not pass it). The same three changes the Neuron plugin makes (``vidu_s3/pro_bf16.py``), for the GPU reference run.
Every process (the workers too) installs them when the modules are imported. The refiner has no BF16 export.
"""

import functools
import importlib.abc
import importlib.util
import json
import os
import sys
from pathlib import Path

_WEIGHTS = "sglang.multimodal_gen.runtime.loader.vidu_s3_weights"
_MINI = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini"


def _patch_weights(weights):
    validate = weights._validate_export

    def _validate_export(directory, task, kind):
        config = json.loads((Path(directory) / "config.json").read_text())
        if kind == "mini" and config.get("gemm_backend") == "bf16":
            manifest = json.loads((Path(directory) / "export_manifest.json").read_text())
            if manifest.get("kind") != "mini" or manifest.get("gemm_backend") != "bf16" or manifest.get("task") != task:
                raise ValueError(f"{directory}: expected a BF16 {task} mini export")
            for name in weights._export_shards(Path(directory), manifest):
                if not (Path(directory) / name).is_file():
                    raise FileNotFoundError(Path(directory) / name)
            return
        validate(directory, task, kind)

    weights._validate_export = _validate_export
    checkpoint = weights.ViduS3Checkpoint
    from_snapshot = checkpoint.from_snapshot.__func__

    def _from_snapshot(cls, root, model_variant, *, backbone=None, refiner=None):
        if backbone is None and model_variant.endswith("-mini") and os.environ.get("VIDU_MINI_BACKBONE") == "bf16":
            backbone = Path(root) / weights._partition_folder(Path(root), model_variant) / "backbone" / "bf16"
        return from_snapshot(cls, root, model_variant, backbone=backbone, refiner=refiner)

    checkpoint.from_snapshot = classmethod(_from_snapshot)


def _patch_mini(mini):
    init = mini.ViduS3DenseBackbone.__init__

    @functools.wraps(init)
    def __init__(self, *args, gemm_backend=None, path=None, **kwargs):
        if gemm_backend is None and path is not None:
            gemm_backend = json.loads((Path(path) / "config.json").read_text()).get("gemm_backend")
        init(self, *args, gemm_backend=gemm_backend, path=path, **kwargs)
        if (os.environ.get("VIDU_MINI_REUSE_SOURCE_KV") == "1" and kwargs.get("reuse_editing_source_kv")
                and self.task == "editing" and len(self.timesteps) > 2):
            # SGLang keeps the Editing source frames' per-layer K/V across a window's steps only with the INT8
            # backend; those frames attend to themselves at t=0 whatever the weights, so BF16 can keep them too.
            self.reuse_editing_source_kv = True

    mini.ViduS3DenseBackbone.__init__ = __init__


_PATCHES = {_WEIGHTS: _patch_weights, _MINI: _patch_mini}


class _AfterImport(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        patch = _PATCHES.pop(name, None)
        if patch is None:
            return None
        if not _PATCHES:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        exec_module = spec.loader.exec_module

        def run(module):
            exec_module(module)
            patch(module)

        spec.loader.exec_module = run
        return spec


sys.meta_path.insert(0, _AfterImport())
