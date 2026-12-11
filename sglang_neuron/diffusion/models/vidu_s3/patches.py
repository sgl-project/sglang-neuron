# SPDX-License-Identifier: Apache-2.0
"""Let SGLang's Vidu S3 modules (#55987) run off CUDA: torch RoPE, and a refiner that accepts any device.

``install`` is idempotent and runs before the pipeline loads its components, in every worker: the Neuron
pipeline calls it, and so does the CPU reference run's ``sitecustomize``.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import textwrap

from sglang_neuron.sglang_patches import source_guard

_ROPE_MODULE = "sglang.kernels.ops.attention.vidu_s3_rope"
_REFINER_MODULE = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner"
#: ViduS3DenseRefiner.__init__ at fba287ba.
_REFINER_INIT_MD5 = "0bf2a94ce03c7b217cca340f8cada4e3"
_REFINER_CUDA_CHECK = (
    '    if self.device.type != "cuda":\n'
    '        raise ValueError("Refiner requires a CUDA device")\n'
)
_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    _install_torch_rope()
    _install_refiner_any_device()
    _installed = True


def _install_torch_rope() -> None:
    from sglang_neuron.diffusion.models.vidu_s3 import torch_ops

    rope = importlib.import_module(_ROPE_MODULE)
    for op in (torch_ops.video_rotary, torch_ops.temporal_rotary, torch_ops.apply_rotary):
        setattr(rope, op.__name__, op)
    torch_ops.install()


def _install_refiner_any_device() -> None:
    """Drop the refiner's CUDA-only device check; the rest of its __init__ is device-agnostic."""
    module = importlib.import_module(_REFINER_MODULE)
    cls = module.ViduS3DenseRefiner
    init = cls.__init__
    source_guard.check(init, _REFINER_INIT_MD5, f"{_REFINER_MODULE}.ViduS3DenseRefiner.__init__", __name__)
    source = textwrap.dedent(inspect.getsource(init))
    # Compiled at module level, a zero-argument super() has no __class__ cell.
    for old, new in ((_REFINER_CUDA_CHECK, ""), ("super().__init__()", "super(ViduS3DenseRefiner, self).__init__()")):
        if source.count(old) != 1:
            raise RuntimeError(f"ViduS3DenseRefiner.__init__: {old.strip()!r} occurs {source.count(old)} times")
        source = source.replace(old, new)
    namespace: dict = {}
    exec(compile(source, inspect.getsourcefile(init), "exec"), vars(sys.modules[_REFINER_MODULE]), namespace)
    cls.__init__ = namespace["__init__"]
