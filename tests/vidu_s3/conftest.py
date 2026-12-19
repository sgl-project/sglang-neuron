# SPDX-License-Identifier: Apache-2.0
"""Host-only (CPU) checks of the Vidu S3 plugin pieces against upstream SGLang.

    TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=<sglang>/python:<sglang-neuron> python -m pytest tests/vidu_s3
"""

from __future__ import annotations

import os
import socket

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
