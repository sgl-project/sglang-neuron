# SPDX-License-Identifier: Apache-2.0
"""The NIXL backend module the installed NIXL meta package loads (``nixl_cu13`` in the image)."""

import importlib.util

# the meta package's order when no CUDA stack is detected (nixl/__init__.py _load_cuda_backend)
_FALLBACK_BACKENDS = ("nixl_cu13", "nixl_cu12")


def nixl_backend_module(cuda_version=None) -> str:
    """The module NIXL's meta package imports: ``nixl_cu<N>`` for the CUDA major of the torch it runs with, and for a
    torch without CUDA (the Neuron SDK 2.34 container's CPU build) the first installed of nixl_cu13 and nixl_cu12, as
    the meta package itself falls back. ``cuda_version``: torch.version.cuda, read here when None."""
    if cuda_version is None:
        import torch

        cuda_version = torch.version.cuda
    if cuda_version:
        return f"nixl_cu{str(cuda_version).split('.')[0]}"
    for name in _FALLBACK_BACKENDS:
        if importlib.util.find_spec(name) is not None:
            return name
    return _FALLBACK_BACKENDS[0]
