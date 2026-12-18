# SPDX-License-Identifier: Apache-2.0
"""The NIXL build the plugin runs with (tools/build_nixl.sh): the name of its module and distribution, and where its
LIBFABRIC plugin lies. Standard library only, so a launch rule and the image check read it without importing torch.

Each NIXL build is a package named after its accelerator stack (nixl_cu12, nixl_cu13, nixl_rocm), and the meta package
``nixl`` imports one of them (nixl 1.5.0's nixl/__init__.py): the build of torch's CUDA major when torch has one, and
otherwise the first of nixl_cu13, nixl_cu12 and nixl_rocm that is installed. The patched build links no CUDA, so its
name only decides whether the meta package finds it. ``nixl_cu13`` is found under every torch SGLang-Neuron builds on:
a CUDA 13 torch and a CPU torch, whose ``torch.version.cuda`` is None. tools/build_nixl.sh builds the wheel as
VARIANT=cu13, the name given here."""

import importlib
from pathlib import Path

BACKEND = "nixl_cu13"
"""The module NIXL's meta package imports, and the one the plugin's NIXL hook wraps."""
DISTRIBUTION = "nixl-cu13"
"""The build's distribution, as pip and importlib.metadata name it."""


def api():
    """The build's binding module (``nixl_cu13._api``), whose ``nixlBind`` makes the agents of NIXL's Python API.
    ImportError where the build is not installed."""
    return importlib.import_module(f"{BACKEND}._api")


def plugin_path(origin: str) -> Path:
    """The LIBFABRIC plugin of the build whose package ``__init__`` is at ``origin``: meson-python bundles the build's
    libraries in ``.nixl_cu13.mesonpy.libs`` beside the package."""
    return Path(origin).resolve().parent.parent / f".{BACKEND}.mesonpy.libs" / "plugins" / "libplugin_LIBFABRIC.so"
