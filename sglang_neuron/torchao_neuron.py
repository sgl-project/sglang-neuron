# SPDX-License-Identifier: Apache-2.0
"""torchao-neuron's Trainium3 check, kept from importing torch_neuronx.

The Neuron SDK 2.34 torch-neuronx container carries torchao-neuron. Its ``torchao.utils.is_trn3`` imports
``torch_neuronx.utils`` to read the platform target, and torchao's MX formats call it when they import
(``torchao.prototype.mx_formats.kernels``: ``_neuron_kernels_available = is_trn3()``); on a Trainium3 host they then
import torch_neuronx's dynamo backend and NKI operators as well. transformers imports the MX formats with its torchao
quantizer (``transformers.quantizers``, which ``transformers.modeling_utils`` imports), so every process that imports
SGLang would import torch_neuronx, and the Neuron device would be torch's accelerator in SGLang Diffusion's launcher
and in its workers before they are configured: the first device query there starts the runtime on every visible
NeuronCore (``diffusion.neuron_api.keep_runtime_out_of_host_processes``).

:func:`install` replaces ``is_trn3`` with a function that gives torchao's own answer once torch_neuronx is imported,
and False before: torchao's Neuron MX kernels run on torch_neuronx, so a process that has not imported it runs torchao
as a host without Trainium3 does. The plugin uses none of torchao's kernels. The plugin's platform entry point
(``sglang_neuron.activate``) installs it: SGLang calls the entry point while ``import sglang`` runs, before it imports
transformers. A program that imports transformers or diffusers before SGLang calls :func:`install` first.
A torchao whose ``is_trn3`` has another source is left as it is.
"""

from __future__ import annotations

import logging
import sys
from importlib.util import find_spec

logger = logging.getLogger(__name__)

# md5 of the dedented source of torchao.utils.is_trn3 in torchao-neuron 0.18.0+gita7005b97, the Neuron SDK 2.34.0
# container's
IS_TRN3_MD5 = "632d0d8d0dc84ef5824ebfed729d6ed7"


def is_trn3_once_torch_neuronx_is_imported(original):
    """``original`` (torchao's ``is_trn3``) where torch_neuronx is imported; False elsewhere."""

    def is_trn3() -> bool:
        return "torch_neuronx" in sys.modules and original()

    is_trn3.__wrapped__ = original
    is_trn3._sgn_without_torch_neuronx = True
    return is_trn3


def install() -> bool:
    """Replace ``torchao.utils.is_trn3`` (once per process); True when it is replaced or already was, False where
    torchao is not installed or its ``is_trn3`` is not the pinned source (logged)."""
    if find_spec("torchao") is None:
        return False
    import torchao.utils as utils

    current = getattr(utils, "is_trn3", None)
    if current is None:
        return False
    if getattr(current, "_sgn_without_torch_neuronx", False):
        return True
    from sglang_neuron.sglang_patches.source_guard import source_md5

    try:
        md5 = source_md5(current)
    except (OSError, TypeError):
        md5 = ""
    if md5 != IS_TRN3_MD5:
        logger.warning("[neuron] torchao.utils.is_trn3 has source md5 %s, not torchao-neuron's %s: left as it is, so "
                       "an import of torchao's MX formats imports torch_neuronx", md5, IS_TRN3_MD5)
        return False
    utils.is_trn3 = is_trn3_once_torch_neuronx_is_imported(current)
    return True
