# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's device graphs: compiled while the model warms up, refused once it serves.

Neuron graphs are static: a request of a shape no graph was compiled for would compile one (minutes for the DiT's)
while the server holds every other request. So the model compiles and runs every graph of the shapes it serves at
load (:meth:`NeuronMagi2Model.warmup`), then :func:`freeze` turns a request that needs a new graph into an error, and
a new input shape of a compiled graph (a torch.compile recompile) into an error too.
``MAGI2_COMPILE_AFTER_WARMUP=1`` lets such a request compile instead (development).
"""

from __future__ import annotations

import os

_FROZEN = False


def frozen() -> bool:
    return _FROZEN and os.environ.get("MAGI2_COMPILE_AFTER_WARMUP", "0") != "1"


def freeze() -> None:
    """After the warmup: no new graph, no recompile of a graph."""
    global _FROZEN
    _FROZEN = True
    if frozen():
        import torch

        torch.compiler.set_stance("fail_on_recompile")


def compile_graph(fn, compiler_args, what: str):
    """``fn`` compiled (compile_backend.compile_graph), or a ValueError after :func:`freeze`; ``what`` names the graph
    and its shape for that error."""
    if frozen():
        raise ValueError(f"MAGI-2 on Neuron: this request needs the {what}, which the warmup did not compile (a "
                         f"server compiles no graph while it serves: warm the shape with MAGI2_WARMUP)")
    from sglang_neuron.diffusion.compile_backend import compile_graph as compile_now

    return compile_now(fn, compiler_args)
