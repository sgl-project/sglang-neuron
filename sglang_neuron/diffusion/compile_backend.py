# SPDX-License-Identifier: Apache-2.0
"""torch.compile backend for the torch-neuronx runtime that honors per-graph compiler flags.

The plugin's compile sites pass ``options={"model_name": ..., "compiler_args": [...]}``.
torch-neuronx's ``neuron`` backend reads only ``model_name``; its graph compiler takes neuronx-cc flags from the environment
(``NEURON_CC_FLAGS``, and ``NEURON_COMPILER_OPT_LEVEL`` with default ``-O2``) when the
graph is handed to ``torch_neuronx._C.compile_graph``; the env profiles' launch
``NEURON_CC_FLAGS`` carry ``-O1``, which overrides that default (see :func:`compiler_env`).
That hand-off runs synchronously inside the backend call (AOTAutograd compiles the forward
graph eagerly), so this backend sets both variables for the duration of the call and then
restores them. torch-neuronx has no per-graph compiler-flag option, so the wrapper lives in
the plugin.

Setting ``os.environ`` is process-wide, so this is not thread-safe: a compile on another
thread during the call would see these flags. That does not happen here: a worker calls its
compiled graphs from one thread (the pipeline's forward), and each graph compiles inside its
first call, so two compiles never overlap in one process.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shlex

BACKEND_NAME = "sglang_neuron"
#: The -O level of the env profiles' launch NEURON_CC_FLAGS (``DiffusionEnvProfile``,
#: "-O1 --hbm-scratchpad-page-size=2048"), which torch-neuronx places right after
#: NEURON_COMPILER_OPT_LEVEL on every graph's command line. A graph's own level is appended only
#: when it differs, so -O1 graphs keep their command line and cached NEFFs.
logger = logging.getLogger(__name__)
_DEFAULT_OPT_LEVEL = "-O1"
_registered = False


def split_compiler_args(compiler_args) -> tuple[str, str | None]:
    """``["-O1", "--foo=1"]`` -> ``("--foo=1", "-O1")``: flags, and the last ``-O`` level."""
    if isinstance(compiler_args, str):
        compiler_args = shlex.split(compiler_args)
    flags: list[str] = []
    opt_level = None
    for arg in compiler_args:
        if arg in ("-O1", "-O2", "-O3"):
            opt_level = arg
        else:
            flags.append(arg)
    return shlex.join(flags), opt_level


def compiler_env(compiler_args) -> dict[str, str | None]:
    """The ``NEURON_CC_FLAGS`` / ``NEURON_COMPILER_OPT_LEVEL`` a graph compiles under.

    torch-neuronx's neuronx-cc command line is ``NEURON_COMPILER_OPT_LEVEL``, then the
    ``NEURON_CC_FLAGS`` the process had at launch (the env profile's, which carry ``-O1``), then
    torch-neuronx's own flags, then ``NEURON_CC_FLAGS`` as this call sets it. The last ``-O`` wins,
    so a graph's own level applies only from the end of its flags; an ``-O1`` graph's flags are
    left as they are.
    """
    flags, opt_level = split_compiler_args(compiler_args)
    if opt_level not in (None, _DEFAULT_OPT_LEVEL):
        flags = f"{flags} {opt_level}".strip()
    return {"NEURON_CC_FLAGS": flags, "NEURON_COMPILER_OPT_LEVEL": opt_level}


@contextlib.contextmanager
def _env(**values: str | None):
    saved = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                continue
            os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def register() -> str:
    """Register the backend with Dynamo once and return its name."""
    global _registered
    if _registered:
        return BACKEND_NAME

    from torch._dynamo import register_backend

    from sglang_neuron.diffusion.neuron_api import neuron_dynamo_backend

    neuron_backend = neuron_dynamo_backend()
    _install_location_free_keys()

    def backend(gm, example_inputs, *, options=None, mode="default"):
        options = dict(options or {})
        compiler_args = options.pop("compiler_args", None)
        isolate = options.pop("isolate", None)

        def compile_one(module, inputs):
            if compiler_args is None:
                return neuron_backend(module, inputs, options=options, mode=mode)
            with _env(**compiler_env(compiler_args)):
                return neuron_backend(module, inputs, options=options, mode=mode)

        if isolate:
            return _split_and_compile(gm, tuple(isolate), compile_one)
        return compile_one(gm, example_inputs)

    register_backend(compiler_fn=backend, name=BACKEND_NAME)
    _registered = True
    return BACKEND_NAME


def _install_location_free_keys() -> None:
    """``SGLANG_NEURON_NEFF_KEY_NO_LOC=1`` (development): graphs go to neuronx-cc without their source locations.

    torch-neuronx keys a NEFF (in memory and on disk) by the graph's MLIR bytecode, which carries each op's Python
    ``file:line``; any edit that moves a traced line, even a comment above it, then recompiles every graph through it.
    Stripping the locations before serialization keys a NEFF by its computation only. The keys differ from those of a
    cache built with locations, so use it with a cache of its own; compiler messages and profiles lose the source
    lines."""
    if os.environ.get("SGLANG_NEURON_NEFF_KEY_NO_LOC") != "1":
        return
    from torch_neuronx.neuron_dynamo_backend import compile as neuron_compile

    serialize = neuron_compile._serialize_mlir_module
    if getattr(serialize, "_vidu_no_loc", False):
        return

    def serialize_without_locations(mlir, *, use_tensorizer: bool = False) -> bytes:
        neuron_compile.run_pipeline_with_repro_report(
            mlir, "builtin.module(strip-debuginfo)", "Stripping source locations")
        return serialize(mlir, use_tensorizer=use_tensorizer)

    serialize_without_locations._vidu_no_loc = True
    neuron_compile._serialize_mlir_module = serialize_without_locations


def compile_graph(fn, compiler_args, *, isolate=None):
    """``fn`` compiled whole, at fixed shapes, by this backend with neuronx-cc ``compiler_args``.

    ``isolate``: source file names; the ops traced from them (any frame of their stack) run as graphs of their own
    between the parts of ``fn`` before and after them (see ``_split_and_compile``)."""
    import torch

    options = {"compiler_args": list(compiler_args)}
    if isolate:
        options["isolate"] = tuple(isolate)
    return torch.compile(
        fn,
        backend=register(),
        options=options,
        fullgraph=True,
        dynamic=False,
    )


def _isolated(node, files) -> bool:
    """Whether ``node`` was traced from one of ``files`` (any frame of its stack); ``file:line`` names one line."""
    trace = node.meta.get("stack_trace") or ""
    return any((f'{name.split(":")[0]}", line {name.split(":")[1]},' if ":" in name else f'{name}"') in trace
               for name in files)


def _split_and_compile(gm, files, compile_one):
    """``gm`` as consecutive graphs: each run of nodes traced from ``files`` is a graph of its own, and so is each run
    of the other nodes around them, in the traced order.

    What it is for: bisecting a graph that neuronx-cc compiles wrong. The parts compile separately, each at its
    first call on the tensors it is called with, and with the LazyGraph debug switches below one part can run op by
    op or be compared with op-by-op execution (how Vidu Pro's corrupted MoE block was traced to the slice assignment
    padding of its reduce-scatter, pro_bf16.reduce_scatter_sequence)."""
    import operator

    import torch
    from torch.fx.passes.split_module import split_module

    part, current, previous = {}, 0, None
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output", "get_attr"):
            continue
        # an element of a multi-output node (a tuple a kernel returns) goes with it; a slice of a tensor is an op of
        # its own, of the code that slices it (a reduce-scatter's per-rank copies of the MoE output, 64 of them a
        # block, each counted as the MoE's cut its graph into 67 parts)
        source = node
        if node.target is operator.getitem and isinstance(node.args[0], torch.fx.Node):
            if isinstance(node.args[0].meta.get("example_value"), (tuple, list)):
                source = node.args[0]
        # a node with no stack (a size, a constant Dynamo made) stays in the current part
        flag = _isolated(source, files) if source.meta.get("stack_trace") else previous
        if previous is not None and flag != previous:
            current += 1
        part[node] = current
        previous = flag
    # VIDU_ISOLATE_MERGE (debug, to bisect): "post" joins each part after an isolated one to it, "pre" each part
    # before one, so the isolated nodes share a graph with one side of the rest only
    merge = os.environ.get("VIDU_ISOLATE_MERGE")
    if merge in ("pre", "post") and current > 0:
        flags = {}
        for node, index in part.items():
            source = node
            if node.target is operator.getitem and isinstance(node.args[0], torch.fx.Node):
                if isinstance(node.args[0].meta.get("example_value"), (tuple, list)):
                    source = node.args[0]
            if source.meta.get("stack_trace"):
                flags.setdefault(index, _isolated(source, files))
        isolated = {index for index, flag in flags.items() if flag}
        joined = {i: (i - 1 if merge == "post" and i - 1 in isolated else i + 1 if merge == "pre" and i + 1 in isolated
                      else i) for i in range(current + 1)}
        order = sorted(set(joined.values()))
        part = {node: order.index(joined[index]) for node, index in part.items()}
        current = len(order) - 1
    logger.info("[neuron] isolate %s: %d parts of %d nodes", ",".join(files), current + 1, len(part))
    if os.environ.get("VIDU_ISOLATE_DEBUG") == "1" and current > 2 and os.environ.get("RANK", "0") in ("0", ""):
        # each part's first nodes and their innermost frame, to see what interleaves with the isolated runs
        shown = {}
        for node, index in part.items():
            if len(shown.setdefault(index, [])) < 3:
                frames = (node.meta.get("stack_trace") or "").strip().splitlines()
                where = next((line.strip() for line in reversed(frames) if line.strip().startswith("File")), "-")
                shown[index].append(f"{node.name}@{where[-90:]}")
        for index, names in shown.items():
            logger.info("[neuron] isolate part %d: %s", index, " | ".join(names))
    if current == 0:
        graph = _LazyGraph(gm, compile_one)
        graph.label = "whole"
        return graph
    split = split_module(gm, None, lambda node: part[node], keep_original_order=True)
    for name, child in list(split.named_children()):
        # the backend takes graphs with tuple outputs; a part with one output returns it bare
        output = next(node for node in child.graph.nodes if node.op == "output")
        single = not isinstance(output.args[0], (tuple, list))
        if single:
            output.args = ((output.args[0],),)
            child.recompile()
        graph = _LazyGraph(child, compile_one, single)
        graph.label = name
        setattr(split, name, graph)
    return split


def _lazy_graph_class():
    import torch

    class LazyGraph(torch.nn.Module):
        """``module`` compiled at its first call."""

        def __init__(self, module, compile_one, single=False):
            super().__init__()
            self.module = module
            self.compile_one = compile_one
            self.single = single
            self.compiled = None
            self.label = "-"

        def forward(self, *args):
            # VIDU_ISOLATE_EAGER=1 / VIDU_ISOLATE_EAGER_PARTS=submod_2,... (debug): these parts run op by op instead
            # of compiled, to bisect which part's compiled graph is wrong (each part's label is its split name)
            if os.environ.get("VIDU_ISOLATE_EAGER") == "1" or self.label in os.environ.get(
                    "VIDU_ISOLATE_EAGER_PARTS", "").split(","):
                out = self.module(*args)
                return out[0] if self.single else out
            if self.compiled is None:
                self.compiled = self.compile_one(self.module, list(args))
            # VIDU_ISOLATE_CHECK=N / VIDU_ISOLATE_CHECK_EVERY=K (debug): the first N calls (and every K-th) compared
            # with the part run op by op on copies of the same inputs: outputs, and the inputs it writes in place
            calls = getattr(self, "calls", 0)
            self.calls = calls + 1
            every = int(os.environ.get("VIDU_ISOLATE_CHECK_EVERY", "0"))
            check = calls < int(os.environ.get("VIDU_ISOLATE_CHECK", "0")) or (every and calls % every == 0)
            if check:
                cloned = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
                expect = self.module(*cloned)
            out = self.compiled(*args)
            if check:
                _compare(self.label, calls, out, expect, args, cloned)
            return out[0] if self.single else out

    return LazyGraph


def _compare(label, call, out, expect, args, cloned):
    import torch

    def rel(got, want):
        g, w = got.detach().float().cpu(), want.detach().float().cpu()
        return ((g - w).norm() / w.norm().clamp_min(1e-9)).item()

    rank = os.environ.get("RANK", "?")
    errors = [f"{tuple(got.shape)}:{rel(got, want):.4f}" for got, want in zip(out, expect)
              if isinstance(got, torch.Tensor) and got.is_floating_point() and got.numel()]
    logger.warning("[neuron] check %s call %d rank %s: %s", label, call, rank, " ".join(errors))
    for index, (arg, clone) in enumerate(zip(args, cloned)):
        if isinstance(arg, torch.Tensor) and arg.numel() and not torch.equal(arg, clone):
            logger.warning("[neuron] check %s call %d rank %s: input %d %s written differently: %.4f", label, call,
                           rank, index, tuple(arg.shape), rel(arg, clone))


def _LazyGraph(module, compile_one, single=False):  # noqa: N802 - a class built on first use (torch imports lazily)
    global _LAZY
    if _LAZY is None:
        _LAZY = _lazy_graph_class()
    return _LAZY(module, compile_one, single)


_LAZY = None
