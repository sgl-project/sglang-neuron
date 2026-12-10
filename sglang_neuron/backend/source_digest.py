# SPDX-License-Identifier: Apache-2.0
"""What a cache key reads of the plugin's own sources: which files, and what of each.

Two keys read the plugin's sources: the kernel-source stamp of torch-neuronx's compile caches (backend/compile_cache)
and the precompile cache's fingerprint (backend/precompile_cache). Both take from here (a model's own keys, over its
own files, stay the model's):

* ``code_fingerprint``, what of a file counts: a Python source's syntax tree without its docstrings or source positions,
  so a comment, a docstring or a blank line changes no key; any other file, its bytes. An NKI kernel's compiled program
  is keyed the same way: the custom call a graph holds names the kernel by nki's debug-free hash of its compiled IR
  (``{nki_cache}/nki_<version>/<hash>/<kernel>_<hash>.colz``), which a moved line or a comment leaves alone and a
  changed body changes. A string literal other than a docstring is code here (it can be an argument, a name or a mode).
* ``code_bytes``, what a file's *selection* reads: its code without its comments and string literals (a docstring that
  names nki makes no file a kernel source).
* ``HOST_SOURCES``, the plugin's host-side sources, each with its tier and the reason it is there (``host_tier``).
  ``GRAPH``: host code around the scheduler only, which no traced graph runs (so no kernel either); no key reads it.
  ``KERNEL``: code that can shape a graph (its inputs, wrappers, rank layout, compile arguments) but builds no kernel's
  IR; the precompile fingerprint reads it, and the kernel-source import walk stops at it. What such a file decides that
  a graph sees is in the graph's StableHLO or its compile arguments, which torch-neuronx's NEFF key covers.
* ``model_scope``, the served model's sources: a launch serves one model (the catalog's
  ``SGLANG_EXTERNAL_MODEL_PACKAGE``), so an edit to another model's package changes neither key. The scope is the served package, every model package its
  code imports (through any plugin module but the host-side ones), and every plugin file outside a model package. A
  process that serves no catalog model (a test, a tool) reads the whole plugin.

``python -m sglang_neuron.backend.source_digest [--model <package>]`` lists what each key reads, and the host entries
that match no file."""

from __future__ import annotations

import ast
import fnmatch
import functools
import io
import os
import tokenize
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Tuple

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "sglang_neuron"
# the catalog's name of the package a launch serves (models/catalog.MODEL_PACKAGE_ENV; not imported, since the catalog
# imports model modules)
MODEL_PACKAGE_ENV = "SGLANG_EXTERNAL_MODEL_PACKAGE"
# the diffusion runtime's sources, a model family of its own: out of an LLM launch's scope (a diffusion launch names no
# catalog package, so it reads the whole plugin)
DIFFUSION_PACKAGE = "sglang_neuron.diffusion"

GRAPH, KERNEL = "graph", "kernel"
# (pattern under sglang_neuron/, fnmatch's; tier; reason). The first match decides, so the narrower entries come first.
HOST_SOURCES: Tuple[Tuple[str, str, str], ...] = (
    ("disaggregation/*", GRAPH, "the PD KV transfer: its managers, wire formats and pairings"),
    ("speculative/neuron_mtp.py", GRAPH, "the NEURON_MTP worker's host loop and extend switch; its graphs are the "
                                         "model's, traced from the model's sources"),
    ("sglang_patches/nixl_*", GRAPH, "the NIXL transfer's patches"),
    ("sglang_patches/dcp_page_transfer*", GRAPH, "the DCP page transfer between PD peers"),
    ("sglang_patches/kv_cp_scatter*", GRAPH, "the KV scatter between context-parallel peers"),
    ("sglang_patches/pp_decode_stage_transfer*", GRAPH, "the decode's pipeline-stage transfer"),
    ("sglang_patches/prefill_yield*", GRAPH, "the scheduler's prefill yield"),
    ("sglang_patches/decode_radix_mtp*", GRAPH, "the decode's radix tree under MTP"),
    ("sglang_patches/hicache_dcp_mha*", GRAPH, "HiCache's host tier under DCP"),
    ("sglang_patches/scheduler_metrics_rank0*", GRAPH, "the scheduler's metrics"),
    ("parallel/*", KERNEL, "ranks and process groups (a kernel's host wrapper reads its rank here)"),
    ("model_executor/*", KERNEL, "the runtimes and graph runners that build and launch the graphs"),
    ("managers/*", KERNEL, "the scheduler-side managers"),
    ("sglang_patches/*", KERNEL, "SGLang's patches"),
    ("mem_cache/*", KERNEL, "the KV and host pools"),
    ("distributed/*", KERNEL, "the host transports"),
    ("serving_policy.py", KERNEL, "the serving policy"),
    ("platform.py", KERNEL, "SGLang's platform plugin"),
    ("general_plugin.py", KERNEL, "SGLang's general plugin: every model's launch patches"),
    ("env_registry.py", KERNEL, "the environment registry"),
    ("models/catalog.py", KERNEL, "the model table, which imports every model's launch capability"),
    ("backend/precompile_cache.py", KERNEL, "the precompile cache"),
    ("backend/source_digest.py", KERNEL, "this module"),
)


def host_tier(rel: str) -> Optional[str]:
    """The tier (``GRAPH`` or ``KERNEL``) of the plugin file at ``rel`` (posix, under sglang_neuron/), or None."""
    return next((tier for pattern, tier, _ in HOST_SOURCES if fnmatch.fnmatchcase(rel, pattern)), None)


def relative(root: Path, path: Path) -> str:
    """``path`` relative to ``root``/sglang_neuron, posix."""
    return path.relative_to(Path(root) / PACKAGE).as_posix()


def code_bytes(data: bytes) -> bytes:
    """A Python source's code without its comments and string literals; the source itself where it does not
    tokenize."""
    try:
        tokens = [tok for tok in tokenize.tokenize(io.BytesIO(data).readline)
                  if tok.type not in (tokenize.COMMENT, tokenize.STRING, tokenize.ENCODING)
                  and tok.type != getattr(tokenize, "FSTRING_MIDDLE", -1)]
        return tokenize.untokenize(tokens).encode() if tokens else b""
    except (tokenize.TokenError, SyntaxError, IndentationError, ValueError):
        return data


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return tree


def code_fingerprint(path: Path) -> bytes:
    """What of the file at ``path`` a key reads: a Python source's syntax tree without docstrings or positions; any
    other file (or a source that does not parse), its bytes."""
    data = Path(path).read_bytes()
    if Path(path).suffix != ".py":
        return data
    try:
        tree = ast.parse(data, filename=str(path))
    except (SyntaxError, ValueError):
        return data
    return ast.dump(_strip_docstrings(tree), include_attributes=False).encode()


def module_file(root: Path, dotted: str) -> Optional[Path]:
    """The file under ``root`` of the plugin module or package ``dotted``, or None for a module outside the plugin (or
    a name that is not a module)."""
    parts = dotted.split(".")
    if parts[0] != PACKAGE:
        return None
    path = Path(root).joinpath(*parts)
    for candidate in (path / "__init__.py", path.with_suffix(".py")):
        if candidate.is_file():
            return candidate
    return None


def plugin_imports(root: Path, path: Path) -> Iterator[Path]:
    """The files of the plugin modules that the module at ``path`` imports, at module level or inside a function,
    absolutely or relatively. ``from <package> import <name>`` is the submodule ``<name>`` where there is one, and
    otherwise the package's own ``__init__``."""
    parts = path.relative_to(root).with_suffix("").parts
    package = parts[:-1]  # a module's package, and an __init__'s own
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            found = [module_file(root, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > len(package):
                continue
            base = package[:len(package) - node.level + 1] if node.level else ()
            module = ".".join(base + tuple(node.module.split(".") if node.module else ()))
            found = [module_file(root, f"{module}.{alias.name}") or module_file(root, module)
                     for alias in node.names]
        else:
            continue
        yield from (file for file in found if file is not None)


def model_packages(root: Path = PLUGIN_ROOT) -> Dict[str, Path]:
    """Each model package under ``root`` (a catalog model's, and the diffusion runtime's) and its directory."""
    from sglang_neuron.models import catalog

    names = {spec.package for spec in catalog.MODELS.values()} | {DIFFUSION_PACKAGE}
    out = {}
    for name in sorted(names):
        directory = Path(root).joinpath(*name.split("."))
        if (directory / "__init__.py").is_file():
            out[name] = directory
    return out


def served_package(environ: Mapping[str, str] = os.environ) -> Optional[str]:
    """The package this launch serves (``SGLANG_EXTERNAL_MODEL_PACKAGE``), or None."""
    return environ.get(MODEL_PACKAGE_ENV) or None


@functools.lru_cache(maxsize=None)
def _scope_packages(root: Path, served: str) -> Tuple[str, ...]:
    packages = model_packages(root)
    if served not in packages:
        return tuple(packages)

    def package_of(path: Path) -> Optional[str]:
        return next((name for name, d in packages.items() if d in path.parents), None)

    scope = {served}
    todo: List[Path] = sorted(packages[served].rglob("*.py"))
    seen = set(todo)
    while todo:
        for module in plugin_imports(root, todo.pop()):
            if module in seen or host_tier(relative(root, module)) is not None:
                continue
            seen.add(module)
            todo.append(module)
            owner = package_of(module)
            if owner is not None and owner not in scope:
                scope.add(owner)
                for path in sorted(packages[owner].rglob("*.py")):
                    if path not in seen:
                        seen.add(path)
                        todo.append(path)
    return tuple(sorted(scope))


def scope_packages(served: Optional[str], root: Path = PLUGIN_ROOT) -> Tuple[str, ...]:
    """The model packages in ``served``'s scope (module docstring); every one when ``served`` is no model package."""
    root = Path(root).resolve()
    return tuple(model_packages(root)) if not served else _scope_packages(root, served)


def model_scope(served: Optional[str], root: Path = PLUGIN_ROOT) -> Callable[[Path], bool]:
    """Whether a file under ``root`` is in ``served``'s scope: outside every model package, or in one of
    ``scope_packages``."""
    root = Path(root).resolve()
    packages = model_packages(root)
    keep = set(scope_packages(served, root))
    out = [d for name, d in packages.items() if name not in keep]
    return lambda path: not any(d in Path(path).parents for d in out)


def main(argv=None) -> int:
    import argparse

    from sglang_neuron.backend import compile_cache, precompile_cache

    parser = argparse.ArgumentParser(prog="python -m sglang_neuron.backend.source_digest")
    parser.add_argument("--model", default=served_package(),
                        help="the served package (default: $SGLANG_EXTERNAL_MODEL_PACKAGE; none: the whole plugin)")
    parser.add_argument("--files", action="store_true", help="list every file each key reads")
    args = parser.parse_args(argv)
    root = PLUGIN_ROOT
    print(f"served: {args.model or '-'}; model packages in scope: {', '.join(scope_packages(args.model, root))}")
    kernels = compile_cache.kernel_sources(root, served=args.model)
    plugin = precompile_cache.plugin_sources(root, served=args.model)
    print(f"kernel-source stamp: {len(kernels)} files, {compile_cache.kernel_sources_digest(root, served=args.model)}")
    print(f"precompile plugin sources: {len(plugin)} files")
    if args.files:
        for name, files in (("kernel", kernels), ("plugin", plugin)):
            for path in files:
                print(f"  {name} {relative(root, path)}")
    files = [relative(root, p) for p in (root / PACKAGE).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    for pattern, tier, reason in HOST_SOURCES:
        hits = sum(fnmatch.fnmatchcase(rel, pattern) for rel in files)
        print(f"  host {tier:6} {pattern:40} {hits:4} file(s){'  <- matches no file' if not hits else ''}  {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
