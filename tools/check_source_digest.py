# SPDX-License-Identifier: Apache-2.0
"""Check what the cache keys read of the plugin's sources (backend/source_digest), on a copy of this checkout.

For each edit, whether the kernel-source stamp (backend/compile_cache) and the precompile cache's plugin-source digest
(backend/precompile_cache) change, as the served model's scope and the host tiers say they should:

* a comment, a docstring or a blank line in a kernel source changes neither;
* a kernel source's code changes both;
* another model package's code changes neither (served: a model whose scope leaves it out);
* a host-only file (``GRAPH``) changes neither; a ``KERNEL``-tier host file changes the precompile digest only.

    PYTHONPATH=. python tools/check_source_digest.py"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from sglang_neuron.backend import compile_cache, precompile_cache, source_digest

REPO = source_digest.PLUGIN_ROOT


def digests(root: Path, served):
    import hashlib

    plugin = hashlib.sha256()
    for path in precompile_cache.plugin_sources(root, served):
        plugin.update(source_digest.relative(root, path).encode() + b"\0")
        plugin.update(hashlib.sha256(source_digest.code_fingerprint(path)).digest())
    return compile_cache.kernel_sources_digest(root, libraries=["-"], served=served), plugin.hexdigest()


def first(root: Path, files, rule) -> Path:
    found = next((p for p in files if rule(p)), None)
    if found is None:
        raise SystemExit("no file to edit for a case: the checkout has changed shape")
    return found


def main() -> int:
    packages = source_digest.model_packages(REPO)
    tmp = Path(tempfile.mkdtemp(prefix="source_digest_")).resolve()
    try:
        root = tmp / "repo"
        shutil.copytree(REPO / source_digest.PACKAGE, root / source_digest.PACKAGE,
                        ignore=shutil.ignore_patterns("__pycache__"))
        # a served model whose scope leaves out at least one other model package
        served = next(name for name in sorted(packages, key=lambda n: n == source_digest.DIFFUSION_PACKAGE)
                      if len(source_digest.scope_packages(name, root)) < len(packages))
        out = next(name for name in packages if name not in source_digest.scope_packages(served, root))
        kernels = [p for p in compile_cache.kernel_sources(root, served=served) if p.suffix == ".py"]
        own = root / packages[served].relative_to(REPO)
        kernels.sort(key=lambda p: own not in p.parents)
        kernel = first(root, kernels, lambda p: source_digest.host_tier(source_digest.relative(root, p)) is None
                       and b"def " in p.read_bytes())
        other = first(root, sorted((root / packages[out].relative_to(REPO)).rglob("*.py")),
                      lambda p: p.stat().st_size > 0)
        graph_host = first(root, sorted((root / source_digest.PACKAGE).rglob("*.py")),
                           lambda p: source_digest.host_tier(source_digest.relative(root, p)) == source_digest.GRAPH)
        kernel_host = first(root, sorted((root / source_digest.PACKAGE).rglob("*.py")),
                            lambda p: source_digest.host_tier(source_digest.relative(root, p)) == source_digest.KERNEL
                            and p not in kernels)
        cases = (
            ("comment, docstring, blank lines in a kernel source", kernel,
             lambda s: ("# a comment\n\n\n"
                        + s.replace('"""', '"""Edited. ', 1).replace("\ndef ", "\n# moved\n\ndef ", 1)),
             (False, False)),
            ("code of a kernel source", kernel, lambda s: s + "\n_SOURCE_DIGEST_PROBE = 1\n", (True, True)),
            (f"code of another model ({out})", other, lambda s: s + "\n_SOURCE_DIGEST_PROBE = 1\n", (False, False)),
            ("code of a host-only file", graph_host, lambda s: s + "\n_SOURCE_DIGEST_PROBE = 1\n", (False, False)),
            ("code of a kernel-tier host file", kernel_host, lambda s: s + "\n_SOURCE_DIGEST_PROBE = 1\n",
             (False, True)),
        )
        base = digests(root, served)
        print(f"served {served}; scope {', '.join(source_digest.scope_packages(served, root))}")
        failed = 0
        for name, path, edit, expected in cases:
            text = path.read_text()
            path.write_text(edit(text))
            source_digest._scope_packages.cache_clear()
            now = digests(root, served)
            path.write_text(text)
            changed = tuple(a != b for a, b in zip(base, now))
            ok = changed == expected
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name} ({source_digest.relative(root, path)}): kernel stamp "
                  f"{'changed' if changed[0] else 'same'}, precompile {'changed' if changed[1] else 'same'}")
        return 1 if failed else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
