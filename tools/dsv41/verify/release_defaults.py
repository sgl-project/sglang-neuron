"""release_defaults.py: the release switches whose values became code defaults in this checkout, and the check that
the checkout's model code is the release sources with exactly those defaults changed.

    python tools/dsv41/verify/release_defaults.py check <prefill tree> <dsv41gk dir> <dsv41serve dir>

  <prefill tree>   the released prefill tree (cp_split11: holds dsv41cp/ and dsv41pf/)
  <dsv41gk dir>    the released decode GK package directory (cand_1208)
  <dsv41serve dir> the released serving glue package directory

For every released *.py the check applies to the release source, and nothing else:
  1. TABLE: the default argument of each os.environ.get(NAME, default) read of a TABLE name;
  2. EXTRA: the listed edits TABLE's rule does not cover;
  3. PATH_EDITS: each fixed machine path replaced by a call of the package's paths.py helper (which reads the
     environment and has no built-in path), plus the helper's import line;
and compares the result with this checkout's file as CODE: the two abstract syntax trees with every docstring removed
must be equal (comments are not part of the tree). So comments and docstrings may differ from the release sources
(they were rewritten), and every other token may not, outside the three listed sets. It lists REMOVED release modules,
files only this checkout has (ADDED) and the files the port onto the public nki-library changed (PORTED: not compared,
see the set's comment), prints the number of allowed differences, and fails on anything else.
Host only (ast), no device.

TABLE: name -> (release source default, release value = this checkout's default). The release value is the one the
release ran with on every role that reads the switch (tools/dsv41/README.md, "Release switches")."""
import ast
import os
import sys

TABLE = {
    # prefill engine, cp_split11
    "DSV41CP_TAIL_SPLIT": ('"0"', '"1"'), "DSV41CP_BATCH_FINALS": ('"0"', '"1"'),
    "DSV41PF_HC_NKI": ('"0"', '"1"'), "DSV41PF_FRONT_NKI": ('"0"', '"1"'), "DSV41PF_SHARED_NKI": ('"0"', '"1"'),
    "DSV41PF_MOE_NOPAD": ('"0"', '"1"'), "DSV41PF_QB_NKI": ('"0"', '"1"'), "DSV41PF_OPATH_NKI": ('"0"', '"1"'),
    "DSV41PF_ROUTE_NKI": ('"0"', '"1"'), "DSV41PF_FFN_ACTQ_NKI": ('"0"', '"1"'), "DSV41PF_IFRONT_NKI": ('"0"', '"1"'),
    "DSV41CP_KV8": ('"0"', '"ci"'), "DSV41CP_KV8_READ8": ('"0"', '"1"'), "DSV41PF_MOE_W8MIX": ('"0"', '"1"'),
    "DSV41CP_WINHEAD": ('"0"', '"1"'), "DSV41CP_WINHEAD_EARLY": ('"0"', '"1"'),
    "DSV41CP_KV8_CHECK_EVERY": ('"1"', '"256"'), "DSV41CP_ENC2": ('"0"', '"1"'), "DSV41CP_FENCE": ('"0"', '"enc"'),
    "DSV41PF_NO_MODULE_REUSE": ('"0"', '"1"'), "DSV41CP_CMASK_ONCE": ('"0"', '"1"'), "DSV41PF_BL_SPLIT": ('"0"', '"1"'),
    "DSV41CP_STUB": ('"1"', '"0"'),
    # serving glue (the same value on both roles, or read on one role only)
    "DSV41_PF_ENGINE": ('"pf"', '"cp"'), "DSV41_XFER_DEVICE": ('"0"', '"1"'), "DSV41_XFER_FP8": ('"0"', '"1"'),
    "DSV41_PF_AGE_PASSES": ('"60"', '"250"'), "DSV41CP_DEFER_WARM": ('"0"', '"1"'),
    # decode GK (decode role only)
    "DSV41_ATTN_FP8": ('"0"', '"1"'), "DSV41_EMIT_LOGITS": ('"0"', '"1"'), "DSV41_ENGRAM": ('"host"', '"device"'),
}
# edits TABLE's rule does not cover: (file, release text, this checkout's text)
EXTRA = [
    # the fence mode was read a second time as os.environ[...]: with the default now "enc" it must not need the variable
    ("dsv41cp/engine.py", 'self._install_fence(os.environ["DSV41CP_FENCE"])',
     'self._install_fence(os.environ.get("DSV41CP_FENCE", "enc"))'),
]
# fixed machine paths -> the package's paths.py helper: (file, release text, this checkout's text, occurrences)
GK_IMP = "from dsv41gk import paths as _paths"
CPGK_IMP = "from dsv41cp import paths as _paths"
CFG_OLD = 'json.load(open("/mnt/nvme/dsv41/hf/inference/config.json"))'
CFG_NEW = 'json.load(open(_paths.hf_inference() + "/config.json"))'
PATH_EDITS = []
for d, imp in (("dsv41gk", GK_IMP), ("dsv41cp/_gk", CPGK_IMP)):
    PATH_EDITS += [
        (f"{d}/host.py", "import numpy as np\nimport torch\n", "import numpy as np\nimport torch\n\n" + imp + "\n", 1),
        (f"{d}/host.py", 'MODEL = "/mnt/nvme/models/DeepSeek-V4.1-Flash"', "MODEL = _paths.model_dir()", 1),
        (f"{d}/host.py", CFG_OLD, CFG_NEW, 2),
        (f"{d}/host.py", 'sys.path.insert(0, "/mnt/nvme/dsv41/hf/inference")', "sys.path.insert(0, _paths.hf_inference())", 1),
        (f"{d}/host.py", 'sys.path.insert(0, "/mnt/nvme/dsv41/ref")', "sys.path.insert(0, _paths.ref_dir())", 1),
        (f"{d}/host.py", 'cache = "/mnt/nvme/dsv41/store/engram_token_map.npy"', 'cache = _paths.store() + "/engram_token_map.npy"', 1),
        (f"{d}/engram_dev.py", "import json\nimport sys\n\nimport numpy as np\n", "import json\nimport sys\n\nimport numpy as np\n\n" + imp + "\n", 1),
        (f"{d}/engram_dev.py", 'CONFIG = "/mnt/nvme/dsv41/hf/inference/config.json"', 'CONFIG = _paths.hf_inference() + "/config.json"', 1),
        (f"{d}/engram_dev.py", 'sys.path.insert(0, "/mnt/nvme/dsv41/hf/inference")', "sys.path.insert(0, _paths.hf_inference())", 1),
    ]
PATH_EDITS += [
    ("dsv41gk/engram_dev.py", 'TOKEN_MAP = "/mnt/nvme/dsv41/store/engram_token_map.npy"', 'TOKEN_MAP = _paths.store() + "/engram_token_map.npy"', 1),
    ("dsv41cp/_gk/engram_dev.py", 'TOKEN_MAP = __import__("os").environ.get("DSV41CP_ENGRAM_TOKEN_MAP", "/mnt/nvme/dsv41/store/engram_token_map.npy")',
     'TOKEN_MAP = __import__("os").environ.get("DSV41CP_ENGRAM_TOKEN_MAP") or (_paths.store() + "/engram_token_map.npy")', 1),
    ("dsv41gk/loaders.py", "import os\nimport sys\n", "import os\nimport sys\n\n" + GK_IMP + "\n", 1),
    ("dsv41gk/loaders.py", 'STORE = os.environ.get("DSV41_STORE", "/mnt/nvme/dsv41/store")', "STORE = _paths.store()", 1),
    ("dsv41gk/loaders.py", 'sys.path.insert(0, os.environ.get("DSV41_SRC", "/mnt/nvme/dsv41/src"))',
     'sys.path.insert(0, os.environ.get("DSV41_SRC") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))', 1),
    ("dsv41gk/store_attn.py", "import numpy as np\nimport torch\n", "import numpy as np\nimport torch\n\n" + GK_IMP + "\n", 1),
    ("dsv41gk/store_attn.py", 'MODEL = "/mnt/nvme/models/DeepSeek-V4.1-Flash"', "MODEL = _paths.model_dir()", 1),
    ("dsv41gk/store_moe.py", "import ml_dtypes\nimport numpy as np\n", "import ml_dtypes\nimport numpy as np\n\n" + GK_IMP + "\n", 1),
    ("dsv41gk/store_moe.py", 'MODEL = "/mnt/nvme/models/DeepSeek-V4.1-Flash"', "MODEL = _paths.model_dir()", 1),
    ("dsv41gk/store_attn_fp8.py", "import numpy as np\nimport ml_dtypes\n", "import numpy as np\nimport ml_dtypes\n\n" + GK_IMP + "\n", 1),
    ("dsv41gk/store_attn_fp8.py", 'ap.add_argument("--store", default="/mnt/nvme/dsv41/store")\n    a = ap.parse_args()\n',
     'ap.add_argument("--store", default=None)\n    a = ap.parse_args()\n    a.store = a.store or _paths.store()\n', 1),
    ("dsv41cp/mlp.py", "from dsv41pf import layer as LY\n", "from dsv41cp import paths as _paths\nfrom dsv41pf import layer as LY\n", 1),
    ("dsv41cp/mlp.py", 'STORE = "/mnt/nvme/dsv41/store/moe"', 'STORE = _paths.store() + "/moe"', 1),
    ("dsv41pf/host.py", "from dsv41pf.weights import Ckpt\n", "from dsv41pf import paths as _paths\nfrom dsv41pf.weights import Ckpt\n", 1),
    ("dsv41pf/host.py", 'INFERENCE = "/mnt/nvme/dsv41/hf/inference"', "INFERENCE = _paths.hf_inference()", 1),
    ("dsv41pf/host.py", 'tokenizer=None, cache_dir="/mnt/nvme/dsv41/prefill/cache"):', "tokenizer=None, cache_dir=None):", 1),
    ("dsv41pf/host.py", 'AutoTokenizer.from_pretrained("/mnt/nvme/models/DeepSeek-V4.1-Flash")', "AutoTokenizer.from_pretrained(_paths.model_dir())", 1),
    ("dsv41pf/dist.py", "import os\nimport time\n", "import os\nimport time\n\nfrom dsv41pf import paths as _paths\n", 1),
    ("dsv41pf/dist.py", 'cache = cache or os.environ.get("DSV41PF_CACHE", "/mnt/nvme/dsv41/prefill/cache")', 'cache = cache or _paths.env_path("DSV41PF_CACHE")', 1),
    ("dsv41pf/engine.py", "from dsv41pf import ops\n", "from dsv41pf import ops\nfrom dsv41pf import paths as _paths\n", 1),
    ("dsv41pf/engine.py", 'root = os.environ.get("DSV41PF_WCACHE", "/mnt/nvme/dsv41/prefill/wcache")', 'root = _paths.env_path("DSV41PF_WCACHE")', 2),
    ("dsv41pf/engine.py", 'os.environ.get("DSV41PF_TAIL_DUMP", "/mnt/nvme/dsv41/prefill/runs/tail_dump.pt")', '_paths.env_path("DSV41PF_TAIL_DUMP")', 1),
    ("dsv41pf/weights.py", "from safetensors import safe_open\n", "from safetensors import safe_open\n\nfrom dsv41pf import paths as _paths\n", 1),
    ("dsv41pf/weights.py", 'MODEL = os.environ.get("DSV41_MODEL", "/mnt/nvme/models/DeepSeek-V4.1-Flash")', "MODEL = _paths.model_dir()", 1),
    ("dsv41serve/model.py", "from sglang_neuron.models.base import NeuronModel\n", "from dsv41serve import paths as _paths\nfrom sglang_neuron.models.base import NeuronModel\n", 1),
    ("dsv41serve/model.py", 'self.store = os.environ.get("DSV41_STORE", "/mnt/nvme/dsv41/store")', "self.store = _paths.store()", 1),
    ("dsv41serve/shim.py", "import os\nfrom pathlib import Path\n", "import os\nfrom pathlib import Path\n\nfrom dsv41serve import paths as _paths\n", 1),
    ("dsv41serve/shim.py", 'MODEL = "/mnt/nvme/models/DeepSeek-V4.1-Flash"', "MODEL = _paths.model_dir()", 1),
    ("dsv41serve/prefill_host.py", "import numpy as np\nimport torch\n", "import numpy as np\nimport torch\n\nfrom dsv41serve import paths as _paths\n", 1),
    ("dsv41serve/prefill_host.py", 'os.environ.get("DSV41_PF_HANG_DIR", "/mnt/nvme/dsv41/pd/logs")', '_paths.env_path("DSV41_PF_HANG_DIR")', 1),
    ("dsv41serve/prefill_host_cp.py", "import logging\nimport os\nimport threading\nimport time\n", "import logging\nimport os\nimport threading\nimport time\n\nfrom dsv41serve import paths as _paths\n", 1),
    ("dsv41serve/prefill_host_cp.py", 'd = os.environ.get("DSV41_PF_REPLAY_DIR", "/mnt/nvme/dsv41/pd/logs/replay")', 'd = _paths.env_path("DSV41_PF_REPLAY_DIR")', 1),
]

# release modules this checkout does not carry (unreachable from the serving entry points and the kept tests)
REMOVED = {"dsv41serve/pd.py", "dsv41pf/server.py", "dsv41pf/compare.py", "dsv41pf/kernels/skew.py",
           "dsv41pf/kernels/moe_wo.py"}  # moe_wo: a switched-off timing experiment, removed with the port
ADDED = {"dsv41gk/__init__.py", "dsv41gk/paths.py", "dsv41cp/paths.py", "dsv41pf/paths.py", "dsv41serve/paths.py",
         # the port onto the public nki-library: the binding module and the GK's / engine's own kernel code
         "dsv41gk/nk.py", "dsv41gk/lanes.py", "dsv41gk/expert_mlp.py", "dsv41gk/w8a8_quant.py"}
# PORTED: files the port onto the public nki-library changed (the kernel-library imports go through dsv41gk/nk.py;
# the head tail, the residual-lane helpers, the expert MLP driver and the prefill's KV gather are this repository's
# code now). Their code is NOT the release source any more, so the rule above cannot hold for them; what was proven
# instead is that the kernels they build are the release's device programs (traced kernel IR identical for the
# decode target and drafter programs at 16K and 1M context and for the prefill routed-expert kernel; the KV gather
# differs by a removed unused input - tools/dsv41/README.md, "Port onto the public nki-library"). The check lists
# them and still requires every other file to equal the release source.
# ORDER_FIX: the two files of the MoE block-list ordering edge (DSV41PF_BL_ORDER, default "all"; README "SDK 2.34:
# collectives stall and the ordering fix"). New code, so not the release source; with DSV41PF_BL_ORDER=0 the programs
# are the release's. Listed, not compared.
ORDER_FIX = {"dsv41cp/tail.py", "dsv41pf/layer.py"}
# SORT_FP32: rerank_fp32 (dsv41pf/kernels/__init__.py, already PORTED) sorts fp32 copies of its int32 positions (README
# "SDK 2.34"); same values, see there.
PORTED = {"dsv41gk/dspark.py", "dsv41gk/dsv41_gk.py", "dsv41gk/engram.py", "dsv41gk/engram_kernel.py",
          "dsv41gk/head_sample.py", "dsv41gk/indexer.py", "dsv41gk/moe.py", "dsv41gk/rows_device.py",
          "dsv41gk/step_kernel.py", "dsv41pf/kernels/__init__.py", "dsv41pf/kernels/coll_kernels.py", "dsv41pf/ops.py"}


def flipped(text: str, rel: str):
    """The release source ``text`` with TABLE applied; raises on a read of a TABLE name in a form TABLE cannot cover."""
    lines, edits = text.split("\n"), []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                and node.args[0].value in TABLE:
            fn = ast.get_source_segment(text, node.func) or ""
            if not (fn.endswith("environ.get") and len(node.args) == 2):
                raise ValueError(f"{rel}:{node.lineno}: {ast.get_source_segment(text, node)}")
            a = node.args[1]
            old, new = TABLE[node.args[0].value]
            if ast.get_source_segment(text, a) != old or a.lineno != a.end_lineno:
                raise ValueError(f"{rel}:{node.lineno}: default {ast.get_source_segment(text, a)}, expected {old}")
            edits.append((a.lineno, a.col_offset, a.end_col_offset, new))
    for ln, c0, c1, new in sorted(edits, reverse=True):
        b = lines[ln - 1].encode()  # ast columns are utf-8 byte offsets
        lines[ln - 1] = (b[:c0] + new.encode() + b[c1:]).decode()
    out = "\n".join(lines)
    extra = paths = 0
    for f, old, new in EXTRA:
        if rel == f:
            if out.count(old) != 1:
                raise ValueError(f"{rel}: EXTRA text not found exactly once: {old}")
            out = out.replace(old, new)
            extra += 1
    for f, old, new, n in PATH_EDITS:
        if rel == f:
            if out.count(old) != n:
                raise ValueError(f"{rel}: PATH_EDITS text found {out.count(old)} times, expected {n}: {old!r}")
            out = out.replace(old, new)
            paths += n
    return out, (len(edits), extra, paths)


def code_of(text: str) -> str:
    """The module's code: its syntax tree with every docstring (string-expression statement) removed, dumped."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list):
            node.body = [s for s in body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                                 and isinstance(s.value.value, str))]
    return ast.dump(tree)


def pyfiles(root: str, pkg: str) -> dict:
    out = {}
    for r, ds, fs in os.walk(root):
        ds[:] = [d for d in ds if d != "__pycache__"]
        for f in fs:
            if f.endswith(".py"):
                p = os.path.join(r, f)
                out[os.path.join(pkg, os.path.relpath(p, root))] = p
    return out


def check(prefill_tree: str, gk_dir: str, serve_dir: str) -> int:
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "sglang_neuron", "models", "dsv41")
    rel = {}
    for pkg, root in (("dsv41cp", os.path.join(prefill_tree, "dsv41cp")), ("dsv41pf", os.path.join(prefill_tree, "dsv41pf")),
                      ("dsv41gk", gk_dir), ("dsv41serve", serve_dir)):
        rel.update({k: v for k, v in pyfiles(root, pkg).items()
                    if pkg != "dsv41gk" and pkg != "dsv41serve" or os.sep not in os.path.relpath(v, root)})
    mine = {}
    for pkg in ("dsv41cp", "dsv41pf", "dsv41gk", "dsv41serve"):
        mine.update(pyfiles(os.path.join(here, pkg), pkg))
    bad = same = ported = fixed = 0
    counts = [0, 0, 0]
    for k in sorted(set(rel) | set(mine)):
        if k not in mine:
            print(("REMOVED " if k in REMOVED else "MISSING ") + k)
            bad += k not in REMOVED
            continue
        if k not in rel:
            print(("ADDED " if k in ADDED else "UNEXPECTED ") + k)
            bad += k not in ADDED
            continue
        if k in PORTED:
            print("PORTED " + k)
            ported += 1
            continue
        if k in ORDER_FIX:
            print("ORDER_FIX " + k)
            fixed += 1
            continue
        try:
            want, n = flipped(open(rel[k]).read(), k)
        except ValueError as e:
            print(f"UNHANDLED {e}")
            bad += 1
            continue
        if code_of(want) != code_of(open(mine[k]).read()):
            print(f"DIFFERENT {k}: its code is not the release source with the listed differences")
            bad += 1
        else:
            counts = [a + b for a, b in zip(counts, n)]
            same += 1
    print(f"files whose code equals the release source with the listed differences: {same}; allowed differences: "
          f"{sum(counts)} = {counts[0]} default reads (TABLE) + {counts[1]} EXTRA + {counts[2]} path sites and helper "
          f"imports (PATH_EDITS); files changed by the port onto the public nki-library (PORTED, not compared): "
          f"{ported}; files of the block-list ordering edge (ORDER_FIX, not compared): {fixed}; problems: {bad}")
    print("RELEASE_DEFAULTS_CHECK " + ("PASS" if not bad else "FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "check":
        sys.exit(__doc__)
    sys.exit(check(*sys.argv[2:]))
