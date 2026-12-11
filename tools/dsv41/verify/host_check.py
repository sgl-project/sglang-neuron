"""host_check.py [--no-import]: the checks of a DSv4.1 checkout that need no NeuronCore (CPU only, a few minutes).

    source tools/dsv41/pd/node_env.sh prefill || exit 1   # or decode: the role's PYTHONPATH (venv, SGLang, the public nki-library checkout)
    python tools/dsv41/verify/host_check.py

1. every *.py under sglang_neuron/models/dsv41 and tools/dsv41 compiles;
2. every module of dsv41gk / dsv41cp / dsv41pf / dsv41serve imports (TORCH_DEVICE_BACKEND_AUTOLOAD=0), under either
   role's environment: both have the same kernel library (NKILIB_SRC) and nothing else outside this repository, the
   SDK's venv and SGLang. Afterwards no hy4gk / hy4pf module may be loaded, no sys.path entry may name one of the
   trees the release needed (hy4gk, hy4pf, kaena, a second nkilib), and every nkilib module must come from NKILIB_SRC;
3. the CPU unit tests of the hand-off plans and the prefill host glue (tools/dsv41/tests): nixl_p3_stage (the release
   push: FP8 records into kv_stage), nixl_p3_plan / nixl_p3_plan_fp8 (the bf16 / FP8-store placements),
   nixl_device_plan, pf_hint_unit.
Prints one line per problem and HOST_CHECK PASS / FAIL."""
import importlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MODELS = os.path.join(REPO, "sglang_neuron", "models", "dsv41")
NOT_PUBLIC = ("hy4gk", "hy4pf")
NOT_PUBLIC_PATHS = ("hy4gk", "hy4pf", "kaena", "nkilib233")


def walk(root):
    for r, ds, fs in os.walk(root):
        ds[:] = sorted(d for d in ds if d != "__pycache__")
        for f in sorted(fs):
            if f.endswith(".py"):
                yield os.path.join(r, f)


def main() -> int:
    bad = 0
    n = 0
    for root in (MODELS, os.path.join(REPO, "tools", "dsv41")):
        for p in walk(root):
            n += 1
            try:
                compile(open(p, encoding="utf-8").read(), p, "exec")  # (nothing is written)
            except SyntaxError as e:
                print(f"FAIL compile {os.path.relpath(p, REPO)}: {e}")
                bad += 1
    print(f"compiled {n} files")
    if "--no-import" not in sys.argv:
        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
        sys.path.insert(0, MODELS)
        ok = 0
        for p in walk(MODELS):
            mod = os.path.relpath(p, MODELS)[:-3].replace(os.sep, ".")
            mod = mod[:-9] if mod.endswith(".__init__") else mod
            try:
                importlib.import_module(mod)
                ok += 1
            except Exception as e:  # noqa: BLE001 - reported
                print(f"FAIL import {mod}: {type(e).__name__}: {str(e)[:200]}")
                bad += 1
        print(f"imported {ok} modules")
        # nothing outside the public dependency: no non-public package loaded, no path of one on sys.path, and every
        # nkilib module from NKILIB_SRC (not from an SDK's bundled copy or a second library tree)
        loaded = sorted(m for m in sys.modules if m.split(".")[0] in NOT_PUBLIC)
        if loaded:
            print(f"FAIL non-public packages were imported: {loaded[:6]}")
            bad += 1
        paths = [q for q in sys.path if any(t in q.lower() for t in NOT_PUBLIC_PATHS)]
        if paths:
            print(f"FAIL sys.path has entries of non-public / second library trees: {paths}")
            bad += 1
        import nkilib

        root = os.path.realpath(os.environ.get("NKILIB_SRC", ""))
        outside = sorted(n for n, m in list(sys.modules.items()) if n.split(".")[0] == "nkilib" and getattr(m, "__file__", None)
                         and not os.path.realpath(m.__file__).startswith(root + os.sep))
        if not os.environ.get("NKILIB_SRC") or outside:
            print(f"FAIL nkilib modules not from NKILIB_SRC ({os.environ.get('NKILIB_SRC')}): {outside[:4]}")
            bad += 1
        n_nk = sum(1 for n in sys.modules if n.split(".")[0] == "nkilib")
        print(f"nkilib: {n_nk} modules, all from {os.path.dirname(nkilib.__file__)}")
    for t, mark in (("nixl_p3_stage", "P3_STAGE PASS"), ("nixl_p3_plan", "P3_PLAN PASS"),
                    ("nixl_p3_plan_fp8", "P3_PLAN_FP8 PASS"), ("nixl_device_plan", "DEVICE_PLAN PASS"),
                    ("pf_hint_unit", "PF_HINT_UNIT PASS")):
        r = subprocess.run([sys.executable, os.path.join(REPO, "tools", "dsv41", "tests", t + ".py")],
                           capture_output=True, text=True, cwd=os.path.join(REPO, "tools", "dsv41", "tests"))
        last = (r.stdout.strip().splitlines() or [""])[-1]
        if r.returncode != 0 or mark not in r.stdout:
            print(f"FAIL test {t}: rc {r.returncode}: {last[:160]} {r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else ''}")
            bad += 1
        else:
            print(f"test {t}: {mark}")
    print("HOST_CHECK " + ("PASS" if not bad else f"FAIL ({bad})"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
