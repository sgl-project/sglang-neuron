# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for non-NIXL sglang_patches modules."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from sglang_neuron.sglang_patches import (
    abort_rid_match,
    chunk_keyed_tree,
    decode_radix_prefill_chunks,
    gpt_oss_backend_check,
    source_guard,
    tokenizer_worker_plugins,
)


def _load_temp_module(name: str, source: str):
    """Create a real file-backed synthetic module so inspect.getsource works."""
    tmp = tempfile.TemporaryDirectory()
    path = Path(tmp.name) / f"{name.split('.')[-1]}.py"
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod, tmp


class TestSourceGuard(unittest.TestCase):
    def setUp(self):
        self._temps = []
        self._added_modules = []

    def tearDown(self):
        for name in self._added_modules:
            sys.modules.pop(name, None)
        for tmp in self._temps:
            tmp.cleanup()

    def _make_module(self, name: str, source: str):
        mod, tmp = _load_temp_module(name, source)
        self._temps.append(tmp)
        self._added_modules.append(name)
        return mod

    def test_resolve_and_check_targets(self):
        mod = self._make_module(
            "_synthetic_sg_resolve",
            """
            def top_fn(x):
                return x + 1

            class Base:
                def inherited(self):
                    return "base"

            class Child(Base):
                @staticmethod
                def st():
                    return "static"

                @classmethod
                def cm(cls):
                    return cls.__name__
            """,
        )
        self.assertIs(source_guard.resolve(mod.__name__, "top_fn"), mod.top_fn)
        self.assertIs(source_guard.resolve(mod.__name__, "Child.st"), mod.Child.__dict__["st"].__func__)
        self.assertIs(source_guard.resolve(mod.__name__, "Child.cm"), mod.Child.__dict__["cm"].__func__)
        self.assertIs(source_guard.resolve(mod.__name__, "Child.inherited"), mod.Base.inherited)

        md5 = source_guard.source_md5(mod.top_fn)
        source_guard.check_targets({(mod.__name__, "top_fn"): md5}, "test_patch")
        with self.assertRaisesRegex(RuntimeError, "not the upstream SGLang source"):
            source_guard.check_targets({(mod.__name__, "top_fn"): "0" * 32}, "test_patch")

    def test_with_substitutions_rewrites_and_preserves_lines(self):
        mod = self._make_module(
            "_synthetic_sg_sub",
            """
            OFFSET = 10

            def compute(x):
                \"\"\"Original doc.\"\"\"
                y = x + 1
                return y + OFFSET
            """,
        )
        rebuilt = source_guard.with_substitutions(
            mod.compute,
            [
                ("Original doc.", "Updated doc."),
                ("    y = x + 1\n", "    y = x + 2\n    y = y * 3\n"),
            ],
        )
        self.assertEqual(rebuilt(4), (4 + 2) * 3 + 10)
        self.assertEqual(rebuilt.__doc__, "Updated doc.")
        self.assertEqual(rebuilt.__code__.co_filename, mod.compute.__code__.co_filename)

    def test_with_substitutions_refuses_closures_decorators_and_ambiguous_matches(self):
        mod = self._make_module(
            "_synthetic_sg_err",
            """
            def passthrough(fn):
                return fn

            def make_closure(val):
                def inner(x):
                    return x + val
                return inner

            @passthrough
            def decorated(x):
                return x + 1

            def repeated(x):
                a = x + 1
                b = x + 1
                return a + b
            """,
        )
        with self.assertRaisesRegex(RuntimeError, "free variables"):
            source_guard.with_substitutions(mod.make_closure(5), [("x + val", "x")])
        with self.assertRaisesRegex(RuntimeError, "decorated"):
            source_guard.with_substitutions(mod.decorated, [("x + 1", "x + 2")])

        stripped = source_guard.with_substitutions(
            mod.decorated,
            [("x + 1", "x + 2")],
            decorators=("@passthrough\n",),
        )
        self.assertEqual(stripped(3), 5)

        with self.assertRaisesRegex(RuntimeError, "occurs 2 times"):
            source_guard.with_substitutions(mod.repeated, [("x + 1", "x + 2")])
        with self.assertRaisesRegex(RuntimeError, "occurs 0 times"):
            source_guard.with_substitutions(mod.repeated, [("nonexistent", "x")])


class TestAbortRidMatch(unittest.TestCase):
    def test_reaches_exact_expanded_and_abort_all(self):
        abort = SimpleNamespace(abort_all=False, rid="req-1")
        self.assertTrue(abort_rid_match.reaches(abort, "req-1"))
        self.assertTrue(abort_rid_match.reaches(abort, "req-1_0"))
        self.assertTrue(abort_rid_match.reaches(abort, "req-1_42"))
        self.assertFalse(abort_rid_match.reaches(abort, "req-10"))
        self.assertFalse(abort_rid_match.reaches(abort, "req-1_abc"))
        self.assertFalse(abort_rid_match.reaches(abort, "req-1_"))
        self.assertFalse(abort_rid_match.reaches(abort, "other"))

        abort_all = SimpleNamespace(abort_all=True, rid="req-1")
        self.assertTrue(abort_rid_match.reaches(abort_all, "anything"))


class TestDecodeRadixPrefillChunks(unittest.TestCase):
    def test_fingerprint_and_namespaced_extra_key(self):
        self.assertEqual(decode_radix_prefill_chunks.fingerprint(0, {"tp_size": 8}), "none")
        fp = decode_radix_prefill_chunks.fingerprint(4096, {"tp_size": 8, "pp_size": 2})
        self.assertEqual(fp, "kv_chunk_grid=4096,pp_size=2,tp_size=8")
        self.assertNotIn("|", fp)
        self.assertEqual(decode_radix_prefill_chunks.namespaced_extra_key(None, fp), fp)
        self.assertEqual(decode_radix_prefill_chunks.namespaced_extra_key("user", fp), f"user|{fp}")

    def test_pairing_problem(self):
        self.assertIsNone(decode_radix_prefill_chunks.pairing_problem(2048, 4096, 1))
        self.assertIsNone(decode_radix_prefill_chunks.pairing_problem(4096, 4096, 2))
        self.assertIn("advertises no chunk grid", decode_radix_prefill_chunks.pairing_problem(0, 4096, 1))
        msg = decode_radix_prefill_chunks.pairing_problem(3072, 4096, 2)
        self.assertIn("multiple of 6144", msg)


class TestChunkKeyedTree(unittest.TestCase):
    def test_selected_and_default_states_per_path(self):
        spec = SimpleNamespace(chunk_state_checkpoints=True, prefill_holds_prior=False)
        args = SimpleNamespace(
            radix_cache_backend=chunk_keyed_tree.BACKEND,
            disaggregation_mode="prefill",
            mamba_max_states_per_path=-1,
        )
        self.assertTrue(chunk_keyed_tree.selected(args))
        self.assertEqual(
            chunk_keyed_tree.default_states_per_path(args, spec),
            chunk_keyed_tree.DEFAULT_STATES_PER_PATH,
        )
        self.assertEqual(args.mamba_max_states_per_path, chunk_keyed_tree.DEFAULT_STATES_PER_PATH)
        # Explicit non-default value is left untouched.
        self.assertIsNone(chunk_keyed_tree.default_states_per_path(args, spec))

    def test_validate_launch_refusals(self):
        spec = SimpleNamespace(chunk_state_checkpoints=True, prefill_holds_prior=False)
        with self.assertRaisesRegex(ValueError, "--radix-cache-backend neuron-chunk"):
            chunk_keyed_tree.validate_launch(
                SimpleNamespace(radix_cache_backend=None, disable_radix_cache=False),
                "HybridModel",
                spec,
            )
        with self.assertRaisesRegex(ValueError, "--radix-cache-backend unknown"):
            chunk_keyed_tree.validate_launch(
                SimpleNamespace(radix_cache_backend="unknown"),
                "HybridModel",
                spec,
            )
        with self.assertRaisesRegex(ValueError, "--max-mamba-cache-size"):
            chunk_keyed_tree.validate_launch(
                SimpleNamespace(
                    radix_cache_backend=chunk_keyed_tree.BACKEND,
                    disaggregation_mode="prefill",
                    pp_size=2,
                    max_mamba_cache_size=None,
                ),
                "HybridModel",
                spec,
            )


class TestPatchResolvers(unittest.TestCase):
    def test_tokenizer_worker_plugins_configure_and_check_upstream(self):
        mod, tmp = _load_temp_module(
            "_synthetic_http_server",
            """
            def init_multi_tokenizer():
                pass

            def _run_granian_server():
                pass

            def _setup_and_run_http_server():
                pass
            """,
        )
        try:
            pins = {
                name: source_guard.source_md5(getattr(mod, name))
                for name in ("init_multi_tokenizer", "_run_granian_server", "_setup_and_run_http_server")
            }
            env = {}
            with (
                mock.patch.object(tokenizer_worker_plugins, "_HTTP_SERVER", mod.__name__),
                mock.patch.object(tokenizer_worker_plugins, "_TARGETS_MD5", pins),
            ):
                tokenizer_worker_plugins.configure(SimpleNamespace(tokenizer_worker_num=2), environ=env)
                self.assertEqual(env[tokenizer_worker_plugins._ENV], tokenizer_worker_plugins.APP_PATH)

                bad_env = {tokenizer_worker_plugins._ENV: "custom.app:app"}
                with self.assertRaisesRegex(ValueError, "custom.app:app"):
                    tokenizer_worker_plugins.configure(SimpleNamespace(tokenizer_worker_num=2), environ=bad_env)
        finally:
            sys.modules.pop(mod.__name__, None)
            tmp.cleanup()

    def test_gpt_oss_backend_check_register_uses_source_guard_resolve(self):
        mod, tmp = _load_temp_module(
            "_synthetic_model_hook",
            """
            def handle_model_specific_adjustments(server_args):
                return server_args
            """,
        )
        try:
            target = f"{mod.__name__}.handle_model_specific_adjustments"
            md5 = source_guard.source_md5(mod.handle_model_specific_adjustments)
            recorded = []
            registry = SimpleNamespace(register=lambda *a: recorded.append(a))
            with (
                mock.patch.object(gpt_oss_backend_check, "TARGET", target),
                mock.patch.object(gpt_oss_backend_check, "_TARGET_MD5", md5),
            ):
                gpt_oss_backend_check.register(registry, "around")
            self.assertEqual(len(recorded), 1)
            self.assertEqual(recorded[0][0], target)
        finally:
            sys.modules.pop(mod.__name__, None)
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
