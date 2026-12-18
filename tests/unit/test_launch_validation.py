# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for host-side launch refusal and server-args validation."""

from __future__ import annotations

import importlib
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


def _import_platform():
    """Import sglang_neuron.platform with minimal stubs when torch/sglang are absent."""
    if "sglang_neuron.platform" in sys.modules:
        return sys.modules["sglang_neuron.platform"]

    added = []

    def _ensure(name: str, attrs: dict | None = None):
        if name in sys.modules:
            return sys.modules[name]
        mod = types.ModuleType(name)
        for key, value in (attrs or {}).items():
            setattr(mod, key, value)
        sys.modules[name] = mod
        added.append(name)
        return mod

    if "torch" not in sys.modules:
        _ensure("torch", {"bfloat16": "bfloat16", "float16": "float16", "float32": "float32"})
    if "sglang.srt.platforms.interface" not in sys.modules:
        _ensure("sglang")
        _ensure("sglang.srt")
        _ensure("sglang.srt.platforms")
        _ensure(
            "sglang.srt.platforms.interface",
            {
                "PlatformCapabilities": SimpleNamespace,
                "SRTPlatform": type("SRTPlatform", (), {}),
            },
        )
    if "sglang_neuron.device" not in sys.modules:
        _ensure(
            "sglang_neuron.device",
            {"NeuronDeviceMixin": type("NeuronDeviceMixin", (), {})},
        )
    if "sglang_neuron.speculative.neuron_mtp" not in sys.modules:
        _ensure("sglang_neuron.speculative")
        _ensure(
            "sglang_neuron.speculative.neuron_mtp",
            {"is_neuron_mtp": lambda alg: str(alg).upper() == "NEURON_MTP"},
        )

    try:
        return importlib.import_module("sglang_neuron.platform")
    finally:
        # Leave sglang_neuron.platform cached, but keep stubbed deps only if needed.
        pass


class TestPlatformHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.platform = _import_platform()

    def test_int_preserves_explicit_zero(self):
        args = SimpleNamespace(gpu_id_step=0, base_gpu_id=0, pp_size=None)
        self.assertEqual(self.platform._int(args, "gpu_id_step"), 0)
        self.assertEqual(self.platform._int(args, "base_gpu_id", 0), 0)
        self.assertEqual(self.platform._int(args, "pp_size"), 1)
        self.assertEqual(self.platform._int(args, "missing_attr", 4), 4)

    def test_storage_extra_config_handles_json_mapping_and_invalid_types(self):
        self.assertEqual(
            self.platform._storage_extra_config(
                SimpleNamespace(hicache_storage_backend_extra_config='{"a": 1}')
            ),
            {"a": 1},
        )
        self.assertEqual(
            self.platform._storage_extra_config(
                SimpleNamespace(hicache_storage_backend_extra_config={"b": 2})
            ),
            {"b": 2},
        )
        self.assertEqual(
            self.platform._storage_extra_config(
                SimpleNamespace(hicache_storage_backend_extra_config="{invalid")
            ),
            {},
        )
        self.assertEqual(
            self.platform._storage_extra_config(
                SimpleNamespace(hicache_storage_backend_extra_config=123)
            ),
            {},
        )
        self.assertEqual(
            self.platform._storage_extra_config(
                SimpleNamespace(hicache_storage_backend_extra_config=["not-a-pair"])
            ),
            {},
        )


class TestRefuseUnserved(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.platform = _import_platform()

    def test_minimal_valid_args_pass(self):
        args = SimpleNamespace(
            nnodes=1,
            attn_cp_size=1,
            pp_size=1,
            base_gpu_id=0,
            gpu_id_step=1,
            load_format="auto",
        )
        self.platform.refuse_unserved(args)

    def test_refuses_zero_gpu_id_step(self):
        args = SimpleNamespace(base_gpu_id=0, gpu_id_step=0)
        with self.assertRaisesRegex(ValueError, "--gpu-id-step"):
            self.platform.refuse_unserved(args)

    def test_refuses_nonzero_base_gpu_id(self):
        args = SimpleNamespace(base_gpu_id=2, gpu_id_step=1)
        with self.assertRaisesRegex(ValueError, "--base-gpu-id"):
            self.platform.refuse_unserved(args)

    def test_refuses_unserved_flags(self):
        args = SimpleNamespace(
            enable_lora=True,
            enable_mixed_chunk=True,
            is_embedding=True,
            disable_cuda_graph=True,
            load_format="dummy",
            prefill_attention_backend="flashinfer",
        )
        with self.assertRaises(ValueError) as ctx:
            self.platform.refuse_unserved(args)
        msg = str(ctx.exception)
        self.assertIn("--enable-lora / --lora-paths", msg)
        self.assertIn("--enable-mixed-chunk", msg)
        self.assertIn("--is-embedding", msg)
        self.assertIn("--disable-cuda-graph", msg)
        self.assertIn("--load-format other than auto or safetensors", msg)
        self.assertIn("--prefill-attention-backend / --decode-attention-backend", msg)

    def test_default_mem_fraction_sets_role_default_and_validates_bounds(self):
        spec = SimpleNamespace(mem_fraction_static=(("aggregated", 0.72), ("decode", 0.85)))
        args = SimpleNamespace(mem_fraction_static=None, disaggregation_mode="decode")
        self.platform.default_mem_fraction(args, spec)
        self.assertEqual(args.mem_fraction_static, 0.85)

        for bad in (0.0, -0.1, 1.5):
            with self.assertRaisesRegex(ValueError, "--mem-fraction-static"):
                self.platform.default_mem_fraction(
                    SimpleNamespace(mem_fraction_static=bad), spec
                )

    def test_check_kv_cache_defaults_and_refusals(self):
        spec = SimpleNamespace(
            launch_hooks=None,
            page_sizes=(),
            kv_cache_dtypes=("auto", "bf16"),
        )
        args = SimpleNamespace(page_size=None, kv_cache_dtype="auto")
        self.platform.check_kv_cache(args, "DummyModel", spec)
        self.assertEqual(args.page_size, self.platform.PAGE_SIZE)

        with self.assertRaisesRegex(ValueError, "--page-size 64"):
            self.platform.check_kv_cache(
                SimpleNamespace(page_size=64, kv_cache_dtype="auto"),
                "DummyModel",
                spec,
            )
        with self.assertRaisesRegex(ValueError, "--kv-cache-dtype fp8_e4m3"):
            self.platform.check_kv_cache(
                SimpleNamespace(page_size=128, kv_cache_dtype="fp8_e4m3"),
                "DummyModel",
                spec,
            )

    def test_set_logical_nc_config_respects_layout_and_refuses_mismatch(self):
        env = {}
        with mock.patch("sglang_neuron.device.neuron_ls", create=True) as mock_ls:
            mock_ls.cache_clear = mock.Mock()
            self.platform.set_logical_nc_config(2, environ=env)
            self.assertEqual(env["NEURON_LOGICAL_NC_CONFIG"], "2")
            mock_ls.cache_clear.assert_called_once()

        env_bad = {"NEURON_LOGICAL_NC_CONFIG": "1"}
        with (
            mock.patch.object(self.platform, "_host_lnc_default", return_value="2"),
            mock.patch("sglang_neuron.device.neuron_ls", create=True),
        ):
            with self.assertRaisesRegex(ValueError, "NEURON_LOGICAL_NC_CONFIG=1"):
                self.platform.set_logical_nc_config(2, environ=env_bad)


class TestQwen35ErrorMessages(unittest.TestCase):
    def test_qwen35_runtime_does_not_reference_unregistered_bucket_env_vars(self):
        runtime_path = (
            Path(__file__).resolve().parents[2]
            / "sglang_neuron"
            / "models"
            / "qwen35"
            / "runtime.py"
        )
        source = runtime_path.read_text(encoding="utf-8")
        self.assertNotIn("SGLANG_NEURON_NUM_SEQS_BUCKETS", source)
        self.assertNotIn("SGLANG_NEURON_NUM_BATCHED_TOKENS_BUCKETS", source)


if __name__ == "__main__":
    unittest.main()
