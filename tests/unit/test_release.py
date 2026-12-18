# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for sglang_neuron.release and tools/neuron_release.py."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from sglang_neuron.release import check, neuron_sdk


def _load_neuron_release():
    path = Path(__file__).resolve().parents[2] / "tools" / "neuron_release.py"
    spec = importlib.util.spec_from_file_location("_tools_neuron_release", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestReleaseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nr = _load_neuron_release()

    def test_installed_distribution_handles_namespace_spec_without_origin(self):
        wheel = neuron_sdk.Wheel(
            name="dummy-pkg",
            module="dummy_pkg",
            version="1.0.0",
            content="abc",
        )
        ns_spec = importlib.machinery.ModuleSpec("dummy_pkg", loader=None, is_package=True)
        ns_spec.submodule_search_locations = []
        ns_spec.origin = None
        with mock.patch("importlib.util.find_spec", return_value=ns_spec):
            self.assertIsNone(check.installed_distribution(wheel))

    def test_check_program_reports_nonzero_exit_code(self):
        deb = neuron_sdk.Deb(
            name="aws-neuronx-tools",
            version="2.0.0-1",
            library=None,
            files={},
            program="neuron-ls",
        )
        failed = subprocess.CompletedProcess(
            args=["/usr/bin/neuron-ls", "--version"],
            returncode=1,
            stdout="",
            stderr="error 2.0.0 failed to initialize",
        )
        with (
            mock.patch("shutil.which", return_value="/usr/bin/neuron-ls"),
            mock.patch("subprocess.run", return_value=failed),
        ):
            problems = check.check_program(deb, {"PATH": "/usr/bin"})
        self.assertTrue(any("exited 1" in p for p in problems), problems)

    def test_python_problems_accepts_keyword_none_cdll(self):
        self.assertEqual(
            self.nr.python_problems(
                "sample.py",
                "import ctypes\nlibc = ctypes.CDLL(name=None)\n",
                ["sglang_neuron"],
            ),
            [],
        )
        problems = self.nr.python_problems(
            "bad.py",
            'import ctypes\nlib = ctypes.CDLL(name="/opt/aws/neuron/lib/libnrt.so")\n',
            ["sglang_neuron"],
        )
        self.assertTrue(any("CDLL" in p for p in problems), problems)

    def test_load_packaged_sdk_pins(self):
        for arch, pin_path in neuron_sdk.PIN_FILES.items():
            pin = neuron_sdk.load(pin_path)
            self.assertEqual(pin.arch, arch)
            self.assertTrue(pin.is_release)


if __name__ == "__main__":
    unittest.main()
