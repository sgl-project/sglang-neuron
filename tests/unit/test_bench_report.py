# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for tools/bench_report.py."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


def _load_bench_report():
    path = Path(__file__).resolve().parents[2] / "tools" / "bench_report.py"
    spec = importlib.util.spec_from_file_location("_tools_bench_report", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestBenchReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.br = _load_bench_report()

    def test_line_chart_handles_ragged_series_with_trailing_none(self):
        svg = self.br.line_chart(
            "c-thr",
            "Throughput",
            "tok/s",
            [1, 2, 4],
            [
                ("short", [10.0, 20.0, None]),
                ("full", [12.0, 24.0, 48.0]),
            ],
            "tok/s",
        )
        self.assertIn("20.0", svg)
        self.assertIn("48.0", svg)
        self.assertNotIn("None", svg)

    def test_build_expands_plot_width_for_standalone_callers(self):
        points = [
            {
                "tag": "run-a",
                "max_concurrency": 1,
                "max_output_tokens_per_s": 100.0,
                "output_throughput": 95.0,
                "median_ttft_ms": 12.0,
                "p99_ttft_ms": 20.0,
                "median_tpot_ms": 5.0,
                "p99_tpot_ms": 8.0,
                "completed": 10,
            },
            {
                "tag": "run-b",
                "max_concurrency": 2,
                "max_output_tokens_per_s": 180.0,
                "output_throughput": 170.0,
                "median_ttft_ms": 15.0,
                "p99_ttft_ms": 25.0,
                "median_tpot_ms": 6.0,
                "p99_tpot_ms": 9.0,
                "completed": 20,
            },
        ]
        page = self.br.build(points, "Demo", {"model": "test"})
        self.assertNotIn("{plot_w}", page)
        self.assertIn(f"(gx / {self.br.PLOT_W})", page)

    def test_load_points_and_writers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = {
                "max_concurrency": 4,
                "output_throughput": 123.4,
                "median_ttft_ms": 10.0,
                "p99_ttft_ms": 20.0,
                "median_tpot_ms": 5.0,
                "p99_tpot_ms": 7.0,
                "completed": 8,
            }
            (root / "bench.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            pts = self.br.load_points(root, "**/*.jsonl")
            self.assertEqual(len(pts), 1)
            self.assertEqual(pts[0]["max_concurrency"], 4)

            md_path = root / "out.md"
            csv_path = root / "out.csv"
            self.br.write_markdown(pts, "Title", {"points": 1}, md_path)
            self.br.write_csv(pts, csv_path)
            self.assertIn("# Title", md_path.read_text(encoding="utf-8"))
            self.assertIn("concurrency", csv_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
