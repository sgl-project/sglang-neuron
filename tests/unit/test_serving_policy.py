# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for sglang_neuron.serving_policy."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from sglang_neuron import serving_policy


class TestServingPolicy(unittest.TestCase):
    def test_json_roundtrip_and_derived_properties(self):
        policy = serving_policy.ServingPolicy(
            role="decode",
            async_execution=True,
            pp_size=2,
            chunk_keyed_tree=True,
            logical_nc=1,
            decode_runtime_env={"NEURON_RT_NUM_CORES": "1"},
        )
        restored = serving_policy.ServingPolicy.from_json(policy.to_json())
        self.assertEqual(restored, policy)
        self.assertTrue(restored.pp_token_relay)
        self.assertTrue(restored.decode_radix_prefill_chunks)
        self.assertTrue(restored.overlap_schedule)

    def test_overlap_schedule_disabled_for_pipelined_prefill(self):
        prefill_pp = serving_policy.ServingPolicy(
            role="prefill",
            async_execution=True,
            pp_size=2,
        )
        self.assertFalse(prefill_pp.pp_token_relay)
        self.assertFalse(prefill_pp.overlap_schedule)

        prefill_single = serving_policy.ServingPolicy(
            role="prefill",
            async_execution=True,
            pp_size=1,
        )
        self.assertTrue(prefill_single.overlap_schedule)

    def test_launch_role_normalization(self):
        self.assertEqual(
            serving_policy.launch_role(SimpleNamespace(disaggregation_mode="prefill")),
            "prefill",
        )
        self.assertEqual(
            serving_policy.launch_role(SimpleNamespace(disaggregation_mode="decode")),
            "decode",
        )
        self.assertEqual(
            serving_policy.launch_role(SimpleNamespace(disaggregation_mode="null")),
            "aggregated",
        )
        self.assertEqual(
            serving_policy.launch_role(SimpleNamespace(disaggregation_mode=None)),
            "aggregated",
        )
        self.assertEqual(serving_policy.launch_role(SimpleNamespace()), "aggregated")

    def test_listed_decode_batch_sizes_from_flag(self):
        args = SimpleNamespace(cuda_graph_bs_decode=[1, 4, 16])
        self.assertEqual(serving_policy.listed_decode_batch_sizes(args), (1, 4, 16))


if __name__ == "__main__":
    unittest.main()
