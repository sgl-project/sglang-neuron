# SPDX-License-Identifier: Apache-2.0
"""The host control rows of the GLM-5.2 MTP step, on CPU tensors, without SGLang or Neuron.

From the repository root, with Python 3.11+ and torch:
    python -m unittest discover -s tests -p test_glm52_mtp_host.py -v
"""

from __future__ import annotations

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang_neuron.models.glm52.mtp import host
from sglang_neuron.models.glm52.mtp import step as mtp_step


class LastTokenOnly:
    """A token history that gives its length and its last token, and refuses every other read. It is no array, whose
    buffer a copy could take without a Python call."""

    def __init__(self, tokens):
        self._tokens = tuple(tokens)

    def __len__(self):
        return len(self._tokens)

    def __getitem__(self, index):
        if index not in (-1, len(self) - 1):
            raise AssertionError("a fresh slot's control row must read the last token alone")
        return self._tokens[index]


def request(prompt, output, kind=array):
    build = (lambda ids: array("q", ids)) if kind is array else kind
    return SimpleNamespace(origin_input_ids=build(prompt), output_ids=build(output))


def row(position, token):
    values = [0] * mtp_step.CTRL_COLUMNS
    values[mtp_step.CTRL_FRESH] = 1
    values[mtp_step.CTRL_BASE] = position
    values[mtp_step.CTRL_TOKEN] = token
    return values


class FreshControlTests(unittest.TestCase):
    def test_row_names_the_last_token_and_its_position(self):
        for prompt, output, position, token in (
            ([5, 6, 7], [8], 3, 8),          # the prefill's token
            ([5, 6, 7], [8, 9, 10], 5, 10),  # several output tokens
            ([5, 6, 7], [], 2, 7),           # no output yet: the prompt's last token
            ([5, 6, 7], [0], 3, 0),          # token 0 is a token
            ([], [8], 0, 8),
        ):
            for kind in (array, list, tuple):
                with self.subTest(prompt=prompt, output=output, kind=kind.__name__):
                    ctrl = torch.full((3, mtp_step.CTRL_COLUMNS), 99, dtype=torch.int32)
                    host.fresh_control(request(prompt, output, kind), 1, ctrl)
                    self.assertEqual(ctrl.dtype, torch.int32)
                    self.assertEqual(ctrl[1].tolist(), row(position, token))
                    for other in (0, 2):
                        self.assertEqual(ctrl[other].tolist(), [99] * mtp_step.CTRL_COLUMNS)

    def test_request_without_tokens_is_refused(self):
        with self.assertRaises(IndexError):
            host.fresh_control(request([], []), 0, torch.zeros(1, mtp_step.CTRL_COLUMNS, dtype=torch.int32))

    def test_long_history_is_not_copied(self):
        prompt = range(4096)
        for output, position, token in (([42], 4096, 42), ([], 4095, 4095)):
            with self.subTest(output=output):
                ctrl = torch.zeros(1, mtp_step.CTRL_COLUMNS, dtype=torch.int32)
                host.fresh_control(request(prompt, output, LastTokenOnly), 0, ctrl)
                self.assertEqual(ctrl[0].tolist(), row(position, token))

    def test_step_control_writes_fresh_slots_only(self):
        runtime = SimpleNamespace(gk_num_slots=4, run_mtp_step=None)
        worker = SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace(runtime=runtime)))
        # built without __init__ and the sampling table, whose modules import SGLang
        step_host = host.StepHost.__new__(host.StepHost)
        step_host.target_worker, step_host._synth, step_host._forced = worker, None, None
        batch = SimpleNamespace(reqs=[request([1, 2], [3]), request([4], [5, 6])])
        with patch.object(step_host, "_take_slot_params"):
            ctrl = step_host.control(batch, slots=[2, 0], fresh=[True, False])
        zeros = [0] * mtp_step.CTRL_COLUMNS
        self.assertEqual(ctrl.tolist(), [zeros, zeros, row(2, 3), zeros])


if __name__ == "__main__":
    unittest.main()
