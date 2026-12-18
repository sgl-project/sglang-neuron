# SPDX-License-Identifier: Apache-2.0
"""``mesh.validate``: the meshes that would only fail at load (or mix replicas) are rejected up front."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang_neuron.diffusion.models.vidu_s3 import mesh


def _args(variant, num_gpus, tp, dp=1):
    return SimpleNamespace(model_variant=variant, num_gpus=num_gpus, tp_size=tp, dp_size=dp)


def _upstream(seen):
    def check(args):
        seen.append((args.num_gpus, args.tp_size))
    return check


@pytest.mark.parametrize("variant,num_gpus,tp", [
    ("editing-mini", 32, 8), ("avatar-mini", 32, 8), ("editing-mini", 8, 1), ("editing-mini", 8, 8),
    ("editing-pro", 32, 8), ("avatar-pro", 2, 1),
])
def test_accepts(variant, num_gpus, tp):
    seen = []
    args = _args(variant, num_gpus, tp)
    mesh.validate(args, _upstream(seen))
    assert seen and (args.num_gpus, args.tp_size) == (num_gpus, tp)  # restored after upstream's check


@pytest.mark.parametrize("variant,num_gpus,tp,dp,match", [
    ("editing-mini", 32, 8, 2, "dp-size"),
    ("editing-mini", 16, 1, 1, "KV heads"),
    ("editing-mini", 32, 1, 1, "KV heads"),
    ("editing-pro", 1, 1, 1, "2\\+ ranks"),
    ("avatar-pro", 1, None, 1, "2\\+ ranks"),
    ("editing-mini", 32, 16, 1, "tp-size"),
    ("editing-pro", 24, 8, 1, "heads"),
])
def test_rejects(variant, num_gpus, tp, dp, match):
    with pytest.raises(ValueError, match=match):
        mesh.validate(_args(variant, num_gpus, tp, dp), _upstream([]))


def test_pro_over_two_meshes_defaults_to_the_stage_split(monkeypatch):
    """Pro on twice a mesh it fits (64 ranks): the two-stage pipeline (stage_split) is the default, the only mesh
    that serves it there; each half's mesh is the one checked."""
    from sglang_neuron.diffusion.models.vidu_s3 import stage_split

    import os

    # validate sets the switch for the workers it precedes: on a copy of the environment here
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if k != stage_split.ENV})
    seen = []
    args = SimpleNamespace(model_variant="avatar-pro", num_gpus=64, tp_size=8, dp_size=1, sp_degree=8, ulysses_degree=8)
    mesh.validate(args, _upstream(seen))
    assert stage_split.enabled() and seen == [(4, 4)]
    assert (args.num_gpus, args.sp_degree, args.ulysses_degree) == (64, 8, 8)


def test_pro_stage_split_off_rejects_64(monkeypatch):
    from sglang_neuron.diffusion.models.vidu_s3 import stage_split

    monkeypatch.setenv(stage_split.ENV, "0")
    with pytest.raises(ValueError, match="heads"):
        mesh.validate(_args("avatar-pro", 64, 8), _upstream([]))
