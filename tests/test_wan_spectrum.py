# SPDX-License-Identifier: Apache-2.0
"""Wan2.2 step skipping on CPU: stand-in experts, the real denoising loop and UniPC scheduler.

    TORCH_DEVICE_BACKEND_AUTOLOAD=0 SGLANG_NEURON_CPU_MODE=1 python -m unittest discover -s tests -p test_wan_spectrum.py
"""

from __future__ import annotations

import importlib.util
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

if importlib.util.find_spec("sglang") is None or importlib.util.find_spec("diffusers") is None:
    raise unittest.SkipTest("needs SGLang and diffusers")

from sglang.multimodal_gen.configs.sample.spectrum import SpectrumParams
from sglang.multimodal_gen.runtime.cache.spectrum import ChebyshevForecaster, SpectrumForecaster, SpectrumMixin
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

from sglang_neuron.diffusion.models.wan2_2 import neuron_wan, wan_pipeline
from sglang_neuron.diffusion.models.wan2_2.neuron_wan import NeuronWanModel, NoiseReuseParams, dit_step_mask
from sglang_neuron.env_registry import refuse_unknown

REUSE, REUSE_12 = NoiseReuseParams(), NoiseReuseParams(warmup_steps=12)
SPECTRUM = SpectrumParams()
# The steps of the documented settings; T2V switches experts at step 17, I2V at step 15.
T2V_STEPS = {
    "off": [*range(40)],
    "reuse": [*range(18), 19, 21, 24, 28, 33, 38],
    "reuse_12": [*range(12), 13, 15, 17, 19, 21, 24, 28, 33, 38],
    "spectrum": [0, 1, 2, 3, 4, 6, 8, 11, 15, 17, 18, 19, 20, 21, 23, 25, 28, 32, 37],
}
I2V_STEPS = {
    "off": [*range(40)],
    "reuse": [*range(16), 17, 19, 22, 26, 31, 36],
    "reuse_12": [*range(12), 13, 15, 17, 19, 22, 26, 31, 36],
    "spectrum": [0, 1, 2, 3, 4, 6, 8, 11, 15, 16, 17, 18, 19, 21, 23, 26, 30, 35],
}
MODES = {
    "off": {},
    "reuse": {"noise_reuse": REUSE},
    "reuse_12": {"noise_reuse": REUSE_12},
    "spectrum": {"spectrum": SPECTRUM},
}


def steps_of(mask):
    return [i for i, run in enumerate(mask) if run]


def sglang_steps(n, params):
    """The steps that SGLang's own mixin runs in one stage of ``n`` steps."""
    state = type("State", (SpectrumMixin,), {"prefix": "flux"})()
    state._init_spectrum_state()
    state.reset_spectrum_state(params)
    state._emit_spectrum_summary = lambda ctx: None
    runs = []
    for i in range(n):
        ctx = SimpleNamespace(
            current_step=i, is_cfg_negative=False, spectrum_params=params, debug=False, total_forward_steps=n
        )
        state._get_spectrum_context = lambda ctx=ctx: ctx
        if state.begin_spectrum_step():
            runs.append(i)
    return runs


def sglang_forecast(steps, noises, step, params):
    chebyshev = ChebyshevForecaster(
        M=params.m, K=params.history_size, lam=params.lam, num_steps=params.tau_num_steps, device=torch.device("cpu")
    )
    forecaster = SpectrumForecaster(chebyshev, taylor_order=params.taylor_order, w=params.w)
    for i, noise in zip(steps, noises, strict=True):
        forecaster.update(float(i), noise)
    return forecaster.predict(float(step))


class Expert(torch.nn.Module):
    """A stand-in DiT: its noise depends on the latents, the timestep, the prompt and the expert."""

    dtype = torch.bfloat16
    cross_attention_kv_cache_size = 1

    def __init__(self, scale, calls):
        super().__init__()
        self.scale, self.calls = scale, calls

    def forward(self, hidden_states, timestep, encoder_hidden_states, **kwargs):
        t = int(timestep[0])
        self.calls.append(t)
        mixed = hidden_states * self.scale + encoder_hidden_states.to(hidden_states.dtype)
        return (torch.sin(mixed + t / 1000),)

    def forward_and_cache_cross_attention_kv(self, **kwargs):
        return (*self.forward(**kwargs), torch.zeros(1))


def make_model(i2v=False):
    """``NeuronWanModel`` without its constructor, which loads the checkpoint onto the devices."""
    model = NeuronWanModel.__new__(NeuronWanModel)
    torch.nn.Module.__init__(model)
    model.calls = []
    model.transformer, model.transformer_2 = Expert(0.7, model.calls), Expert(0.4, model.calls)
    model.is_i2v, model.boundary_ratio = i2v, 0.9 if i2v else 0.875
    model.cfg_size, model.cfg_rank = 1, 0
    model.device = torch.device("cpu")
    model.is_output_rank = model.is_vae_rank = True
    model.vae_scale_factor_spatial, model.vae_scale_factor_temporal = 8, 4
    model.transformer_config = SimpleNamespace(patch_size=(1, 2, 2))
    model._helpers, model._tensor_cache = {}, {}
    model._schedulers, model._schedules, model._compile_kwargs = {}, {}, None
    model._cross_attention_kv_cache, model._cross_attention_kv_cache_expert_id = {}, None
    model._compiled_cross_attention_kv_generators = {}
    model._warned_unstable_cross_attention_context = False
    model.encode_prompt = lambda *a, **k: (torch.tensor([0.3]), torch.tensor([-0.2]))
    dtype = torch.bfloat16 if i2v else torch.float32
    model.prepare_latents = lambda h, w, f, gens: [torch.randn(1, 4, 2, 4, 4, generator=g).to(dtype) for g in gens]
    model.prepare_i2v_condition = lambda *a: torch.full((1, 4, 2, 4, 4), 0.25, dtype=dtype)
    model._helpers["i2v_model_input"] = torch.add
    model.decode = lambda latents: latents.clone()
    return model


def generate(model, n=1, **kwargs):
    generator = torch.Generator().manual_seed(7)
    image = torch.zeros(3, 480, 832) if model.is_i2v else None
    marks = neuron_wan.StageMarks(device_events=False)
    with patch.object(neuron_wan, "StageMarks", lambda **_: marks):
        return model.generate(
            "p", image=image, num_steps=40, generators=[generator] * n, guidance_scale=5.0, guidance_scale_2=4.0, **kwargs
        )


def reference(steps, spectrum=None, n=1, i2v=False, boundary=None):
    """An independent loop: the steps outside ``steps`` keep the last noise, or take SGLang's forecast."""
    generator = torch.Generator().manual_seed(7)
    dtype = torch.bfloat16 if i2v else torch.float32
    boundary = boundary or (900 if i2v else 875)
    out = []
    for latents in [torch.randn(1, 4, 2, 4, 4, generator=generator).to(dtype) for _ in range(n)]:
        scheduler = neuron_wan.NeuronFlowUniPCMultistepScheduler(
            num_train_timesteps=1000, shift=5.0, prediction_type="flow_prediction", solver_order=2
        )
        scheduler.set_timesteps(40, device="cpu", shift=5.0)
        scheduler.set_begin_index(0)
        history = {True: ([], []), False: ([], [])}
        for i, t in enumerate(int(t) for t in scheduler.timesteps.tolist()):
            at, noises = history[t >= boundary]
            if i in steps:
                scale, guidance = (0.7, 5.0) if t >= boundary else (0.4, 4.0)
                x = latents.to(torch.bfloat16) + (0.25 if i2v else 0.0)
                pos, neg = (torch.sin(x * scale + torch.tensor([c], dtype=x.dtype) + t / 1000) for c in (0.3, -0.2))
                noise = (neg + torch.tensor([guidance])[0] * (pos - neg)).to(dtype)
                at.append(i)
                noises.append(noise.float())
            elif spectrum is not None:
                noise = sglang_forecast(at, noises, i, spectrum).to(dtype)
            latents = scheduler.step(noise, t, latents, return_dict=False)[0]
        out.append(latents)
    return torch.cat(out)


class StepSkippingTest(unittest.TestCase):
    def test_step_rule_matches_sglang(self):
        low = [False] * 17 + [True] * 23
        grid = itertools.product((0, 1, 5, 12, 30), (1.0, 1.9, 2.0, 4.0), (0.0, 0.1, 0.75, 1 / 3, 3.0))
        for warmup, window, flex in grid:
            # Without a warm-up, SGLang's rule may skip the first step; here an expert's first step always runs.
            if warmup == 0 and window >= 2:
                continue
            params = SpectrumParams(warmup_steps=warmup, window_size=window, flex_window=flex)
            with self.subTest(warmup=warmup, window=window, flex=flex):
                want = sglang_steps(17, params) + [17 + i for i in sglang_steps(23, params)]
                self.assertEqual(steps_of(dit_step_mask(low, warmup, window, flex, per_stage=True)), want)

    def test_every_expert_starts_with_a_dit_step(self):
        low = [False] * 17 + [True] * 23
        self.assertEqual(steps_of(dit_step_mask(low, 0, 99.0, 0.0)), [0, 17])
        # Without a high-noise stage, or with a short one, the default still warms up.
        for low in ([True] * 12, [False] * 2 + [True] * 10):
            self.assertEqual(steps_of(dit_step_mask(low, None, 2.0, 0.75)), [0, 1, 2, 3, 4, 6, 8, 11])

    def test_weights_match_sglang(self):
        torch.manual_seed(0)
        steps = [0, 1, 2, 3, 4, 6, 8, 11, 15]
        noises = [torch.randn(1, 4, 2, 4, 4) for _ in steps]
        # history_size 4 wraps SGLang's ring buffer; lam 0 leaves the fit (nearly) singular, where float32 rounds.
        for w, order, m, lam, history in itertools.product((0.0, 0.5, 1.0), (1, 3), (2, 4), (0.0, 0.1), (4, 100)):
            params = SpectrumParams(w=w, taylor_order=order, m=m, lam=lam, history_size=history, tau_num_steps=40)
            for n in (1, 3, 6, 9):
                with self.subTest(params=params, n=n):
                    weights = neuron_wan.spectrum_weights(steps[:n], steps[n - 1] + 1, params)
                    got = sum(a * noise for a, noise in zip(weights, noises[:n][-history:], strict=True))
                    want = sglang_forecast(steps[:n], noises[:n], steps[n - 1] + 1, params)
                    limit = (1e-3 if lam else 0.06) * want.abs().max().item()
                    self.assertLess((got - want).abs().max().item(), limit)

    def test_latents(self):
        """Both tasks and all modes against the independent loop, two videos a request, one model for all requests."""
        for i2v, steps in ((False, T2V_STEPS), (True, I2V_STEPS)):
            model = make_model(i2v)
            for name, mode in [*MODES.items(), ("off", {})]:
                with self.subTest(i2v=i2v, mode=name):
                    model.calls.clear()
                    videos, metrics = generate(model, n=2, **mode)
                    want = reference(steps[name], mode.get("spectrum"), n=2, i2v=i2v)
                    # The forecast is summed in another order than SGLang's.
                    limit = 0.0 if "spectrum" not in mode else 0.05 if i2v else 2e-3
                    self.assertLessEqual((videos - want).abs().max().item(), limit)
                    self.assertEqual(len(model.calls), 2 * 2 * len(steps[name]))
                    self.assertEqual(metrics["num_dit_steps"], len(steps[name]) if mode else None)

    def test_a_timestep_on_the_boundary_is_high_noise(self):
        model = make_model()
        boundary = model.prepare_timesteps(40, 5.0)[1].timesteps[20]
        videos, _ = generate(model, boundary_ratio=boundary / 1000, noise_reuse=REUSE)
        steps = [*range(21), 21, 23, 25, 28, 32, 37]
        self.assertTrue(torch.equal(videos, reference(steps, boundary=boundary)))

    def test_bounded_history(self):
        params = SpectrumParams(history_size=3, flex_window=0.0)
        steps = steps_of(dit_step_mask([False] * 17 + [True] * 23, 5, 2.0, 0.0, per_stage=True))
        videos, _ = generate(make_model(), spectrum=params)
        self.assertLess((videos - reference(steps, params)).abs().max().item(), 2e-3)

    def test_a_skipped_step_runs_no_collective(self):
        for name in ("reuse", "spectrum"):
            model, gathers = make_model(), []
            model.cfg_size = 2
            model._helpers["cfg_gather_combine"] = lambda noise, scale, gathers=gathers: gathers.append(1) or noise
            generate(model, **MODES[name])
            with self.subTest(mode=name):
                self.assertEqual((len(gathers), len(model.calls)), (len(T2V_STEPS[name]),) * 2)

    def test_compiled_graphs(self):
        """Noise reuse adds none; Spectrum adds its weighted add and, for bf16 latents, a cast."""
        for i2v, added in ((False, 1), (True, 2)):
            model, graphs = make_model(i2v), []
            model.compile_helpers(backend=lambda graph, inputs, graphs=graphs, **options: graphs.append(graph) or graph)
            model._helpers["i2v_model_input"] = torch.add
            counts = []
            for mode in ({}, *MODES.values(), {"spectrum": SpectrumParams(w=0.5, m=2, history_size=3)}):
                generate(model, **mode)
                counts.append(len(graphs))
            with self.subTest(i2v=i2v):
                self.assertEqual([count - counts[0] for count in counts], [0, 0, 0, 0, added, added])


class RequestTest(unittest.TestCase):
    classes = (wan_pipeline.NeuronWan22T2VA14BSamplingParam, wan_pipeline.NeuronWan22I2VA14BSamplingParam)

    def resolve(self, cls, given):
        """The modes ``generate`` gets for a request, after SGLang's merge into the model's defaults."""
        params = cls()
        params._merge_with_user_params(cls(**given), explicit_fields=set(given))
        self.assertFalse(params.adjust_frames)  # 81 frames whatever --num-gpus
        batch = Req(sampling_params=params)
        batch.generator, batch.condition_image = None, torch.zeros(3, 480, 832)
        server = SimpleNamespace(pipeline_config=SimpleNamespace(flow_shift=5.0, boundary_ratio=None))
        got = wan_pipeline.request_parameters(batch, server, i2v=cls is self.classes[1])
        return got["noise_reuse"], got["spectrum"]

    def test_modes(self):
        on, twelve = {"enable_noise_reuse": True}, {"noise_reuse_params": {"warmup_steps": 12}}
        spectrum = {"enable_spectrum": True}
        for cls, (default, given, expected) in itertools.product(
            self.classes,
            (
                ("", {}, (None, None)),
                ("", on, (REUSE, None)),
                ("", twelve, (REUSE_12, None)),
                ("", {**twelve, "enable_noise_reuse": False}, (None, None)),
                ("", spectrum, (None, SPECTRUM)),
                ("", {**spectrum, "spectrum_params": {"w": 0.5}}, (None, SpectrumParams(w=0.5))),
                ("0", {}, (None, None)),
                ("1", {}, (REUSE, None)),
                ("1", spectrum, (None, SPECTRUM)),
                ('{"warmup_steps": 12}', {}, (REUSE_12, None)),
                ('{"warmup_steps": 12}', on, (REUSE_12, None)),
                ('{"warmup_steps": 12}', {"noise_reuse_params": {}}, (REUSE, None)),
                ('{"warmup_steps": 12}', {"enable_noise_reuse": False}, (None, None)),
            ),
        ):
            environ = {"SGLANG_NEURON_WAN_NOISE_REUSE": default}
            refuse_unknown(environ)
            with self.subTest(cls=cls.__name__, default=default, given=given), patch.dict("os.environ", environ):
                self.assertEqual(self.resolve(cls, given), expected)
                self.assertLessEqual(given.keys(), cls.video_request_extra_fields())  # else the video API drops them

    def test_refused_before_queueing(self):
        for cls, given in itertools.product(
            self.classes,
            (
                {"enable_noise_reuse": "false"},
                {"enable_spectrum": "false"},
                {"enable_noise_reuse": True, "enable_spectrum": True},
                {"noise_reuse_params": {"warmup_steps": 12}, "enable_spectrum": True},
                {"noise_reuse_params": {"w": 0.5}},
                {"noise_reuse_params": {"window_size": 0}},
                {"enable_spectrum": True, "spectrum_params": {"w": 2.0}},
            ),
        ):
            with self.subTest(cls=cls.__name__, given=given), self.assertRaises((TypeError, ValueError)):
                cls(**given)


if __name__ == "__main__":
    unittest.main()
