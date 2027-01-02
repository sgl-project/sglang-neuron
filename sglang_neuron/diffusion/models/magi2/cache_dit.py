# SPDX-License-Identifier: Apache-2.0
"""Cache-DiT for the Neuron MAGI-2 DiT: SGLang's MAGI-2 Base preset (DBCache with a static step mask and TaylorSeer)
as fixed-shape Neuron graphs.

What SGLang's MAGI-2 Base runs with ``enable_cache_dit`` (``Magi2BaseDenoisingStage``'s knobs, cache-dit 1.5.0's
``CachedBlocks_Pattern_3_4_5`` and SGLang's ``runtime/cache/magi2_cache.py``):

- the 16-step mask of the preset (default ``magi2_base_16step`` = ``magi2_s5``: steps 8, 10, 11, 13 and 14 are cached,
  the other 11 computed), static policy: the mask alone decides, no residual-diff test;
- every step runs the first ``Fn`` (2) and the last ``Bn`` (2) blocks on every row. A computed step also runs the
  middle blocks and records their residual ``R = s(after block 40 - Bn) - s(after block Fn)``, the whole four-stream
  mHC state [rows, 4, 6144] (the blocks' ``hidden_states``); a cached step replaces the middle blocks by
  ``s(after block Fn) + approx(R)``;
- ``approx`` is TaylorSeer per modality of the row: video order ``taylorseer_order`` (2), audio ``ts_o1`` (first
  order), text ``plain`` (the last residual); the derivatives are finite differences over the computed steps (in steps,
  not in time), evaluated ``elapsed`` steps after the last computed one;
- SGLang on CUDA also recomputes the audio and text rows of the middle blocks against the video keys / values cached
  on the step before a cached run (``audio_never_skip``, its ``Magi2AsymCacheController``); Ascend runs without it,
  and so does this module (``audio_never_skip`` must be false).

With MAGI-2's layout, Fn = Bn = 2 are exactly its dense layers (0, 1, 38, 39): a cached step runs no MoE layer.

On Neuron the state (the last residual and its two derivatives, one tensor each of a rank's rows) lives in HBM; two
elementwise graphs, with no collective, update it after a computed step's middle blocks and apply it on a cached
step. The host replays TaylorSeer's step bookkeeping once a request (every step's window, elapsed steps and which
derivatives exist) and uploads each step's coefficients before the loop, so the graphs take them as inputs and the
loop does no host-device copy.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from itertools import groupby

import torch
from torch import Tensor

logger = logging.getLogger(__name__)

VIDEO, AUDIO, TEXT = 0, 1, 2

# ---------------------------------------------------------------------------
# The presets (SGLang's _MAGI2_BASE_16STEP_PRESETS; read from SGLang when it has them)
# ---------------------------------------------------------------------------


def _mask_from_skipped_steps(*skipped: int) -> tuple[int, ...]:
    return tuple(int(step not in skipped) for step in range(16))


_LOCAL_DEFAULT_MASK = _mask_from_skipped_steps(8, 10, 11, 13, 14)
_LOCAL_PRESETS = {
    **dict.fromkeys(("magi2_base_16step", "magi2_s5", "magi2_w8_s5", "balanced"),
                    ("magi2_base_16step", _LOCAL_DEFAULT_MASK)),
    "magi2_w6_s5_legacy": ("magi2_w6_s5_legacy", _mask_from_skipped_steps(6, 8, 10, 11, 13)),
    **dict.fromkeys(("magi2_base_16step_fast", "magi2_fast", "magi2_s6", "fast"),
                    ("magi2_base_16step_fast", _mask_from_skipped_steps(6, 8, 10, 11, 13, 14))),
    **dict.fromkeys(("magi2_s4_audio_lossless", "magi2_s4", "magi2_w9_s4", "magi2_audio_lossless"),
                    ("magi2_s4_audio_lossless", _mask_from_skipped_steps(9, 11, 13, 14))),
    **dict.fromkeys(("magi2_s4_nonconsec", "magi2_w8_s4"), ("magi2_s4_nonconsec", _mask_from_skipped_steps(8, 10, 12, 14))),
    **dict.fromkeys(("magi2_s3_audio_safe", "magi2_s3"), ("magi2_s3_audio_safe", _mask_from_skipped_steps(7, 10, 13))),
    **dict.fromkeys(("magi2_s7", "magi2_ultra"), ("magi2_s7_ultra", _mask_from_skipped_steps(5, 7, 9, 10, 11, 13, 14))),
}


def _presets() -> tuple[tuple[int, ...], dict]:
    """(the default 16-step mask, the presets {alias: (name, mask)}): SGLang's when it defines them."""
    try:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import base_denoising
    except ImportError:
        return _LOCAL_DEFAULT_MASK, _LOCAL_PRESETS
    default = getattr(base_denoising, "_MAGI2_BASE_DEFAULT_16STEP_SCM_MASK", _LOCAL_DEFAULT_MASK)
    return tuple(default), dict(getattr(base_denoising, "_MAGI2_BASE_16STEP_PRESETS", _LOCAL_PRESETS))


#: SGLang's MAGI-2 Base defaults (``_MAGI2_BASE_DEFAULT_CACHE_DIT_KNOBS`` and the modality calibrators)
DEFAULTS = {
    "Fn_compute_blocks": ("SGLANG_CACHE_DIT_FN", 2),
    "Bn_compute_blocks": ("SGLANG_CACHE_DIT_BN", 2),
    "enable_taylorseer": ("SGLANG_CACHE_DIT_TAYLORSEER", True),
    "taylorseer_order": ("SGLANG_CACHE_DIT_TS_ORDER", 2),
    "modality_audio_calibrator": ("SGLANG_CACHE_DIT_MODALITY_AUDIO_CALIBRATOR", "ts_o1"),
    "modality_text_calibrator": ("SGLANG_CACHE_DIT_MODALITY_TEXT_CALIBRATOR", "plain"),
    "modality_audio_alpha1": ("SGLANG_CACHE_DIT_MODALITY_AUDIO_ALPHA1", 1.0),
    "modality_audio_beta2": ("SGLANG_CACHE_DIT_MODALITY_AUDIO_BETA2", 0.5),
}
#: request keys that only steer what this module does not run, accepted at their no-op values
_NOOP_KEYS = {
    "max_warmup_steps", "max_continuous_cached_steps", "residual_diff_threshold",  # the static mask overrides them
    "modality_audio_schedule_shift",  # only time_o1 reads it
}
_SUPPORTED_CALIBRATORS = (None, "same", "plain", "ts_o1", "ts_o2")
#: the state's storage: fp32 holds SGLang's numerics exactly: its video rows' state is BF16 (every op rounded to
#: BF16 here too), its audio / text rows' FP32; 3 x rows x 24576 x 4 bytes a rank = 0.27 GB at 540p (912 rows),
#: 1.05 GB at 720p (~3550 rows). bf16 halves that, rounding the audio / text rows' state to BF16 as well. The default
#: is fp32 with FP8 experts and bf16 with BF16 experts: their weights leave no room for the fp32 state at 540p (the
#: video decoder then fails to load). MAGI2_CACHE_DIT_STATE_DTYPE (fp32 / bf16) overrides it.
STATE_DTYPE = os.environ.get("MAGI2_CACHE_DIT_STATE_DTYPE")


def _truthy(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def cache_dit_requested(enable) -> bool:
    """The request's ``enable_cache_dit``, else the server default (``SGLANG_CACHE_DIT_ENABLED``)."""
    if enable is None:
        return _truthy(os.environ.get("SGLANG_CACHE_DIT_ENABLED", "0"))
    return bool(enable)


# ---------------------------------------------------------------------------
# The calibrator of each modality (magi2_cache._Magi2ModalitySplitCalibrator._make_slice_calibrator)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SliceRule:
    """How a modality's rows approximate the residual ``elapsed`` steps after the last computed one, from the
    residual ``d0`` and its derivatives ``d1``, ``d2``: ``plain`` = d0; ``ts`` = TaylorSeer of ``order``."""

    kind: str  # "plain" | "ts" | "none" (no calibrator: the last residual, as plain)
    order: int = 0
    alpha1: float = 1.0
    beta2: float = 1.0
    #: SGLang keeps this modality's state in BF16 (the hidden dtype; every op rounds), else in FP32
    bf16: bool = True

    def coefficients(self, elapsed: int, valid: tuple[bool, bool, bool]) -> tuple[float, float]:
        """(c1, c2) of ``approx = d0 + c1 * d1 + c2 * d2``; ``valid`` says which of d0..d2 TaylorSeer holds."""
        if self.kind != "ts":
            return 0.0, 0.0
        e = float(elapsed)
        if self.alpha1 == 1.0 and self.beta2 == 1.0:
            # TaylorSeerState.approximate: sum_i d_i e^i / i!, stopping at the first missing derivative
            c = [0.0, 0.0]
            for i in (1, 2):
                if i > self.order or not valid[i]:
                    break
                c[i - 1] = e ** i / math.factorial(i)
            return c[0], c[1]
        # _ModalitySliceCalibrator.approximate's tuned path
        c1 = self.alpha1 * e if self.order >= 1 and valid[1] else 0.0
        c2 = 0.5 * self.beta2 * e * e if self.order >= 2 and valid[2] else 0.0
        return c1, c2


def _slice_rules(taylorseer: bool, order: int, audio_mode, text_mode, alpha1: float, beta2: float
                 ) -> tuple[SliceRule, SliceRule, SliceRule]:
    if not taylorseer:
        return (SliceRule("none", bf16=True),) * 3
    if audio_mode in (None, "same") and text_mode in (None, "same"):
        # no modality split: cache-dit's TaylorSeerCalibrator of ``order`` on every row
        return (SliceRule("ts", order, bf16=True),) * 3
    audio = audio_mode if audio_mode not in (None, "same") else "ts"
    text = text_mode if text_mode not in (None, "same") else audio

    def rule(mode, is_video, is_audio):
        mode = "ts" if is_video else mode
        mode_order = {"plain": 0, "ts_o1": 1, "ts_o2": 2}.get(mode, order)
        tuned = is_audio and mode in ("ts_o1", "ts_o2")
        a1 = alpha1 if tuned else 1.0
        b2 = 0.0 if mode == "ts_o1" else beta2 if tuned and mode == "ts_o2" else 1.0
        # video rows: the hidden dtype; audio and text rows: FP32 (avoids BF16 finite-difference error)
        return SliceRule("plain" if mode == "plain" else "ts", mode_order, a1, b2, bf16=is_video)

    return rule("ts", True, False), rule(audio, False, True), rule(text, False, False)


# ---------------------------------------------------------------------------
# The settings of a request
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CacheDitSettings:
    preset: str
    mask: tuple[int, ...]
    fn: int
    bn: int
    rules: tuple[SliceRule, SliceRule, SliceRule]
    state_dtype: torch.dtype = torch.float32

    @property
    def max_order(self) -> int:
        return max(r.order if r.kind == "ts" else 0 for r in self.rules)

    @property
    def cached_steps(self) -> list[int]:
        return [i for i, keep in enumerate(self.mask) if not keep]

    @classmethod
    def resolve(cls, enable, params: dict | None, num_steps: int, num_layers: int = 40,
                env=os.environ, fp8: bool = True) -> "CacheDitSettings | None":
        """The request's Cache-DiT settings (None when it is off), as SGLang's MAGI-2 Base stage resolves them;
        what this module does not run raises ``ValueError``."""
        if not cache_dit_requested(enable):
            return None
        params = dict(params or {})
        try:  # SGLang's own key check (unknown keys fail the request)
            from sglang.multimodal_gen.runtime.cache.cache_dit_integration import resolve_cache_dit_request_overrides
        except ImportError:
            pass
        else:
            params = resolve_cache_dit_request_overrides(params)
        unsupported = []
        for key in ("enable_dmd", "enable_adaptive_rdt", "audio_never_skip"):
            if _truthy(params.get(key, False)):
                unsupported.append(f"{key}=True")
        if _truthy(env.get("SGLANG_CACHE_DIT_AUDIO_NEVER_SKIP", "0")) and "audio_never_skip" not in params:
            unsupported.append("SGLANG_CACHE_DIT_AUDIO_NEVER_SKIP")
        for key in ("secondary", "scm_compute_bins", "scm_cache_bins"):
            if params.get(key) is not None:
                unsupported.append(key)
        policy = params.get("scm_policy", env.get("SGLANG_CACHE_DIT_SCM_POLICY", "static"))
        if policy != "static":
            unsupported.append(f"scm_policy={policy!r}")
        for key in ("SGLANG_CACHE_DIT_SCM_COMPUTE_BINS", "SGLANG_CACHE_DIT_SCM_CACHE_BINS"):
            if env.get(key):
                unsupported.append(key)

        default_mask, presets = _presets()
        raw = params.get("scm_preset", env.get("SGLANG_CACHE_DIT_SCM_PRESET"))
        if num_steps != len(default_mask):
            unsupported.append(f"{num_steps} steps (the presets are {len(default_mask)}-step)")
        if raw is None:
            if "residual_diff_threshold" in params or "SGLANG_CACHE_DIT_RDT" in env:
                unsupported.append("residual_diff_threshold without scm_preset (dynamic caching)")
            name, mask = "magi2_base_16step", tuple(default_mask)
        else:
            entry = presets.get(str(raw).strip().lower())
            if entry is None:
                raise ValueError(f"unknown MAGI-2 Cache-DiT preset {raw!r}; one of {sorted(presets)}")
            name, mask = entry[0], tuple(entry[1])

        def knob(key):
            if key in params:
                return params[key]
            env_name, default = DEFAULTS[key]
            value = env.get(env_name)
            if value is None:
                return default
            return type(default)(value) if not isinstance(default, bool) else _truthy(value)

        fn, bn = int(knob("Fn_compute_blocks")), int(knob("Bn_compute_blocks"))
        if fn < 0 or bn < 0 or max(fn, num_layers - bn) - fn < 1:
            unsupported.append(f"Fn={fn}, Bn={bn} with {num_layers} layers (no middle block to cache)")
        taylorseer = _truthy(knob("enable_taylorseer"))
        order = int(knob("taylorseer_order"))
        if taylorseer and order not in (1, 2):
            unsupported.append(f"taylorseer_order={order}")
        audio_mode, text_mode = knob("modality_audio_calibrator"), knob("modality_text_calibrator")
        for label, mode in (("modality_audio_calibrator", audio_mode), ("modality_text_calibrator", text_mode)):
            if mode not in _SUPPORTED_CALIBRATORS:
                unsupported.append(f"{label}={mode!r}")
        if unsupported:
            raise ValueError(f"MAGI-2 Cache-DiT on Neuron does not support: {', '.join(unsupported)}")
        rules = _slice_rules(taylorseer, order, audio_mode, text_mode, float(knob("modality_audio_alpha1")),
                             float(knob("modality_audio_beta2")))
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[STATE_DTYPE or ("fp32" if fp8 else "bf16")]
        if dtype == torch.bfloat16:
            rules = tuple(SliceRule(r.kind, r.order, r.alpha1, r.beta2, bf16=True) for r in rules)
        return cls(preset=name, mask=mask, fn=fn, bn=bn, rules=rules, state_dtype=dtype)


# ---------------------------------------------------------------------------
# TaylorSeer's step bookkeeping, replayed on the host
# ---------------------------------------------------------------------------


@dataclass
class StepAction:
    """What step ``step`` does: ``compute`` (and ``update`` the state: ``init`` it, or advance it with window
    ``window`` and derivative flags ``a1`` / ``a2``) or apply the coefficients ``coeffs`` (c1, c2 a modality)."""

    step: int
    compute: bool
    update: bool = False
    init: bool = False
    update_coeffs: tuple[float, float, float] = (1.0, 0.0, 0.0)  # window, a1, a2
    coeffs: tuple[float, ...] = (0.0,) * 6  # (c1, c2) of video, audio, text
    elapsed: int = 0


def plan_steps(settings: CacheDitSettings, num_steps: int) -> list[StepAction]:
    """Each step's action, replaying cache-dit's ``TaylorSeerState`` (created at its first update, so its step
    counter starts one behind; first derivatives from its third update on) over the mask."""
    mask = list(settings.mask) + [1] * max(0, num_steps - len(settings.mask))
    n = settings.max_order
    cached = [i for i in range(num_steps) if not mask[i]]
    computed = [i for i in range(num_steps) if mask[i]]
    # the updates a cached step reads: from the (n + 1)-th last computed step before the first cached one (an earlier
    # residual reaches no approximation: d_{k} at a step only feeds d_{k+1} at the next update), to the last cached
    if cached:
        before = [i for i in computed if i < cached[0]]
        first_update = before[-(n + 1)] if len(before) > n else (before[0] if before else 0)
        last_update = cached[-1]
    else:
        first_update, last_update = num_steps, -1
    created, cs, last = False, -1, -1
    valid = (False, False, False)
    actions = []
    device_initialized = False
    for i in range(num_steps):
        if created:
            cs += 1
        if mask[i]:
            if not created:
                created = True
            window = cs - last
            new = [True, False, False]
            for k in range(n):
                if valid[k] and cs > 1:
                    new[k + 1] = True
                else:
                    break
            valid, last = tuple(new), cs
            update = first_update <= i < last_update
            init = update and not device_initialized
            device_initialized |= update
            actions.append(StepAction(i, True, update=update, init=init,
                                      update_coeffs=(float(window or 1), float(valid[1]), float(valid[2]))))
        else:
            if not created:
                raise ValueError(f"Cache-DiT step {i} is cached before any computed step")
            e = cs - last
            coeffs = tuple(c for rule in settings.rules for c in rule.coefficients(e, valid))
            actions.append(StepAction(i, False, coeffs=coeffs, elapsed=e))
    return actions


# ---------------------------------------------------------------------------
# The graphs (pure torch: the host runs them as they are, the device compiles them)
# ---------------------------------------------------------------------------


def _row_value(masks: list[Tensor], k: Tensor, first: int, stride: int = 1) -> Tensor:
    """Each row's modality's value of ``k`` [1, *]: column ``first + stride * modality`` -> [rows, 1] fp32."""
    out = masks[VIDEO] * k[:, first:first + 1]
    for m in (AUDIO, TEXT):
        col = first + stride * m
        out = out + masks[m] * k[:, col:col + 1]
    return out


def _round(x: Tensor, bf16_rows: Tensor) -> Tensor:
    """x fp32 with the rows that SGLang holds in BF16 rounded to BF16 (0 / 1 arithmetic, no select)."""
    return x + bf16_rows * (x.to(torch.bfloat16).float() - x)


def init_state(s_fn: Tensor, s_mid: Tensor, dtype: torch.dtype):
    """The first update: the residual (in the hidden dtype, as cache-dit's ``hidden - original``), no derivative."""
    r = (s_mid.float() - s_fn.float()).to(s_mid.dtype)
    zeros = torch.zeros_like(r, dtype=dtype)
    return r.to(dtype), zeros, zeros.clone()


def update_state(s_fn: Tensor, s_mid: Tensor, y: Tensor, d1: Tensor, masks: list[Tensor], k: Tensor):
    """TaylorSeerState.update: the residual ``R`` of the middle blocks and its finite differences over the window,
    ``d1 = (R - R_prev) / w``, ``d2 = (d1 - d1_prev) / w``, each op rounded to BF16 on the rows SGLang holds in BF16.
    ``k`` [1, 6] fp32: the window (1 when there is none), 1 / 0 for whether the first and the second derivative exist,
    then whether video, audio, text rows are BF16. The old second derivative is not read."""
    bf16_rows = _row_value(masks, k, 3)
    w, a1, a2 = k[:, 0:1], k[:, 1:2], k[:, 2:3]
    r = (s_mid.float() - s_fn.float()).to(s_mid.dtype).float()
    d1_new = _round(_round(r - y.float(), bf16_rows) / w, bf16_rows) * a1
    d2_new = _round(_round(d1_new - d1.float(), bf16_rows) / w, bf16_rows) * a2
    return r.to(y.dtype), d1_new.to(y.dtype), d2_new.to(y.dtype)


def apply_cache(s_fn: Tensor, y: Tensor, d1: Tensor, d2: Tensor, masks: list[Tensor], k: Tensor) -> Tensor:
    """The middle blocks' output on a cached step, ``s_fn + approx``: ``approx = (R + c1 d1) + c2 d2`` with each row's
    modality's (c1, c2) (each op rounded to BF16 on the BF16 rows, as TaylorSeerState.approximate in BF16), then
    cache-dit's ``approx.to(hidden dtype) + hidden``. ``k`` [1, 9] fp32: (c1, c2) of video, audio, text, then whether
    video, audio, text rows are BF16; ``masks``: a rank's rows' one-hot modality [rows, 1]."""
    bf16_rows = _row_value(masks, k, 6)
    c1, c2 = _row_value(masks, k, 0, 2), _row_value(masks, k, 1, 2)
    approx = _round(y.float() + _round(c1 * d1.float(), bf16_rows), bf16_rows)
    approx = approx + _round(c2 * d2.float(), bf16_rows)
    return approx.to(s_fn.dtype) + s_fn


# ---------------------------------------------------------------------------
# A request's cache
# ---------------------------------------------------------------------------


#: The Cache-DiT graphs of this process, by Magi2NeuronCacheDiT._compiled's key
_GRAPHS: dict = {}


@dataclass
class Magi2NeuronCacheDiT:
    """One request's Cache-DiT: ``begin`` before the denoising loop, ``run_layers`` as each step's layer loop,
    ``end`` after (frees the state)."""

    settings: CacheDitSettings
    device: object
    _actions: list = field(default_factory=list)
    _step_inputs: list = field(default_factory=list)
    #: the state on the host between its uses (BF16 experts at 720p: a rank's HBM has no room for it next to the
    #: layers' activations once the decoders' graphs are loaded)
    host_state: bool = False
    _state: tuple | None = None
    _step: int = -1

    def _keep(self, state: tuple) -> tuple:
        return tuple(t.cpu() for t in state) if self.host_state else state

    def _use(self, state: tuple) -> tuple:
        return tuple(t.to(self.device) for t in state) if self.host_state else state

    def _compiled(self, key: tuple, fn):
        """The process's graph for ``key`` (its name, then any constant ``fn`` closes over): an object lives for one
        request, the graphs for the server's life, so a warmed-up server's requests reuse the warmup's graphs."""
        if torch.device(self.device).type == "cpu":
            return fn
        graph = _GRAPHS.get(key)
        if graph is None:
            from sglang_neuron.diffusion.models.magi2.graphs import compile_graph
            from sglang_neuron.diffusion.models.magi2.dit import COMPILER_ARGS

            graph = _GRAPHS[key] = compile_graph(fn, COMPILER_ARGS, f"Cache-DiT {key[0]} graph")
        return graph

    def begin(self, num_steps: int) -> None:
        self._actions = plan_steps(self.settings, num_steps)
        # every step's coefficients on the device now: no host-device copy in the loop
        self._step_inputs = []
        bf16 = tuple(float(r.bf16) for r in self.settings.rules)
        for a in self._actions:
            values = (a.update_coeffs if a.compute else a.coeffs) + bf16
            self._step_inputs.append(torch.tensor([values], dtype=torch.float32).to(self.device))
        self._state, self._step = None, -1
        logger.info("MAGI-2 Cache-DiT %s: Fn=%d Bn=%d, cached steps %s (elapsed %s), rules %s", self.settings.preset,
                    self.settings.fn, self.settings.bn, self.settings.cached_steps,
                    [a.elapsed for a in self._actions if not a.compute], self.settings.rules)

    def end(self) -> None:
        self._state, self._step_inputs, self._step = None, [], -1

    def is_cached(self, step: int) -> bool:
        return not self._actions[step].compute

    def run_layers(self, layers, layer_fn, s: Tensor, masks: list[Tensor]) -> Tensor:
        """The layer loop of the next step: ``layer_fn(layer, s) -> s`` on this rank's rows ``s``, ``masks`` the rows'
        one-hot modality [rows, 1] fp32 (the step plan's ``own_masks``)."""
        self._step += 1
        if self._step >= len(self._actions):
            raise RuntimeError(f"Cache-DiT planned {len(self._actions)} steps, step {self._step} ran")
        action, k = self._actions[self._step], self._step_inputs[self._step]
        n = len(layers)
        fn, bn = self.settings.fn, self.settings.bn
        mid_end = max(fn, n - bn)
        for w in layers[:fn]:
            s = layer_fn(w, s)
        if action.compute:
            s_fn = s
            for w in layers[fn:mid_end]:
                s = layer_fn(w, s)
            if action.update:
                if action.init or self._state is None:
                    dtype = self.settings.state_dtype
                    self._state = self._keep(
                        self._compiled(("init", dtype), lambda a, b: init_state(a, b, dtype))(s_fn, s))
                else:
                    y, d1 = self._use(self._state[:2])
                    self._state = None  # the old state is dead once the graph has read it
                    self._state = self._keep(self._compiled(("update",), update_state)(s_fn, s, y, d1, masks, k))
                    del y, d1
            del s_fn
            if self._step >= max((a.step for a in self._actions if not a.compute), default=-1):
                self._state = None  # no cached step left: free the state before the last layers
        else:
            if self._state is None:
                raise RuntimeError(f"Cache-DiT step {self._step} is cached with no state")
            s = self._compiled(("apply",), apply_cache)(s, *self._use(self._state), masks, k)
        for w in layers[mid_end:]:
            s = layer_fn(w, s)
        return s


def summary(settings: CacheDitSettings) -> dict:
    """The request's Cache-DiT, for the metrics / logs."""
    runs = [sum(1 for _ in g) for flag, g in groupby(settings.mask) if flag == 0]
    return {"preset": settings.preset, "cached_steps": settings.cached_steps, "fn": settings.fn, "bn": settings.bn,
            "longest_cached_run": max(runs, default=0)}
