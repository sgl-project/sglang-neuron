# SPDX-License-Identifier: Apache-2.0

# TRN2 uses e4m3 (with inf), max finite = 240.
# TRN3 uses e4m3fn (no inf), max finite = 448.
_FP8_E4M3_MAX = 240.0
_FP8_E4M3FN_MAX = 448.0


def _resolve_fp8_clamp_max() -> float:
    from sglang_neuron.backend import envs
    from sglang_neuron.backend.stack import get_platform_target

    try:
        target = get_platform_target()
    except RuntimeError:
        # No platform override and no NRT (bare CPU run).
        # CPU supports finite FP8 dtypes, so use the e4m3fn max.
        if envs.SGLANG_NEURON_CPU_MODE:
            return _FP8_E4M3FN_MAX
        raise

    if target.startswith("trn3"):
        return _FP8_E4M3FN_MAX
    else:
        return _FP8_E4M3_MAX


# Resolved once at import time so it's a constant during torch.compile tracing.
FP8_CLAMP_MAX: float = _resolve_fp8_clamp_max()


def nki_fp8_e4m3fn():
    """The NKI dtype a kernel gets for an FP8 argument that must match its torch.float8_e4m3fn tensors.

    NKI compiles torch.float8_e4m3fn as Trn2's legacy e4m3 under UNSAFE_FP8FNCAST=1 and as OCP e4m3fn otherwise;
    neuronx-cc 2.29 (Neuron SDK 2.34) rejects a graph that mixes the two (NCC_EOCP001)."""
    import os

    import nki.language as nl

    return nl.float8_e4m3 if os.environ.get("UNSAFE_FP8FNCAST") == "1" else nl.float8_e4m3fn
