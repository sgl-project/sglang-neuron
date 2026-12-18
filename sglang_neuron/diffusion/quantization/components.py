# SPDX-License-Identifier: Apache-2.0
"""The DiT quantization that a launch asks for, resolved per DiT component as SGLang's transformer
loader resolves it (``_server_args_for_transformer_component``)."""

from __future__ import annotations


def dit_quantizations(
    server_args, model: str, components: tuple[str, ...]
) -> dict[str, tuple[str | None, list[str] | None]]:
    """Each of ``components``' quantization method and ignored layers: ``--<component>-quantization``
    and ``--component-quantization-ignored-layers.<component>`` over ``--quantization`` and
    ``--quantization-ignored-layers``. Another component's quantization or ignored layers are
    refused: the Neuron models load their text encoders and VAEs unquantized."""
    per_component = dict(getattr(server_args, "component_quantizations", None) or {})
    ignored = dict(getattr(server_args, "component_quantization_ignored_layers", None) or {})
    flags = [f"--{name.replace('_', '-')}-quantization" for name in per_component]
    flags += [f"--component-quantization-ignored-layers.{name}" for name in ignored]
    names = [*per_component, *ignored]
    others = [flag for flag, name in zip(flags, names) if name not in components]
    if others:
        raise ValueError(
            f"{model} on Neuron quantizes only {', '.join(components)}; launch without "
            + ", ".join(sorted(others))
        )
    return {
        name: (
            per_component.get(name, getattr(server_args, "quantization", None)),
            ignored.get(name, getattr(server_args, "quantization_ignored_layers", None)),
        )
        for name in components
    }
