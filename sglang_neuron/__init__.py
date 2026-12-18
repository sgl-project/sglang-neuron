from importlib.util import find_spec


def activate() -> str | None:
    """Return the platform class when ``torch_neuronx`` is importable.

    sglang calls this from its plugin entry point; returning ``None``
    leaves the platform unset so other backends can claim it.
    """
    if find_spec("torch_neuronx") is None:
        return None
    # before SGLang imports transformers, whose torchao quantizer would otherwise import torch_neuronx (torchao_neuron)
    from sglang_neuron import torchao_neuron

    torchao_neuron.install()
    return "sglang_neuron.platform.NeuronSRTPlatform"
