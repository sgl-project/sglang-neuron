# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's EAR audio decoder with its Oobleck upsampler on one NeuronCore.

SGLang's :class:`Magi2EarVAE` decodes ``[A, 64]`` audio latents: two small transformer blocks over the ``A`` rows
(kept on the host, a few MFLOP), then an Oobleck decoder (convolutions, Snake activations and five transposed
convolutions, ~1.5 TFLOP at 540p) to 44.1 kHz stereo. The Oobleck decoder runs here as one Neuron graph; each
``ConvTranspose1d`` runs in its polyphase form (one ``Conv1d`` giving the ``stride`` output phases as channels, then
an interleave), since the transposed convolution itself does not lower well.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

#: neuronx-cc flags of the decoder graph
EAR_COMPILER_ARGS = (
    "--model-type=unet-inference",
    "--auto-cast=none",
    "--internal-max-instruction-limit=15000000",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
)


def polyphase_weight(conv: torch.nn.ConvTranspose1d) -> tuple[Tensor, int, int]:
    """``conv`` (kernel ``2 * stride``) as a ``Conv1d``: (weight [stride * C_out, C_in, K], left pad, right pad).

    Output ``n * s + p`` of the transposed convolution is ``sum_k W[:, :, k] x[i]`` over ``i * s + k - pad =
    n * s + p``: the input offsets ``i - n`` of phase ``p`` are ``q_p - j`` for the taps ``k = (p + pad) % s + j s``,
    ``q_p = (p + pad) // s``. The conv's taps cover every phase's offsets; phase ``p`` reads output channels
    ``[p * C_out, (p + 1) * C_out)``.
    """
    (s,), (pad,), (kernel,) = conv.stride, conv.padding, conv.kernel_size
    w = conv.weight.detach()  # [C_in, C_out, kernel]
    c_in, c_out, _ = w.shape
    taps = {}  # (phase, offset) -> kernel index
    for p in range(s):
        base, q = (p + pad) % s, (p + pad) // s
        for j, k in enumerate(range(base, kernel, s)):
            taps[(p, q - j)] = k
    lo = min(o for _, o in taps)
    hi = max(o for _, o in taps)
    weight = w.new_zeros(s, c_out, c_in, hi - lo + 1)
    for (p, o), k in taps.items():
        weight[p, :, :, o - lo] = w[:, :, k].T
    return weight.reshape(s * c_out, c_in, hi - lo + 1).contiguous(), -lo, hi


def _conv_t(x: Tensor, weight: Tensor, bias: Tensor, stride: int, left: int, right: int, length: int) -> Tensor:
    b, _, n = x.shape
    y = F.conv1d(F.pad(x, (left, right)), weight)  # [B, s * C_out, n]: offsets -left .. right around each input
    c_out = y.shape[1] // stride
    y = y.view(b, stride, c_out, n).permute(0, 2, 3, 1).reshape(b, c_out, n * stride)
    return y[:, :, :length] + bias.view(1, -1, 1)


def _snake(m, x: Tensor) -> Tensor:
    alpha, beta = (torch.exp(m.alpha), torch.exp(m.beta)) if m.logscale else (m.alpha, m.beta)
    return x + (beta + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)


def _residual(m, x: Tensor) -> Tensor:
    y = m.conv1(_snake(m.snake1, x))
    return x + m.conv2(_snake(m.snake2, y))


class OobleckForward(torch.nn.Module):
    """``OobleckDecoder.forward`` with polyphase transposed convolutions (weight-norm folded first)."""

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
        self.phases = []
        for i, block in enumerate(decoder.block):
            conv = block.conv_t1
            weight, left, right = polyphase_weight(conv)
            self.register_buffer(f"phase_weight_{i}", weight)
            self.phases.append((conv.stride[0], left, right, conv.padding[0], conv.kernel_size[0],
                                conv.output_padding[0]))

    def forward(self, x: Tensor) -> Tensor:
        d = self.decoder
        x = d.conv1(x)
        for i, block in enumerate(d.block):
            s, left, right, pad, kernel, extra = self.phases[i]
            length = (x.shape[-1] - 1) * s - 2 * pad + kernel + extra
            x = _conv_t(_snake(block.snake1, x), getattr(self, f"phase_weight_{i}"), block.conv_t1.bias, s, left,
                        right, length)
            for unit in (block.res_unit1, block.res_unit2, block.res_unit3):
                x = _residual(unit, x)
        return d.conv2(_snake(d.snake1, x))


class NeuronEarDecoder:
    """``Magi2EarVAE.decode`` with the Oobleck decoder on ``device`` (one graph per latent length)."""

    def __init__(self, ear, device):
        ear.fold_weight_norm()
        self.ear = ear
        self.device = device
        self.forward = None  # on the device at the first decode
        self._graphs = {}

    def _graph(self, length: int):
        graph = self._graphs.get(length)
        if graph is None:
            from sglang_neuron.diffusion.models.magi2.graphs import compile_graph

            if self.forward is None:
                self.forward = OobleckForward(self.ear.decoder).to(self.device)
            graph = self._graphs[length] = compile_graph(self.forward, EAR_COMPILER_ARGS,
                                                         f"audio decoder graph for {length} latents")
        return graph

    @torch.no_grad()
    def decode(self, latents: Tensor, host: bool = False) -> Tensor:
        """[A, 64] normalized rows -> [2, A * 1024] fp32 stereo samples on the host; ``host``: the whole decode on
        the host (SGLang's ``Magi2EarVAE.decode``), the device's HBM left alone."""
        ear = self.ear
        if host:
            return ear.decode(latents).float()
        x = latents.to(ear.mean) * ear.std + ear.mean
        positions = torch.arange(x.shape[0], dtype=torch.float32)
        phase = torch.outer(positions, ear.inv_freq).repeat(1, 2).unsqueeze(1)
        cos, sin = phase.cos(), phase.sin()
        attention = ear._get_attention_impl(False)
        x = x.unsqueeze(0)
        for layer in ear.layers:
            x = layer(x, cos, sin, attention)
        out = self._graph(x.shape[1])(x.transpose(1, 2).contiguous().to(self.device))
        return out.cpu()[0]
