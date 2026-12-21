# SPDX-License-Identifier: Apache-2.0
"""A TP rank's Vidu ``GatedMLP`` on FLUX.3's ROW FP8 MLP (``kernels/flux3.fp8_mlp``): e4m3 rows (one scale a row)
and e4m3 weights (one scale a column) on the TensorE's double-row matmul, twice its BF16 rate on Trn2. The weights are
quantized from the dequantized BF16 checkpoint on the host: Trn2's e4m3 (max 240) bits as uint8, as every FP8 tensor
crosses the torch boundary (torch has no Trainium2 e4m3 dtype). Their HBM is half the BF16 copies'."""

from __future__ import annotations

import os

import torch
from torch import Tensor, nn

#: Trainium2 e4m3's largest finite value (``nl.float8_e4m3``).
E4M3_MAX = 240.0


def quantize(weight: Tensor) -> tuple[Tensor, Tensor]:
    """[K, N] -> its e4m3 bits as uint8 [K, N] and the [128, N] fp32 column scales ``fp8_mlp`` takes, on the host."""
    w = weight.detach().cpu().float()
    scale = w.abs().amax(0, keepdim=True).clamp_min(1e-12) / E4M3_MAX
    bits = (w / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return bits.to(weight.device), scale.expand(128, -1).contiguous().to(weight.device)


#: VIDU_FP8_MLP_KERNEL: ``swiglu`` runs FP8Weights on kernels/swiglu_fp8 (one launch: weight-stationary gate / up whose
#: PSUM is already the down projection's layout), else nkilib's ROW FP8 MLP (kernels/flux3.fp8_mlp).
_SWIGLU = os.environ.get("VIDU_FP8_MLP_KERNEL")
_swiglu = None
#: Fewer rows stay on nkilib's: the kernel splits its 128-row tiles over the LNC programs (each needs one), and a few
#: rows gain nothing.
_SWIGLU_MIN_ROWS = 1024


def swiglu_kernel() -> bool:
    """``VIDU_FP8_MLP_KERNEL`` ``swiglu`` (default on one device, a world of 4 ranks or fewer; ``nkilib`` the ROW FP8
    MLP): per core at the refiner's [8112, 4096] x 2720 shard 2.12 ms against nkilib's 2.65 ms in a graph (76.5% /
    61.3% of the FP8 peak). One-device Editing Mini 7.11 -> 7.01 s (refiner window 256.8 -> 249.6 ms), Avatar Mini
    7.01 -> 6.78 s (synced, one prompt); from the BF16 MLPs' video 29.9 / 21.5 dB against nkilib's 29.6 / 23.5 dB."""
    if _SWIGLU is not None:
        return _SWIGLU == "swiglu"
    import torch.distributed as dist

    return dist.is_initialized() and dist.get_world_size() <= 4


def _swiglu_launch():
    global _swiglu
    if _swiglu is None:
        from sglang_neuron.diffusion.kernels.swiglu_fp8 import swiglu_fp8_mlp
        from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel

        _swiglu = wrap_nki_kernel(swiglu_fp8_mlp, supported_lnc=(1, 2))
    return _swiglu


class FP8Weights(nn.Module):
    """A SwiGLU MLP shard's gate and up [H, I] and down [I, H] as e4m3 with their column scales, and the AdaLN quant's
    unit modulation."""

    def __init__(self, gate: Tensor, up: Tensor, down: Tensor):
        super().__init__()
        for name, w in (("gate", gate), ("up", up), ("down", down)):
            bits, scale = quantize(w)
            self.register_buffer(name, bits, persistent=False)
            self.register_buffer(f"{name}_scale", scale, persistent=False)
        hidden = gate.shape[0]
        self.register_buffer("ones", torch.ones(1, hidden, dtype=torch.bfloat16, device=gate.device), persistent=False)
        self.register_buffer("zeros", torch.zeros(1, hidden, dtype=torch.bfloat16, device=gate.device), persistent=False)

    def forward(self, rows: Tensor) -> Tensor:
        """[S, H] BF16 rows -> [S, H]: this shard's ``silu(x @ gate) * (x @ up) @ down`` (partial over TP)."""
        if swiglu_kernel() and rows.shape[0] >= _SWIGLU_MIN_ROWS:
            from sglang_neuron.diffusion.kernels.swiglu_fp8 import swiglu_fp8_mlp_call

            return swiglu_fp8_mlp_call(_swiglu_launch(), rows.contiguous(), self.gate, self.up, self.down,
                                       self.gate_scale, self.up_scale, self.down_scale)
        from sglang_neuron.diffusion.kernels.flux3 import fp8_mlp

        return fp8_mlp(rows[None], self.ones, self.zeros, self.gate, self.up, self.down, self.gate_scale,
                       self.up_scale, self.down_scale)[0]


class FP8GatedMLP(nn.Module):
    """``GatedMLP`` (TP, its fc1 the shard's gate rows then up rows) on :class:`FP8Weights`, then its all-reduce."""

    def __init__(self, mlp):
        super().__init__()
        fc1, fc2 = mlp.linear_fc1.weight, mlp.linear_fc2.weight  # [2 * inner, H], [H, inner]
        inner = fc1.shape[0] // 2
        self.weights = FP8Weights(fc1[:inner].T, fc1[inner:].T, fc2.T)
        self.tp_group = mlp.tp_group

    def forward(self, x: Tensor) -> Tensor:
        rows = x.reshape(-1, x.shape[-1])
        out = self.weights(rows).reshape(x.shape)
        return out if self.tp_group is None else self.tp_group.all_reduce(out).to(x.dtype)


def convert_backbone(model: nn.Module, names=("x_mlp", "c_mlp")) -> int:
    """Swap the backbone blocks' ``names`` MLPs (TP-sharded, BF16) for :class:`FP8GatedMLP`; returns the count. Avatar's
    ``a_mlp`` (its few audio rows) stays BF16."""
    count = 0
    for block in model.vidu_blocks:
        for name in names:
            mlp = getattr(block, name, None)
            if mlp is not None and getattr(mlp, "tp_group", None) is not None:
                setattr(block, name, FP8GatedMLP(mlp))
                count += 1
    return count


def backbone_enabled(server_args) -> bool:
    """``VIDU_BACKBONE_MLP_KERNEL`` ``fp8`` (default for a Mini on one device, ``--num-gpus`` 4 or fewer, measured there;
    with the refiner's, ``sp_refiner.mlp_fp8``): one-device Editing Mini 7.69 -> 7.31 s, Avatar Mini 7.38 -> 7.19 s.
    Its change compounds over the backbone's chunks: 32.8 dB (Editing) / 26.0 dB (Avatar) from BF16, as far as BF16's
    own 4- and 8-core Avatar outputs are apart (24.6 dB), with no artifacts."""
    value = os.environ.get("VIDU_BACKBONE_MLP_KERNEL")
    if value is not None:
        return value == "fp8"
    return server_args.model_variant.endswith("-mini") and server_args.num_gpus <= 4
