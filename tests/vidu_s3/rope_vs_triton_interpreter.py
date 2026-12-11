"""torch_ops RoPE vs the upstream Triton kernels run by the Triton CPU interpreter."""
import os, math, sys
os.environ["TRITON_INTERPRET"] = "1"
import torch, triton
from sglang.kernels.ops.attention import vidu_s3_rope as tr
import triton.language as tl
class _Lib:
    # resolved at call time: the interpreter patches triton.language while a kernel runs
    def exp(self, x): return tl.exp(x)
    def exp2(self, x): return tl.exp2(x)
    def cos(self, x): return tl.cos(x)
    def sin(self, x): return tl.sin(x)
    def pow(self, x, y): return tl.exp2(y * tl.log2(x))
tr.libdevice = _Lib()
from sglang_neuron.diffusion.models.vidu_s3 import torch_ops as to

def tri_video(grids, start, head_dim, mode, pinned):
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    tokens = sum(f*h*w for f,h,w in grids)
    cos = torch.empty((tokens, head_dim//2)); sin = torch.empty_like(cos)
    tr.build_phases[(triton.cdiv(cos.numel(),256),)](cos, sin, start, tokens, widths, tuple(grids), mode, pinned, 1.0, math.log(256), 256)
    return cos, sin, widths

def tri_temporal(start, length, dim, mode, interp):
    cos = torch.empty((length, dim//2)); sin = torch.empty_like(cos)
    tr.build_phases[(triton.cdiv(cos.numel(),256),)](cos, sin, start, length, (dim,), (), mode, False, 1.0/interp, math.log(256), 256)
    return cos, sin

def tri_rotate(x, cos, sin, widths, fused, low):
    out = torch.empty_like(x)
    tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
    tr.rotate[(triton.cdiv(x.numel(),256),)](x, cos, sin, out, x.numel(), tokens, x.shape[1], x.shape[-1], x.stride(), cos.stride(), sin.stride(), widths, x.ndim==3, cos.shape[0]==1, fused, low, 256)
    return out

worst = 0.0
for mode in ("exp", "exp2", "pow"):
    for pinned in (False, True):
        grids = [(2, 3, 5), (1, 4, 2)]
        c, s, w = tri_video(grids, 3, 128, mode, pinned)
        p = to.video_rotary(grids, 3, 128, torch.device("cpu"), mode=mode, pinned=pinned)
        d = max((c - p.cos).abs().max().item(), (s - p.sin).abs().max().item()); worst = max(worst, d)
        print(f"video  {mode:4s} pinned={pinned}: max|diff| {d:.3e}")
    c, s = tri_temporal(5, 40, 32, mode, 8.333333333333334)
    p = to.temporal_rotary(5, 40, 32, torch.device("cpu"), mode=mode, interpolation=8.333333333333334)
    d = max((c - p.cos).abs().max().item(), (s - p.sin).abs().max().item()); worst = max(worst, d)
    print(f"temporal {mode:4s}: max|diff| {d:.3e}")

torch.manual_seed(0)
p = to.video_rotary([(2, 3, 5), (1, 4, 2)], 0, 128, torch.device("cpu"), mode="exp")
for shape in ((38, 4, 128), (2, 4, 38, 128)):
    for dtype in (torch.float32, torch.bfloat16):
        for fused, low in ((False, False), (True, False), (False, True)):
            x = torch.randn(shape).to(dtype)
            a = tri_rotate(x, p.cos, p.sin, p.widths, fused, low).float()
            b = to.apply_rotary(x, p, fused=fused, low_precision=low).float()
            d = (a - b).abs().max().item(); worst = max(worst, d)
            print(f"rotate {shape} {dtype} fused={fused} low={low}: max|diff| {d:.3e}")
# segment-style: one-row table broadcast over all tokens, full head
seg = to.temporal_rotary(1, 1, 128, torch.device("cpu"), mode="exp")
x = torch.randn(38, 4, 128).bfloat16()
a = tri_rotate(x, seg.cos, seg.sin, seg.widths, False, True).float()
b = to.apply_rotary(x, seg, low_precision=True).float()
d = (a - b).abs().max().item(); worst = max(worst, d)
print(f"segment broadcast bf16 low: max|diff| {d:.3e}")
print("WORST", worst)

# bf16: how many elements differ, and by how many bf16 ulps
x = torch.randn(38, 4, 128).bfloat16()
for fused, low in ((False, False), (False, True)):
    a = tri_rotate(x, p.cos, p.sin, p.widths, fused, low)
    b = to.apply_rotary(x, p, fused=fused, low_precision=low)
    ai, bi = a.view(torch.int16).int(), b.view(torch.int16).int()
    print(f"bf16 fused={fused} low={low}: mismatched {(ai!=bi).float().mean().item():.4%}, max ulp {(ai-bi).abs().max().item()}")
    # reference rounding of the same FP32 value
    own = x.float(); other = to._rotate_half(own, p.widths)
    cos = to._expand_table(p.cos, p.widths)[:, None]; sin = to._expand_table(p.sin, p.widths)[:, None]
    v = own * cos + other * sin
    print("  torch rne vs triton:", (v.bfloat16().view(torch.int16) != a.view(torch.int16)).float().mean().item())
a = tri_rotate(x, p.cos, p.sin, p.widths, False, False)
trunc = (v.view(torch.int32) >> 16).to(torch.int16)
print("triton == truncation of fp32:", (trunc == a.view(torch.int16)).float().mean().item())
