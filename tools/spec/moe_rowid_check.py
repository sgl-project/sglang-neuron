"""Decode MoE kernels of one Qwen3-VL-30B-A3B TP16 rank (H 2048, 128 experts x 48 columns, top-8) on one logical
NeuronCore (LNC2): the served nkilib moe_block_tkg (selective.fused_moe_block with the serving job's
QWEN3_VL_MOE_* switches) against sglang-neuron's moe_lowc_bf16 (each distinct expert loaded once for all tokens).
Both take the pre-norm x [T, H] and do the norm, router, top-8 and experts.

LAYERS calls are chained inside ONE graph (each layer's output is the next layer's input, each layer with its own
weights, so routing differs per layer), so the per-layer time (T_L - T_1) / (L - 1) excludes the graph launch.
Random weights; routing is random. Served reference point: 126 us a layer at 13 decode tokens (serving profile).

Accuracy: one layer of each kernel against a torch fp32 reference (routing from the bf16-rounded normed x, as both
kernels route; experts in fp32), and the new kernel against the served one: rel-RMS = rms(a - b) / rms(b).

  MOEDEC_TOKENS=1,6,13 MOEDEC_LAYERS=8 MOEDEC_KERNELS=served,lowc python3 scripts/moe_decode_bench.py
"""
import json
import os
import statistics
import time

# the serving job's decode MoE switches (qwen3-vl-30b-a3b-sglang-trn3-vision-job.yaml), read at trace time
for k in ("FUSED_GATE_UP", "DOWN_NOSWAP", "BATCHED_EXPERTS", "DOWN_LOAD_SCALAR", "EAGER_AFFINITIES", "GAMMA_BF16",
          "NORM_DMA_LOAD", "LOAD_SPREAD"):
    os.environ.setdefault(f"QWEN3_VL_MOE_{k}", "1")

import torch

H, E, I, K, EPS = 2048, 128, 48, 8, 1e-6
LAYER_SET = [int(v) for v in os.environ.get("MOEDEC_LAYERS", "8").split(",")]
LAYERS = max(LAYER_SET)
TOKENS = [int(t) for t in os.environ.get("MOEDEC_TOKENS", "1,6,13").split(",")]
KERNELS = os.environ.get("MOEDEC_KERNELS", "served,lowc").split(",")
WINDOW, WINDOWS = int(os.environ.get("MOEDEC_WINDOW", "20")), int(os.environ.get("MOEDEC_WINDOWS", "9"))
# MOEDEC_FP8=1: lowc runs the served fp8 experts (quantize_packed_fp8 at the first layer's scales, as constants)
FP8 = os.environ.get("MOEDEC_FP8", "0") == "1"

import torch_neuronx  # noqa: F401

# one process compiles 2 kernels x 2 depths x every T: more graphs than dynamo's default recompile limit
torch._dynamo.config.cache_size_limit = 64
torch._dynamo.config.recompile_limit = 64
from sglang_neuron.backend import stack
from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS, _NO_EAGER_FALLBACK
from sglang_neuron.models.qwen3_vl_moe import selective
from sglang_neuron.models.qwen3_vl_moe.moe_lowc_bf16 import moe_lowc_bf16, pack_expert_weights, quantize_packed_fp8
try:  # the one-token kernel (plugin commits that have it)
    from sglang_neuron.models.qwen3_vl_moe.moe_lowc_t1 import moe_lowc_t1
except ImportError:
    moe_lowc_t1 = None
from sglang_neuron.utils.hardware_config import get_logical_nc_config

dev = torch.device("neuron", 0)
LOWC = wrap_nki(moe_lowc_bf16)[get_logical_nc_config()]


def served(x, gamma, rw, gu, dn, wpk):
    return selective.fused_moe_block(x, gamma=gamma, eps=EPS, router_weight_t=rw, gate_up=gu, down=dn, top_k=K,
                                     norm_topk_prob=True)


FP8_SCALES = [None]


def lowc(x, gamma, rw, gu, dn, wpk):
    if FP8:
        return LOWC(x, gamma.reshape(1, -1), rw, wpk, eps=EPS, fp8_gu_scale=FP8_SCALES[0][0],
                    fp8_dn_scale=FP8_SCALES[0][1])
    return LOWC(x, gamma.reshape(1, -1), rw, wpk, eps=EPS)


def t1(x, gamma, rw, gu, dn, wpk):
    return T1(x, gamma.reshape(1, -1), rw, wpk, eps=EPS)


T1 = wrap_nki(moe_lowc_t1)[get_logical_nc_config()] if moe_lowc_t1 else None
FN = {"served": served, "lowc": lowc, "t1": t1}


def layer_weights(g):
    gamma = (1.0 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16)
    rw = (torch.randn(H, E, generator=g) * 0.05).to(torch.bfloat16)  # router [H, E] (served layout)
    gu = (torch.randn(E, H, 2, I, generator=g) * 0.02).to(torch.bfloat16)
    dn = (torch.randn(E, I, H, generator=g) * 0.02).to(torch.bfloat16)
    pk = pack_expert_weights(gu, dn)  # lowc reads the packed copy
    if FP8:
        q, sc = quantize_packed_fp8(pk, H // 128 * 2 * I, FP8_SCALES[0])
        FP8_SCALES[0] = FP8_SCALES[0] or sc
        pk = q
    return [gamma, rw, gu, dn, pk]


def reference(x, gamma, rw, gu, dn, scale_late=False):
    """scale_late: route and project bf16(x * gamma) scaled by rsqrt(mean(x^2) + eps) afterwards (the new kernel's
    rounding order), instead of bf16(normed x); the two differ only by bf16 rounding, which can flip a near-tied
    8th expert."""
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    if scale_late:
        xb = (xf * gamma.float()).to(torch.bfloat16).float() * rstd
    else:
        xb = (xf * rstd * gamma.float()).to(torch.bfloat16).float()
    probs = torch.softmax(xb @ rw.float(), dim=-1)
    w, idx = torch.topk(probs, K, dim=-1)
    w = w / w.sum(-1, keepdim=True)
    out = torch.zeros(x.shape[0], H)
    for t in range(x.shape[0]):
        for k in range(K):
            e = int(idx[t, k])
            g_u = xb[t] @ gu[e].float().reshape(H, 2 * I)
            h = torch.nn.functional.silu(g_u[:I]) * g_u[I:]
            out[t] += w[t, k] * (h @ dn[e].float())
    return out, idx


NW = 5  # tensors a layer


def rel_rms(a, b):
    return float((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt())


def make(kern, n):
    f = FN[kern]

    def run(x, *ws):
        h = x
        for i in range(n):
            out = f(h, *ws[NW * i:NW * (i + 1)])
            h = out.to(torch.bfloat16)
        return out
    return run


def compiled(kern, n, args):
    fn = torch.compile(make(kern, n), backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                       options=dict(_NO_EAGER_FALLBACK))
    t0 = time.time()
    with stack.compile_scope(COMPILER_ARGS):
        out = fn(*args).cpu()
    return fn, out, time.time() - t0


g = torch.Generator().manual_seed(0)
weights = [t for _ in range(LAYERS) for t in layer_weights(g)]
dev_w = [t.to(dev) for t in weights]
summary = {}
ROWID = {}
for T in TOKENS:
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
    if T == 6:
        X6 = x
    elif T == 12:
        x = X6.repeat_interleave(2, 0)  # verify rows: each request's 6-row token twice
    ref, idx = reference(x, *weights[:4])
    ref_late, idx_late = reference(x, *weights[:4], scale_late=True)
    flips = int((torch.sort(idx, -1).values != torch.sort(idx_late, -1).values).any(-1).sum())
    distinct = len(set(idx.flatten().tolist()))
    outs, res = {}, {}
    for kern in KERNELS:
        for n in [1] + LAYER_SET:
            args = [x.to(dev)] + dev_w[:NW * n]
            try:
                fn, out, built = compiled(kern, n, args)
            except Exception as err:
                import traceback
                print(f"MOEDEC {kern} T={T} layers={n}: FAILED {type(err).__name__}: {str(err)[:3000]}", flush=True)
                traceback.print_exc(limit=-12)
                break
            import hashlib
            print(f"MOEDEC sha256 kernel={kern} T={T} layers={n} "
                  f"{hashlib.sha256(out.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]}",
                  flush=True)
            if n == 1:
                outs[kern] = out.float().reshape(T, H)
                ROWID[(kern, T)] = out.float().reshape(T, H)
                if T == 12 and (kern, 6) in ROWID:
                    a6, a12 = ROWID[(kern, 6)], ROWID[(kern, 12)]
                    for half in (0, 1):
                        print(f'MOEDEC ROWID kernel={kern} T=12 rows {half}::2 vs T=6: identical={bool(torch.equal(a12[half::2], a6))} max abs {float((a12[half::2] - a6).abs().max()):.3e}', flush=True)
                if os.environ.get("MOEDEC_PROFILE_DIR"):
                    from sglang_neuron.model_executor.profiling import device_profile

                    with device_profile(os.path.join(os.environ["MOEDEC_PROFILE_DIR"], f"{kern}_T{T}")):
                        for _ in range(3):
                            o = fn(*args)
                        o.cpu()
            times = []
            for _ in range(WINDOWS):
                t = time.perf_counter()
                for _ in range(WINDOW):
                    o = fn(*args)
                o.cpu()
                times.append((time.perf_counter() - t) / WINDOW * 1e6)
            res[(kern, n)] = statistics.median(times)
            print("MOEDEC " + json.dumps(dict(kernel=kern, T=T, layers=n, built_s=round(built, 1),
                                              us=round(res[(kern, n)], 1),
                                              spread_us=round(max(times) - min(times), 1))), flush=True)
        if (kern, LAYERS) in res:
            per = (res[(kern, LAYERS)] - res[(kern, 1)]) / (LAYERS - 1)
            for a_, b_ in zip(LAYER_SET, LAYER_SET[1:]):
                print(f"MOEDEC slope kernel={kern} T={T} {a_}->{b_} layers {(res[(kern, b_)] - res[(kern, a_)]) / (b_ - a_):.2f} us a layer", flush=True)
            summary[(kern, T)] = per
            acc = rel_rms(outs[kern], ref)
            acc_late = rel_rms(outs[kern], ref_late)
            tok = ((outs[kern] - ref).pow(2).mean(-1).sqrt() / ref.pow(2).mean(-1).sqrt()).tolist()
            print(f"MOEDEC per-token relrms kernel={kern} T={T}: " + " ".join(f"{v:.1e}" for v in tok), flush=True)
            print(f"MOEDEC RESULT kernel={kern} T={T} per_layer_us={per:.1f} relrms_vs_fp32={acc:.2e} "
                  f"relrms_vs_fp32_scale_late={acc_late:.2e} tokens_routed_differently_by_rounding_order={flips} "
                  f"distinct_experts={distinct}", flush=True)
    for kern in outs:
        if kern != "lowc" and "lowc" in outs:
            d = (outs[kern] - outs["lowc"]).abs()
            print(f"MOEDEC RESULT T={T} {kern}_vs_lowc relrms={rel_rms(outs[kern], outs['lowc']):.2e} "
                  f"max_abs={float(d.max()):.3e} lowc_max_abs={float(outs['lowc'].abs().max()):.3e}", flush=True)
    if "served" in outs and "lowc" in outs:
        print(f"MOEDEC RESULT T={T} lowc_vs_served_relrms={rel_rms(outs['lowc'], outs['served']):.2e}", flush=True)
for (kern, T), per in sorted(summary.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    print(f"MOEDEC SUMMARY T={T} {kern} {per:.1f} us/layer", flush=True)
print("MOEDEC DONE", flush=True)
