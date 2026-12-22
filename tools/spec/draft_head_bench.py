"""EAGLE-3 draft head (Qwen3-VL-30B-A3B shape: H 2048, 32 q / 4 kv heads x 128, MLP 6144, draft vocab 32000) chained
k steps inside ONE graph on one logical NeuronCore: each step = embed lookup of the previous draft token, the
midlayer (norms, qkv from [embed, hidden], attention over a C-token draft KV cache + this chain's keys, o_proj, MLP),
final norm, LM head, argmax, d2t map. Shards: tp1 = whole head on one core (upper bound for a draft run on one rank);
tp16 = one rank's 1/16 of a TP16 head (no collectives: add ~2-3 small all-reduces a step, ~10 us each).
Per-step time = slope over k; launch = intercept. Random weights.
  DH_ROWS=1,6,13 DH_K=1,2,4 DH_SHARD=tp1,tp16 DH_CTX=2048 python3 draft_head_bench.py"""
import os, time, statistics, json
import torch
import torch_neuronx  # noqa: F401
from sglang_neuron.backend import stack
from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS, _NO_EAGER_FALLBACK

torch._dynamo.config.cache_size_limit = 64
torch._dynamo.config.recompile_limit = 64
dev = torch.device("neuron", 0)
ROWS = [int(v) for v in os.environ.get("DH_ROWS", "1,6,13").split(",")]
KS = [int(v) for v in os.environ.get("DH_K", "1,2,4").split(",")]
SHARDS = os.environ.get("DH_SHARD", "tp1,tp16").split(",")
C = int(os.environ.get("DH_CTX", "2048"))
H, HD, V, VT = 2048, 128, 32000, 151936
bf = torch.bfloat16


def rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(bf) * w


def make(k, nq, nkv, inter, vd):
    def run(tok, hid, cos, sin, kc, vc, emb, w_in, w_hn, wq, wk, wv, wo, w_post, wg, wu, wd, w_norm, lm, d2t):
        B = tok.shape[0]
        outs = []
        ks, vs = [], []
        for j in range(k):
            e = emb[tok]                                   # [B, H]
            x = torch.cat([rms(e, w_in), rms(hid, w_hn)], -1)
            q = (x @ wq).view(B, nq, HD)
            kk = (x @ wk).view(B, nkv, HD)
            vv = (x @ wv).view(B, nkv, HD)
            q = q * cos[j] + torch.cat([-q[..., HD // 2:], q[..., :HD // 2]], -1) * sin[j]
            kk = kk * cos[j] + torch.cat([-kk[..., HD // 2:], kk[..., :HD // 2]], -1) * sin[j]
            ks.append(kk); vs.append(vv)
            g = nq // nkv
            qh = q.view(B, nkv, g, HD)
            s_hist = torch.einsum("bngd,bcnd->bngc", qh, kc).float() * (HD ** -0.5)   # kc [B, C, nkv, HD]
            K_new = torch.stack(ks, 1); V_new = torch.stack(vs, 1)                       # [B, j+1, nkv, HD]
            s_new = torch.einsum("bngd,bjnd->bngj", qh, K_new).float() * (HD ** -0.5)
            p = torch.softmax(torch.cat([s_hist, s_new], -1), -1).to(bf)
            o = torch.einsum("bngc,bcnd->bngd", p[..., :C], vc) + torch.einsum("bngj,bjnd->bngd", p[..., C:], V_new)
            h = o.reshape(B, nq * HD) @ wo + hid
            m = rms(h, w_post)
            h2 = (torch.nn.functional.silu(m @ wg) * (m @ wu)) @ wd + h
            logits = rms(h2, w_norm) @ lm
            d = torch.argmax(logits, -1)
            tok = (d + d2t[d]).clamp(0, VT - 1)
            hid = h2
            outs.append(tok)
        return torch.stack(outs, -1)
    return run


g = torch.Generator().manual_seed(0)
r = lambda *s: (torch.randn(*s, generator=g) * 0.02).to(bf)
for shard in SHARDS:
    n = 1 if shard == "tp1" else 16
    nq, nkv, inter, vd = 32 // n, max(1, 4 // n), 6144 // n, V // n
    hq = nq * HD
    W = [r(VT, H), torch.ones(H, dtype=bf), torch.ones(H, dtype=bf), r(2 * H, hq), r(2 * H, nkv * HD),
         r(2 * H, nkv * HD), r(hq, H), torch.ones(H, dtype=bf), r(H, inter), r(H, inter), r(inter, H),
         torch.ones(H, dtype=bf), r(H, vd), torch.zeros(vd, dtype=torch.long)]
    Wd = [w.to(dev) for w in W]
    for B in ROWS:
        tok = torch.randint(0, 30000, (B,), generator=g)
        hid = r(B, H)
        kc, vc = r(B, C, nkv, HD), r(B, C, nkv, HD)
        cos = torch.ones(max(KS), 1, 1, HD, dtype=bf); sin = torch.zeros(max(KS), 1, 1, HD, dtype=bf)
        args = [t.to(dev) for t in (tok, hid, cos, sin, kc, vc)] + Wd
        res = {}
        for k in KS:
            fn = torch.compile(make(k, nq, nkv, inter, vd), backend=stack.compile_backend_name(), fullgraph=True,
                               dynamic=False, options=dict(_NO_EAGER_FALLBACK))
            t0 = time.time()
            with stack.compile_scope(COMPILER_ARGS):
                fn(*args).cpu()
            built = time.time() - t0
            times = []
            for _ in range(9):
                t = time.perf_counter()
                for _ in range(20):
                    o = fn(*args)
                o.cpu()
                times.append((time.perf_counter() - t) / 20 * 1e6)
            res[k] = statistics.median(times)
            print("DRAFTHEAD " + json.dumps(dict(shard=shard, rows=B, k=k, ctx=C, us=round(res[k], 1),
                                                 spread=round(max(times) - min(times), 1), built_s=round(built))), flush=True)
        if len(KS) > 1:
            slope = (res[KS[-1]] - res[KS[0]]) / (KS[-1] - KS[0])
            print(f"DRAFTHEAD RESULT shard={shard} rows={B} per_step_us={slope:.1f} launch_plus_one_us={res[KS[0]]:.1f}",
                  flush=True)
