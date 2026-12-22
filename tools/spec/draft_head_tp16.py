"""EAGLE-3 draft head of Qwen3-VL-30B-A3B (H 2048, 32 q / 4 kv heads x 128, MLP 6144, draft vocab 32000) at TP16,
k chained draft steps in ONE graph, all ranks in lockstep. A step: replicated embedding lookup of the previous token,
norms, one fused QKV matmul (this rank's 2 q heads + its kv head, from [embed, hidden] 4096), attention over a C-token
draft KV cache plus this chain's keys, o_proj + all-reduce, fused gate/up + down + all-reduce, final norm, this rank's
2000-row LM head shard, local max/argmax, all-gather of (max, index) and the global argmax, d2t map.
Per step = slope over k (the launch drops out). Random weights.
  torchrun --nproc-per-node 16 draft_head_tp16.py                       (DH_ROWS=1,6,13 DH_K=1,4)
  python3 draft_head_tp16.py   (world 1: one rank's shard, no collectives)   DH_PARTS=attn,mlp,lm,embed to ablate"""
import json, os, statistics, time

rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
os.environ["NEURON_RT_VISIBLE_CORES"] = os.environ.get("DH_CORE", str(rank))
os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:62183")
os.environ["SGLANG_NEURON_CPU_MODE"] = "0"
root = os.environ.get("DH_CACHE", "/tmp/dh_cache")
for name, sub in (("TORCH_NEURONX_NEFF_CACHE_DIR", "neff"), ("TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR", "neff_local"),
                  ("NKI_COMPILE_CACHE_URL", "nki"), ("TORCH_NEURONX_HLO_CACHE_DIR", "hlo")):
    os.environ[name] = os.path.join(root, sub, f"rank{rank}")
from sglang_neuron.process_init import init_stack  # noqa: E402
init_stack()
import torch  # noqa: E402
from sglang_neuron.backend import stack  # noqa: E402
from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS, _NO_EAGER_FALLBACK  # noqa: E402

torch._dynamo.config.cache_size_limit = 64
torch._dynamo.config.recompile_limit = 64
if world > 1:
    import torch.distributed as dist
    import torch.distributed._functional_collectives as funcol
    from sglang_neuron.parallel import collectives
    from sglang_neuron.parallel.neuron_init import init_neuron_ranks
    from sglang_neuron.parallel.state import _make_group
    init_neuron_ranks(rank, world, rank, world)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    group = _make_group([list(range(world))], rank, "dh_tp")
    dev = torch.device("neuron", rank)
else:
    dev = torch.device("neuron", 0)
ROWS = [int(v) for v in os.environ.get("DH_ROWS", "1,6,13").split(",")]
KS = [int(v) for v in os.environ.get("DH_K", "1,4").split(",")]
C = int(os.environ.get("DH_CTX", "2048"))
PARTS = set(os.environ.get("DH_PARTS", "attn,mlp,lm,embed").split(","))
SH = 16
H, HD, V, VT = 2048, 128, 32000, 151936
NQ, NKV, INTER, VD = 32 // SH, 1, 6144 // SH, V // SH
bf = torch.bfloat16


def log(m):
    if rank == 0:
        print(m, flush=True)


def allreduce(t):
    return collectives.all_reduce_pg(group.device_group, t, "sum", world) if world > 1 else t


def gather_argmax(m, i):
    """m, i [B] local max and global index -> global argmax [B]."""
    if world == 1:
        return i
    both = torch.stack([m.float(), i.float()], -1)                         # [B, 2]
    allg = funcol.all_gather_tensor(both.contiguous(), 0, group.device_group).view(world, -1, 2)
    best = allg[..., 0].argmax(0)                                          # [B]
    return allg[..., 1].gather(0, best[None])[0].long()


def rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(bf) * w


def make(k):
    def run(tok, hid, cos, sin, kc, vc, emb, w_in, w_hn, wqkv, wo, w_post, wgu, wd, w_norm, lm, d2t, off):
        B = tok.shape[0]
        outs, ks, vs = [], [], []
        for j in range(k):
            e = emb[tok] if "embed" in PARTS else hid
            x = torch.cat([rms(e, w_in), rms(hid, w_hn)], -1)
            h = hid
            if "attn" in PARTS:
                qkv = x @ wqkv
                q = qkv[:, :NQ * HD].view(B, NQ, HD)
                kk = qkv[:, NQ * HD:(NQ + 1) * HD].view(B, 1, HD)
                vv = qkv[:, (NQ + 1) * HD:].view(B, 1, HD)
                q = q * cos[j] + torch.cat([-q[..., HD // 2:], q[..., :HD // 2]], -1) * sin[j]
                kk = kk * cos[j] + torch.cat([-kk[..., HD // 2:], kk[..., :HD // 2]], -1) * sin[j]
                ks.append(kk); vs.append(vv)
                s_hist = torch.einsum("bqd,bcd->bqc", q, kc).float() * (HD ** -0.5)
                Kn = torch.cat(ks, 1); Vn = torch.cat(vs, 1)
                s_new = torch.einsum("bqd,bjd->bqj", q, Kn).float() * (HD ** -0.5)
                p = torch.softmax(torch.cat([s_hist, s_new], -1), -1).to(bf)
                o = torch.einsum("bqc,bcd->bqd", p[..., :C], vc) + torch.einsum("bqj,bjd->bqd", p[..., C:], Vn)
                h = allreduce(o.reshape(B, NQ * HD) @ wo) + hid
            h2 = h
            if "mlp" in PARTS:
                m = rms(h, w_post)
                gu = m @ wgu
                h2 = allreduce((torch.nn.functional.silu(gu[:, :INTER]) * gu[:, INTER:]) @ wd) + h
            if "lm" in PARTS:
                logits = rms(h2, w_norm) @ lm
                mx, ix = logits.max(-1)
                d = gather_argmax(mx, ix + off)
                tok = (d + d2t[d]).clamp(0, VT - 1)
            hid = h2
            outs.append(tok)
        return torch.stack(outs, -1), hid
    return run


g = torch.Generator().manual_seed(rank)
r = lambda *s: (torch.randn(*s, generator=g) * 0.02).to(bf)
W = [r(VT, H), torch.ones(H, dtype=bf), torch.ones(H, dtype=bf), r(2 * H, (NQ + 2) * HD), r(NQ * HD, H),
     torch.ones(H, dtype=bf), r(H, 2 * INTER), r(INTER, H), torch.ones(H, dtype=bf), r(H, VD),
     torch.zeros(V, dtype=torch.long), torch.tensor(rank * VD)]
Wd = [w.to(dev) for w in W]
log(f"DRAFTHEAD16 world={world} parts={sorted(PARTS)} ctx={C}")
for B in ROWS:
    tok = torch.randint(0, 30000, (B,), generator=torch.Generator().manual_seed(B))
    hid = r(B, H)
    kc, vc = r(B, C, HD), r(B, C, HD)
    cos = torch.ones(max(KS), 1, 1, HD, dtype=bf); sin = torch.zeros(max(KS), 1, 1, HD, dtype=bf)
    args = [t.to(dev) for t in (tok, hid, cos, sin, kc, vc)] + Wd
    res = {}
    for k in KS:
        fn = torch.compile(make(k), backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                           options=dict(_NO_EAGER_FALLBACK))
        t0 = time.time()
        with stack.compile_scope(COMPILER_ARGS):
            fn(*args)[0].cpu()
        built = time.time() - t0
        times = []
        for _ in range(9):
            t = time.perf_counter()
            for _ in range(20):
                o = fn(*args)
            o[0].cpu()
            times.append((time.perf_counter() - t) / 20 * 1e6)
        res[k] = statistics.median(times)
        log("DRAFTHEAD16 " + json.dumps(dict(world=world, rows=B, k=k, us=round(res[k], 1),
                                             spread=round(max(times) - min(times), 1), built_s=round(built))))
    if len(KS) > 1:
        log(f"DRAFTHEAD16 RESULT world={world} parts={','.join(sorted(PARTS))} rows={B} "
            f"per_step_us={(res[KS[-1]] - res[KS[0]]) / (KS[-1] - KS[0]):.1f} first_us={res[KS[0]]:.1f}")
