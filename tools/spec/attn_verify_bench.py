"""ATTNDEC_S=2 (speculative verify): each of B requests brings S consecutive new tokens (x [B, S, H], cos/sin
[d/2, B, S], slots and positions [B, S], active mask [S, B, q, S] causal among the new tokens); the S=1 run of the
same requests is the decode reference. ATTNDEC_SEQ_CHECK=1 also runs S=1 twice in a row (token 0, then token 1 after
token 0's K/V write) and compares token 1's output with the S=2 call's.

Decode attention of one Qwen3-VL-30B-A3B TP16 rank (H 2048, 2 query heads, 1 KV head, head_dim 128, page 128) on
one logical NeuronCore (LNC2): the served kernel (attention_decode_paged: nkilib attention_block_tkg with the fused
input norm, QKV, q/k norm, RoPE, attention over the row's pages, the K/V write and the O projection), under the env
switches of this process (read at trace time, so run one process per variant).

LAYERS calls are chained inside ONE graph (x <- x + attn_i(x), each layer with its own weights and caches), so the
per-layer time (T_L - T_1) / (L - 1) excludes the graph launch. Each row's history is ATTNDEC_POS tokens on shuffled
pages of a graph context of ATTNDEC_CTX tokens (the served decode at 1.2k-1.6k tokens runs the 2048 graph).

The 1-layer output is saved to ATTNDEC_OUT (a .pt) for comparing variants; it is also checked against the module's
torch path (fp32 softmax over the same bf16 inputs).

  ATTNDEC_TOKENS=1,13 ATTNDEC_LAYERS=8 ATTNDEC_OUT=/tmp/ctl.pt python3 scripts/attn_decode_bench.py
  python3 scripts/attn_decode_bench.py compare /tmp/ctl.pt /tmp/new.pt
"""
import json
import os
import statistics
import sys
import time

import torch

if len(sys.argv) > 2 and sys.argv[1] == "compare":
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    for k in a:
        if k in b:
            d = (a[k].float() - b[k].float()).abs()
            print(f"ATTNDEC compare {k}: max abs {float(d.max()):.3e} mean abs {float(d.mean()):.3e} "
                  f"(max |ref| {float(a[k].float().abs().max()):.3e})", flush=True)
    raise SystemExit(0)

H, NQ, D, PAGE, EPS = 2048, 2, 128, 128, 1e-6
LAYER_SET = [int(x) for x in os.environ.get("ATTNDEC_LAYERS", "8").split(",")]
LAYERS = max(LAYER_SET)
TOKENS = [int(t) for t in os.environ.get("ATTNDEC_TOKENS", "1").split(",")]
CTX = int(os.environ.get("ATTNDEC_CTX", "2048"))
POS = int(os.environ.get("ATTNDEC_POS", "1400"))
POOL_PAGES = int(os.environ.get("ATTNDEC_POOL_PAGES", "257"))
WINDOW, WINDOWS = int(os.environ.get("ATTNDEC_WINDOW", "20")), int(os.environ.get("ATTNDEC_WINDOWS", "9"))

import torch_neuronx  # noqa: F401

torch._dynamo.config.cache_size_limit = 64
torch._dynamo.config.recompile_limit = 64
from sglang_neuron.backend import stack
from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS, _NO_EAGER_FALLBACK
from sglang_neuron.ops.attention.attention_decode_paged import attention_decode_paged, paged_decode_inputs

dev = torch.device("neuron", 0)
NW = 7  # tensors a layer


def layer_weights(g):
    gamma = (1.0 + 0.1 * torch.randn(1, H, generator=g)).to(torch.bfloat16)
    w_qkv = (torch.randn(H, (NQ + 2) * D, generator=g) * 0.02).to(torch.bfloat16)
    q_norm = (1.0 + 0.1 * torch.randn(1, D, generator=g)).to(torch.bfloat16)
    k_norm = (1.0 + 0.1 * torch.randn(1, D, generator=g)).to(torch.bfloat16)
    w_out = (torch.randn(NQ * D, H, generator=g) * 0.02).to(torch.bfloat16)
    k_cache = torch.randn(POOL_PAGES, 1, PAGE, D, generator=g).to(torch.bfloat16)
    v_cache = torch.randn(POOL_PAGES, 1, PAGE, D, generator=g).to(torch.bfloat16)
    return [gamma, w_qkv, q_norm, k_norm, w_out, k_cache, v_cache]


def make(n, B, torch_path=False):
    def run(x, cos, sin, table, update_idx, pos_ids, active_mask, max_context, *ws):
        from sglang_neuron.ops.attention.attention_decode_paged import PagedDecodeInputs

        # QWEN3_VL_MOE_ATTN_BLKPRE=1: paged_decode_inputs' block index tables ride after the head tensors
        blk_pre = ws[0] if len(ws) % NW else None
        ws = ws[1:] if blk_pre is not None else ws
        inputs = PagedDecodeInputs(table, update_idx, pos_ids, active_mask, max_context, blk_pre=blk_pre)
        h = x
        out = None
        # ATTNDEC_INDEP=1 (measurement only): every layer reads the graph input x instead of the previous layer's
        # output, so no layer waits for the one before (the outputs are summed); the gap to the chained slope bounds
        # what starting a layer's input-independent work (KV gathers, weight loads) under the previous layer can save
        indep = os.environ.get("ATTNDEC_INDEP", "0") == "1"
        acc = None
        # ATTNDEC_RESID=1 (QWEN3_VL_MOE_ATTN_RESID): from the second layer on, the kernel takes the previous layer's
        # input and output and does the residual add itself (the graph add's bf16 round); the same chain
        fused = os.environ.get("ATTNDEC_RESID", "0") == "1"
        prev = None
        for i in range(n):
            gamma, w_qkv, qn, kn, wo, kc, vc = ws[NW * i:NW * (i + 1)]
            kw = dict(w_qkv=w_qkv, bias_qkv=None, q_norm=qn, k_norm=kn, norm_eps=EPS, cos=cos, sin=sin, k_cache=kc,
                      v_cache=vc, inputs=inputs, softmax_scale=D ** -0.5, w_out=wo, rms_gamma=gamma, rms_eps=EPS)
            if fused and prev is not None:
                out, h = attention_decode_paged(h.unsqueeze(1), resid=prev, **kw)
                prev = out
                continue
            out = attention_decode_paged((x if indep else h).view(B, -1, H), **kw)
            out = out.reshape(-1, H)
            if fused:
                prev = out
                continue
            if indep:
                acc = out.float() if acc is None else acc + out.float()
            else:
                h = (h.float() + out.float()).to(torch.bfloat16)
        return acc.to(out.dtype) if indep else out
    return run


def rope_tables(positions):
    """positions [B, S] -> the kernel's [d / 2, B, S] cos and sin."""
    inv = 1.0 / (5e6 ** (torch.arange(0, D, 2).float() / D))
    ang = positions.float()[..., None] * inv  # [B, S, d/2]
    return (ang.cos().to(torch.bfloat16).permute(2, 0, 1).contiguous(),
            ang.sin().to(torch.bfloat16).permute(2, 0, 1).contiguous())


S_ACT = int(os.environ.get("ATTNDEC_S", "1"))


def verify_inputs(block_table, positions, S):
    """Kernel inputs of B requests x S new tokens at positions[b] .. positions[b] + S - 1 (prior = positions[b])."""
    from sglang_neuron.ops.attention.attention_decode_paged import PagedDecodeInputs, _blk_pre
    B, blocks = block_table.shape
    pos = positions[:, None] + torch.arange(S)[None]                       # [B, S]
    slots = block_table.long().gather(1, pos // PAGE) * PAGE + pos % PAGE  # [B, S]
    starts = torch.arange(blocks) * PAGE
    prior = starts[None, :] < positions[:, None]
    table = torch.where(prior, block_table.long(), torch.full_like(block_table.long(), -1)).to(torch.int32)
    table = table[:, None, :]
    active = torch.triu(torch.ones(S, S, dtype=torch.uint8))           # [s_k, s_q]: key s_k visible to query s_q >= s_k
    active_mask = active[:, None, None, :].expand(S, B, NQ, S).contiguous()
    return PagedDecodeInputs(table=table, update_idx=slots.to(torch.int32), pos_ids=positions.to(torch.float32)[:, None].expand(B, S).contiguous(),
                             active_mask=active_mask, max_context=(pos.max() + 1).to(torch.int32).reshape(1),
                             blk_pre=_blk_pre(table, 1)), pos


g = torch.Generator().manual_seed(0)
weights = [t for _ in range(LAYERS) for t in layer_weights(g)]
dev_w = [t.to(dev) for t in weights]
saved, summary = {}, {}
for B in TOKENS:
    x = (torch.randn(B * S_ACT, H, generator=g) * 0.5).to(torch.bfloat16)
    blocks = CTX // PAGE
    perm = torch.randperm(POOL_PAGES - 1, generator=g)[:B * blocks] + 1  # page 0 is SGLang's reserved page
    block_table = perm.reshape(B, blocks).to(torch.int32)
    positions = torch.full((B,), POS, dtype=torch.int64) - torch.arange(B) * 37  # rows of different lengths
    if S_ACT == 1:
        slots = block_table[torch.arange(B), positions // PAGE].long() * PAGE + positions % PAGE
        inp = paged_decode_inputs(block_table, slots, positions, kv_heads=1, q_heads=NQ, page=PAGE)
        cos, sin = rope_tables(positions[:, None])
    else:
        inp, pos2 = verify_inputs(block_table, positions, S_ACT)
        cos, sin = rope_tables(pos2)
    head = [x, cos, sin, inp.table, inp.update_idx, inp.pos_ids, inp.active_mask, inp.max_context]
    if getattr(inp, "blk_pre", None) is not None:
        head.append(inp.blk_pre)
    # torch reference of one layer, on CPU copies of the caches (the call writes them)
    ref_w = [t.clone() for t in weights[:NW]]
    try:
        ref = make(1, B)(*head, *ref_w).float()
    except Exception as err:  # the torch path may not take S > 1
        print(f"ATTNDEC B={B} S={S_ACT} torch reference unavailable: {type(err).__name__}: {str(err)[:200]}", flush=True)
        ref = None
    res = {}
    for n in [1] + LAYER_SET:
        args = [t.to(dev) for t in head] + dev_w[:NW * n]
        fn = torch.compile(make(n, B), backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                           options=dict(_NO_EAGER_FALLBACK))
        t0 = time.time()
        try:
            with stack.compile_scope(COMPILER_ARGS):
                out = fn(*args).cpu()
        except Exception as err:
            import traceback
            print(f"ATTNDEC B={B} layers={n}: FAILED {type(err).__name__}: {str(err)[:3000]}", flush=True)
            c = err
            while c.__cause__ is not None or c.__context__ is not None:
                c = c.__cause__ or c.__context__
            print(f"ATTNDEC root cause {type(c).__name__}: {str(c)[-2000:]}", flush=True)
            traceback.print_exc(limit=-12)
            raise SystemExit(1)
        built = time.time() - t0
        import hashlib
        print(f"ATTNDEC sha256 B={B} layers={n} "
              f"{hashlib.sha256(out.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]}", flush=True)
        if n == 1:
            saved[f"B{B}"] = out.float()
            if ref is not None:
                d = (out.float() - ref.reshape(out.shape)).abs()
                print(f"ATTNDEC B={B} vs torch: max abs {float(d.max()):.3e} (max |ref| {float(ref.abs().max()):.3e})",
                      flush=True)
            if S_ACT == 2 and os.environ.get("ATTNDEC_SEQ_CHECK", "0") == "1":
                one = torch.compile(make(1, B), backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                                    options=dict(_NO_EAGER_FALLBACK))
                xs = x.view(B, 2, H)
                fresh = [t.clone().to(dev) for t in weights[:NW]]
                outs1 = []
                for j in range(2):
                    pj = positions + j
                    sl = block_table.long().gather(1, (pj // PAGE)[:, None])[:, 0] * PAGE + pj % PAGE
                    ij = paged_decode_inputs(block_table, sl, pj, kv_heads=1, q_heads=NQ, page=PAGE)
                    cj, sj = rope_tables(pj[:, None])
                    hj = [xs[:, j].contiguous(), cj, sj, ij.table, ij.update_idx, ij.pos_ids, ij.active_mask, ij.max_context]
                    if getattr(ij, "blk_pre", None) is not None:
                        hj.append(ij.blk_pre)
                    with stack.compile_scope(COMPILER_ARGS):
                        outs1.append(one(*[t.to(dev) for t in hj], *fresh).cpu().float())
                fresh2 = [t.clone().to(dev) for t in weights[:NW]]
                with stack.compile_scope(COMPILER_ARGS):
                    o2 = fn.__wrapped__(*args) if False else torch.compile(make(1, B), backend=stack.compile_backend_name(), fullgraph=True, dynamic=False, options=dict(_NO_EAGER_FALLBACK))(*[t.to(dev) for t in head], *fresh2).cpu().float().view(B, 2, H)
                for j in range(2):
                    d = (o2[:, j] - outs1[j]).abs()
                    print(f"ATTNDEC SEQCHECK B={B} token {j}: verify vs sequential decode max abs {float(d.max()):.3e} "
                          f"identical={bool(torch.equal(o2[:, j], outs1[j]))} (max |ref| {float(outs1[j].abs().max()):.3e})", flush=True)
        if os.environ.get("ATTNDEC_PROFILE_DIR") and n == int(os.environ.get("ATTNDEC_PROFILE_LAYERS", "1")):
            from sglang_neuron.model_executor.profiling import device_profile

            with device_profile(os.path.join(os.environ["ATTNDEC_PROFILE_DIR"], f"B{B}_L{n}")):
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
        res[n] = statistics.median(times)
        print("ATTNDEC " + json.dumps(dict(B=B, layers=n, built_s=round(built, 1), us=round(res[n], 1),
                                           spread_us=round(max(times) - min(times), 1))), flush=True)
    per = (res[LAYERS] - res[1]) / (LAYERS - 1)
    for n in LAYER_SET:
        print(f"ATTNDEC B={B} slope 1->{n} layers {(res[n] - res[1]) / (n - 1):.2f} us a layer", flush=True)
    summary[B] = round(per, 2)
    print(f"ATTNDEC B={B} per-layer {per:.2f} us", flush=True)
print("ATTNDEC summary " + json.dumps(dict(variant=os.environ.get("ATTNDEC_VARIANT", ""), per_layer_us=summary)),
      flush=True)
if os.environ.get("ATTNDEC_OUT"):
    torch.save(saved, os.environ["ATTNDEC_OUT"])
