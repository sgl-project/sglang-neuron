"""CPU golden reference for the DSv4.1 PREFILL handoff (model.py + ref/kernel.py torch drop-in, world 1).

One prefill forward per (prompt, tail variant); dumps exactly the prefill handoff plus the last-position
logits and per-layer last-position hidden (mean over hc).

  --tails 0,128 : 0 = the exact model.py prefill; R > 0 = decoder SWA bounded replay as upstream SGLang does it:
                  layers >= 20 see window positions >= P - R only (rows outside the tail are computed but never read).

usage: python -I ref_pf.py --model M --inference hf/inference --prompts p.json --out-dir D [--n-layers N]
prompts.json: list of {"name":..., "ids": [...]} or {"name":..., "text_file": path, "n_tokens": N}
             or {"name":..., "messages": [...], "thinking_mode": "chat"}.
Writes D/<name>_t<R>.pt."""
import argparse, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--inference", required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--threads", type=int, default=96)
ap.add_argument("--n-layers", type=int, default=0)
ap.add_argument("--tails", default="0,128")
ap.add_argument("--dump-full", default="", help="comma list of layers whose full-sequence output (mean hc) to dump")
ap.add_argument("--perturb", action="store_true", help="FP8/FP4 GEMMs as bf16 x bf16 (an equally valid rounding) to "
                "measure the reference's own sensitivity")
args = ap.parse_args()

REF = os.environ.get("DSV41_REF") or os.path.dirname(os.path.abspath(__file__))  # kernel.py is beside this file
sys.path.insert(0, args.inference)
sys.path.insert(0, REF)  # torch kernel.py shadows the tilelang one
sys.path.insert(0, os.path.join(os.path.dirname(args.inference.rstrip("/")), "encoding"))
import torch
from safetensors import safe_open

torch.set_num_threads(args.threads)
torch.set_default_dtype(torch.bfloat16)
import model as M  # noqa: E402

if args.perturb:
    import kernel as RK

    def _bf16_gemm(a, a_s, b, b_s, scale_dtype=None, block_size=128):
        A = (a.float().unflatten(-1, (-1, block_size)) * a_s.float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        W = getattr(b, "_deq_bf16", None)
        if W is None:
            W = RK._deq_fp8_weight(b, b_s, block_size).to(torch.bfloat16)
            try:
                b._deq_bf16 = W
            except Exception:
                pass
        return A @ W.t()

    def _bf16_fp4(a, a_s, b, b_s, scale_dtype=None, act_block_size=128):
        A = (a.float().unflatten(-1, (-1, act_block_size)) * a_s.float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        return A @ RK._deq_fp4_weight(b, b_s).to(torch.bfloat16).t()

    M.fp8_gemm, M.fp4_gemm = _bf16_gemm, _bf16_fp4
from transformers import AutoTokenizer  # noqa: E402

assert "torch" in open(sys.modules["kernel"].__file__).read()[:300]
tok = AutoTokenizer.from_pretrained(args.model)
prompts = json.load(open(args.prompts))
all_ids = []
for pr in prompts:
    if "ids" in pr:
        ids = list(pr["ids"])
    elif "text_file" in pr:
        ids = tok.encode(open(pr["text_file"]).read(), add_special_tokens=False)
        while len(ids) < pr["n_tokens"]:
            ids = ids + ids
        ids = ids[: pr["n_tokens"]]
    else:
        from encoding import encode_messages
        ids = tok.encode(encode_messages(pr["messages"], thinking_mode=pr.get("thinking_mode", "chat")),
                         add_special_tokens=False)
    all_ids.append(ids)
maxlen = max(len(i) for i in all_ids)

cfg = json.load(open(os.path.join(args.inference, "config.json")))
cfg.update(max_batch_size=1, max_seq_len=max(256, (maxlen + 255) // 256 * 256), temperature=0.0, vision_n_layers=0)
full = not args.n_layers or args.n_layers >= 40
if not full:
    cfg.update(n_layers=args.n_layers, dspark_block_size=0, dspark_target_layer_ids=[],
               engram_layer_ids=[l for l in cfg["engram_layer_ids"] if l < args.n_layers])
    cfg["engram_num_embeddings"] = cfg["engram_num_embeddings"][:len(cfg["engram_layer_ids"])]
margs = M.ModelArgs(**cfg)
t0 = time.time()
with torch.device("cpu"):
    model = M.Transformer(margs, tok)
params = dict(model.named_parameters(remove_duplicate=False))
assigned = set()
wm = json.load(open(os.path.join(args.model, "model.safetensors.index.json")))["weight_map"]
pending = {}
for fn in sorted(set(wm.values())):
    with safe_open(os.path.join(args.model, fn), framework="pt", device="cpu") as f:
        for name in f.keys():
            if name.startswith(("vision.", "aligner.", "image_")) or name.endswith("bias_vl"):
                continue
            if not full and (name.startswith("mtp.") or (name.startswith("layers.") and int(name.split(".")[1]) >= args.n_layers)):
                continue
            t = f.get_tensor(name)
            if name.endswith(("attn.wo_a.weight", "attn.wo_a.scale")):
                pending[name] = t
                continue
            p = params[name]
            if p.dtype == torch.float4_e2m1fn_x2:
                t = t.view(torch.float4_e2m1fn_x2)
            elif p.dtype not in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
                t = t.to(p.dtype)
            assert tuple(t.shape) == tuple(p.shape), (name, t.shape, p.shape)
            p.data = t
            assigned.add(name)
for wname in [k for k in pending if k.endswith(".weight")]:
    w, s = pending[wname], pending[wname.replace("weight", "scale")]
    ob, ib = w.size(0) // s.size(0), w.size(1) // s.size(1)
    deq = (w.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * s[:, None, :, None].float()).flatten(2, 3).flatten(0, 1)
    params[wname].data = deq.to(torch.bfloat16)
    assigned.add(wname)
by_id = {}
for n, p in params.items():
    by_id.setdefault(id(p), []).append(n)
missing = [ns for ns in by_id.values() if not any(n in assigned for n in ns)]
assert not missing, missing[:10]
print(f"model ready in {time.time()-t0:.0f}s", flush=True)

# ---- tail (decoder SWA bounded replay) window floor ----
TAIL = {"R": 0, "P": 0}
orig_window_kv = M.Attention._window_kv


def window_kv(self, x, freqs_cis, start_pos):
    kv, idxs = orig_window_kv(self, x, freqs_cis, start_pos)
    R, P = TAIL["R"], TAIL["P"]
    if R and start_pos == 0 and self.layer_id >= 20 and self.layer_id < 40 and P > R:
        floor = P - R
        idxs = idxs.clone()
        rows = torch.arange(idxs.size(1)) >= floor
        sub = idxs[:, rows]
        idxs[:, rows] = torch.where(sub < floor, -1, sub)
    return kv, idxs


M.Attention._window_kv = window_kv

rec = {}
full_layers = set(int(x) for x in args.dump_full.split(",") if x)


def mk_hook(i):
    def hook(mod, inp, out):
        h = out[0]
        rec[i] = h[0, -1].float().mean(0).clone()
        if i in full_layers:
            rec[f"full{i}"] = h[0].float().mean(1).clone()
    return hook


for i, layer in enumerate(model.layers):
    layer.register_forward_hook(mk_hook(i))


def mk_gate_hook(i):  # per-layer routed-expert counts over all prompt rows (H["route_counts"] [nL, 384])
    def hook(mod, inp, out):
        idx = out[1].reshape(-1)
        rec[f"route{i}"] = torch.bincount(idx, minlength=384).clone()
    return hook


for i, layer in enumerate(model.layers):
    if hasattr(layer, "ffn") and hasattr(layer.ffn, "gate"):
        layer.ffn.gate.register_forward_hook(mk_gate_hook(i))

os.makedirs(args.out_dir, exist_ok=True)
nL = len(model.layers)
W = 136
for pr, ids in zip(prompts, all_ids):
    P = len(ids)
    for R in [int(x) for x in args.tails.split(",")]:
        TAIL.update(R=R, P=P)
        rec.clear()
        t0 = time.time()
        x = torch.tensor([ids])
        out_ids, logits, main_hidden = model.forward(x, 0)
        dt = time.time() - t0
        first = int(out_ids[0])
        H = {"P": P, "ids": ids, "tail": R, "n_layers": nL, "first_token": first, "logits": logits[0].float().clone(),
             "hidden_last": torch.stack([rec[i] for i in range(nL)])}
        if f"route0" in rec:
            H["route_counts"] = torch.stack([rec.pop(f"route{i}") for i in range(nL) if f"route{i}" in rec])
        for k in list(rec):
            if isinstance(k, str):
                H[k] = rec[k]
        win = torch.zeros(nL, W, 512, dtype=torch.bfloat16)
        for li, layer in enumerate(model.layers):
            ring = layer.attn.window_kv_cache[0]
            for p in range(max(0, P - 128), P):
                win[li, p % W] = ring[p % 128]
        H["win"] = win
        src2 = [l for l in (2, 8, 14) if l < nL]
        if src2:
            H["comp_r2"] = torch.stack([model.layers[l].attn.compress_kv_cache[0, : P // 2].clone() for l in src2])
            H["idxk_r2"] = torch.stack([model.layers[l].attn.indexer.k_cache[0, : P // 2].clone() for l in src2])
            carry = torch.zeros(len(src2), 1, 1024, dtype=torch.float32)
            if P % 2:
                for j, l in enumerate(src2):
                    c = model.layers[l].attn.compressor
                    carry[j, 0] = torch.cat([c.kv_state[0, 0], c.score_state[0, 0]]).float()
            H["carry_r2"] = carry
        if nL > 20:
            H["comp_r1"] = model.layers[20].attn.compress_kv_cache[0, :P].clone()
            H["idxk_r1"] = model.layers[20].attn.indexer.k_cache[0, :P].clone()
        if full and main_hidden is not None:
            H["main_hidden"] = main_hidden[0, -1].float().view(3, 5120).clone()
            model.forward_spec(out_ids, main_hidden, 0)
            dw = torch.zeros(3, W, 512, dtype=torch.bfloat16)
            for j, m in enumerate(model.mtp):
                ring = m.attn.window_kv_cache[0]
                for p in range(max(0, P - 128), P):
                    dw[j, p % W] = ring[p % 128]
            H["dspark_win"] = dw
        fn = os.path.join(args.out_dir, f"{pr.get('name', 'p')}_t{R}.pt")
        torch.save(H, fn)
        top = torch.log_softmax(H["logits"], -1).topk(5)
        print(f"{pr.get('name')} P={P} tail={R}: {dt:.0f}s first={first} {tok.decode([first])!r} "
              f"top5={[(int(i), round(float(v), 3)) for v, i in zip(top.values, top.indices)]} -> {fn}", flush=True)
print("REF_DONE", flush=True)
