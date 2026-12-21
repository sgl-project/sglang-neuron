"""Offline speculative acceptance on real greedy outputs, target on CPU (HF bf16), chain drafts.
EAGLE-3 heads: draft at position i takes (target aux features at i, token i+1) and predicts token i+2; later chain
steps take the draft's own pre-norm hidden. Standalone draft model: teacher-forced argmax, longest matching run.
Each verify step emits accepted + 1 tokens. Prints mean tokens a verify step for chain length k = 1..8, per kind.
Usage: spec_accept.py --target DIR --samples s.json --eagle DIR[,DIR] --draft DIR[,DIR] --out res.json"""
import argparse, json, math, time, statistics
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

KMAX = 8


def rms(x, w, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_cos_sin(pos, theta, hd=128):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    f = pos.double()[:, None] * inv[None]
    e = torch.cat([f, f], -1)
    return e.cos().float(), e.sin().float()


def rot(x, cos, sin):  # x [T, H, D]
    h = x.shape[-1] // 2
    xr = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos[:, None] + xr * sin[:, None]


class Eagle3:
    def __init__(self, d, embed):
        cfg = json.load(open(d + "/config.json"))
        lc = cfg.get("transformer_layer_config", cfg)
        sd = {k: v.float() for k, v in load_file(d + "/model.safetensors").items()}
        pre = "midlayer." if "midlayer.fc" not in sd and any(k.startswith("midlayer.") for k in sd) else "layers.0."
        self.w = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        self.fc, self.norm, self.lm = sd["fc.weight"], sd["norm.weight"], sd["lm_head.weight"]
        self.d2t = sd["d2t"].long()
        self.embed = sd["embed_tokens.weight"] if "embed_tokens.weight" in sd else embed
        self.theta = lc.get("rope_theta", 10000.0)
        self.nbr = bool(cfg.get("norm_before_residual", False))
        self.eps = lc.get("rms_norm_eps", 1e-6)
        self.nh, self.nkv, self.hd = lc["num_attention_heads"], lc["num_key_value_heads"], lc.get("head_dim", 128)
        self.name = d.rstrip("/").split("/")[-1]

    def layer(self, emb, hid, pos, kc=None, vc=None):
        """emb, hid [T, H]; pos [T]; kc/vc cached [S, nkv, hd] (already rotated) prepended, causal within T."""
        w = self.w
        e = rms(emb, w["input_layernorm.weight"], self.eps)
        hn = rms(hid, w["hidden_norm.weight"], self.eps)
        resid = hn if self.nbr else hid
        x = torch.cat([e, hn], -1)
        T = x.shape[0]
        q = (x @ w["self_attn.q_proj.weight"].T).view(T, self.nh, self.hd)
        k = (x @ w["self_attn.k_proj.weight"].T).view(T, self.nkv, self.hd)
        v = (x @ w["self_attn.v_proj.weight"].T).view(T, self.nkv, self.hd)
        cos, sin = rope_cos_sin(pos, self.theta, self.hd)
        q, k = rot(q, cos, sin), rot(k, cos, sin)
        S = 0 if kc is None else kc.shape[0]
        K = k if kc is None else torch.cat([kc, k], 0)
        V = v if vc is None else torch.cat([vc, v], 0)
        g = self.nh // self.nkv
        Kr = K.repeat_interleave(g, 1).transpose(0, 1)  # [nh, S+T, hd]
        Vr = V.repeat_interleave(g, 1).transpose(0, 1)
        mask = torch.ones(T, S + T, dtype=torch.bool).tril(S)
        o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], Kr[None], Vr[None], attn_mask=mask[None, None])
        o = o[0].transpose(0, 1).reshape(T, -1) @ w["self_attn.o_proj.weight"].T
        h = o + resid
        m = rms(h, w["post_attention_layernorm.weight"], self.eps)
        m = (F.silu(m @ w["mlp.gate_proj.weight"].T) * (m @ w["mlp.up_proj.weight"].T)) @ w["mlp.down_proj.weight"].T
        h2 = m + h  # pre-norm hidden carried to the next draft step
        logits = rms(h2, self.norm, self.eps) @ self.lm.T
        d = logits.argmax(-1)
        return h2, d + self.d2t[d], k, v

    @torch.no_grad()
    def walk(self, S, feats, P):
        """S [T] tokens, feats [T, 3H] float, P prompt length. Returns {k: (steps, emitted)} and teacher-forced top-1."""
        T = S.shape[0]
        pos = torch.arange(T - 1)
        hid = feats[: T - 1] @ self.fc.T
        h2, pred, K, V = self.layer(self.embed[S[1:]].float(), hid, pos)
        tf = (pred[P - 1: T - 2] == S[P + 1: T]).float().mean().item()
        res = {}
        # chain per start m: d1 = pred[m-1]; later steps incremental with cache K[:m], V[:m]
        cache = {}

        def chain(m):
            if m in cache:
                return cache[m]
            ds, h, kc, vc, d = [], h2[m - 1: m], K[:m], V[:m], pred[m - 1]
            for j in range(KMAX):
                if j > 0:
                    if m + j >= T or ds[-1] != S[m + j].item():
                        break
                    hh, dd, k, v = self.layer(self.embed[d.view(1)].float(), h, torch.tensor([m + j - 1]), kc, vc)
                    kc, vc, h, d = torch.cat([kc, k]), torch.cat([vc, v]), hh, dd[0]
                ds.append(d.item())
            cache[m] = ds
            return ds
        for k in range(1, KMAX + 1):
            m, steps, emitted = P, 0, 0
            while m < T - 1:
                ds = chain(m)[:k]
                a = 0
                while a < len(ds) and m + 1 + a < T and ds[a] == S[m + 1 + a].item():
                    a += 1
                e = min(a + 1, T - 1 - m)
                m += e; steps += 1; emitted += e
            res[k] = (steps, emitted)
        return res, tf


def walk_tf(pred, S, P):
    """Standalone draft: pred[i] = draft argmax after S[:i+1]."""
    T = S.shape[0]
    hit = (pred[: T - 1] == S[1:T]).tolist()
    res = {}
    for k in range(1, KMAX + 1):
        m, steps, emitted = P, 0, 0
        while m < T - 1:
            a = 0
            while a < k and m + a < T - 1 and hit[m + a]:
                a += 1
            e = min(a + 1, T - 1 - m)
            m += e; steps += 1; emitted += e
        res[k] = (steps, emitted)
    return res, sum(hit[P:]) / max(1, len(hit[P:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True); ap.add_argument("--samples", required=True)
    ap.add_argument("--eagle", default=""); ap.add_argument("--draft", default="")
    ap.add_argument("--layers", default="2,24,45;3,25,46"); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=40); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForImageTextToText, AutoModelForCausalLM
    samples = json.load(open(a.samples))
    samples.sort(key=lambda s: (s["kind"], s["i"]))
    if a.limit:
        samples = samples[: a.limit]
    t0 = time.time()
    tgt = AutoModelForImageTextToText.from_pretrained(a.target, dtype=torch.bfloat16).eval()
    print(f"target loaded {time.time() - t0:.0f}s", flush=True)
    lm = tgt.model.language_model if hasattr(tgt.model, "language_model") else tgt.model
    embed = lm.embed_tokens.weight.detach().float()
    eagles = [Eagle3(d, embed) for d in a.eagle.split(",") if d]
    layer_sets = [[int(x) for x in s.split(",")] for s in a.layers.split(";")]
    drafts = []
    for d in [d for d in a.draft.split(",") if d]:
        drafts.append((d.rstrip("/").split("/")[-1], AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16).eval()))
    rows = []
    for s in samples:
        S = torch.tensor(s["prompt_ids"] + s["output_ids"])
        P = len(s["prompt_ids"])
        t1 = time.time()
        with torch.no_grad():
            o = lm(input_ids=S[None], output_hidden_states=True)
            hs = o.hidden_states
            if s is samples[0]:
                print('hidden_states', len(hs), flush=True)
            last = o.last_hidden_state[0]
            tlog = tgt.lm_head(last[P - 1:])
            tpred = tlog.argmax(-1)
        agree = (tpred[:-1] == S[P:]).float().mean().item()
        row = {"kind": s["kind"], "i": s["i"], "P": P, "n": len(s["output_ids"]), "target_agree": agree, "res": {}}
        for e in eagles:
            for ls in layer_sets:
                feats = torch.cat([hs[l][0] for l in ls], -1).float()
                r, tf = e.walk(S, feats, P)
                row["res"][f"{e.name}@{','.join(map(str, ls))}"] = {"tf": tf, "k": r}
        for name, dm in drafts:
            with torch.no_grad():
                pred = dm(input_ids=S[None]).logits[0].argmax(-1)
            r, tf = walk_tf(pred, S, P)
            row["res"][name] = {"tf": tf, "k": r}
        rows.append(row)
        print(f"ROW {s['kind']} {s['i']} P={P} n={row['n']} agree={agree:.3f} {time.time() - t1:.0f}s " +
              " ".join(f"{k}: tf={v['tf']:.2f} k3={v['k'][3][1] / v['k'][3][0]:.2f}" for k, v in row["res"].items()),
              flush=True)
        json.dump(rows, open(a.out, "w"))
    kinds = sorted({r["kind"] for r in rows})
    for name in rows[0]["res"]:
        for kind in kinds:
            R = [r for r in rows if r["kind"] == kind]
            line = " ".join(f"k{k}={sum(r['res'][name]['k'][k][1] for r in R) / sum(r['res'][name]['k'][k][0] for r in R):.2f}"
                            for k in range(1, KMAX + 1))
            print(f"ACCEPT {name} {kind} ({len(R)}): tf={statistics.mean(r['res'][name]['tf'] for r in R):.3f} {line}",
                  flush=True)


if __name__ == "__main__":
    main()
