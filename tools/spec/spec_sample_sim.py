"""Speculative decoding simulated end to end on CPU under the customer's sampler (temperature 0.7, top_k 20, top_p
0.8, seeded) with an EAGLE-3 chain draft, to measure tokens a verify step on a real sampled trajectory.

Each step: the draft (greedy chain of K tokens) runs from the target's aux features; the target (HF bf16, KV cache)
verifies [last token, d1..dK] in one forward; draft token j is accepted with probability p_target(d_j) (the draft is
one-hot), else a token is drawn from p_target with d_j removed and the step ends; if all K pass, a bonus token is drawn.
Each step records a (accepted drafts); tokens a step for any k <= K is mean(min(a, k) + 1) (the first k decisions of
a K-chain are those of a k-chain from the same context). --temperature 0 runs the same loop greedily (accept iff
d_j == argmax), a check against spec_accept.py's teacher-forced numbers.
Usage: spec_sample_sim.py --target DIR --eagle DIR --samples s.json --out o.json [--kinds chat,tool] [--K 4]
       [--shard i/n]"""
import argparse, json, time
import torch
import torch.nn.functional as F
from spec_accept import Eagle3


def filt(logits, T, top_k, top_p):
    if T == 0:
        return None
    lg = logits.float() / T
    v, i = lg.topk(top_k)
    p = torch.softmax(v, -1)
    c = p.cumsum(-1)
    keep = (c - p) < top_p
    p = torch.where(keep, p, torch.zeros_like(p))
    p = p / p.sum()
    out = torch.zeros_like(lg)
    out[i] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True); ap.add_argument("--eagle", required=True)
    ap.add_argument("--samples", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", default="chat,tool"); ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7); ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.8); ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--layers", default="2,24,45"); ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForImageTextToText, DynamicCache
    si, sn = map(int, a.shard.split("/"))
    samples = [s for s in json.load(open(a.samples)) if s["kind"] in a.kinds.split(",")]
    samples.sort(key=lambda s: (s["kind"], s["i"]))
    samples = samples[si::sn]
    tgt = AutoModelForImageTextToText.from_pretrained(a.target, dtype=torch.bfloat16).eval()
    lm = tgt.model.language_model
    eos = {151645, 151643}
    E = Eagle3(a.eagle, lm.embed_tokens.weight.detach().float())
    LS = [int(x) for x in a.layers.split(",")]
    rows = []

    def tforward(ids, start, cache):
        T = ids.shape[0]
        pos = torch.arange(start, start + T)
        o = lm(input_ids=ids[None], position_ids=pos.view(1, 1, T).expand(3, 1, T), past_key_values=cache,
               use_cache=True, output_hidden_states=True, cache_position=pos)
        feats = torch.cat([o.hidden_states[l][0] for l in LS], -1).float()
        return tgt.lm_head(o.last_hidden_state[0]).float(), feats

    for s in samples:
        t0 = time.time()
        gen = torch.Generator().manual_seed(a.seed + 1000 * (s["kind"] == "tool") + s["i"])
        prompt = s["prompt_ids"]
        P = len(prompt)
        cache = DynamicCache()
        with torch.no_grad():
            logits, feats = tforward(torch.tensor(prompt), 0, cache)            # cache covers prompt[0..P-1]
            p0 = filt(logits[-1], a.temperature, a.top_k, a.top_p)
            first = int(logits[-1].argmax()) if p0 is None else int(torch.multinomial(p0, 1, generator=gen))
            S = list(prompt) + [first]                                        # target cache covers S[:-1]
            F_ = [feats]                                                      # aux features of S[:-1]
            dK = dV = dH = None                                               # draft cache over draft positions
            acc_hist = []
            while len(S) - P < a.max_new and S[-1] not in eos:
                L = len(S)
                feat_all = torch.cat(F_, 0)                                   # [L-1, 3H]
                # draft positions 0..L-2 take (f_i, S[i+1]); extend the draft cache to L-2
                have = 0 if dK is None else dK.shape[0]
                newpos = torch.arange(have, L - 1)
                embs = E.embed[torch.tensor(S[have + 1:L])].float()
                hid = feat_all[have:L - 1] @ E.fc.T
                kc = None if dK is None else dK
                vc = None if dV is None else dV
                h2, pred, k_, v_ = E.layer(embs, hid, newpos, kc, vc)
                dK = k_ if dK is None else torch.cat([dK, k_]); dV = v_ if dV is None else torch.cat([dV, v_])
                # chain
                drafts = [int(pred[-1])]
                h, kc2, vc2 = h2[-1:], dK, dV
                for j in range(1, a.K):
                    hh, dd, kk, vv = E.layer(E.embed[torch.tensor([drafts[-1]])].float(), h, torch.tensor([L - 2 + j]), kc2, vc2)
                    kc2, vc2, h = torch.cat([kc2, kk]), torch.cat([vc2, vv]), hh
                    drafts.append(int(dd[0]))
                # verify
                ids = torch.tensor([S[-1]] + drafts)
                logits, feats = tforward(ids, L - 1, cache)                   # rows: after S[-1], after d1, ...
                acc = 0
                nxt = None
                for j in range(a.K + 1):
                    p = filt(logits[j], a.temperature, a.top_k, a.top_p)
                    if j == a.K:
                        nxt = int(logits[j].argmax()) if p is None else int(torch.multinomial(p, 1, generator=gen))
                        break
                    d = drafts[j]
                    if p is None:
                        ok = int(logits[j].argmax()) == d
                    else:
                        ok = bool(torch.rand(1, generator=gen) < p[d])
                    if ok:
                        acc += 1
                        continue
                    if p is None:
                        nxt = int(logits[j].argmax())
                    else:
                        q = p.clone(); q[d] = 0
                        nxt = int(torch.multinomial(q / q.sum(), 1, generator=gen))
                    break
                acc_hist.append(acc)
                new = drafts[:acc] + [nxt]
                # keep the target cache and features for S[-1] and the accepted drafts
                cache.crop(L - 1 + 1 + acc)
                F_.append(feats[:1 + acc])
                # the draft cache past L-2 was the chain's; it gets rebuilt from true features next step
                dK, dV = dK[:L - 1], dV[:L - 1]
                S.extend(new)
                if any(t in eos for t in new):
                    S = S[:len(S) - len(new) + next(i for i, t in enumerate(new) if t in eos) + 1]
        n_out = len(S) - P
        res = {k: sum(min(x, k) + 1 for x in acc_hist) / max(1, len(acc_hist)) for k in range(1, a.K + 1)}
        rows.append({"kind": s["kind"], "i": s["i"], "n": n_out, "steps": len(acc_hist), "acc": acc_hist,
                     "tokens_per_step": res, "text_ids": S[P:]})
        print(f"SIM {s['kind']} {s['i']} out={n_out} steps={len(acc_hist)} " +
              " ".join(f"k{k}={v:.2f}" for k, v in res.items()) + f" {time.time() - t0:.0f}s", flush=True)
        json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
