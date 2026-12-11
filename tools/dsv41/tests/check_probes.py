"""check_probes.py <probe log> [--url http://127.0.0.1:8000] [--n N] [--out FILE]: re-send pd_soak.py's identity probes
(greedy, same messages, same max_tokens) and compare the answers with the ones served during the soak. The servers must
be cold for the re-run: flush the prefill's radix + host tiers (POST <prefill>/flush_cache) and restart the decode first,
so the re-run computes every row from scratch. Prints PROBES_MATCH k/n (exact text), first-token agreement, and the
mismatches; ends with CHECK_PROBES_DONE."""
import argparse, http.client, json, random

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--n", type=int, default=0, help="sample size (0: all)")
ap.add_argument("--tokens", type=int, default=16)
ap.add_argument("--out", default=None)
a = ap.parse_args()
host, port = a.url.split("//")[1].split(":")
rs = [json.loads(l) for l in open(a.log)]
rs = [r for r in rs if r["err"] is None and r["status"] == 200]
if a.n and len(rs) > a.n:
    rs = random.Random(0).sample(rs, a.n)
rs.sort(key=lambda r: r["P_chars"])  # short first
same = first = 0
outf = open(a.out, "w") if a.out else None
for k, r in enumerate(rs):
    body = {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "messages": r["msgs"], "max_tokens": a.tokens,
            "temperature": 0, "stream": False}
    import time
    t0 = time.time()
    c = http.client.HTTPConnection(host, int(port), timeout=1800)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    raw = c.getresponse().read()
    c.close()
    cached = None
    try:
        j = json.loads(raw)
        out = j["choices"][0]["message"]["content"] or ""
        cached = ((j.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    except Exception:  # noqa: BLE001
        out = None
    ok = out == r["out"]
    same += ok
    f1 = out is not None and out[:1] == r["out"][:1] and (out.split() or [""])[0] == (r["out"].split() or [""])[0]
    first += f1
    rec = {"t0": round(t0, 3), "t1": round(time.time(), 3), "i": k, "lane": r["lane"], "sess": r["sess"], "turn": r["turn"], "P_chars": r["P_chars"], "same": ok, "cached": cached,
           "first_word_same": f1, "soak": r["out"], "cold": out}
    if outf:
        outf.write(json.dumps(rec) + "\n"); outf.flush()
    if not ok:
        print("PROBE_DIFF", json.dumps({k2: rec[k2] for k2 in ("lane", "sess", "turn", "P_chars", "soak", "cold")})[:400],
              flush=True)
print(f"PROBES_MATCH {same}/{len(rs)} exact; first word {first}/{len(rs)}", flush=True)
print("CHECK_PROBES_DONE", flush=True)
