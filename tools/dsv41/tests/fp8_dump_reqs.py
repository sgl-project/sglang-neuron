"""fp8_dump_reqs.py [--url]: the FP8 push-oracle requests (lean gate 3a, cp_split9 dump pair; DSV41CP_DUMP_PUSH +
DSV41_DUMP_SLOT on): serial greedy 16-token requests, each cold except the reuse turn:
  short P ~100 (< 136: a partial window ring), odd P ~5001, ~100K, the ~100K session's next turn (rows_from > 0 on the
  decode: reuse), ~300K. One JSON line each (tag, P, cached, out, s)."""
import argparse, http.client, json, os, random, time
ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8000"); a = ap.parse_args()
host, port = a.url.split("//")[1].split(":")
if not os.environ.get("DSV41_TESTDATA"):
    raise SystemExit("set DSV41_TESTDATA (the directory holding agx_corpus.txt; tools/dsv41/pd/pd.env names it, "
                     "export it or source tools/dsv41/pd/load_env.sh first)")
corpus = open(os.path.join(os.environ["DSV41_TESTDATA"], "agx_corpus.txt")).read(); CPT = 3.6; rng = random.Random(int(time.time()))


def ask(msgs, n=16):
    c = http.client.HTTPConnection(host, int(port), timeout=3600); t = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps({"model": "deepseek-ai/DeepSeek-V4.1-Flash", "messages": msgs,
              "max_tokens": n, "temperature": 0}), {"Content-Type": "application/json"})
    j = json.loads(c.getresponse().read()); c.close(); u = j.get("usage") or {}
    return (j["choices"][0]["message"]["content"] or ""), u.get("prompt_tokens"), (u.get("prompt_tokens_details") or {}).get("cached_tokens"), round(time.time() - t, 1)


def text(tok):  # a corpus slice of ~tok tokens (the corpus is ~1.5M tokens; long slices wrap)
    n = int(tok * CPT); o = rng.randrange(0, len(corpus) - 1); s = (corpus * (1 + n // len(corpus) + 1))[o:o + n]
    return f"[fp8 dump {time.time()}] " + s


def one(tag, msgs):
    o, P, c, s = ask(msgs); print(json.dumps({"tag": tag, "P": P, "cached": c, "out": o, "s": s}), flush=True); return o


one("short", [{"role": "user", "content": "Name three prime numbers and say why each is prime."}])
one("odd5001", [{"role": "user", "content": text(4990) + "\nSummarize the text above in one sentence."}])
m = [{"role": "user", "content": text(100000) + "\nWhat is the main topic of the text above?"}]
o = one("100k", m)
one("100k_reuse", m + [{"role": "assistant", "content": o}, {"role": "user", "content": text(3000) + "\nAnd this part?"}])
one("300k", [{"role": "user", "content": text(300000) + "\nWhat is the main topic of the text above?"}])
print("DUMP_REQS_DONE", flush=True)
