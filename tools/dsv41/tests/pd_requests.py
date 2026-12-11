"""pd_requests.py --mode dump|dense [--url]: cp_split10 verification requests, serial, greedy 16 tokens, one JSON
line each (tag, P, cached, out, s).
  dump:  short (P < 136), odd ~5K, 100K cold + its next turn (reuse), 300K cold, ~1M cold (push-oracle rooms).
  dense: ~1M cold + its cached next turn, then 40 distinct cold ~100K prompts back to back (the dense-cold stall check)."""
import argparse, http.client, json, os, random, time
ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8000"); ap.add_argument("--mode", required=True)
ap.add_argument("--n", type=int, default=40); a = ap.parse_args()
host, port = a.url.split("//")[1].split(":")
if not os.environ.get("DSV41_TESTDATA"):
    raise SystemExit("set DSV41_TESTDATA (the directory holding agx_corpus.txt; tools/dsv41/pd/pd.env names it, "
                     "export it or source tools/dsv41/pd/load_env.sh first)")
corpus = open(os.path.join(os.environ["DSV41_TESTDATA"], "agx_corpus.txt")).read(); CPT = 3.6; rng = random.Random(int(time.time()))


def ask(msgs, n=16):
    c = http.client.HTTPConnection(host, int(port), timeout=3600); t = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps({"model": "deepseek-ai/DeepSeek-V4.1-Flash", "messages": msgs,
              "max_tokens": n, "temperature": 0}), {"Content-Type": "application/json"})
    resp = c.getresponse(); body = resp.read(); c.close()
    try:
        j = json.loads(body); u = j.get("usage") or {}
        return (j["choices"][0]["message"]["content"] or ""), u.get("prompt_tokens"), (u.get("prompt_tokens_details") or {}).get("cached_tokens"), round(time.time() - t, 2), resp.status
    except Exception:  # noqa: BLE001
        return body[:200].decode(errors="replace"), None, None, round(time.time() - t, 2), resp.status


def text(tok):
    n = int(tok * CPT); o = rng.randrange(0, len(corpus) - 1); s = (corpus * (1 + n // len(corpus) + 1))[o:o + n]
    return f"[rel10 {time.time()} {rng.random()}] " + s


def one(tag, msgs):
    o, P, c, s, st = ask(msgs); print(json.dumps({"tag": tag, "status": st, "P": P, "cached": c, "out": o[:80], "s": s}), flush=True); return o


def turn2(tag, tok):
    m = [{"role": "user", "content": text(tok) + "\nWhat is the main topic of the text above?"}]
    o = one(tag, m)
    one(tag + "_reuse", m + [{"role": "assistant", "content": o}, {"role": "user", "content": text(3000) + "\nAnd this part?"}])


if a.mode == "dump":
    one("short", [{"role": "user", "content": "Name three prime numbers and say why each is prime."}])
    one("odd5k", [{"role": "user", "content": text(4990) + "\nSummarize the text above in one sentence."}])
    turn2("100k", 100000)
    one("300k", [{"role": "user", "content": text(300000) + "\nWhat is the main topic of the text above?"}])
    one("1m", [{"role": "user", "content": text(985000) + "\nWhat is the main topic of the text above?"}])
else:
    turn2("1m", 985000)
    for i in range(a.n):
        one(f"cold{i}", [{"role": "user", "content": text(100000) + "\nWhat is the main topic of the text above?"}])
print("REQS_DONE", flush=True)
