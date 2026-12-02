#!/bin/bash
# One greedy chat request, then (LONG=1) a needle in about 16K tokens of generated text. URL is the one-node server
# (the default) or the balancer of a prefill/decode pair (http://127.0.0.1:8000). No reasoning parser is set: the
# model's reasoning comes back in "content", before the answer.
set -euo pipefail

URL=${URL:-http://127.0.0.1:30000}

curl -sf "$URL/health" > /dev/null || { echo "nothing answers at $URL/health: start it first, or set URL" >&2; exit 1; }
curl -s "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "model": "ergo", "temperature": 0, "max_tokens": 256,
  "messages": [{"role": "user", "content": "What is 17 * 23? Answer with the number."}]}'
echo

if [ "${LONG:-0}" = "1" ]; then
    # the answer contains 7319-KESTREL-42
    URL=$URL python3 - <<'PY'
import json, os, random, urllib.request

r = random.Random(0)
lines = [f"Entry {i}: station {r.choice('ABCDEFGH')}{r.randint(10, 99)} logged reading {r.randint(100, 999)}."
         for i in range(1200)]
lines.insert(600, "IMPORTANT: the vault access code is 7319-KESTREL-42.")
prompt = ("Below is a log. Read it and answer the question at the end.\n\n" + "\n".join(lines) +
          "\n\nQuestion: what is the vault access code in the log? Answer with the code only.")
body = json.dumps({"model": "ergo", "temperature": 0, "max_tokens": 128,
                   "messages": [{"role": "user", "content": prompt}]}).encode()
req = urllib.request.Request(os.environ["URL"] + "/v1/chat/completions", body, {"Content-Type": "application/json"})
out = json.load(urllib.request.urlopen(req, timeout=600))
print(out["usage"]["prompt_tokens"], "prompt tokens:", out["choices"][0]["message"]["content"])
PY
fi
