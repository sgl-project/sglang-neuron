"""Greedy outputs from a running server for speculative acceptance tests.
Kinds: chat (summarize a news article), tool (forced submit_report call on the article), filler (the traffic bench's
chat prompt, filler text), json-free. Prompt = chat template (+ tools); output ids from /generate (temperature 0).
Usage: gen_samples.py --url URL --tokenizer DIR --articles PARQUET --out samples.json [--n 12]"""
import argparse, json, sys, os, urllib.request, concurrent.futures as cf
sys.path.insert(0, "/tmp/repo/scripts")
from sglang_grammar_bench import ASK, TOOLS  # noqa
from sglang_traffic_bench import make_prompts  # noqa


def ids(x):
    x = x["input_ids"] if hasattr(x, "keys") else x
    return list(x[0] if x and isinstance(x[0], list) else x)


def gen(url, input_ids, n):
    body = json.dumps({"input_ids": input_ids, "sampling_params": {"temperature": 0, "max_new_tokens": n}}).encode()
    r = urllib.request.urlopen(urllib.request.Request(url + "/generate", body, {"Content-Type": "application/json"}),
                               timeout=900)
    d = json.loads(r.read())
    return d.get("output_ids"), d.get("text"), d.get("meta_info", {})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True); p.add_argument("--tokenizer", required=True)
    p.add_argument("--articles", required=True); p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=12); p.add_argument("--max-new", type=int, default=400)
    a = p.parse_args()
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    arts = [t for t in pq.read_table(a.articles, columns=["article"]).column("article").to_pylist()
            if 900 <= len(tok(t)["input_ids"]) <= 1150][: a.n]
    jobs = []
    for i, art in enumerate(arts):
        m = [{"role": "user", "content": "Summarize the report below in a few paragraphs.\n\n" + art}]
        jobs.append(("chat", i, ids(tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True))))
        m = [{"role": "user", "content": "Review the report below.\n\n" + art + ASK}]
        jobs.append(("tool", i, ids(tok.apply_chat_template(m, tools=TOOLS, tokenize=True, add_generation_prompt=True))))
    for i, m in enumerate(make_prompts(tok, 1200, 4, "s")):
        jobs.append(("filler", i, ids(tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True))))
        m2 = [dict(m[0])]; m2[0]["content"] += ASK
        jobs.append(("filler_tool", i, ids(tok.apply_chat_template(m2, tools=TOOLS, tokenize=True, add_generation_prompt=True))))
    out = []
    with cf.ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(gen, a.url, j[2], a.max_new): j for j in jobs}
        for f in cf.as_completed(futs):
            kind, i, pid = futs[f]
            oid, text, meta = f.result()
            if oid is None:
                oid = tok(text, add_special_tokens=False)["input_ids"]
            out.append({"kind": kind, "i": i, "prompt_ids": pid, "output_ids": oid, "text": text})
            print(kind, i, len(pid), len(oid), repr(text[:80]), flush=True)
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
