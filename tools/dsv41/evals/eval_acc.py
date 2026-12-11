"""eval_acc.py: accuracy evals through an OpenAI-compatible endpoint, one JSON line per item (resumable).

    python eval_acc.py --url http://<host>:8000/v1 --task gsm8k|mmlupro|aime --data <file.json> --out <file.jsonl>
                       [--conc 16] [--max-tokens N] [--reasoning no_think|high] [--temperature 0]

Greedy (temperature 0) by default so two implementations of the same model can be compared item by item. Prompts:
gsm8k / aime ask for the final answer in \\boxed{}; mmlupro asks for "The answer is (X)" (TIGER-Lab's format).
At the end it prints accuracy, the share of items with no extractable answer and the mean completion tokens."""
# DSv4.1 no-think: vLLM's deepseek_v41 tokenizer reads thinking / enable_thinking, the HF jinja template thinking_mode
NO_THINK = {"thinking": False, "enable_thinking": False, "thinking_mode": "chat"}
import argparse, sys, concurrent.futures as cf, json, os, re, sys, threading, time

from openai import OpenAI

LETTERS = "ABCDEFGHIJ"


def prompt(task, it):
    if task in ("gsm8k", "aime"):
        return f"{it['q']}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(it["opts"]))
    return (f"The following is a multiple choice question about {it['cat']}. Think step by step and then finish your "
            f"answer with \"The answer is (X)\" where X is the correct letter choice.\n\nQuestion: {it['q']}\n"
            f"Options:\n{opts}")


def boxed(text):
    out, i = None, 0
    while True:
        i = text.find("\\boxed{", i)
        if i < 0:
            return out
        j, depth = i + 7, 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0); j += 1
        out = text[i + 7:j - 1]; i = j


def norm_num(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    s = re.sub(r"\\(text|mathrm)\{[^}]*\}", "", s).replace("\\!", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    v = float(m[-1])
    return str(int(v)) if v == int(v) else str(v)


def extract(task, text):
    if task in ("gsm8k", "aime"):
        b = boxed(text)
        if b is not None:
            return norm_num(b)
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        return norm_num(nums[-1]) if nums else None
    m = re.findall(r"answer is \(?\s*([A-J])\s*\)?", text)
    if m:
        return m[-1]
    m = re.findall(r"\b([A-J])\)?\s*$", text.strip())
    return m[-1] if m else None


def correct(task, pred, gold):
    if pred is None:
        return False
    if task == "mmlupro":
        return pred == gold
    return norm_num(pred) == norm_num(gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", default="tencent/Hy4-FP8")
    ap.add_argument("--task", required=True, choices=["gsm8k", "mmlupro", "aime"])
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--conc", type=int, default=16); ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--reasoning", default="no_think"); ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--repeat", type=int, default=1, help="samples per item (ids become <id>#<k>); use with --temperature > 0")
    ap.add_argument("--top-p", type=float, default=1.0)
    a = ap.parse_args()
    max_tokens = a.max_tokens or {"gsm8k": 4096, "mmlupro": 4096, "aime": 32768}[a.task]
    items = json.load(open(a.data))[:a.limit]
    if a.repeat > 1:
        items = [dict(it, id=f"{it['id']}#{k}") for k in range(a.repeat) for it in items]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out) if l.strip()}
    todo = [it for it in items if it["id"] not in done]
    client = OpenAI(base_url=a.url, api_key="EMPTY", timeout=7200, max_retries=2)
    lock = threading.Lock(); f = open(a.out, "a"); t0 = time.time(); n = [0]

    def one(it):
        t = time.time()
        r = client.chat.completions.create(
            model=a.model, messages=[{"role": "user", "content": prompt(a.task, it)}], temperature=a.temperature,
            top_p=a.top_p, max_tokens=max_tokens, extra_body={"chat_template_kwargs": (NO_THINK if a.reasoning == "no_think" else {"thinking": True, "enable_thinking": True, "thinking_mode": "thinking", "reasoning_effort": a.reasoning})})
        msg = r.choices[0].message
        text = (getattr(msg, "reasoning_content", None) or "") + "\n" + (msg.content or "")
        pred = extract(a.task, msg.content or text)
        if pred is None:
            pred = extract(a.task, text)
        rec = {"id": it["id"], "gold": it["a"], "pred": pred, "ok": correct(a.task, pred, it["a"]),
               "finish": r.choices[0].finish_reason, "ctoks": r.usage.completion_tokens if r.usage else None,
               "sec": round(time.time() - t, 2), "text": text}
        with lock:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush(); n[0] += 1
            if n[0] % 50 == 0:
                print(f"{n[0]}/{len(todo)} {time.time() - t0:.0f}s", flush=True)

    nerr = 0
    with cf.ThreadPoolExecutor(a.conc) as ex:
        for fut in cf.as_completed([ex.submit(one, it) for it in todo]):
            if fut.exception():
                nerr += 1
                print("ERROR", repr(fut.exception())[:300], flush=True)
    f.close()
    recs = [json.loads(l) for l in open(a.out) if l.strip()]
    # a partial run is not a result: any failed request (5xx, connection error, timeout) or any item without a
    # response fails the eval loudly (EVAL_INCOMPLETE, exit 3) instead of scoring the subset; rerun to resume
    have = {r["id"] for r in recs}
    missing = [it["id"] for it in items if it["id"] not in have]
    if nerr or missing:
        print(json.dumps({"task": a.task, "EVAL_INCOMPLETE": True, "expected": len(items), "have": len(have),
                          "missing": len(missing), "request_errors": nerr}), flush=True)
        sys.exit(3)
    acc = sum(r["ok"] for r in recs) / len(recs); inv = sum(r["pred"] is None for r in recs) / len(recs)
    trunc = sum(r["finish"] == "length" for r in recs) / len(recs)
    toks = [r["ctoks"] for r in recs if r["ctoks"]]
    print(json.dumps({"task": a.task, "n": len(recs), "accuracy": round(acc, 4), "no_answer": round(inv, 4),
                      "truncated": round(trunc, 4), "mean_completion_tokens": round(sum(toks) / max(1, len(toks)), 1),
                      "wall_s": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
