"""compare_evals.py <dir A> <dir B> [names A B]: item-level comparison of eval_acc.py outputs (same tasks, same items).

Per task: accuracy of each side, the share of items with the same extracted answer, the discordant pairs (A right / B wrong
and the reverse) and the exact two-sided McNemar p-value of the accuracy difference (binomial on the discordant pairs)."""
import json, math, os, sys

def load(p):
    return {r["id"]: r for r in (json.loads(l) for l in open(p) if l.strip())}

def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)

A, B = sys.argv[1], sys.argv[2]
na, nb = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("A", "B")
print(f"| task | n | {na} acc | {nb} acc | diff | same answer | {na} only right | {nb} only right | McNemar p | {na} tokens | {nb} tokens |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for task in ("gsm8k", "mmlupro", "aime"):
    pa, pb = os.path.join(A, task + ".jsonl"), os.path.join(B, task + ".jsonl")
    if not (os.path.exists(pa) and os.path.exists(pb)):
        continue
    a, b = load(pa), load(pb)
    ids = sorted(set(a) & set(b))
    if not ids:
        continue
    acc_a = sum(a[i]["ok"] for i in ids) / len(ids); acc_b = sum(b[i]["ok"] for i in ids) / len(ids)
    same = sum(a[i]["pred"] == b[i]["pred"] for i in ids) / len(ids)
    ob = sum(a[i]["ok"] and not b[i]["ok"] for i in ids); oc = sum(b[i]["ok"] and not a[i]["ok"] for i in ids)
    ta = sum(a[i]["ctoks"] or 0 for i in ids) / len(ids); tb = sum(b[i]["ctoks"] or 0 for i in ids) / len(ids)
    print(f"| {task} | {len(ids)} | {acc_a:.4f} | {acc_b:.4f} | {acc_a - acc_b:+.4f} | {same:.3f} | {ob} | {oc} | {mcnemar(ob, oc):.3f} | {ta:.0f} | {tb:.0f} |")
