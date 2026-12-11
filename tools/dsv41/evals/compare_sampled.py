"""compare_sampled.py <A.jsonl> <B.jsonl> [names]: repeated-sample evals (ids <id>#<k>) compared per problem: mean accuracy,
problem-level bootstrap 95% CI of the difference, and the problems whose pass rates differ most."""
import collections, json, random, sys

def load(p):
    d = collections.defaultdict(list)
    for l in open(p):
        if l.strip():
            r = json.loads(l); d[str(r["id"]).split("#")[0]].append(r)
    return d

a, b = load(sys.argv[1]), load(sys.argv[2]); na, nb = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("A", "B")
P = sorted(set(a) & set(b), key=lambda x: int(x) if x.isdigit() else x)
ra = {p: sum(r["ok"] for r in a[p]) / len(a[p]) for p in P}; rb = {p: sum(r["ok"] for r in b[p]) / len(b[p]) for p in P}
ma, mb = sum(ra.values()) / len(P), sum(rb.values()) / len(P)
rng = random.Random(0); diffs = []
for _ in range(10000):
    s = [rng.choice(P) for _ in P]; diffs.append(sum(ra[p] - rb[p] for p in s) / len(s))
diffs.sort()
ta = sum(r["ctoks"] or 0 for p in P for r in a[p]) / sum(len(a[p]) for p in P)
tb = sum(r["ctoks"] or 0 for p in P for r in b[p]) / sum(len(b[p]) for p in P)
la = sum(r["finish"] == "length" for p in P for r in a[p]); lb = sum(r["finish"] == "length" for p in P for r in b[p])
print(f"problems {len(P)}, samples {na} {sum(len(a[p]) for p in P)} / {nb} {sum(len(b[p]) for p in P)}")
print(f"mean accuracy {na} {ma:.4f}  {nb} {mb:.4f}  diff {ma - mb:+.4f}  95% CI [{diffs[250]:+.4f}, {diffs[9750]:+.4f}]")
print(f"mean completion tokens {na} {ta:.0f}  {nb} {tb:.0f}; truncated {na} {la}  {nb} {lb}")
print("largest per-problem differences:", ", ".join(f"#{p} {ra[p]:.2f} vs {rb[p]:.2f}" for p in sorted(P, key=lambda p: -abs(ra[p] - rb[p]))[:6]))
