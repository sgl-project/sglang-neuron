"""aime_pool.py <H100 x8 jsonl> <trn2 run a jsonl> <trn2 run b jsonl>: pooled AIME x8 accuracy of two trn2 runs (480
samples) with a 95% CI of the H100 - trn2 difference (problem-level bootstrap), per-problem solve rates side by side
(H100 /8, run a /8, run b /8), identical-text count between the runs (sampling really differs?), and the gate check:
any problem H100 solves 8/8 that trn2 solves <= 2/8 in a run."""
import collections, json, random, sys
def load(p):
    d = collections.defaultdict(list)
    for l in open(p):
        r = json.loads(l); d[r["id"].split("#")[0]].append(r)
    return d
H, A, B = (load(p) for p in sys.argv[1:4])
probs = sorted(H, key=lambda k: int(k))
rate = lambda d, k: sum(r["ok"] for r in d.get(k, [])) / max(1, len(d.get(k, [])))
pa = sum(sum(r["ok"] for r in A[k]) for k in probs) / sum(len(A[k]) for k in probs)
pb = sum(sum(r["ok"] for r in B[k]) for k in probs) / sum(len(B[k]) for k in probs)
ph = sum(sum(r["ok"] for r in H[k]) for k in probs) / sum(len(H[k]) for k in probs)
pooled = (pa + pb) / 2
rng = random.Random(0); diffs = []
for _ in range(10000):
    s = [rng.choice(probs) for _ in probs]
    diffs.append(sum(rate(H, k) for k in s) / len(s) - sum((rate(A, k) + rate(B, k)) / 2 for k in s) / len(s))
diffs.sort(); lo, hi = diffs[250], diffs[9750]
same = sum(ra["text"] == rb["text"] for k in probs for ra, rb in zip(A[k], B[k]))
print(f"H100 {ph:.4f}  trn2 run a {pa:.4f}  run b {pb:.4f}  pooled (480) {pooled:.4f}; H100 - pooled {ph - pooled:+.4f}, "
      f"95% CI [{lo:+.4f}, {hi:+.4f}] (problem bootstrap); identical texts a vs b: {same}/{sum(len(A[k]) for k in probs)}")
print("problem  H100  run_a  run_b")
flag = []
for k in probs:
    h, a, b = (sum(r["ok"] for r in d[k]) for d in (H, A, B))
    print(f"  #{k:>2}    {h}/8    {a}/8    {b}/8" + ("   <-- H100 8/8, trn2 <= 2/8" if h == 8 and min(a, b) <= 2 else ""))
    if h == 8 and min(a, b) <= 2:
        flag.append(k)
print(f"GATE pooled >= 0.725: {pooled >= 0.725}; CI includes 0: {lo <= 0 <= hi}; systematic-loss problems: {flag or 'none'}")
print("AIME_POOL", "CLOSED" if (pooled >= 0.725 or (lo <= 0 <= hi and not flag)) else "OPEN")
