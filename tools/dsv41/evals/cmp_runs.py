"""cmp_runs.py <task> <new dir> <ref dir> [<ref dir> ...] (directories under $EVAL_RUNS, default the current directory): accuracy, answers changed, flips
(+ = new right), identical texts, no-answer / truncated, new vs each reference."""
import json, sys
E = __import__('os').environ.get('EVAL_RUNS', '.') + '/'
L = lambda p: {json.loads(l)['id']: json.loads(l) for l in open(p)}
t, new, refs = sys.argv[1], sys.argv[2], sys.argv[3:]
b = L(E + f'{new}/{t}.jsonl')
acc = lambda d, ks: 100 * sum(d[k]['ok'] for k in ks) / len(ks)
na = lambda d: sum(not str(r.get('pred') or '').strip() for r in d.values()); tr = lambda d: sum(r['finish'] != 'stop' for r in d.values())
print(f'{t}: {new} {acc(b, list(b)):.2f} (n {len(b)}, no-answer {na(b)}, truncated {tr(b)}, mean tokens {sum(r["ctoks"] for r in b.values()) / len(b):.0f})')
for d in refs:
    try: a = L(E + f'{d}/{t}.jsonl')
    except FileNotFoundError: print('  missing', d); continue
    ks = sorted(set(a) & set(b)); fl = [k for k in ks if a[k]['ok'] != b[k]['ok']]
    print(f'  vs {d} {acc(a, ks):.2f} (no-answer {na(a)}, truncated {tr(a)}): answers changed {sum(a[k]["pred"] != b[k]["pred"] for k in ks)}, '
          f'flips {len(fl)} (+{sum(b[k]["ok"] for k in fl)} -{sum(a[k]["ok"] for k in fl)}), identical text {sum(a[k]["text"] == b[k]["text"] for k in ks)}/{len(ks)}')
