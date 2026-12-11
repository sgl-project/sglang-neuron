"""agx_summary.py <results dir>: one AgentX run's report from agx_run.sh's $RUNS/results_<run>/: the harness headline (the point
JSON as the harness writes it), profiled-record splits (TTFT cold vs cached = usage_prompt_cache_read_tokens >= 90% of
the prompt), cached-token share, truncation / overflow counts, and the prefill queue-wait delta from the metrics
snapshots agx_run.sh took at the start / end (tp_rank 0 histogram)."""
import glob, json, re, sys
base = sys.argv[1].rstrip("/"); R = base.rsplit("results_", 1)[-1]
pj = [p for p in glob.glob(f"{base}/*/*.json") if "point_inputs" not in p][0]
d = json.load(open(pj))
flat = {}
def walk(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, f"{p}.{k}" if p else k)
    elif not isinstance(o, list):
        flat[p] = o
walk(d)
keys = ["num_requests_total", "num_requests_successful", "request_accounting.records_warmup_dropped",
        "request_accounting.records_error_dropped", "request_metrics.qps.mean", "request_metrics.latency.ttft.mean",
        "request_metrics.latency.ttft.p50", "request_metrics.latency.ttft.p90", "request_metrics.latency.ttft.p99",
        "request_metrics.latency.e2el.p50", "request_metrics.latency.e2el.p90", "request_metrics.latency.tpot.p50",
        "request_metrics.latency.tpot.p90", "request_metrics.throughput.output.tokens_per_second",
        "request_metrics.throughput.input.tokens_per_second", "request_metrics.throughput.total.tokens_per_second",
        "request_metrics.throughput.per_gpu.total_tput_tps", "request_metrics.throughput.per_gpu.output_tput_tps",
        "request_metrics.tokens.input.mean", "request_metrics.tokens.input.p90", "request_metrics.tokens.output_actual.mean",
        "request_metrics.throughput.duration_seconds", "request_metrics.cache.theoretical_cache_hit_rate",
        "server_metrics.cache.overall_cache_hit_rate", "server_metrics.cache.gpu_cache_hit_rate",
        "server_metrics.cache.cpu_cache_hit_rate"]
print(f"== {R}: harness headline ({pj.split('/')[-1]})")
for k in keys:
    if k in flat:
        v = flat[k]
        print(f"  {k} = {round(v, 4) if isinstance(v, float) else v}")
recs = []
for p in glob.glob(f"{base}/*/results/**/profile_export.jsonl", recursive=True):
    for l in open(p):
        r = json.loads(l); m = r.get("metrics", {}); md = r.get("metadata", {})
        if md.get("phase_kind") == "warmup" or md.get("benchmark_phase") == "warmup":
            continue
        g = lambda k: (m.get(k) or {}).get("value")
        recs.append({"ttft": g("time_to_first_token"), "lat": g("request_latency"), "pt": g("usage_prompt_tokens") or g("input_sequence_length") or 0,
                     "cr": g("usage_prompt_cache_read_tokens") or 0, "out": g("output_token_count") or 0,
                     "overflow": md.get("context_overflow_skip"), "cancel": md.get("was_cancelled"), "mis": g("osl_mismatch_diff_pct")})
def pct(v, q):
    v = sorted(x for x in v if x is not None); return round(v[min(len(v) - 1, int(q * len(v)))] / 1000, 2) if v else None
cached = [r for r in recs if r["pt"] and r["cr"] >= 0.9 * r["pt"]]; cold = [r for r in recs if r not in cached]
print(f"  profiled records {len(recs)}: cached (>= 90% read) {len(cached)}, cold / partial {len(cold)}")
print(f"  TTFT s cold p50/p90/p99 {[pct([r['ttft'] for r in cold], q) for q in (.5, .9, .99)]}; cached {[pct([r['ttft'] for r in cached], q) for q in (.5, .9, .99)]}")
print(f"  cached-token share {sum(r['cr'] for r in recs) / max(1, sum(r['pt'] for r in recs)):.4f}; context_overflow_skip {sum(1 for r in recs if r['overflow'])}; cancelled {sum(1 for r in recs if r['cancel'])}; "
      f"osl mismatch > 0 {sum(1 for r in recs if (r['mis'] or 0) > 0)}")
def q(path):
    try:
        txt = open(path).read()
    except OSError:
        return None
    b = {}
    for m in re.finditer(r'sglang:queue_time_seconds_bucket\{[^}]*le="([^"]+)"[^}]*tp_rank="0"[^}]*\} ([0-9.e+]+)', txt):
        b[float(m.group(1)) if m.group(1) != "+Inf" else float("inf")] = float(m.group(2))
    s = re.search(r'sglang:queue_time_seconds_sum\{[^}]*tp_rank="0"[^}]*\} ([0-9.e+]+)', txt); n = re.search(r'sglang:queue_time_seconds_count\{[^}]*tp_rank="0"[^}]*\} ([0-9.e+]+)', txt)
    return b, float(s.group(1)) if s else 0, float(n.group(1)) if n else 0
a, z = q(f"{base}/pf_metrics_start.txt"), q(f"{base}/pf_metrics_end.txt")
if a and z and z[2] > a[2]:
    dn = z[2] - a[2]; cdf = sorted((le, z[0].get(le, 0) - a[0].get(le, 0)) for le in z[0])
    qp = lambda p: next((le for le, c in cdf if c >= p * dn), None)
    print(f"  prefill queue wait (incl. warm-up): n {dn:.0f}, mean {(z[1] - a[1]) / dn:.2f} s, p50 <= {qp(.5)} s, p90 <= {qp(.9)} s, p99 <= {qp(.99)} s")
