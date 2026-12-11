"""agx_ix.py <results dir> [<results dir> ...]: InferenceX-format metrics of AgentX points from the aggregated result
JSON under each results_<run> directory (agx_run.sh's $RUNS/results_<name>): TTFT mean / p50 / p90 / p95, full_response_intvty p50 / p90 (tok/s/user), TPOT p50 / p90,
e2el p50 / p90, throughput output tok/s and per_gpu total_tput_tps / output_tput_tps, and the image label."""
import glob, json, sys
for run in sys.argv[1:]:
    f = [p for p in glob.glob(f"{run}/*/*.json") if "/results/" not in p]
    if not f:
        print(run, "no aggregated JSON"); continue
    j = json.load(open(f[0])); L = j["request_metrics"]["latency"]; T = j["request_metrics"]["throughput"]
    g = lambda d, k, s: d.get(k, {}).get(s)
    print(f"{run}: TTFT mean / p50 / p90 / p95 {g(L,'ttft','mean'):.3f} / {g(L,'ttft','p50'):.3f} / {g(L,'ttft','p90'):.3f} / {g(L,'ttft','p95'):.3f} s; "
          f"intvty (full_response) p50 / p90 {g(L,'full_response_intvty','p50'):.2f} / {g(L,'full_response_intvty','p90'):.2f} tok/s/user; "
          f"TPOT p50 / p90 {1e3*g(L,'tpot','p50'):.1f} / {1e3*g(L,'tpot','p90'):.1f} ms; e2el p50 / p90 {g(L,'e2el','p50'):.2f} / {g(L,'e2el','p90'):.2f} s; "
          f"output {T['output']['tokens_per_second']:.1f} tok/s; per GPU total {T['per_gpu']['total_tput_tps']:.0f} / output {T['per_gpu']['output_tput_tps']:.2f} tok/s")
    print(f"  image: {j.get('image', '')[:150]}")
