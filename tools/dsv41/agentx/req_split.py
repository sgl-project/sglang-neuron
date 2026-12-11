"""req_split.py <prefill log> <balancer trace jsonl> [--first-call-only]: per-request ms split of the time from the
balancer's receive to the first streamed chunk (needs DSV41_PF_REQ_TIMES=1 on the prefill).
Inputs: prefill rank-0 lines "DSv41 prefill (cp) req_times: <rid> {json}" (SGLang ReqTimeStats wall seconds + call_w =
the first engine call), "DSv41 prefill (cp) timing: <rid> P .. call <s> .." (the final call), and the balancer trace
(logs/bal_<tag>.trace.jsonl on the decode node: room, recv_ns, p_sent_ms, first_chunk_ms; joined on the bootstrap
room, since the balancer's rid is not SGLang's). Stages (ms):
  bal        balancer receive -> request sent to the prefill (p_sent_ms)
  front      sent -> created (HTTP server parse + chat template) [created_time]
  tokenize   created -> scheduler receive (tokenisation + dispatch) [api_server_dispatch_time when present]
  sched_in   scheduler receive -> bootstrap queue entry
  bootstrap  bootstrap queue entry -> bootstrap done (decode prealloc / TransferInfo round trip, polled per tick)
  wait_q     bootstrap done (or wait-queue entry) -> forward entry (waiting queue, sort, radix / HiCache match, batch)
  prep       forward entry -> first engine call (run_batch -> extend -> _prep)
  calls      first engine call -> final call end (incl. the final call itself)
  post       final call end -> first chunk at the balancer (push + decode admit + first step + stream)
Prints p50 / p90 per stage over the joined requests (and the same for requests with only one engine call)."""
import json, re, sys

pf, bal = sys.argv[1], sys.argv[2]
rt, fin = {}, {}
for l in open(pf, errors="replace"):
    if "TP0 EP0" not in l:
        continue
    m = re.search(r"DSv41 prefill \(cp\) req_times: (\S+) (\{.*\})\s*$", l)
    if m:
        rt[m.group(1)] = json.loads(m.group(2)); continue
    m = re.search(r"DSv41 prefill \(cp\) timing: (\S+) P (\d+) S (\d+) n (\d+) host_hit \d+ pre [\d.]+ call ([\d.]+) ", l)
    if m:
        fin[m.group(1)] = (int(m.group(2)), float(m.group(5)), l[1:24])
b = {}
for l in open(bal, errors="replace"):
    try:
        x = json.loads(l)
    except ValueError:
        continue
    if x.get("room") is not None:  # the balancer's own rid differs from SGLang's; the bootstrap room is the shared key
        b[int(x["room"])] = x
q = lambda v, p: round(sorted(v)[int(p * (len(v) - 1))], 1) if v else None
rows = []
for rid, r in rt.items():
    x = b.get(int(r["room"])) if r.get("room") is not None else None
    if x is None or rid not in fin:
        continue
    t = r["t"]; recv = x["recv_ns"] / 1e9; sent = recv + (x.get("p_sent_ms") or 0) / 1e3
    first_chunk = recv + (x.get("first_chunk_ms") or 0) / 1e3
    # the final call's end: its start is not logged on its own line; with one call it is call_w; otherwise use the
    # request done = first_chunk - post is unknown, so the multi-call rows report calls + post together
    P, call_s, _ = fin[rid]
    one = r.get("prefix", 0) + 16384 >= P  # one engine call (the final) when the rest fits one chunk
    st = {"bal": (sent - recv) * 1e3}
    if "created_time" in t:
        st["front"] = (t["created_time"] - sent) * 1e3
        st["tokenize"] = (t.get("scheduler_recv_time", t["created_time"]) - t["created_time"]) * 1e3
    if "scheduler_recv_time" in t and "prefill_bootstrap_queue_entry_time" in t:
        st["sched_in"] = (t["prefill_bootstrap_queue_entry_time"] - t["scheduler_recv_time"]) * 1e3
    if "prefill_bootstrap_queue_entry_time" in t and "bootstrap_done_time" in t:
        st["bootstrap"] = (t["bootstrap_done_time"] - t["prefill_bootstrap_queue_entry_time"]) * 1e3
    w0 = t.get("bootstrap_done_time") or t.get("wait_queue_entry_time")
    fe = t.get("forward_entry_time") or t.get("last_forward_entry_time")
    if w0 and fe:
        st["wait_q"] = (fe - w0) * 1e3
    if fe:
        st["prep"] = (r["call_w"] - fe) * 1e3
    if one:
        st["calls"] = call_s * 1e3
        st["post"] = (first_chunk - (r["call_w"] + call_s)) * 1e3
    else:
        st["calls+post"] = (first_chunk - r["call_w"]) * 1e3
    st["total"] = (first_chunk - recv) * 1e3
    rows.append((one, st))
print(f"req_split: {len(rt)} req_times lines, {len(fin)} finals, {len(b)} balancer rows, joined {len(rows)} ({sum(o for o, _ in rows)} single-call)")
for name, sel in (("all", lambda o: True), ("single-call", lambda o: o)):
    v = [s for o, s in rows if sel(o)]
    keys = [k for k in ("bal", "front", "tokenize", "sched_in", "bootstrap", "wait_q", "prep", "calls", "post", "calls+post", "total") if any(k in s for s in v)]
    print(f"  {name:11s} n {len(v):5d}: " + " | ".join(f"{k} {q([s[k] for s in v if k in s], .5)} / {q([s[k] for s in v if k in s], .9)}" for k in keys))
