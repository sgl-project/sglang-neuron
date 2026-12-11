"""pd_soak.py: AgentX-like multi-turn soak of the 1P1D front end (greedy, real traffic shapes).

    python pd_soak.py [--url http://127.0.0.1:8000] [--conc 16] [--minutes 70] [--corpus tests/agx_corpus.txt]

Each of --conc lanes runs sessions back to back: a cold first turn of 50K-200K tokens (random slices of an AgentX-like
coding corpus), then 2-6 follow-up turns (the previous messages + the answer + 300-6000 new tokens). Request mix:
max_tokens from {1, 8, 64, 256, 1024} (1-token answers included), streaming / non-streaming, ~5% aborted mid-stream
by the client (connection closed after a few chunks), ~5% re-sent at once (a retried turn), ~3% tiny prompts.
Every response is checked (HTTP 200, a completion of >= 1 token unless aborted). One JSON line a request in --log;
a summary line every minute (SOAK ok/err/abort counts, latency p50/p90 of the time to the first chunk).
"""
import argparse, json, os, random, threading, time
from concurrent.futures import ThreadPoolExecutor

M = "deepseek-ai/DeepSeek-V4.1-Flash"
CPT = 3.6  # corpus characters a token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--minutes", type=float, default=70)
    ap.add_argument("--corpus", default=os.path.join(os.environ.get("DSV41_TESTDATA", ""), "agx_corpus.txt"))
    ap.add_argument("--log", default="pd_soak.jsonl")
    ap.add_argument("--min-tok", type=int, default=50000)
    ap.add_argument("--max-tok", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    # long-session (HiCache eviction) mode: follow-ups of --fu-min..--fu-max new tokens until the context passes a
    # per-session target drawn from --ctx-min..--ctx-max (0: the default 2-6 follow-ups of 300-6000 tokens)
    ap.add_argument("--fu-min", type=int, default=300)
    ap.add_argument("--fu-max", type=int, default=6000)
    ap.add_argument("--ctx-min", type=int, default=0)
    ap.add_argument("--ctx-max", type=int, default=0)
    # identity probes: every --probe-every-th follow-up is sent once more greedy (temperature 0, --probe-tokens) and its
    # messages + answer go to --probe-log (tests/check_probes.py re-sends them on cold caches and compares)
    ap.add_argument("--probe-every", type=int, default=0)
    ap.add_argument("--probe-tokens", type=int, default=16)
    ap.add_argument("--probe-log", default="pd_probes.jsonl")
    a = ap.parse_args()
    corpus = open(a.corpus).read().replace("<｜deepseek_image｜>", "[img]")
    host, port = a.url.split("//")[1].split(":")
    port = int(port)
    lock = threading.Lock()
    logf = open(a.log, "a")
    probef = open(a.probe_log, "a") if a.probe_every else None
    st = {"ok": 0, "err": 0, "abort": 0, "retry": 0, "ttft": [], "errors": []}
    t_end = time.time() + 60 * a.minutes

    def text(rng, ntok):
        n = int(ntok * CPT)
        s = rng.randrange(0, max(1, len(corpus) - n))
        return corpus[s:s + n]

    def post_stream(body, abort_after=None):
        """(status, text, n_chunks, ttft, err) of one chat request (http.client: chunked decoding, and closing the
        connection is the client abort)."""
        import http.client

        t0 = time.time()
        c = http.client.HTTPConnection(host, port, timeout=1800)
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        status = r.status
        if not body.get("stream"):
            raw = r.read()
            c.close()
            try:
                j = json.loads(raw)
            except Exception:  # noqa: BLE001
                j = None
            if status != 200 or j is None or "choices" not in j:
                return status, "", 0, time.time() - t0, raw[:300].decode(errors="replace")
            return status, j["choices"][0]["message"]["content"] or "", j["usage"]["completion_tokens"], \
                time.time() - t0, None
        if status != 200:
            raw = r.read()
            c.close()
            return status, "", 0, time.time() - t0, raw[:300].decode(errors="replace")
        out, n, ttft = "", 0, None
        while True:
            line = r.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            if line == b"data: [DONE]":
                break
            try:
                d = json.loads(line[5:])
            except Exception:  # noqa: BLE001
                continue
            if "error" in d or d.get("object") == "error":
                c.close()
                return status, out, n, ttft, str(d)[:300]
            if d.get("choices"):
                if ttft is None:
                    ttft = time.time() - t0
                out += d["choices"][0]["delta"].get("content") or ""
                n += 1
                if abort_after is not None and n >= abort_after:
                    c.close()
                    return status, out, n, ttft, "ABORTED"
        c.close()
        return status, out, n, ttft if ttft is not None else time.time() - t0, None

    def one(rng, msgs, lane, sess, turn):
        mt = rng.choice([1, 8, 64, 64, 256, 256, 1024])
        stream = rng.random() < 0.7
        abort = 2 + rng.randrange(5) if (stream and mt > 8 and rng.random() < 0.05) else None
        body = {"model": M, "messages": msgs, "max_tokens": mt, "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}
        t0 = time.time()
        try:
            status, out, n, ttft, err = post_stream(body, abort)
        except Exception as e:  # noqa: BLE001
            status, out, n, ttft, err = -1, "", 0, None, repr(e)[:300]
        rec = {"t": round(t0, 1), "lane": lane, "sess": sess, "turn": turn, "P_chars": sum(len(m["content"]) for m in msgs),
               "max_tokens": mt, "stream": stream, "abort": abort, "status": status, "n": n,
               "ttft": None if ttft is None else round(ttft, 2), "s": round(time.time() - t0, 2), "err": err}
        ok = err is None and status == 200 and (n >= 1)
        with lock:
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            if err == "ABORTED":
                st["abort"] += 1
            elif ok:
                st["ok"] += 1
                if ttft is not None:
                    st["ttft"].append(ttft)
            else:
                st["err"] += 1
                st["errors"].append(rec)
                print("SOAK_ERROR", json.dumps(rec)[:400], flush=True)
        return out if ok else None

    def lane(i):
        rng = random.Random(a.seed * 1000 + i)
        sess = 0
        while time.time() < t_end:
            sess += 1
            if rng.random() < 0.03:
                msgs = [{"role": "user", "content": "Say hello in one word."}]
                one(rng, msgs, i, sess, 0)
                continue
            msgs = [{"role": "user", "content": text(rng, rng.randrange(a.min_tok, a.max_tok)) +
                     "\n\nExplain what this code does."}]
            target = rng.randrange(a.ctx_min, a.ctx_max + 1) if a.ctx_max else 0
            nturns = 10 ** 6 if target else 1 + rng.randrange(2, 7)
            for turn in range(nturns):
                if time.time() > t_end or (target and sum(len(m["content"]) for m in msgs) / CPT > target):
                    break
                out = one(rng, msgs, i, sess, turn)
                if a.probe_every and turn > 0 and out is not None:
                    with lock:
                        st["n_fu"] = st.get("n_fu", 0) + 1
                        do = st["n_fu"] % a.probe_every == 0
                    if do:
                        body = {"model": M, "messages": msgs, "max_tokens": a.probe_tokens, "temperature": 0, "stream": False}
                        t0 = time.time()
                        try:
                            status, pout, n, ttft, err = post_stream(body)
                        except Exception as e:  # noqa: BLE001
                            status, pout, n, ttft, err = -1, "", 0, None, repr(e)[:300]
                        with lock:
                            probef.write(json.dumps({"t": round(t0, 1), "lane": i, "sess": sess, "turn": turn,
                                                     "P_chars": sum(len(m["content"]) for m in msgs), "status": status,
                                                     "err": err, "out": pout, "msgs": msgs}) + "\n")
                            probef.flush()
                if out is not None and rng.random() < 0.05:
                    with lock:
                        st["retry"] += 1
                    one(rng, msgs, i, sess, turn)  # the same turn again
                msgs = msgs + [{"role": "assistant", "content": out or "OK."},
                               {"role": "user", "content": text(rng, rng.randrange(a.fu_min, a.fu_max)) + "\n\nNow continue."}]

    def report():
        while time.time() < t_end + 600:
            time.sleep(60)
            with lock:
                tt = sorted(st["ttft"])
                p = lambda q: round(tt[min(len(tt) - 1, int(q * len(tt)))], 2) if tt else None  # noqa: E731
                print(f"SOAK {time.strftime('%H:%M:%S')} ok {st['ok']} err {st['err']} abort {st['abort']} "
                      f"retried {st['retry']} ttft p50 {p(0.5)} p90 {p(0.9)} max {tt[-1] if tt else None}", flush=True)

    threading.Thread(target=report, daemon=True).start()
    with ThreadPoolExecutor(a.conc) as ex:
        list(ex.map(lane, range(a.conc)))
    tt = sorted(st["ttft"])
    print(f"SOAK_DONE ok {st['ok']} err {st['err']} abort {st['abort']} retried {st['retry']} "
          f"ttft p50 {tt[len(tt) // 2] if tt else None}", flush=True)


if __name__ == "__main__":
    main()
