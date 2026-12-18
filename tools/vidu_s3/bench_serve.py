# SPDX-License-Identifier: Apache-2.0
"""Benchmark a running ``sglang serve`` Vidu S3 server over HTTP: warmup requests, then timed ones.

Each request is the cookbook's: ``POST /v1/videos``, poll ``GET /v1/videos/{id}`` until it completes, then download
``/content``. A request's latency runs from the POST to the last byte of the MP4, as the cookbook's "warm HTTP
latency, including MP4 download". Each request's prompt differs (``vary_prompt``; ``--same-prompt`` repeats the file's),
so every timed request pays the text encoder as served traffic does. The media paths are paths on the server's host.
Standard library only, so the same script runs against the Neuron server and SGLang's GPU server:

    python tools/vidu_s3/bench_serve.py --video source.mp4 --reference subject.webp --reference background.png \
        --prompt-file prompt.txt --num-frames 720 --warmup 1 --runs 5 --out-dir out/editing
    python tools/vidu_s3/bench_serve.py --image portrait.png --audio speech.wav --prompt-file prompt.json \
        --num-frames 241 --warmup 1 --runs 5 --out-dir out/avatar
"""

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _call(url, data=None, timeout=60):
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def vary_prompt(prompt: str, index: int) -> str:
    """Request ``index``'s prompt: the file's with a sentence of its own (and 0-3 more, so its token count moves too)
    after each caption, as served requests never repeat one; the same index gives the same text on every server. An
    Avatar prompt file is a JSON list of timed captions, each varied."""
    suffix = f" Take {index + 1}." + " The framing stays steady." * (index % 4)
    try:
        captions = json.loads(prompt)
    except ValueError:
        return prompt.rstrip() + suffix
    def vary(caption):
        if isinstance(caption, dict) and isinstance(caption.get("prompt"), str):
            return {**caption, "prompt": caption["prompt"].rstrip() + suffix}
        if isinstance(caption, list) and caption and isinstance(caption[-1], str):  # [start, end, text]
            return [*caption[:-1], caption[-1].rstrip() + suffix]
        raise ValueError(f"unrecognized Avatar caption {caption!r}")

    if not isinstance(captions, list):
        raise ValueError("a JSON prompt file must hold a list of timed captions")
    return json.dumps([vary(c) for c in captions], ensure_ascii=False)


def run_one(base, body, out_path, poll_s, timeout_s):
    t0 = time.perf_counter()
    job = json.loads(_call(f"{base}/v1/videos", json.dumps(body).encode()))
    video_id = job["id"]
    deadline = t0 + timeout_s
    while job.get("status") not in ("completed", "failed", "cancelled"):
        if time.perf_counter() > deadline:
            raise TimeoutError(f"{video_id} not done after {timeout_s} s")
        time.sleep(poll_s)
        job = json.loads(_call(f"{base}/v1/videos/{video_id}"))
    if job["status"] != "completed":
        raise RuntimeError(f"{video_id} {job['status']}: {job.get('error')}")
    content = _call(f"{base}/v1/videos/{video_id}/content", timeout=600)
    latency = time.perf_counter() - t0
    out_path.write_bytes(content)
    return latency, job.get("inference_time_s"), len(content)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p.add_argument("--video", help="Editing: the source video")
    p.add_argument("--reference", action="append", default=[], help="Editing: a reference image, in prompt order")
    p.add_argument("--image", help="Avatar: the portrait")
    p.add_argument("--audio", help="Avatar: the driving audio")
    p.add_argument("--prompt-file", required=True)
    p.add_argument("--num-frames", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--gap", type=float, default=0.0, help="idle seconds before each timed request (0 = back to back)")
    p.add_argument("--same-prompt", action="store_true",
                   help="send the file's prompt unchanged every time (a repeated prompt hits the server's text-encoder "
                        "cache, which served traffic never does; by default each request's prompt differs)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--poll", type=float, default=0.1, help="seconds between status polls")
    p.add_argument("--timeout", type=float, default=7200, help="seconds per request (the warmup compiles)")
    args = p.parse_args()

    body = {"prompt": Path(args.prompt_file).read_text(), "seed": args.seed}
    if args.video:
        body["video_path"] = str(Path(args.video).resolve())
        if args.reference:
            body["reference_images"] = [str(Path(r).resolve()) for r in args.reference]
    elif args.image and args.audio:
        body["input_reference"] = str(Path(args.image).resolve())
        body["audio_path"] = str(Path(args.audio).resolve())
    else:
        p.error("pass --video (Editing) or --image and --audio (Avatar)")
    for key in ("num_frames", "width", "height"):
        if getattr(args, key) is not None:
            body[key] = getattr(args, key)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = args.base_url.rstrip("/")
    timed = []
    for i in range(args.warmup + args.runs):
        warm = i < args.warmup
        name = f"warmup{i}" if warm else f"run{i - args.warmup}"
        if not warm and args.gap:
            time.sleep(args.gap)
        request = body if args.same_prompt else {**body, "prompt": vary_prompt(body["prompt"], i)}
        latency, server_s, size = run_one(base, request, out_dir / f"{name}.mp4", args.poll, args.timeout)
        server = f"{server_s:.2f} s" if server_s is not None else "n/a"
        print(f"{name}: {latency:.2f} s (server inference {server}, {size / 1e6:.1f} MB)", flush=True)
        if not warm:
            timed.append((latency, server_s))

    lat = [t for t, _ in timed]
    summary = {"runs": len(lat), "mean_s": statistics.mean(lat), "median_s": statistics.median(lat),
               "min_s": min(lat), "max_s": max(lat), "stdev_s": statistics.stdev(lat) if len(lat) > 1 else 0.0,
               "gap_s": args.gap, "latencies_s": [round(t, 3) for t in lat],
               "server_inference_s": [None if s is None else round(s, 3) for _, s in timed], "request": body}
    print(f"mean {summary['mean_s']:.2f} s, median {summary['median_s']:.2f} s, "
          f"min {summary['min_s']:.2f} s, max {summary['max_s']:.2f} s, stdev {summary['stdev_s']:.2f} s")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
