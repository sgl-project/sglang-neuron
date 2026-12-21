# SPDX-License-Identifier: Apache-2.0
"""Stream an Avatar session to a Vidu S3 server's realtime WebSocket and time each chunk's frames.

Sends the portrait and prompt, then the WAV (24 kHz mono int16) in 0.5 s PCM chunks, all at once or ``--paced`` at the
audio's own rate, then ``end``; prints the first chunk's latency, the steady time per chunk (from the third chunk on)
and, paced, how far each chunk's frames trail its audio; ``--md5`` also prints the md5 of all frame bytes, in order,
and ``--save PATH`` writes them there (RGB24, frame after frame).

    python tools/vidu_s3/realtime_client.py portrait.png audio.wav prompt.json [--paced] [--md5] [--save out.rgb] \
        [--port 30000]
"""

import asyncio
import hashlib
import json
import sys
import time
import wave

import msgspec
import websockets

CHUNK = 24000  # bytes: 0.5 s of int16 mono at 24 kHz


def _args():
    argv = list(sys.argv[1:])
    values = {}
    for flag in ("--port", "--save"):
        if flag in argv:
            i = argv.index(flag)
            values[flag] = argv[i + 1]
            del argv[i:i + 2]
    rest = [a for a in argv if not a.startswith("--")]
    image, wav, prompt_file = rest[:3]
    return (image, wav, prompt_file, "--paced" in argv, "--md5" in argv, int(values.get("--port", 30000)),
            values.get("--save"))


async def main():
    image, wav, prompt_file, paced, md5, port, save = _args()
    digest = hashlib.md5()
    out = open(save, "wb") if save else None
    with wave.open(wav) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (24000, 1, 2):
            raise SystemExit("the WAV must be 24 kHz mono int16")
        pcm = w.readframes(w.getnframes())
    caption = json.load(open(prompt_file))
    caption = caption.get("prompt", caption) if isinstance(caption, dict) else caption
    if not isinstance(caption, str):
        caption = json.dumps(caption)
    async with websockets.connect(f"ws://127.0.0.1:{port}/v1/realtime_video/generate", max_size=None,
                                  ping_interval=None) as ws:
        t0 = time.perf_counter()
        await ws.send(msgspec.msgpack.encode({"type": "init", "prompt": caption, "first_frame": open(image, "rb").read(),
                                              "seed": 42, "realtime_output_format": "raw"}))
        sent = []

        async def sender():
            for k, i in enumerate(range(0, len(pcm), CHUNK)):
                if paced:
                    await asyncio.sleep(max(0.0, t0 + 0.5 * (k + 1) - time.perf_counter()))
                await ws.send(msgspec.msgpack.encode({"type": "event", "kind": "audio",
                                                      "payload": {"pcm": pcm[i:i + CHUNK]}}))
                sent.append(time.perf_counter() - t0)
            await ws.send(msgspec.msgpack.encode({"type": "event", "kind": "end"}))

        task = asyncio.create_task(sender())
        arrivals, frames = {}, 0
        n_chunks = -(-len(pcm) // CHUNK)
        while len(arrivals) < n_chunks:
            header = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), 1200))
            kind = header.get("type")
            if kind == "error":
                raise SystemExit(f"error: {header}")
            if kind == "frame_batch_header":
                data = await ws.recv()  # the frames
                if md5:
                    digest.update(data)
                if out is not None:
                    out.write(data)
            elif kind != "frame_batch":
                continue
            elif md5 or out is not None:  # frames inline in the message
                for value in header.get("frames") or ():
                    if isinstance(value, (bytes, bytearray, memoryview)):
                        digest.update(value)
                        if out is not None:
                            out.write(value)
            frames += int(header.get("num_frames", 0) or 0)
            if header.get("is_final_frame_batch", True):
                arrivals[int(header["chunk_index"])] = time.perf_counter() - t0
        await task
    if out is not None:
        out.close()
    ts = [arrivals[k] for k in sorted(arrivals)]
    print(f"first chunk {ts[0]:.3f} s, last {ts[-1]:.3f} s, {len(ts)} chunks, {frames} frames")
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    if gaps:
        steady = gaps[2:] or gaps
        print(f"steady {1e3 * sum(steady) / len(steady):.1f} ms/chunk = {len(steady) / sum(steady):.2f} chunks/s")
    if md5:
        print(f"frames md5 {digest.hexdigest()}")
    if paced:
        lag = [arrivals[k] - sent[k] for k in sorted(arrivals) if k < len(sent)]
        print("frames behind audio (s): " + " ".join(f"{x:.2f}" for x in lag))


if __name__ == "__main__":
    asyncio.run(main())
