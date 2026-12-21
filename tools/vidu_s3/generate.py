# SPDX-License-Identifier: Apache-2.0
"""Generate one Vidu S3 Editing or Avatar video with ``DiffGenerator`` (the Neuron pipeline, or SGLang's own).

``sglang generate`` resolves the model's configs before it loads the plugins, so it would take SGLang's
Vidu S3 config rather than the Neuron one; this script loads the plugins first. Every argument after the
known ones is passed to ``DiffGenerator.from_pretrained`` as ``--key value`` server arguments.

    python tools/vidu_s3/generate.py --model-path /models/Vidu-S3 --variant editing-mini \
        --num-gpus 4 --tp-size 4 --video source.mp4 --reference a.png --reference b.png \
        --prompt-file prompt.txt --width 512 --height 288 --num-frames 25 --output out.mp4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--variant", required=True, choices=("editing-mini", "avatar-mini", "editing-pro", "avatar-pro"))
    p.add_argument("--num-gpus", type=int, default=4)
    p.add_argument("--tp-size", type=int, default=None)
    p.add_argument("--ulysses-degree", type=int, default=None, help="sequence-parallel ranks per TP rank")
    p.add_argument("--video", help="Editing: the source video")
    p.add_argument("--image", help="Avatar: the portrait")
    p.add_argument("--audio", help="Avatar: the driving audio")
    p.add_argument("--reference", action="append", default=[], help="a reference image (repeatable)")
    p.add_argument("--prompt", default=None)
    p.add_argument("--prompt-file", default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--num-frames", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeat", type=int, default=1, help="requests to run (the first one compiles)")
    p.add_argument("--output", required=True)
    p.add_argument("--master-port", type=int, default=None, help="torch.distributed port (two servers on one host)")
    p.add_argument("--bf16", action="store_true", help="dequantize the INT8 DiTs to BF16 at load")
    return p.parse_args()


def main() -> None:
    args = _parse()
    from sglang.multimodal_gen import DiffGenerator
    from sglang.multimodal_gen.runtime.platforms.plugins import load_plugins

    load_plugins()
    # The plugin loader logs a failing plugin and goes on; import the pipeline here so its patches' errors stop the run.
    import sglang_neuron.diffusion.models.vidu_s3.pipeline  # noqa: F401
    server_kwargs = dict(model_path=args.model_path, model_variant=args.variant, num_gpus=args.num_gpus)
    if args.tp_size:
        server_kwargs["tp_size"] = args.tp_size
    if args.ulysses_degree:
        server_kwargs.update(sp_degree=args.ulysses_degree, ulysses_degree=args.ulysses_degree)
    if args.master_port:
        server_kwargs["master_port"] = args.master_port
    if args.bf16:
        server_kwargs["component_precisions"] = {"transformer": "bf16", "transformer_2": "bf16"}
    generator = DiffGenerator.from_pretrained(**server_kwargs)
    prompt = Path(args.prompt_file).read_text() if args.prompt_file else args.prompt
    sampling = dict(prompt=prompt, seed=args.seed, reference_images=list(args.reference), save_output=True)
    if args.video:
        sampling["video_path"] = args.video
    if args.image:
        sampling["image_path"] = args.image
    if args.audio:
        sampling["audio_path"] = args.audio
    for key in ("width", "height", "num_frames"):
        if getattr(args, key) is not None:
            sampling[key] = getattr(args, key)
    out = Path(args.output)
    timings = []
    try:
        for i in range(args.repeat):
            path = out if i == args.repeat - 1 else out.with_name(f"{out.stem}.run{i}{out.suffix}")
            path.unlink(missing_ok=True)
            t0 = time.perf_counter()
            result = generator.generate(sampling_params_kwargs={**sampling, "output_path": str(path.parent),
                                                                "output_file_name": path.name})
            timings.append(time.perf_counter() - t0)
            # DiffGenerator logs a failed request and returns no result rather than raising.
            if not result or not path.is_file():
                raise SystemExit(f"request {i} failed after {timings[-1]:.1f} s: no {path}; see the errors above")
            print(json.dumps({"request": i, "seconds": round(timings[-1], 3), "output": str(path)}), flush=True)
    finally:
        generator.shutdown()


if __name__ == "__main__":  # SGLang starts the workers as subprocesses
    main()
