# SPDX-License-Identifier: Apache-2.0
"""The Vidu S3 meshes the plugin runs, checked in place of SGLang's 1, 2 or 4 GPUs."""

from __future__ import annotations

#: TP sizes: the DiTs' 32 heads and T5Gemma's 8 KV heads split evenly.
TP_SIZES = (1, 2, 4, 8)
HEADS = 32


def validate(server_args, upstream_validate) -> None:
    """``--tp-size T`` and ``--num-gpus T x U``; Pro's backbone splits its heads over all ``T x U`` ranks.

    TP shards the DiTs (and folds T5Gemma, whose 8 KV heads bound it); the rest of the world is SGLang's Ulysses group,
    which splits each TP rank's heads. ``upstream_validate`` (SGLang's check, fba287ba) then runs on a 4-GPU view.
    """
    variant, num_gpus = server_args.model_variant, server_args.num_gpus
    tp = server_args.tp_size or 1
    pro = variant.endswith("-pro")
    if pro and HEADS % num_gpus:
        raise ValueError(f"Vidu S3 Pro splits the backbone's {HEADS} heads over every rank; got --num-gpus {num_gpus}")
    ulysses = num_gpus // tp
    if tp not in TP_SIZES or num_gpus % tp or (HEADS // tp) % ulysses:
        raise ValueError(f"Vidu S3 runs --tp-size T in {TP_SIZES} and --num-gpus T x U, U splitting the "
                         f"{HEADS // max(tp, 1)} heads per TP rank; got --num-gpus {num_gpus} --tp-size {tp}")
    tp_size = server_args.tp_size
    server_args.num_gpus = min(num_gpus, 4)
    if pro:
        server_args.tp_size = server_args.num_gpus
    try:
        upstream_validate(server_args)
    finally:
        server_args.num_gpus, server_args.tp_size = num_gpus, tp_size
