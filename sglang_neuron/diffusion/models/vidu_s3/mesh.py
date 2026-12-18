# SPDX-License-Identifier: Apache-2.0
"""The Vidu S3 meshes the plugin runs, checked in place of SGLang's 1, 2 or 4 GPUs."""

from __future__ import annotations

#: TP sizes: the DiTs' 32 heads and T5Gemma's 8 KV heads split evenly.
TP_SIZES = (1, 2, 4, 8)
HEADS = 32
KV_HEADS = 8


def validate(server_args, upstream_validate) -> None:
    """``--tp-size T`` and ``--num-gpus T x U``; Pro's backbone splits its heads over all ``T x U`` ranks.

    TP shards the DiTs (and folds T5Gemma, whose 8 KV heads bound it); the rest of the world is SGLang's Ulysses group,
    which splits each TP rank's heads. ``upstream_validate`` (SGLang's check, fba287ba) then runs on a 4-GPU view.
    """
    import os

    from sglang_neuron.diffusion.models.vidu_s3 import stage_split

    num_gpus = server_args.num_gpus
    if (stage_split.ENV not in os.environ and server_args.model_variant.endswith("-pro") and HEADS % num_gpus
            and num_gpus % 2 == 0 and HEADS % (num_gpus // 2) == 0):
        # Pro's backbone cannot split its heads over the whole world but can over each half: the two-stage pipeline
        # is the only mesh that serves it there, so it is the default (the workers, started after this check,
        # inherit the switch; VIDU_RT_STAGES=0 refuses the launch instead)
        os.environ[stage_split.ENV] = "1"
    if not stage_split.enabled():
        return _validate(server_args, upstream_validate)
    # Each half of the world builds the mesh (stage_split): check one half's, at its SP degree.
    num_gpus, sp, ulysses = server_args.num_gpus, server_args.sp_degree, server_args.ulysses_degree
    if num_gpus % 2 or not server_args.model_variant.endswith("-pro"):
        raise ValueError(f"{stage_split.ENV}=1 splits Avatar Pro over the world's halves; got --num-gpus {num_gpus} "
                         f"--model-variant {server_args.model_variant}")
    server_args.num_gpus = num_gpus // 2
    server_args.sp_degree = server_args.ulysses_degree = server_args.num_gpus // (server_args.tp_size or 1)
    try:
        _validate(server_args, upstream_validate)
    finally:
        server_args.num_gpus, server_args.sp_degree, server_args.ulysses_degree = num_gpus, sp, ulysses


def _validate(server_args, upstream_validate) -> None:
    variant, num_gpus = server_args.model_variant, server_args.num_gpus
    tp = server_args.tp_size or 1
    pro = variant.endswith("-pro")
    if (getattr(server_args, "dp_size", 1) or 1) > 1:
        # The look-ahead upscale and the sharded VAE gather over the whole world, not one replica.
        raise ValueError(f"Vidu S3 runs one replica (--dp-size 1); got --dp-size {server_args.dp_size}")
    if pro and (num_gpus < 2 or HEADS % num_gpus):
        # One rank leaves pro_bf16 no head partition to load into.
        raise ValueError(f"Vidu S3 Pro splits the backbone's {HEADS} heads over 2+ ranks; got --num-gpus {num_gpus}")
    if tp == 1 and KV_HEADS % num_gpus:
        # Without TP, T5Gemma folds over the whole replica, so its 8 KV heads must split over every rank.
        raise ValueError(f"Vidu S3 at --tp-size 1 folds T5Gemma's {KV_HEADS} KV heads over all ranks; "
                         f"got --num-gpus {num_gpus}")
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
