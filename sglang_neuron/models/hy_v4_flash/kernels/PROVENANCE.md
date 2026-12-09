# Hy4-Flash kernels

| file | from | change |
| --- | --- | --- |
| `moe_half.py` | the decode MoE half of MiMo-V2 (sgl-project/sglang-neuron#8, `models/mimo_v2/kernels/moe_half.py`), itself derived from Hy3's decode MoE block kernel | Hy4-Flash's LatentMoE (the experts in the 1536-wide latent between pre_expert_proj and post_expert_proj), the iHC mix in front, the shared expert, the experts split between the two programs of a logical NeuronCore |
| `bwmm_shard_on_I_fp8w.py` | nkilib 2.33 `nkilib/core/moe/moe_cte/bwmm_shard_on_I.py` (md5 3788ce5254164330a3f6b29497cab4d1), via Hy3 (sgl-project/sglang-neuron#7, `models/hy_v3/kernels/bwmm_shard_on_I_fp8w.py`) | `UPCAST_FP8_WEIGHTS = False` gates the two per-channel FP8 weight upcasts (gate / up and down): the FP8 tiles go to the matmul; absolute nkilib imports |
| `moe_cte_fp8w.py` | Hy3's `models/hy_v3/kernels/moe_cte_fp8w.py` (sgl-project/sglang-neuron#7) | the SwiGLU clamp limits passed through |

`attn_swa.py`, `common.py` and `hc_prefill.py` are this model's own.
