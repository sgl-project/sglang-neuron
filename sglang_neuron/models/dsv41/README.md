# DeepSeek-V4.1-Flash on Trn2 (prefill / decode disaggregated)

Four top-level Python packages; put THIS directory on `PYTHONPATH` (`tools/dsv41/pd/node_env.sh` does). They are not
`sglang_neuron.models.dsv41.*` modules: they import each other by their own names, and the catalog entry
`DeepseekV41ForCausalLM` (`../catalog.py`) names the model package `dsv41serve`.

| package | role |
|---|---|
| `dsv41gk/` | decode giga kernel: `runtime_core.DSv41GKCore` (one per rank; 64 ranks, 16 slots), kernels `dsv41_gk` (target, 40 layers), `dspark` (drafter), `kv_convert` (pushed FP8 records -> bf16 caches), `step_kernel` (single-call step, opt-in), weight stores `store_*.py` |
| `dsv41cp/` | prefill engine on the TP4 x CP16 layout: `engine.PrefillEngineCP`, `enc2` (encoder), `tail` (decoder tail), `batch` (batched finals), `kv8` (FP8 KV records), `winhead`, `hicache`; `_gk/` = the two `dsv41gk` host modules the prefill needs, vendored so a prefill node needs no decode code |
| `dsv41pf/` | the prefill's layers, NKI kernels (`kernels/`), weights, distributed setup and program runner |
| `dsv41serve/` | SGLang-neuron model package: `model` (host, both roles), `worker` (decode: DSPARK worker over the GK), `prefill_host_cp` (prefill role), `handoff` / `xfer_p3` / `xfer_device` / `stage` (the device push), `sched_aging`, `launch` (launch rules), `pf_timers` |

Release: prefill `cp_split11`, decode `cand_1208`. The release configuration is the code default; deployment, the
switch table, tests and expected numbers are in `tools/dsv41/README.md`, the history in
`tools/dsv41/OPTIMIZATION_LOG.md`.

Each package has a `paths.py`: every node location (checkpoint, stores, the checkpoint's `inference/` code) comes from
the environment (`MODEL_DIR`, `DSV41_STORE`, `DSV41_HF_INFERENCE`, `DSV41_REF`; `tools/dsv41/pd/pd.env`), none is built in.

External to this repository: the public nki-library at a pinned commit with this branch's one-file patch (both
roles; `dsv41gk/nk.py` lists what the decode uses), and the checkpoint's `inference/` reference code
(`tools/dsv41/README.md`, Prerequisites).
