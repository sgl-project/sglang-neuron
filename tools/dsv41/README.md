# DeepSeek-V4.1-Flash on Trn2: 1 prefill + 1 decode node (SGLang-neuron PD)

DeepSeek-V4.1-Flash served by SGLang-neuron on two trn2.48xlarge, prefill / decode disaggregated: one prefill node and
one decode node, 64 ranks each (16 chips x 4 logical cores, LNC2), 1M-token context, KV hand-off over NIXL LIBFABRIC /
EFA. This directory holds the tools; the model code is under `sglang_neuron/models/dsv41`:

| package | what | release |
|---|---|---|
| `dsv41gk` | decode giga kernel (GK): 16 slots, 8 verify rows a slot, DSPARK drafter in the engine, device Engram, FP8 attention weights, on-device conversion of pushed FP8 KV records | `cand_1208` |
| `dsv41cp` | prefill engine on the TP4 x CP16 layout (its stores are SGLang's pool pages): ENC2 encoder, split decoder tail, batched finals, FP8 KV records | `cp_split11` |
| `dsv41pf` | the prefill's layer code, NKI kernels, weights and program runner (`dsv41cp` builds on it) | `cp_split11` |
| `dsv41serve` | SGLang-neuron model package: decode worker, prefill host, P3 device push (`xfer_p3`), slot quarantine, scheduling | as served with the above |

The four are top-level Python packages (they import each other as `dsv41cp`, `dsv41gk`, ...): the launch scripts put
`sglang_neuron/models/dsv41` on `PYTHONPATH`, and the catalog entry `DeepseekV41ForCausalLM`
(`sglang_neuron/models/catalog.py`) names `dsv41serve`.

What was kept, dropped and measured: [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md).

## Layout of this directory

| path | content |
|---|---|
| `pd/` | start / stop the pair: `fresh_pd.sh` (driver), `serve_pd.sh` / `start_node.sh` / `stop_pd_node.sh` (on a node), `pd_remote.sh` (ssh or SSM runner), stall watcher and hang capture, `build_stores.sh`, `build_token_map.sh`, `pd.env.example` |
| `tests_cp/` | prefill engine gates on one node (64 ranks): `gate_devbox.sh`, `run_devbox.sh`, the tests |
| `tests/` | CPU unit tests of the hand-off plans and host glue; PD request generators and checks (`pd_requests.py`, `check_probes.py`, `pd_soak.py`, `push_oracle.py`), the FP8 record codec reference (`kvfp8_ref.py`) |
| `evals/` | GSM8K / MMLU-Pro / AIME through the PD front end (`evals_pd.sh`) and the comparison tools |
| `agentx/` | AgentX point at c16 (`agx_run.sh`), the InferenceX-format report (`agx_ix.py`), TTFT split (`req_split.py`) |
| `verify/` | install a clean checkout into a fresh directory, file manifest, host checks, the release-defaults check, `PD_RETEST.md` (deploying and re-testing a clean checkout on the pair) |
| `ref/` | `kernel.py`: pure-torch drop-in for the checkpoint's `inference/kernel.py` (the engines' host reference code imports it); `ref_pf.py`: the CPU reference of the prefill hand-off that makes the gate prompts' reference outputs |

## Prerequisites (not in this repository)

Nothing weight-derived is in the repository or may be copied off a node: stores, Engram tables, the token map,
reference activations and compile caches are built on each node.

- Two trn2.48xlarge in one placement with EFA between them (16 EFA interfaces each; `tools/hy4/pd/MANUAL.md` describes
  the instance and EFA setup, which is the same), instance store mounted at the same path on both nodes. Host `vm.max_map_count` well above
  65530 on the prefill node (glibc mmap thresholds), root for the C-state switch in `serve_pd.sh`.
- A Neuron SDK venv and an environment script that puts it on `PATH` and sets `SGLANG_PLATFORM=neuron`
  (`NEURON_ENV`). Two SDKs are supported by the same checkout:
  - SDK 2.33: torch-neuronx 2.14.0, NKI 0.7 (the release was built and measured on it);
  - SDK 2.34: torch-neuronx 2.14.3.1, neuronx-cc 2.29, NKI 0.8, runtime 2.36. The platform's executor-cache /
    direct-submit / output-buffer patches pin the torch-neuronx functions they wrap; the first commit of this branch
    lists the hashes of both builds (`sglang_neuron/backend/*`, `release/neuron_sdk.toml`).
  On either SDK the venv needs, beyond the SDK's own packages: `torch==2.14.0` in the CUDA 13 build (`2.14.0+cu130`)
  with its `nvidia-*` / `cuda-*` wheels - the NIXL hand-off hook is selected from `torch.version.cuda`, which is
  `None` on the SDK image's `+cpu` torch, and the prefill server then fails at start; `triton==3.8.0` (SGLang imports
  it at module level); `py-spy` (optional: the hang-capture scripts). No second nkilib is needed on SDK 2.34: both
  roles take the kernel library from `NKILIB_SRC` (next item), not from the SDK's bundled copy.
- SGLang at the revision the platform patches are pinned to (`sglang_neuron/sglang_patches/upstream_pins.json`; the
  release ran `43881a719e`), as `SGLANG_SRC`; the NIXL python overlay (`tools/build_nixl.sh`), as `NIXL_OVERLAY`;
  `deepseek-recipe` installed into `<role root>/env/recipe_pkg` (`pip install --no-deps --target ... deepseek-recipe`).
- The one kernel library the engines import and this repository does not carry: the public NKI kernel library
  (github.com/aws-neuron/nki-library, Apache-2.0) at a pinned commit, with this branch's patch to one of its files.
  `third_party/fetch_nkilib.sh <dir>` clones it, applies `third_party/nkilib_dsv41.patch`, verifies the patched
  file's checksum and prints `NKILIB_OK <dir>/src/nkilib_src ...`; that directory is `NKILIB_SRC` in `pd.env`, for
  both roles (it goes on `PYTHONPATH` ahead of the nkilib an SDK bundles, so both roles and every SDK use the same
  library). It is installed, not copied into this repository. What is used from it: `dsv41gk/nk.py` lists every
  decode name; the prefill uses `nkilib.core.moe.moe_cte` (shard-on-I blockwise helpers) and three utilities.
  See "Port onto the public nki-library".
- Node-local data, each named by a variable of `pd.env` (the engines have no built-in paths: every location is read
  from the environment through each package's `paths.py`, and an unset variable raises an error that names it):
  - `MODEL_DIR`: the checkpoint (the engines also accept `DSV41_MODEL`; the scripts export both);
  - `DSV41_HF_INFERENCE`: the checkpoint repository's `inference/` directory (its `config.json`, `model.py`,
    `engram.py`); the chat template `hf/chat_template.jinja` of the same repository under each role's run directory
    (`$PF_ROOT/hf/`, `$DEC_ROOT/hf/`);
  - `DSV41_REF`: a directory holding `kernel.py` (`tools/dsv41/ref` itself, or a copy);
  - `DSV41_STORE`: the decode's weight stores (`attn`, `attn_fp8`, `moe`, `dspark`): `pd/build_stores.sh`, ~10 min,
    ~550 GB. Both roles read the variable (the prefill needs it set, not the stores);
  - prefill: `DSV41CP_ENGRAM_TOKEN_MAP`, the Engram token map (`pd/build_token_map.sh`, ~1 min, tokenizer-derived:
    129280 entries, compressed vocabulary 99092; when the variable is unset the engine reads
    `$DSV41_STORE/engram_token_map.npy`), and `DSV41PF_WCACHE`, the engine's weight cache directory (built from the
    checkpoint at the first start).
- Importing the engines needs these variables (the values are read at import; the paths need not exist then). Without
  `MODEL_DIR` / `DSV41_MODEL`, `DSV41_STORE`, `DSV41_HF_INFERENCE` these modules raise at import, and everything that
  imports them: `dsv41gk.{host, engram_dev, loaders, store_attn, store_moe}`, `dsv41cp._gk.{host, engram_dev}`,
  `dsv41cp.mlp`, `dsv41pf.{weights, host}`, `dsv41serve.shim`. `source tools/dsv41/pd/node_env.sh <role>` sets them
  from `pd.env`; the CPU unit tests under `tests/` need none. Read when used, not at import: `DSV41_REF`,
  `DSV41PF_CACHE`, `DSV41PF_WCACHE`, `DSV41_PF_HANG_DIR`, `DSV41_PF_REPLAY_DIR` (`serve_pd.sh` sets the last three
  and the caches), `DSV41PF_TAIL_DUMP` (a debug dump, only with `DSV41PF_TAIL_CHECK`).
- For the tests: the eval data (`EVALDATA`), the AgentX harness with its pinned InferenceX client (`AGENTX_BENCH`),
  and the test data directory `DSV41_TESTDATA` (node-local, not in the repository), holding:
  - `long.txt`: the long test text the one-node tests cut their prompts from (boundary suite, finals, colds, stress).
    The release gates used a 408 KB file assembled from the checkpoint repository's own documentation and source text
    (its model card first); the tests repeat the text to reach the prompt length they need, so any text of some
    hundred KB serves. A different file gives self-consistent gates; a bitwise comparison against existing
    dumps (`REF_WDIR`) needs the very file those dumps were made with, copied from the machine that made them;
  - `refout/full/<name>_t0.pt`, `<name>_t128.pt`: the CPU reference outputs of the 16 gate prompts that
    `tests_cp/dev_full.py` reports against (`--ref-dir`). Weight-derived: never in the repository or off the node.
    They are generated on the node by `ref/ref_pf.py` (the checkpoint's `inference/model.py` on the CPU with
    `ref/kernel.py`; `python -I ref/ref_pf.py --model $MODEL_DIR --inference $DSV41_HF_INFERENCE --prompts <prompts.json>
    --out-dir $DSV41_TESTDATA/refout/full --tails 0,128`; hours for the long prompts). The prompt list (names and
    ids / messages of fr, qa, code, r301, r1501, p7 ... agx20k, aime24 / 28 / 29, long20k) is a node-local JSON in
    the format the script's header describes. The reference is not bit-reproducible across reruns (thread count
    changes near-ties), so cosines against it are tripwires; the bitwise gate is dump against dump;
  - `agx_corpus.txt`: the text corpus of the PD request generators (`tests/pd_requests.py`, `fp8_dump_reqs.py`,
    `pd_soak.py`), made by `tests/agx_corpus.py` in the AgentX client's environment.

## Deploy and start the pair

1. Put this checkout at the SAME path on both nodes (`verify/install_clean.sh` does it from a checkout or a bundle and
   verifies the files). The compiled-program cache keys include source paths: a cache compiled from another path
   misses every program.
2. Copy `pd/pd.env.example` to `pd/pd.env` on the driver and on both nodes; set `PREFILL_IP`, `DECODE_IP`, the remote
   runner (`PD_REMOTE=ssh` with its hosts, or `ssm` with `PD_SSM_REGION` and the instance ids), `DSV41_REPO`, and check every path. The scripts
   have no built-in paths: each reads `pd.env` through `pd/load_env.sh` (every assignment exported, so the engines see
   them; `pd.env` wins over the calling environment for what it assigns, except a caller's `PD_REMOTE` and the `K=V`
   arguments of `start_node.sh`: `pd/load_env.sh`'s header) and stops with `PD_ENV_FAILED` when the file does not source
   cleanly or a setting it needs is missing or still a `<placeholder>`.
3. Once per node: the prerequisites above (`pd/build_stores.sh` on the decode node, `pd/build_token_map.sh` on the
   prefill node).
4. From the driver: `pd/fresh_pd.sh <tag>` (stop, 80 s, start prefill + decode, balancer on the decode node `:8000`,
   three warm-up requests, the stall watcher). It ends with `FRESH_PD_READY <tag>`. `AL=3.51` gives the AgentX
   golden-AL synthetic acceptance on the decode; the default is real acceptance.
   - First start from an empty compile cache: every program compiles (prefill: cp_split10 took ~14 min for 52 NEFFs,
     cp_split11 compiles without module reuse and is expected to take 15-30 min; the decode's GK kernels likewise
     once). Later starts: prefill warm-up 490-520 s, decode ~240 s.
   - Expected at READY: prefill HBM about 21.2-21.4 GiB of 24 a logical core with HiCache attached.
5. `pd/stop_pd.sh all` stops the pair (SIGTERM, 60 s, SIGKILL, verified). Wait 80 s before the next start.

Requests go to the balancer: `http://$DECODE_IP:8000/v1/chat/completions`, model `deepseek-ai/DeepSeek-V4.1-Flash`.

On a node by hand: `pd/start_node.sh prefill|decode|balancer <name> [K=V ...]` (detached, logs under the role root),
`pd/stop_pd_node.sh`.

## Release switches

The release configuration is the default of this checkout: no switch has to be passed. The values the release ran
with are the code defaults (`verify/release_defaults.py` lists each one with the default the release source had, and
checks that this is the only difference from the release sources). Each stays an environment switch; setting it to
the old value gives the old path.

| switch (code default = release value) | meaning |
|---|---|
| `DSV41CP_ENC2=1` | ENC2 encoder: 3 NEFFs / 4 executions a sub-chunk, embedding + Engram on device; implies the small-row finals |
| `DSV41CP_TAIL_SPLIT=1` | one program per decoder-tail layer L24-39 (the tail hang fix) |
| `DSV41CP_BATCH_FINALS=1` | two waiting requests' finals in one engine call |
| `DSV41CP_KV8=ci`, `DSV41CP_KV8_READ8=1`, `DSV41CP_KV8_CHECK_EVERY=256` | FP8 records for the compressed KV and index keys, record readers, writer self-check every 256th call |
| `DSV41CP_WINHEAD=1`, `DSV41CP_WINHEAD_EARLY=1` | rank 0 produces the 136-row window head; no bf16 window pages in the push |
| `DSV41CP_FENCE=enc` | the platform's NEFF-keyed program fence around the encoder sub-chunks |
| `DSV41CP_CMASK_ONCE=1` | candidate mask built once (cp_split11) |
| `DSV41PF_BL_SPLIT=1` | split MoE block-list scatter (cp_split11) |
| `DSV41PF_BL_ORDER=all` | the MoE block list is ordered after the dispatch all-gather (not a release switch: added on this branch, see "SDK 2.34: collectives stall and the ordering fix"; `tail`, `0` = other values) |
| `DSV41PF_NO_MODULE_REUSE=1` | neuronx-cc `--layer-unroll-factor=0`, the encoder stall fix (cp_split11) |
| `DSV41PF_{HC,FRONT,SHARED,QB,OPATH,ROUTE,FFN_ACTQ,IFRONT}_NKI=1`, `DSV41PF_MOE_NOPAD=1` | the NKI kernel set of the prefill layers |
| `DSV41PF_MOE_W8MIX=1` | fp8 routed-expert weights to the PE (lossless) |
| `DSV41CP_STUB=0` | the real engine (every test and the server set it) |
| `DSV41_PF_ENGINE=cp`, `DSV41_XFER_DEVICE=1`, `DSV41_XFER_FP8=1` | prefill role on `dsv41cp`; device-to-device push; FP8 records into the decode's `kv_stage` (converted on device at admit) |
| `DSV41_PF_AGE_PASSES=250`, `DSV41CP_DEFER_WARM=1` | prefill scheduler aging under shortest-prefill-first; warm-up after the stores are built |
| `DSV41_ATTN_FP8=1`, `DSV41_EMIT_LOGITS=1`, `DSV41_ENGRAM=device` | decode: FP8 attention weights (W8A16), the logit shard for top-k / top-p requests, device Engram |

Already the release value in the release sources (unchanged): `DSV41CP_BOUNDED_REPLAY=1`, `DSV41CP_BOUNDED_TAIL=1`,
`DSV41CP_EG_PREFETCH=1`, `DSV41CP_TAIL_RT=1`, `DSV41CP_SINGLE=1`, `DSV41CP_MAXP=1048576`, `DSV41CP_KV8_REC=1`,
`DSV41PF_SYNC_PROGRAMS=0`, `DSV41PF_MOE_RS=fp32`, `DSV41_PF_HINT=1` (a no-op under ENC2), `DSV41_FUSED=0`,
`DSV41_FENCE=0`, `DSV41_XFER_WINHEAD` (follows `DSV41_XFER_FP8`).

Deployment settings, set by `pd/serve_pd.sh` (its header lists them; override in the environment): context 1048576,
page 512, sampler `topk_topp`, no auto-truncate, HiCache ratio 8 write-through, prefill policy
shortest-prefill-first, `NEURON_RT_EXEC_TIMEOUT=120`, `DSV41PF_TRACE=1`, `DSV41PF_MAXP=1114112`, the prefill warm-up
lengths, glibc `MALLOC_MMAP_THRESHOLD_` / `MALLOC_TRIM_THRESHOLD_` on the prefill, deep CPU idle states off.
`DSV41_SYNTHETIC_AL` (decode) is the benchmark-only golden acceptance length (AgentX 3.51).

Profiling only, not the serving default: `DSV41CP_ENC2=0` runs the older 11-program encoder with the host Engram rows
(and the prefetch hint path of the serving glue). It is kept because the Neuron device profiler does not fit in HBM
beside ENC2's resident Engram shards; every device profile of the prefill was taken in that configuration
(`tests_cp/prof_final.py` with `INSPECT_RANK0=1` or `PROF_NRT_DIR`).

Debug and experiment switches of the release sources are left as they are (off by default); the optimisation log
names the parked ones.

## Tests

Host (no NeuronCore, a few minutes):

    source tools/dsv41/pd/node_env.sh prefill && python tools/dsv41/verify/host_check.py

One node, 64 ranks (`tests_cp/`, the prefill engine; ~1 h warm): `tests_cp/gate_devbox.sh` runs the release gates:
16-prompt bitwise against a reference build's dumps (`REF_WDIR`), the boundary suite, cached finals at 2K / 105K / 1M,
a 105K cold, 300 dense colds. `tests_cp/run_devbox.sh <tag> "<script args>"` runs one test. Settings (`pd.env`):
`DEVPF` (run directory and this checkout's compile cache), `DSV41PF_WCACHE`, `MODEL_DIR` and the prefill paths of
`node_env.sh`. A run waits for the NeuronCores to be free, at most `HOLDERS_WAIT_S` seconds (3600), then fails naming
the holding pids; `HOLDERS_IGNORE="pid pid ..."` lists unrelated idle processes that keep `/dev/neuron*` open and are
not to be waited for.

PD pair (from the driver, after `fresh_pd.sh`):
- probes: `tests/pd_soak.py` records identity probes during a soak; `tests/check_probes.py <probe log> --url ...`
  re-sends them on cold servers (cp_split10: first word 16/16, exact text 8/16);
- `tests/fp8_dump_reqs.py` (smoke: short, odd ~5K, ~100K cold and its next turn, 300K);
  `tests/pd_requests.py --mode dense --n 150` (150 back-to-back ~100K colds, one 1M cold and its cached next turn);
  `--mode dump` with `DSV41CP_DUMP_PUSH` / `DSV41_DUMP_SLOT` on, then `tests/push_oracle.py` (pushed rows bitwise);
  both need a text corpus, `tests/agx_corpus.py` builds one in the AgentX client's venv;
- accuracy: `evals/evals_pd.sh <outdir>` on a pair with real acceptance (`AL=0`);
- AgentX: `agentx/agx_run.sh <name> 3600 16` (fresh pair with `AL=3.51`, the point file from
  `agentx/point_pd.env.template`, the watcher that voids a point on a prefill restart or decode traceback), then the
  InferenceX-format line of `agentx/agx_ix.py`. The release was measured at c16 only.

## Expected numbers

### One node: the gate of this checkout (2026-12-09)

Rev `bdf4fe1` (the model code of this branch), installed with `verify/install_clean.sh` into a fresh directory, fresh
compile cache, no engine switch in the environment (`tests_cp/gate_devbox.sh`):

| stage | result |
|---|---|
| 16 gate prompts, window dumps | bitwise 16/16 against the cp_split11 release build's dumps |
| boundary suite | 24/24 PASS |
| cached finals 2K / 105K / 1M | 0.270 / 0.291 / 0.506 s |
| 105K cold | 3.610 s |
| 300 dense ~100K colds | 300/300, no runtime hang report |
| build proofs | 56/56 engine compile commands carry `--layer-unroll-factor=0`; ENC2 and the `enc` fence in the log; the cand_mask, tail_cand_m_rt, block_list_split and idx_fp8_into kernels in the fresh NKI cache; every module loaded from the install |

### One node: this branch (public nki-library only), 2026-12-10, SDK 2.33

Rev `ff50ee0` (the model code of this branch), installed with `verify/install_clean.sh` into a fresh directory;
`NKILIB_SRC` = the checkout made by `third_party/fetch_nkilib.sh`; no `hy4gk` / `hy4pf` / patched-library tree and
no second nkilib on any path (a start-up hook in every test process recorded `sys.path` and the loaded modules:
1,093 prefill and 144 decode processes, none with a `hy4gk` / `hy4pf` / `kaena` / second-nkilib path or module,
every nkilib module from `NKILIB_SRC`); fresh compile caches; no engine switch in the environment. The same
checkout was fetched once more straight from GitHub by the script: identical tree.

Prefill (`tests_cp/gate_devbox.sh`):

| stage | result |
|---|---|
| 16 gate prompts, window dumps | bitwise 16/16 against the cp_split11 release build's dumps (logits, win_head, win_tail, dspark_win); first token = reference 16/16 |
| boundary suite | 24/24 PASS |
| cached finals 2K / 105K / 1M | 0.273 / 0.287 / 0.503 s (the release checkout on this machine, 12-09: 0.270-0.272 / 0.291 / 0.506) |
| 105K cold | 3.614 s (release: 3.610) |
| 300 dense ~100K colds | 300/300, no runtime hang report; per-cold median / p90 3.36 / 3.55 s (release: 3.35 / 3.55) |

Decode (64 local ranks, the GK core: 16 chat prompts greedy with real acceptance at context 1M; then synthetic
acceptance length 3.51 hand-offs of 16K and 1M positions, 24 steps), this branch against the release branch
`dsv41-trn2-pd` (rev 530912e with its non-public trees) on the same machine:

| | release 530912e | this branch |
|---|---|---|
| 16 prompts: committed tokens, acceptance per slot | - | identical to the release 16/16 (mean acceptance length 3.111, 37 steps, both; lane-gather detector 0) |
| target program / step, 16K | 47.4 / 55.6 ms | 46.6 / 55.9 ms (a second run from a git worktree: 47.8 / 57.2) |
| target program / step, 1M | 57.9 / 64.3 ms | 57.9 / 65.2 ms (second run: 58.5 / 65.4) |
| compiled programs (10 NEFFs) | - | every engine binary and descriptor (378 `.bin`, 304 `.json`) byte-identical to the release's; only the debug-info members differ (buffer names, source paths) |

The target-program times of the two branches differ by run-to-run noise only (three runs of the same bytes span
46.6-47.8 ms and 57.9-58.5 ms).

### One node: the ordering edge and the fp32 sort on SDK 2.33 (2026-12-10)

Clean installs, fresh compile caches, public dependency only, no engine switch (so `DSV41PF_BL_ORDER=all`). Rev
`af09332` = this branch with the ordering edge; rev `16a72b2` adds the fp32 sort. "before" = rev `ff50ee0`, the table
above.

| | before (ff50ee0) | ordering edge (af09332) | + fp32 sort (16a72b2) |
|---|---|---|---|
| 16 gate prompts against the cp_split11 dumps | bitwise 16/16 | bitwise 16/16 | bitwise 16/16 |
| boundary suite | 24/24 | 24/24 | not re-run (same programs as af09332) |
| cached finals 2K / 105K / 1M | 0.273 / 0.287 / 0.503 s | 0.274 / 0.290 / 0.505 s | 0.275 / 0.288 / 0.502 s |
| 105K cold | 3.614 s | 3.623 s | 3.622 s |
| 16K encoder group programs (`cp_e2grp16384` / `cp_e2g1416384`) | 160.1 / 161.5 ms | 161.9 / 161.3 ms | 159.7 / 160.7 ms |
| 300 dense ~100K colds, median / p90 | 300/300, 3.36 / 3.55 s | 300/300, 3.37 / 3.57 s, no hang report | not re-run |

The edge changes 46 of the 443 compiled programs of the gate on SDK 2.33 (those with the MoE dispatch); outputs stay
bitwise. The fp32 sort changes none: all 76 programs of its run (16 prompts, finals, cold) are byte-identical, debug
info aside, to rev af09332's - torch-neuronx 2.14.3.0 already lowered the int32 sort the same way. Its column is
therefore a second measurement of the same programs, and the two columns show the run-to-run spread (the release
checkout measured 161.3 / 162.5 ms and 3.610 s on this machine).

### One node: the cp_split11 release build

Prefill engine cp_split11, release configuration, 1M context (cp_split10 in parentheses):

| | cp_split11 |
|---|---|
| 16 gate prompts (`dev_full.py --tail 128`, window dumps) | bitwise 16/16 to cp_split10 (logits, win_head, win_tail, dspark_win) |
| cached final, 1,800 new tokens, async median: 2K / 105K / 1M | 0.271 / 0.290 / 0.505 s (0.303 / 0.322 / 0.534) |
| 105K cold | 3.616 s (3.653) |
| 300 dense ~100K colds (`stress_cold.py`) | 300/300, no runtime hang report |
| HBM | ~21.5 GiB a physical core (total; tensors peak ~21.9-22.0), cp_split10's level |
| first start into an empty compile cache (the 16-prompt run's 32 programs) | ~862 s compile + first run, against ~610 s loading from a warm cache |

### PD pair: this checkout (2026-12-09)

Checkout rev `81349cf` (accuracy runs on the install of `91ab9b4`; the model code is identical in both, the
difference is scripts). One prefill node and one decode node, 64 ranks each (16 chips x 4 cores); prefill TP4 x CP16,
decode giga kernel with 16 slots, 1M context. Scripts as committed, no switch passed.

Install and start:

| | |
|---|---|
| install | `verify/install_clean.sh` on both nodes, 178 manifest files verified; package hashes dsv41cp `eb3fae31`, dsv41pf `a209ffb3`, dsv41gk `f0364b81`, dsv41serve `b7597125` |
| first start, empty compile caches | 22.5 min: the prefill compiles 87 programs (warm-up 1188 s), the decode kernels take 196 s; 6 more prefill programs compile at the first use of new shapes |
| warm start | 12 min (prefill warm-up 495 s), 0 new programs |
| HBM | ~21.5 GiB a core |
| runtime timeout | `NEURON_RT_EXEC_TIMEOUT=120`, set by `pd/serve_pd.sh` |

Equality with the release working tree: 16 fixed probe prompts answered with identical output texts (16/16) by this
pair and by a pair started from the release working tree; on one node the 16 gate prompts are bitwise and the
boundary suite is 24/24 (above).

Stability: 150/150 back-to-back ~100K-token cold requests (p50 4.09 s); one ~1M-token cold request and its cached next
turn (prefill final call 1.027 s / 0.515 s); no runtime hang report and no prefill restart during the evals and the
AgentX hour.

Accuracy (real acceptance; the method and datasets of the earlier releases):

| | this checkout | previous release (cp_split10 + cand_1208) |
|---|---|---|
| GSM8K | 97.04 | 96.89 |
| MMLU-Pro | 85.40 | 85.70 |
| AIME 2025 greedy | 56.67 and 66.67 (two runs on the same pair) | 66.67 |
| AIME x8 at T 0.9 | 70.00 / 72.50 / 75.00, pooled 72.50 | pooled 72.64 |

The two greedy AIME runs differ because a greedy output is a function of the decode slot a request lands in, so long
generations vary from run to run at concurrency 16: 3 of the 30 items changed outcome, while short generations were
text-identical. The difference on AIME x8 against the previous release is -0.14 (problem-bootstrap 95% CI
[-2.92, +2.78]).

AgentX, concurrency 16, 1 h, golden acceptance length 3.51, 0 errors in 1668 requests (InferenceX aggregated result):

| | this checkout |
|---|---|
| TTFT mean / p50 / p90 / p95 | 1.252 / 1.113 / 2.192 / 2.899 s |
| full-response interactivity p50 / p90 | 56.29 / 48.78 tok/s/user |
| TPOT p50 / p90 | 17.8 / 20.5 ms |
| output throughput | 455.5 tok/s |
| total throughput per accelerator | 1855 tok/s (32 accelerators counted) |
| prefill final call, cached turns of <= 2048 new tokens, p50 / p90 | 0.276 / 0.325 s |
| decode step | 56.9 ms |

### PD pair on SDK 2.34: results of this branch (2026-12-10 / 12-11)

Configuration: clean checkout of rev `a057628` on both nodes (`verify/install_clean.sh`, 183 manifest files; package
hashes dsv41cp `336ee2f5`, dsv41pf `47662b09`, dsv41gk `0e633896`, dsv41serve `b7597125`); DLAMI Neuron SDK 2.34.0
(neuronx-cc 2.29.16866, nki 0.8.0, torch-neuronx 2.14.3.1, runtime 2.36.8); the public nki-library at its pin with
this branch's patch (`NKILIB_OK ... patched`), no other kernel library; release defaults (no switch passed), FP8
KV; fresh compile caches. The summary lines the numbers below are copied from are in `verify/results/sdk234/`.

Accuracy, pair `a57r1` (real acceptance; `results/sdk234/evals_a57r1.txt`):

| | SDK 2.34, this branch (a057628) | SDK 2.33, rev 81349cf (the table above) |
|---|---|---|
| GSM8K | 96.82 | 97.04 |
| MMLU-Pro | 85.70 | 85.40 |
| AIME 2025 greedy | 66.67 | 56.67 and 66.67 |
| AIME x8 at T 0.9 | 77.50 / 74.58 / 71.25, pooled 74.44 | 70.00 / 72.50 / 75.00, pooled 72.50 |

All four are within run noise of the SDK 2.33 results (the note under the SDK 2.33 table on greedy AIME and the x8
confidence interval applies here too).

AgentX, concurrency 16, 1 h, golden acceptance length 3.51 (InferenceX aggregated results):

| | run `a57agx` (a057628, clean checkout) | run `p234agx3` (the hour before, same programs) | SDK 2.33 (above) |
|---|---|---|---|
| requests profiled / total, errors | 1,717 / 1,894, 0 errors | 1,712 / 1,889, 0 errors | 1,668, 0 errors |
| TTFT mean / p50 / p90 / p95 | 1.132 / 0.892 / 2.070 / 2.531 s | 1.210 / 1.036 / 2.129 / 2.726 s | 1.252 / 1.113 / 2.192 / 2.899 s |
| full-response interactivity p50 / p90 | 56.22 / 49.12 tok/s/user | 56.26 / 48.76 | 56.29 / 48.78 |
| TPOT p50 / p90 | 17.8 / 20.4 ms | 17.8 / 20.5 ms | 17.8 / 20.5 ms |
| end-to-end latency p50 / p90 | 6.78 / 41.09 s | 6.82 / 40.84 s | - |
| output throughput | 459.8 tok/s | 460.7 tok/s | 455.5 tok/s |
| per accelerator, total / output | 1890 / 14.37 tok/s | 1893 / 14.40 tok/s | 1855 tok/s total |

`p234agx3` ran the day before on the tree that became this branch's last two code commits (the port at 3838270 with
the ordering edge and the fp32 sort applied as patches); the compiled programs of the clean checkout are
byte-identical to that run's apart from debug information, so the two hours are two runs of the same code. TTFT p50
is sensitive on this workload: the TTFT distribution is flat between p40 and p60 (0.74-1.24 s), and runs of one
configuration differ by about 0.15 s there (the same workload, cache hit rate and prefill engine time in both hours:
final-call p50 0.281 s in each). Mean and p90 are the numbers to compare.

Stability: 0 stalls in 14,720 prefill engine calls with the ordering edge (four AgentX hours, two eval sets, the
probes; 5,012 of them on the clean checkout: 2,367 in `a57agx`, 2,645 in the probes and evals of `a57r1`), against 3
stalls in about 4,886 calls without it ("SDK 2.34: the three changes"). 16 probe prompts: output texts identical
16/16 to the earlier SDK 2.34 pairs.

Prefill on one node of the pair, SDK 2.34, with all three changes (the 12-10 confirming run on the prefill node):
cached finals 2K / 105K / 1M 0.278 / 0.295 / 0.506 s; 105K cold 3.658 s; `cp_e2grp16384` 158.0 ms (`cp_e2g1416384`
162.6 ms); GATE2 on the 16 gate prompts identical to the SDK 2.34 run without the changes; boundary suite 24/24.

### PD pair: the releases

The previous release as measured on the pair, and what was expected of cp_split11 before the run above (it is
bitwise to cp_split10 on the 16 gate prompts):

| | cp_split10 + cand_1208 (measured) | cp_split11 + cand_1208 |
|---|---|---|
| GSM8K / MMLU-Pro / AIME greedy | 96.89 / 85.70 / 66.67 | expected equal within run noise |
| AIME x8 (T 0.9), 3 runs pooled | 72.64 (74.17, 70.00, 73.75) | expected equal within run noise |
| AgentX c16, 3600 s, AL 3.51: TTFT mean / p50 / p90 / p95 | 1.237 / 1.079 / 2.116 / 2.770 s | expected below these |
| interactivity p50 / p90 | 56.26 / 48.45 tok/s/user | |
| TPOT p50 / p90 | 17.8 / 20.6 ms | |
| output throughput | 455.6 tok/s (per GPU total 1855 / output 14.24 tok/s) | |
| prefill final floor p50 | 0.309 s | expected ~0.28 s |
| decode step | 56.9 ms (7.9 slots busy, realized AL 3.50) | same decode |
| cached final at 100K / 1M | 0.364 s / 0.537 s | expected ~0.33 s / ~0.51 s |

## Verifying a clean checkout

1. `verify/install_clean.sh <checkout or bundle> <fresh dir>`: code only, into a fresh directory next to the existing
   deployment; checks every file against `verify/MANIFEST.md5` (`verify/make_bundle.sh` makes a bundle for a node
   without git access; `verify/make_manifest.sh` rewrites the manifest).
2. `verify/host_check.py` (after `source pd/node_env.sh <role>`), and where the release trees exist:
   `python verify/release_defaults.py check <cp_split11 tree> <cand_1208 dsv41gk dir> <dsv41serve dir>`: the code of
   this checkout (syntax trees without docstrings; comments were rewritten) equals the release sources with three
   listed sets of differences and nothing else (release values as defaults, 1 companion edit, path sites and helper
   imports), except the 12 files the port onto the public nki-library changed (listed as PORTED, proven by kernel
   IR instead: next section).
3. One node: `REF_WDIR=<cp_split11 dumps of the 16 gate prompts> tests_cp/gate_devbox.sh` with a FRESH compile cache
   (`DEVPF`): bitwise 16/16, then the boundary suite, finals, cold and stress stages. No engine switch is passed:
   only paths.
4. PD pair: `pd/fresh_pd.sh`, probes and dense colds, `evals/evals_pd.sh`, `agentx/agx_run.sh`.

## Port onto the public nki-library

The release (branch `dsv41-trn2-pd`) imported kernel code from two packages that are not public (`hy4gk`: a kernel
library branch; `hy4pf`: one gather kernel) and from a patched library tree. This branch imports only the public
nki-library at the pinned commit (`third_party/fetch_nkilib.sh`), plus its own code:

| piece | release | this branch |
|---|---|---|
| decode: utilities, attention projection primitives, indexer top-k merge, router helpers, residual-lane exchange, head-row gather, the head tail's stages | non-public library branch | the public library (`dsv41gk/nk.py` binds each name) |
| decode: head tail with sampling / filter | non-public library file with the GK's sampling added | `dsv41gk/head_sample.py`: the public tail's stages composed with the GK's sampling |
| decode: row publication, residual tile loads | non-public helpers | `dsv41gk/lanes.py` (GK code) |
| decode: expert MLPs | the non-public library's all-expert entry with the GK's edits | `dsv41gk/expert_mlp.py` (GK code: the all-expert loop for this configuration) on the public library's MoE building blocks; the GK's edits to the library's gate/up projection are `third_party/nkilib_dsv41.patch` (one file); `dsv41gk/w8a8_quant.py` |
| prefill: routed-expert helpers | the SDK 2.33 venv's nkilib | the public library at the pin |
| prefill: KV world gather | a non-public gather kernel | `dsv41pf/kernels/coll_kernels.cp_tp_gather_kernel` (engine code) |

Proof that the device programs are the release's (host only, traced kernel IR before neuronx-cc, source locations
stripped, compared line by line against the release with its non-public trees):
- decode target program and drafter program, context 16K and 1M: identical (625,566 / 637,504 and 30,543 lines);
- prefill routed-expert kernel (T = 512 and 16384): identical (5,198 / 6,190 lines);
- prefill KV gather: the two all-gathers are identical; the non-public kernel's unused live-count input, its
  1-element load and two 1x1 allocations are gone.
Device results of this branch are under "Expected numbers".

## SDK 2.34: the three changes

The same checkout runs on SDK 2.33 and 2.34. Three changes of this branch exist because of 2.34; each is listed with
its cause and its measured effect. The SDK 2.33 one-node results with them are under "Expected numbers".

### The torch-neuronx pins

Cause: the platform's executor-cache, direct-submit and output-buffer patches pin (by hash) the torch-neuronx
functions they wrap; the 2.34 build (2.14.3.1) changed those functions without changing the protocol the patches
rely on. Change: each pin lists the hashes of both builds (the first commit of this branch). Effect: the platform
starts on both SDKs; without it the patches refuse the 2.34 build.

### SDK 2.34: collectives stall and the ordering fix

What stalled: on SDK 2.34 (neuronx-cc 2.29, runtime 2.36) the prefill engine stalled in a collective 3 times in about
4,886 engine calls on the PD pair (`NEURON_RT_EXEC_TIMEOUT` turns a stall into a server restart). Every stall sat on
the MoE dispatch world all-gather of a layer's FFN (`dsv41pf/layer.py`, `ffn_block`: `xa = comm.world_gather(xq, 0)`).

Mechanism, as far as it was read from the compiled programs: the block-list kernel of the same FFN
(`kernels/moe.py`, `block_list_split_kernel`: indirect scatter DMAs and LNC core barriers) has no data dependency
on the gathered rows, so the compiler may run it while the all-gather is in flight. neuronx-cc 2.29 moved the kernel's
last scatters and core barriers behind the start of that all-gather in the decoder-tail programs (the encoder group
programs always had the overlap), and the stalls occurred in exactly that overlap. Why the runtime then waits forever
is inside closed components and was not established.

The fix is an ordering edge, not a change of values: one element of the gathered tensor is compared with +inf (always
False) and added to the routing weights the block list reads, so the block list can start only when the all-gather
has completed (`DSV41PF_BL_ORDER`: `all` = every program with the dispatch, the default; `tail` = the decoder tail
only; `0` = off, the earlier programs). It is a workaround for a compiler / runtime interaction, not a fix of it.

Evidence (PD pair, SDK 2.34, this branch, `DSV41PF_BL_ORDER=all`): 0 stalls in 14,720 prefill engine calls (four
AgentX c16 hours, two eval sets and the probes: 9,708 calls on the patched tree of 12-10 and 5,012 on the clean
checkout of `a057628`), against 3 stalls in about 4,886 calls without the edge; GATE2 on the 16 gate prompts
identical; boundary suite 24/24; evals within noise ("PD pair on SDK 2.34: results of this branch"). Cost,
with / without the edge: cached finals 2K / 105K / 1M 0.282 / 0.296 / 0.514 s against 0.2795 / 0.297 / 0.516 s; 105K
cold 4.010 against 4.008 s; the 16K encoder group program 174.4 against 174.0 ms.

### The fp32 sort in the indexer re-rank

Cause: torch-neuronx 2.14.3.1 lowers every int32 / int64 device sort or top-k to an NKI bitonic radix sort over the
flattened tensor (2^19 elements here, 2-3 passes, each followed by a gather of that size), where 2.14.3.0 used the
compiler's TopK. The indexer re-rank (`dsv41pf/kernels/__init__.py`, `rerank_fp32`) sorted int32 positions twice
per index layer, which made the 16K encoder group programs 13-15 ms slower and the 105K cold prefill 11 % slower on
SDK 2.34. Change: the two sorts run on fp32 copies and cast back (positions are below 2^24 and the padding value
is 2^30, so every value is exact; only sorted values are used; a CPU check against the int32 form found no
difference). Effect on the SDK 2.34 prefill node: `cp_e2grp16384` 174.4 -> 158.0 ms, `cp_e2g1416384` 178.0 -> 162.6
ms, 105K cold 4.010 -> 3.658 s (SDK 2.33: 3.610 s), finals unchanged, GATE2 on the 16 gate prompts identical.

## Known issues

- The encoder device stall of cp_split10 (3 in ~1,872 chunk calls on one machine, none on the PD pair) is avoided by
  compiling without module reuse; the mechanism is not explained. `NEURON_RT_EXEC_TIMEOUT=120` turns a stall into a
  runtime error: the prefill server exits, the restart loop brings it back (490-520 s), in-flight requests fail.
- The decode's lane-gather corruption is mitigated (HBM gather, `DSV41_IDX_GATHER_HBM=1`) and monitored (a detector
  counts out-of-range gathered positions every call), not root-caused.
- KL against the exact CPU reference on some single prompts is higher than with the cp_split9 kernels while every
  kernel is closer to fp64 than the path it replaced; accuracy is gated on the PD evals.
- A new checkout path or any kernel source change recompiles every program on the first start.
- Proving on a node that the prefill programs were compiled without module reuse: use the preserved neuronx-cc
  command lines (`--layer-unroll-factor=0`) or the size of the large layer-program NEFFs (an unrolled single-module
  program is about 35% larger, e.g. ~12-14 MB against ~9-10.6 MB). Byte differences between NEFFs of the same cache
  key are NOT evidence: NEFFs carry non-deterministic metadata.
- AgentX c32 was not measured on this release (a c32 point on an earlier build was prefill-bound).
- TTFT is dominated by re-tokenising the full prompt on every turn in a single tokenizer process (~2 ms per 1K
  tokens; p50 ~0.26 s, p90 ~1.3 s at the AgentX workload), not by prefill compute (final call p50 0.276 s).
- A restart costs ~8-12 min of warm-up (prefill 495 s with every program cached); a first start from empty compile
  caches 22.5 min.
- AIME greedy at n = 30 is not a usable acceptance statistic: at concurrency 16 two runs of one pair gave 56.67 and
  66.67 (the greedy output depends on the decode slot). Accuracy is judged on GSM8K, MMLU-Pro and AIME x8 pooled.
