# Re-testing the clean checkout on the PD pair

Deploys this checkout on BOTH nodes next to the existing deployment (nothing of it is modified), starts the pair
from it and runs the acceptance tests. Code only moves between machines: weights, stores, the token map, compile
caches and logs stay where they are. This branch (`dsv41-trn2-pd-public-nkilib`) needs, outside the repository, only
the public nki-library checkout made by `third_party/fetch_nkilib.sh` (section 2); nothing of the release's
`hy4gk` / `hy4pf` / patched library trees and no second nkilib. Its model code was gated on one node at revs
`ff50ee0`, `af09332` (the ordering edge) and `16a72b2` (the fp32 sort; `tools/dsv41/README.md`, Expected numbers);
later commits touch only `tools/dsv41`.

Names used below: `REPO` = this checkout on the driver; `T` = the install directory, the SAME path on both
nodes: a new sibling of the existing deployment directory on the instance store, named `dsv41_clean` (a name starting
with `dsv41` keeps it inside `pd_remote.sh`'s rm allowlist). The checkout becomes `$T/sglang-neuron`; the compile-cache
keys include source paths.

## 1. Bundle and move (driver)

    cd $REPO && bash tools/dsv41/verify/make_bundle.sh /tmp/sglang-neuron-dsv41.tgz     # prints rev and md5

The bundle is `git archive` of HEAD: tracked files only (~6 MB). Move it to each node by the site's code relay (the
object-store relay the earlier code packages went through; code only), e.g. `aws s3 cp` to the relay prefix on the
driver and from it on each node, or `scp`. Check the md5 on the node against the one `make_bundle.sh` printed.

## 2. Install (each node; no server needs to stop for this)

    tar xzf /tmp/sglang-neuron-dsv41.tgz -C /tmp sglang-neuron/tools/dsv41/verify/install_clean.sh
    bash /tmp/sglang-neuron/tools/dsv41/verify/install_clean.sh /tmp/sglang-neuron-dsv41.tgz $T

Expect `INSTALL_OK ... manifest files verified` and the four package hashes
`dsv41cp 336ee2f5 dsv41pf 47662b09 dsv41gk 0e633896 dsv41serve b7597125` (identical on both nodes and to the
one-node gate). The target must not exist: a second install goes to a new directory (and a new path recompiles).
Install the same way on the driver, or use `$REPO` there.

Then the kernel library, on each node, to the SAME path on both (e.g. a sibling `$T/nki-library`):

    bash $T/sglang-neuron/tools/dsv41/third_party/fetch_nkilib.sh $T/nki-library

Expect `NKILIB_OK $T/nki-library/src/nkilib_src <pinned commit> patched`. It clones github.com/aws-neuron/nki-library
(read-only), checks out the pinned commit, applies `nkilib_dsv41.patch` and verifies the patched file's sha256; any
other state ends in `NKILIB_FAILED` and must not be used. A node without GitHub access: run the script on a machine
that has it, move the resulting directory (public code only) and run the script again on the node with the same
target - it then only verifies the commit and the checksum.

## 3. pd.env (driver and both nodes: the same file)

`install_clean.sh` wrote `$T/sglang-neuron/tools/dsv41/pd/pd.env` from the example with `DSV41_REPO` set. Edit it
once and copy it to the other two machines. For the layout the release pair runs on, the example's paths are
already the nodes' paths; what has to be set or checked:

| setting | value for the PD pair |
|---|---|
| `PREFILL_IP`, `DECODE_IP` | the two nodes' private addresses |
| `PD_REMOTE` + its hosts / ids | `ssm` with `PD_SSM_REGION` (passed as `--region`; `AWS_REGION` / `AWS_DEFAULT_REGION` of the driver's shell are not used), `PD_SSM_PREFILL`, `PD_SSM_DECODE`, or `ssh` with the two hosts |
| `DSV41_REPO` | `$T/sglang-neuron` (already set) |
| `PF_ROOT`, `DEC_ROOT` | the existing run directories (example values): their `hf/chat_template.jinja` and `env/recipe_pkg` are reused; logs go to `$PF_ROOT/logs`, `$DEC_ROOT/logs` under new names |
| `DSV41CP_ENGRAM_TOKEN_MAP` | the prefill node's existing node-local map (example value); `md5sum` must give the value the release recorded (51370884...). If absent: `tools/dsv41/pd/build_token_map.sh` on the prefill node |
| `DSV41PF_WCACHE` | the prefill node's existing weight cache (example value) |
| `DSV41_STORE` | the decode node's stores (example value); on the prefill node the variable only has to be set |
| `MODEL_DIR`, `DSV41_HF_INFERENCE` | as the example; both exist on both nodes |
| `DSV41_REF` | `$T/sglang-neuron/tools/dsv41/ref` (holds `kernel.py`; avoids depending on an older copy) |
| `NEURON_ENV`, `SGLANG_SRC`, `NIXL_OVERLAY` | as the example |
| `NKILIB_SRC` | both nodes: `<dir>/src/nkilib_src` printed by `tools/dsv41/third_party/fetch_nkilib.sh <dir>` (`NKILIB_OK ... patched`); the same path on both nodes |
| `HY4GK_SRC`, `KAENA`, `HY4PF_SRC`, `DSV41_EXTRA_PYTHONPATH` | the release's settings for the non-public trees and (SDK 2.34 nodes) the second, 2.33 nkilib: this branch reads none of them. Leave them out; `DSV41_EXTRA_PYTHONPATH` only if the venv lacks a package (never an nkilib). `verify/host_check.py` fails if such a tree is on the path |
| `PF_CACHE`, `DSV41_CACHE` | leave unset: the defaults `$PF_ROOT/cache_clean` and `$DEC_ROOT/cache/serve_clean` are new, EMPTY directories of this checkout. Do not point them at an existing cache and do not set `PF_CACHE_SRC` / `GK_CACHE_SRC` |
| `DEVPF`, `DSV41_TESTDATA`, `AGENTX_BENCH`, `EVALDATA` | driver only, for the tests that use them (placeholders may stay on the nodes) |

Check on each node (prints the role's environment or the first missing setting):

    bash -c "source $T/sglang-neuron/tools/dsv41/pd/node_env.sh prefill && echo ENV_OK"   # decode on the decode node

The decode stores must include `attn_fp8` (the release decode reads it); `tools/dsv41/pd/build_stores.sh` builds all
four if a store directory is missing.

## 4. Start (driver)

The old pair must be stopped first; `fresh_pd.sh` stops whatever SGLang servers run on the nodes, waits 80 s and
starts from the clean checkout. Nothing is passed besides per-run settings:

    cd $T/sglang-neuron/tools/dsv41
    START_MIN=90 AL=0 PD_ENV="SGLANG_NEURON_HICACHE_STATS=1" pd/fresh_pd.sh clean1 | tee clean1.fresh.log

- First start: both caches are empty, so every program compiles (prefill: 15-30 min expected; the decode's GK kernels
  once as well). `START_MIN=90` is the wait budget; later starts need the default.
- Proof of the build, on the prefill node (`$PF_ROOT/logs/pf_clean1.log`): the scheduler processes' environment has
  NO `DSV41CP_*` / `DSV41PF_*` build switch other than `DSV41PF_TRACE`, `DSV41PF_WARM`, `DSV41PF_MAXP`,
  `DSV41PF_SYNC_PROGRAMS=0`, `DSV41PF_CACHE`, `DSV41PF_WCACHE`, `DSV41CP_ENGRAM_TOKEN_MAP`; the log shows the ENC2
  encoder and the fence installed in `enc` mode;
  `NEURON_RT_EXEC_TIMEOUT=120`; HBM about 21.2-21.5 GiB a core with HiCache attached; no `Traceback`.
- Proof that the programs were compiled without module reuse (`DSV41PF_NO_MODULE_REUSE=1`, the default): the
  preserved neuronx-cc command lines of the fresh cache carry `--layer-unroll-factor=0`, or the large layer-program
  NEFFs have the unrolled size (single-module programs are about 35% larger: ~12-14 MB against ~9-10.6 MB with
  module reuse). Byte differences between NEFFs of the same cache key prove nothing (non-deterministic metadata).
- Loaded code: `python -c "import dsv41cp, dsv41serve; print(dsv41cp.__file__)"` inside `node_env.sh` must print a
  path under `$T`.

## 5. Tests (driver), in the order of the release acceptance

1. Probes: `python3 tests/check_probes.py <probe log of an earlier soak> --url http://$DECODE_IP:8000 --n 16`
   (cp_split10: first word 16/16, exact 8/16).
2. Smoke and dense colds (`export DSV41_TESTDATA=<its directory>` first: these two read `agx_corpus.txt` from the
   environment, not from `pd.env`): `python3 tests/fp8_dump_reqs.py --url http://$DECODE_IP:8000`, then
   `python3 tests/pd_requests.py --mode dense --n 150 --url http://$DECODE_IP:8000`: 150/150 status 200, no hang report (`Suspected hang in collectives`, `missing collectives
   status`) and no `PD_PREFILL_EXIT` in the prefill log; decode log without `Traceback`, `gather_bad` 0.
3. Accuracy (still the `AL=0` pair): `EVALDATA=... REF=<the cp_split10 result directory> evals/evals_pd.sh <outdir>`.
   Expected within run noise of GSM8K 96.89 / MMLU-Pro 85.70 / AIME greedy 66.67 / AIME x8 pooled 72.64.
4. AgentX: `AGENTX_BENCH=... agentx/agx_run.sh clean16 3600 16` (its own fresh pair with `AL=3.51`; warm caches by
   then). The last lines give VALID / VOID and the InferenceX-format line (`agentx/agx_ix.py`). Reference: cp_split10
   TTFT mean / p50 / p90 1.237 / 1.079 / 2.116 s, 455.6 tok/s.
5. `pd/stop_pd.sh all`.

Expected numbers on SDK 2.34 (this branch at `a057628`, `tools/dsv41/README.md` "PD pair on SDK 2.34: results of this
branch"; summary files in `verify/results/sdk234/`):
- accuracy within run noise of GSM8K 96.82 / MMLU-Pro 85.70 / AIME greedy 66.67 / AIME x8 pooled 74.44 (and of the
  SDK 2.33 values above);
- AgentX c16, 1 h, `AL=3.51`: VALID, 0 errors; TTFT mean 1.13-1.21 s, p90 2.07-2.13 s (p50 0.89-1.04 s: it moves
  by ~0.15 s between runs of the same configuration, compare mean and p90); interactivity p50 / p90 56.2 / 48.8-49.1
  tok/s/user; TPOT p50 / p90 17.8 / 20.4-20.5 ms; output 460 tok/s; per accelerator 1890 tok/s;
- no hang report in either server log (0 stalls in 14,720 prefill engine calls on this code);
- one node of the pair (prefill): cached finals 2K / 105K / 1M 0.278 / 0.295 / 0.506 s, 105K cold 3.658 s,
  `cp_e2grp16384` 158.0 ms.

Report rev, package hashes, start proof, and the results; they go into the placeholder section of
`tools/dsv41/README.md` ("PD pair: this checkout").

## 6. Back to the previous deployment

Stop the clean pair (`pd/stop_pd.sh all`), wait 80 s, start the previous deployment with its own launcher. The clean
install changed nothing outside `$T`, `$PF_ROOT/cache_clean`, `$DEC_ROOT/cache/serve_clean` and
new log files; those directories can be removed afterwards.
