#!/bin/bash
# run_devbox.sh <tag> <script and args> [ENV=VAL ...] (one trn2 node, 64 ranks): run a prefill engine test of this
# directory under torch.distributed.run with the release runtime environment. No switches are needed: the release
# values are the code defaults of sglang_neuron/models/dsv41 (pass ENV=VAL only for a deliberate A/B).
#   run_devbox.sh full16 "tests_cp/dev_full.py --names fr,qa --tail 128 --repeat 1" DEVFULL_WDUMP=fr,qa DEVFULL_WDIR=/tmp/w
# Output: $DEVPF/runs/<tag>.log (ends with EXIT=<rc>), <tag>.env (the environment and the tree hashes at launch).
# Site settings, all required (pd.env or the environment; no built-in paths): NEURON_ENV, SGLANG_SRC, NKILIB_SRC, PF_ROOT
# as node_env.sh; DEVPF: the run directory (its cache/ is this checkout's own compile cache: an empty one compiles
# every program first, ~14 min for the 16-prompt run against ~10 min warm); DSV41PF_WCACHE: the engine's weight cache
# (node-local, weight-derived); DSV41_TESTDATA: the directory with long.txt and refout/ (README); MODEL_DIR, DSV41_STORE, DSV41_HF_INFERENCE, DSV41_REF (node_env.sh). The Engram token
# map is $DSV41CP_ENGRAM_TOKEN_MAP when set, else $DSV41_STORE/engram_token_map.npy.
# The NeuronCores must be free: the script waits while a process holds /dev/neuron*, at most HOLDERS_WAIT_S seconds
# (default 3600), then fails and names the holders. HOLDERS_IGNORE="pid pid ...": unrelated idle processes that keep
# cores open and are not to be waited for.
T=${1:?tag}; SCRIPT=${2:?script and args}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/../pd/node_env.sh prefill && pd_require DEVPF DSV41PF_WCACHE MODEL_DIR DSV41_TESTDATA || exit 1
export DSV41PF_WCACHE DEVPF DSV41_TESTDATA
P=$DEVPF; R=$P/runs; mkdir -p $R $P/tmp $P/cache/{neff,hlo,nki,neff_local}; rm -f $R/$T.done
cd $HERE/..
export BS_TREE=$DSV41_REPO/sglang_neuron/models/dsv41
export DSV41PF_CACHE=$P/cache TORCH_NEURONX_NEFF_CACHE_DIR=$P/cache/neff TORCH_NEURONX_HLO_CACHE_DIR=$P/cache/hlo \
  NKI_COMPILE_CACHE_URL=$P/cache/nki TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR=$P/cache/neff_local NKI_ENABLE_TRACE_CACHE=0 TMPDIR=$P/tmp
export NEURON_RT_IO_RING_CACHE_SIZE=4 NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1 DSV41PF_TRACE=1
export NEURON_RT_DBG_ENFORCE_RDH_LOCAL_HANDSHAKE=1 NEURON_RT_DBG_ENFORCE_RDH_GLOBAL_HANDSHAKE=1
# every run gets the runtime exec timeout, so a device stall yields the runtime's report (program / op / ranks)
export NEURON_RT_EXEC_TIMEOUT=120 MASTER_ADDR=127.0.0.1
if [ "${PF_MALLOC:-1}" = 1 ]; then export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864; fi
for a in "$@"; do export "$a"; done
holders() { for p in $(ls /proc | grep -E "^[0-9]+$"); do [ -n "${HOLDERS_IGNORE:-}" ] && echo " $HOLDERS_IGNORE " | grep -q " $p " && continue; ls -l /proc/$p/fd 2>/dev/null | grep -q /dev/neuron && echo $p; done; }
t0=$(date +%s)
while h=$(holders); [ -n "$h" ]; do
  if [ $(( $(date +%s) - t0 )) -ge ${HOLDERS_WAIT_S:-3600} ]; then
    echo "RUN_DEVBOX_FAILED $T: NeuronCores still held after ${HOLDERS_WAIT_S:-3600} s by pids $(echo $h | tr '\n' ' ')(stop them, or list idle unrelated ones in HOLDERS_IGNORE)" >&2
    echo "EXIT=holders" > $R/$T.log; exit 3
  fi
  sleep 15
done
{ echo "== env at launch ($(date -u +%T))"; env | grep -E "^(DSV41|NEURON_RT|MALLOC|BS_TREE|PYTHONPATH)" | sort
  echo "== tree $BS_TREE dsv41cp $(cd $BS_TREE && find dsv41cp -name '*.py' | sort | xargs cat | md5sum | cut -c1-8) dsv41pf $(cd $BS_TREE && find dsv41pf -name '*.py' | sort | xargs cat | md5sum | cut -c1-8)"; } > $R/$T.env
timeout ${RUN_TIMEOUT:-7200} python -m torch.distributed.run --nproc-per-node 64 --master-port ${MASTER_PORT:-29887} $SCRIPT > $R/$T.log 2>&1; echo "EXIT=$?" >> $R/$T.log
echo DONE > $R/$T.done; tail -1 $R/$T.log
