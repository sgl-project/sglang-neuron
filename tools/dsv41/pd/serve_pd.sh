#!/bin/bash
# serve_pd.sh prefill|decode|balancer (on the node): one role of the SGLang-neuron 1P1D DeepSeek-V4.1-Flash server, the
# release configuration (prefill cp_split11 + decode GK cand_1208) with no switches to pass: the release values are the
# code defaults of sglang_neuron/models/dsv41 (tools/dsv41/README.md lists them).
#   prefill  (prefill node): the dsv41cp engine behind SGLang's prefill scheduler (dsv41serve.prefill_host_cp),
#            :${PORT:-30000}, bootstrap :8998. SGLang's radix tree is a scheduling index only (the engine's stores are
#            the pool's pages); --schedule-policy shortest-prefill-first with bounded waiting (dsv41serve.sched_aging).
#   decode   (decode node): the GK (dsv41serve.worker) behind SGLang's decode scheduler, :${PORT:-30001}.
#   balancer (decode node): sglang_neuron's PD balancer, :${FRONT_PORT:-8000}.
# Site paths: pd.env (node_env.sh). Per-run settings (env):
#   DSV41_SYNTHETIC_AL   decode: golden-AL synthetic acceptance, benchmark only (AgentX: 3.51); unset / 0 = real
#   DSV41_SYNTHETIC_SEED decode: its seed (0)
#   HICACHE (1) / HICACHE_RATIO (8)  prefill: the HiCache host tier (write-through) over the engine's stores
#   PF_POLICY (shortest-prefill-first), PF_RUNNING (16), PF_TOKENS_CTX (4: the prefill's token accounting, x context)
#   DSV41_CTX (1048576), PAGE (512), SAMPLER (topk_topp), AUTO_TRUNCATE (0: a prompt over the context fails)
#   NEURON_RT_EXEC_TIMEOUT (120: a device stall becomes a runtime error -> the prefill restarts, see start_node.sh)
#   EXTRA (more server flags), MEM_FRACTION (0.6), PD_WAIT_TIMEOUT (3600)
ROLE=${1:?prefill, decode or balancer}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "$ROLE" = balancer ]; then
  source $HERE/node_env.sh decode && pd_require PREFILL_IP || exit 1
  unset NEURON_CC_FLAGS
  mkdir -p $DEC_ROOT/logs
  exec python -m sglang_neuron.disaggregation.balancer --prefill http://$PREFILL_IP:${PF_PORT:-30000} \
    --decode http://127.0.0.1:${PORT:-30001} --host 0.0.0.0 --port ${FRONT_PORT:-8000} \
    ${BALANCER_TRACE:+--trace-file $BALANCER_TRACE}
fi
# Host CPU deep idle states off (DSV41_CSTATE_OFF=1, default): every small H2D copy / dispatch / readback otherwise pays
# a C6 wake (190 us); the decode GK step was 84.0 ms as booted vs 56.8 ms with C1E/C6 disabled. Runtime sysfs only,
# idempotent, reset at reboot (needs root); DSV41_CSTATE_OFF=0 leaves them.
if [ "${DSV41_CSTATE_OFF:-1}" = 1 ]; then
  n=0
  for d in /sys/devices/system/cpu/cpu[0-9]*/cpuidle/state[0-9]*; do
    case "$(cat $d/name 2>/dev/null)" in C1E|C6|C6*|C7*|C8*|C10*) echo 1 > $d/disable 2>/dev/null && n=$((n + 1)) ;; esac
  done
  echo "serve_pd: deep C-states (C1E/C6+) disabled on $n cpu states: $(cat /sys/devices/system/cpu/cpu0/cpuidle/state*/name | tr '\n' ' ')/ disable $(cat /sys/devices/system/cpu/cpu0/cpuidle/state*/disable | tr '\n' ' ')"
else
  echo "serve_pd: DSV41_CSTATE_OFF=0: CPU idle states left as booted"
fi
source $HERE/node_env.sh $ROLE && pd_require MODEL_DIR NIXL_OVERLAY || exit 1
mkdir -p $TMPDIR
XFER=${XFER:-nixl}
export DSV41_CTX=${DSV41_CTX:-1048576}
CTX=$DSV41_CTX
PAGE=${PAGE:-512}
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${PD_WAIT_TIMEOUT:-3600} SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${PD_WAIT_TIMEOUT:-3600}
export SGLANG_NEURON_SAMPLER=${SAMPLER:-topk_topp} NEURON_RT_VISIBLE_CORES=0-63 NEURON_RT_IO_RING_CACHE_SIZE=4
if [ "$XFER" = nixl ]; then export SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC; fi
COMMON=(--tp-size 64 --ep-size 64 --page-size $PAGE --context-length $((CTX - 512))
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --disable-overlap-schedule
  --watchdog-timeout 3600 --enable-metrics --enable-cache-report $( [ "${AUTO_TRUNCATE:-0}" = 1 ] && echo --allow-auto-truncate )
  --served-model-name ${SERVED_NAME:-deepseek-ai/DeepSeek-V4.1-Flash}
  --disaggregation-transfer-backend $XFER --disaggregation-bootstrap-port ${BOOT_PORT:-8998})
if [ "$ROLE" = prefill ]; then
  R=$PF_ROOT
  pd_require DSV41CP_ENGRAM_TOKEN_MAP DSV41PF_WCACHE || exit 1
  export PYTHONPATH=$NIXL_OVERLAY:$PYTHONPATH; unset NIXL_PLUGIN_DIR  # sglang-neuron imports nixl with any backend
  # SGLang renders DeepSeek-V4.1 chats with DeepSeek's reference encoder (deepseek-recipe, pip-installed into this
  # overlay: pip install --no-deps --target $R/env/recipe_pkg deepseek-recipe)
  export PYTHONPATH=$PYTHONPATH:${RECIPE_PKG:-$R/env/recipe_pkg}
  # the prefill engine's compiled programs: this checkout's own cache (PF_CACHE). PF_CACHE_SRC: a cache to hard-link
  # in first (only one compiled from the same source paths hits: the keys include them). The NKI kernel cache path is
  # baked into every program (custom-call klir_binary), so a cache is reused under the exact path it was compiled with.
  C=${PF_CACHE:-$R/cache_clean}
  for d in neff hlo nki neff_local; do mkdir -p $C/$d; [ -n "${PF_CACHE_SRC:-}" ] && [ -d $PF_CACHE_SRC/$d ] && cp -aln $PF_CACHE_SRC/$d/. $C/$d/ 2>/dev/null; done
  rm -f $C/neff/KERNEL_SOURCES $C/hlo/KERNEL_SOURCES  # (a hard link of the source's stamp: never write through it)
  for d in neff hlo; do python -m sglang_neuron.backend.compile_cache stamp $C/$d > /dev/null || exit 1; done
  export TORCH_NEURONX_NEFF_CACHE_DIR=$C/neff TORCH_NEURONX_HLO_CACHE_DIR=$C/hlo NKI_COMPILE_CACHE_URL=${PF_NKI_URL:-$C/nki} \
    TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR=$C/neff_local DSV41PF_CACHE=$C
  export NKI_ENABLE_TRACE_CACHE=0 UNSAFE_FP8FNCAST=1 NEURON_RT_EXEC_TIMEOUT=${NEURON_RT_EXEC_TIMEOUT:-120} \
    NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1 NEURON_RT_DBG_ENFORCE_RDH_LOCAL_HANDSHAKE=1 \
    NEURON_RT_DBG_ENFORCE_RDH_GLOBAL_HANDSHAKE=1
  unset NEURON_CC_FLAGS
  # the engine's launch trace (last 64 programs a rank in /dev/shm/dsv41pf_trace_rNN.txt; the restart loop keeps a
  # copy) and its warm-up lengths; DSV41PF_SYNC_PROGRAMS=1 (debug) syncs after every engine program
  export DSV41PF_SYNC_PROGRAMS=${DSV41PF_SYNC_PROGRAMS:-0} DSV41PF_TRACE=${DSV41PF_TRACE:-1}
  export DSV41PF_WARM=${DSV41PF_WARM:-1000,3000,7000,15000,30000,60000,120000,250000,500000,1000000} DSV41PF_MAXP=${DSV41PF_MAXP:-1114112}
  # the Engram token map (tokenizer-derived, built on the node: build_token_map.sh) and the watchdog's evidence script
  export DSV41CP_ENGRAM_TOKEN_MAP DSV41PF_WCACHE
  export DSV41_PF_HANG_CAPTURE=${DSV41_PF_HANG_CAPTURE-$HERE/pd_hang_capture.sh} DSV41_PF_HANG_DIR=${DSV41_PF_HANG_DIR:-$R/logs}
  export DSV41_PF_REPLAY_DIR=${DSV41_PF_REPLAY_DIR:-$R/logs/replay}
  # glibc: large blocks from mmap and a bounded trim threshold (-2 GiB a rank of warm anonymous memory, ~1% time; needs
  # vm.max_map_count well above 65530). PF_MALLOC=0: glibc's defaults.
  if [ "${PF_MALLOC:-1}" = 1 ]; then export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864; fi
  CT=${CHAT_TEMPLATE:-$R/hf/chat_template.jinja}
  mkdir -p $R/logs; cd $R
  exec python -m sglang.launch_server --model-path $MODEL_DIR --chat-template $CT \
    --speculative-draft-model-path $MODEL_DIR "${COMMON[@]}" \
    --disaggregation-mode prefill --chunked-prefill-size 16384 --max-prefill-tokens 16384 \
    --schedule-policy ${PF_POLICY:-shortest-prefill-first} \
    --max-running-requests ${PF_RUNNING:-16} --max-total-tokens $(( ${PF_TOKENS_CTX:-4} * CTX)) --mem-fraction-static ${MEM_FRACTION:-0.6} \
    $( [ "${HICACHE:-1}" = 1 ] && echo --enable-hierarchical-cache --hicache-ratio ${HICACHE_RATIO:-8} --hicache-write-policy write_through ) \
    --host 0.0.0.0 --port ${PORT:-30000} ${EXTRA:-}
fi
# decode: the GK's compiled programs in this checkout's own cache (DSV41_CACHE); GK_CACHE_SRC: a cache to hard-link in
D=$DEC_ROOT
export DSV41_CACHE=${DSV41_CACHE:-$D/cache/serve_clean}
for d in neff hlo nki; do mkdir -p $DSV41_CACHE/$d; [ -n "${GK_CACHE_SRC:-}" ] && [ -d $GK_CACHE_SRC/$d ] && cp -aln $GK_CACHE_SRC/$d/. $DSV41_CACHE/$d/ 2>/dev/null; done
rm -f $DSV41_CACHE/neff/KERNEL_SOURCES $DSV41_CACHE/hlo/KERNEL_SOURCES
export TORCH_NEURONX_NEFF_CACHE_DIR=$DSV41_CACHE/neff TORCH_NEURONX_HLO_CACHE_DIR=$DSV41_CACHE/hlo NKI_COMPILE_CACHE_URL=$DSV41_CACHE/nki
for d in neff hlo; do python -m sglang_neuron.backend.compile_cache stamp $DSV41_CACHE/$d > /dev/null || exit 1; done
unset NEURON_CC_FLAGS  # the plugin refuses it in the launch environment; the GK holds its own flags while it compiles
export PYTHONPATH=$NIXL_OVERLAY:$PYTHONPATH:${RECIPE_PKG:-$D/env/recipe_pkg}; unset NIXL_PLUGIN_DIR
export DSV41_SYNTHETIC_AL=${DSV41_SYNTHETIC_AL:-0}
CT=${CHAT_TEMPLATE:-$D/hf/chat_template.jinja}
mkdir -p $D/logs; cd $D
exec python -m sglang.launch_server --model-path $MODEL_DIR --chat-template $CT \
  --speculative-draft-model-path $MODEL_DIR "${COMMON[@]}" \
  --disaggregation-mode decode --disaggregation-decode-extra-slots 0 --disable-radix-cache \
  --max-running-requests 16 --max-total-tokens $((16 * CTX + 4096)) \
  --chunked-prefill-size $CTX --max-prefill-tokens $CTX \
  --mem-fraction-static ${MEM_FRACTION:-0.6} --host 0.0.0.0 --port ${PORT:-30001} ${EXTRA:-}
