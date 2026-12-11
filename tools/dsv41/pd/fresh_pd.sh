#!/bin/bash
# fresh_pd.sh <tag> (driver): a FRESH SGLang-neuron 1P1D pair of DeepSeek-V4.1-Flash, the release configuration (the
# code defaults; AgentX rule: every point on newly started servers, no KV / prefix cache left over):
#   1. stop balancer / decode / prefill (stop_pd.sh) and verify none is left
#   2. wait 80 s (restarting the NIXL / EFA pair sooner crashed a decode with a bus error)
#   3. start the prefill and the decode (start_node.sh -> serve_pd.sh), then the balancer on the decode node :8000
#   4. ready = prefill :30000, decode :30001 and balancer :8000 answer /health 200, then 3 requests in a row succeed
# Ends with FRESH_PD_READY <tag> or FRESH_PD_FAILED <what>.
# env: AL (golden-AL synthetic acceptance on the decode: AgentX 3.51; default 0 = real acceptance, evals / probes),
#      SEED (0), HICACHE_RATIO (8), PD_ENV="K=V ..." (both servers), PF_ENV / DEC_ENV (one of them), STALL_WATCH (1:
#      pd_stall_watch.sh on the prefill node), START_MIN (50: minutes to wait for the servers; a first start from an
#      empty compile cache compiles every program, ~15-30 min on the prefill).
T=${1:?tag}; AL=${AL:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/load_env.sh && pd_require PREFILL_IP DECODE_IP DSV41_REPO PF_ROOT DEC_ROOT || exit 1
PF=$PREFILL_IP; DEC=$DECODE_IP
N=$DSV41_REPO/tools/dsv41/pd  # this directory on the nodes
PFL=$PF_ROOT/logs; DCL=$DEC_ROOT/logs
echo "[$(date +%T)] stopping"
$HERE/stop_pd.sh all || { echo "FRESH_PD_FAILED stop (processes left)"; exit 1; }
sleep 80
echo "[$(date +%T)] starting"
TMO=300 $HERE/pd_remote.sh prefill "bash $N/start_node.sh prefill pf_$T HICACHE_RATIO=${HICACHE_RATIO:-8} ${PD_ENV:-} ${PF_ENV:-}" | grep -E 'started|BUSY' || { echo "FRESH_PD_FAILED prefill start"; exit 1; }
TMO=300 $HERE/pd_remote.sh decode "bash $N/start_node.sh decode dec_$T DSV41_SYNTHETIC_AL=$AL DSV41_SYNTHETIC_SEED=${SEED:-0} ${PD_ENV:-} ${DEC_ENV:-}" | grep -E 'started|BUSY' || { echo "FRESH_PD_FAILED decode start"; exit 1; }
h() { curl -s -m 5 -o /dev/null -w "%{http_code}" $1/health; }
dead() {  # a server that exited (Traceback / prefill restart) fails the start
  TMO=60 $HERE/pd_remote.sh decode "grep -a -c 'Traceback' $DCL/dec_$T.log" | grep -qxE '[1-9][0-9]*' && { echo decode; return 0; }
  TMO=60 $HERE/pd_remote.sh prefill "grep -a -c 'Traceback\|PD_PREFILL_EXIT\|PREFILL_WATCHDOG' $PFL/pf_$T.log" | grep -qxE '[1-9][0-9]*' && { echo prefill; return 0; }
  return 1; }
echo "[$(date +%T)] waiting for prefill :30000 and decode :30001"
for i in $(seq $(( ${START_MIN:-50} * 3 ))); do
  [ "$(h http://$PF:30000)$(h http://$DEC:30001)" = 200200 ] && break
  w=$(dead) && { echo "FRESH_PD_FAILED $w exited"; exit 1; }
  sleep 20
done
[ "$(h http://$PF:30000)$(h http://$DEC:30001)" = 200200 ] || { echo "FRESH_PD_FAILED servers not up"; exit 1; }
TMO=60 $HERE/pd_remote.sh decode "grep -a 'synthetic AL\|idle step' $DCL/dec_$T.log | head -2 | cut -c1-250" | grep .
TMO=120 $HERE/pd_remote.sh decode "bash $N/start_node.sh balancer bal_$T" | grep -E 'started'
for i in $(seq 30); do [ "$(h http://$DEC:8000)" = 200 ] && break; sleep 2; done
[ "$(h http://$PF:30000)$(h http://$DEC:30001)$(h http://$DEC:8000)" = 200200200 ] || { echo "FRESH_PD_FAILED balancer health"; exit 1; }
echo "[$(date +%T)] up; warming up"
ok=0
for i in $(seq 12); do
  r=$(curl -s -m 180 http://$DEC:8000/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":4}')
  if echo "$r" | grep -q '"completion_tokens":[1-9]'; then ok=$((ok + 1)); [ $ok -ge 3 ] && break
  else ok=0; echo "  warm-up request $i failed: ${r:0:200}"; fi
done
[ $ok -ge 3 ] || { echo "FRESH_PD_FAILED warm-up did not settle"; exit 1; }
# the stall watcher (60 s without engine progress with requests in flight -> pd_hang_capture.sh; STALL lines in
# $PF_ROOT/logs/stall_<tag>.txt)
[ "${STALL_WATCH:-1}" = 1 ] && TMO=60 $HERE/pd_remote.sh prefill "setsid nohup bash $N/pd_stall_watch.sh $T 60 > /dev/null 2>&1 < /dev/null &" > /dev/null
echo "[$(date +%T)] FRESH_PD_READY $T"
