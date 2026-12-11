#!/bin/bash
# pd_stall_watch.sh <tag> [limit_s=60] (prefill node, detached): the prefill stall watcher. Engine progress = a new
# engine call in logs/replay/calls.jsonl (one line a call start) or a new rank-0 'prefill (cp) timing' line (a final's
# end). In flight = the prefill server's /metrics running + queued requests (sglang:num_running_reqs,
# sglang:num_queue_reqs, num_prefill_bootstrap_queue_reqs, num_prefill_inflight_queue_reqs) > 0. No progress for
# limit_s with requests in flight -> STALL: pd_hang_capture.sh into logs/hang_<tag>_<time>/ (py-spy dump of every rank,
# sysfs core counters, /dev/shm launch traces, neuron-ls), then the STALL line.
# Output: logs/stall_<tag>.txt (a heartbeat line every 60 s, STALL lines). Stops when logs/stall_<tag>.stop exists or
# no scheduler has run for 2 min (so it ends with the pair; it is bounded by the server's life). (logs = $PF_ROOT/logs)
T=${1:?tag}; LIM=${2:-60}
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/load_env.sh && pd_require PF_ROOT || exit 1
D=$PF_ROOT/logs; O=$D/stall_$T.txt; C=$D/replay/calls.jsonl; L=$D/pf_$T.log
rm -f $D/stall_$T.stop; echo "$(date -u +%T) start limit ${LIM}s" >> $O
last_prog=$(date +%s); pc=$(wc -l < $C 2>/dev/null || echo 0); pt=$(grep -ac 'prefill (cp) timing' $L 2>/dev/null); hb=0; fired=0
while [ ! -e $D/stall_$T.stop ]; do
  sleep 5; now=$(date +%s)
  # the pair stopped (no scheduler for 2 min after warm): end (stop_pd.sh does not know about this watcher)
  if pgrep -f '^sglang::scheduler' > /dev/null; then seen=$now; elif [ $((now - ${seen:-$now})) -ge 120 ]; then break; fi
  c=$(wc -l < $C 2>/dev/null || echo 0); t=$(grep -ac 'prefill (cp) timing' $L 2>/dev/null)
  if [ "$c" != "$pc" ] || [ "$t" != "$pt" ]; then pc=$c; pt=$t; last_prog=$now; fired=0; fi
  m=$(curl -s -m 4 http://localhost:${PORT:-30000}/metrics 2>/dev/null)
  inf=$(echo "$m" | awk '/^sglang:(num_running_reqs|num_queue_reqs|num_prefill_bootstrap_queue_reqs|num_prefill_inflight_queue_reqs)[{ ]/ {s += $NF} END {printf "%d", s}')
  [ -z "$m" ] && inf=-1  # metrics unreachable: count as in flight (a hung scheduler may not answer)
  # idle counts only while requests are in flight: an engine idle with nothing to do, then a new arrival, is not a stall
  if [ "$inf" = 0 ]; then last_prog=$now; fi
  idle=$((now - last_prog))
  if [ $((now - hb)) -ge 60 ]; then echo "$(date -u +%T) hb calls $c finals $t inflight $inf idle ${idle}s" >> $O; hb=$now; fi
  if [ $fired = 0 ] && [ $idle -ge $LIM ] && [ "$inf" != 0 ]; then
    H=$D/hang_${T}_$(date -u +%H%M%S); echo "$(date -u +%T) STALL no engine progress for ${idle}s, inflight $inf; capturing $H" >> $O
    timeout 300 bash $HERE/pd_hang_capture.sh $H > $H.log 2>&1
    echo "$(date -u +%T) STALL captured $H" >> $O; fired=1
  fi
done
echo "$(date -u +%T) stop" >> $O
