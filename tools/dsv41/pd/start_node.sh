#!/bin/bash
# start_node.sh prefill|decode|balancer <name> [K=V ...] (on the node): start one role detached (serve_pd.sh) with the
# given environment assignments. Refuses while an SGLang server already runs on the node.
#   prefill: under a restart loop (an engine fault or a runtime exec timeout ends the SGLang server; each exit prints
#            PD_PREFILL_EXIT=<rc> and keeps the /dev/shm launch traces; stop_pd_node.sh touches logs/pd_stop first).
#            Log: $PF_ROOT/logs/<name>.log
#   decode / balancer: log $DEC_ROOT/logs/<name>.log (the balancer's request trace: <name>.trace.jsonl)
ROLE=${1:?role}; N=${2:?name}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/node_env.sh $([ "$ROLE" = prefill ] && echo prefill || echo decode) || exit 1
for a in "$@"; do export "$a"; done
case $ROLE in
  prefill)
    n=$(pgrep -fc 'sglang.launch_server|sglang::'); [ "$n" = 0 ] || { echo "BUSY $n"; exit 1; }
    L=$PF_ROOT/logs; mkdir -p $L; rm -f $L/pd_stop
    setsid nohup bash -c "while :; do bash $HERE/serve_pd.sh prefill; rc=\$?; echo PD_PREFILL_EXIT=\$rc; d=$L/trace_\$(date +%H%M%S); mkdir -p \$d; cp /dev/shm/dsv41pf_trace_r*.txt \$d/ 2>/dev/null; [ -e $L/pd_stop ] && break; echo PD_PREFILL_RESTARTING; sleep 15; done" > $L/$N.log 2>&1 < /dev/null & ;;
  decode)
    n=$(pgrep -fc 'sglang.launch_server|sglang::'); [ "$n" = 0 ] || { echo "BUSY $n"; exit 1; }
    mkdir -p $DEC_ROOT/logs
    setsid nohup bash $HERE/serve_pd.sh decode > $DEC_ROOT/logs/$N.log 2>&1 < /dev/null & ;;
  balancer)
    mkdir -p $DEC_ROOT/logs
    BALANCER_TRACE=$DEC_ROOT/logs/$N.trace.jsonl setsid nohup bash $HERE/serve_pd.sh balancer > $DEC_ROOT/logs/$N.log 2>&1 < /dev/null & ;;
  *) echo "role: prefill | decode | balancer"; exit 2 ;;
esac
echo "started $N"
