#!/bin/bash
# stop_pd_node.sh [all|server|balancer] (on a PD node): SIGTERM, wait up to 60 s, then SIGKILL, then verify none is
# left. An unclean exit leaves Neuron devices unclosed and the next server's collectives can stall. "server" leaves the
# balancer. Prints "left: N".
W=${1:-all}
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/load_env.sh || exit 1
[ -n "${PF_ROOT:-}" ] && touch $PF_ROOT/logs/pd_stop 2>/dev/null  # the prefill restart loop exits instead of restarting
# multiprocessing.spawn: a scheduler the launcher is still spawning carries that command line until it names itself
# sglang::scheduler_* (a stop during a server's start otherwise leaves orphans that appear after the check)
P='sglang::|sglang.launch_server|serve_pd.sh|multiprocessing.spawn|multiprocessing.resource_tracker'
[ "$W" = balancer ] && P='disaggregation.balancer'
[ "$W" = all ] && P="$P|disaggregation.balancer"
pkill -TERM -f "$P"
for i in $(seq 30); do n=$(pgrep -fc "$P"); [ "$n" = 0 ] && break; sleep 2; done
n=$(pgrep -fc "$P")
if [ "$n" != 0 ]; then
  echo "force-killing $n"; pkill -9 -f "$P"
  for p in $(ps -eo pid,cmd | awk '/[m]ultiprocessing\.(spawn|resource_tracker)/ {print $1}'); do kill -9 $p 2>/dev/null; done
  sleep 3
fi
sleep 5  # a late spawn, then the final check
n=$(pgrep -fc "$P"); [ "$n" != 0 ] && { pkill -9 -f "$P"; sleep 3; }
echo "left: $(pgrep -fc "$P")"
