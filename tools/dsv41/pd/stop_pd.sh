#!/bin/bash
# stop_pd.sh [prefill|decode|balancer|all] (driver): stop roles of the 1P1D pair (stop_pd_node.sh on the node: SIGTERM,
# up to 60 s, SIGKILL, verify none left). Prints "left: N" per node; exits 1 if a process survived. A new pair may
# start 80 s after this at the earliest (fresh_pd.sh waits: restarting the NIXL / EFA pair sooner crashed a decode).
W=${1:-all}
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/load_env.sh && pd_require DSV41_REPO || exit 1
S=$DSV41_REPO/tools/dsv41/pd/stop_pd_node.sh
rc=0
run() { o=$(TMO=180 $HERE/pd_remote.sh $1 "bash $S $2" | grep -E "left|force"); echo "$1: $o"; echo "$o" | grep -q "left: 0" || rc=1; }
case $W in prefill|all) run prefill server ;; esac
case $W in decode) run decode server ;; all) run decode all ;; balancer) run decode balancer ;; esac
exit $rc
