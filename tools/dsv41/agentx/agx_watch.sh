#!/bin/bash
# agx_watch.sh <run> (driver): watch one AgentX point of the pair started by pd/fresh_pd.sh <run>. One line per new
# event: client ERROR / Traceback / failed requests, prefill server exits / watchdog / hang captures (the restart loop
# would otherwise hide a mid-point restart), decode Tracebacks, and a stall (client log silent for STALL_MIN, 20 min).
# A prefill exit (PD_PREFILL_EXIT / PREFILL_WATCHDOG) or a decode Traceback VOIDS the point: the watcher writes
# $RUNS/results_<run>/VOID with the reason (the run is not a result even if the client finishes).
# Exits when the client log has EXIT= (prints the client's last lines and VALID / VOID), or after WATCH_MAX_S seconds
# (default 21600) with WATCH_TIMEOUT and the point VOID: it never waits forever on a client that died without EXIT=.
R=${1:?run}
HERE=$(cd "$(dirname "$0")" && pwd); PD=$HERE/../pd
source $PD/load_env.sh && pd_require PF_ROOT DEC_ROOT || exit 1
RUNS=${RUNS:-$PWD/runs/agentx}; L=$RUNS/$R.client.log; OUT=$RUNS/results_$R
PFL=$PF_ROOT/logs/pf_$R.log; DCL=$DEC_ROOT/logs/dec_$R.log
STALL=$(( ${STALL_MIN:-20} * 60 ))
WMAX=${WATCH_MAX_S:-21600}
pe=0; pf=0; pt=0; t0=$(date +%s); last=$(date +%s); size=0
void() { mkdir -p $OUT; echo "$(date -u +%FT%TZ) $*" >> $OUT/VOID; echo "VOID: $*"; }
while :; do
  e=$(grep -a -c -E "ERROR|Traceback|failed request|aborting|Aborting" $L 2>/dev/null)
  if [ "${e:-0}" -gt "$pe" ]; then grep -a -E "ERROR|Traceback|failed request|aborting|Aborting" $L | tail -n $((e - pe)) | cut -c1-200 | tail -3; pe=$e; fi
  f=$(TMO=60 $PD/pd_remote.sh prefill "grep -a -c 'PD_PREFILL_EXIT\|PREFILL_WATCHDOG\|Traceback (most recent call last)' $PFL" 2>/dev/null | grep -xE '[0-9]+')
  if [ "${f:-0}" -gt "$pf" ]; then
    m=$(TMO=60 $PD/pd_remote.sh prefill "grep -a 'PD_PREFILL_EXIT\|PREFILL_WATCHDOG\|captured' $PFL | tail -3 | cut -c1-200")
    echo "PREFILL exit/watchdog/traceback count $f ($(( ($(date +%s) - t0) / 60 )) min in): $m"
    void "prefill exit/watchdog: $m"; pf=$f
  fi
  dt=$(TMO=60 $PD/pd_remote.sh decode "grep -a -c 'Traceback (most recent call last)' $DCL" 2>/dev/null | grep -xE '[0-9]+')
  [ "${dt:-0}" -gt "$pt" ] && { echo "DECODE Traceback count $dt"; void "decode Traceback ($dt)"; pt=$dt; }
  s=$(stat -c %s $L 2>/dev/null || echo 0)
  if [ "$s" != "$size" ]; then size=$s; last=$(date +%s)
  elif [ $(( $(date +%s) - last )) -gt $STALL ]; then echo "STALL: client log silent for $(( ($(date +%s) - last) / 60 )) min"; last=$(date +%s); fi
  if grep -q "EXIT=" $L 2>/dev/null; then
    echo "CLIENT $(grep -a 'EXIT=\|Point complete\|ERROR: the InferenceX' $L | tail -3 | tr '\n' ' ')"
    [ -e $OUT/VOID ] && echo "POINT VOID: $(cat $OUT/VOID | tr '\n' ' ')" || echo "POINT VALID (no prefill exit / decode Traceback seen)"
    break
  fi
  if [ $(( $(date +%s) - t0 )) -ge $WMAX ]; then void "watcher timeout: no client EXIT= after $WMAX s"; echo "WATCH_TIMEOUT POINT VOID"; exit 3; fi
  sleep 60
done
