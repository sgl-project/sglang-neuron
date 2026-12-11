#!/bin/bash
# hang_capture.sh <outdir> <script-pattern>: the hung state before a kill -- per physical core execution counters
# (sysfs, two snapshots 15 s apart), py-spy of every worker whose command line matches "python.*<pattern>" (PYSPY: the
# binary, default on PATH), neuron-ls, the launch trace files (/dev/shm/dsv41pf_trace_r*.txt, DSV41PF_TRACE=1).
O=$1; PAT=$2; mkdir -p $O
HERE=$(cd "$(dirname "$0")" && pwd)
snap() { for d in /sys/devices/virtual/neuron_device/neuron*; do n=${d##*neuron}; for c in $d/neuron_core*; do k=${c##*neuron_core}
  s=$c/stats/application; echo "$n $k inf=$(cat $s/other_info/inference_count 2>/dev/null) ok=$(cat $s/status/success/total 2>/dev/null) fail=$(cat $s/status/failure/total 2>/dev/null) sem=$(cat $s/status/execute_sw_semaphore_error/total 2>/dev/null) cc=$(cat $s/status/hw_collectives_error/total 2>/dev/null) inval=$(cat $s/status/invalid_error/total 2>/dev/null) t=$(cat $s/other_info/nc_time_in_use 2>/dev/null)"; done; done | sort -n -k1 -k2; }
snap > $O/sysfs_a.txt; bash $HERE/hbm_snap.sh > $O/hbm.txt; cp /dev/shm/dsv41pf_trace_r*.txt $O/ 2>/dev/null
/opt/aws/neuron/bin/neuron-ls > $O/neuron_ls.txt 2>&1
PS=${PYSPY:-$(command -v py-spy)}
if [ -n "$PS" ]; then
  for p in $(pgrep -f "python.*$PAT" ); do
    r=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^RANK=//p'); [ -z "$r" ] && continue
    timeout 40 sudo -n env PYTHONPATH=$(dirname $(dirname $PS)) $PS dump --pid $p > $O/pyspy_r$r.txt 2>&1 &
  done; wait
fi
sleep 15; snap > $O/sysfs_b.txt
echo CAPTURED $O $(ls $O | wc -l) files
