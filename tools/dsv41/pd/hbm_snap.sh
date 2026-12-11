#!/bin/bash
# hbm_snap.sh: per physical core device memory (GiB): total / tensors present / tensors peak / scratchpad present
g() { awk '{printf "%.2f", $1/2^30}' $1 2>/dev/null || echo NA; }
for d in /sys/devices/virtual/neuron_device/neuron*; do n=${d##*neuron}; for c in $d/neuron_core*; do k=${c##*neuron_core}; m=$c/stats/memory_usage/device_mem
  echo "$n $k $(g $m/total) $(g $m/tensors/present) $(g $m/tensors/peak) $(g $m/model_shared_scratchpad/present)"; done; done
