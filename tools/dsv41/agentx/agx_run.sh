#!/bin/bash
# agx_run.sh <name> [duration s=3600] [conc=16] (driver, background): one AgentX point on a FRESH pair, the release
# point configuration: golden AL 3.51, seed 0, no auto-truncate, HiCache ratio 8 (declared dram / hicache 780 GB),
# prefill policy shortest-prefill-first + aging 250, SGLANG_NEURON_HICACHE_STATS=1 (store / load logging only).
#   pd/fresh_pd.sh -> agx_watch.sh -> the InferenceX client of the AgentX harness -> agx_ix.py (InferenceX-format line)
# AGENTX_BENCH: the AgentX harness checkout (its client/point_env.sh, pinned InferenceX). RUNS: output root (default
# ./runs/agentx). AGX_PF_EXTRA / AGX_PD_EXTRA: extra prefill-only / both-node env (e.g. DSV41_PF_REQ_TIMES=1).
# Logs: $RUNS/<name>.{fresh,client,watch}.log, results $RUNS/results_<name>/.
# Ends AGX_RUN_DONE <name> (the watcher's last line says VALID or VOID) or AGX_RUN_FAILED. The release was measured at
# c16 only.
N=${1:?name}; DUR=${2:-3600}; C=${3:-16}
HERE=$(cd "$(dirname "$0")" && pwd); PD=$HERE/../pd
source $PD/load_env.sh && pd_require PREFILL_IP DECODE_IP MODEL_DIR AGENTX_BENCH || exit 1
AGX=$AGENTX_BENCH
RUNS=${RUNS:-$PWD/runs/agentx}; OUT=$RUNS/results_$N; mkdir -p $RUNS; rm -rf $OUT; mkdir -p $OUT
echo "$(date -u +%T) START $N duration $DUR conc $C"
AL=${AL:-3.51} HICACHE_RATIO=${HICACHE_RATIO:-8} PD_ENV="SGLANG_NEURON_HICACHE_STATS=1 ${AGX_PD_EXTRA:-}" PF_ENV="${AGX_PF_EXTRA:-}" \
  timeout 5400 $PD/fresh_pd.sh $N > $RUNS/$N.fresh.log 2>&1
grep -q "FRESH_PD_READY $N" $RUNS/$N.fresh.log || { echo "AGX_RUN_FAILED fresh pair: $(tail -1 $RUNS/$N.fresh.log)"; exit 1; }
echo "$(date -u +%T) READY $N"
curl -s -m 20 http://$PREFILL_IP:30000/metrics > $OUT/pf_metrics_start.txt
RUNS=$RUNS $HERE/agx_watch.sh $N > $RUNS/$N.watch.log 2>&1 &
ENV=$OUT/point_c$C.env
sed -e "s|@CONC@|$C|; s|@OUT@|$OUT|; s|@DEC@|$DECODE_IP|g; s|@PF@|$PREFILL_IP|g; s|@MODEL_DIR@|$MODEL_DIR|" $HERE/point_pd.env.template > $ENV
(
  source $AGX/client/point_env.sh
  load_point $ENV run
  [ "$DUR" -lt 3600 ] && env_vars=("${env_vars[@]/#DURATION=3600/DURATION=$DUR}")
  echo "agx_run $point CONC=$C DURATION=$DUR"
  cd "$ifx/inferencex-e2e"
  env "${env_vars[@]}" PYTHONSAFEPATH=1 PYTHONPATH="$ifx/inferencex-e2e" python3 -m infx.bench agentic
) > $RUNS/$N.client.log 2>&1
echo "EXIT=$?" >> $RUNS/$N.client.log
wait
curl -s -m 20 http://$PREFILL_IP:30000/metrics > $OUT/pf_metrics_end.txt
echo "$(date -u +%T) END $N: $(grep -a EXIT= $RUNS/$N.client.log | tail -1); $(grep -a "POINT V" $RUNS/$N.watch.log | tail -1)"
python3 $HERE/agx_ix.py $OUT
echo "AGX_RUN_DONE $N"
