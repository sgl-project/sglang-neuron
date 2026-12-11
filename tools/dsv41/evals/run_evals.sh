#!/bin/bash
# run_evals.sh <url> <outdir> (env MODEL: the served model name, EVALDATA, PY): GSM8K (1319), MMLU-Pro (1000, seed 0), AIME 2025 (30); greedy, no_think, 16 concurrent.
U=$1; O=$2; D=${EVALDATA:?set EVALDATA}; PY=${PY:-python3}; H=$(dirname "$(readlink -f "$0")")
mkdir -p $O
for t in gsm8k:gsm8k.json mmlupro:mmlupro1000.json aime:aime2025.json; do
  task=${t%%:*}; data=${t##*:}
  echo "=== $task $(date -u +%T)"
  $PY $H/eval_acc.py --url $U ${MODEL:+--model $MODEL} --task $task --data $D/$data --out $O/$task.jsonl --conc 16 > $O/$task.log 2>&1
  tail -1 $O/$task.log
done
echo "=== all done $(date -u +%T)"
