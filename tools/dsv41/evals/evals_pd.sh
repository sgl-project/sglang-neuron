#!/bin/bash
# evals_pd.sh <outdir> [url] (any machine that reaches the balancer): the accuracy suite through the PD front end
# (default http://$DECODE_IP:8000/v1): GSM8K (1319) / MMLU-Pro (1000, seed 0) / AIME 2025 (30) greedy no-think at 16
# concurrent, then AIME x8 sampled (T 0.9, top_p 1.0). Start the pair with real acceptance (pd/fresh_pd.sh, AL=0).
# EVALDATA: the directory with gsm8k.json, mmlupro1000.json, aime2025.json (not in the repo). PY: a python with
# aiohttp. REF: a reference run's directory (e.g. the previous release) -> item-level comparison in <outdir>/compare.md.
O=${1:?outdir}
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/../pd/load_env.sh || exit 1
[ -n "${2:-}" ] || pd_require DECODE_IP || exit 1
pd_require EVALDATA || exit 1
U=${2:-http://$DECODE_IP:8000/v1}
export EVALDATA PY=${PY:-python3} MODEL=${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash}
mkdir -p $O
bash $HERE/run_evals.sh $U $O
$PY $HERE/eval_acc.py --url $U --model $MODEL --task aime --data $EVALDATA/aime2025.json \
  --out $O/aime_x8.jsonl --conc 16 --temperature 0.9 --top-p 1.0 --repeat 8 > $O/aime_x8.log 2>&1
tail -1 $O/aime_x8.log
if [ -n "${REF:-}" ]; then
  { $PY $HERE/compare_evals.py $REF $O reference this-run
    [ -f $REF/aime_x8.jsonl ] && $PY $HERE/compare_sampled.py $REF/aime_x8.jsonl $O/aime_x8.jsonl reference this-run
  } > $O/compare.md 2>&1
  cat $O/compare.md
fi
echo EXIT=0
