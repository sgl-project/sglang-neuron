#!/bin/bash
# gate_devbox.sh [stage ...] (one trn2 node, 64 ranks; ~1 h with a warm compile cache): the prefill release gates from
# this checkout, the stages cp_split11 was accepted with. Default: all, in this order; stops at the first failure.
#   bitwise   dev_full.py on the 16 gate prompts with window dumps (DEVFULL_WDUMP), then b2_cmp.py against the release
#             build's dumps in $REF_WDIR (required: the cp_split11 dumps of the same prompts on this machine). The clean
#             checkout must be BITWISE 16/16.
#   boundary  boundary_suite.py, the release gate cells (BS_ACC=1: hit at 1M n=4097, turns, batch, recompute, trace): 24/24 PASS
#   final     prof_final.py, cached finals at 2K / 105K / 1M (release dev-box medians: ~0.27 / 0.29 / 0.51 s)
#   cold      prof_prefill.py, a cold 105K prefill (~3.6 s)
#   stress    stress_cold.py, N=300 dense ~100K colds: EXIT=0 and no runtime hang report
# DEVPF, HOLDERS_IGNORE, HOLDERS_WAIT_S and the site paths: run_devbox.sh's header (pd.env).
# Node-local inputs, not in the repo, under $DSV41_TESTDATA (pd.env): long.txt (the long test text) and refout/full
# (the gate prompts' reference outputs, weight-derived: made on the node by ref/ref_pf.py; tools/dsv41/README.md).
HERE=$(cd "$(dirname "$0")" && pwd); RUN=$HERE/run_devbox.sh
source $HERE/../pd/load_env.sh && pd_require DEVPF || exit 1
P=$DEVPF; R=$P/runs; mkdir -p $R
NM=${NAMES:-agx20k,aime24,aime28,aime29,code,fr,long20k,p127,p128,p129,p18,p64,p7,qa,r1501,r301}
st() { n=$1; shift; echo "$(date -u +%T) start $n"; $RUN $n "$@" > /dev/null; e=$(grep -a EXIT= $R/$n.log | tail -1); echo "$(date -u +%T) end $n $e"; [ "$e" = "EXIT=0" ] || { echo "GATE_FAILED $n $e ($R/$n.log)"; exit 1; }; }
for s in ${@:-bitwise boundary final cold stress}; do
  case $s in
    bitwise)
      : ${REF_WDIR:?set REF_WDIR, the directory of the release build wdump files}
      mkdir -p $R/clean_w; st clean_a "tests_cp/dev_full.py --names $NM --tail 128 --repeat 1" DEVFULL_WDUMP=$NM DEVFULL_WDIR=$R/clean_w
      ( source $HERE/../pd/node_env.sh prefill || exit 1; TORCH_DEVICE_BACKEND_AUTOLOAD=0 python $HERE/b2_cmp.py $REF_WDIR $R/clean_w ) > $R/clean_bitwise.txt 2>&1 \
        || { echo "GATE_FAILED not bitwise ($R/clean_bitwise.txt)"; exit 1; }
      echo "$(date -u +%T) bitwise $(grep -c BITWISE $R/clean_bitwise.txt)/$(grep -c B2CMP $R/clean_bitwise.txt)" ;;
    boundary) st clean_bs tests_cp/boundary_suite.py BS_ACC=1 SUITE=hit,turns,batch,recompute,trace HPTS=1040384 NS=4097 ;;
    final) st clean_b tests_cp/prof_final.py CASES=512:2312,104960:106760,1038336:1040136 HINT=1 ;;
    cold) st clean_c tests_cp/prof_prefill.py PS=104960 ;;
    stress) st clean_s tests_cp/stress_cold.py N=300 P=100000 ;;
    *) echo "stage: bitwise | boundary | final | cold | stress"; exit 2 ;;
  esac
done
echo GATE_DONE
