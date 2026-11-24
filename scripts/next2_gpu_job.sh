#!/usr/bin/env bash
# Second round of follow-ups on af_ctx (2026-11-24): twice as many held-out pairs, the gate comparison on PRM800K
# claims, a text-only judge baseline, Herald patching.  Two cards.
#   gen3   three model pipelines in parallel (goedel, stepfun, kimina)
#   aux    Herald's pipeline in the background; judges; Herald patching; then the prover over the new holdout rows
# A model pipeline = holdout-gen (1,500 pairs) -> statement-only confidence -> the same two steps on prm800k_claims.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; L=/scratch/users/iacopog/leansteer/logs
MODELS="goedel kimina herald stepfun"; C="$PY -m leansteer.cli"; NP=1500
run() { for a in 1 2 3 4 5; do "$@" && return 0; echo "[retry] attempt $a failed: $* ($(date))"; sleep 240; done; echo "[FAILED] $*"; return 1; }
pipeline() {
  M=$1; BS=24; [ "$M" = herald ] && BS=12; S="--set holdout.n_pairs=$NP holdout.batch_size=$BS"
  run $C holdout-gen -c $CFG --models $M $S
  run $C rescore -c $CFG --models $M $S
  run $C ext-signals -c $CFG --ext prm800k_claims --models $M $S
  run $C rescore -c $CFG --ext prm800k_claims --models $M $S
  touch $R/N2_GEN_DONE_$M; echo "N2 PIPELINE $M DONE $(date)"
}
case $1 in
  gen3)
    for M in goedel stepfun kimina; do pipeline $M > $L/n2_gen_$M.log 2>&1 & done
    wait; echo "N2 GEN3 DONE $(date)" ;;
  aux)
    pipeline herald > $L/n2_gen_herald.log 2>&1 &
    $C judge-prep -c $CFG --models $MODELS --set holdout.n_pairs=$NP
    $PYV scripts/judge_steps.py Qwen/Qwen2.5-32B-Instruct qwen32b 0.55 $R bench_holdout prm800k_claims
    $PYV scripts/judge_steps.py google/gemma-3-12b-it gemma12b 0.3 $R bench_holdout
    touch $R/N2_JUDGE_DONE
    run $C patch -c $CFG --models herald
    $C patch-eval -c $CFG --models $MODELS
    for M in $MODELS; do
      until [ -f $R/ext_bench_holdout/$M/generations.jsonl ] && [ "$(wc -l < $R/ext_bench_holdout/$M/generations.jsonl)" -ge $((2*NP)) ]; do sleep 120; done
    done
    G="--models $MODELS --set prove.gpu_memory_utilization=0.5"; W="--models $MODELS --set prove.lean_workers=32"
    $PYV -m leansteer.cli ext-prove-gen -c $CFG --ext bench_holdout $G; $PY -m leansteer.cli ext-prove-verify -c $CFG --ext bench_holdout $W
    touch $R/N2_PROVE_DONE; echo "N2 PROVE DONE $(date)"
    wait; echo "N2 AUX DONE $(date)" ;;
esac
