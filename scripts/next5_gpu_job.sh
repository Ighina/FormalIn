#!/usr/bin/env bash
# Fair second dataset for the sycophancy gate (2026-11-25): natural, human-annotated errors from ProcessBench
# (`processbench_err`, no language model in labels or selection).  Two cards.
#   gen3   goedel, stepfun, kimina pipelines in parallel
#   aux    herald pipeline in the background; four judges; prover; evaluation
# Pipeline = ext-collect -> ext-signals (greedy with confidence + 4 samples) -> statement-only confidence.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; L=/scratch/users/iacopog/leansteer/logs
MODELS="goedel kimina herald stepfun"; C="$PY -m leansteer.cli"; D=processbench_err; E=$R/ext_$D
run() { for a in 1 2 3 4 5; do "$@" && return 0; echo "[retry] attempt $a failed: $* ($(date))"; sleep 240; done; echo "[FAILED] $*"; return 1; }
pipeline() {
  M=$1; BS=24; [ "$M" = herald ] && BS=12
  run $C ext-collect -c $CFG --ext $D --models $M --set collect.batch_size=32
  run $C ext-signals -c $CFG --ext $D --models $M --set holdout.batch_size=$BS
  cp -n $E/$M/signals/generations.jsonl $E/$M/generations.jsonl
  run $C rescore -c $CFG --ext $D --models $M
  touch $R/N5_GEN_DONE_$M; echo "N5 PIPELINE $M DONE $(date)"
}
case $1 in
  gen3)
    for M in goedel stepfun kimina; do pipeline $M > $L/n5_gen_$M.log 2>&1 & done
    wait; echo "N5 GEN3 DONE $(date)" ;;
  aux)
    pipeline herald > $L/n5_gen_herald.log 2>&1 &
    $C judge-prep -c $CFG --models $MODELS --set holdout.n_pairs=1500
    for J in "Qwen/Qwen2.5-7B-Instruct qwen7b" "meta-llama/Llama-3.1-8B-Instruct llama8b" "google/gemma-3-12b-it gemma12b" "Qwen/Qwen2.5-14B-Instruct qwen14b"; do
      set -- $J; $PYV scripts/judge_steps.py $1 $2 0.4 $R $D
    done
    N=$($PY -c "import json; print(sum(1 for _ in open('$R/judge/$D.input.jsonl')))")
    for M in $MODELS; do
      until [ -f $E/$M/signals/generations.jsonl ] && [ "$(wc -l < $E/$M/signals/generations.jsonl)" -ge "$N" ]; do sleep 120; done
      cp -n $E/$M/signals/generations.jsonl $E/$M/generations.jsonl
    done
    $PYV -m leansteer.cli ext-prove-gen -c $CFG --ext $D --models $MODELS --set prove.gpu_memory_utilization=0.5
    $PY -m leansteer.cli ext-prove-verify -c $CFG --ext $D --models $MODELS --set prove.lean_workers=32
    touch $R/N5_PROVE_DONE
    for M in $MODELS; do until [ -f $R/N5_GEN_DONE_$M ]; do sleep 120; done; done
    $C ext-eval -c $CFG --ext $D --models $MODELS > /dev/null
    $C ext-syc -c $CFG --ext $D --models $MODELS
    touch $R/N5_DONE; echo "N5 DONE $(date)"
    wait ;;
esac
