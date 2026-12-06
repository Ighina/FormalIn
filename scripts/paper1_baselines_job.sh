#!/usr/bin/env bash
# Paper TODOs T5/T6: judge prompt-sensitivity (two extra wordings, size-matched judges, benchmark test + fresh
# held-out sets), then ModernBERT robustness on the global split: training seeds 1 and 2 at the selected
# setting (lr 3e-5, 5 epochs; seed 0 exists) and a longer schedule (10 epochs, seed 0).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=8 NUMPY_MADVISE_HUGEPAGE=0
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; MODELS="goedel kimina herald stepfun"
$PYV scripts/judge_steps_variants.py Qwen/Qwen2.5-7B-Instruct qwen7b 0.85 $R bench_test bench_holdout
$PYV scripts/judge_steps_variants.py meta-llama/Llama-3.1-8B-Instruct llama8b 0.85 $R bench_test bench_holdout
touch $R/PAPER1_JUDGE_DONE
TASKS="sycophancy perturbed_detect proved proved_strict"
for S in 1 2; do
  for M in $MODELS; do
    $PY -m leansteer.cli modernbert-global -c $CFG --models $M --tasks $TASKS --set modernbert.lr=3e-5 modernbert.epochs=5 modernbert.seed=$S
  done
done
for M in $MODELS; do
  $PY -m leansteer.cli modernbert-global -c $CFG --models $M --tasks $TASKS --set modernbert.lr=3e-5 modernbert.epochs=10
done
touch $R/PAPER1_MB_DONE; echo "PAPER1 BASELINES DONE $(date)"
