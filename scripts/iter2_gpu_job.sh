#!/usr/bin/env bash
# Iteration 2 baselines on the shared (global) split: ModernBERT with two learning rates (chosen on validation,
# shared by all autoformalizers) and the two same-size judges on every held-out step.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=8
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; MODELS="goedel kimina herald stepfun"
$PYV scripts/judge_steps.py Qwen/Qwen2.5-7B-Instruct qwen7b 0.3 $R bench_test
$PYV scripts/judge_steps.py meta-llama/Llama-3.1-8B-Instruct llama8b 0.3 $R bench_test
touch $R/ITER2_JUDGE_DONE
for LR in 3e-5 6e-5 1.5e-5; do
  for M in $MODELS; do
    $PY -m leansteer.cli modernbert-global -c $CFG --models $M --tasks sycophancy perturbed_detect proved proved_strict --set modernbert.lr=$LR modernbert.epochs=5
  done
  touch $R/ITER2_MB_DONE_$LR
done
touch $R/ITER2_GPU_DONE; echo "ITER2 GPU DONE $(date)"
