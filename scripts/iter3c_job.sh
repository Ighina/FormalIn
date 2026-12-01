#!/usr/bin/env bash
# Repairs to the own-formalization run (2026-12-01): StepFun regenerated with its full token budget; equivalence
# labels recomputed with the stricter "elaborates" test; prover on the new statements; judges; evaluation.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; MODELS="goedel kimina herald stepfun"
rm -rf $R/verif_own/stepfun
$PY -m leansteer.cli verif-gen -c $CFG --models stepfun --set verif.max_new_tokens=2048 --set verif.gen_batch_size=4
$PY -m leansteer.cli verif-own-label -c $CFG --models $MODELS --set equiv.workers=32
$PY -m leansteer.cli verif-own-judge-prep -c $CFG --models $MODELS
for J in "Qwen/Qwen2.5-7B-Instruct qwen7b" "meta-llama/Llama-3.1-8B-Instruct llama8b" "Qwen/Qwen2.5-14B-Instruct qwen14b"; do
  set -- $J; for M in $MODELS; do $PYV scripts/judge_formalization.py $1 $2 0.85 $R verif_own_$M; done
done
$PYV -m leansteer.cli prove-custom-gen -c $CFG --ext verif_own --models $MODELS --set prove.gpu_memory_utilization=0.85
$PY -m leansteer.cli prove-custom-verify -c $CFG --ext verif_own --models $MODELS --set prove.lean_workers=32
$PY -m leansteer.cli verif-own-eval -c $CFG --models $MODELS
touch $R/VERIF_OWN2_DONE; echo "ITER3C DONE $(date)"
