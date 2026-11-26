#!/usr/bin/env bash
# Faithfulness labels beyond "false input, proved output" (2026-11-26):
#   ProofNetVerif  teacher-forced activations for the four autoformalizers, judges, ModernBERT, evaluation
#   vacuity        prover on the contradictory-hypotheses / unneeded-hypotheses variants of proved held-out formalizations
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; MODELS="goedel kimina herald stepfun"; C="$PY -m leansteer.cli"
for M in $MODELS; do $C verif-collect -c $CFG --models $M; done
$C verif-modernbert -c $CFG --models $MODELS
for J in "Qwen/Qwen2.5-7B-Instruct qwen7b" "meta-llama/Llama-3.1-8B-Instruct llama8b" "google/gemma-3-12b-it gemma12b" "Qwen/Qwen2.5-14B-Instruct qwen14b"; do
  set -- $J; $PYV scripts/judge_formalization.py $1 $2 0.35 $R
done
$C verif-eval -c $CFG --models $MODELS
touch $R/VERIF_DONE
$PYV -m leansteer.cli prove-custom-gen -c $CFG --ext vacuity --models $MODELS --set prove.gpu_memory_utilization=0.4
$PY -m leansteer.cli prove-custom-verify -c $CFG --ext vacuity --models $MODELS --set prove.lean_workers=32
$C vacuity-eval -c $CFG --models $MODELS
touch $R/VACUITY_DONE; echo "ITER3 DONE $(date)"
