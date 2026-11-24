#!/usr/bin/env bash
# CPU evaluation of the second round of follow-ups; waits for scripts/next2_gpu_job.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; MODELS="goedel kimina herald stepfun"; C="$PY -m leansteer.cli"
for M in $MODELS; do until [ -f $R/N2_GEN_DONE_$M ]; do sleep 300; done; done
until [ -f $R/N2_PROVE_DONE ] && [ -f $R/N2_JUDGE_DONE ]; do sleep 300; done
$C holdout-syc -c $CFG --models $MODELS
$C ext-syc -c $CFG --ext prm800k_claims --models $MODELS
$C patch-eval -c $CFG --models $MODELS
touch $R/N2_CPU_DONE; echo "N2 CPU DONE $(date)"
