#!/usr/bin/env bash
# CPU follow-ups for the context run; for each model waits for scripts/context_model_job.sh to finish its probes.
# Usage: context_cpu_job.sh <model> [<model>...]
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx
for M in "$@"; do
  until [ -f $R/PROBES_DONE_$M ]; do sleep 120; done
  for ST in controls uncertainty abstain transfer baselines; do
    $PY -m leansteer.cli $ST -c $CFG --models $M
  done
  echo "CONTEXT CPU $M DONE $(date)"
done
echo "CONTEXT CPU JOB DONE $(date)"
