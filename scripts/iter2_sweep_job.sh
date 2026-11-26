#!/usr/bin/env bash
# Iteration 2 probing sweep; the MLPs train on the GPU, logistic regressions on CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=2
/home/iacopog/miniconda3/envs/leansteer/bin/python -m leansteer.cli sweep -c configs/context.yaml --models goedel kimina herald stepfun --set sweep.n_jobs=32
touch /scratch/users/iacopog/leansteer/runs/af_ctx/SWEEP_DONE; echo "SWEEP DONE $(date)"
