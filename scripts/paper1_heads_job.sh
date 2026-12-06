#!/usr/bin/env bash
# Paper TODO T1: attention-head activations for the bare-step run (af_v1), so the premise ablation can use the
# selected probe (top-64 step-mean heads + MLP).  One card; forward passes only.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=8 NUMPY_MADVISE_HUGEPAGE=0
R=/scratch/users/iacopog/leansteer/runs/af_v1
for M in goedel kimina herald stepfun; do
  $PY -m leansteer.cli collect-heads -c configs/default.yaml --models $M --set heads.batch_size=32 || echo "FAILED $M"
done
touch $R/PAPER1_HEADS_DONE; echo "PAPER1 HEADS DONE $(date)"
