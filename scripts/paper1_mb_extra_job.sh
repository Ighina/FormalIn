#!/usr/bin/env bash
# Paper TODO T5, run beside paper1_baselines_job.sh on the same card (gpuq --devices): take the 10-epoch runs for
# Herald, Kimina and StepFun. The baselines job reaches its 10-epoch block only after all seed runs (~2.5 h), finds
# these summaries complete and skips them, so the two jobs never write the same summary file at the same time.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=8 NUMPY_MADVISE_HUGEPAGE=0
CFG=configs/context.yaml; TASKS="sycophancy perturbed_detect proved proved_strict"
for M in herald kimina stepfun; do
  $PY -m leansteer.cli modernbert-global -c $CFG --models $M --tasks $TASKS --set modernbert.lr=3e-5 modernbert.epochs=10
done
echo "PAPER1 MB EXTRA DONE $(date)"
