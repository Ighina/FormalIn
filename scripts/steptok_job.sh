#!/usr/bin/env bash
# Step-token patching + steering on the selected probe's 64 falsity heads for one model.  Usage: steptok_job.sh <model>
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONPATH=. NUMPY_MADVISE_HUGEPAGE=0 TOKENIZERS_PARALLELISM=false TMPDIR=/scratch/users/iacopog/tmp
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
$PY -m leansteer.run.steptok patch --model $1 || exit 1
$PY -m leansteer.run.steptok steer --model $1 || exit 1
echo "STEPTOK DONE $1 $(date)"
