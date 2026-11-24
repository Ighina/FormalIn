#!/usr/bin/env bash
# Herald activation patching (its generations run to the token cap, so continuations are cut after the first theorem),
# then the patching evaluation for all four models.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -m leansteer.cli patch -c configs/context.yaml --models herald
$PY -m leansteer.cli patch-eval -c configs/context.yaml --models goedel kimina herald stepfun
touch /scratch/users/iacopog/leansteer/runs/af_ctx/HERALD_PATCH_DONE; echo "HERALD PATCH DONE $(date)"
