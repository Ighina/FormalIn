#!/usr/bin/env bash
# Probe sweep (2026-12-03): attention-head activations for the four models, then MLP / multi-layer / head sweep with
# one configuration chosen on validation and shared by all models.  Waits for the final dataset rebuild.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. PATH=$HOME/.elan/bin:$PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=${1:-configs/pilot.yaml}; D=/scratch/users/iacopog/leansteer/new_plan/pilot_v1
until grep -q "REFRESH DONE" $D/refresh2.log 2>/dev/null; do sleep 60; done
for S in extract-heads sweep; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
echo "SWEEP DONE $(date)"
