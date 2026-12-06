#!/usr/bin/env bash
# Scale step, GPU part 2: activations for the four autoformalizers (residual, heads, Lean-only heads, read positions)
# and the shared-configuration sweep.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=configs/scale_v2.yaml; D=/scratch/users/iacopog/leansteer/new_plan/scale_v2
for S in extract extract-heads extract-heads-lean-only extract-positions sweep; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
touch $D/ACTS_DONE; echo "SCALE GPU2 DONE $(date)"
systemd-run --user --unit=flp-scale-eval --working-directory=$PWD bash -c "bash scripts/run_scale_eval.sh > $D/eval.log 2>&1"
