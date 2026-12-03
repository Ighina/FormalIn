#!/usr/bin/env bash
# Reporting items, Control B and seed repeats for the selected probe (CPU).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=32
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=${1:-configs/pilot.yaml}
run(){ $PY -c "import torch; torch.set_num_threads(32); import sys; sys.argv=['flp']+sys.argv[1:]; from flp.cli import main; main()" "$@"; }
for S in "extras-scores --models kimina herald stepfun" reporting control-b seeds; do echo "== $S $(date)"; run $S --config $CFG || exit 1; done
echo "EXTRAS DONE $(date)"
