#!/usr/bin/env bash
# GPU part of the pilot: neural proof search for what the deterministic search left open (every proof is re-checked
# by Lean), final certificates, activations for the four autoformalizers, probes, report.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. PATH=$HOME/.elan/bin:$PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
CFG=${1:-configs/pilot.yaml}; D=/scratch/users/iacopog/leansteer/new_plan/pilot_v1
until grep -q "CPU STAGES DONE" $D/cpu_stages.log 2>/dev/null; do sleep 60; done
(cd .. && PYTHONPATH=. $PYV -m leansteer.cli prove-custom-gen -c configs/context.yaml --run-name flp_pilot_v1 --ext flp --models goedel --set prove.gpu_memory_utilization=0.85) || exit 1
for S in prover-import finalize extract; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
$PY -c "
from flp import build, probes; import json
print(json.dumps(probes.modernbert(build.load_cfg('$CFG')), default=float))" || echo "modernbert baseline failed"
for S in probe report; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
echo "GPU STAGES DONE $(date)"
