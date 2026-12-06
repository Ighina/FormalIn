#!/usr/bin/env bash
# Scale step, CPU part 2: import prover proofs, Claude prover on perturbed statements, assemble the dataset, then
# hand over to the GPU for activations and the sweep.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. PATH=$HOME/.local/bin:$HOME/.elan/bin:$PATH
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=configs/scale_v2.yaml; D=/scratch/users/iacopog/leansteer/new_plan/scale_v2
until [ -f $D/PROVER_DONE ] && grep -q "SCALE AGENTIC ORIGINALS DONE" $D/cpu.log 2>/dev/null; do sleep 300; done
for S in prover-import finalize; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
echo "== agentic perturbed $(date)"; $PY -m flp.cli agentic --config $CFG --which perturbed
for S in finalize; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
touch $D/DATASET_DONE; echo "SCALE CPU2 DONE $(date)"
gpuq submit -g 1 --name flp-scale-acts --detach -- bash scripts/run_scale_gpu2.sh
