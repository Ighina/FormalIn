#!/usr/bin/env bash
# T5 and T6 added to the scale run (2026-12-09), part 1 on CPU: generate (appending), compile, deterministic
# certificates, export open goals; then hand the prover to a GPU job.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. PATH=$HOME/.local/bin:$HOME/.elan/bin:$PATH
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=configs/scale_v2.yaml; D=/scratch/users/iacopog/leansteer/new_plan/scale_v2
cp $D/candidates.jsonl $D/candidates_before_t56.jsonl; cp $D/proofs.json $D/proofs_before_t56.json; cp $D/dataset.jsonl $D/dataset_before_t56.jsonl
for S in "generate --only T5 T6" elaborate "certify-cheap --only T5 T6" "certify-components --only T5 T6" "prover-export --which flp_t56 --only T5 T6"; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
echo "T56 CPU1 DONE $(date)"
gpuq submit -g 1 --name flp-t56-prover --detach -- bash scripts/run_t56_gpu.sh
