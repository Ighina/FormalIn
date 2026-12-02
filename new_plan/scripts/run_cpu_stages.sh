#!/usr/bin/env bash
# CPU part of the pilot: sample, perturb, compile, deterministic certificates, export what is left for the prover.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. PATH=$HOME/.elan/bin:$PATH
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
CFG=${1:-configs/pilot.yaml}
for S in ${STAGES:-prepare generate elaborate certify-cheap prover-export}; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
echo "CPU STAGES DONE $(date)"
