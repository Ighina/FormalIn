#!/usr/bin/env bash
# validate_perturbations -> flp.cli elaborate certify-cheap prover-export   (usage: scripts/validate_perturbations.sh [config])
cd "$(dirname "$0")/.." && export PYTHONPATH=.:.. PATH=$HOME/.elan/bin:$PATH
for S in elaborate certify-cheap prover-export; do /home/iacopog/miniconda3/envs/leansteer/bin/python -m flp.cli $S --config ${1:-configs/pilot.yaml} || exit 1; done
