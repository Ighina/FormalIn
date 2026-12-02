#!/usr/bin/env bash
# generate_perturbations -> flp.cli generate   (usage: scripts/generate_perturbations.sh [config])
cd "$(dirname "$0")/.." && export PYTHONPATH=.:.. PATH=$HOME/.elan/bin:$PATH
for S in generate; do /home/iacopog/miniconda3/envs/leansteer/bin/python -m flp.cli $S --config ${1:-configs/pilot.yaml} || exit 1; done
