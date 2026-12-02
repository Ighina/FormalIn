#!/usr/bin/env bash
# extract_activations -> flp.cli extract   (usage: scripts/extract_activations.sh [config])
cd "$(dirname "$0")/.." && export PYTHONPATH=.:.. PATH=$HOME/.elan/bin:$PATH
for S in extract; do /home/iacopog/miniconda3/envs/leansteer/bin/python -m flp.cli $S --config ${1:-configs/pilot.yaml} || exit 1; done
