#!/usr/bin/env bash
# train_probes -> flp.cli probe   (usage: scripts/train_probes.sh [config])
cd "$(dirname "$0")/.." && export PYTHONPATH=.:.. PATH=$HOME/.elan/bin:$PATH
for S in probe; do /home/iacopog/miniconda3/envs/leansteer/bin/python -m flp.cli $S --config ${1:-configs/pilot.yaml} || exit 1; done
