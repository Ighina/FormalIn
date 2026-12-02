#!/usr/bin/env bash
# evaluate_probes -> flp.cli report   (usage: scripts/evaluate_probes.sh [config])
cd "$(dirname "$0")/.." && export PYTHONPATH=.:.. PATH=$HOME/.elan/bin:$PATH
for S in report; do /home/iacopog/miniconda3/envs/leansteer/bin/python -m flp.cli $S --config ${1:-configs/pilot.yaml} || exit 1; done
