#!/usr/bin/env bash
# A general model as the encoder (2026-12-06): Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct (the judges) through the same activation pipeline (GPU part).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=configs/pilot.yaml
for S in extract extract-heads extract-heads-lean-only extract-positions; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG --models qwen7b_general llama8b_general || exit 1; done
echo "GENERAL ENCODERS GPU DONE $(date)"
