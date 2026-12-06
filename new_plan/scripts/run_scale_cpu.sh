#!/usr/bin/env bash
# Scale step, CPU part 1: sample, perturb, compile, deterministic certificates, export open goals for DeepSeek-Prover,
# then the Claude prover on unproved originals (perturbed statements follow after the DeepSeek round).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. PATH=$HOME/.local/bin:$HOME/.elan/bin:$PATH
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=configs/scale_v2.yaml
for S in prepare generate elaborate certify-cheap certify-components prover-export; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
echo "SCALE CPU1 DONE $(date)"
echo "== agentic originals $(date)"; $PY -m flp.cli agentic --config $CFG --which originals
echo "SCALE AGENTIC ORIGINALS DONE $(date)"
