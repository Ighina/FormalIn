#!/usr/bin/env bash
# Scale step, GPU part 1: DeepSeek-Prover-V2 on the open goals (4 samples per goal).
set -uo pipefail
cd "$(dirname "$0")/.."
D=/scratch/users/iacopog/leansteer/new_plan/scale_v2
until grep -q "SCALE CPU1 DONE" $D/cpu.log 2>/dev/null; do sleep 120; done
(cd .. && HF_HUB_OFFLINE=1 PYTHONPATH=. /home/iacopog/miniconda3/envs/bmuq/bin/python -m leansteer.cli prove-custom-gen -c configs/context.yaml --run-name flp_scale_v2 --ext flp --models goedel --set prove.gpu_memory_utilization=0.85 prove.n_samples=4) && touch $D/PROVER_DONE
echo "SCALE GPU1 DONE $(date)"
