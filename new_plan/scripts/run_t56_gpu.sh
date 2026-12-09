#!/usr/bin/env bash
# T5/T6 part 2 (GPU): DeepSeek-Prover on the new open goals, then the CPU part 3 as a user unit.
set -uo pipefail
cd "$(dirname "$0")/.."
D=/scratch/users/iacopog/leansteer/new_plan/scale_v2
(cd .. && HF_HUB_OFFLINE=1 PYTHONPATH=. /home/iacopog/miniconda3/envs/bmuq/bin/python -m leansteer.cli prove-custom-gen -c configs/context.yaml --run-name flp_scale_v2 --ext flp_t56 --models goedel --set prove.gpu_memory_utilization=0.85 prove.n_samples=4) || echo "prover failed"
echo "T56 PROVER DONE $(date)"
systemd-run --user --unit=flp-t56-cpu3 --working-directory=$PWD bash -c "bash scripts/run_t56_cpu3.sh > $D/t56_cpu3.log 2>&1"
