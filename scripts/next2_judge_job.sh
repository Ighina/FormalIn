#!/usr/bin/env bash
# Judge baselines, rerun: Qwen2.5-32B has no weights in the shared cache and Gemma ran out of its memory share in
# scripts/next2_gpu_job.sh.  Usage: next2_judge_job.sh [gpu_util]
set -uo pipefail
cd "$(dirname "$0")/.."
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=.
R=/scratch/users/iacopog/leansteer/runs/af_ctx; U=${1:-0.75}
$PYV scripts/judge_steps.py Qwen/Qwen2.5-14B-Instruct qwen14b $U $R bench_holdout prm800k_claims
$PYV scripts/judge_steps.py google/gemma-3-12b-it gemma12b $U $R bench_holdout
touch $R/N2_JUDGE2_DONE; echo "N2 JUDGE DONE $(date)"
