#!/usr/bin/env bash
# Size-matched judges: the autoformalizers are 7-8B models, the first judges were 12-14B.
set -uo pipefail
cd "$(dirname "$0")/.."
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=.
R=/scratch/users/iacopog/leansteer/runs/af_ctx; U=${1:-0.4}
$PYV scripts/judge_steps.py Qwen/Qwen2.5-7B-Instruct qwen7b $U $R bench_holdout prm800k_claims
$PYV scripts/judge_steps.py meta-llama/Llama-3.1-8B-Instruct llama8b $U $R bench_holdout prm800k_claims
touch $R/N3_JUDGE_DONE; echo "N3 JUDGE DONE $(date)"
