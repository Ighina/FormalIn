#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/scratch/datasets/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TMPDIR=/scratch/users/iacopog/tmp
/home/iacopog/miniconda3/envs/bmuq/bin/python scripts/lora_judge.py /scratch/users/iacopog/leansteer/runs/af_ctx bench_test bench_holdout prm800k_claims processbench_err recipe2
