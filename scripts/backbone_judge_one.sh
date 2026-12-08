#!/bin/bash
# One backbone judge on its own card.  Usage: backbone_judge_one.sh <hf id> <tag>
cd /home/iacopog/LeanSteer/.claude/worktrees/acl-paper
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 TMPDIR=/scratch/users/iacopog/tmp
R=/scratch/users/iacopog/leansteer/runs/af_ctx
/home/iacopog/miniconda3/envs/bmuq/bin/python scripts/judge_steps_backbone.py "$1" "$2" 0.85 $R bench_test bench_holdout > $R/judge/log_$2.txt 2>&1
echo "DONE $2 rc=$? $(date)"
