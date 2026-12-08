#!/bin/bash
# Four backbone judges side by side on one 140 GB card.
cd /home/iacopog/LeanSteer/.claude/worktrees/acl-paper
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 TMPDIR=/scratch/users/iacopog/tmp
R=/scratch/users/iacopog/leansteer/runs/af_ctx; PY=/home/iacopog/miniconda3/envs/bmuq/bin/python
i=0
for spec in Qwen/Qwen3-8B:bb_goedel deepseek-ai/DeepSeek-R1-Distill-Qwen-7B:bb_stepfun Qwen/Qwen2.5-Coder-7B-Instruct:bb_kimina deepseek-ai/DeepSeek-Prover-V1.5-Base:bb_herald; do
  m=${spec%%:*}; t=${spec##*:}
  ( sleep $((i*90)); $PY scripts/judge_steps_backbone.py $m $t 0.21 $R bench_test bench_holdout > $R/judge/log_$t.txt 2>&1; echo "DONE $t rc=$? $(date)" ) &
  i=$((i+1))
done
wait; echo "ALL BACKBONE JUDGES DONE $(date)"
