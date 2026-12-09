#!/usr/bin/env bash
# NLA E1 for one model: verbalize every test row (premise run) at three anchors with the frozen released AV (K=8),
# then blind-score each explanation with Qwen2.5-14B-Instruct (sees only the explanation).  Usage: nla_e1_job.sh <model>
set -uo pipefail
cd "$(dirname "$0")/.."
M=$1
VPY=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 TMPDIR=/scratch/users/iacopog/tmp
D=/scratch/users/iacopog/leansteer/runs/af_ctx/nla
F=($D/vec_ctx_${M}_step_last.npy $D/vec_ctx_${M}_step_mean.npy $D/vec_ctx_${M}_prompt_last.npy)
$VPY scripts/nla_verbalize.py --vectors "${F[@]}" --n 8 --gpu-util 0.85 || exit 1
$VPY scripts/nla_score.py Qwen/Qwen2.5-14B-Instruct q14 0.85 "${F[@]/%.npy/.nla.jsonl}" || exit 1
echo "NLA E1 DONE $M $(date)"
