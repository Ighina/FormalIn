#!/usr/bin/env bash
# Prove the statements produced by step-token steering (all models with steer.jsonl so far; resumable).
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/scratch/datasets/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 \
       NUMPY_MADVISE_HUGEPAGE=0 TMPDIR=/scratch/users/iacopog/tmp VLLM_ENABLE_V1_MULTIPROCESSING=0
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
CFG=configs/context.yaml
$PY -m leansteer.run.steptok statements || exit 1
$PYV -m leansteer.cli prove-custom-gen -c $CFG --ext steptok_prove --set prove.gpu_memory_utilization=${1:-0.5} || exit 1
$PY -m leansteer.cli prove-custom-verify -c $CFG --ext steptok_prove --set prove.lean_workers=48 || exit 1
echo "STEPTOK PROVE DONE $(date)"
