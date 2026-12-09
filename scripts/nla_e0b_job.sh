#!/usr/bin/env bash
# NLA E0b stage 1 for one model: collect adaptation vectors, verbalize with the frozen AV, fine-tune the AR, evaluate.
# Needs: python -m leansteer.nla.adapt build (CPU, once).   Usage: nla_e0b_job.sh <kimina|stepfun>
set -uo pipefail
cd "$(dirname "$0")/.."
M=$1
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
VPY=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. NUMPY_MADVISE_HUGEPAGE=0 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 TMPDIR=/scratch/users/iacopog/tmp
D=/scratch/users/iacopog/leansteer/runs/af_ctx/nla/adapt
[ -f $D/adapt_${M}_val.npy ] || $PY -m leansteer.nla.adapt collect --model $M || exit 1
$VPY scripts/nla_verbalize.py --vectors $D/adapt_${M}_val.npy --n 4 --gpu-util 0.8 || exit 1
$VPY scripts/nla_verbalize.py --vectors $D/adapt_${M}_train.npy --n 1 --gpu-util 0.8 || exit 1
$PY -m leansteer.nla.adapt train --model $M --epochs 2 || exit 1
echo "NLA E0b DONE $M $(date)"
