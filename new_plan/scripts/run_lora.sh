#!/usr/bin/env bash
# usage: run_lora.sh BASE [N_TRAIN_PROBLEMS...]   (no N = all training problems, then the listed learning-curve points)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; B=$1; shift
for N in all "$@"; do
  $PY -c "
import logging; logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
from flp import build, lora
c = build.load_cfg('configs/scale_v2.yaml')
n = None if '$N' == 'all' else int('$N')
print(lora.train_lora(c, '$B', n_train=n))" || echo "FAILED $B $N"
done
echo "LORA $B DONE $(date)"
