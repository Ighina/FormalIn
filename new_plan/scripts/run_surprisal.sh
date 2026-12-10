#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
$PY -c "
import logging, json; logging.basicConfig(level=logging.INFO)
from flp import build, surprisal
c = build.load_cfg('configs/scale_v2.yaml')
print(surprisal.extract(c)); print(json.dumps(surprisal.evaluate(c)))"
echo "SURPRISAL DONE $(date)"
