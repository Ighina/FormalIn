#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=32
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=configs/scale_v2.yaml
$PY -c "
from flp import build, poscontrols, judges; import json
c = build.load_cfg('$CFG')
print(json.dumps(judges.evaluate(c))); print(json.dumps(judges.probe_vs_judge(c)))
print(json.dumps(poscontrols.run(c)))
" || echo "FAILED judges/poscontrols"
$PY -m flp.cli position-sweep --config $CFG || echo "FAILED position-sweep"
$PY -m flp.cli report --config $CFG || echo "FAILED report"
echo "SCALE EVAL2 DONE $(date)"
