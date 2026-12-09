#!/usr/bin/env bash
# Artefact control: StepFun activations one row at a time (no padding), then leak check and main comparisons on CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=configs/scale_v2_bs1.yaml
for S in extract extract-positions; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG --models stepfun || exit 1; done
echo "BS1 GPU DONE $(date)"
CUDA_VISIBLE_DEVICES= $PY -c "
from flp import build, matched, poscontrols; import json
c = build.load_cfg('$CFG')
print(json.dumps(matched.run(c, ['stepfun'])))
print(json.dumps(poscontrols.run(c, models=['stepfun'])))
"
echo "BS1 DONE $(date)"
