#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=32
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=configs/scale_v2.yaml
run(){ $PY -c "import torch; torch.set_num_threads(32); import sys; sys.argv=['flp']+sys.argv[1:]; from flp.cli import main; main()" "$@"; }
for S in probe lean-only-control extras-scores control-b reporting; do echo "== $S $(date)"; run $S --config $CFG || echo "FAILED $S"; done
$PY -c "
from flp import build, matched, poscontrols, judges; import json
c = build.load_cfg('$CFG')
print(json.dumps(matched.run(c))); print(json.dumps(judges.evaluate(c))); print(json.dumps(judges.probe_vs_judge(c))); print(json.dumps(poscontrols.run(c)))
" || echo "FAILED matched/judges/poscontrols"
run report --config $CFG || echo "FAILED report"
echo "T56 EVAL DONE $(date)"
