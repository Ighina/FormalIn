#!/usr/bin/env bash
# Evaluation of the general encoders (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct) on the pilot, after their GPU extraction.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=32
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=configs/pilot.yaml; G="qwen7b_general llama8b_general"
until grep -q "GENERAL ENCODERS GPU DONE" ~/gpuq-logs/1199757378.log 2>/dev/null; do sleep 120; done
run(){ $PY -c "import torch; torch.set_num_threads(32); import sys; sys.argv=['flp']+sys.argv[1:]; from flp.cli import main; main()" "$@"; }
for S in probe lean-only-control extras-scores; do echo "== $S $(date)"; run $S --config $CFG --models $G || echo "FAILED $S"; done
$PY -c "
from flp import build, extras, matched, poscontrols, judges; import json
c = build.load_cfg('$CFG'); G = ['qwen7b_general', 'llama8b_general']
print(json.dumps(extras.control_b(c, G)))
print(json.dumps(judges.probe_vs_judge(c, models=('goedel', 'kimina', 'herald', 'stepfun') + tuple(G))))
print(json.dumps(matched.run(c, G)))
print(json.dumps(poscontrols.run(c, models=G)))
"
echo "GENERAL EVAL DONE $(date)"
