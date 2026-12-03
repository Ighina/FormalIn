#!/usr/bin/env bash
# Rebuild results from the current proofs: ModernBERT baselines, probes, report.  CPU only (activations are cached:
# the dataset rows do not change when more proofs arrive, only their groups do).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. PATH=$HOME/.elan/bin:$PATH CUDA_VISIBLE_DEVICES=
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=${1:-configs/pilot.yaml}
$PY -c "
from flp import build, probes; import json
c = build.load_cfg('$CFG')
for n in ('B1', 'V1', 'V6'): print(n, json.dumps(probes.modernbert(c, n), default=float)[:200])" || echo "modernbert failed"
for S in probe report; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
echo "REFRESH DONE $(date)"
