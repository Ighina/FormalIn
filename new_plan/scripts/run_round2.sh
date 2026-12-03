#!/usr/bin/env bash
# Round 2 of proof search (2026-12-02): DeepSeek-Prover with 8 samples on goals still open (exported to flp_r2),
# then - once the claude -p run on perturbed statements has also finished - import, final certificates, probes, report.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. PATH=$HOME/.elan/bin:$PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
CFG=configs/pilot.yaml; D=/scratch/users/iacopog/leansteer/new_plan/pilot_v1
(cd .. && PYTHONPATH=. $PYV -m leansteer.cli prove-custom-gen -c configs/context.yaml --run-name flp_pilot_v1 --ext flp_r2 --models goedel --set prove.gpu_memory_utilization=0.85 prove.n_samples=8) || echo "prover round 2 failed"
until grep -q "AGENTIC2 DONE" $D/agentic_perturbed.log 2>/dev/null; do sleep 120; done
for S in prover-import finalize; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
$PY -c "
from flp import build, probes; import json
c = build.load_cfg('$CFG')
for n in ('B1', 'V1', 'V6'): print(n, json.dumps(probes.modernbert(c, n), default=float)[:300])" || echo "modernbert failed"
for S in extract probe report; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
echo "ROUND2 DONE $(date)"
