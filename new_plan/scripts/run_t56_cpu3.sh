#!/usr/bin/env bash
# T5/T6 part 3 (CPU): import proofs, Claude prover on the new perturbed statements, assemble; then activations and
# judges on GPU, evaluation on CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. PATH=$HOME/.local/bin:$HOME/.elan/bin:$PATH
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; CFG=configs/scale_v2.yaml; D=/scratch/users/iacopog/leansteer/new_plan/scale_v2
for S in prover-import "agentic --which perturbed --only T5 T6" finalize; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
$PY - <<'PYEOF'
import json
from flp import build, judges
from flp.activations import lean_text, row_key
c = build.load_cfg("configs/scale_v2.yaml"); rows = judges._rows(c)
(build.root(c) / "judge" / "flp.input.jsonl").write_text("".join(json.dumps({"uid": row_key(r), "nl": r["natural_language"], "lean": lean_text(r)}, ensure_ascii=False) + "\n" for r in rows))
print("judge rows", len(rows))
PYEOF
echo "T56 CPU3 DONE $(date)"
gpuq submit -g 1 --name flp-t56-acts --detach -- bash scripts/run_t56_gpu2.sh
