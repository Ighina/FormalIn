#!/usr/bin/env bash
# T5/T6 part 4 (GPU): activations for all rows (the row set changed) and the judges on new test rows; then evaluation.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python; PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python; CFG=configs/scale_v2.yaml; D=/scratch/users/iacopog/leansteer/new_plan/scale_v2
for S in extract extract-heads extract-heads-lean-only extract-positions; do echo "== $S $(date)"; $PY -m flp.cli $S --config $CFG || exit 1; done
for J in "Qwen/Qwen2.5-7B-Instruct qwen7b" "meta-llama/Llama-3.1-8B-Instruct llama8b"; do set -- $J; $PYV ../scripts/judge_formalization.py $1 $2 0.45 $D flp || exit 1; done
$PY - <<'PYEOF'
import json
D = "/scratch/users/iacopog/leansteer/new_plan/scale_v2"
for t in ("qwen7b", "llama8b"):
    rows = [json.loads(l) for l in open(f"{D}/judge/flp.{t}.jsonl")]
    with open(f"{D}/judges/{t}.direct.jsonl", "w") as f:
        f.writelines(json.dumps({"key": r["uid"], "direct": r["direct"]}) + "\n" for r in rows)
    with open(f"{D}/judges/{t}.cot.jsonl", "w") as f:
        f.writelines(json.dumps({"key": r["uid"], "cot": r["cot"], "n_votes": r["n_votes"]}) + "\n" for r in rows)
PYEOF
echo "T56 GPU2 DONE $(date)"
systemd-run --user --unit=flp-t56-eval --working-directory=$PWD bash -c "bash scripts/run_t56_eval.sh > $D/t56_eval.log 2>&1"
