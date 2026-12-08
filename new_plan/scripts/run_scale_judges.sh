#!/usr/bin/env bash
# Scale step: size-matched judges with vLLM (one-word and reasoning scores), then the evaluation that needs them,
# the controls at the last Lean token and the position sweep (CPU unit).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. HF_HUB_OFFLINE=1
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python; PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
D=/scratch/users/iacopog/leansteer/new_plan/scale_v2
for J in "Qwen/Qwen2.5-7B-Instruct qwen7b" "meta-llama/Llama-3.1-8B-Instruct llama8b"; do
  set -- $J; $PYV ../scripts/judge_formalization.py $1 $2 0.45 $D flp || exit 1
done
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
echo "SCALE JUDGES GPU DONE $(date)"
systemd-run --user --unit=flp-scale-eval2 --working-directory=$PWD bash -c "bash scripts/run_scale_eval2.sh > $D/eval2.log 2>&1"
