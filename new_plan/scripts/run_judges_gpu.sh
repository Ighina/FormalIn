#!/usr/bin/env bash
# Size-matched judges, reasoning variant (5 sampled answers), with vLLM on a GPU; then evaluation.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:.. HF_HUB_OFFLINE=1
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python; PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
D=/scratch/users/iacopog/leansteer/new_plan/pilot_v1
for J in "Qwen/Qwen2.5-7B-Instruct qwen7b" "meta-llama/Llama-3.1-8B-Instruct llama8b"; do
  set -- $J; $PYV ../scripts/judge_formalization.py $1 $2 0.85 $D flp || exit 1
done
$PY - <<'PYEOF'
import json
D = "/scratch/users/iacopog/leansteer/new_plan/pilot_v1"
for t in ("qwen7b", "llama8b"):
    rows = [json.loads(l) for l in open(f"{D}/judge/flp.{t}.jsonl")]
    with open(f"{D}/judges/{t}.cot.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"key": r["uid"], "cot": r["cot"], "n_votes": r["n_votes"]}) + "\n")
    with open(f"{D}/judges/{t}.direct_vllm.jsonl", "w") as f:            # the same one-word score from vLLM, as a cross-check of the CPU run
        for r in rows:
            f.write(json.dumps({"key": r["uid"], "direct_vllm": r["direct"]}) + "\n")
PYEOF
$PY -m flp.cli judge-eval
$PY -c "from flp import build, judges; import json; print(json.dumps(judges.probe_vs_judge(build.load_cfg('configs/pilot.yaml')), indent=1))"
echo "JUDGES GPU DONE $(date)"
