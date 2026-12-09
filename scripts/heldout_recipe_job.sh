#!/usr/bin/env bash
# Held-out corruption recipe (ext_recipe2).  Usage: heldout_recipe_job.sh <stage> [args]
#   corrupt [util]          gemma-3-12b-it typed minimal edits (vLLM)
#   gpu <model> [model...]  head activations + greedy formalization with confidence (HF), sequentially
#   judges [util]           Qwen2.5-7B / Llama-3.1-8B text judges
#   prove [util]            DeepSeek-Prover-V2 candidates, Lean verification, strict re-verification (scripts/strict_reverify.py --apply), verdicts.json
#   post [util]             wait for all gpu stages, then judges + prove + eval
set -uo pipefail
cd /home/iacopog/LeanSteer/.claude/worktrees/acl-paper
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HOME=/scratch/datasets/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/scratch/users/iacopog/tmp NUMPY_MADVISE_HUGEPAGE=0
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; E=$R/ext_recipe2
MODELS="goedel stepfun kimina herald"
S=$1; shift
case $S in
  corrupt) $PYV scripts/heldout_recipe_corrupt.py google/gemma-3-12b-it $E/sources.jsonl $E/corruptions.raw.jsonl ${1:-0.3} ;;
  gpu) for M in "$@"; do $PY -m leansteer.analysis.heldout_recipe gpu --models $M && touch $E/GPU_DONE_$M; done ;;
  judges)
    $PYV scripts/judge_steps.py Qwen/Qwen2.5-7B-Instruct qwen7b ${1:-0.3} $R recipe2
    $PYV scripts/judge_steps.py meta-llama/Llama-3.1-8B-Instruct llama8b ${1:-0.3} $R recipe2
    touch $E/JUDGES_DONE ;;
  prove)
    $PYV -m leansteer.cli ext-prove-gen -c $CFG --ext recipe2 --models $MODELS --set prove.gpu_memory_utilization=${1:-0.3} && \
    $PY -m leansteer.cli ext-prove-verify -c $CFG --ext recipe2 --models $MODELS --set prove.lean_workers=32 && \
    $PY scripts/strict_reverify.py $E/prove --workers 32 --apply && \
    $PY -c "from leansteer.experiment import load_config; from leansteer.run.prove import score_external; c=load_config('$CFG'); c['models']='$MODELS'.split(); print(score_external(c, 'recipe2'))" && \
    touch $E/PROVE_DONE ;;
  post)   # after every model's generations: judges, then the prover, then the evaluation
    for M in $MODELS; do until [ -f $E/GPU_DONE_$M ]; do sleep 120; done; done
    bash $0 judges ${1:-0.3}; bash $0 prove ${1:-0.3}
    $PY -m leansteer.analysis.heldout_recipe eval > $E/eval.log 2>&1 && touch $E/EVAL_DONE ;;
esac
echo "RECIPE2 $S DONE $(date)"
