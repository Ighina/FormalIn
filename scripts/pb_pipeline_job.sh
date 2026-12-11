#!/usr/bin/env bash
# ProcessBench pipeline (ext_pbpipe).  Usage: pb_pipeline_job.sh <stage> [args]
#   gpu <model> [model...]   heads + surprisal (pbpipe, bench test, recipe2) + greedy formalization of test rows
#   judges [util]            step judges (Qwen2.5-7B/14B, Gemma-3-12B, Llama-3.1-8B) and whole-solution critics
#   prove [util]             wait for every gpu stage, then prover, strict re-verification, verdicts
set -uo pipefail
cd /home/iacopog/LeanSteer/.claude/worktrees/acl-paper
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HOME=/scratch/datasets/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/scratch/users/iacopog/tmp NUMPY_MADVISE_HUGEPAGE=0
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; E=$R/ext_pbpipe
MODELS="goedel stepfun kimina herald"
S=$1; shift
case $S in
  gpu) for M in "$@"; do $PY -m leansteer.analysis.pb_pipeline gpu --models $M && touch $E/GPU_DONE_$M; done ;;
  judges)
    U=${1:-0.85}
    $PYV scripts/pb_critic.py Qwen/Qwen2.5-7B-Instruct qwen7b $U
    $PYV scripts/pb_critic.py Qwen/Qwen2.5-14B-Instruct qwen14b $U
    $PYV scripts/pb_critic.py google/gemma-3-12b-it gemma12b $U
    $PYV scripts/judge_steps.py Qwen/Qwen2.5-7B-Instruct qwen7b $U $R pbpipe
    $PYV scripts/judge_steps.py Qwen/Qwen2.5-14B-Instruct qwen14b $U $R pbpipe
    $PYV scripts/judge_steps.py google/gemma-3-12b-it gemma12b $U $R pbpipe
    $PYV scripts/judge_steps.py meta-llama/Llama-3.1-8B-Instruct llama8b $U $R pbpipe
    touch $E/JUDGES_DONE ;;
  prove)
    for M in $MODELS; do until [ -f $E/GPU_DONE_$M ]; do sleep 120; done; done
    $PYV -m leansteer.cli ext-prove-gen -c $CFG --ext pbpipe --models $MODELS --set prove.gpu_memory_utilization=${1:-0.85} && \
    $PY -m leansteer.cli ext-prove-verify -c $CFG --ext pbpipe --models $MODELS --set prove.lean_workers=32 && \
    $PY scripts/strict_reverify.py $E/prove --workers 32 --apply && \
    $PY -c "from leansteer.experiment import load_config; from leansteer.run.prove import score_external; c=load_config('$CFG'); c['models']='$MODELS'.split(); print(score_external(c, 'pbpipe'))" && \
    touch $E/PROVE_DONE ;;
  provegen)   # provegen k/n [util]: one prover shard
    $PYV -m leansteer.cli ext-prove-gen -c $CFG --ext pbpipe --models $MODELS --set prove.gpu_memory_utilization=${2:-0.85} prove.shard=$1 && \
    touch $E/PROVEGEN_DONE_${1/\//of} ;;
  provepost)  # CPU: wait for the shards, then Lean verification, strict re-verification, verdicts
    for k in 1 2 3 4; do until [ -f $E/PROVEGEN_DONE_${k}of4 ]; do sleep 120; done; done
    $PY -m leansteer.cli ext-prove-verify -c $CFG --ext pbpipe --models $MODELS --set prove.lean_workers=32 && \
    $PY scripts/strict_reverify.py $E/prove --workers 32 --apply && \
    $PY -c "from leansteer.experiment import load_config; from leansteer.run.prove import score_external; c=load_config('$CFG'); c['models']='$MODELS'.split(); print(score_external(c, 'pbpipe'))" && \
    touch $E/PROVE_DONE ;;
esac
echo "PBPIPE $S DONE $(date)"
