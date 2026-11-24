#!/usr/bin/env bash
# GPU follow-ups on the context run (af_ctx).  Usage: next_gpu_job.sh <what> [args]
#   model <m> [limit]   holdout-gen (greedy with token confidence + samples) then activation patching, one model
#   modernbert          text baseline on step + context, all models (1 seed), incl. the perturbation tasks
#   kimina-multi        Kimina multi-layer steering at 300 steps per class with a positive-alpha grid
#   prove [util]        prover over the holdout generations (all models) and the enlarged multi-layer variant
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx
MODELS="goedel kimina herald stepfun"; C="$PY -m leansteer.cli"
run() { for a in 1 2 3 4 5; do "$@" && return 0; echo "[retry] attempt $a failed: $* ($(date))"; sleep 240; done; echo "[FAILED] $*"; return 1; }
MLSET="steer.n_per_class=300 variants.multi_layer.alphas=[-4,2,4,6] variants.multi_layer.random_alphas=[2,4,6]"
case $1 in
  model)
    M=$2; LIM=${3:+--limit $3}; BS=24; [ "$M" = herald ] && BS=12
    run $C holdout-gen -c $CFG --models $M $LIM --set holdout.batch_size=$BS
    run $C patch -c $CFG --models $M $LIM
    [ -z "$LIM" ] && touch $R/HOLDOUT_DONE_$M
    echo "NEXT GPU MODEL $M DONE $(date)" ;;
  modernbert)
    for M in $MODELS; do
      run $C modernbert -c $CFG --models $M --tasks proved proved_strict sycophancy perturbed_detect perturbed_proved --set modernbert.seeds=1
    done
    echo "NEXT GPU MODERNBERT DONE $(date)" ;;
  kimina-multi)
    run $C steer-variant -c $CFG --models kimina --variant multi_layer --tasks sycophancy proved --set $MLSET steer.batch_size=24
    touch $R/KIMINA_MULTI_DONE; echo "NEXT GPU KIMINA MULTI DONE $(date)" ;;
  prove)
    UTIL=${2:-0.85}
    G="--models $MODELS --set prove.gpu_memory_utilization=$UTIL"; W="--models $MODELS --set prove.lean_workers=32"
    until [ -f $R/KIMINA_MULTI_DONE ]; do sleep 120; done
    $PYV -m leansteer.cli prove-variant-gen -c $CFG --variant multi_layer $G $MLSET; $PY -m leansteer.cli prove-variant-verify -c $CFG --variant multi_layer $W $MLSET
    for M in $MODELS; do until [ -f $R/HOLDOUT_DONE_$M ]; do sleep 120; done; done
    $PYV -m leansteer.cli ext-prove-gen -c $CFG --ext bench_holdout $G; $PY -m leansteer.cli ext-prove-verify -c $CFG --ext bench_holdout $W
    touch $R/NEXT_PROVE_DONE; echo "NEXT GPU PROVE DONE $(date)" ;;
esac
