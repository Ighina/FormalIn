#!/usr/bin/env bash
# Two-worker prover pass for the follow-ups (replaces next_prove_job.sh, which was too slow on a shared card).
#   A: finish the enlarged multi-layer variant, then holdout shard 1/2, then (after B) leftovers + Lean verification
#   B: holdout shard 2/2
# Usage: next_prove2_job.sh A|B [gpu_util]
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; UTIL=${2:-0.3}
MODELS="goedel kimina herald stepfun"
G="--models $MODELS --set prove.gpu_memory_utilization=$UTIL"; W="--models $MODELS --set prove.lean_workers=32"
MLSET="steer.n_per_class=300 variants.multi_layer.alphas=[-4,2,4,6] variants.multi_layer.random_alphas=[2,4,6]"
if [ "$1" = A ]; then
  $PYV -m leansteer.cli prove-variant-gen -c $CFG --variant multi_layer $G $MLSET; $PY -m leansteer.cli prove-variant-verify -c $CFG --variant multi_layer $W $MLSET
  touch $R/NEXT_PROVE_MULTI_DONE
  $PYV -m leansteer.cli ext-prove-gen -c $CFG --ext bench_holdout $G prove.shard=1/2
  until [ -f $R/NEXT_PROVE_SHARD2_DONE ]; do sleep 120; done
  $PYV -m leansteer.cli ext-prove-gen -c $CFG --ext bench_holdout $G; $PY -m leansteer.cli ext-prove-verify -c $CFG --ext bench_holdout $W
  touch $R/NEXT_PROVE_DONE; echo "NEXT PROVE DONE $(date)"
else
  $PYV -m leansteer.cli ext-prove-gen -c $CFG --ext bench_holdout $G prove.shard=2/2
  touch $R/NEXT_PROVE_SHARD2_DONE; echo "NEXT PROVE SHARD 2 DONE $(date)"
fi
