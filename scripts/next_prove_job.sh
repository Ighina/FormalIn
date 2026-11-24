#!/usr/bin/env bash
# Prover pass for the follow-up experiments.  Unlike `next_gpu_job.sh prove` it starts on the holdout set as soon as
# every model's *greedy* generations are complete (the sampled ones and the patching are not needed by the prover).
# Usage: next_prove_job.sh [gpu_util]
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; UTIL=${1:-0.3}
MODELS="goedel kimina herald stepfun"
G="--models $MODELS --set prove.gpu_memory_utilization=$UTIL"; W="--models $MODELS --set prove.lean_workers=32"
MLSET="steer.n_per_class=300 variants.multi_layer.alphas=[-4,2,4,6] variants.multi_layer.random_alphas=[2,4,6]"
until [ -f $R/KIMINA_MULTI_DONE ]; do sleep 120; done
$PYV -m leansteer.cli prove-variant-gen -c $CFG --variant multi_layer $G $MLSET; $PY -m leansteer.cli prove-variant-verify -c $CFG --variant multi_layer $W $MLSET
touch $R/NEXT_PROVE_MULTI_DONE
N=$($PY -c "import pandas as pd; print(len(pd.read_parquet('$R/ext_bench_holdout/steps.parquet')))")
for M in $MODELS; do
  until [ -f $R/ext_bench_holdout/$M/generations.jsonl ] && [ "$(wc -l < $R/ext_bench_holdout/$M/generations.jsonl)" -ge "$N" ]; do sleep 120; done
done
$PYV -m leansteer.cli ext-prove-gen -c $CFG --ext bench_holdout $G; $PY -m leansteer.cli ext-prove-verify -c $CFG --ext bench_holdout $W
touch $R/NEXT_PROVE_DONE; echo "NEXT PROVE DONE $(date)"
