#!/usr/bin/env bash
# Second prover worker for the context run: proves the external sets while job $1 (the main
# context_prove_job.sh) is still on the steering variants, then waits for it to end and runs the
# full resumable job to pick up whatever is left.  Usage: context_prove_tail.sh <running-job-id> [gpu_util]
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8
JOB=$1; UTIL=${2:-0.85}; CFG=configs/context.yaml
R=/scratch/users/iacopog/leansteer/runs/af_ctx; V1=/scratch/users/iacopog/leansteer/runs/af_v1
MODELS="goedel kimina herald stepfun"
G="--models $MODELS --set prove.gpu_memory_utilization=$UTIL"; W="--models $MODELS --set prove.lean_workers=32"
for D in prm800k prm800k_claims minif2f minif2f_ext; do
  case $D in minif2f*) [ -d $R/ext_$D/prove ] || cp -r $V1/ext_$D/prove $R/ext_$D/prove ;; esac
  $PYV -m leansteer.cli ext-prove-gen -c $CFG --ext $D $G; $PY -m leansteer.cli ext-prove-verify -c $CFG --ext $D $W
  $PY -m leansteer.cli ext-eval -c $CFG --ext $D --models $MODELS
done
while gpuq status | grep -q "$JOB"; do sleep 60; done
bash scripts/context_prove_job.sh "$UTIL"
