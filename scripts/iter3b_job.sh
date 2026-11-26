#!/usr/bin/env bash
# Our own formalizations of the ProofNetVerif statements, labelled by a deterministic Lean equivalence check against
# the reference formalization, then sent to the prover.  Runs behind iter3_job.sh (waits for VACUITY_DONE).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
PYV=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx; MODELS="goedel kimina herald stepfun"
until [ -f $R/VACUITY_DONE ] || ! gpuq status | grep -q leansteer-iter3:; do sleep 120; done
for M in $MODELS; do $PY -m leansteer.cli verif-gen -c $CFG --models $M; done
$PY -m leansteer.cli verif-own-label -c $CFG --models $MODELS --set equiv.workers=32
$PYV -m leansteer.cli prove-custom-gen -c $CFG --ext verif_own --models $MODELS --set prove.gpu_memory_utilization=0.4
$PY -m leansteer.cli prove-custom-verify -c $CFG --ext verif_own --models $MODELS --set prove.lean_workers=32
touch $R/VERIF_OWN_DONE; echo "ITER3B DONE $(date)"
