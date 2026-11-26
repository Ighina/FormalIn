#!/usr/bin/env bash
# Tracer-label probing.  Usage: tracer_job.sh val|test
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=8
/home/iacopog/miniconda3/envs/leansteer/bin/python -m leansteer.cli tracer-probe -c configs/context.yaml --models goedel stepfun kimina herald --set tracer.phase=$1
touch /scratch/users/iacopog/leansteer/runs/af_ctx/TRACER_$1_DONE; echo "TRACER $1 DONE $(date)"
