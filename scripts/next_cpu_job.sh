#!/usr/bin/env bash
# CPU follow-ups on the finished context run (af_ctx), strictly sequential.
#   part 1: perturbation probes with context -> abstention (adds the detector gate) -> external-set eval (same-layer CV)
#   part 2: leak-corrected abstention / transfer / second prover for both runs, head gate, selectivity, report
#   part 3: waits for the GPU jobs (scripts/next_gpu_job.sh): patching eval, gate comparison, selectivity with the
#           enlarged Kimina multi-layer run, report
# Usage: next_cpu_job.sh [part1|part2|part3]
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
CFG=configs/context.yaml; R=/scratch/users/iacopog/leansteer/runs/af_ctx
MODELS="goedel kimina herald stepfun"; C="$PY -m leansteer.cli"; WHAT=${1:-all}
if [ "$WHAT" = part1 ]; then
  for M in $MODELS; do
    $C probe -c $CFG --models $M --tasks perturbed_detect perturbed_proved --anchors prompt_last
    $C abstain -c $CFG --models $M
  done
  for D in prm800k prm800k_claims minif2f minif2f_ext; do $C ext-eval -c $CFG --ext $D --models $MODELS > /dev/null; done
  touch $R/NEXT_CPU_PART1_DONE; echo "NEXT CPU PART 1 DONE $(date)"
fi
if [ "$WHAT" = part2 ]; then
  until [ -f $R/NEXT_CPU_PART1_DONE ]; do sleep 60; done
  V1=/scratch/users/iacopog/leansteer/runs/af_v1
  # split-leak fix (2026-11-19): abstention, transfer and the second-prover check scored directions on problems they
  # were trained on; recompute them for both runs (the context run reuses af_v1's relabelled statements)
  [ -d $R/relabel_goedel ] || cp -r $V1/relabel_goedel $R/relabel_goedel
  for M in $MODELS; do
    $C abstain -c $CFG --models $M
    $C transfer -c $CFG --models $M
    $C abstain-heads -c $CFG --models $M
    $C abstain -c configs/default.yaml --models $M
    $C transfer -c configs/default.yaml --models $M
  done
  $C relabel-eval -c $CFG --models $MODELS > /dev/null
  $C relabel-eval -c configs/default.yaml --models $MODELS > /dev/null
  $C selectivity -c $CFG --models $MODELS
  $C report -c $CFG --models $MODELS > /dev/null
  $C report -c configs/default.yaml --models $MODELS > /dev/null
  touch $R/NEXT_CPU_PART2_DONE; echo "NEXT CPU PART 2 DONE $(date)"
fi
if [ "$WHAT" = part3 ]; then
  for M in $MODELS; do until [ -f $R/HOLDOUT_DONE_$M ]; do sleep 120; done; done
  $C patch-eval -c $CFG --models $MODELS
  until [ -f $R/NEXT_PROVE_DONE ]; do sleep 300; done
  $C patch-eval -c $CFG --models $MODELS
  $C holdout-eval -c $CFG --models $MODELS
  $C selectivity -c $CFG --models $MODELS --set steer.n_per_class=300
  $C report -c $CFG --models $MODELS > /dev/null
  touch $R/NEXT_CPU_PART3_DONE; echo "NEXT CPU PART 3 DONE $(date)"
fi
