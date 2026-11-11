#!/usr/bin/env bash
# Every GPU-side stage of the context run (configs/context.yaml, run af_ctx) for one or more models,
# sequential and resumable; retried on failure (shared-card OOM).  Usage: context_model_job.sh <model> [<model>...]
#   collect / collect-tf / collect-heads -> probe / probe-tf / probe-heads -> steer (300 per class) -> steer-heads (150)
#   -> steering variants (150) -> external datasets (collect + autoformalize)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. PATH=$HOME/.elan/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CFG=configs/context.yaml
R=/scratch/users/iacopog/leansteer/runs/af_ctx; V1=/scratch/users/iacopog/leansteer/runs/af_v1
run() {  # retry a stage up to 5 times
  for a in 1 2 3 4 5; do "$@" && return 0; echo "[retry] attempt $a failed: $* ($(date))"; sleep 240; done
  echo "[FAILED] $*"; return 1
}
for M in "$@"; do
  GEN=""; [ "$M" = herald ] && GEN="steer.batch_size=16 steer.max_new_tokens=1024"
  BS=${STEER_BS:-24}; [ "$M" = herald ] && BS=16
  C="$PY -m leansteer.cli"
  run $C collect       -c $CFG --models $M --set collect.batch_size=32
  run $C collect-tf    -c $CFG --models $M --set tf.batch_size=8
  run $C collect-heads -c $CFG --models $M --set heads.batch_size=32
  run $C probe         -c $CFG --models $M
  run $C probe-tf      -c $CFG --models $M
  run $C probe-heads   -c $CFG --models $M
  touch $R/PROBES_DONE_$M
  run $C steer -c $CFG --models $M --tasks proved sycophancy --set steer.directions=[dm] steer.alphas=[-8,-4,4,8] steer.random_alphas=[-8,8] steer.batch_size=$BS $GEN
  run $C steer-heads -c $CFG --models $M --tasks proved sycophancy --set steer.n_per_class=150 steer.batch_size=$BS $GEN
  TASKS="sycophancy"; { [ "$M" = kimina ] || [ "$M" = goedel ]; } && TASKS="sycophancy proved"
  for V in ablate cot_only heads_sigma layer_sweep multi_layer; do
    run $C steer-variant -c $CFG --models $M --variant $V --tasks $TASKS --set steer.n_per_class=150 steer.batch_size=$BS $GEN
  done
  for D in prm800k prm800k_claims minif2f minif2f_ext; do
    run $C ext-collect -c $CFG --ext $D --models $M --set collect.batch_size=32
    case $D in
      minif2f*)  # self-contained statements: the context prompt equals the bare prompt, so af_v1's greedy outputs are reused
        [ -f $R/ext_$D/$M/generations.jsonl ] || cp $V1/ext_$D/$M/generations.jsonl $R/ext_$D/$M/generations.jsonl ;;
      *) run $C ext-generate -c $CFG --ext $D --models $M --set steer.batch_size=$BS $GEN ;;
    esac
  done
  touch $R/GPU_DONE_$M
  echo "CONTEXT MODEL $M DONE $(date)"
done
