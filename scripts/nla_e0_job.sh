#!/usr/bin/env bash
# NLA E0: transfer check of the released Qwen2.5-7B-Instruct NLA (layer 20) to Kimina / StepFun states.
# Pilot rows (300 per model) must exist: python -m leansteer.nla.prep --pilot 300
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
VPY=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. NUMPY_MADVISE_HUGEPAGE=0 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0
D=/scratch/users/iacopog/leansteer/runs/af_ctx/nla
$PY -m leansteer.nla.ar lambada --n 400
for M in kimina stepfun; do $PY -m leansteer.nla.ar base --rows rows_pilot_$M.parquet --model $M; done
V=($D/vec_lambada_qwenbase.npy)
for M in kimina stepfun; do for A in step_last prompt_last step_mean; do
  V+=($D/vec_ctx_pilot_${M}_$A.npy $D/vec_qwenbase_pilot_${M}_$A.npy); done; done
$VPY scripts/nla_verbalize.py --vectors "${V[@]}" --n 4 --gpu-util 0.55
$PY -m leansteer.nla.ar score --vectors "${V[@]}" --report $D/e0_fidelity.json
echo "NLA E0 DONE $(date)"
