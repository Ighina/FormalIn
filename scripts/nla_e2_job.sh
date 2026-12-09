#!/usr/bin/env bash
# NLA E2 controls at step_last for one model: base Qwen2.5-7B-Instruct on the same prompts, bare-step (no premise)
# activations, and null injections (set mean, matched-norm Gaussian noise).  Verbalize K=8, blind-score with Qwen2.5-14B.
set -uo pipefail
cd "$(dirname "$0")/.."
M=$1
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
VPY=/home/iacopog/miniconda3/envs/bmuq/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. NUMPY_MADVISE_HUGEPAGE=0 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 TMPDIR=/scratch/users/iacopog/tmp
D=/scratch/users/iacopog/leansteer/runs/af_ctx/nla
[ -f $D/vec_qwenbase_${M}_step_last.npy ] || $PY -m leansteer.nla.ar base --rows rows_${M}.parquet --model $M || exit 1
$PY - <<PYEOF
import numpy as np
V = np.load("$D/vec_ctx_${M}_step_last.npy"); rng = np.random.default_rng(0)
mu = V.mean(0); n = np.linalg.norm(V, axis=1).mean()
np.save("$D/vec_null_${M}_mean.npy", np.repeat(mu[None], 200, 0).astype(np.float32))
G = rng.standard_normal((200, V.shape[1])); np.save("$D/vec_null_${M}_noise.npy", (G / np.linalg.norm(G, axis=1, keepdims=True) * n).astype(np.float32))
PYEOF
F=($D/vec_qwenbase_${M}_step_last.npy $D/vec_bare_${M}_step_last.npy $D/vec_null_${M}_mean.npy $D/vec_null_${M}_noise.npy)
$VPY scripts/nla_verbalize.py --vectors "${F[@]}" --n 8 --gpu-util 0.85 || exit 1
$VPY scripts/nla_score.py Qwen/Qwen2.5-14B-Instruct q14 0.85 "${F[@]/%.npy/.nla.jsonl}" || exit 1
echo "NLA E2 DONE $M $(date)"
