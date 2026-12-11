#!/usr/bin/env bash
cd /home/iacopog/LeanSteer/.claude/worktrees/acl-paper
export HF_HOME=/scratch/datasets/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONPATH=. TMPDIR=/scratch/users/iacopog/tmp NUMPY_MADVISE_HUGEPAGE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/home/iacopog/miniconda3/envs/leansteer/bin/python -m leansteer.analysis.pb_pipeline surp-holdout --models goedel stepfun kimina herald && echo "SURP HOLDOUT DONE"
