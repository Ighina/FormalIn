#!/usr/bin/env bash
# Backbone control: collect head and residual activations with each autoformalizer's *backbone* weights (same
# prompts and tokenizer; configs/context_backbone.yaml). Kimina/Herald backbones may still be downloading when the
# job starts: wait until every safetensors shard of the snapshot is present.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/iacopog/miniconda3/envs/leansteer/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=8 NUMPY_MADVISE_HUGEPAGE=0
CFG=configs/context_backbone.yaml
R=/scratch/users/iacopog/leansteer/runs/af_ctx_backbone
wait_for() {   # repo id
  until $PY - "$1" <<'PYEOF'
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
try:
    d = Path(snapshot_download(sys.argv[1], local_files_only=True))
except Exception:
    sys.exit(1)
idx = d / "model.safetensors.index.json"
shards = set(json.loads(idx.read_text())["weight_map"].values()) if idx.exists() else {"model.safetensors"}
sys.exit(0 if all((d / s).exists() for s in shards) and (d / "config.json").exists() else 1)
PYEOF
  do echo "waiting for $1"; sleep 60; done
}
for M in goedel stepfun kimina herald; do
  W=$($PY -c "import yaml;print(yaml.safe_load(open('$CFG'))['weights_override']['$M'])")
  wait_for "$W"
  $PY -m leansteer.cli collect-heads -c $CFG --models $M --set heads.batch_size=32 || echo "FAILED heads $M"
  $PY -m leansteer.cli collect -c $CFG --models $M --set collect.batch_size=32 || echo "FAILED resid $M"
  touch $R/BACKBONE_COLLECT_$M
done
echo "BACKBONE COLLECT DONE $(date)"
