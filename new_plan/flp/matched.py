"""Category probes with problem-matched originals (M_T1-M_T4) against the unmatched ones (A_T1-A_T4), at three read
positions: the final token (used so far), the last Lean token with the informal statement first (best position in
the position sweep), and the last informal token before the Lean (leak check: must be at chance).  Selected
configuration throughout: top 64 attention heads, logistic regression C = 0.01."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from flp.activations import position_files
from flp.build import root
from flp.positions import _top_heads
from flp.probes import _boot, experiments, frame
from flp.sweep import clfs, fit_score

POS = ["A_final", "A_lean_last", "A_nl_last"]
TASKS = [f"{p}_T{i}" for p in ("A", "M") for i in range(1, 7)]


def _job(R, model, pos, exps, seed, B, groups):
    d = Path(R) / "activations" / model
    hd = json.loads((d / "heads_index.json").read_text())["head_dim"]
    Z = np.asarray(np.load(position_files(d, pos)[1], mmap_mode="r")).astype(np.float32); Z = Z.reshape(Z.shape[0], Z.shape[1], -1, hd)
    clf = next(c for c in clfs() if c["key"] == "linear|C=0.01")
    out = {}
    for t, e in exps.items():
        y = (e["y"] == 0).astype(int); tr, va, te = e["train"], e["val"], e["test"]
        top = _top_heads(Z, tr, y[tr], 64, seed); X = np.concatenate([Z[:, l, h] for l, h in top], 1)
        v, pred, _ = fit_score(clf, X[tr], y[tr], X[va], y[va], seed); s = pred(X[te])
        out[t] = {"auroc": float(roc_auc_score(y[te], s)), "auroc_ci": _boot(1 - y[te], s, groups[te], B, 0), "n_test": int(len(te)),
                  "n_test_unfaithful": int(y[te].sum()), "n_train_faithful": int((y[tr] == 0).sum())}
    return model, pos, out


def run(cfg, models=None):
    R = root(cfg); df = frame(cfg); seed = int(cfg["probe"]["random_seeds"][0])
    exps = {e["name"]: e for e in experiments(df, [seed]) if e["name"] in TASKS}
    models = models or ["goedel", "kimina", "herald", "stepfun"]
    res = Parallel(n_jobs=6)(delayed(_job)(str(R), m, p, exps, seed, int(cfg["evaluation"]["bootstrap"]), df.example_id.to_numpy()) for m in models for p in POS)
    out = {}
    for m, p, r in res:
        out.setdefault(m, {})[p] = r
    (R / "extras").mkdir(exist_ok=True); p_ = R / "extras" / "category_matched.json"
    prev = json.loads(p_.read_text()) if p_.exists() else {}
    p_.write_text(json.dumps({**prev, **out}, indent=1))
    return {m: {p: {t: round(x["auroc"], 3) for t, x in r.items()} for p, r in v.items()} for m, v in out.items()}
