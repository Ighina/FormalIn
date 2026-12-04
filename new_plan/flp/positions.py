"""Which read position carries the faithfulness signal?  Sweep over prompt positions in two token orders.

Causal masking decides what a position can have seen (see ``activations.POSITIONS``):

  A_nl_last    informal first, last informal token: has not seen the Lean      -> must be at chance (leak check)
  A_lean_last  informal first, last Lean token
  A_lean_mean  informal first, mean over the Lean tokens
  A_final      informal first, final input token (the position used so far)
  B_lean_last  Lean first, last Lean token: has seen only the Lean              -> in-context "Lean alone"
  B_nl_mean    Lean first, mean over the informal tokens
  B_nl_last    Lean first, last informal token
  B_final      Lean first, final input token

The difference between a B informal position and B_lean_last, in the same forward pass, is what reading the
informal statement adds once the Lean is known.

For each position: representations (residual stream at five depths, three depths concatenated, top 16 / 64
attention heads) x classifiers (logistic regression at three C; one-hidden-layer MLP at two settings).  One
configuration per position is chosen by mean validation AUROC over the four models and the three selection tasks;
test problems are scored once.  Tasks: B1, V1, V6 (selection) and the four category probes A_T1-A_T4.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from flp.activations import POSITIONS, position_files
from flp.build import root
from flp.probes import _boot, experiments, frame
from flp.sweep import fit_score, layer_at

log = logging.getLogger("flp")
TASKS = ["B1", "V1", "V6", "A_T1", "A_T2", "A_T3", "A_T4"]
SELECT_ON = ["B1", "V1", "V6"]
DEPTHS = [0.5, 0.625, 0.75, 0.875, 1.0]
MULTI = (0.5, 0.75, 1.0)
HEAD_K = [16, 64]
CLFS = [{"clf": "linear", "key": f"linear|C={c:g}", "C": c} for c in (0.001, 0.01, 0.1)] + \
       [{"clf": "mlp", "key": "mlp|h=64|wd=0.01|do=0.3", "hidden": 64, "wd": 1e-2, "dropout": 0.3},
        {"clf": "mlp", "key": "mlp|h=256|wd=0.0001|do=0", "hidden": 256, "wd": 1e-4, "dropout": 0.0}]


def _reps():
    return [("resid", f"resid|d={d:g}", d) for d in DEPTHS] + [("multi", "multi|" + ",".join(f"{d:g}" for d in MULTI), MULTI)] + [("heads", f"heads|k={k}", k) for k in HEAD_K]


def _top_heads(Z, tr, ytr, k, seed):
    rng = np.random.default_rng(seed + 7); inner = rng.random(len(tr)) < 0.2
    a, b = tr[~inner], tr[inner]; ya, yb = ytr[~inner], ytr[inner]
    dm = Z[a][ya == 1].mean(0) - Z[a][ya == 0].mean(0)
    proj = np.einsum("nlhd,lhd->nlh", Z[b], dm)
    n1, n0 = int((yb == 1).sum()), int((yb == 0).sum())
    ranks = np.argsort(np.argsort(np.concatenate([proj[yb == 1], proj[yb == 0]]), axis=0), axis=0)[:n1]
    auc = (ranks.sum(0) - n1 * (n1 - 1) / 2) / (n1 * n0)
    return np.dstack(np.unravel_index(np.argsort(-auc, axis=None)[:k], auc.shape))[0]


def _job(R: str, model: str, pos: str, exps: dict, seed: int, B: int, groups: np.ndarray) -> List[dict]:
    import torch
    torch.set_num_threads(4)
    d = Path(R) / "activations" / model
    idx = json.loads((d / "index.json").read_text()); L = int(idx["n_layers"])
    fr, fh = position_files(d, pos)
    if not (fr.exists() and fh.exists()):
        return []
    Xr = np.load(fr, mmap_mode="r")
    hd = json.loads((d / "heads_index.json").read_text())["head_dim"]
    Zh = None
    rows = []
    for fam, rkey, par in _reps():
        if fam == "heads" and Zh is None:
            Zh = np.asarray(np.load(fh, mmap_mode="r")).astype(np.float32); Zh = Zh.reshape(Zh.shape[0], Zh.shape[1], -1, hd)
        for t, e in exps.items():
            y = (e["y"] == 0).astype(int); tr, va, te = e["train"], e["val"], e["test"]
            if fam == "resid":
                X = np.asarray(Xr[:, layer_at(par, L)]).astype(np.float32); meta = {"layer": layer_at(par, L)}
            elif fam == "multi":
                ls = [layer_at(p, L) for p in par]; X = np.concatenate([np.asarray(Xr[:, l]).astype(np.float32) for l in ls], 1); meta = {"layers": ls}
            else:
                top = _top_heads(Zh, tr, y[tr], par, seed); X = np.concatenate([Zh[:, l, h] for l, h in top], 1)
                meta = {"heads": [f"L{l + 1}H{h}" for l, h in top[:16]]}
            for c in CLFS:
                v, pred, extra = fit_score(c, X[tr], y[tr], X[va], y[va], seed)
                s = pred(X[te])
                rows.append({"model": model, "position": pos, "family": fam, "rep": rkey, "clf": c["key"], "clf_type": c["clf"], "task": t, "val_auroc": v,
                             "test_auroc": float(roc_auc_score(y[te], s)), "scores": s.astype(np.float32).tolist(), "meta": json.dumps(meta)})
    return rows


def run(cfg: dict, models: Optional[List[str]] = None, n_jobs: int = 8) -> dict:
    R = root(cfg); df = frame(cfg); seed = int(cfg["probe"]["random_seeds"][0]); out = R / "positions"; out.mkdir(exist_ok=True)
    exps = {e["name"]: e for e in experiments(df, [seed]) if e["name"] in TASKS and e["seed"] in (0, seed)}
    models = models or ["goedel", "kimina", "herald", "stepfun"]; groups = df.example_id.to_numpy(); B = int(cfg["evaluation"]["bootstrap"])
    res = Parallel(n_jobs=n_jobs)(delayed(_job)(str(R), m, p, exps, seed, B, groups) for m in models for p in POSITIONS)
    V = pd.DataFrame([r for rr in res for r in rr])
    V.drop(columns=["scores"]).to_csv(out / "all_configs.csv", index=False)
    scores = {(r.model, r.position, r.rep, r.clf, r.task): np.asarray(r.scores) for r in V.itertuples()}
    S = V[V.task.isin(SELECT_ON)]
    summary = {"positions": {}, "grid": {"depths": DEPTHS, "multi": list(MULTI), "head_k": HEAD_K, "classifiers": [c["key"] for c in CLFS], "select_on": SELECT_ON, "tasks": TASKS, "seed": seed}}
    for pos, g in S.groupby("position"):
        land = g.groupby(["rep", "clf"]).val_auroc.mean().sort_values(ascending=False)
        (rep, clf), vbest = land.index[0], float(land.iloc[0])
        r = {"rep": rep, "clf": clf, "mean_val_auroc": vbest, "models": {}}
        for m in models:
            r["models"][m] = {}
            for t, e in exps.items():
                s = scores.get((m, pos, rep, clf, t))
                if s is None:
                    continue
                te = e["test"]; y = (e["y"][te] == 0).astype(int)
                r["models"][m][t] = {"auroc": float(roc_auc_score(y, s)), "auroc_ci": _boot(1 - y, s, groups[te], B, 0)}
        r["best_by_family"] = {f: float(gg.groupby(["rep", "clf"]).val_auroc.mean().max()) for f, gg in g.groupby("family")}
        summary["positions"][pos] = r
    # what the informal statement adds once the Lean is known: B informal positions minus B_lean_last, paired bootstrap
    diffs = {}
    for m in models:
        for t, e in exps.items():
            te = e["test"]; y = (e["y"][te] == 0).astype(int); g_ = groups[te]
            ids = np.unique(g_); rows_ = {q: np.flatnonzero(g_ == q) for q in ids}; rng = np.random.default_rng(0)
            boots = [np.concatenate([rows_[q] for q in rng.choice(ids, len(ids), replace=True)]) for _ in range(B)]
            boots = [b for b in boots if 0 < y[b].sum() < len(b)]
            base = summary["positions"].get("B_lean_last")
            if not base:
                continue
            sb = scores.get((m, "B_lean_last", base["rep"], base["clf"], t))
            for p in ("B_nl_mean", "B_nl_last", "B_final", "A_final"):
                sp_ = summary["positions"].get(p)
                if not sp_ or sb is None:
                    continue
                sp = scores.get((m, p, sp_["rep"], sp_["clf"], t))
                if sp is None:
                    continue
                dd = np.array([roc_auc_score(y[b], sp[b]) - roc_auc_score(y[b], sb[b]) for b in boots])
                diffs.setdefault(m, {}).setdefault(t, {})[p] = {"diff": float(roc_auc_score(y, sp) - roc_auc_score(y, sb)), "ci": [float(np.quantile(dd, 0.025)), float(np.quantile(dd, 0.975))]}
    summary["minus_lean_first"] = diffs
    (out / "positions.json").write_text(json.dumps(summary, indent=1, default=float))
    return {p: {"config": f"{v['rep']} + {v['clf']}", "val": round(v["mean_val_auroc"], 3),
                "goedel_test": {t: round(x["auroc"], 3) for t, x in v["models"].get("goedel", {}).items()}} for p, v in summary["positions"].items()}
