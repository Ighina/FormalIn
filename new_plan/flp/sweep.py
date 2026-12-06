"""Probe sweep: classifier (linear vs one-hidden-layer MLP) x representation (one layer, several layers, attention
heads), with ONE configuration chosen on the validation problems and shared by all encoding models.

Representations (all at the final input token unless stated):
  resid|d=F             residual stream after the block at relative depth F
  multi|a,b,c           residual streams at several depths, concatenated
  heads|ANCHOR|k=K      the K attention heads that best separate the classes, concatenated (K x head_dim);
                        ANCHOR = final token or mean over the Lean statement's tokens.  Heads are ranked on the
                        training rows only: class-mean direction on 80 %, AUROC of the projection on the other 20 %.
Classifiers: logistic regression (C grid); MLP with one hidden layer (hidden x weight decay x dropout grid, AdamW,
early stopping on validation AUROC).

Selection: mean validation AUROC over the encoding models and the three selection tasks - B1 (truth-flipping vs
originals), V1 (still true, meaning changed vs originals), V6 (still true vs equivalent rewrites).  The selected
configuration, and the validation-best of each family, are then scored once on the test problems.
"""
from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from flp.build import root
from flp.probes import _boot, experiments, frame

log = logging.getLogger("flp")
TASKS = ["B1", "V1", "V6", "V4"]
SELECT_ON = ["B1", "V1", "V6"]
DEPTHS = [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
MULTI = [(0.5, 0.75, 1.0), (0.625, 0.75, 0.875), (0.25, 0.5, 0.75, 1.0), (0.375, 0.5, 0.625, 0.75, 0.875, 1.0)]
HEAD_K = [4, 16, 64, 256]
LIN_C = [0.001, 0.01, 0.1]
MLP = [{"hidden": h, "wd": w, "dropout": d} for h, w, d in itertools.product([64, 256], [1e-2, 1e-4], [0.0, 0.3])]
SC = {"mlp_lr": 1e-3, "mlp_batch": 256, "mlp_max_epochs": 40, "mlp_patience": 6}


def reps() -> List[dict]:
    return [{"family": "resid", "key": f"resid|d={d:g}", "depths": [d]} for d in DEPTHS] + \
        [{"family": "multi", "key": "multi|" + ",".join(f"{d:g}" for d in m), "depths": list(m)} for m in MULTI] + \
        [{"family": "heads", "key": f"heads|{a}|k={k}", "anchor": a, "k": k} for a in ("final", "lean_mean") for k in HEAD_K]


def clfs() -> List[dict]:
    return [{"clf": "linear", "key": f"linear|C={c:g}", "C": c} for c in LIN_C] + [{"clf": "mlp", "key": f"mlp|h={m['hidden']}|wd={m['wd']:g}|do={m['dropout']:g}", **m} for m in MLP]


def layer_at(depth: float, n_layers: int) -> int:
    return max(1, int(round(depth * n_layers)))


class Feats:
    """Feature matrices for one model, cached per representation (heads are ranked per task on the training rows)."""

    def __init__(self, d: Path, n_layers: int, seed: int):
        self.d, self.L, self.seed = d, n_layers, seed
        self.resid = np.load(d / "final.npy", mmap_mode="r")
        self.heads = {a: np.load(d / f"heads_{a}.npy", mmap_mode="r") for a in ("final", "lean_mean") if (d / f"heads_{a}.npy").exists()}
        self.hd = json.loads((d / "heads_index.json").read_text())["head_dim"] if (d / "heads_index.json").exists() else None
        self._cache: Dict[str, np.ndarray] = {}

    def layer(self, l: int) -> np.ndarray:
        if f"r{l}" not in self._cache:
            self._cache[f"r{l}"] = np.asarray(self.resid[:, l]).astype(np.float32)
        return self._cache[f"r{l}"]

    def head_block(self, anchor: str) -> np.ndarray:
        if f"h{anchor}" not in self._cache:
            X = np.asarray(self.heads[anchor]).astype(np.float32)
            self._cache[f"h{anchor}"] = X.reshape(X.shape[0], X.shape[1], -1, self.hd)
        return self._cache[f"h{anchor}"]

    def get(self, rep: dict, tr: np.ndarray, ytr: np.ndarray):
        """(X for all rows, description).  For heads, the choice of heads uses only ``tr``."""
        if rep["family"] in ("resid", "multi"):
            ls = [layer_at(dp, self.L) for dp in rep["depths"]]
            return np.concatenate([self.layer(l) for l in ls], axis=1), {"layers": ls}
        Z = self.head_block(rep["anchor"])
        rng = np.random.default_rng(self.seed + 7); inner = rng.random(len(tr)) < 0.2
        a, b = tr[~inner], tr[inner]; ya, yb = ytr[~inner], ytr[inner]
        dm = Z[a][ya == 1].mean(0) - Z[a][ya == 0].mean(0)                                  # [blocks, heads, dim]
        proj = np.einsum("nlhd,lhd->nlh", Z[b], dm)
        n1, n0 = int((yb == 1).sum()), int((yb == 0).sum())
        ranks = np.argsort(np.argsort(np.concatenate([proj[yb == 1], proj[yb == 0]]), axis=0), axis=0)[:n1]
        auc = (ranks.sum(0) - n1 * (n1 - 1) / 2) / (n1 * n0)
        top = np.dstack(np.unravel_index(np.argsort(-auc, axis=None)[: rep["k"]], auc.shape))[0]
        return np.concatenate([Z[:, l, h] for l, h in top], axis=1), {"heads": [f"L{l + 1}H{h}" for l, h in top], "head_val_auroc": [float(auc[l, h]) for l, h in top[:8]]}


def fit_score(clf: dict, Xtr, ytr, Xva, yva, seed: int):
    """(validation AUROC, predict(X) -> scores, extra)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = lambda X: ((X - mu) / sd).astype(np.float32)
    if clf["clf"] == "linear":
        m = LogisticRegression(C=clf["C"], class_weight="balanced", max_iter=400).fit(Z(Xtr), ytr)
        return float(roc_auc_score(yva, m.decision_function(Z(Xva)))), (lambda X: m.decision_function(Z(X))), {}
    from leansteer.analysis.sweep import fit_mlp
    best, ep, pred = fit_mlp(Z(Xtr), ytr, Z(Xva), yva, clf["hidden"], clf["wd"], clf["dropout"], SC, seed)
    return float(best), (lambda X: pred(Z(X))), {"epochs": int(ep)}


def run(cfg: dict, models: Optional[List[str]] = None) -> dict:
    R = root(cfg); df = frame(cfg); seed = int(cfg["probe"]["random_seeds"][0]); out = R / "sweep"; out.mkdir(exist_ok=True)
    exps = {e["name"]: e for e in experiments(df, [seed]) if e["name"] in TASKS and e["seed"] in (0, seed)}
    models = models or [cfg["model"]["primary"]] + list(cfg["model"].get("also", []))
    groups = df.example_id.to_numpy()
    val_rows, preds = [], {}
    for model in models:
        d = R / "activations" / model; idx = json.loads((d / "index.json").read_text())
        assert idx["keys"] == df.key.tolist(), "activations and dataset are out of step"
        F = Feats(d, int(idx["n_layers"]), seed)
        for task, e in exps.items():
            y = (e["y"] == 0).astype(int)                                  # 1 = unfaithful
            tr, va, te = e["train"], e["val"], e["test"]
            for rep in reps():
                if rep["family"] == "heads" and rep["anchor"] not in F.heads:
                    continue
                X, meta = F.get(rep, tr, y[tr])
                for clf in clfs():
                    v, pred, extra = fit_score(clf, X[tr], y[tr], X[va], y[va], seed)
                    s = pred(X[te]).astype(np.float32)
                    val_rows.append({"model": model, "task": task, "family": rep["family"], "rep": rep["key"], "clf_type": clf["clf"], "clf": clf["key"], "val_auroc": v,
                                     "test_auroc": float(roc_auc_score(y[te], s)), **extra, "meta": json.dumps(meta)})
                    preds[(model, task, rep["key"], clf["key"])] = s
            log.info("[sweep/%s/%s] done", model, task)
        del F
    V = pd.DataFrame(val_rows); V.to_csv(out / "all_configs.csv", index=False)
    S = V[V.task.isin(SELECT_ON)]
    land = S.groupby(["family", "rep", "clf_type", "clf"]).val_auroc.mean().reset_index().sort_values("val_auroc", ascending=False)
    best = land.iloc[0]
    fam = land.assign(fam=land.clf_type + " / " + land.family).groupby("fam").head(1)

    def report(rep_key, clf_key):
        r = {}
        for model in models:
            r[model] = {}
            for task, e in exps.items():
                y = (e["y"] == 0).astype(int); te = e["test"]; s = preds.get((model, task, rep_key, clf_key))
                if s is None:
                    continue
                row = V[(V.model == model) & (V.task == task) & (V.rep == rep_key) & (V.clf == clf_key)].iloc[0]
                r[model][task] = {"auroc": float(roc_auc_score(y[te], s)), "auroc_ci": _boot(1 - y[te], s, groups[te], int(cfg["evaluation"]["bootstrap"]), 0), "val_auroc": float(row.val_auroc),
                                  "n_test": int(len(te)), "n_test_unfaithful": int(y[te].sum()), "meta": json.loads(row.meta), "epochs": None if pd.isna(row.get("epochs")) else int(row.epochs)}
        return r
    res = {"selected": {"rep": best.rep, "clf": best.clf, "family": best.family, "clf_type": best.clf_type, "mean_val_auroc": float(best.val_auroc), "results": report(best.rep, best.clf)},
           "families": {f: {"rep": x.rep, "clf": x.clf, "mean_val_auroc": float(x.val_auroc),
                            "mean_test_auroc": float(V[(V.rep == x.rep) & (V.clf == x.clf) & V.task.isin(SELECT_ON)].test_auroc.mean()),
                            "test_by_task_goedel": {t: float(V[(V.rep == x.rep) & (V.clf == x.clf) & (V.task == t) & (V.model == models[0])].test_auroc.iloc[0]) for t in exps}}
                        for f, x in fam.set_index("fam").iterrows()},
           "landscape": [{"rep": r.rep, "clf_type": r.clf_type, "best_clf": r.clf, "mean_val_auroc": float(r.val_auroc)} for r in land.groupby(["rep", "clf_type"]).head(1).itertuples()],
           "grid": {"depths": DEPTHS, "multi": [list(m) for m in MULTI], "head_k": HEAD_K, "head_anchors": ["final", "lean_mean"], "linear_C": LIN_C, "mlp": MLP, "mlp_training": SC,
                    "select_on": SELECT_ON, "models": models, "seed": seed, "n_configs": int(len(land))}}
    (out / "sweep.json").write_text(json.dumps(res, indent=1, default=float))
    return {"selected": f"{best.rep} + {best.clf}", "mean_val_auroc": round(float(best.val_auroc), 4), "families": {f: (v["rep"], v["clf"], round(v["mean_val_auroc"], 3), round(v["mean_test_auroc"], 3)) for f, v in res["families"].items()}}


def lean_only_control(cfg: dict, models: Optional[List[str]] = None) -> dict:
    """The selected configuration (same family, k, classifier) read from the model when it sees the Lean statement
    alone.  Heads are re-ranked on the Lean-only training rows, so the control gets the same chance to pick its best
    heads.  Also reported: the pair probe's heads re-used on the Lean-only activations."""
    R = root(cfg); df = frame(cfg); seed = int(cfg["probe"]["random_seeds"][0])
    sw = json.loads((R / "sweep" / "sweep.json").read_text()); sl = sw["selected"]
    rep = next(r for r in reps() if r["key"] == sl["rep"]); clf = next(c for c in clfs() if c["key"] == sl["clf"])
    assert rep["family"] == "heads", "control written for a head-based selection"
    exps = {e["name"]: e for e in experiments(df, [seed]) if e["name"] in TASKS and e["seed"] in (0, seed)}
    groups = df.example_id.to_numpy(); out = {}
    for model in models or sw["grid"]["models"]:
        d = R / "activations" / model
        if not (d / "heads_lean_only_final.npy").exists():
            continue
        F = Feats(d, int(json.loads((d / "index.json").read_text())["n_layers"]), seed)
        F.heads["lean_only_final"] = np.load(d / "heads_lean_only_final.npy", mmap_mode="r")
        lo = {**rep, "anchor": "lean_only_final"}
        out[model] = {}
        for task, e in exps.items():
            y = (e["y"] == 0).astype(int); tr, va, te = e["train"], e["val"], e["test"]
            r_ = {}
            X, meta = F.get(lo, tr, y[tr])
            v, pred, _ = fit_score(clf, X[tr], y[tr], X[va], y[va], seed); s = pred(X[te])
            r_["lean_only_own_heads"] = {"auroc": float(roc_auc_score(y[te], s)), "auroc_ci": _boot(1 - y[te], s, groups[te], int(cfg["evaluation"]["bootstrap"]), 0), "val_auroc": v, "heads": meta["heads"][:16]}
            if model not in sl["results"]:                 # an encoder outside the sweep (e.g. qwen3_14b): own-heads control only
                r_["pair"] = None; out[model][task] = r_; continue
            pair_heads = sl["results"][model][task]["meta"]["heads"]
            Z = F.head_block("lean_only_final"); top = [(int(h[1:].split("H")[0]) - 1, int(h.split("H")[1])) for h in pair_heads]
            X2 = np.concatenate([Z[:, l, h] for l, h in top], axis=1)
            v2, pred2, _ = fit_score(clf, X2[tr], y[tr], X2[va], y[va], seed); s2 = pred2(X2[te])
            r_["lean_only_pair_heads"] = {"auroc": float(roc_auc_score(y[te], s2)), "auroc_ci": _boot(1 - y[te], s2, groups[te], int(cfg["evaluation"]["bootstrap"]), 0), "val_auroc": v2}
            r_["pair"] = {k: sl["results"][model][task][k] for k in ("auroc", "auroc_ci")}
            out[model][task] = r_
        log.info("[lean-only control/%s] %s", model, {t: round(x["lean_only_own_heads"]["auroc"], 3) for t, x in out[model].items()})
        del F
    p_ = R / "sweep" / "lean_only_control.json"
    prev = json.loads(p_.read_text()) if p_.exists() else {}
    p_.write_text(json.dumps({**prev, **out}, indent=1, default=float))
    return {m: {t: {k: round(v["auroc"], 3) for k, v in x.items() if v} for t, x in r.items()} for m, r in out.items()}
