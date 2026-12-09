"""Rerun the controls of the selected probe at another read position (default: the last Lean token with the
informal statement first, the best position in the position sweep).  Same configuration (top 64 heads, linear,
C = 0.01).  Writes <run>/extras_<pos>/: scores_<model>.npz (same layout as flp.extras), control_b.json,
seeds.json, lean_only.json; and judges/probe_vs_judge_extras_<pos>.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from flp import extras, judges
from flp.activations import position_files
from flp.build import root
from flp.positions import _top_heads
from flp.probes import _boot, experiments, frame
from flp.sweep import clfs, fit_score

TASKS = ["B1", "V1", "V6", "V4", "B1_all"] + [f"{p}_T{i}" for p in ("A", "M") for i in range(1, 7)] + ["U_T5", "U_T6"]
MODELS = ["goedel", "kimina", "herald", "stepfun"]


def _Z(R, m, pos):
    d = Path(R) / "activations" / m
    hd = json.loads((d / "heads_index.json").read_text())["head_dim"]
    Z = np.asarray(np.load(position_files(d, pos)[1], mmap_mode="r")).astype(np.float32)
    return Z.reshape(Z.shape[0], Z.shape[1], -1, hd)


def _fit(Z, e, seed):
    clf = next(c for c in clfs() if c["key"] == "linear|C=0.01")
    y = (e["y"] == 0).astype(int); tr, va, te = e["train"], e["val"], e["test"]
    top = _top_heads(Z, tr, y[tr], 64, seed); X = np.concatenate([Z[:, l, h] for l, h in top], 1)
    v, pred, _ = fit_score(clf, X[tr], y[tr], X[va], y[va], seed)
    return pred(X[te]), pred(X[va]), v


def run(cfg, pos="A_lean_last", models=None):
    R = root(cfg); df = frame(cfg); models = models or MODELS
    name = f"extras_{pos}"; out = R / name; out.mkdir(exist_ok=True)
    res = {"position": pos, "seeds": {}, "auroc": {}}
    for m in models:
        Z = _Z(R, m, pos)
        for sd in (42, 123, 456):
            exps = {e["name"]: e for e in experiments(df, [sd]) if e["name"] in TASKS and e["seed"] in (0, sd)}
            arr = {}
            for t, e in exps.items():
                s, sv, v = _fit(Z, e, sd)
                a = float(roc_auc_score((e["y"][e["test"]] == 0).astype(int), s))
                res["seeds"].setdefault(m, {}).setdefault(t, {})[sd] = {"val": v, "test": a}
                if sd == 42:
                    arr[f"{t}_test"], arr[f"{t}_idx"], arr[f"{t}_val"] = s, e["test"], sv
                    res["auroc"].setdefault(m, {})[t] = {"auroc": a, "auroc_ci": _boot((e["y"][e["test"]] != 0).astype(int) * 0 + (e["y"][e["test"]] == 1).astype(int), s, df.example_id.to_numpy()[e["test"]], int(cfg["evaluation"]["bootstrap"]), 0)}
            if sd == 42:
                np.savez(out / f"scores_{m}.npz", **arr)
        del Z
    # Control B and the judge comparison with the same code as at the final token
    extras.EXTRAS_DIR = name
    try:
        res["control_b"] = extras.control_b(cfg, models)
    finally:
        extras.EXTRAS_DIR = "extras"
    res["probe_vs_judge"] = judges.probe_vs_judge(cfg, extras_dir=name, models=models)
    lo = json.loads((R / "sweep" / "lean_only_control.json").read_text())
    res["lean_only"] = {m: {t: {"pair_here": res["auroc"][m][t]["auroc"], "lean_only": lo[m][t]["lean_only_own_heads"]["auroc"]} for t in ("B1", "V1", "V6") if t in lo.get(m, {})} for m in models}
    sp = out / "summary.json"
    if sp.exists():                                  # merge with earlier runs for other encoders
        prev = json.loads(sp.read_text())
        for k in ("seeds", "auroc", "control_b", "probe_vs_judge", "lean_only"):
            if isinstance(prev.get(k), dict) and isinstance(res.get(k), dict):
                res[k] = {**prev[k], **res[k]}
    sp.write_text(json.dumps(res, indent=1, default=float))
    return {m: {t: round(x["auroc"], 3) for t, x in r.items()} for m, r in res["auroc"].items()}
