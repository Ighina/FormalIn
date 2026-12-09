"""Reporting items, Control B and seed repeats for the selected probe (2026-12-03).

All three need per-row test scores, which the sweep does not store, so the selected configuration (and, for the
seed repeats, the best configuration of each family) is refitted here exactly as in ``flp.sweep``.

  scores      refit -> <run>/extras/scores_<model>.npz  (test scores of B1, V1, V6, V4, A_T*, with row indices)
  reporting   confusion matrices, taxonomy comparison plot, results by perturbation level and by subtype,
              overlap between the two source datasets            -> <run>/extras/reporting.json + figures
  control-b   do the classes differ in surface form, and does the probe survive when they do not?
              (a) each unfaithful variant against its own original only (same problem: matched by construction)
              (b) coarsened exact matching of unfaithful and faithful test rows on length, numerals and operators
              (c) AUROC within length bins                           -> <run>/extras/control_b.json
  seeds       seeds 42, 123, 456 for the best configuration of each family: changes the training rows used to
              rank heads, the MLP initialisation and the balancing of negatives   -> <run>/extras/seeds.json
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from flp.build import rj, root
from flp.probes import _boot, experiments, frame, surface
from flp.sweep import Feats, clfs, fit_score, reps

log = logging.getLogger("flp")
TASKS = ["B1", "V1", "V6", "V4", "A_T1", "A_T2", "A_T3", "A_T4", "A_T5", "A_T6", "U_T5", "U_T6", "B1_all"]
MODELS = ["goedel", "kimina", "herald", "stepfun"]


EXTRAS_DIR = "extras"          # flp.poscontrols switches this to rerun the controls at another read position


def _setup(cfg):
    R = root(cfg); df = frame(cfg); out = R / EXTRAS_DIR; out.mkdir(exist_ok=True)
    sw = json.loads((R / "sweep" / "sweep.json").read_text())
    return R, df, out, sw


def _fit_config(F, rep_key, clf_key, e, seed):
    rep = next(r for r in reps() if r["key"] == rep_key); clf = next(c for c in clfs() if c["key"] == clf_key)
    y = (e["y"] == 0).astype(int); tr, va, te = e["train"], e["val"], e["test"]
    X, meta = F.get(rep, tr, y[tr])
    F.seed = seed
    v, pred, extra = fit_score(clf, X[tr], y[tr], X[va], y[va], seed)
    return pred(X[te]).astype(np.float64), pred(X[va]).astype(np.float64), v


def scores(cfg: dict, models: Optional[List[str]] = None) -> dict:
    R, df, out, sw = _setup(cfg); seed = int(cfg["probe"]["random_seeds"][0]); sl = sw["selected"]
    exps = {e["name"]: e for e in experiments(df, [seed]) if e["name"] in TASKS and e["seed"] in (0, seed)}
    res = {}
    for m in models or MODELS:
        d = R / "activations" / m
        F = Feats(d, int(json.loads((d / "index.json").read_text())["n_layers"]), seed)
        arr = {}
        for t, e in exps.items():
            s, sv, v = _fit_config(F, sl["rep"], sl["clf"], e, seed)
            arr[f"{t}_test"], arr[f"{t}_idx"], arr[f"{t}_val"] = s, e["test"], sv
            res.setdefault(m, {})[t] = float(roc_auc_score((e["y"][e["test"]] == 0).astype(int), s))
        np.savez(out / f"scores_{m}.npz", **arr)
        log.info("[extras/scores/%s] %s", m, {k: round(v, 3) for k, v in res[m].items()})
        del F
    return res


def _load_scores(out: Path, m: str):
    z = np.load(out / f"scores_{m}.npz")
    return {k[:-5]: (z[k[:-5] + "_idx"], z[k]) for k in z.files if k.endswith("_test")}


def _auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


# ---------------------------------------------------------------------------------------------------- reporting
def reporting(cfg: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R, df, out, sw = _setup(cfg)
    groups = df.example_id.to_numpy(); unf = df.group.isin(["primary_unfaithful", "validity_preserving", "validity_preserving_component_differs"]).to_numpy()
    rep = {"confusion": {}, "by_level": {}, "by_subtype": {}, "taxonomy": {}}
    for m in MODELS:
        if not (out / f"scores_{m}.npz").exists():
            continue
        S = _load_scores(out, m)
        z = np.load(out / f"scores_{m}.npz")
        # confusion matrices at the threshold chosen on validation (Youden), and at the classifier's own 0
        rep["confusion"][m] = {}
        e_all = {e["name"]: e for e in experiments(df, [int(cfg["probe"]["random_seeds"][0])]) if e["seed"] in (0, int(cfg["probe"]["random_seeds"][0]))}
        for t, (idx, s) in S.items():
            e = e_all[t]; yv = (e["y"][e["val"]] == 0).astype(int); sv = z[f"{t}_val"]
            from sklearn.metrics import roc_curve
            fpr, tpr, thr = roc_curve(yv, sv); th = float(thr[np.argmax(tpr - fpr)])
            y = (e["y"][idx] == 0).astype(int)
            cm = confusion_matrix(y, (s >= th).astype(int), labels=[0, 1])
            rep["confusion"][m][t] = {"threshold": th, "matrix": cm.tolist(), "labels": ["faithful", "unfaithful"],
                                      "recall_unfaithful": float(cm[1, 1] / max(1, cm[1].sum())), "false_alarm": float(cm[0, 1] / max(1, cm[0].sum()))}
        # by level and subtype: joint probe on both kinds (V4) and on truth-flipping (B1), each slice vs test originals
        rep["by_level"][m], rep["by_subtype"][m] = {}, {}
        for t in ("B1", "V4"):
            idx, s = S[t]; sub = df.iloc[idx]; o = (sub.group == "original").to_numpy()
            for col, key in (("level", "by_level"), ("subtype", "by_subtype")):
                for val, g in sub[~o].groupby([sub.taxonomy[~o], sub[col][~o]] if col == "subtype" else sub[col][~o]):
                    msk = sub.index.isin(g.index)
                    yy = np.r_[np.ones(msk.sum()), np.zeros(o.sum())]; ss = np.r_[s[msk], s[o]]
                    name = "/".join(val) if isinstance(val, tuple) else str(val)
                    rep[key][m].setdefault(t, {})[name] = {"n": int(msk.sum()), "auroc": _auc(yy, ss)}
        # taxonomy comparison: specialised probe, joint probe restricted to the category, category unseen
        lin = json.loads((R / "results" / m / "selected.json").read_text())
        idx, s = S["B1"]; sub = df.iloc[idx]; o = (sub.group == "original").to_numpy()
        for c in ("T1", "T2", "T3", "T4"):
            msk = (sub.taxonomy == c).to_numpy()
            ai, asc = S[f"A_{c}"]; ya = (df.group.iloc[ai] != "original").to_numpy().astype(int)
            rep["taxonomy"].setdefault(m, {})[c] = {"specialised": _auc(ya, asc), "joint": _auc(np.r_[np.ones(msk.sum()), np.zeros(o.sum())], np.r_[s[msk], s[o]]),
                                                    "unseen_linear_one_layer": lin.get(f"C1_{c}|final", {}).get("auroc"), "n_test": int(msk.sum())}
    # figures: confusion matrices (Goedel) and taxonomy comparison (all models)
    figdir = out / "figures"; figdir.mkdir(exist_ok=True)
    if "goedel" in rep["confusion"]:
        ts = [t for t in ("A_T1", "A_T2", "A_T3", "A_T4", "B1", "V1", "V6", "V4") if t in rep["confusion"]["goedel"]]
        fig, axs = plt.subplots(2, 4, figsize=(12, 6))
        for ax, t in zip(axs.flat, ts):
            cm = np.array(rep["confusion"]["goedel"][t]["matrix"])
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]}\n{cm[i, j] / max(1, cm[i].sum()):.0%}", ha="center", va="center", fontsize=9, color="white" if cm[i, j] / max(1, cm[i].sum()) > 0.6 else "black")
            ax.set_xticks([0, 1], ["faithful", "unfaithful"], fontsize=8); ax.set_yticks([0, 1], ["faithful", "unfaithful"], fontsize=8)
            ax.set_title(t, fontsize=10); ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("true", fontsize=8)
        fig.suptitle("Goedel, selected probe: test confusion matrices at the validation-chosen threshold", fontsize=10); fig.tight_layout()
        fig.savefig(figdir / "confusion_goedel.png", dpi=140); plt.close(fig)
    if rep["taxonomy"]:
        fig, axs = plt.subplots(1, len(rep["taxonomy"]), figsize=(3.2 * len(rep["taxonomy"]), 3.4), sharey=True)
        axs = np.atleast_1d(axs)
        for ax, (m, tx) in zip(axs, rep["taxonomy"].items()):
            cats = list(tx); x = np.arange(len(cats)); w = 0.26
            for k, (key, lab, col) in enumerate((("specialised", "specialised", "#2a78d6"), ("joint", "joint", "#1baf7a"), ("unseen_linear_one_layer", "category unseen*", "#eb6834"))):
                vals = [tx[c][key] if tx[c][key] is not None else np.nan for c in cats]
                ax.bar(x + (k - 1) * w, vals, w, color=col, label=lab)
            ax.set_xticks(x, cats); ax.set_ylim(0.5, 1.0); ax.set_title(m, fontsize=10); ax.axhline(0.5, color="#999", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        axs[0].set_ylabel("test AUROC")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.93))
        fig.suptitle("Truth-flipping edits by category (* linear one-layer probe; the others use the selected head probe)", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.savefig(figdir / "taxonomy_comparison.png", dpi=140); plt.close(fig)
    rep["overlap"] = overlap(cfg)
    (out / "reporting.json").write_text(json.dumps(rep, indent=1, default=float))
    return {"figures": [str(p) for p in sorted(figdir.glob("*.png"))], "overlap": rep["overlap"]["summary"]}


def overlap(cfg: dict) -> dict:
    """Near-duplicates between the two sources: each sampled miniF2F problem against every Lean-Workbook problem
    (57,321), by TF-IDF cosine of the informal statement (character 3-5-grams) and of the Lean statement."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from flp import datasets as D
    ds = {d["name"]: d for d in cfg["datasets"]}
    orig = [r for r in rj(root(cfg) / "originals.jsonl") if r["dataset"] == "miniF2F"]
    wb = D.load_lean_workbook(ds["Lean-Workbook"]["root"], ds["Lean-Workbook"]["version"])
    res = {}
    for field in ("natural_language", "lean_statement"):
        strip = (lambda s: s) if field == "natural_language" else (lambda s: " ".join(s.split(":", 1)[-1].split()) if ":" in s else s)
        a = [strip(r[field]) for r in orig]; b = [strip(r[field]) for r in wb]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit(a + b)
        A, B = vec.transform(a), vec.transform(b)
        best = np.zeros(len(a)); arg = np.zeros(len(a), int)
        for i0 in range(0, B.shape[0], 5000):
            sim = (A @ B[i0:i0 + 5000].T).toarray()
            j = sim.argmax(1); v = sim[np.arange(len(a)), j]
            upd = v > best; best[upd] = v[upd]; arg[upd] = j[upd] + i0
        res[field] = {"max_cosine": best.tolist(), "n_ge_0.9": int((best >= 0.9).sum()), "n_ge_0.8": int((best >= 0.8).sum()),
                      "examples": [{"minif2f": orig[i]["example_id"], "workbook": wb[int(arg[i])]["example_id"], "cos": float(best[i]),
                                    "a": a[i][:160], "b": b[int(arg[i])][:160]} for i in np.argsort(-best)[:5]]}
    res["summary"] = {f: {"n_minif2f": len(orig), "near_duplicates_cos>=0.9": res[f]["n_ge_0.9"], "cos>=0.8": res[f]["n_ge_0.8"]} for f in ("natural_language", "lean_statement")}
    return res


# ---------------------------------------------------------------------------------------------------- control B
def control_b(cfg: dict, models: Optional[List[str]] = None) -> dict:
    R, df, out, sw = _setup(cfg)
    Xs = surface(df); feat_names = ["chars", "tokens", "numerals", "operators", "identifiers", "parentheses", "logical", "minus"]
    groups = df.example_id.to_numpy(); B = int(cfg["evaluation"]["bootstrap"])
    res = {"surface_means": {}, "models": {}}
    e_all = {e["name"]: e for e in experiments(df, [int(cfg["probe"]["random_seeds"][0])]) if e["seed"] in (0, int(cfg["probe"]["random_seeds"][0]))}
    for t in ("B1", "V1", "V6"):
        e = e_all[t]; idx = e["test"]; y = (e["y"][idx] == 0).astype(int)
        res["surface_means"][t] = {n: {"faithful": float(Xs[idx][y == 0, i].mean()), "unfaithful": float(Xs[idx][y == 1, i].mean()),
                                       "auroc_alone": _auc(y, Xs[idx][:, i])} for i, n in enumerate(feat_names)}
    cbp = out / "control_b.json"
    if cbp.exists() and models:
        res["models"] = json.loads(cbp.read_text()).get("models", {})
    for m in models or MODELS:
        if not (out / f"scores_{m}.npz").exists():
            continue
        S = _load_scores(out, m); r = {}
        for t in ("B1", "V1", "V6"):
            idx, s = S[t]; e = e_all[t]; y = (e["y"][idx] == 0).astype(int); sub = df.iloc[idx].reset_index(drop=True)
            x = Xs[idx]
            # (a) each unfaithful variant against its own original
            pos = {k: s[i] for i, k in enumerate(sub.key) if sub.group[i] == "original"} if t != "V6" else None
            if pos is not None:
                pairs = [(s[i], pos[sub.example_id[i]]) for i in range(len(sub)) if y[i] == 1 and sub.example_id[i] in pos]
                wins = np.array([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs])
                dl = np.array([x[i, 1] for i in range(len(sub)) if y[i] == 1 and sub.example_id[i] in pos]) - np.array([x[list(sub.key).index(sub.example_id[i]), 1] for i in range(len(sub)) if y[i] == 1 and sub.example_id[i] in pos])
                r.setdefault(t, {})["own_original"] = {"pairs": len(pairs), "share_ranked_above_own_original": float(wins.mean()) if len(wins) else None,
                                                       "median_token_difference": float(np.median(dl)) if len(dl) else None}
            # (b) coarsened exact matching on token count (4 quantile bins), numerals (0/1-2/3+) and operators (tertiles)
            q = lambda v, k: np.digitize(v, np.quantile(v, np.linspace(0, 1, k + 1)[1:-1]))
            cell = q(x[:, 1], 4) * 100 + np.digitize(x[:, 2], [1, 3]) * 10 + q(x[:, 3], 3)
            keep = np.zeros(len(y), bool); w = np.zeros(len(y))
            for c in np.unique(cell):
                a = (cell == c)
                if (y[a] == 1).any() and (y[a] == 0).any():
                    keep |= a
                    n1, n0 = (y[a] == 1).sum(), (y[a] == 0).sum()
                    w[a & (y == 1)] = 1.0; w[a & (y == 0)] = n1 / n0          # weight faithful rows to the unfaithful distribution
            ym, sm, wm = y[keep], s[keep], w[keep]
            sx = Xs[idx][keep]
            surf = {n: float(roc_auc_score(ym, sx[:, i], sample_weight=wm)) for i, n in enumerate(feat_names)} if 0 < ym.sum() < len(ym) else {}
            r.setdefault(t, {})["matched"] = {"kept": int(keep.sum()), "of": int(len(y)), "unfaithful_kept": int(ym.sum()), "faithful_kept": int((1 - ym).sum()),
                                              "auroc_weighted": float(roc_auc_score(ym, sm, sample_weight=wm)) if 0 < ym.sum() < len(ym) else None,
                                              "auroc_unmatched": _auc(y, s), "surface_auroc_after_matching": surf}
            # (c) within token-length quartiles
            bins = q(x[:, 1], 4)
            r[t]["by_length_quartile"] = {int(b): {"n": int((bins == b).sum()), "unfaithful": int(y[bins == b].sum()), "auroc": _auc(y[bins == b], s[bins == b])} for b in np.unique(bins)}
        res["models"][m] = r
        log.info("[control-b/%s] %s", m, {t: (v.get("own_original", {}).get("share_ranked_above_own_original"), v["matched"]["auroc_weighted"]) for t, v in r.items()})
    (out / "control_b.json").write_text(json.dumps(res, indent=1, default=float))
    return {m: {t: {"own_original": v.get("own_original", {}).get("share_ranked_above_own_original"), "matched": v["matched"]["auroc_weighted"], "unmatched": v["matched"]["auroc_unmatched"]}
                for t, v in r.items()} for m, r in res["models"].items()}


# ---------------------------------------------------------------------------------------------------- seeds
def seeds(cfg: dict, seed_list=(42, 123, 456), models: Optional[List[str]] = None) -> dict:
    R, df, out, sw = _setup(cfg)
    fams = {f: (v["rep"], v["clf"]) for f, v in sw["families"].items()}
    rows = []
    for sd in seed_list:
        exps = {e["name"]: e for e in experiments(df, [sd]) if e["name"] in ("B1", "V1", "V6") and e["seed"] in (0, sd)}
        for m in models or MODELS:
            d = R / "activations" / m
            F = Feats(d, int(json.loads((d / "index.json").read_text())["n_layers"]), sd)
            for f, (rk, ck) in fams.items():
                for t, e in exps.items():
                    s, _, v = _fit_config(F, rk, ck, e, sd)
                    rows.append({"seed": sd, "model": m, "family": f, "task": t, "val_auroc": v, "test_auroc": float(roc_auc_score((e["y"][e["test"]] == 0).astype(int), s))})
            log.info("[seeds] seed %d %s done", sd, m)
            del F
    D = pd.DataFrame(rows); D.to_csv(out / "seeds.csv", index=False)
    agg = D.groupby(["family", "seed"])[["val_auroc", "test_auroc"]].mean().reset_index()
    summ = {f: {"val_mean": float(g.val_auroc.mean()), "val_sd": float(g.val_auroc.std(ddof=0)), "test_mean": float(g.test_auroc.mean()), "test_sd": float(g.test_auroc.std(ddof=0)),
                "by_seed_val": g.set_index("seed").val_auroc.round(4).to_dict()} for f, g in agg.groupby("family")}
    winner = {int(sd): agg[agg.seed == sd].sort_values("val_auroc", ascending=False).family.iloc[0] for sd in seed_list}
    per = D.groupby(["model", "task", "family"]).test_auroc.agg(["mean", "std"]).reset_index()
    res = {"families": summ, "validation_winner_by_seed": winner,
           "selected_per_model_task": {f"{r.model}/{r.task}": {"mean": float(r["mean"]), "sd": float(r["std"])} for _, r in per[per.family == "linear / heads"].iterrows()}}
    (out / "seeds.json").write_text(json.dumps(res, indent=1, default=float))
    return {"winner_by_seed": winner, "families": {f: (round(v["val_mean"], 4), round(v["val_sd"], 4), round(v["test_mean"], 4), round(v["test_sd"], 4)) for f, v in summ.items()}}
