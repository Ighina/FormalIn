"""Probe experiments (label 1 = faithful, 0 = unfaithful).

  A_Ti      taxonomy-specific: faithful originals vs confirmed non-equivalent Ti perturbations
  B1        joint: faithful originals vs all categories, negatives balanced across categories in training
  B2        B1 with confirmed-equivalent controls added to the faithful class in training   (secondary)
  C1_Ti     cross-taxonomy: trained on the other categories, tested on Ti
  C2        equivalent controls scored by the A and B probes: are they called unfaithful because the text changed?
  D1..D4    within and across datasets (joint setting)
  E_*       controls: B1 on activations of the Lean statement alone; surface statistics; TF-IDF of the Lean text

One linear probe (logistic regression on standardised activations, class-weighted) per experiment and layer; C and
the reported layer are chosen on the validation problems, never on test.  Variants of a problem share its split.
Metrics treat *unfaithful* as the class to detect for precision / recall / F1; AUROC and AUPRC likewise.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from flp.activations import row_key
from flp.build import rj, root

log = logging.getLogger("flp")
CATS = ["T1", "T2", "T3", "T4"]


def frame(cfg: dict) -> pd.DataFrame:
    df = pd.DataFrame(rj(root(cfg) / "dataset.jsonl"))
    df = df[df.elaboration_status == "success"].reset_index(drop=True)
    df["key"] = df.perturbation_id.where(df.perturbation_id.notna(), df.example_id)      # pandas turns a missing id into NaN, which is truthy
    return df


def experiments(df: pd.DataFrame, seeds: List[int]) -> List[dict]:
    """Each experiment: name, setting, train/val/test row indices (into df), seed."""
    orig = df.group == "original"; neg = df.group == "primary_unfaithful"; ctl = df.group == "equivalent_control"
    # the faithful pool: originals that have at least one confirmed-unfaithful variant in *some* category keep the
    # comparison about the edit, not about which problems could be perturbed; the pool is the same for every probe
    S = {s: (df.split == s).to_numpy() for s in ("train", "validation", "test")}
    ix = lambda m: np.flatnonzero(m)
    exps = []

    vp = df.group.isin(["validity_preserving", "validity_preserving_component_differs"]); vpc = df.group == "validity_preserving_component_differs"
    # T5/T6 were added on 2026-12-09.  The main comparisons stay on the original four categories so that their numbers
    # remain comparable; T5/T6 get their own probes, an unseen-category test and a joint probe over all categories.
    core = df.taxonomy.isin(CATS).to_numpy() | (df.taxonomy == "ORIG").to_numpy() | (df.taxonomy == "EQ").to_numpy()
    neg_all = neg.copy(); neg = neg & core; vp = vp & core; vpc = vpc & core
    present = [t for t in ("T1", "T2", "T3", "T4", "T5", "T6") if (neg_all & (df.taxonomy == t)).any()]
    y_flip = np.where(neg_all, 0, np.where(orig | ctl, 1, -1)).astype(np.int8)
    y_vp = np.where(vp, 0, np.where(orig | ctl, 1, -1)).astype(np.int8)
    y_any = np.where(neg | vp, 0, np.where(orig | ctl, 1, -1)).astype(np.int8)

    def add(name, setting, tr, va, te, seed=0, y=None, **kw):
        exps.append({"name": name, "setting": setting, "train": ix(tr), "val": ix(va), "test": ix(te), "seed": seed, "y": y_flip if y is None else y, **kw})
    for t in present:
        nt = neg_all & (df.taxonomy == t)
        m = orig | nt
        add(f"A_{t}", "taxonomy_specific", m & S["train"], m & S["validation"], m & S["test"], taxonomy=t)
        # problem-matched (2026-12-06; one edit per problem since 2026-12-09): the faithful side is the originals of the
        # problems that contributed an edit of this category, and each such problem contributes exactly one edit, so
        # neither "which problems have such edits" nor "which have many" can be learned from the informal text
        first = df[nt].sort_values("perturbation_id").drop_duplicates("example_id").index      # ids are sha1-derived: a fixed, arbitrary pick
        one = np.zeros(len(df), bool); one[first] = True
        mm = (orig & df.example_id.isin(set(df.example_id[nt]))) | one
        add(f"M_{t}", "taxonomy_specific_matched", mm & S["train"], mm & S["validation"], mm & S["test"], taxonomy=t)
        if t not in CATS:                                    # a new category, never seen by a probe trained on T1-T4
            add(f"U_{t}", "unseen_new_category", (orig | neg) & S["train"], (orig | neg) & S["validation"], (orig | nt) & S["test"], taxonomy=t)
    if any(t not in CATS for t in present):
        add("B1_all", "joint_all_categories", (orig | neg_all) & S["train"], (orig | neg_all) & S["validation"], (orig | neg_all) & S["test"])
    for seed in seeds:
        rng = np.random.default_rng(seed)
        ntr = neg & S["train"]
        k = min(int((ntr & (df.taxonomy == t)).sum()) for t in CATS)
        bal = np.zeros(len(df), bool)
        for t in CATS:
            c = ix(ntr & (df.taxonomy == t)); bal[rng.choice(c, k, replace=False) if k and len(c) > k else c] = True
        joint = orig | neg
        add("B1", "joint", (orig & S["train"]) | bal, joint & S["validation"], joint & S["test"], seed, per_category=k)
        add("B2", "joint_with_controls", ((orig | ctl) & S["train"]) | bal, (joint | ctl) & S["validation"], joint & S["test"], seed)
        for t in CATS:
            others = neg & (df.taxonomy != t)
            add(f"C1_{t}", "cross_taxonomy", (orig | others) & S["train"], (orig | others) & S["validation"], (orig | (neg & (df.taxonomy == t))) & S["test"], seed, taxonomy=t)
    # ---- the second negative class: the statement is still a theorem and says something else (2026-12-02)
    add("V1", "validity_preserving", (orig | vp) & S["train"], (orig | vp) & S["validation"], (orig | vp) & S["test"], y=y_vp)
    add("V2", "flip_to_preserving", (orig | neg) & S["train"], (orig | neg) & S["validation"], (orig | vp) & S["test"], y=y_any)
    add("V3", "preserving_to_flip", (orig | vp) & S["train"], (orig | vp) & S["validation"], (orig | neg) & S["test"], y=y_any)
    for seed in seeds:
        rng = np.random.default_rng(seed + 1)
        c = ix(neg & S["train"]); k = int((vp & S["train"]).sum())
        bal = np.zeros(len(df), bool); bal[rng.choice(c, min(k, len(c)), replace=False)] = True
        add("V4", "joint_both_kinds", ((orig | vp) & S["train"]) | bal, (orig | vp | neg) & S["validation"], (orig | vp | neg) & S["test"], seed, y=y_any)
    add("V5", "preserving_certified_only_test", (orig | vp) & S["train"], (orig | vp) & S["validation"], (orig | vpc) & S["test"], y=y_vp)
    add("V6", "preserving_vs_controls", (ctl | vp) & S["train"], (ctl | vp) & S["validation"], (ctl | vp) & S["test"], y=y_vp)
    ds = {"miniF2F": (df.dataset == "miniF2F").to_numpy(), "Lean-Workbook": (df.dataset == "Lean-Workbook").to_numpy()}
    joint = (orig | neg).to_numpy()
    for name, a, b in (("D1", "miniF2F", "miniF2F"), ("D2", "Lean-Workbook", "Lean-Workbook"), ("D3", "miniF2F", "Lean-Workbook"), ("D4", "Lean-Workbook", "miniF2F")):
        add(name, "cross_dataset" if a != b else "within_dataset", joint & ds[a] & S["train"], joint & ds[a] & S["validation"], joint & ds[b] & S["test"], train_dataset=a, test_dataset=b)
    return exps


def metrics(y: np.ndarray, p_unf: np.ndarray) -> dict:
    """``y`` 1 = faithful; ``p_unf`` = score for unfaithful."""
    u = (y == 0).astype(int); pred = (p_unf >= 0.5).astype(int)
    if u.min() == u.max():
        return {"n": int(len(y)), "n_unfaithful": int(u.sum())}
    return {"n": int(len(y)), "n_unfaithful": int(u.sum()), "accuracy": float(accuracy_score(u, pred)), "precision": float(precision_score(u, pred, zero_division=0)),
            "recall": float(recall_score(u, pred, zero_division=0)), "f1": float(f1_score(u, pred, zero_division=0)), "auroc": float(roc_auc_score(u, p_unf)),
            "auprc": float(average_precision_score(u, p_unf)), "confusion": confusion_matrix(u, pred, labels=[0, 1]).tolist()}


def _fit(X, y, C, seed):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=400, random_state=seed).fit(X, y)


def _layer_job(path: str, layer: int, y: np.ndarray, exps: List[dict], Cs: List[float], extra_idx: Dict[str, np.ndarray]) -> List[dict]:
    X = np.asarray(np.load(path, mmap_mode="r")[:, layer]).astype(np.float32)
    out = []
    for e in exps:
        tr, va, te = e["train"], e["val"], e["test"]; y = e["y"]
        if len(tr) < 20 or len(set(y[tr])) < 2 or len(set(y[va])) < 2 or len(set(y[te])) < 2:
            out.append({"name": e["name"], "seed": e["seed"], "layer": layer, "status": "too_few_examples"}); continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Z = lambda idx: (X[idx] - mu) / sd
        best = None
        for C in Cs:
            clf = _fit(Z(tr), 1 - y[tr], C, e["seed"])                  # the probe predicts "unfaithful"
            a = roc_auc_score(1 - y[va], clf.predict_proba(Z(va))[:, 1])
            if best is None or a > best[0]:
                best = (a, C, clf)
        a, C, clf = best
        row = {"name": e["name"], "seed": e["seed"], "layer": layer, "status": "ok", "C": C, "val_auroc": float(a), **{k: v for k, v in metrics(y[te], clf.predict_proba(Z(te))[:, 1]).items()},
               "test_scores": clf.predict_proba(Z(te))[:, 1].astype(np.float32).tolist(),
               "extra": {k: clf.predict_proba(Z(idx))[:, 1].astype(np.float32).tolist() for k, idx in extra_idx.items() if len(idx)} if e["name"] in ("B1", "B2") or e["name"].startswith("A_") else {}}
        out.append(row)
    return out


def _boot(y, s, groups, n, seed):
    rng = np.random.default_rng(seed); ids = np.unique(groups); rows = {g: np.flatnonzero(groups == g) for g in ids}; vals = []
    for _ in range(n):
        b = np.concatenate([rows[g] for g in rng.choice(ids, len(ids), replace=True)])
        if len(set(y[b])) == 2:
            vals.append(roc_auc_score(1 - y[b], s[b]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals else [None, None]


def surface(df: pd.DataFrame) -> np.ndarray:
    from flp.lean_syntax import tokenize
    rows = []
    for s in df.lean:
        toks, _ = tokenize(s)
        rows.append([len(s), len(toks), sum(t.kind == "num" for t in toks), sum(t.kind == "op" for t in toks), sum(t.kind == "ident" for t in toks),
                     sum(t.text in "()" for t in toks), sum(t.text in ("¬", "∀", "∃", "∧", "∨", "→") for t in toks), sum(t.text == "-" for t in toks)])
    return np.asarray(rows, dtype=np.float32)


def run(cfg: dict, models: Optional[List[str]] = None) -> dict:
    R = root(cfg); df = frame(cfg)
    y = df.label.fillna(-1).astype(int).to_numpy()
    seeds = [int(s) for s in cfg["probe"]["random_seeds"]]
    exps = experiments(df, seeds)
    S_test = (df.split == "test").to_numpy()
    extra_idx = {g: np.flatnonzero((df.group == g).to_numpy() & S_test) for g in ("equivalent_control", "validity_preserving", "validity_preserving_component_differs", "unresolved", "perturbation_equivalent")}
    summary = {}
    for model in models or [cfg["model"]["primary"]] + list(cfg["model"].get("also", [])):
        d = R / "activations" / model
        if not (d / "index.json").exists():
            continue
        idx = json.loads((d / "index.json").read_text())
        assert idx["keys"] == df.key.tolist(), "activations and dataset are out of step: re-run extract"
        out = R / "results" / model; out.mkdir(parents=True, exist_ok=True)
        L = int(idx["n_layers"]) + 1
        allrows = []
        for anchor, names in (("final", None), ("lean_only_final", {"B1", "V1", "V4", "V6"}), ("lean_mean", {"B1", "V1"})):
            ex = [e for e in exps if names is None or e["name"] in names]
            res = Parallel(n_jobs=min(L, 40))(delayed(_layer_job)(str(d / f"{anchor}.npy"), l, y, ex, cfg["probe"]["C"], extra_idx if anchor == "final" else {}) for l in range(L))
            for rows in res:
                for r in rows:
                    r["anchor"] = anchor; allrows.append(r)
        res_df = pd.DataFrame(allrows)
        ok = res_df[res_df.status == "ok"]
        # layer chosen on validation, per (experiment, anchor): mean validation AUROC over seeds
        sel = {}
        for (name, anchor), g in ok.groupby(["name", "anchor"]):
            best = g.groupby("layer").val_auroc.mean().idxmax()
            rows = g[g.layer == best]
            e = next(x for x in exps if x["name"] == name)
            r0 = rows.iloc[0]
            te = e["test"]; s = np.asarray(r0.test_scores); y = e["y"]
            entry = {"layer": int(best), "val_auroc": float(rows.val_auroc.mean()), "seeds": int(len(rows)),
                     **{m: float(rows[m].mean()) for m in ("accuracy", "precision", "recall", "f1", "auroc", "auprc")},
                     "auroc_sd_over_seeds": float(rows.auroc.std(ddof=0)), "auroc_ci": _boot(y[te], s, df.example_id.to_numpy()[te], int(cfg["evaluation"]["bootstrap"]), 0),
                     "n_test": int(r0.n), "n_test_unfaithful": int(r0.n_unfaithful), "confusion": r0.confusion, "n_train": int(len(e["train"])), "n_train_unfaithful": int((y[e["train"]] == 0).sum()), "setting": e["setting"]}
            if anchor == "final":
                if name == "V4":       # joint over both kinds: each kind against the test originals
                    grp = df.group.to_numpy()[te]; o_ = grp == "original"
                    kinds = {"validity_flipping": grp == "primary_unfaithful", "validity_preserving": np.isin(grp, ["validity_preserving", "validity_preserving_component_differs"]),
                             "validity_preserving_certified": grp == "validity_preserving_component_differs"}
                    entry["per_kind"] = {k: {"n": int(m.sum()), "auroc": float(roc_auc_score(np.r_[np.ones(m.sum()), np.zeros(o_.sum())], np.r_[s[m], s[o_]])) if m.sum() and o_.sum() else None,
                                             "called_unfaithful": float((s[m] >= 0.5).mean()) if m.sum() else None} for k, m in kinds.items()}
                if name == "B1":       # joint probe, per-category test AUROC (faithful test originals vs that category)
                    tax = df.taxonomy.to_numpy()[te]
                    entry["per_category"] = {t: (float(roc_auc_score(1 - y[te][(tax == t) | (tax == "ORIG")], s[(tax == t) | (tax == "ORIG")])) if ((tax == t).sum() and (tax == "ORIG").sum()) else None) for t in CATS}
                    entry["per_dataset"] = {}
                    dsn = df.dataset.to_numpy()[te]
                    for dn in np.unique(dsn):
                        m = dsn == dn
                        entry["per_dataset"][dn] = float(roc_auc_score(1 - y[te][m], s[m])) if len(set(y[te][m])) == 2 else None
                ext = r0.extra if isinstance(r0.extra, dict) else {}
                if ext:
                    neg_s, pos_s = s[y[te] == 0], s[y[te] == 1]
                    entry["other_groups"] = {}
                    for gname, sc in ext.items():
                        sc = np.asarray(sc)
                        entry["other_groups"][gname] = {"n": int(len(sc)), "called_unfaithful": float((sc >= 0.5).mean()), "mean_score": float(sc.mean()),
                                                        "auroc_vs_originals": float(roc_auc_score(np.r_[np.ones(len(sc)), np.zeros(len(pos_s))], np.r_[sc, pos_s])) if len(pos_s) else None,
                                                        "auroc_unfaithful_vs_group": float(roc_auc_score(np.r_[np.ones(len(neg_s)), np.zeros(len(sc))], np.r_[neg_s, sc])) if len(neg_s) else None}
                    entry["originals_called_unfaithful"] = float((pos_s >= 0.5).mean()); entry["unfaithful_called_unfaithful"] = float((neg_s >= 0.5).mean())
            sel[f"{name}|{anchor}"] = entry
        # text-only controls on the joint setting
        from sklearn.feature_extraction.text import TfidfVectorizer
        Xs = surface(df)
        for en, suffix in (("B1", ""), ("V1", "_V1"), ("V6", "_V6")):
            e = next(x for x in exps if x["name"] == en)
            tr, va, te = e["train"], e["val"], e["test"]; y = e["y"]
            mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-6
            clf = _fit((Xs[tr] - mu) / sd, 1 - y[tr], 1.0, 0); ss = clf.predict_proba((Xs[te] - mu) / sd)[:, 1]
            sel["E_surface" + suffix] = {**metrics(y[te], ss), "auroc_ci": _boot(y[te], ss, df.example_id.to_numpy()[te], 1000, 0)}
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True).fit(df.lean.to_numpy()[tr])
            clf = _fit(vec.transform(df.lean.to_numpy()[tr]), 1 - y[tr], 1.0, 0); st = clf.predict_proba(vec.transform(df.lean.to_numpy()[te]))[:, 1]
            sel["E_tfidf_lean" + suffix] = {**metrics(y[te], st), "auroc_ci": _boot(y[te], st, df.example_id.to_numpy()[te], 1000, 0)}
            mb = R / "results" / f"modernbert_{en}.json"
            if mb.exists():
                sel["E_modernbert" + suffix] = json.loads(mb.read_text())
        res_df.drop(columns=["test_scores", "extra"]).to_csv(out / "results_all_layers.csv", index=False)
        (out / "selected.json").write_text(json.dumps(sel, indent=1, default=float))
        (out / "experiments.json").write_text(json.dumps([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in e.items() if k not in ("train", "val", "test", "y")} |
                                                         {"n_train": len(e["train"]), "n_val": len(e["val"]), "n_test": len(e["test"])} for e in exps], indent=1))
        summary[model] = {k: round(v["auroc"], 3) for k, v in sel.items() if "auroc" in v}
        log.info("[%s] %s", model, summary[model])
    return summary


def modernbert(cfg: dict, name: str = "B1") -> dict:
    """Fine-tuned ModernBERT on 'informal ||| Lean' for the joint setting (same rows and split as B1, seed 42)."""
    import torch
    from leansteer.analysis.modernbert import train_eval
    from leansteer.experiment import load_config
    R = root(cfg); df = frame(cfg)
    e = next(x for x in experiments(df, [int(cfg["probe"]["random_seeds"][0])]) if x["name"] == name); y = e["y"].astype(int)
    txt = (df.natural_language + " ||| " + df.lean).to_numpy()
    lcfg = load_config(str(Path(__file__).resolve().parents[2] / cfg["validation"]["prover"]["leansteer_config"]))
    mb = {**lcfg["modernbert"], "max_length": 512, "epochs": 6}
    u = 1 - y
    r = train_eval(txt[e["train"]].tolist(), u[e["train"]].tolist(), txt[e["val"]].tolist(), u[e["val"]].tolist(), txt[e["test"]].tolist(), u[e["test"]].tolist(), mb,
                   "cuda" if torch.cuda.is_available() else "cpu", int(cfg["probe"]["random_seeds"][0]))
    s = np.asarray(r["test_scores"]); p = 1 / (1 + np.exp(-s)) if (s.min() < 0 or s.max() > 1) else s
    out = {**metrics(y[e["test"]], p), "auroc_ci": _boot(y[e["test"]], p, df.example_id.to_numpy()[e["test"]], 1000, 0), "val_auroc": r.get("best_val_auc")}
    (R / "results").mkdir(exist_ok=True); (R / "results" / f"modernbert_{name}.json").write_text(json.dumps(out, default=float))
    return out
