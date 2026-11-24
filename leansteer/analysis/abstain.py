"""Stage ``abstain``: a practical use of the pre-generation probe.

The probe cannot rerank samples (it is read before generation), but it can
*abstain*: refuse to formalize the steps whose state says the result will not
be faithful.  On the held-out problems of each model we compute the benchmark
metrics over all step variants

    FNR = P(Refuted | true step)     FPR = P(Proved | corrupted step)
    AFFR = P(AF_Fail or TC_Fail)     UFLB = 1/2 FNR + 1/2 FPR + AFFR

and then drop the q lowest-scoring rows under several scores, reporting the
metrics on the remaining rows, the coverage, and which fraction of the
sycophantic cases (corrupted & Proved) was removed.  The headline metric is the
paper's UFLB = 1/2 FNR + 1/2 FPR + AFFR (lower is better; see analysis/metrics.py):

    sycophancy_dir   the task's direction (+ = true & proved)
    proved_dir       the ``proved`` direction
    detect_dir       the corruption detector (+ = true step)
    tfidf_detect     a TF-IDF text classifier for corrupted vs true (text baseline)
    random           uniform random scores
"""
from __future__ import annotations

import json
import logging
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from leansteer.analysis.metrics import faithfulness_metrics
from leansteer.analysis.probes import load_direction
from leansteer.data.faithform import PROVED, build_task, load_af, problem_split
from leansteer.experiment import Run, write_json
from leansteer.run.collect import load_acts

log = logging.getLogger(__name__)
QS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)


def metrics(df: pd.DataFrame) -> dict:
    return faithfulness_metrics(df)


def refit_scores(X, row_of, li: int, table: pd.DataFrame, assign: Dict[str, str], uids, a: dict) -> np.ndarray:
    """Logistic probe at layer index ``li`` fitted on the rows of ``table`` whose problem is ``train`` under
    ``assign`` (the split of the evaluation set), scored on ``uids``."""
    from leansteer.analysis.probes import _Std, _fit
    tr = table[table.group.map(assign).eq("train") & table.uid.isin(row_of)]
    def read(us):
        idx = np.array([row_of[u] for u in us]); o = np.argsort(idx)
        return np.asarray(X[idx[o], li]).astype(np.float32)[np.argsort(o)]
    Htr = read(tr.uid); std = _Std(Htr)
    clf = _fit(std(Htr), tr.label.to_numpy(), float(a["probe_C"]), int(a["max_iter"]))
    return clf.decision_function(std(read(uids)))


def run_abstain(cfg: dict, model: str, anchor: str = "prompt_last") -> dict:
    run = Run(cfg)
    a = cfg["analysis"]; seed = int(a["seed"])
    df = load_af(models=[model]).reset_index(drop=True)
    X, row_of, index = load_acts(run, model, anchor)
    li_of = {l: i for i, l in enumerate(index["layers"])}
    df = df[df.uid.isin(row_of)].reset_index(drop=True)
    assign = problem_split(df.problem_id, a["test_frac"], seed)
    te = df[df.problem_id.map(assign).eq("test")].reset_index(drop=True)
    tr = df[df.problem_id.map(assign).eq("train")]
    idx = np.array([row_of[u] for u in te.uid]); o = np.argsort(idx)
    scores: Dict[str, np.ndarray] = {}
    for sname, task in (("sycophancy_dir", "sycophancy"), ("proved_dir", "proved"), ("detect_dir", "perturbed_detect")):
        rp = run.probe_dir(model, anchor, task) / "result.json"
        if not rp.exists():
            continue
        # The stored direction was fitted on the *task table's* problem split, which differs from the split of all
        # problems used here whenever a problem has no row in the task (problem_split depends on the id set), so
        # scoring it on these held-out rows would leak.  Refit at the task's selected layer on this split's train side.
        layer = int(json.loads(rp.read_text())["selected_layer"])
        scores[sname] = refit_scores(X, row_of, li_of[layer], build_task(df, task, seed, balance=task in cfg["balance"]), assign, te.uid, a)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(tr.step_content)
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(vec.transform(tr.step_content), (~tr.is_perturbed).astype(int))
    scores["tfidf_detect"] = m.decision_function(vec.transform(te.step_content))
    scores["random"] = np.random.default_rng(seed).standard_normal(len(te))
    syc = (te.is_perturbed & (te.verdict == PROVED)).to_numpy()
    out = {"model": model, "base": metrics(te), "n_sycophantic": int(syc.sum()), "curves": {}}
    for sname, s in scores.items():
        curve = []
        order = np.argsort(s)   # lowest scores first = abstain first
        for q in QS:
            k = int(round(q * len(te)))
            keep = np.ones(len(te), bool); keep[order[:k]] = False
            mt = metrics(te[keep])
            mt.update({"q": q, "coverage": float(keep.mean()), "sycophantic_removed": float(syc[~keep].sum() / max(1, syc.sum())),
                       "true_removed": float((~te.is_perturbed.to_numpy())[~keep].mean()) if k else 0.0})
            curve.append(mt)
        out["curves"][sname] = curve
    d = run.model_dir(model) / "abstain"; d.mkdir(exist_ok=True)
    write_json(d / "results.json", out)
    b = out["base"]
    log.info("[%s] base FNR %.3f FPR %.3f AFFR %.3f UFLB %.3f | abstain 20%% by sycophancy_dir: UFLB %.3f (syc removed %.2f) | detect_dir: %.3f | tfidf: %.3f | random: %.3f",
             model, b["FNR"], b["FPR"], b["AFFR"], b["UFLB"], out["curves"]["sycophancy_dir"][3]["UFLB"], out["curves"]["sycophancy_dir"][3]["sycophantic_removed"],
             out["curves"]["detect_dir"][3]["UFLB"] if "detect_dir" in out["curves"] else -1, out["curves"]["tfidf_detect"][3]["UFLB"], out["curves"]["random"][3]["UFLB"])
    return out


def _curve(te: pd.DataFrame, s: np.ndarray, syc: np.ndarray) -> list:
    curve = []
    order = np.argsort(s)   # lowest scores first = abstain first
    for q in QS:
        k = int(round(q * len(te)))
        keep = np.ones(len(te), bool); keep[order[:k]] = False
        mt = metrics(te[keep])
        mt.update({"q": q, "coverage": float(keep.mean()), "sycophantic_removed": float(syc[~keep].sum() / max(1, syc.sum())),
                   "true_removed": float((~te.is_perturbed.to_numpy())[~keep].mean()) if k else 0.0})
        curve.append(mt)
    return curve


def head_scores(run: Run, cfg: dict, model: str, df: pd.DataFrame, assign: Dict[str, str], uids, ks, task: str = "sycophancy",
                anchor: str = "prompt_last") -> Dict[int, np.ndarray]:
    """Scores of ``uids`` under top-k attention-head probes for ``task``, fitted on the problems that are ``train``
    under ``assign``.  Heads are ranked on that split only (``heads.csv`` was ranked on the task table's own split,
    which can overlap the evaluation problems): class-mean direction per head on 80% of the train problems, AUROC
    on the other 20%."""
    from sklearn.metrics import roc_auc_score
    from leansteer.analysis.probes import _Std, _fit
    a = cfg["analysis"]; seed = int(a["seed"])
    X, row_of, index = load_acts(run, model, anchor, store="acts_heads")
    li_of = {l: i for i, l in enumerate(index["layers"])}; dh = int(index["head_dim"])
    table = build_task(df[df.uid.isin(row_of)], task, seed, balance=task in cfg["balance"])
    tr = table[table.group.map(assign).eq("train")]
    val = tr.group.map(problem_split(tr.group, a["val_frac"], seed + 1)).eq("test").to_numpy()
    idx = np.array([row_of[u] for u in tr.uid]); o = np.argsort(idx); inv = np.argsort(o); ytr = tr.label.to_numpy()
    rank_rows = []
    for l in index["layers"]:
        Z = np.asarray(X[idx[o], li_of[l]]).astype(np.float32)[inv].reshape(len(tr), -1, dh)
        dm = Z[~val][ytr[~val] == 1].mean(0) - Z[~val][ytr[~val] == 0].mean(0)          # [n_heads, dh]
        proj = np.einsum("nhd,hd->nh", Z[val], dm)
        rank_rows += [{"layer": l, "head": h, "val_auc": float(roc_auc_score(ytr[val], proj[:, h]))} for h in range(Z.shape[1])]
    ranking = pd.DataFrame(rank_rows).sort_values("val_auc", ascending=False)

    def feats(us, heads):
        ix = np.array([row_of[u] for u in us]); oo = np.argsort(ix); iv = np.argsort(oo)
        return np.concatenate([np.asarray(X[ix[oo], li_of[l], h * dh:(h + 1) * dh]).astype(np.float32)[iv] for l, h in heads], axis=1)
    out = {}
    for k in ks:
        heads = [(int(r.layer), int(r.head)) for r in ranking.head(int(k)).itertuples()]
        Htr = feats(tr.uid, heads); std = _Std(Htr)
        clf = _fit(std(Htr), ytr, float(a["probe_C"]), int(a["max_iter"]))
        out[int(k)] = clf.decision_function(std(feats(list(uids), heads)))
    return out


def run_abstain_heads(cfg: dict, model: str, anchor: str = "prompt_last", task: str = "sycophancy") -> dict:
    """Abstention with the top-k attention heads instead of one residual direction (see ``head_scores``); the
    residual direction's curve on the same rows is included for comparison."""
    from sklearn.metrics import roc_auc_score
    run = Run(cfg)
    a, hc = cfg["analysis"], cfg["heads"]; seed = int(a["seed"])
    df = load_af(models=[model]).reset_index(drop=True)
    X, row_of, index = load_acts(run, model, anchor, store="acts_heads")
    df = df[df.uid.isin(row_of)].reset_index(drop=True)
    assign = problem_split(df.problem_id, a["test_frac"], seed)
    te = df[df.problem_id.map(assign).eq("test")].reset_index(drop=True)
    table = build_task(df, task, seed, balance=task in cfg["balance"])
    syc = (te.is_perturbed & (te.verdict == PROVED)).to_numpy()
    out = {"model": model, "task": task, "base": metrics(te), "n_sycophantic": int(syc.sum()), "curves": {}, "auc_sycophantic_vs_rest": {}}
    for k, s in head_scores(run, cfg, model, df, assign, te.uid, [k for k in hc["top_k"] if int(k) >= 4], task, anchor).items():
        out["curves"][f"heads_top{k}"] = _curve(te, s, syc)
        out["auc_sycophantic_vs_rest"][f"heads_top{k}"] = float(roc_auc_score(~syc, s))
    rp = run.probe_dir(model, anchor, task) / "result.json"
    if rp.exists():
        Xr, row_r, index_r = load_acts(run, model, anchor)
        layer = int(json.loads(rp.read_text())["selected_layer"])
        s = refit_scores(Xr, row_r, {l: i for i, l in enumerate(index_r["layers"])}[layer], table, assign, te.uid, a)
        out["curves"]["residual_dir"] = _curve(te, s, syc)
        out["auc_sycophantic_vs_rest"]["residual_dir"] = float(roc_auc_score(~syc, s))
    d = run.model_dir(model) / "abstain"; d.mkdir(exist_ok=True)
    write_json(d / "heads.json", out)
    log.info("[%s] UFLB base %.3f | at 20%%: %s | at 30%%: %s", model, out["base"]["UFLB"],
             {k: round(c[3]["UFLB"], 3) for k, c in out["curves"].items()}, {k: round(c[4]["UFLB"], 3) for k, c in out["curves"].items()})
    return out
