"""Stage ``verif-eval``: does a probe on the autoformalizer's state flag unfaithful formalizations (ProofNetVerif)?

Selection uses only the dataset's ``valid`` statements (5-fold cross-validation grouped by statement), with one
configuration shared by all autoformalizers, exactly as in ``sweep``: representation (residual stream averaged over
the formalization's tokens or at its last token, at 8 depths; top-k attention heads averaged over the formalization)
x classifier (logistic regression; one-hidden-layer MLP).  The selected configuration is refitted on all of ``valid``
and scored once on ``test`` (different statements).  Baselines on the same test rows: TF-IDF and a fine-tuned
ModernBERT on "informal statement ||| formalization", and judge models asked whether the Lean statement is a
faithful formalization (scripts/judge_formalization.py).
"""
from __future__ import annotations

import json
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from leansteer.analysis.probes import _Std, _fit
from leansteer.analysis.sweep import ckey, clf_grid, fit_mlp, layer_at, scfg
from leansteer.experiment import Run, write_json
from leansteer.run.verif import load_verif

log = logging.getLogger(__name__)
DEPTHS = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
HEAD_KS = [4, 16, 64, 256]


def _reps() -> List[dict]:
    return [{"kind": "resid", "anchor": a, "depth": dp} for a in ("stmt_mean", "stmt_last") for dp in DEPTHS] + [{"kind": "heads", "k": k} for k in HEAD_KS]


def rkey(r: dict) -> str:
    return f"resid|{r['anchor']}|d={r['depth']:g}" if r["kind"] == "resid" else f"heads|stmt_mean|k={r['k']}"


def _feats(root, model: str, rep: dict, tr: np.ndarray, te: np.ndarray, ytr: np.ndarray, seed: int):
    index = json.loads((root / model / "index.json").read_text())
    if rep["kind"] == "resid":
        X = np.load(root / model / f"resid_{rep['anchor']}.npy", mmap_mode="r")
        li = layer_at(rep["depth"], int(index["n_layers_model"]))
        return np.asarray(X[np.sort(tr), li]).astype(np.float32)[np.argsort(np.argsort(tr))], np.asarray(X[np.sort(te), li]).astype(np.float32)[np.argsort(np.argsort(te))], {"layer": li}
    X = np.load(root / model / "heads_stmt_mean.npy", mmap_mode="r"); dh = int(index["head_dim"])
    Ztr = np.asarray(X[np.sort(tr)]).astype(np.float32)[np.argsort(np.argsort(tr))]
    Z = Ztr.reshape(len(tr), Ztr.shape[1], -1, dh)
    inner = np.random.default_rng(seed + 7).random(len(tr)) < 0.2
    dm = Z[~inner][ytr[~inner] == 1].mean(0) - Z[~inner][ytr[~inner] == 0].mean(0)
    proj = np.einsum("nlhd,lhd->nlh", Z[inner], dm); yi = ytr[inner]
    order = np.argsort(np.argsort(np.concatenate([proj[yi == 1], proj[yi == 0]]), axis=0), axis=0)[: int((yi == 1).sum())]
    n1, n0 = int((yi == 1).sum()), int((yi == 0).sum())
    auc = (order.sum(0) - n1 * (n1 - 1) / 2) / (n1 * n0)
    top = np.dstack(np.unravel_index(np.argsort(-auc, axis=None)[: int(rep["k"])], auc.shape))[0]
    Zte = np.asarray(X[np.sort(te)]).astype(np.float32)[np.argsort(np.argsort(te))].reshape(len(te), Ztr.shape[1], -1, dh)
    f = lambda A: np.concatenate([A[:, l, h] for l, h in top], axis=1)
    return f(Z), f(Zte), {"heads": [f"L{l + 1}H{h}" for l, h in top[:16]], "all_heads": [f"L{l + 1}H{h}" for l, h in top]}


def _cv_job(root, model: str, rep: dict, rows: np.ndarray, y: np.ndarray, groups: np.ndarray, sc: dict, seed: int, max_iter: int) -> List[dict]:
    import torch
    torch.set_num_threads(2)
    acc: Dict[str, list] = {}
    for tr, va in GroupKFold(n_splits=5).split(rows, y, groups):
        Ftr, Fva, _ = _feats(root, model, rep, rows[tr], rows[va], y[tr], seed)
        std = _Std(Ftr); Ftr, Fva = std(Ftr).astype(np.float32), std(Fva).astype(np.float32)
        for c in clf_grid(sc):
            if c["clf"] == "linear":
                a, ep = float(roc_auc_score(y[va], _fit(Ftr, y[tr], c["C"], max_iter).decision_function(Fva))), None
            else:
                a, ep, _ = fit_mlp(Ftr, y[tr], Fva, y[va], c["hidden"], c["wd"], c["dropout"], sc, seed)
            acc.setdefault(ckey(c), []).append((a, ep))
    return [{"model": model, "rkey": rkey(rep), "ckey": k, "cv_auc": float(np.mean([a for a, _ in v])),
             "epochs": int(round(float(np.median([e for _, e in v])))) if v[0][1] is not None else None} for k, v in acc.items()]


def run_verif_eval(cfg: dict) -> dict:
    run = Run(cfg); sc = scfg(cfg); seed = int(cfg["analysis"]["seed"]); max_iter = int(cfg["analysis"]["max_iter"])
    root = run.root / "verif"; models = [m for m in cfg["models"] if (root / m / "done.json").exists()]
    df = load_verif(); y = df.correct.to_numpy().astype(int); g = df.problem_id.to_numpy()
    va, te = np.flatnonzero(df.split == "valid"), np.flatnonzero(df.split == "test")
    reps = _reps()
    cvp = root / "cv_results.jsonl"
    if not cvp.exists():
        res = Parallel(n_jobs=int(sc["n_jobs"]))(delayed(_cv_job)(root, m, r, va, y[va], g[va], sc, seed, max_iter) for m in models for r in reps)
        cvp.write_text("\n".join(json.dumps(x) for rows in res for x in rows) + "\n")
    cv = pd.DataFrame([json.loads(l) for l in cvp.read_text().splitlines()])
    tab = cv.groupby(["rkey", "ckey"]).cv_auc.mean().sort_values(ascending=False)
    best_r, best_c = tab.index[0]
    rep = next(r for r in reps if rkey(r) == best_r); clf = next(c for c in clf_grid(sc) if ckey(c) == best_c)
    fam = lambda rk, ck: ("linear" if ck.startswith("linear") else "mlp") + "/" + rk.split("|")[0]
    tdf = tab.reset_index(); tdf["family"] = [fam(a, b) for a, b in zip(tdf.rkey, tdf.ckey)]
    out = {"n_valid": int(len(va)), "n_test": int(len(te)), "statements": {"valid": int(len(set(g[va]))), "test": int(len(set(g[te])))},
           "share_faithful": {"valid": float(y[va].mean()), "test": float(y[te].mean())},
           "selected": {"rkey": best_r, "ckey": best_c, "cv_auc": float(tab.iloc[0]), "top10": [{"rkey": a, "ckey": b, "cv_auc": float(v)} for (a, b), v in tab.head(10).items()],
                        "best_per_family": {f: {"rkey": x.iloc[0].rkey, "ckey": x.iloc[0].ckey, "cv_auc": float(x.iloc[0].cv_auc)} for f, x in tdf.groupby("family")},
                        "by_rep": {rk: float(v) for rk, v in cv.groupby(["rkey", "ckey"]).cv_auc.mean().groupby("rkey").max().items()}},
           "models": {}, "baselines": {}}
    rng = np.random.default_rng(seed); gt = g[te]; probs = np.unique(gt); rows_of = {q: np.flatnonzero(gt == q) for q in probs}
    boots = [np.concatenate([rows_of[q] for q in rng.choice(probs, len(probs), replace=True)]) for _ in range(1000)]
    boots = [b for b in boots if 0 < y[te][b].sum() < len(b)]

    def summ(s):
        bb = np.array([roc_auc_score(y[te][b], s[b]) for b in boots])
        keep = np.argsort(-s)[: int(round(0.3 * len(s)))]
        return {"auc": float(roc_auc_score(y[te], s)), "ci": [float(np.quantile(bb, 0.025)), float(np.quantile(bb, 0.975))], "precision_top30": float(y[te][keep].mean())}, bb
    S = {}
    for m in models:
        ep = cv[(cv.model == m) & (cv.rkey == best_r) & (cv.ckey == best_c)].epochs.iloc[0]
        Ftr, Fte, meta = _feats(root, m, rep, va, te, y[va], seed)
        std = _Std(Ftr); Ftr, Fte = std(Ftr).astype(np.float32), std(Fte).astype(np.float32)
        runs = []
        for k in range(1 if clf["clf"] == "linear" else int(sc["final_seeds"])):
            pred = _fit(Ftr, y[va], clf["C"], max_iter).decision_function if clf["clf"] == "linear" else fit_mlp(Ftr, y[va], None, None, clf["hidden"], clf["wd"], clf["dropout"], sc, seed + k, fixed_epochs=int(ep))[2]
            runs.append(pred(Fte))
        S[f"probe:{m}"] = runs[0]
        meta.pop("all_heads", None)
        r, _ = summ(runs[0]); r.update({"seed_aucs": [float(roc_auc_score(y[te], x)) for x in runs], **meta,
                                        "cv_auc": float(cv[(cv.model == m) & (cv.rkey == best_r) & (cv.ckey == best_c)].cv_auc.iloc[0])})
        out["models"][m] = r
    txt = (df.nl_statement + " ||| " + df.lean4_prediction).to_numpy()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(txt[va])
    S["tfidf"] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(vec.transform(txt[va]), y[va]).decision_function(vec.transform(txt[te]))
    mbp = root / "modernbert_scores.npz"
    if mbp.exists():
        S["modernbert"] = np.load(mbp)["scores"]
    for p in sorted((run.root / "judge").glob("verif.*.jsonl")):
        if p.name.endswith("input.jsonl"):
            continue
        rows = {json.loads(l)["uid"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()}
        if all(u in rows for u in df.uid[te]):
            tag = p.name[len("verif."):-6]
            S[f"judge:{tag}:direct"] = np.array([rows[u]["direct"] for u in df.uid[te]]); S[f"judge:{tag}:cot"] = np.array([rows[u]["cot"] for u in df.uid[te]])
    bsave = {}
    for name, s in S.items():
        r, bb = summ(s); bsave[name] = bb
        if not name.startswith("probe:"):
            out["baselines"][name] = r
    for m in models:
        out["models"][m]["minus"] = {name: {"diff": float(out["models"][m]["auc"] - (out["baselines"][name]["auc"])),
                                            "ci": [float(np.quantile(bsave[f"probe:{m}"] - bsave[name], 0.025)), float(np.quantile(bsave[f"probe:{m}"] - bsave[name], 0.975))]} for name in out["baselines"]}
    write_json(root / "results.json", out)
    np.savez(root / "test_scores.npz", uids=df.uid[te].to_numpy(), y=y[te], **{k.replace(":", "_"): v for k, v in S.items()})
    L = ["## Flagging unfaithful formalizations from the autoformalizer's state (ProofNetVerif, stage `verif-eval`)", "",
         f"{out['n_valid']} predictions over {out['statements']['valid']} statements for selection and fitting, {out['n_test']} over {out['statements']['test']} other statements for test; "
         f"{100 * out['share_faithful']['test']:.0f}% of test predictions are faithful.", "",
         f"Selected (mean 5-fold AUROC over models): **{best_r} + {best_c}** ({tab.iloc[0]:.3f}).", "",
         "| scorer | test AUROC [95% CI] | precision of the top 30% |", "|---|---|---|"]
    L += [f"| probe on {m} | {r['auc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['precision_top30']:.2f} |" for m, r in out["models"].items()]
    L += [f"| {n} | {r['auc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['precision_top30']:.2f} |" for n, r in sorted(out["baselines"].items(), key=lambda kv: -kv[1]["auc"])]
    L += ["", "### Cross-validated AUROC by representation (best classifier), mean over models", "", "| representation | AUROC |", "|---|---|"]
    L += [f"| {k} | {v:.3f} |" for k, v in sorted(out["selected"]["by_rep"].items(), key=lambda kv: -kv[1])]
    (run.report_dir() / "verif.md").write_text("\n".join(L) + "\n")
    return {"selected": f"{best_r} + {best_c}", "test": {m: round(r["auc"], 3) for m, r in out["models"].items()}, "baselines": {k: round(v["auc"], 3) for k, v in out["baselines"].items()}}


def run_verif_modernbert(cfg: dict) -> dict:
    """ModernBERT on "informal statement ||| formalization": fitted on 80 % of the valid statements, epoch chosen on
    the other 20 %, scored on test."""
    import torch
    from leansteer.analysis.modernbert import train_eval
    run = Run(cfg); seed = int(cfg["analysis"]["seed"])
    df = load_verif(); txt = (df.nl_statement + " ||| " + df.lean4_prediction)
    va, te = df[df.split == "valid"], df[df.split == "test"]
    ids = sorted(va.problem_id.unique()); np.random.default_rng(seed).shuffle(ids); held = set(ids[: len(ids) // 5])
    fit, dev = va[~va.problem_id.isin(held)], va[va.problem_id.isin(held)]
    mb = {**cfg["modernbert"], "max_length": 512, "epochs": 8}
    r = train_eval(txt[fit.index].tolist(), fit.correct.astype(int).tolist(), txt[dev.index].tolist(), dev.correct.astype(int).tolist(),
                   txt[te.index].tolist(), te.correct.astype(int).tolist(), mb, cfg["device"] if torch.cuda.is_available() else "cpu", seed)
    np.savez(run.root / "verif" / "modernbert_scores.npz", scores=r["test_scores"], uids=te.uid.to_numpy())
    return {"val_auc": r["best_val_auc"], "test_auc": r["test_auc"]}
