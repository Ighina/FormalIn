"""Evaluation of the ProcessBench pipeline (ext_pbpipe) and of the surprisal baseline.

Pipelines, per autoformalizer.  A solution is processed paragraph by paragraph; the predicted earliest error is the
first flagged paragraph (-1 if none).  ProcessBench scoring: an erroneous solution is right iff the prediction equals
the annotated index, a correct solution iff nothing is flagged; F1 = harmonic mean of the two accuracies.
  prover            flag iff the formalization is Refuted (Proved / Unknown / failed formalization pass)
  <score>           flag iff the detector's score (high = looks true) is below a threshold
  <score> + prover  either
  critic(+prover)   whole-solution critic's index (and the earliest Refuted paragraph, whichever comes first)
Thresholds are cross-fitted: test solutions are split in two halves (stratified by subset and correctness), the
F1-optimal threshold of one half is applied to the other; averaged over 20 random halvings.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from leansteer import config
from leansteer.analysis import pb_pipeline as pp
from leansteer.experiment import write_json

log = logging.getLogger(__name__)
RUN = config.run_dir("af_ctx")
JUDGES = ["qwen7b", "qwen14b", "gemma12b", "llama8b"]
CRITICS = ["qwen7b", "qwen14b", "gemma12b"]
SURP = ["mean_nll", "max_nll", "sum_nll", "mean_ent", "mean_excess"]


# --------------------------------------------------------------------------- scores
def probe_scores(cfg: dict, model: str, rows: pd.DataFrame) -> dict:
    """high = looks true.  ffb: the paper's selected falsity probe (FaithformBench fit+val, unchanged);
    pb: same recipe fitted on ProcessBench train solutions (heads ranked there; epochs from a by-problem 80/20 split);
    ffb+pb: FaithformBench-selected heads, trained on both."""
    import torch
    from leansteer.analysis.paper_updates import ANCHOR, CLF, K
    from leansteer.analysis.probes import _Std
    from leansteer.analysis.sweep import _acts, fit_mlp, head_feats, rank_heads, scfg, task_parts
    torch.set_num_threads(8)
    sc = scfg(cfg); seed = int(cfg["analysis"]["seed"])
    parts, _, _ = task_parts(cfg, model, ["perturbed_detect"]); p = parts["perturbed_detect"]
    X, row_of, index = _acts(RUN, model, ANCHOR, "acts_heads")
    Xn, row_n, index_n = _acts(pp.root(), model, ANCHOR, "acts_heads")
    (uf, yf), (uv, yv), _ = p["fit"], p["val"], p["test"]
    te = rows[rows.split == "test"]; tr = rows[rows.split == "train"]
    out = {}

    def mlp(Ftr, ytr, Fv, yv_, Fte):
        std = _Std(Ftr)
        _, ep, _ = fit_mlp(std(Ftr).astype(np.float32), ytr, std(Fv).astype(np.float32), yv_, CLF["hidden"], CLF["wd"], CLF["dropout"], sc, seed)
        Fall = np.concatenate([Ftr, Fv]); yall = np.concatenate([ytr, yv_]); std = _Std(Fall)
        _, _, pred = fit_mlp(std(Fall).astype(np.float32), yall, None, None, CLF["hidden"], CLF["wd"], CLF["dropout"], sc, seed, fixed_epochs=max(1, ep))
        return pred(std(Fte).astype(np.float32))

    # ffb (as heldout_recipe.probe_scores: heads ranked on fit, epochs on val, refit on fit+val)
    heads = [(int(r.layer), int(r.head)) for r in rank_heads(X, row_of, index, uf + uv, np.concatenate([yf, yv]), seed).head(K).itertuples()]
    Ff, Fv = head_feats(X, row_of, index, uf, heads), head_feats(X, row_of, index, uv, heads)
    Fte = head_feats(Xn, row_n, index_n, list(te.uid), heads)
    out["probe_ffb"] = mlp(Ff, yf, Fv, yv, Fte)
    # pb
    g = tr.problem_id.to_numpy(); probs = np.unique(g); rng = np.random.default_rng(seed)
    vprob = set(rng.choice(probs, len(probs) // 5, replace=False)); isv = np.isin(g, list(vprob))
    ut, yt = list(tr.uid), tr.truth.to_numpy()
    hpb = [(int(r.layer), int(r.head)) for r in rank_heads(Xn, row_n, index_n, [u for u, v in zip(ut, isv) if not v], yt[~isv], seed).head(K).itertuples()]
    Ftr = head_feats(Xn, row_n, index_n, ut, hpb)
    out["probe_pb"] = mlp(Ftr[~isv], yt[~isv], Ftr[isv], yt[isv], head_feats(Xn, row_n, index_n, list(te.uid), hpb))
    # ffb + pb
    Fpb = head_feats(Xn, row_n, index_n, ut, heads)
    out["probe_ffb+pb"] = mlp(np.concatenate([Ff, Fpb[~isv]]), np.concatenate([yf, yt[~isv]]), np.concatenate([Fv, Fpb[isv]]),
                              np.concatenate([yv, yt[isv]]), Fte)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def surprisal_feats(model: str, name: str) -> pd.DataFrame:
    z = np.load(RUN / "surprisal" / f"{model}_{name}.npz", allow_pickle=True)
    return pd.DataFrame(z["feats"], index=[str(u) for u in z["uids"]], columns=[str(c) for c in z["names"]])


def surprisal_scores(model: str, rows: pd.DataFrame) -> dict:
    S = surprisal_feats(model, "pbpipe")
    te, tr = rows[rows.split == "test"], rows[rows.split == "train"]
    out = {f"surp_{k}": -S.loc[te.uid, k].fillna(S[k].median()).to_numpy() for k in ("mean_nll", "max_nll", "mean_excess")}
    Xtr, Xte = S.loc[tr.uid, SURP].fillna(S[SURP].median()).to_numpy(), S.loc[te.uid, SURP].fillna(S[SURP].median()).to_numpy()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    lr = LogisticRegression(max_iter=2000).fit((Xtr - mu) / sd, tr.truth.to_numpy())
    out["surp_learned"] = lr.decision_function((Xte - mu) / sd)
    return out


def lenpos_scores(rows: pd.DataFrame) -> dict:
    """Shortcut control: logistic regression on paragraph length (log chars) and position, fitted on train solutions."""
    te, tr = rows[rows.split == "test"], rows[rows.split == "train"]
    f = lambda d: np.c_[np.log1p(d.step_content.str.len()), d.step_idx, np.log1p(d.step_idx)]  # noqa: E731
    lr = LogisticRegression(max_iter=2000).fit(f(tr), tr.truth.to_numpy())
    return {"lenpos": lr.decision_function(f(te))}


def judge_scores(rows: pd.DataFrame) -> dict:
    te = rows[rows.split == "test"]; out = {}
    for t in JUDGES:
        f = RUN / "judge" / f"pbpipe.{t}.jsonl"
        if not f.exists():
            continue
        J = {json.loads(l)["uid"]: json.loads(l) for l in f.read_text().splitlines() if l.strip()}
        if not all(u in J for u in te.uid):
            log.warning("judge %s incomplete", t); continue
        out[f"judge_{t}"] = np.array([J[u]["direct"] for u in te.uid], dtype=float)
        out[f"judge_{t}_cot"] = np.array([J[u]["cot"] for u in te.uid], dtype=float) + 1e-6 * out[f"judge_{t}"]
    return out


# --------------------------------------------------------------------------- pipeline scoring
def _first_flag(flags: np.ndarray) -> int:
    i = np.flatnonzero(flags)
    return int(i[0]) if len(i) else -1


def solution_preds(te: pd.DataFrame, flag: np.ndarray) -> dict:
    preds = {}
    for sid, idx in te.groupby("problem_id").indices.items():
        o = np.argsort(te.step_idx.to_numpy()[idx]); ii = idx[o]
        preds[sid] = _first_flag(flag[ii])
    return preds


def f1_of(preds: dict, sols: dict, ids) -> dict:
    e = [preds[i] == sols[i] for i in ids if sols[i] >= 0]
    c = [preds[i] == -1 for i in ids if sols[i] == -1]
    ae, ac = float(np.mean(e)) if e else np.nan, float(np.mean(c)) if c else np.nan
    return {"acc_err": ae, "acc_cor": ac, "f1": 2 * ae * ac / (ae + ac) if ae + ac > 0 else 0.0}


def crossfit(te: pd.DataFrame, score: np.ndarray, refuted, sols: dict, sub: dict, reps: int = 20, seed: int = 0, grid: int = 60):
    """Mean cross-fitted F1 (and accuracies) for flag = score < tau (OR refuted, if given), and the predictions of
    repetition 0 (for bootstrap CIs)."""
    ids = np.array(sorted(sols)); strata = np.array([f"{sub[i]}|{sols[i] >= 0}" for i in ids])
    qs = np.unique(np.quantile(score, np.linspace(0, 0.6, grid)))
    qs = np.concatenate([[-np.inf], qs])
    cache = {}
    for q in qs:
        fl = score < q
        if refuted is not None:
            fl = fl | refuted
        cache[q] = solution_preds(te, fl)
    rng = np.random.default_rng(seed); res, pred0 = [], None
    for r in range(reps):
        half = np.zeros(len(ids), bool)
        for s in np.unique(strata):
            k = np.flatnonzero(strata == s); k = k[rng.permutation(len(k))]; half[k[: len(k) // 2]] = True
        pr = {}
        for a, b in ((half, ~half), (~half, half)):
            best = max(qs, key=lambda q: f1_of(cache[q], sols, ids[a])["f1"])
            pr.update({i: cache[best][i] for i in ids[b]})
        res.append(f1_of(pr, sols, ids))
        if r == 0:
            pred0 = pr
    return {k: float(np.mean([x[k] for x in res])) for k in res[0]}, pred0


def boot_f1(preds_a: dict, preds_b, sols: dict, n: int = 2000, seed: int = 0):
    ids = np.array(sorted(sols)); rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        s = ids[rng.integers(0, len(ids), len(ids))]
        fa = f1_of(preds_a, sols, s)["f1"]
        v.append(fa - (f1_of(preds_b, sols, s)["f1"] if preds_b is not None else 0.0))
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


# --------------------------------------------------------------------------- surprisal on the planted sets
def surprisal_planted(cfg: dict, model: str) -> dict:
    from leansteer.analysis import heldout_recipe as hr
    out = {}
    B = pp.bench_test_frame(); S = surprisal_feats(model, "bench_test").loc[B.uid]
    y = np.array([0 if str(u).endswith("|1") else 1 for u in B.uid])
    out["bench_test"] = {k: float(roc_auc_score(y, -S[k].fillna(S[k].median()))) for k in ("mean_nll", "max_nll", "mean_excess")}
    R2 = hr.load_rows(); S2 = surprisal_feats(model, "recipe2").loc[R2.uid]
    out["recipe2"] = {k: float(roc_auc_score(R2.truth, -S2[k].fillna(S2[k].median()))) for k in ("mean_nll", "max_nll", "mean_excess")}
    # silent repair vs faithful success among the benchmark's proved test steps (the paper's sycophancy task)
    from leansteer.analysis.sweep import task_parts
    c = dict(cfg); c["models"] = [model]
    u, ys = task_parts(c, model, ["sycophancy"])[0]["sycophancy"]["test"]
    Sx = S.reindex(u)
    out["bench_test_repair_vs_faithful"] = {k: float(roc_auc_score(ys, -Sx[k].fillna(S[k].median()))) for k in ("mean_nll", "max_nll", "mean_excess")}
    return out


# --------------------------------------------------------------------------- main
def run_eval(cfg: dict, models) -> dict:
    rows = pp.load_rows()
    sols_all = json.loads((pp.root() / "solutions.json").read_text())
    sols = {s["id"]: s["label"] for s in sols_all if s["split"] == "test"}
    sub = {s["id"]: s["subset"] for s in sols_all if s["split"] == "test"}
    te = rows[rows.split == "test"].reset_index(drop=True)
    y = te.truth.to_numpy()
    verdicts = json.loads((pp.root() / "verdicts.json").read_text()) if (pp.root() / "verdicts.json").exists() else {}
    J = judge_scores(rows); J.update(lenpos_scores(rows))
    critics = {}
    for t in CRITICS:
        f = pp.root() / f"critic.{t}.jsonl"
        if f.exists():
            C = {json.loads(l)["id"]: json.loads(l)["pred"] for l in f.read_text().splitlines() if l.strip()}
            critics[t] = {i: (C.get(i) if C.get(i) is not None else -1) for i in sols}
    res = {"n": {"solutions_err": sum(v >= 0 for v in sols.values()), "solutions_cor": sum(v == -1 for v in sols.values()),
                 "rows": int(len(te)), "rows_false": int((y == 0).sum())}, "models": {}, "text": {}}
    # text-only scorers (model-independent)
    for k, s in J.items():
        res["text"][k] = {"auroc": float(roc_auc_score(y, s)), "alone": crossfit(te, s, None, sols, sub)[0]}
    for t, c in critics.items():
        res["text"][f"critic_{t}"] = {"alone": f1_of(c, sols, list(sols))}
    for m in models:
        r = {}
        S = {}
        try:
            S.update(probe_scores(cfg, m, rows))
        except Exception as e:  # noqa: BLE001
            log.exception("probe %s: %s", m, e)
        try:
            S.update(surprisal_scores(m, rows))
            r["surprisal_planted"] = surprisal_planted(cfg, m)
        except Exception as e:  # noqa: BLE001
            log.exception("surprisal %s: %s", m, e)
        r["auroc"] = {k: float(roc_auc_score(y, s)) for k, s in S.items()}
        # does the probe add to surprisal?  AUROC within quintiles of mean NLL
        for ctrl, cs in (("surprisal", S.get("surp_mean_nll")), ("lenpos", J["lenpos"]), ("surp_learned", S.get("surp_learned"))):
            if cs is None:
                continue
            q = pd.qcut(cs, 5, labels=False, duplicates="drop")
            r[f"within_{ctrl}_quintiles"] = {k: float(np.mean([roc_auc_score(y[q == b], S[k][q == b]) for b in np.unique(q) if len(np.unique(y[q == b])) == 2]))
                                             for k in ("probe_ffb", "probe_pb", "probe_ffb+pb", "surp_learned") if k in S}
        V = np.array([verdicts.get(f"{m}|{u}", "AF_Fail") for u in te.uid])
        refuted = V == "Refuted"
        r["verdicts"] = {f"{'true' if t else 'false'}_{k}": float(np.mean(V[y == t] == k)) for t in (1, 0) for k in ("Proved", "Refuted", "Unknown", "TC_Fail", "AF_Fail")}
        # the paper's gate metric on natural errors: among proved paragraphs, silent repairs (erroneous, proved) caught
        # when the threshold refuses a share a of faithful successes (correct, proved)
        prv = V == "Proved"; rep = prv & (y == 0); fai = prv & (y == 1)
        r["gate"] = {"n_rep": int(rep.sum()), "n_faith": int(fai.sum())}
        for k, s_ in {**S, **J}.items():
            g = {"auc": float(roc_auc_score(y[prv], s_[prv])) if rep.sum() and fai.sum() else None}
            for a_ in (0.02, 0.05, 0.1):
                th = np.quantile(s_[fai], a_); g[f"r@{a_}"] = float(np.mean(s_[rep] < th))
            r["gate"][k] = g
        np.savez(pp.root() / f"scores_{m}.npz", uid=np.asarray(te.uid), **{k.replace("+", "_plus_"): v for k, v in {**S, **J}.items()})
        pipes = {}
        pv = solution_preds(te, refuted); pipes["prover"] = {**f1_of(pv, sols, list(sols))}
        preds = {"prover": pv}
        for k, s in {**S, **J}.items():
            a, _ = crossfit(te, s, None, sols, sub)
            b, pb = crossfit(te, s, refuted, sols, sub)
            pipes[k] = a; pipes[f"{k}+prover"] = b; preds[f"{k}+prover"] = pb
        for t, c in critics.items():
            pc = {i: min([x for x in (c[i], pv[i]) if x >= 0], default=-1) for i in sols}
            pipes[f"critic_{t}+prover"] = f1_of(pc, sols, list(sols)); preds[f"critic_{t}+prover"] = pc
        ref = "probe_ffb+pb+prover" if "probe_ffb+pb+prover" in preds else None
        cis = {}
        if ref:
            for k in preds:
                if k != ref:
                    cis[f"{ref} - {k}"] = boot_f1(preds[ref], preds[k], sols)
            cis[ref] = boot_f1(preds[ref], None, sols)
        r["pipelines"] = pipes; r["ci"] = cis
        # per subset, cross-fitted thresholds from the pooled run
        r["by_subset"] = {}
        for k in [x for x in preds]:
            r["by_subset"][k] = {sb: f1_of(preds[k], sols, [i for i in sols if sub[i] == sb])["f1"] for sb in sorted(set(sub.values()))}
        res["models"][m] = r
        log.info("%s: %s", m, {k: round(v["f1"], 3) for k, v in pipes.items()})
    write_json(RUN / "paper_updates" / "pb_pipeline.json", res)
    return res
