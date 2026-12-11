"""Paper follow-ups (round 1): re-evaluate every secondary result with the *selected* iteration-2 probe
(top-64 attention heads, mean over the step's tokens, one-hidden-layer MLP h=64 / wd=0.01 / dropout 0.3).

    premise_ablation   the same probe fitted on the bare-step run (af_v1) vs the premise run (af_ctx)
    repair             inside corrupted test steps, repaired (Proved) vs refuted: the sycophancy / falsity scores of
                       the selected probe, and a dedicated repair probe with the same configuration
    gate               the held-out gate with the selected probe against output-side signals, all four judges,
                       probe + judge combinations (rank average and 5-fold learned), on the same 3,000 steps per model

The probe is refitted exactly as in ``sweep.run_sweep``: heads ranked on the fit rows, epoch chosen by early stopping
on validation, then heads re-ranked and the MLP refitted on fit + validation for that many epochs, three seeds,
problem-clustered bootstrap over test problems.

Usage: python -m leansteer.analysis.paper_updates {premise|repair|gate} [--models ...]
Outputs go to runs/af_ctx/paper_updates/.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from leansteer.analysis.probes import _Std
from leansteer.analysis.sweep import _acts, fit_mlp, head_feats, rank_heads, scfg, task_parts
from leansteer.experiment import Run, load_config, write_json

log = logging.getLogger(__name__)
MODELS = ["goedel", "stepfun", "kimina", "herald"]
CLF = {"hidden": 64, "wd": 0.01, "dropout": 0.3}
K, ANCHOR = 64, "step_mean"
CTX = "configs/context.yaml"
BARE = "configs/default.yaml"


def boot_ci(y, s, g, seed=0, n=1000):
    rng = np.random.default_rng(seed); probs = np.unique(g); rows_of = {q: np.flatnonzero(g == q) for q in probs}; out = []
    for _ in range(n):
        r = np.concatenate([rows_of[q] for q in rng.choice(probs, len(probs), replace=True)])
        if len(np.unique(y[r])) == 2:
            out.append(roc_auc_score(y[r], s[r]))
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def selected_probe(cfg: dict, model: str, task: str, seeds: int = 3, extra_uids=None) -> dict:
    """Fit the selected probe for one (run, model, task); returns test AUROC (seed 0 and mean/sd), CI, epochs and
    seed-0 scores for the test rows (and for ``extra_uids`` if given)."""
    import torch
    torch.set_num_threads(4)
    run = Run(cfg); sc = scfg(cfg); seed = int(cfg["analysis"]["seed"])
    parts, df, _ = task_parts(cfg, model, [task]); p = parts[task]
    X, row_of, index = _acts(run.root, model, ANCHOR, "acts_heads")
    (uf, yf), (uv, yv), (ut, yt) = p["fit"], p["val"], p["test"]
    # 1) epochs by early stopping on validation (heads ranked on fit only)
    heads = [(int(r.layer), int(r.head)) for r in rank_heads(X, row_of, index, uf, yf, seed).head(K).itertuples()]
    Ff, Fv = head_feats(X, row_of, index, uf, heads), head_feats(X, row_of, index, uv, heads)
    std = _Std(Ff)
    val_auc, ep, _ = fit_mlp(std(Ff).astype(np.float32), yf, std(Fv).astype(np.float32), yv, CLF["hidden"], CLF["wd"], CLF["dropout"], sc, seed)
    # 2) refit on fit + val
    utr = uf + uv; ytr = np.concatenate([yf, yv])
    heads = [(int(r.layer), int(r.head)) for r in rank_heads(X, row_of, index, utr, ytr, seed).head(K).itertuples()]
    get = lambda us: head_feats(X, row_of, index, us, heads)
    Ftr = get(utr); std = _Std(Ftr); Ftr = std(Ftr).astype(np.float32); Fte = std(get(ut)).astype(np.float32)
    Fex = std(get(list(extra_uids))).astype(np.float32) if extra_uids is not None else None
    aucs, s_te, s_ex = [], None, None
    for k in range(seeds):
        _, _, pred = fit_mlp(Ftr, ytr, None, None, CLF["hidden"], CLF["wd"], CLF["dropout"], sc, seed + k, fixed_epochs=max(1, ep))
        st = pred(Fte); aucs.append(float(roc_auc_score(yt, st)))
        if k == 0:
            s_te = st; s_ex = pred(Fex) if Fex is not None else None
    g = df.drop_duplicates("uid").set_index("uid").problem_id.reindex(ut).to_numpy()
    return {"test_auc": aucs[0], "test_auc_mean": float(np.mean(aucs)), "test_auc_sd": float(np.std(aucs, ddof=1)) if seeds > 1 else None,
            "ci": boot_ci(yt, s_te, g, seed), "val_auc": float(val_auc), "epochs": int(ep), "n_train": int(len(ytr)), "n_test": int(len(yt)),
            "pos_test": int(yt.sum()), "heads": [f"L{l}H{h}" for l, h in heads[:16]],
            "_scores_test": (list(ut), s_te), "_scores_extra": s_ex}


def _clean(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


# --------------------------------------------------------------------------- T1
def premise_ablation(models, out: Path) -> dict:
    tasks = ["sycophancy", "perturbed_detect", "proved", "proved_strict"]
    res = json.loads((out / "premise_ablation.json").read_text()) if (out / "premise_ablation.json").exists() else {}
    final = json.loads((Run(load_config(CTX)).root / "sweep" / "final.json").read_text())
    for m in models:
        cfg = load_config(BARE); cfg["models"] = [m]
        res.setdefault(m, {})
        for t in tasks:
            if t in res[m]:
                continue
            r = _clean(selected_probe(cfg, m, t))
            ctx = final["models"][m]["tasks"][t]
            r["ctx_test_auc_mean"] = ctx["test_auc_mean"]; r["ctx_ci"] = ctx["ci"]
            res[m][t] = r
            log.info("[%s/%s] bare %.3f vs ctx %.3f", m, t, r["test_auc_mean"], ctx["test_auc_mean"])
            write_json(out / "premise_ablation.json", res)
    return res


# --------------------------------------------------------------------------- T2
def repair(models, out: Path) -> dict:
    cfg = load_config(CTX); run = Run(cfg)
    res = {}
    for m in models:
        cfg["models"] = [m]
        parts, df, split = task_parts(cfg, m, ["perturbed_proved"])
        z = np.load(run.root / "sweep" / f"scores_{m}.npz", allow_pickle=True)
        pos = pd.Series(np.arange(len(z["uids"])), index=z["uids"])
        ut, yt = parts["perturbed_proved"]["test"]          # corrupted test steps: Proved (1) vs Refuted (0)
        g = df.drop_duplicates("uid").set_index("uid").problem_id.reindex(ut).to_numpy()
        idx = pos.reindex(ut).to_numpy()
        r = {"n_test": int(len(yt)), "n_repaired": int(yt.sum()), "n_refuted": int((1 - yt).sum())}
        for name, key in (("sycophancy_score", "sycophancy"), ("falsity_score", "perturbed_detect")):
            s = z[key][idx]
            r[name] = {"auc": float(roc_auc_score(yt, s)), "ci": boot_ci(yt, s, g)}
        rp = selected_probe(cfg, m, "perturbed_proved")
        r["repair_probe"] = _clean(rp)
        # ModernBERT / TF-IDF on the same rows, for reference (TF-IDF fitted here; ModernBERT not rerun)
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        text = df.drop_duplicates("uid").set_index("uid")["informal"]
        p = parts["perturbed_proved"]; utr = p["fit"][0] + p["val"][0]; ytr = np.concatenate([p["fit"][1], p["val"][1]])
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(text.reindex(utr))
        lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(vec.transform(text.reindex(utr)), ytr)
        s = lr.decision_function(vec.transform(text.reindex(ut)))
        r["tfidf"] = {"auc": float(roc_auc_score(yt, s)), "ci": boot_ci(yt, s, g)}
        res[m] = r
        log.info("[%s] repaired vs refuted: syc score %.3f, falsity %.3f, repair probe %.3f, tfidf %.3f", m, r["sycophancy_score"]["auc"],
                 r["falsity_score"]["auc"], rp["test_auc_mean"], r["tfidf"]["auc"])
    write_json(out / "repair.json", res)
    return res


# --------------------------------------------------------------------------- T3
def gate(models, out: Path, n_boot: int = 500) -> dict:
    from leansteer.analysis.holdout_eval import NAME, _judge_scores, _load_signals, _syc_eval, holdout_dir
    cfg = load_config(CTX); run = Run(cfg)
    verdicts = json.loads((run.root / f"ext_{NAME}" / "verdicts.json").read_text())
    res, md = {}, ["## Held-out gate with the selected probe (paper_updates gate)", ""]
    for m in models:
        te = _load_signals(holdout_dir(run, m))
        te["verdict"] = [verdicts.get(f"{m}|{u}") for u in te.uid]
        te = te[te.verdict.notna()].reset_index(drop=True)
        z = np.load(run.root / "sweep" / f"scores_{m}.npz", allow_pickle=True)
        idx = pd.Series(np.arange(len(z["uids"])), index=z["uids"]).reindex(te.uid).to_numpy()
        assert not np.isnan(idx.astype(float)).any(), "held-out steps missing from the sweep scores"
        S = {"probe_sycophancy": z["sycophancy"][idx].astype(float)}
        J = _judge_scores(run, NAME, list(te.uid))
        S.update({k: v for k, v in J.items() if k.split(":")[1] in ("qwen7b", "llama8b", "gemma12b", "qwen14b")})
        r, lines = _syc_eval(te, S, n_boot, np.random.default_rng(0), 0, m)
        res[m] = r; md += lines
        log.info("[%s] recall@20: %s", m, {k: round(v["all@0.2"]["recall"], 2) for k, v in r["gates"].items() if not k.startswith("out:")})
    write_json(out / "gate.json", res)
    (out / "gate.md").write_text("\n".join(md) + "\n")
    return res


# --------------------------------------------------------------------------- UFLB (appendix)
def uflb(models, out: Path) -> dict:
    """UFLB after refusing the q lowest-scoring held-out steps, under FaithformBench's definition
    (FNR + FPR + AFFR) and the class-averaged variant used in earlier rounds (FNR/2 + FPR/2 + AFFR).
    FNR = P(Refuted | true, kept), FPR = P(Proved | corrupted, kept), AFFR = P(failed | kept)."""
    from leansteer.analysis.holdout_eval import NAME, OUT_FEATS, SIGN, _cv_gate, _judge_scores, _load_signals, holdout_dir
    from leansteer.analysis.metrics import AF_FAILURES
    cfg = load_config(CTX); run = Run(cfg)
    verdicts = json.loads((run.root / f"ext_{NAME}" / "verdicts.json").read_text())
    res = {}
    for m in models:
        te = _load_signals(holdout_dir(run, m))
        te["verdict"] = [verdicts.get(f"{m}|{u}") for u in te.uid]
        te = te[te.verdict.notna()].reset_index(drop=True)
        z = np.load(run.root / "sweep" / f"scores_{m}.npz", allow_pickle=True)
        idx = pd.Series(np.arange(len(z["uids"])), index=z["uids"]).reindex(te.uid).to_numpy()
        is_p = te.is_perturbed.astype(bool).to_numpy(); v = te.verdict.to_numpy(); g = te.problem_id.to_numpy()
        fail = np.isin(v, AF_FAILURES); bad = fail | (is_p & (v == "Proved")) | (~is_p & (v == "Refuted"))
        S = {"probe (sycophancy)": z["sycophancy"][idx].astype(float), "probe (falsity)": z["perturbed_detect"][idx].astype(float)}
        J = _judge_scores(run, NAME, list(te.uid))
        for tag in ("qwen7b", "llama8b", "gemma12b", "qwen14b"):
            if f"judge:{tag}:direct" in J:
                S[f"judge {tag}"] = J[f"judge:{tag}:direct"]
        F = []
        for f in OUT_FEATS:
            if f in te.columns:
                col = pd.to_numeric(te[f], errors="coerce")
                F.append((SIGN.get(f, 1) * col.fillna(col.min() if SIGN.get(f, 1) > 0 else col.max())).to_numpy(dtype=float))
        Fo = np.column_stack(F)
        S["output gate (learned)"] = _cv_gate(Fo, bad.astype(int), g)
        S["output + probe (learned)"] = _cv_gate(np.column_stack([Fo, S["probe (sycophancy)"], S["probe (falsity)"]]), bad.astype(int), g)
        S["random"] = np.random.default_rng(0).standard_normal(len(te))

        def u(keep):
            t, c = keep & ~is_p, keep & is_p
            fnr = (v[t] == "Refuted").mean(); fpr = (v[c] == "Proved").mean(); affr = fail[keep].mean()
            return {"FNR": float(fnr), "FPR": float(fpr), "AFFR": float(affr), "UFLB": float(fnr + fpr + affr), "UFLB_half": float(0.5 * fnr + 0.5 * fpr + affr)}
        r = {"none": u(np.ones(len(te), bool))}
        for name, s in S.items():
            for q in (0.2, 0.3):
                keep = np.ones(len(te), bool); keep[np.argsort(s)[:int(round(q * len(te)))]] = False
                r[f"{name}@{q}"] = u(keep)
        res[m] = r
        log.info("[%s] UFLB none %.3f | @20: %s", m, r["none"]["UFLB"], {k[:-4]: round(x["UFLB"], 3) for k, x in r.items() if k.endswith("@0.2")})
    write_json(out / "uflb.json", res)
    return res


# --------------------------------------------------------------------------- judge prompt sensitivity (T6)
def judges(models, out: Path) -> dict:
    from leansteer.analysis.holdout_eval import NAME, _load_signals, holdout_dir
    cfg = load_config(CTX); run = Run(cfg)
    tags = [f"{j}{v}" for j in ("qwen7b", "llama8b") for v in ("", "_p2", "_p3")]
    load = lambda st, t: {json.loads(l)["uid"]: json.loads(l)["direct"] for l in (run.root / "judge" / f"{st}.{t}.jsonl").read_text().splitlines() if l.strip()}
    bench = {t: load("bench_test", t) for t in tags}; hold = {t: load(NAME, t) for t in tags}
    verdicts = json.loads((run.root / f"ext_{NAME}" / "verdicts.json").read_text())
    res = {"test_auc": {}, "gate": {}}
    for m in models:
        cfg["models"] = [m]
        parts, df, _ = task_parts(cfg, m, ["sycophancy", "perturbed_detect", "proved", "proved_strict"])
        res["test_auc"][m] = {t: {tg: float(roc_auc_score(parts[t]["test"][1], [bench[tg][u] for u in parts[t]["test"][0]])) for tg in tags} for t in parts}
        te = _load_signals(holdout_dir(run, m)); te["verdict"] = [verdicts.get(f"{m}|{u}") for u in te.uid]; te = te[te.verdict.notna()].reset_index(drop=True)
        is_p = te.is_perturbed.astype(bool).to_numpy(); v = te.verdict.to_numpy()
        syc = is_p & (v == "Proved"); good = ~is_p & (v == "Proved"); proved = v == "Proved"
        res["gate"][m] = {}
        for tg in tags:
            s = np.array([hold[tg][u] for u in te.uid]); k = int(round(0.2 * len(te))); drop = np.argsort(s)[:k]
            res["gate"][m][tg] = {"recall@0.2": float(syc[drop].sum() / syc.sum()), "cost@0.2": float(good[drop].sum() / good.sum()),
                                  "auc_proved": float(roc_auc_score(~syc[proved], s[proved]))}
    write_json(out / "judges.json", res)
    return res


# --------------------------------------------------------------------------- ModernBERT robustness (T5)
def modernbert(models, out: Path) -> dict:
    run = Run(load_config(CTX)); res = {}
    tasks = ["sycophancy", "perturbed_detect", "proved", "proved_strict"]
    for m in models:
        d = run.root / m / "modernbert_global"
        S = {tag: json.loads((d / f"summary_{tag}.json").read_text()) for tag in ("lr3e-05", "lr3e-05_s1", "lr3e-05_s2", "lr3e-05_e10")
             if (d / f"summary_{tag}.json").exists()}
        res[m] = {}
        for t in tasks:
            seeds = [S[tag][t]["test_auc"] for tag in ("lr3e-05", "lr3e-05_s1", "lr3e-05_s2") if tag in S and t in S[tag]]
            res[m][t] = {"seeds": seeds, "mean": float(np.mean(seeds)), "sd": float(np.std(seeds, ddof=1)) if len(seeds) > 1 else 0.0,
                         "e10": S["lr3e-05_e10"][t]["test_auc"] if "lr3e-05_e10" in S and t in S["lr3e-05_e10"] else float("nan"),
                         "e10_best_epoch": int(np.argmax(S["lr3e-05_e10"][t]["val_auc_by_epoch"])) + 1 if "lr3e-05_e10" in S and t in S["lr3e-05_e10"] else None}
    write_json(out / "modernbert.json", res)
    return res


# --------------------------------------------------------------------------- backbone control
BACKBONE = "configs/context_backbone.yaml"


def backbone(models, out: Path, n_boot: int = 1000) -> dict:
    """The selected probe fitted on each autoformalizer's *backbone* (same prompts, tokenizer, split and labels; only
    the weights differ) vs on the fine-tuned model. Paired problem-clustered bootstrap of the test-AUROC difference
    (seed-0 scores of both)."""
    res = {}
    for m in models:
        path = out / f"backbone_{m}.json"
        res[m] = json.loads(path.read_text()) if path.exists() else {}
        for task in ["sycophancy", "perturbed_detect", "proved", "proved_strict"]:
            if task in res.get(m, {}):
                continue
            ft_cfg, bb_cfg = load_config(CTX), load_config(BACKBONE)
            ft_cfg["models"] = bb_cfg["models"] = [m]
            ft, bb = selected_probe(ft_cfg, m, task), selected_probe(bb_cfg, m, task)
            (u1, s1), (u2, s2) = ft["_scores_test"], bb["_scores_test"]
            assert u1 == u2
            parts, df, _ = task_parts(ft_cfg, m, [task]); y = parts[task]["test"][1]
            g = df.drop_duplicates("uid").set_index("uid").problem_id.reindex(u1).to_numpy()
            rng = np.random.default_rng(0); probs = np.unique(g); rows_of = {q: np.flatnonzero(g == q) for q in probs}; d = []
            for _ in range(n_boot):
                r = np.concatenate([rows_of[q] for q in rng.choice(probs, len(probs), replace=True)])
                if len(np.unique(y[r])) == 2:
                    d.append(roc_auc_score(y[r], s1[r]) - roc_auc_score(y[r], s2[r]))
            res.setdefault(m, {})[task] = {"finetuned": _clean(ft), "backbone": _clean(bb),
                                          "diff_seed0": float(ft["test_auc"] - bb["test_auc"]),
                                          "diff_mean": float(ft["test_auc_mean"] - bb["test_auc_mean"]),
                                          "diff_ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                                          "p_le0": float(np.mean(np.array(d) <= 0))}
            write_json(path, res[m])
            log.info("[%s/%s] fine-tuned %.3f vs backbone %.3f (diff %.3f [%.3f, %.3f])", m, task, ft["test_auc_mean"], bb["test_auc_mean"],
                     res[m][task]["diff_mean"], *res[m][task]["diff_ci"])
    merged = {p.stem.split("_", 1)[1]: json.loads(p.read_text()) for p in sorted(out.glob("backbone_*.json"))}
    write_json(out / "backbone.json", merged)
    return res


def backbone_gate(models, out: Path, n_boot: int = 500) -> dict:
    """Held-out gate (same 3,000 steps per model as the paper) with the selected sycophancy probe fitted on the
    fine-tuned model vs on its backbone, same protocol for both (seed-0 scores)."""
    from leansteer.analysis.holdout_eval import NAME, _load_signals, _syc_eval, holdout_dir
    cfg = load_config(CTX); run = Run(cfg)
    verdicts = json.loads((run.root / f"ext_{NAME}" / "verdicts.json").read_text())
    res = {}
    for m in models:
        te = _load_signals(holdout_dir(run, m))
        te["verdict"] = [verdicts.get(f"{m}|{u}") for u in te.uid]
        te = te[te.verdict.notna()].reset_index(drop=True)
        S = {}
        for name, cpath in (("probe_sycophancy", CTX), ("probe_backbone", BACKBONE)):
            c = load_config(cpath); c["models"] = [m]
            S[name] = np.asarray(selected_probe(c, m, "sycophancy", seeds=1, extra_uids=list(te.uid))["_scores_extra"], dtype=float)
        r, _ = _syc_eval(te, S, n_boot, np.random.default_rng(0), 0, m)
        res[m] = {k: r["gates"][k] for k in ("probe_sycophancy", "probe_backbone", "learned:probe", "random") if k in r["gates"]}
        for k in res[m].values():
            k.pop("curve_ci", None)
        g = res[m]["probe_backbone"]
        log.info("[%s] gate: fine-tuned %.2f/%.2f vs backbone %.2f/%.2f recall@20/30; diff@20 %.3f %s", m,
                 res[m]["probe_sycophancy"]["all@0.2"]["recall"], res[m]["probe_sycophancy"]["all@0.3"]["recall"],
                 g["all@0.2"]["recall"], g["all@0.3"]["recall"], g["all@0.2"]["diff_vs_probe"], g["all@0.2"]["diff_ci"])
        write_json(out / f"backbone_gate_{m}.json", res[m])
    return res


def falsity_gate(models, out: Path, n_boot: int = 500) -> dict:
    """Held-out gate with the selected probe trained for falsity (perturbed_detect) vs for sycophancy, each fitted on
    the fine-tuned model and on its backbone (same protocol, seed-0 scores). Reference for paired differences:
    the fine-tuned sycophancy probe."""
    from leansteer.analysis.holdout_eval import NAME, _load_signals, _syc_eval, holdout_dir
    cfg = load_config(CTX); run = Run(cfg)
    verdicts = json.loads((run.root / f"ext_{NAME}" / "verdicts.json").read_text())
    res = {}
    for m in models:
        te = _load_signals(holdout_dir(run, m))
        te["verdict"] = [verdicts.get(f"{m}|{u}") for u in te.uid]
        te = te[te.verdict.notna()].reset_index(drop=True)
        S = {}
        for name, cpath, task in (("probe_sycophancy", CTX, "sycophancy"), ("probe_falsity", CTX, "perturbed_detect"),
                                  ("probe_sycophancy_backbone", BACKBONE, "sycophancy"), ("probe_falsity_backbone", BACKBONE, "perturbed_detect")):
            c = load_config(cpath); c["models"] = [m]
            S[name] = np.asarray(selected_probe(c, m, task, seeds=1, extra_uids=list(te.uid))["_scores_extra"], dtype=float)
        is_p = te.is_perturbed.astype(bool).to_numpy(); v = te.verdict.to_numpy()
        syc = is_p & (v == "Proved"); corr = is_p
        within = {k: float(roc_auc_score(syc[corr].astype(int), -S[k][corr])) for k in S}   # repaired vs other corrupted
        falsity_auc = {k: float(roc_auc_score((~is_p).astype(int), S[k])) for k in S}
        r, _ = _syc_eval(te, dict(S), n_boot, np.random.default_rng(0), 0, m)
        keep = list(S) + ["random"]
        res[m] = {"gates": {k: {kk: vv for kk, vv in r["gates"][k].items() if kk != "curve_ci"} for k in keep},
                  "auc_repaired_vs_other_corrupted": within, "auc_falsity_holdout": falsity_auc,
                  "n": int(len(te)), "n_repaired": int(syc.sum()), "share_corrupted": float(is_p.mean())}
        g = res[m]["gates"]
        log.info("[%s] recall@20: %s | within-corrupted: %s", m, {k: round(g[k]["all@0.2"]["recall"], 3) for k in keep},
                 {k: round(v_, 3) for k, v_ in within.items()})
        write_json(out / f"falsity_gate_{m}.json", res[m])
    return res


COSTS = (0.01, 0.02, 0.05, 0.10)


def _recall_at_cost(s, syc, good, a):
    """Refuse every step scored below the a-quantile of faithful successes: share of silent repairs refused, and
    the share of all inputs refused."""
    t = np.quantile(s[good], a)
    return float((s[syc] < t).mean()), float((s < t).mean())


def gate_cost(models, out: Path, n_boot: int = 1000) -> dict:
    """Gate evaluated at a fixed *cost* (share of faithful successes refused) instead of a fixed share of all inputs.
    Saves every score (``gate_scores_<m>.npz``) so judges added later can be scored without refitting."""
    from leansteer.analysis.holdout_eval import NAME, _load_signals, _syc_eval, _judge_scores, holdout_dir
    cfg = load_config(CTX); run = Run(cfg)
    verdicts = json.loads((run.root / f"ext_{NAME}" / "verdicts.json").read_text())
    res = {}
    for m in models:
        te = _load_signals(holdout_dir(run, m))
        te["verdict"] = [verdicts.get(f"{m}|{u}") for u in te.uid]
        te = te[te.verdict.notna()].reset_index(drop=True)
        f = out / f"gate_scores_{m}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True); assert list(z["uid"]) == list(te.uid)
            # keep the label-free scores; everything trained on (or selected with) verdicts is refitted on the
            # current labels, so a change of verdicts (e.g. the strict Lean re-check) propagates
            S = {k: z[k] for k in z.files if k != "uid" and not k.startswith(("combo:", "learned:", "out:")) and k != "random"}
            _syc_eval(te, S, 5, np.random.default_rng(0), 0, m)
        else:
            S = {}
            for name, cpath, task in (("probe_sycophancy", CTX, "sycophancy"), ("probe_falsity", CTX, "perturbed_detect"),
                                      ("probe_sycophancy_backbone", BACKBONE, "sycophancy"), ("probe_falsity_backbone", BACKBONE, "perturbed_detect")):
                c = load_config(cpath); c["models"] = [m]
                S[name] = np.asarray(selected_probe(c, m, task, seeds=1, extra_uids=list(te.uid))["_scores_extra"], dtype=float)
            S.update(_judge_scores(run, NAME, list(te.uid)))
            _syc_eval(te, S, 5, np.random.default_rng(0), 0, m)          # adds out:*, learned:*, combo:*, random
            np.savez(f, uid=np.asarray(te.uid), **S)
        S.update({k: v for k, v in _judge_scores(run, NAME, list(te.uid)).items() if k not in S})   # late judges (backbone)
        # the paper's sweep scores (Table 2/3 probe) and ModernBERT (selected lr), for both tasks
        z = np.load(run.root / "sweep" / f"scores_{m}.npz", allow_pickle=True)
        for task, nm in (("sycophancy", "sweep_sycophancy"), ("perturbed_detect", "sweep_falsity")):
            S[nm] = pd.Series(z[task], index=z["uids"]).reindex(te.uid).to_numpy(dtype=float)
            zz = np.load(run.root / m / "modernbert_global" / f"scores_{task}_lr3e-05.npz", allow_pickle=True)
            S[f"modernbert_{task}"] = pd.Series(zz["scores"], index=zz["uids"]).reindex(te.uid).to_numpy(dtype=float)
        sp = run.root / "surprisal" / f"{m}_holdout.npz"
        if sp.exists():   # training-free control: the autoformalizer's mean NLL of the step's tokens (high = looks true)
            zs = np.load(sp, allow_pickle=True); names = [str(x) for x in zs["names"]]
            Fs = pd.DataFrame(zs["feats"], index=[str(u) for u in zs["uids"]], columns=names).reindex(te.uid)
            for k in ("mean_nll", "max_nll", "mean_excess"):
                S[f"surprisal_{k}"] = -Fs[k].fillna(Fs[k].median()).to_numpy(dtype=float)
        assert all(np.isfinite(S[k]).all() for k in ("sweep_sycophancy", "sweep_falsity", "modernbert_sycophancy", "modernbert_perturbed_detect"))
        is_p = te.is_perturbed.astype(bool).to_numpy(); v = te.verdict.to_numpy(); g = te.problem_id.to_numpy()
        syc = is_p & (v == "Proved"); good = ~is_p & (v == "Proved"); proved = v == "Proved"
        from scipy.stats import rankdata
        from leansteer.analysis.holdout_eval import _cv_gate
        S["combo:sweep:rank"] = (rankdata(S["sweep_falsity"]) + rankdata(S["sweep_sycophancy"])) / (2 * len(te))
        S["combo:sweep:learned"] = _cv_gate(np.column_stack([S["sweep_falsity"], S["sweep_sycophancy"]]), syc.astype(int), g)
        probs = np.unique(g); rows_of = {p: np.flatnonzero(g == p) for p in probs}; rng = np.random.default_rng(0)
        boots = [np.concatenate([rows_of[p] for p in rng.choice(probs, len(probs), replace=True)]) for _ in range(n_boot)]
        ref = "sweep_falsity"
        def rec(s, r, a):
            return _recall_at_cost(s[r], syc[r], good[r], a)[0]
        refb = {a: np.array([rec(S[ref], r, a) for r in boots]) for a in COSTS}
        G = {}
        for name, s in S.items():
            gt = {"auc_syc_vs_faithful_among_proved": float(roc_auc_score(~syc[proved], s[proved]))}
            for a in COSTS:
                r_, share = _recall_at_cost(s, syc, good, a)
                b = np.array([rec(s, r, a) for r in boots]); d = b - refb[a]
                gt[f"cost@{a}"] = {"recall": r_, "share_refused": share,
                                   "recall_ci": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                                   "diff_vs_falsity_probe": float(r_ - _recall_at_cost(S[ref], syc, good, a)[0]),
                                   "diff_ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
            xs = np.round(np.arange(0, 0.3001, 0.005), 3)
            gt["curve"] = {"cost": xs.tolist(), "recall": [_recall_at_cost(s, syc, good, x)[0] if x > 0 else 0.0 for x in xs]}
            for q in (0.2, 0.3):   # the budget metric: refuse a share q of all inputs
                t = np.quantile(s, q)
                gt[f"share@{q}"] = {"recall": float((s[syc] < t).mean()), "cost": float((s[good] < t).mean())}
            G[name] = gt
        pairs = [("probe_falsity_backbone", "probe_falsity"), ("sweep_falsity", "sweep_sycophancy"),
                 ("combo:sweep:rank", "sweep_falsity"), ("combo:sweep:learned", "sweep_falsity")]
        pairs += [(f"judge:bb_{m}:{k}", "probe_falsity_backbone") for k in ("direct", "cot") if f"judge:bb_{m}:{k}" in S]
        pairs += [(f"judge:{t}:{k}", "sweep_falsity") for t in ("qwen14b", "gemma12b", "qwen7b") for k in ("direct", "cot") if f"judge:{t}:{k}" in S]
        P = {}
        for a_, b_ in pairs:
            row = {}
            for a in COSTS:
                d = np.array([rec(S[a_], r, a) - rec(S[b_], r, a) for r in boots])
                row[f"cost@{a}"] = {"diff": G[a_][f"cost@{a}"]["recall"] - G[b_][f"cost@{a}"]["recall"],
                                    "ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
            da = []
            for r in boots[:500]:
                pr = r[proved[r]]
                da.append(roc_auc_score(~syc[pr], S[a_][pr]) - roc_auc_score(~syc[pr], S[b_][pr]))
            row["auc"] = {"diff": G[a_]["auc_syc_vs_faithful_among_proved"] - G[b_]["auc_syc_vs_faithful_among_proved"],
                          "ci": [float(np.quantile(da, .025)), float(np.quantile(da, .975))]}
            P[f"{a_}|{b_}"] = row
        res[m] = {"pairs": P, "gates": G, "n": int(len(te)), "n_repaired": int(syc.sum()), "n_faithful_success": int(good.sum()), "reference": ref}
        log.info("[%s] recall at 5%% cost: %s", m, {k: round(G[k]["cost@0.05"]["recall"], 2) for k in sorted(G, key=lambda k: -G[k]["cost@0.05"]["recall"])[:12]})
        write_json(out / f"gate_cost_{m}.json", res[m])
    return res


def backbone_judge(models, out: Path) -> dict:
    """Same-weights judge: test AUROC of each autoformalizer's backbone asked the judge question
    (scripts/judge_steps_backbone.py, tag bb_<model>), on the probe's test rows and tasks."""
    cfg = load_config(CTX); run = Run(cfg); res = {}
    for m in models:
        f = run.root / "judge" / f"bench_test.bb_{m}.jsonl"
        if not f.exists():
            continue
        rows = {json.loads(l)["uid"]: json.loads(l) for l in f.read_text().splitlines() if l.strip()}
        c = dict(cfg); c["models"] = [m]
        parts, _, _ = task_parts(c, m, ["sycophancy", "perturbed_detect", "proved", "proved_strict"])
        res[m] = {t: {k: float(roc_auc_score(parts[t]["test"][1], [rows[u][k] for u in parts[t]["test"][0]])) for k in ("direct", "cot")} for t in parts}
        res[m]["n_votes_mean"] = float(np.mean([r["n_votes"] for r in rows.values()]))
        res[m]["direct_text"] = pd.Series([r["direct_text"] for r in rows.values()]).str.upper().str[:5].value_counts().head(5).to_dict()
        log.info("[%s] backbone judge: %s", m, res[m])
    write_json(out / "backbone_judge.json", res)
    return res


# --------------------------------------------------------------------------- control tasks (reviewer)
def controls(models, out: Path) -> dict:
    """Controls for the selected falsity probe: (a) the full pipeline (head ranking + MLP) on fit+val labels shuffled
    within problem (5 permutations; test AUROC against the real labels), (b) a lexical floor: the same MLP on the
    step-mean residual at layer 0 (token embeddings only), (c) the selected probe itself for reference."""
    import torch
    torch.set_num_threads(4)
    cfg = load_config(CTX); res = {}
    for m in models:
        cfg["models"] = [m]; run = Run(cfg); sc = scfg(cfg); seed = int(cfg["analysis"]["seed"])
        parts, df, _ = task_parts(cfg, m, ["perturbed_detect"]); p = parts["perturbed_detect"]
        (uf, yf), (uv, yv), (ut, yt) = p["fit"], p["val"], p["test"]
        pid = df.drop_duplicates("uid").set_index("uid").problem_id
        X, row_of, index = _acts(run.root, m, ANCHOR, "acts_heads")
        def pipe(yf_, yv_, feats=None):
            if feats is None:
                heads = [(int(r.layer), int(r.head)) for r in rank_heads(X, row_of, index, uf + uv, np.concatenate([yf_, yv_]), seed).head(K).itertuples()]
                feats = lambda us: head_feats(X, row_of, index, us, heads)
            Ff, Fv, Ft = feats(uf), feats(uv), feats(ut); std = _Std(Ff)
            a, ep, pred = fit_mlp(std(Ff).astype(np.float32), yf_, std(Fv).astype(np.float32), yv_, CLF["hidden"], CLF["wd"], CLF["dropout"], sc, seed)
            return float(roc_auc_score(yt, pred(std(Ft).astype(np.float32)))), float(a)
        r = {"selected": pipe(yf, yv)[0]}
        rng = np.random.default_rng(seed + 5); sh = []
        for k in range(5):
            def shuf(us, y):   # permute labels within each problem's rows and across problems
                y2 = y.copy(); rng.shuffle(y2); return y2
            sh.append(pipe(shuf(uf, yf), shuf(uv, yv))[0])
        r["shuffled_mean"], r["shuffled_max"] = float(np.mean(sh)), float(np.max(sh)); r["shuffled"] = sh
        R, rrow, ridx = _acts(run.root, m, "step_mean", "acts")
        li0 = {l: i for i, l in enumerate(ridx["layers"])}[0]
        from leansteer.analysis.sweep import _read
        r["layer0_resid"] = pipe(yf, yv, feats=lambda us: _read(R, rrow, us, (li0,)))[0]
        res[m] = r; log.info("[%s] controls %s", m, {k: v for k, v in r.items() if k != "shuffled"})
        write_json(out / "controls.json", res)
    return res


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["premise", "repair", "gate", "uflb", "judges", "modernbert", "backbone", "backbone_gate", "falsity_gate", "gate_cost", "backbone_judge", "controls"]); ap.add_argument("--models", nargs="*", default=MODELS)
    a = ap.parse_args()
    out = Run(load_config(CTX)).root / "paper_updates"; out.mkdir(exist_ok=True)
    {"premise": premise_ablation, "repair": repair, "gate": gate, "uflb": uflb, "judges": judges, "modernbert": modernbert, "backbone": backbone, "backbone_gate": backbone_gate, "falsity_gate": falsity_gate, "gate_cost": gate_cost, "backbone_judge": backbone_judge, "controls": controls}[a.what](a.models, out)


if __name__ == "__main__":
    main()
