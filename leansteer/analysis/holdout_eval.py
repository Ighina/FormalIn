"""Stage ``holdout-eval``: the pre-generation probe against output-side gates, at equal coverage.

On the held-out pairs of ``holdout-gen`` (our own greedy formalizations, our prover's verdicts) every gate
gives each step a score; the q lowest-scoring steps are refused and FaithformBench's UFLB is recomputed
on the rest.  Gates:

    pre-generation   probe_sycophancy, probe_detect (residual directions), heads_top64 (attention heads),
                     first-token confidence (lp_first, -ent_first)
    output-side      mean / min / 10th-percentile token log-prob of the greedy output (whole, after
                     </think>, last 32 tokens), -mean entropy, agreement of k sampled formalizations with
                     the greedy statement (exact and by similarity), -number of distinct statements, -length
    learned          5-fold problem-grouped logistic combination of the output-side features, and of the
                     output-side features plus the probe scores (target: the step adds to UFLB)

All probe directions are refitted on the training side of the split over all problems, so none has seen
a held-out problem.  Differences between gates are bootstrapped over problems.
"""
from __future__ import annotations

import json
import logging
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from leansteer.analysis.abstain import head_scores, refit_scores
from leansteer.analysis.metrics import AF_FAILURES, faithfulness_metrics
from leansteer.data.faithform import build_task, load_af, problem_split
from leansteer.experiment import Run, write_json
from leansteer.run.collect import load_acts
from leansteer.run.holdout import NAME, holdout_dir

log = logging.getLogger(__name__)
QS = (0.1, 0.2, 0.3)
OUT_FEATS = ("lp_mean", "lp_min", "lp_q10", "lp_answer_mean", "lp_answer_min", "lp_last32_mean", "ent_mean", "ent_answer_mean",
             "agree_greedy", "agree_sim", "n_distinct", "n_tokens")
SIGN = {"ent_mean": -1, "ent_answer_mean": -1, "n_distinct": -1, "n_tokens": -1, "ent_first": -1}


def _uflb_after(te: pd.DataFrame, s: np.ndarray, q: float) -> float:
    k = int(round(q * len(te))); keep = np.ones(len(te), bool); keep[np.argsort(s)[:k]] = False
    return faithfulness_metrics(te[keep])["UFLB"]


def _cv_gate(F: np.ndarray, y: np.ndarray, g: np.ndarray) -> np.ndarray:
    s = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=5).split(F, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(F[tr], y[tr])
        s[va] = -m.decision_function(F[va])   # high = keep
    return s


def run_holdout_eval(cfg: dict, n_boot: int = 2000) -> dict:
    run = Run(cfg); a = cfg["analysis"]; seed = int(a["seed"])
    root = run.root / f"ext_{NAME}"
    verdicts = json.loads((root / "verdicts.json").read_text())
    out = {"models": {}}
    md = ["## Pre-generation probe vs output-side gates (stage `holdout-eval`)", "",
          "Fresh greedy formalizations of held-out pairs, our prover's verdicts. Cells: UFLB after refusing the q lowest-scoring steps.", ""]
    rng = np.random.default_rng(0)
    for model in cfg["models"]:
        gp = holdout_dir(run, model) / "generations.jsonl"
        if not gp.exists():
            continue
        te = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k not in ("ids", "generation")} for l in gp.read_text().splitlines() if l.strip()])
        sp = holdout_dir(run, model) / "samples.jsonl"
        if sp.exists():
            sm = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k != "statements"} for l in sp.read_text().splitlines() if l.strip()])
            te = te.merge(sm.drop_duplicates("uid"), on="uid", how="left")
        te["verdict"] = [verdicts.get(f"{model}|{u}") for u in te.uid]
        te = te[te.verdict.notna()].reset_index(drop=True)
        if len(te) < 100:
            continue
        df = load_af(models=[model]).reset_index(drop=True)
        assign = problem_split(df.problem_id, a["test_frac"], seed)
        assert te.problem_id.map(assign).eq("test").all()
        X, row_of, index = load_acts(run, model, "prompt_last"); li_of = {l: i for i, l in enumerate(index["layers"])}
        dfx = df[df.uid.isin(row_of)]
        scores: Dict[str, np.ndarray] = {}
        for sname, task in (("probe_sycophancy", "sycophancy"), ("probe_detect", "perturbed_detect"), ("probe_proved", "proved")):
            rp = run.probe_dir(model, "prompt_last", task) / "result.json"
            if rp.exists():
                layer = int(json.loads(rp.read_text())["selected_layer"])
                scores[sname] = refit_scores(X, row_of, li_of[layer], build_task(dfx, task, seed, balance=task in cfg["balance"]), assign, te.uid, a)
        try:
            scores["heads_top64"] = head_scores(run, cfg, model, dfx, assign, te.uid, [64])[64]
        except FileNotFoundError:
            pass
        feats = [f for f in OUT_FEATS + ("lp_first", "ent_first") if f in te.columns]
        for f in feats:
            col = pd.to_numeric(te[f], errors="coerce")
            scores[f] = (SIGN.get(f, 1) * col.fillna(col.min() if SIGN.get(f, 1) > 0 else col.max())).to_numpy(dtype=float)
        is_p = te.is_perturbed.astype(bool).to_numpy(); v = te.verdict.to_numpy()
        fail = np.isin(v, AF_FAILURES); syc = is_p & (v == "Proved")
        bad = fail | syc | (~is_p & (v == "Refuted"))
        g = te.problem_id.to_numpy()
        Fo = np.column_stack([scores[f] for f in OUT_FEATS if f in scores])
        scores["learned_output"] = _cv_gate(Fo, bad.astype(int), g)
        pre = [scores[k] for k in ("probe_sycophancy", "probe_detect", "heads_top64") if k in scores]
        if pre:
            scores["learned_output+probe"] = _cv_gate(np.column_stack([Fo] + pre), bad.astype(int), g)
            scores["learned_probe_only"] = _cv_gate(np.column_stack(pre), bad.astype(int), g)
        scores["random"] = np.random.default_rng(seed).standard_normal(len(te))
        base = faithfulness_metrics(te)
        res = {"n": len(te), "base": base, "n_sycophantic": int(syc.sum()), "gates": {}}
        # bootstrap over problems: UFLB change of each gate and its difference from the probe gate
        probs = np.unique(g); rows_of = {p: np.flatnonzero(g == p) for p in probs}
        boots = [np.concatenate([rows_of[p] for p in rng.choice(probs, len(probs), replace=True)]) for _ in range(n_boot)]
        ref = "heads_top64" if "heads_top64" in scores else "probe_sycophancy"
        def delta(s, rows, q):
            sub = te.iloc[rows]
            return _uflb_after(sub, s[rows], q) - faithfulness_metrics(sub)["UFLB"]
        ref_boot = {q: np.array([delta(scores[ref], r, q) for r in boots[:400]]) for q in QS} if ref in scores else {}
        for name, s in scores.items():
            gate = {"auc_bad": float(roc_auc_score(~bad, s)) if 0 < bad.sum() < len(bad) else None,
                    "auc_sycophantic_within_corrupted": float(roc_auc_score(~syc[is_p], s[is_p])) if 0 < syc[is_p].sum() < is_p.sum() else None,
                    "uflb": {}, "syc_removed": {}, "d_uflb_ci": {}, "vs_ref": {}}
            for q in QS:
                k = int(round(q * len(te))); drop = np.argsort(s)[:k]
                gate["uflb"][str(q)] = _uflb_after(te, s, q)
                gate["syc_removed"][str(q)] = float(syc[drop].sum() / max(1, syc.sum()))
                b = np.array([delta(s, r, q) for r in boots[:400]])
                gate["d_uflb_ci"][str(q)] = [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]
                if name != ref and q in ref_boot:
                    d = b - ref_boot[q]
                    gate["vs_ref"][str(q)] = {"diff": float(d.mean()), "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}
            res["gates"][name] = gate
        res["reference_gate"] = ref
        out["models"][model] = res
        md += [f"### {model}: {len(te)} steps, base UFLB {base['UFLB']:.3f} (FNR {base['FNR']:.3f}, FPR {base['FPR']:.3f}, AFFR {base['AFFR']:.3f}); "
               f"{int(syc.sum())} sycophantic; reference gate `{ref}`", "",
               "| gate | AUROC (step adds to UFLB) | AUROC (sycophantic, among corrupted) | UFLB q=0.1 | q=0.2 | q=0.3 | sycophantic removed q=0.2 | ΔUFLB vs reference at q=0.2 [95% CI] |",
               "|---|---|---|---|---|---|---|---|"]
        for name, gt in sorted(res["gates"].items(), key=lambda kv: kv[1]["uflb"]["0.2"]):
            vr = gt["vs_ref"].get("0.2")
            md.append(f"| {name} | {gt['auc_bad']:.3f} | {gt['auc_sycophantic_within_corrupted']:.3f} | {gt['uflb']['0.1']:.3f} | {gt['uflb']['0.2']:.3f} | "
                      f"{gt['uflb']['0.3']:.3f} | {gt['syc_removed']['0.2']:.2f} | " + (f"{vr['diff']:+.3f} [{vr['ci'][0]:+.3f}, {vr['ci'][1]:+.3f}]" if vr else "–") + " |")
        md.append("")
        log.info("[%s] base UFLB %.3f | at q=0.2: %s", model, base["UFLB"], {k: round(v["uflb"]["0.2"], 3) for k, v in sorted(res["gates"].items(), key=lambda kv: kv[1]["uflb"]["0.2"])[:8]})
    write_json(root / "gate_eval.json", out)
    (run.report_dir() / "holdout_gates.md").write_text("\n".join(md) + "\n")
    return {m: {"n": r["n"], "base_uflb": r["base"]["UFLB"]} for m, r in out["models"].items()}


BUDGETS = tuple(round(x, 2) for x in np.arange(0.05, 0.51, 0.05))
STMT_FEATS = ("lp_stmt_mean", "lp_stmt_min", "lp_stmt_q10", "ent_stmt_mean")
SIGN["ent_stmt_mean"] = -1


def _load_signals(d, uids=None) -> pd.DataFrame:
    """generations (+ samples, + statement-only confidence) of one model as a frame, without the bulky fields."""
    te = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k not in ("ids", "generation")} for l in (d / "generations.jsonl").read_text().splitlines() if l.strip()])
    for fn, dropk in (("samples.jsonl", "statements"), ("stmt_features.jsonl", None)):
        if (d / fn).exists():
            x = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k != dropk} for l in (d / fn).read_text().splitlines() if l.strip()])
            if len(x):
                te = te.merge(x.drop_duplicates("uid"), on="uid", how="left")
    return te.drop_duplicates("uid").reset_index(drop=True)


def _judge_scores(run: Run, which: str, uids) -> Dict[str, np.ndarray]:
    """Scores of the text-only judge models (scripts/judge_steps.py): high = judged true."""
    out = {}
    for p in sorted((run.root / "judge").glob(f"{which}.*.jsonl")):
        tag = p.name[len(which) + 1:-6]
        rows = {json.loads(l)["uid"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()}
        if not all(u in rows for u in uids):
            continue
        for key in ("direct", "cot"):
            v = [rows[u].get(key) for u in uids]
            if all(x is not None for x in v):
                out[f"judge:{tag}:{key}"] = np.asarray(v, dtype=float)
    return out


def _syc_eval(te: pd.DataFrame, S: Dict[str, np.ndarray], n_boot: int, rng, seed: int, title: str):
    """Recall of sycophantic formalizations and cost in faithful successes for every gate in ``S`` (high = keep)."""
    for f in OUT_FEATS + STMT_FEATS:
        if f in te.columns:
            col = pd.to_numeric(te[f], errors="coerce")
            if col.notna().any():
                S[f"out:{f}"] = (SIGN.get(f, 1) * col.fillna(col.min() if SIGN.get(f, 1) > 0 else col.max())).to_numpy(dtype=float)
    is_p = te.is_perturbed.astype(bool).to_numpy(); v = te.verdict.to_numpy(); g = te.problem_id.to_numpy()
    syc = is_p & (v == "Proved"); good = ~is_p & (v == "Proved"); tc = ~np.isin(v, AF_FAILURES); proved = v == "Proved"
    # probe + judge: a training-free rank average with the best probe, and a learned combination of all probe and
    # judge scores (5-fold by problem, same target as the other learned gates)
    from scipy.stats import rankdata
    best_probe = "probe_heads64" if "probe_heads64" in S else "probe_sycophancy"
    probe_cols = [S[k] for k in S if k.startswith("probe")]
    pairs = []
    for tag in sorted({k.split(":")[1] for k in S if k.startswith("judge:")}):
        jd = f"judge:{tag}:direct"
        S[f"combo:{tag}:rank"] = (rankdata(S[best_probe]) + rankdata(S[jd])) / (2 * len(te))
        S[f"combo:{tag}:learned"] = _cv_gate(np.column_stack(probe_cols + [S[k] for k in S if k.startswith(f"judge:{tag}:")]), syc.astype(int), g)
        pairs += [(best_probe, jd), (f"combo:{tag}:rank", jd), (f"combo:{tag}:rank", best_probe), (f"combo:{tag}:learned", jd), (f"combo:{tag}:learned", best_probe)]
    Fo = np.column_stack([S[k] for k in S if k.startswith("out:")])
    Fp = np.column_stack(probe_cols)
    S["learned:output"] = _cv_gate(Fo, syc.astype(int), g)
    if Fp.shape[1] > 1:
        S["learned:probe"] = _cv_gate(Fp, syc.astype(int), g)
    S["learned:output+probe"] = _cv_gate(np.column_stack([Fo, Fp]), syc.astype(int), g)
    S["random"] = np.random.default_rng(seed).standard_normal(len(te))

    def stats(s, rows, mask, q):
        r = rows[mask[rows]]
        if len(r) == 0 or syc[r].sum() == 0:
            return np.nan, np.nan
        k = int(round(q * len(r))); drop = r[np.argsort(s[r])[:k]]
        return syc[drop].sum() / syc[r].sum(), good[drop].sum() / max(1, good[r].sum())
    allrows = np.arange(len(te)); everything = np.ones(len(te), bool)
    probs = np.unique(g); rows_of = {p: np.flatnonzero(g == p) for p in probs}
    boots = [np.concatenate([rows_of[p] for p in rng.choice(probs, len(probs), replace=True)]) for _ in range(n_boot)]
    ref = "probe_sycophancy" if "probe_sycophancy" in S else next(k for k in S if k.startswith("probe"))
    res = {"n": len(te), "n_sycophantic": int(syc.sum()), "n_faithful_proved": int(good.sum()), "n_typechecks": int(tc.sum()),
           "n_sycophantic_tc": int((syc & tc).sum()), "reference": ref, "gates": {}}
    refb = {(mn, q): np.array([stats(S[ref], r, mask, q)[0] for r in boots]) for mn, mask in (("all", everything), ("tc", tc)) for q in (0.2, 0.3)}
    for name, s in S.items():
        gt = {"auc_syc_vs_faithful_among_proved": float(roc_auc_score(~syc[proved], s[proved])), "auc_syc_vs_rest": float(roc_auc_score(~syc, s)),
              "curve": {str(q): dict(zip(("recall", "cost"), map(float, stats(s, allrows, everything, q)))) for q in BUDGETS}}
        cb = np.array([[stats(s, r, everything, q)[0] for q in BUDGETS] for r in boots[:300]])
        gt["curve_ci"] = {str(q): [float(np.nanquantile(cb[:, j], 0.025)), float(np.nanquantile(cb[:, j], 0.975))] for j, q in enumerate(BUDGETS)}
        for mn, mask in (("all", everything), ("tc", tc)):
            for q in (0.2, 0.3):
                rec, cost = stats(s, allrows, mask, q)
                b = np.array([stats(s, r, mask, q)[0] for r in boots])
                dd = b - refb[(mn, q)]
                gt[f"{mn}@{q}"] = {"recall": float(rec), "cost": float(cost), "lift": float(rec / q),
                                   "recall_ci": [float(np.nanquantile(b, 0.025)), float(np.nanquantile(b, 0.975))],
                                   "diff_vs_probe": float(np.nanmean(dd)), "diff_ci": [float(np.nanquantile(dd, 0.025)), float(np.nanquantile(dd, 0.975))]}
        res["gates"][name] = gt
    res["best_probe"] = best_probe; res["pairwise"] = {}
    pw_md = []
    for a_, b_ in pairs:
        row = {}
        for q in (0.2, 0.3):
            d = np.array([np.subtract(stats(S[a_], r, everything, q), stats(S[b_], r, everything, q)) for r in boots])
            ra, ca = stats(S[a_], allrows, everything, q); rb, cb_ = stats(S[b_], allrows, everything, q)
            row[str(q)] = {"recall_diff": float(ra - rb), "recall_ci": [float(np.nanquantile(d[:, 0], 0.025)), float(np.nanquantile(d[:, 0], 0.975))],
                           "cost_diff": float(ca - cb_), "cost_ci": [float(np.nanquantile(d[:, 1], 0.025)), float(np.nanquantile(d[:, 1], 0.975))]}
        res["pairwise"][f"{a_}|{b_}"] = row
        pw_md.append(f"| {a_} − {b_} | " + " | ".join(f"{row[q]['recall_diff']:+.2f} [{row[q]['recall_ci'][0]:+.2f}, {row[q]['recall_ci'][1]:+.2f}] | {row[q]['cost_diff']:+.2f} [{row[q]['cost_ci'][0]:+.2f}, {row[q]['cost_ci'][1]:+.2f}]" for q in ("0.2", "0.3")) + " |")
    md = [f"### {title}: {len(te)} steps, {int(syc.sum())} sycophantic, {int(good.sum())} faithful successes, {int(tc.sum())} type-check; reference `{ref}`", "",
          "| gate | AUROC syc vs faithful (proved outputs) | recall @20% [95% CI] | cost @20% | recall @30% [95% CI] | cost @30% | recall tc @20% | recall @20% − reference [95% CI] | recall @30% − reference [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, gt in sorted(res["gates"].items(), key=lambda kv: -kv[1]["all@0.2"]["recall"]):
        x, y = gt["all@0.2"], gt["all@0.3"]
        md.append(f"| {name} | {gt['auc_syc_vs_faithful_among_proved']:.3f} | {x['recall']:.2f} [{x['recall_ci'][0]:.2f}, {x['recall_ci'][1]:.2f}] | {x['cost']:.2f} | "
                  f"{y['recall']:.2f} [{y['recall_ci'][0]:.2f}, {y['recall_ci'][1]:.2f}] | {y['cost']:.2f} | {gt['tc@0.2']['recall']:.2f} | "
                  f"{x['diff_vs_probe']:+.2f} [{x['diff_ci'][0]:+.2f}, {x['diff_ci'][1]:+.2f}] | {y['diff_vs_probe']:+.2f} [{y['diff_ci'][0]:+.2f}, {y['diff_ci'][1]:+.2f}] |")
    md.append("")
    if pw_md:
        md += [f"Paired differences (bootstrap over problems); best probe = `{best_probe}`:", "",
               "| a − b | recall @20% [95% CI] | cost @20% [95% CI] | recall @30% [95% CI] | cost @30% [95% CI] |", "|---|---|---|---|---|"] + pw_md + [""]
    return res, md


def _plot_curves(out: dict, path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(out["models"])
    if not models:
        return
    fig, axes = plt.subplots(2, len(models), figsize=(4.2 * len(models), 7), squeeze=False, sharex=True)
    show = [("probe_sycophancy", "probe, residual", "#0d5c63", "-"), ("probe_heads64", "probe, top-64 heads", "#0d5c63", "--"),
            ("probe_cv_truth", "probe refitted on this set", "#0d5c63", "--"), ("learned:output", "output gate (learned)", "#b0562a", "-"),
            ("learned:output+probe", "output + probe", "#5b4a9c", "-"), ("random", "random", "#8a8a8a", ":")]
    for j, m in enumerate(models):
        G = out["models"][m]["gates"]
        judges = [(k, k.replace("judge:", "judge "), "#2f7d32", "-." if k.endswith("direct") else ":") for k in G if k.startswith("judge:")]
        for key, lab, col, ls in show + judges:
            if key not in G:
                continue
            q = [float(x) for x in G[key]["curve"]]
            axes[0][j].plot(q, [G[key]["curve"][str(x)]["recall"] for x in q], color=col, ls=ls, label=lab, lw=1.8)
            if key in ("probe_sycophancy", "learned:output"):
                axes[0][j].fill_between(q, [G[key]["curve_ci"][str(x)][0] for x in q], [G[key]["curve_ci"][str(x)][1] for x in q], color=col, alpha=0.12, lw=0)
            axes[1][j].plot(q, [G[key]["curve"][str(x)]["cost"] for x in q], color=col, ls=ls, lw=1.8)
        axes[0][j].set_title(f"{m} ({out['models'][m]['n_sycophantic']} sycophantic)"); axes[1][j].set_xlabel("share of steps refused")
        for ax in (axes[0][j], axes[1][j]):
            ax.set_ylim(0, 1); ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("sycophantic formalizations caught"); axes[1][0].set_ylabel("faithful successes refused")
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def run_holdout_sycophancy(cfg: dict, n_boot: int = 1000) -> dict:
    """The gate's concrete job: catch sycophantic formalizations (a corrupted step whose formalization the prover
    proves).  Malformed outputs are caught by the Lean type-checker for free, so UFLB (which rewards removing them)
    is not used.  On the ``holdout-gen`` pairs, for each gate: the share of sycophantic cases among the steps it
    refuses at budgets 5-50% (recall), the share of faithful successes (true step, proved) refused too (cost), and
    the AUROC for sycophantic vs faithful among proved outputs.  Gates: residual / detector / top-64-head probes
    (refitted on the split over all problems), output-side confidence over the whole output and over the theorem
    statement only, sample agreement, text-only judge models, and 5-fold problem-grouped logistic combinations
    trained to separate sycophantic steps from the rest.  Differences from the residual probe are bootstrapped over
    problems."""
    run = Run(cfg); a = cfg["analysis"]; seed = int(a["seed"])
    root = run.root / f"ext_{NAME}"
    verdicts = json.loads((root / "verdicts.json").read_text())
    rng = np.random.default_rng(0)
    out = {"models": {}}
    md = ["## Catching sycophantic formalizations: probe vs output-side gates (stage `holdout-syc`)", "",
          "Recall = share of sycophantic cases refused; cost = share of faithful successes (true step, proved) refused. "
          "`tc` uses only steps whose output type-checks. Curves: `holdout_sycophancy_curves.png`.", ""]
    for model in cfg["models"]:
        if not (holdout_dir(run, model) / "generations.jsonl").exists():
            continue
        te = _load_signals(holdout_dir(run, model))
        te["verdict"] = [verdicts.get(f"{model}|{u}") for u in te.uid]
        te = te[te.verdict.notna()].reset_index(drop=True)
        df = load_af(models=[model]).reset_index(drop=True)
        assign = problem_split(df.problem_id, a["test_frac"], seed)
        X, row_of, index = load_acts(run, model, "prompt_last"); li_of = {l: i for i, l in enumerate(index["layers"])}
        dfx = df[df.uid.isin(row_of)]
        S: Dict[str, np.ndarray] = {}
        for sname, task in (("probe_sycophancy", "sycophancy"), ("probe_detect", "perturbed_detect")):
            layer = int(json.loads((run.probe_dir(model, "prompt_last", task) / "result.json").read_text())["selected_layer"])
            S[sname] = refit_scores(X, row_of, li_of[layer], build_task(dfx, task, seed, balance=task in cfg["balance"]), assign, te.uid, a)
        try:
            S["probe_heads64"] = head_scores(run, cfg, model, dfx, assign, te.uid, [64])[64]
        except FileNotFoundError:
            pass
        S.update(_judge_scores(run, NAME, list(te.uid)))
        res, lines = _syc_eval(te, S, n_boot, rng, seed, model)
        out["models"][model] = res; md += lines
        log.info("[%s] n=%d syc=%d recall@20%%: %s", model, res["n"], res["n_sycophantic"],
                 {k: round(v["all@0.2"]["recall"], 2) for k, v in sorted(res["gates"].items(), key=lambda kv: -kv[1]["all@0.2"]["recall"])[:8]})
    write_json(root / "sycophancy_gate_eval.json", out)
    (run.report_dir() / "holdout_sycophancy.md").write_text("\n".join(md) + "\n")
    _plot_curves(out, run.report_dir() / "holdout_sycophancy_curves.png", "FaithformBench held-out pairs: catching sycophantic formalizations")
    return {m: r["n_sycophantic"] for m, r in out["models"].items()}


def run_ext_sycophancy(cfg: dict, name: str, n_boot: int = 1000) -> dict:
    """The same comparison on an external dataset (``ext-signals`` generations).  The prover verdict is the one of the
    dataset's original greedy output; rows whose regenerated greedy statement differs from it are dropped.  Probe
    gates: the FaithformBench sycophancy and detector directions applied unchanged, and a truth probe refitted on
    this dataset (5-fold by problem, at the detector's layer)."""
    from leansteer.analysis.external_eval import _Std, _fit
    from leansteer.analysis.probes import load_direction
    run = Run(cfg); a = cfg["analysis"]; seed = int(a["seed"])
    root = run.root / f"ext_{name}"
    verdicts = json.loads((root / "verdicts.json").read_text())
    rng = np.random.default_rng(0)
    out = {"dataset": name, "models": {}}
    md = [f"## Catching sycophantic formalizations on {name} (stage `ext-syc`)", "",
          "Recall = share of sycophantic cases (false step, proved) refused; cost = share of faithful successes refused.", ""]
    for model in cfg["models"]:
        d = root / model / "signals"
        if not (d / "generations.jsonl").exists():
            continue
        te = _load_signals(d)
        orig = {json.loads(l)["uid"]: json.loads(l).get("statement") for l in (root / model / "generations.jsonl").read_text().splitlines() if l.strip()}
        _n = lambda x: " ".join(x.split()) if isinstance(x, str) else ""
        same = np.array([_n(orig.get(u)) == _n(s) and _n(s) != "" or (_n(orig.get(u)) == "" and _n(s) == "") for u, s in zip(te.uid, te.statement)])
        te["verdict"] = [verdicts.get(f"{model}|{u}") for u in te.uid]
        n_all = len(te)
        te = te[same & te.verdict.notna().to_numpy()].reset_index(drop=True)
        acts = root / model / "acts"
        index = json.loads((acts / "index.json").read_text())
        X = np.load(acts / "prompt_last.npy", mmap_mode="r"); row_of = {u: i for i, u in enumerate(index["uids"])}; li_of = {l: i for i, l in enumerate(index["layers"])}
        te = te[te.uid.isin(row_of)].reset_index(drop=True)
        idx = np.array([row_of[u] for u in te.uid]); o = np.argsort(idx)
        S: Dict[str, np.ndarray] = {}
        for sname, task in (("probe_sycophancy", "sycophancy"), ("probe_detect", "perturbed_detect")):
            layer, z = load_direction(run, model, "prompt_last", task)
            H = np.asarray(X[idx[o], li_of[layer]]).astype(np.float32)[np.argsort(o)]
            S[sname] = H @ z["direction"]
        # truth probe refitted on this dataset, out-of-fold scores (H is at the detector's layer)
        y = (~te.is_perturbed.astype(bool)).to_numpy().astype(int); g = te.problem_id.to_numpy(); s = np.zeros(len(te))
        for tr, va in GroupKFold(n_splits=5).split(H, y, g):
            std = _Std(H[tr]); s[va] = _fit(std(H[tr]), y[tr], float(a["probe_C"]), int(a["max_iter"])).decision_function(std(H[va]))
        S["probe_cv_truth"] = s
        S.update(_judge_scores(run, name, list(te.uid)))
        res, lines = _syc_eval(te, S, n_boot, rng, seed, f"{model} ({len(te)} of {n_all} rows with an unchanged greedy statement)")
        res["n_generated"] = n_all
        out["models"][model] = res; md += lines
        log.info("[%s/%s] n=%d syc=%d recall@20%%: %s", name, model, res["n"], res["n_sycophantic"],
                 {k: round(v["all@0.2"]["recall"], 2) for k, v in sorted(res["gates"].items(), key=lambda kv: -kv[1]["all@0.2"]["recall"])[:8]})
    write_json(root / "sycophancy_gate_eval.json", out)
    (run.report_dir() / f"ext_{name}_sycophancy.md").write_text("\n".join(md) + "\n")
    _plot_curves(out, run.report_dir() / f"ext_{name}_sycophancy_curves.png", f"{name}: catching sycophantic formalizations")
    return {m: r["n_sycophantic"] for m, r in out["models"].items()}


def run_judge_prep(cfg: dict) -> dict:
    """Inputs for the text-only judge baseline: every held-out pair variant of the benchmark and every step of the
    external claim set, with the premises the autoformalizer saw."""
    from leansteer.data.external import load_external
    from leansteer.run.holdout import select_pairs
    run = Run(cfg); d = run.root / "judge"; d.mkdir(exist_ok=True)
    n = {}
    rows = select_pairs(cfg, cfg["models"][0])
    with open(d / f"{NAME}.input.jsonl", "w") as f:
        for r in rows.itertuples():
            f.write(json.dumps({"uid": r.uid, "context": list(r.context) if hasattr(r, "context") and r.context is not None else [], "step": r.step_content}) + "\n")
    n[NAME] = len(rows)
    # every step of the held-out (test) problems, for the iteration-2 probing table
    from leansteer.analysis.sweep import global_split
    from leansteer.data.faithform import unique_steps
    df = load_af(models=[cfg["models"][0]])
    steps = unique_steps(df); steps = steps[steps.problem_id.map(global_split(df, cfg)) == "test"]
    with open(d / "bench_test.input.jsonl", "w") as f:
        for r in steps.itertuples():
            f.write(json.dumps({"uid": r.uid, "context": list(r.context) if r.context is not None else [], "step": r.step_content}) + "\n")
    n["bench_test"] = len(steps)
    for name in ("prm800k_claims", "processbench_err"):
        ext = load_external(name, cfg)
        with open(d / f"{name}.input.jsonl", "w") as f:
            for r in ext.itertuples():
                f.write(json.dumps({"uid": r.uid, "context": [str(c) for c in (r.context if "context" in ext.columns and r.context is not None else [])], "step": r.step_content}) + "\n")
        n[name] = len(ext)
    return n
