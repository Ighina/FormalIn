"""Tracer label: did the autoformalizer write down the number it was given?

For a perturbed step whose corruption replaces exactly one number of the true step, the *planted* number is the
tracer.  The label is read off the Lean statement by string match, with the clean twin as the control:

    eligible   one planted and one removed number; the planted number does not occur in the premises, in the true
               step, or in the clean twin's statement; the clean twin's statement contains the original number
               (so the autoformalizer does formalize that quantity when nothing is wrong)
    kept       the planted number occurs in the perturbed step's statement
    lost       it does not (``restored`` when the original number occurs instead)

No prover, judge or reference formalization is involved.  Two sources of statements: the benchmark's stored
outputs (all problems; used to fit and test probes) and our fresh greedy formalizations of the held-out pairs
(``holdout-gen``; used with our prover's verdicts).  Stages: ``tracer-label`` (labels, cross-tabulation with the
verdict, audit sample) and ``tracer-probe`` (the iteration-2 probing method on lost-vs-kept, with text, cross-model
and shuffled-label controls).
"""
from __future__ import annotations

import json
import logging
import re
from decimal import Decimal, InvalidOperation
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

from leansteer.data.faithform import extract_statement, load_af
from leansteer.experiment import Run, write_json

log = logging.getLogger(__name__)
_NUM = re.compile(r"(?<![A-Za-z_\d.])\d+(?:\.\d+)?")
_FRAC = re.compile(r"(?<![A-Za-z_\d.])(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)(?![\d.])")
_LATEX_FRAC = re.compile(r"\\[dt]?frac\s*\{\s*(\d+(?:\.\d+)?)\s*\}\s*\{\s*(\d+(?:\.\d+)?)\s*\}")
_SIG = re.compile(r"theorem[\s\S]*?(?::=\s*by\b|$)")


def _norm(x: str) -> Optional[str]:
    try:
        d = Decimal(x).normalize()
    except InvalidOperation:
        return None
    return format(d, "f")


def numbers(text: str, with_fractions: bool = False, percent: bool = False) -> Set[str]:
    """Number tokens of ``text`` as normalised decimal strings (``0.80`` -> ``0.8``, ``1,200`` -> ``1200``).
    ``with_fractions`` also adds the value of every ``a / b`` (Lean writes 0.5 as 1/2); ``percent`` adds x/100 for
    ``x%`` (a step's 20% may be formalized as 0.2)."""
    if not isinstance(text, str):
        return set()
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    t = _LATEX_FRAC.sub(lambda m: f" {m.group(1)} / {m.group(2)} ", t)
    out = {n for n in (_norm(m.group(0)) for m in _NUM.finditer(t)) if n is not None}
    if with_fractions:
        for m in _FRAC.finditer(t):
            try:
                if Decimal(m.group(2)) != 0:
                    out.add(format((Decimal(m.group(1)) / Decimal(m.group(2))).normalize(), "f"))
            except InvalidOperation:
                pass
    if percent:
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:\\?%|percent)", t):
            out.add(format((Decimal(m.group(1)) / 100).normalize(), "f"))
    return out


def signature(output) -> Optional[str]:
    """The theorem statement text inside a stored output, whatever its form (raw response, proof, negation proof)."""
    if not isinstance(output, str) or not output.strip() or output.strip().startswith("-- Failed"):
        return None
    s = extract_statement(output)
    if s:
        return s
    m = _SIG.search(output)
    return m.group(0) if m else None


def label_pairs(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows``: one line per step variant with problem_id, node_id, is_perturbed, step_content, context (list),
    stmt (statement text or None), verdict.  Returns one line per eligible perturbed step."""
    true = rows[~rows.is_perturbed.astype(bool)].drop_duplicates(["problem_id", "node_id"]).set_index(["problem_id", "node_id"])
    out = []
    why = {"no_twin": 0, "not_one_number": 0, "planted_elsewhere": 0, "no_statement": 0, "clean_drops_original": 0, "planted_in_clean_statement": 0}
    for r in rows[rows.is_perturbed.astype(bool)].itertuples():
        key = (r.problem_id, r.node_id)
        if key not in true.index:
            why["no_twin"] += 1; continue
        t = true.loc[key]
        nt, npert = numbers(t.step_content), numbers(r.step_content)
        planted, removed = npert - nt, nt - npert
        if len(planted) != 1 or len(removed) != 1:
            why["not_one_number"] += 1; continue
        p, o = next(iter(planted)), next(iter(removed))
        ctx = " ".join(str(c) for c in (r.context if r.context is not None else []))
        if p in numbers(ctx):
            why["planted_elsewhere"] += 1; continue
        if not isinstance(r.stmt, str) or not isinstance(t.stmt, str):
            why["no_statement"] += 1; continue
        sp, st = numbers(r.stmt, with_fractions=True), numbers(t.stmt, with_fractions=True)
        alt = lambda x: {x} | ({format((Decimal(x) / 100).normalize(), "f")} if re.search(re.escape(x) + r"\s*(?:\\?%|percent)", r.step_content + " " + t.step_content) else set())
        if not (alt(o) & st):
            why["clean_drops_original"] += 1; continue
        if alt(p) & st:
            why["planted_in_clean_statement"] += 1; continue
        kept = bool(alt(p) & sp)
        out.append({"uid": r.uid, "problem_id": r.problem_id, "node_id": r.node_id, "planted": p, "original": o, "kept": kept, "lost": not kept,
                    "restored": (not kept) and bool(alt(o) & sp), "verdict": r.verdict, "verdict_true": t.verdict,
                    "step": r.step_content, "step_true": t.step_content, "stmt": r.stmt, "stmt_true": t.stmt})
    df = pd.DataFrame(out)
    df.attrs["excluded"] = why
    return df


def bench_labels(model: str) -> pd.DataFrame:
    df = load_af(models=[model], with_outputs=True)
    df["stmt"] = df.autoformalizer_output.map(signature)
    return label_pairs(df)


def holdout_labels(run: Run, model: str) -> pd.DataFrame:
    from leansteer.run.holdout import NAME, holdout_dir
    gens = [json.loads(l) for l in (holdout_dir(run, model) / "generations.jsonl").read_text().splitlines() if l.strip()]
    vd = json.loads((run.root / f"ext_{NAME}" / "verdicts.json").read_text())
    df = load_af(models=[model]).drop_duplicates("uid").set_index("uid")
    rows = pd.DataFrame([{"uid": g["uid"], "problem_id": g["problem_id"], "node_id": g["node_id"], "is_perturbed": g["is_perturbed"], "step_content": g["step"],
                          "context": df.context.get(g["uid"], []), "stmt": g.get("statement"), "verdict": vd.get(f"{model}|{g['uid']}", "missing")} for g in gens]).drop_duplicates("uid")
    return label_pairs(rows)


def _xtab(lab: pd.DataFrame) -> dict:
    oc = lambda v: "Failed" if v in ("TC_Fail", "AF_Fail") else v
    t = pd.crosstab(np.where(lab.kept, "kept", np.where(lab.restored, "lost: original restored", "lost: neither number")), lab.verdict.map(oc))
    return {i: {c: int(t.loc[i, c]) for c in t.columns} for i in t.index}


def run_tracer_label(cfg: dict, n_audit: int = 200) -> dict:
    run = Run(cfg); d = run.root / "tracer"; d.mkdir(exist_ok=True)
    out = {"models": {}}; audit = []
    rng = np.random.default_rng(int(cfg["analysis"]["seed"]) + 5)
    for model in cfg["models"]:
        res = {}
        for src, lab in (("bench", bench_labels(model)), ("holdout", holdout_labels(run, model))):
            lab.to_parquet(d / f"labels_{src}_{model}.parquet")
            n_pert = None
            res[src] = {"n_eligible": int(len(lab)), "lost": int(lab.lost.sum()), "restored": int(lab.restored.sum()), "loss_rate": float(lab.lost.mean()) if len(lab) else None,
                        "excluded": lab.attrs.get("excluded"), "by_verdict": _xtab(lab) if len(lab) else {},
                        "proved_share_kept": float(lab.kept[lab.verdict == "Proved"].mean()) if (lab.verdict == "Proved").any() else None}
            if src == "bench" and len(lab):
                for grp, k in ((lab[lab.lost], n_audit // 8), (lab[lab.kept], n_audit // 8)):
                    pick = grp.iloc[rng.choice(len(grp), min(k, len(grp)), replace=False)]
                    audit += [{"model": model, **r._asdict()} for r in pick.itertuples(index=False)]
            log.info("[tracer/%s/%s] eligible %d, lost %d (%.1f%%), restored %d | proved outputs that kept the planted number: %s", model, src, len(lab), lab.lost.sum(),
                     100 * lab.lost.mean() if len(lab) else 0, lab.restored.sum(), res[src]["proved_share_kept"])
        out["models"][model] = res
    write_json(d / "labels.json", out)
    L = ["## Tracer label audit sample", "", f"{len(audit)} eligible perturbed steps from the benchmark's stored outputs, half labelled lost and half kept per model. "
         "For each: is the label right, i.e. does the perturbed statement contain (kept) or not contain (lost) the planted number as a quantity?", ""]
    for i, a in enumerate(audit):
        L += [f"### {i + 1}. {a['model']} · {'LOST' if a['lost'] else 'KEPT'}{' (original restored)' if a['restored'] else ''} · planted {a['planted']}, original {a['original']} · verdict {a['verdict']}", "",
              f"- true step: {a['step_true']}", f"- perturbed step: {a['step']}", f"- clean statement: `{' '.join(a['stmt_true'].split())[:400]}`",
              f"- perturbed statement: `{' '.join(a['stmt'].split())[:400]}`", ""]
    (run.report_dir() / "tracer_audit.md").write_text("\n".join(L) + "\n")
    return {m: {s: {k: v[k] for k in ("n_eligible", "lost", "restored")} for s, v in r.items()} for m, r in out["models"].items()}


# --------------------------------------------------------------------------- probing the tracer label
TRACER_DEFAULTS = {"k": 64, "anchor": "step_mean", "hidden": 64, "wd": 0.01, "dropout": 0.3, "seeds": 3, "n_perm": 200, "modernbert": True}


def _tracer_rows(cfg: dict, run: Run, model: str) -> pd.DataFrame:
    """Eligible perturbed steps whose stored output type-checks (a failed output is not a formalization), with the
    iteration-2 split."""
    from leansteer.analysis.sweep import global_split
    lab = pd.read_parquet(run.root / "tracer" / f"labels_bench_{model}.parquet")
    lab = lab[~lab.verdict.isin(["TC_Fail", "AF_Fail"])].reset_index(drop=True)
    df = load_af(models=[model])
    lab["split"] = lab.problem_id.map(global_split(df, cfg))
    lab["text"] = lab.uid.map(df.drop_duplicates("uid").set_index("uid").informal)
    return lab


def _load_heads(run: Run, model: str, anchor: str, uids) -> np.ndarray:
    """[n, layers, heads, head_dim] float32 for the given step variants."""
    from leansteer.analysis.sweep import _acts
    X, row_of, index = _acts(run.root, model, anchor, "acts_heads")
    idx = np.array([row_of[u] for u in uids]); o = np.argsort(idx)
    Z = np.asarray(X[idx[o]]).astype(np.float32)[np.argsort(o)]
    return Z.reshape(len(uids), Z.shape[1], -1, int(index["head_dim"]))


def _fit_predict(Ztr, ytr, Zte, tc: dict, sc: dict, seed: int, epochs: Optional[int], Zval=None, yval=None):
    """Rank heads on the training rows (class-mean direction on 80 %, AUROC on 20 %), take the top k, fit the MLP.
    Returns (scores for Zte, best epoch, validation AUROC or None)."""
    from sklearn.metrics import roc_auc_score
    from leansteer.analysis.probes import _Std
    from leansteer.analysis.sweep import fit_mlp
    rng = np.random.default_rng(seed + 7)
    inner = rng.random(len(ytr)) < 0.2
    if ytr[inner].min() == ytr[inner].max() or ytr[~inner].min() == ytr[~inner].max():
        inner = np.arange(len(ytr)) % 5 == 0
    dm = Ztr[~inner][ytr[~inner] == 1].mean(0) - Ztr[~inner][ytr[~inner] == 0].mean(0)        # [L, H, d]
    proj = np.einsum("nlhd,lhd->nlh", Ztr[inner], dm)
    yi = ytr[inner]; pos, neg = proj[yi == 1], proj[yi == 0]
    # AUROC per head by rank statistic
    order = np.argsort(np.argsort(np.concatenate([pos, neg]), axis=0), axis=0)[: len(pos)]
    auc = (order.sum(0) - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))
    top = np.dstack(np.unravel_index(np.argsort(-auc, axis=None)[: int(tc["k"])], auc.shape))[0]
    feat = lambda Z: np.concatenate([Z[:, l, h] for l, h in top], axis=1)
    Ftr = feat(Ztr); std = _Std(Ftr); Ftr = std(Ftr).astype(np.float32)
    if epochs is None:
        best, ep, pred = fit_mlp(Ftr, ytr, std(feat(Zval)).astype(np.float32), yval, int(tc["hidden"]), float(tc["wd"]), float(tc["dropout"]), sc, seed)
        return pred(std(feat(Zte)).astype(np.float32)), ep, best
    _, _, pred = fit_mlp(Ftr, ytr, None, None, int(tc["hidden"]), float(tc["wd"]), float(tc["dropout"]), sc, seed, fixed_epochs=int(epochs))
    return pred(std(feat(Zte)).astype(np.float32)), int(epochs), None


def run_tracer_probe(cfg: dict, phase: str = "val") -> dict:
    """``phase = val``: fit on the fit problems, early-stop and report on validation (nothing from test is read).
    ``phase = test``: refit on fit + validation for the epochs validation chose, score test once, with every control:
    ModernBERT and TF-IDF on the same text, the same probe on each *other* autoformalizer's activations, the
    falsity probe and the judges as predictors, and a shuffled-label null."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from leansteer.analysis.sweep import scfg
    run = Run(cfg); sc = scfg(cfg); tc = {**TRACER_DEFAULTS, **{k: v for k, v in (cfg.get("tracer") or {}).items() if k != "phase"}}
    seed = int(cfg["analysis"]["seed"]); d = run.root / "tracer"
    models = list(cfg["models"]); rng = np.random.default_rng(seed)
    prev = json.loads((d / "probe_val.json").read_text()) if (d / "probe_val.json").exists() else {}
    out = {"phase": phase, "config": tc, "models": {}}
    import torch
    for model in models:
        lab = _tracer_rows(cfg, run, model)
        tr = lab[lab.split.isin(["fit"] if phase == "val" else ["fit", "val"])]; ev = lab[lab.split == ("val" if phase == "val" else "test")]
        ytr, yev = tr.lost.to_numpy().astype(int), ev.lost.to_numpy().astype(int)
        res = {"n_train": int(len(tr)), "lost_train": int(ytr.sum()), "n_eval": int(len(ev)), "lost_eval": int(yev.sum())}
        Ztr, Zev = _load_heads(run, model, tc["anchor"], tr.uid), _load_heads(run, model, tc["anchor"], ev.uid)
        if phase == "val":
            s, ep, best = _fit_predict(Ztr, ytr, Zev, tc, sc, seed, None, Zev, yev)
            res.update({"auc": float(roc_auc_score(yev, s)), "epochs": int(ep)})
            out["models"][model] = res
            log.info("[tracer/%s] validation AUROC %.3f (epochs %d; train %d, %d lost; val %d, %d lost)", model, res["auc"], ep, len(tr), ytr.sum(), len(ev), yev.sum())
            continue
        ep = int(prev["models"][model]["epochs"])
        S = {}
        runs = [_fit_predict(Ztr, ytr, Zev, tc, sc, seed + k, ep)[0] for k in range(int(tc["seeds"]))]
        S["probe"] = runs[0]; res["probe_seed_aucs"] = [float(roc_auc_score(yev, r)) for r in runs]
        # the same probe read from the other autoformalizers' activations (same step variants, this model's labels)
        for other in models:
            if other != model:
                S[f"other:{other}"] = _fit_predict(_load_heads(run, other, tc["anchor"], tr.uid), ytr, _load_heads(run, other, tc["anchor"], ev.uid), tc, sc, seed, ep)[0]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(tr.text)
        S["tfidf"] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(vec.transform(tr.text), ytr).decision_function(vec.transform(ev.text))
        if tc["modernbert"] and torch.cuda.is_available():
            from leansteer.analysis.modernbert import train_eval
            from leansteer.analysis.sweep import global_split
            mb = {**cfg["modernbert"], "truncation_side": "left", "max_length": 512, "epochs": 5}
            fit = lab[lab.split == "fit"]; va = lab[lab.split == "val"]
            r = train_eval(fit.text.tolist(), fit.lost.astype(int).tolist(), va.text.tolist(), va.lost.astype(int).tolist(), ev.text.tolist(), yev.tolist(), mb, cfg["device"], seed)
            S["modernbert"] = r["test_scores"]; res["modernbert_val"] = r["best_val_auc"]
        sw = run.root / "sweep" / f"scores_{model}.npz"
        if sw.exists():
            z = np.load(sw, allow_pickle=True); pos = pd.Series(np.arange(len(z["uids"])), index=z["uids"]).reindex(ev.uid).to_numpy()
            S["falsity_probe"] = -z["perturbed_detect"][pos]; S["sycophancy_probe"] = -z["sycophancy"][pos]
        for tag in ("qwen7b", "llama8b"):
            p = run.root / "judge" / f"bench_test.{tag}.jsonl"
            if p.exists():
                rows = {json.loads(l)["uid"]: json.loads(l)["direct"] for l in p.read_text().splitlines() if l.strip()}
                S[f"judge:{tag}"] = np.array([rows[u] for u in ev.uid])
        g = ev.problem_id.to_numpy(); probs = np.unique(g); rows_of = {q: np.flatnonzero(g == q) for q in probs}
        boots = [np.concatenate([rows_of[q] for q in rng.choice(probs, len(probs), replace=True)]) for _ in range(1000)]
        boots = [b for b in boots if 0 < yev[b].sum() < len(b)]
        res["scores"] = {}
        ref = np.array([roc_auc_score(yev[b], S["probe"][b]) for b in boots])
        for name, s in S.items():
            a = float(roc_auc_score(yev, s)); bb = np.array([roc_auc_score(yev[b], s[b]) for b in boots])
            res["scores"][name] = {"auc": a, "ci": [float(np.quantile(bb, 0.025)), float(np.quantile(bb, 0.975))],
                                   "probe_minus": float(res["probe_seed_aucs"][0] - a), "probe_minus_ci": [float(np.quantile(ref - bb, 0.025)), float(np.quantile(ref - bb, 0.975))]}
        # shuffled-label null: head ranking and fit redone on permuted training labels
        null = []
        for i in range(int(tc["n_perm"])):
            yp = np.random.default_rng(seed + 1000 + i).permutation(ytr)
            null.append(float(roc_auc_score(yev, _fit_predict(Ztr, yp, Zev, tc, sc, seed, ep)[0])))
        res["null"] = {"mean": float(np.mean(null)), "q95": float(np.quantile(null, 0.95)), "max": float(np.max(null)), "p": float((np.sum(np.array(null) >= res["probe_seed_aucs"][0]) + 1) / (len(null) + 1))}
        # secondary: the fresh held-out formalizations (same test problems), labels from our own generations
        hp = d / f"labels_holdout_{model}.parquet"
        if hp.exists():
            ho = pd.read_parquet(hp); ho = ho[~ho.verdict.isin(["TC_Fail", "AF_Fail"])]
            if ho.lost.sum() >= 10:
                sh = _fit_predict(Ztr, ytr, _load_heads(run, model, tc["anchor"], ho.uid), tc, sc, seed, ep)[0]
                res["holdout"] = {"n": int(len(ho)), "lost": int(ho.lost.sum()), "auc": float(roc_auc_score(ho.lost.astype(int), sh))}
        np.savez(d / f"probe_scores_{model}.npz", uids=ev.uid.to_numpy(), lost=yev, **{k.replace(":", "_"): v for k, v in S.items()})
        out["models"][model] = res
        log.info("[tracer/%s] test AUROC %.3f %s | null q95 %.3f p %.3f | %s", model, res["scores"]["probe"]["auc"], res["scores"]["probe"]["ci"], res["null"]["q95"], res["null"]["p"],
                 {k: round(v["auc"], 3) for k, v in res["scores"].items() if k != "probe"})
    write_json(d / f"probe_{phase}.json", out)
    return {m: ({"auc": r["auc"], "epochs": r["epochs"]} if phase == "val" else {k: round(v["auc"], 3) for k, v in r["scores"].items()}) for m, r in out["models"].items()}
