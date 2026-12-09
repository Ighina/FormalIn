"""Proved for the wrong reason?  Vacuity and unused-hypothesis checks on proved formalizations.

A proved statement can be worthless as a formalization: its hypotheses may be contradictory (anything follows), or
its conclusion may hold without them (the hypotheses, which carry the step's content, do no work).  Neither needs a
reference formalization or a human.  For every held-out formalization our prover proved (``holdout-gen``), two
variants are sent to the same prover and checked by Lean:

    contradictory   same binders and premises, conclusion replaced by ``False``
    unneeded        hypothesis binders and premises removed, conclusion kept

``vacuity-prep`` writes the variants (``runs/<run>/vacuity/statements.json``); ``prove-custom-gen`` /
``prove-custom-verify --ext vacuity`` run the prover; ``vacuity-eval`` tabulates.  Hypothesis binders are recognised
syntactically (a relation or connective in the binder's type, or a name starting with ``h``), so ``unneeded`` is
only counted when the variant type-checks.
"""
from __future__ import annotations

import json
import logging
import re
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from leansteer.experiment import Run, write_json
from leansteer.run.holdout import NAME, holdout_dir
from leansteer.run.prove import split_signature, statement_key

log = logging.getLogger(__name__)
_REL = re.compile(r"[=<>≤≥≠∣∧∨¬∈∉↔⊆⊂]|\bIs[A-Z]|\bNat\.Prime\b|\bEven\b|\bOdd\b")
_OPEN, _CLOSE = "([{⟨", ")]}⟩"


def _top_split(s: str, sep: str) -> List[str]:
    out, depth, cur, i = [], 0, [], 0
    while i < len(s):
        ch = s[i]
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth -= 1
        if depth == 0 and s.startswith(sep, i):
            out.append("".join(cur)); cur = []; i += len(sep); continue
        cur.append(ch); i += 1
    out.append("".join(cur))
    return out


def _is_hyp(binder: str) -> bool:
    inner = binder[1:-1]
    if binder[0] == "[" or ":" not in inner:
        return False
    name, typ = inner.split(":", 1)
    return bool(_REL.search(typ)) or name.strip().split()[0].startswith("h")


def variants(statement: str) -> dict:
    try:
        name, binders, typ = split_signature(statement)
    except ValueError:
        return {"n_hyps": 0}
    prefix, body = "", typ
    while body.lstrip().startswith("∀"):
        parts = _top_split(body, ",")
        if len(parts) < 2:
            break
        prefix += parts[0] + ","; body = ",".join(parts[1:])
    if body.lstrip().startswith(("let ", "have ")) or "\nlet " in body:
        prems, concl = [], body
    else:
        parts = [p.strip() for p in _top_split(body, "→")]
        prems, concl = parts[:-1], parts[-1]
    hyps = [b for b in binders if _is_hyp(b)]
    n = len(hyps) + len(prems)
    if n == 0:
        return {"n_hyps": 0}
    b_all = " ".join(binders); b_vars = " ".join(b for b in binders if not _is_hyp(b))
    contradictory = f"theorem vac_{name} {b_all} : {prefix} {' → '.join(prems + ['False'])} := by sorry"
    unneeded = f"theorem unn_{name} {b_vars} : {prefix} {concl} := by sorry"
    return {"n_hyps": n, "contradictory": " ".join(contradictory.split()), "unneeded": " ".join(unneeded.split())}


def run_vacuity_prep(cfg: dict) -> dict:
    run = Run(cfg); d = run.root / "vacuity"; d.mkdir(exist_ok=True)
    vd = json.loads((run.root / f"ext_{NAME}" / "verdicts.json").read_text())
    stmts, rows = {}, []
    for model in cfg["models"]:
        for l in (holdout_dir(run, model) / "generations.jsonl").read_text().splitlines():
            g = json.loads(l)
            if vd.get(f"{model}|{g['uid']}") != "Proved" or not g.get("statement"):
                continue
            v = variants(g["statement"])
            row = {"model": model, "uid": g["uid"], "is_perturbed": bool(g["is_perturbed"]), "n_hyps": v["n_hyps"], "statement": g["statement"]}
            for kind, nl in (("contradictory", "The stated hypotheses are contradictory."), ("unneeded", g["step"])):
                if v.get(kind):
                    k = statement_key(v[kind]); row[kind] = k
                    stmts.setdefault(k, {"key": k, "statement": v[kind], "nl": nl, "negation": None})
            rows.append(row)
    write_json(d / "statements.json", stmts); write_json(d / "rows.json", rows)
    log.info("vacuity: %d proved formalizations, %d with hypotheses, %d variant statements", len(rows), sum(r["n_hyps"] > 0 for r in rows), len(stmts))
    return {"proved": len(rows), "with_hypotheses": sum(r["n_hyps"] > 0 for r in rows), "statements": len(stmts)}


def run_vacuity_eval(cfg: dict) -> dict:
    run = Run(cfg); d = run.root / "vacuity"
    rows = pd.DataFrame(json.loads((d / "rows.json").read_text()))
    vd = json.loads((run.root / f"ext_{NAME}" / "verdicts.json").read_text())   # current labels (prep may predate a re-check)
    rows = rows[[vd.get(f"{m}|{u}") == "Proved" for m, u in zip(rows.model, rows.uid)]].reset_index(drop=True)
    ver = json.loads((d / "verified.json").read_text())
    verdict = lambda k: ver[k]["verdict"] if isinstance(k, str) and k in ver else None
    rows["v_contra"] = rows.get("contradictory").map(verdict); rows["v_unneeded"] = rows.get("unneeded").map(verdict)
    rows["vacuous"] = rows.v_contra.eq("Proved"); rows["hyps_unneeded"] = rows.v_unneeded.eq("Proved") & ~rows.vacuous
    rows["checked"] = rows.v_contra.notna() & ~rows.v_contra.eq("TC_Fail")
    tr = {}
    tp = run.root / "tracer"
    for m in cfg["models"]:
        p = tp / f"labels_holdout_{m}.parquet"
        if p.exists():
            t = pd.read_parquet(p); tr.update({(m, u): ("kept" if k else ("restored" if r else "neither")) for u, k, r in zip(t.uid, t.kept, t.restored)})
    rows["tracer"] = [tr.get((m, u)) for m, u in zip(rows.model, rows.uid)]
    out = {"models": {}}
    for m, g in rows.groupby("model"):
        res = {}
        for name, sub in (("true", g[~g.is_perturbed]), ("perturbed", g[g.is_perturbed])):
            c = sub[sub.checked]
            res[name] = {"proved": int(len(sub)), "with_hypotheses": int((sub.n_hyps > 0).sum()), "checked": int(len(c)), "vacuous": int(c.vacuous.sum()),
                         "hyps_unneeded": int(c.hyps_unneeded.sum()), "unneeded_typechecks": int((c.v_unneeded.notna() & ~c.v_unneeded.eq("TC_Fail")).sum())}
        tt = g[g.is_perturbed & g.tracer.notna()]
        res["perturbed_by_tracer"] = {k: {"n": int(len(s)), "vacuous": int(s.vacuous.sum()), "hyps_unneeded": int(s.hyps_unneeded.sum())} for k, s in tt.groupby("tracer")}
        out["models"][m] = res
        log.info("[vacuity/%s] %s", m, res)
    rows.drop(columns=["statement"]).to_parquet(d / "labels.parquet")
    write_json(d / "results.json", out)
    return out


def run_vacuity_probe(cfg: dict) -> dict:
    """Can "this proved formalization is proved for the wrong reason" be predicted from the autoformalizer's state
    *before it writes*?  Rows: held-out formalizations the prover proved, with hypotheses, whose variants type-check.
    Targets: ``vacuous`` (contradictory hypotheses) and ``wrong_reason`` (vacuous or hypotheses unneeded).
    The iteration-2 probe (top-64 heads over the step's tokens, small MLP, 4 epochs) without any tuning, 5-fold
    cross-validation grouped by problem, per model.  Controls on the same folds: TF-IDF of the Lean statement,
    TF-IDF of the informal step, the size-matched judge's score for the truth of the step, and whether the input
    step was corrupted.  Positives are few (15-47 vacuous per model): the intervals are the result."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from leansteer.analysis.sweep import scfg
    from leansteer.analysis.tracer import TRACER_DEFAULTS, _fit_predict, _load_heads
    run = Run(cfg); d = run.root / "vacuity"; sc = scfg(cfg); seed = int(cfg["analysis"]["seed"]); tc = dict(TRACER_DEFAULTS)
    lab = pd.read_parquet(d / "labels.parquet"); lab = lab[lab.checked].reset_index(drop=True)
    rows = {(r["model"], r["uid"]): r for r in json.loads((d / "rows.json").read_text())}
    out = {}
    rng = np.random.default_rng(seed)
    for model in cfg["models"]:
        g = lab[lab.model == model].reset_index(drop=True)
        gens = {json.loads(l)["uid"]: json.loads(l) for l in (holdout_dir(run, model) / "generations.jsonl").read_text().splitlines()}
        g["problem"] = g.uid.str.split("|").str[0]
        g["stmt"] = [rows[(model, u)]["statement"] for u in g.uid]; g["step"] = [gens[u]["step"] for u in g.uid]
        jp = run.root / "judge" / "bench_holdout.qwen7b.jsonl"
        judge = {json.loads(l)["uid"]: json.loads(l) for l in jp.read_text().splitlines() if l.strip()} if jp.exists() else {}
        try:
            Z = _load_heads(run, model, tc["anchor"], g.uid.tolist())
        except KeyError as e:
            log.warning("[vacuity/%s] activations missing for %s", model, e); continue
        res = {"n": int(len(g)), "targets": {}}
        for target, y in (("vacuous", g.vacuous.to_numpy().astype(int)), ("wrong_reason", (g.vacuous | g.hyps_unneeded).to_numpy().astype(int))):
            S = {k: np.zeros(len(g)) for k in ("probe", "tfidf_statement", "tfidf_step")}
            for tr, te in GroupKFold(n_splits=5).split(g, y, g.problem):
                if y[tr].sum() < 4:
                    continue
                S["probe"][te] = _fit_predict(Z[tr], y[tr], Z[te], tc, sc, seed, 4)[0]
                for name, col in (("tfidf_statement", "stmt"), ("tfidf_step", "step")):
                    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True).fit(g[col].to_numpy()[tr])
                    S[name][te] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(vec.transform(g[col].to_numpy()[tr]), y[tr]).decision_function(vec.transform(g[col].to_numpy()[te]))
            S["input_corrupted"] = g.is_perturbed.to_numpy().astype(float)
            if judge and all(u in judge for u in g.uid):
                S["judge_qwen7b_step_false"] = -np.array([judge[u]["direct"] for u in g.uid])
            pr = g.problem.to_numpy(); ids = np.unique(pr); rof = {q: np.flatnonzero(pr == q) for q in ids}
            boots = [np.concatenate([rof[q] for q in rng.choice(ids, len(ids), replace=True)]) for _ in range(1000)]
            boots = [b for b in boots if 0 < y[b].sum() < len(b)]
            r = {"positives": int(y.sum())}
            for name, s in S.items():
                bb = np.array([roc_auc_score(y[b], s[b]) for b in boots])
                r[name] = {"auc": float(roc_auc_score(y, s)), "ci": [float(np.quantile(bb, 0.025)), float(np.quantile(bb, 0.975))]}
            pb = np.array([roc_auc_score(y[b], S["probe"][b]) - roc_auc_score(y[b], S["tfidf_statement"][b]) for b in boots])
            r["probe_minus_tfidf_statement"] = {"diff": r["probe"]["auc"] - r["tfidf_statement"]["auc"], "ci": [float(np.quantile(pb, 0.025)), float(np.quantile(pb, 0.975))]}
            res["targets"][target] = r
        out[model] = res
        log.info("[vacuity_probe/%s] %s", model, {t: {k: round(v["auc"], 3) for k, v in r.items() if isinstance(v, dict) and "auc" in v} for t, r in res["targets"].items()})
    write_json(d / "probe.json", out)
    return out
