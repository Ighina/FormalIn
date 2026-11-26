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
