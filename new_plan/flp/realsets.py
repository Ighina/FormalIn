"""Evaluation sets with real, human-audited errors (revision plan, section 2.1).

Ground False / ProofNet-Verified (An, Min, Si, Bastani 2026; github.com/marcusm117/ProofNet-Verified, Apache-2.0):
for each of 367 ProofNet problems, three (informal, Lean) pairs:
  proofnet   the original ProofNet formalization (Lean 4.28 port), labelled by the audit
  proofnet#  the ProofNet# formalization, labelled by the audit
  verified   the corrected formalization: faithful (human and agent reviewed, with a formal proof)
Audit labels: faithfulness (faithful / stronger / weaker / incomparable / nl_ambiguous / nl_wrong), provability
(true / false / independent), error type (eight root causes).  Pairs whose informal statement the audit marks
ambiguous or wrong are kept with label None (excluded from scoring).  Identical (informal, Lean) pairs within a
problem are kept once, with all variant names recorded.

The downloaded repository is read as data only; nothing in it is executed.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

GF = Path("/scratch/users/iacopog/leansteer/external/ground_false/repo")
OUT = Path("/scratch/users/iacopog/leansteer/new_plan/evalsets")


def _norm(s: str) -> str:
    return " ".join(re.sub(r":=\s*(by)?\s*(sorry)?\s*$", "", s.strip()).split())


def load_ground_false() -> List[dict]:
    ver = {int(r["index"]): r for r in map(json.loads, (GF / "data" / "proofnet-verified-latest.jsonl").read_text().splitlines())}
    orig = {int(r["index"]): r for r in map(json.loads, (GF / "data" / "proofnet" / "proofnet-4.28.jsonl").read_text().splitlines())}
    sharp = {r["id"].replace("|", "_"): r for r in map(json.loads, (GF / "data" / "proofnet#" / "proofnet#.jsonl").read_text().splitlines())}
    lab = {b: {r["stem"]: r for r in map(json.loads, (GF / "error_taxonomy" / b / "results.jsonl").read_text().splitlines())} for b in ("proofnet", "proofnet#")}
    rows = []
    for i in sorted(ver):
        v, o = ver[i], orig[i]; stem = f"proofnet-{i}"
        cands = [("verified", v["informal_stmt"], v["formal_stmt"], v["header"], {"q2_faithfulness": "faithful", "q3_provability": "true", "q4_error_type": "none", "q1_informal_status": "true_and_unambiguous"}),
                 ("proofnet", o["informal_stmt"], o["formal_stmt"], o["header"], lab["proofnet"].get(stem))]
        s = sharp.get(v["name"]) or sharp.get(v["name"].split("_", 1)[0] + "_" + v["name"].split("_", 1)[1])
        if s is not None:
            cands.append(("proofnet#", s["nl_statement"], s["lean4_formalization"], s["lean4_src_header"], lab["proofnet#"].get(stem)))
        seen: Dict[tuple, dict] = {}
        for variant, nl, lean, header, L in cands:
            if L is None:
                continue
            key = (" ".join(nl.split()), _norm(lean))
            if key in seen:
                seen[key]["variants"].append(variant); continue
            f = L["q2_faithfulness"]
            label = 1 if f == "faithful" else 0 if f in ("stronger", "weaker", "incomparable") else None
            r = {"example_id": f"gf::{i}", "pair_id": f"gf::{i}::{variant}", "dataset": "ProofNet-Verified", "name": v["name"], "textbook": v.get("textbook"),
                 "variants": [variant], "natural_language": nl.strip(), "lean": lean.strip() if "sorry" in lean else lean.rstrip() + " by\n  sorry",
                 "header": header, "label": label, "relation": f, "provability": L.get("q3_provability"), "error_type": L.get("q4_error_type"),
                 "informal_status": L.get("q1_informal_status")}
            seen[key] = r
        rows += list(seen.values())
    return rows


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_ground_false()
    (OUT / "ground_false.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    st = {"pairs": len(rows), "problems": len({r["example_id"] for r in rows}),
          "label": dict(Counter(str(r["label"]) for r in rows)), "relation": dict(Counter(r["relation"] for r in rows)),
          "error_type": dict(Counter(r["error_type"] for r in rows if r["label"] == 0)),
          "provability_of_unfaithful": dict(Counter(r["provability"] for r in rows if r["label"] == 0)),
          "by_variant": {v: dict(Counter(str(r["label"]) for r in rows if v in r["variants"])) for v in ("verified", "proofnet", "proofnet#")}}
    (OUT / "ground_false_stats.json").write_text(json.dumps(st, indent=1))
    return st


def overlap_with_training(cfg: dict) -> dict:
    """Near-duplicates between the evaluation problems and the training base (char 3-5-gram TF-IDF cosine)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np
    from flp.build import rj, root
    ev = [json.loads(l) for l in (OUT / "ground_false.jsonl").read_text().splitlines()]
    tr = [r for r in rj(root(cfg) / "originals.jsonl")]
    res = {}
    for field_e, field_t in (("natural_language", "natural_language"), ("lean", "lean_statement")):
        strip = (lambda s: s) if field_e == "natural_language" else (lambda s: " ".join(s.split(":", 1)[-1].split()))
        a = [strip(r[field_e]) for r in ev]; b = [strip(r[field_t]) for r in tr]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit(a + b)
        A, B = vec.transform(a), vec.transform(b)
        best = (A @ B.T).max(axis=1).toarray().ravel()
        res[field_e] = {"max_cos_ge_0.9": int((best >= 0.9).sum()), "ge_0.8": int((best >= 0.8).sum()), "pairs": len(a),
                        "flagged_examples": sorted({ev[i]["example_id"] for i in np.flatnonzero(best >= 0.8)})}
    (OUT / "ground_false_overlap.json").write_text(json.dumps(res, indent=1))
    return {k: {kk: vv for kk, vv in v.items() if kk != "flagged_examples"} for k, v in res.items()}
