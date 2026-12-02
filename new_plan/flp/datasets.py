"""miniF2F and Lean-Workbook behind one schema, deterministic pilot sampling, and the problem-level split."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

SCHEMA = ["example_id", "dataset", "dataset_version", "natural_language", "lean_statement", "lean_environment", "topic", "source_split", "source_proofs", "meta"]


def _sorry(stmt: str) -> str:
    s = re.sub(r":=\s*(by)?\s*(sorry)?\s*$", "", stmt.strip()).rstrip()
    return s + " := by sorry"


def load_minif2f(root: str, version: str) -> List[dict]:
    out = []
    for l in (Path(root) / "minif2f.jsonl").read_text().splitlines():
        r = json.loads(l)
        nl = re.sub(r"^/--\s*|\s*-/\s*$", "", r["informal_prefix"].strip()).strip()
        m = re.match(r"(mathd_[a-z]+|amc12[ab]?|aime|imo|induction|algebra|numbertheory)", r["name"])
        out.append({"example_id": f"minif2f::{r['name']}", "dataset": "miniF2F", "dataset_version": version, "natural_language": nl,
                    "lean_statement": _sorry(r["formal_statement"]), "lean_environment": r["header"], "topic": re.sub(r"^amc12[ab]$", "amc12", m.group(1)) if m else "other",
                    "source_split": r["split"], "source_proofs": [], "meta": {"name": r["name"]}})
    return out


def load_lean_workbook(root: str, version: str, split: str = "lean_workbook") -> List[dict]:
    out = []
    for i, r in enumerate(json.loads((Path(root) / "lean_workbook.json").read_text())):
        if r["split"] != split:
            continue
        m = re.search(r"theorem\s+(\S+)", r["formal_statement"])
        tags = r["tags"] if isinstance(r["tags"], list) else (ast.literal_eval(r["tags"]) if isinstance(r["tags"], str) and r["tags"].startswith("[") else [])
        proofs = r["proof"] if isinstance(r["proof"], list) else (ast.literal_eval(r["proof"]) if isinstance(r["proof"], str) and r["proof"].startswith("[") else [])
        out.append({"example_id": f"leanworkbook::{m.group(1) if m else i}", "dataset": "Lean-Workbook", "dataset_version": version,
                    "natural_language": r["natural_language_statement"].strip(), "lean_statement": _sorry(r["formal_statement"]),
                    "lean_environment": None, "topic": (tags[0] if tags else "untagged"), "source_split": r["split"], "source_proofs": list(proofs),
                    "meta": {"tags": tags, "answer": r.get("answer")}})
    return out


def port(statement: str):
    """Notation that changed between the datasets' Mathlib and ours, rewritten token by token and recorded - the
    source text is kept next to it.  ``∑ x in s, f`` became ``∑ x ∈ s, f`` (same for ∏); the meaning is unchanged."""
    from flp.lean_syntax import depths, render, tokenize
    toks, tail = tokenize(statement); dep = depths(toks); done = []
    for i, t in enumerate(toks):
        if t.text in ("∑", "∏"):
            for k in range(i + 1, len(toks)):
                if dep[k] < dep[i] or (dep[k] == dep[i] and toks[k].text == ","):
                    break
                if dep[k] == dep[i] and toks[k].text == "in":
                    toks[k] = toks[k].copy("∈"); done.append("bigop_in_to_mem"); break
    return render(toks, tail), sorted(set(done))


def _h(seed: int, key: str) -> int:
    return int(hashlib.sha1(f"{seed}|{key}".encode()).hexdigest()[:12], 16)


def sample(rows: List[dict], n: int, seed: int) -> List[dict]:
    """``n`` rows, round-robin over topics so that small topics are represented; order within a topic is a hash of
    (seed, example_id), so the sample does not depend on file order."""
    by: Dict[str, List[dict]] = {}
    for r in sorted(rows, key=lambda r: _h(seed, r["example_id"])):
        by.setdefault(r["topic"], []).append(r)
    out, topics = [], sorted(by)
    while len(out) < n and any(by.values()):
        for t in topics:
            if by[t] and len(out) < n:
                out.append(by[t].pop(0))
    return out


def split(rows: List[dict], seed: int, fracs=(0.70, 0.15, 0.15)) -> Dict[str, str]:
    """example_id -> train | validation | test, stratified by (dataset, topic).  Decided on the originals alone,
    before any perturbation exists; every variant inherits its original's split."""
    out: Dict[str, str] = {}
    strata: Dict[tuple, List[str]] = {}
    for r in rows:
        strata.setdefault((r["dataset"], r["topic"]), []).append(r["example_id"])
    carry = np.zeros(3)
    for key in sorted(strata):
        ids = sorted(strata[key], key=lambda e: _h(seed, e))
        want = np.array(fracs) * len(ids) + carry
        n = np.floor(want + 1e-9).astype(int)
        for j in np.argsort(-(want - n), kind="stable")[: len(ids) - n.sum()]:      # largest remainders first
            n[j] += 1
        carry = want - n
        for e, s in zip(ids, ["train"] * n[0] + ["validation"] * n[1] + ["test"] * n[2]):
            out[e] = s
    return out
