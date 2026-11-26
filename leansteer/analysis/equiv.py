"""Deterministic Lean-to-Lean equivalence of two theorem statements (no language model, no neural prover).

Two statements are equivalent when each can be derived from the other.  How either would be *proved* is irrelevant:
both are admitted with ``sorry`` and Lean is only asked to close one statement's goal using the other as a lemma,
with a fixed ladder of tactics.  For reference R and prediction P (same header, i.e. the same ``open`` namespaces):

    theorem ref  <R's signature> := sorry
    theorem pred <P's signature> := sorry
    theorem fwd  <R's signature> := by <tactic using pred>      -- P implies R
    theorem bwd  <P's signature> := by <tactic using ref>       -- R implies P

Ladder (the level reported is the weakest one at which *both* directions compile):

    1 same goal      intros; apply L <;> assumption
                     (after introducing the binders the goals coincide up to definitional unfolding, renaming and
                     reordering of hypotheses)
    2 normal forms   the same, with leftover side goals closed by simp_all / norm_num / omega / linarith, or
                     ``simpa using L`` / ``convert L using 2 <;> simp_all``
    3 search         aesop or tauto with L as a hypothesis (no library search: it would find the statement's own axiom)

The two statements are declared as axioms and Lean is asked which axioms each derived theorem depends on, so a pass
is positive evidence (the theorem is in the environment and its proof contains no ``sorry``), not the absence of an
error message.  Because any two provable statements are logically equivalent, a pass only means something when the
tactic could not have closed the goal on its own: each direction is re-run with the other statement replaced by
``True`` and a pair is ``informative`` only when those controls fail.

This is the BEq idea (Liu et al. 2024; BEq+ in Poiroux et al. 2024).  It is sound - a pass is a Lean-checked proof
of equivalence - and incomplete: a failure does not show the statements differ.  ``equiv-validate`` measures it
against the human labels of ProofNetVerif.
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from leansteer.analysis import lean as leancheck
from leansteer.experiment import Run, write_json

log = logging.getLogger(__name__)
_NAME = re.compile(r"\btheorem\s+\S+")
TACTICS = {
    1: "intros; apply {L} <;> assumption",
    2: "first | (intros; apply {L} <;> first | assumption | simp_all | norm_num at * | omega | linarith) | (simpa using @{L}) | (intros; convert {L} using 2 <;> simp_all)",
    3: "first | (have hL := @{L}; aesop) | (have hL := @{L}; tauto)",
}


def signature(text: str) -> Tuple[Optional[str], str]:
    """(``theorem NAME binders : type`` without the proof, whatever precedes it - auxiliary definitions)."""
    if not isinstance(text, str):
        return None, ""
    m = re.search(r"^\s*theorem\b", text, flags=re.M) or re.search(r"\btheorem\b", text)
    if not m:
        return None, ""
    s = re.sub(r":=\s*(?:by\s*)?(?:sorry)?\s*$", "", text[m.start():].strip())
    return (s.strip() or None), text[:m.start()].strip()


def _decl(sig: str, name: str, proof: Optional[str]) -> str:
    """``proof`` None: the statement as an axiom (so that a derived theorem's axiom list shows whether it was
    really proved from it)."""
    body = _NAME.sub(f"theorem {name}", sig, count=1)
    return ("axiom" + body.lstrip()[len("theorem"):]) if proof is None else body + " := " + proof


_AX = re.compile(r"'([A-Za-z_0-9]+)' (depends on axioms: \[([^\]]*)\]|does not depend on any axioms)")
CHUNK = 6


def _run(src: str, project_dir: str, timeout: int) -> Optional[Dict[str, List[str]]]:
    """Compile; return {declaration: axioms it depends on} for every declaration Lean accepted into the environment.
    Evidence is positive: a declaration absent from the map was not checked (error in its statement, or Lean stopped
    early), and one whose list contains ``sorryAx`` has a failed proof."""
    import os, subprocess, tempfile
    from pathlib import Path
    from leansteer import config
    tmpdir = config.SCRATCH_ROOT / "tmp"; tmpdir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, dir=str(tmpdir)) as f:
        f.write(src); path = f.name
    try:
        r = subprocess.run([leancheck.lean_binary(project_dir), "-DmaxErrors=100000", path], cwd=str(tmpdir), env={**os.environ, "LEAN_PATH": leancheck.lean_path(project_dir)},
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    finally:
        Path(path).unlink(missing_ok=True)
    text = r.stdout + r.stderr
    ax = {m.group(1): [a.strip() for a in (m.group(3) or "").replace("\n", " ").split(",") if a.strip()] for m in _AX.finditer(text)}
    # Lean can recover from an error and still add the declaration without ``sorry`` (seen with a universe-inference
    # failure), so an error anywhere inside a declaration also disqualifies it
    bad = {int(m.group(1)) for m in re.finditer(r"^[^\n:]*:(\d+):\d+: error", text, flags=re.M)}
    for name, (lo, hi) in _ranges(src).items():
        if name in ax and any(lo <= l <= hi for l in bad):
            ax[name] = ax[name] + ["sorryAx"]
    return ax


def _ranges(src: str) -> Dict[str, Tuple[int, int]]:
    """Line range of every ``theorem``/``axiom`` in a generated file (each ends at its ``#print axioms`` line)."""
    out, cur, start = {}, None, 0
    for i, line in enumerate(src.splitlines(), 1):
        m = re.match(r"(?:theorem|axiom)\s+([A-Za-z_0-9]+)", line)
        if m:
            cur, start = m.group(1), i
        m = re.match(r"#print axioms ([A-Za-z_0-9]+)", line)
        if m and m.group(1) == cur:
            out[cur] = (start, i)
    return out


def _split_header(header: str) -> Tuple[str, str]:
    lines = header.strip().splitlines()
    return "\n".join(l for l in lines if l.startswith("import ")), "\n".join(l for l in lines if not l.startswith("import "))


def _sec(scope: str, body: str) -> str:
    """A declaration under its own ``open`` lines (sections scope them), so the two statements can come from
    different headers without their namespaces mixing."""
    return f"section\n{scope}\n{body}\nend"


STD_OPEN = "open BigOperators Real Nat Topology Rat"      # what our autoformalizers were trained to assume


def check_group(args) -> List[dict]:
    """One reference with its predictions, CHUNK predictions per Lean file."""
    header, ref, preds, project_dir, timeout, pred_open = args
    imports, ropen = _split_header(header)
    if "import Aesop" not in imports:
        imports += "\nimport Aesop"
    popen = ropen if pred_open is None else pred_open
    rs, pre = signature(ref)
    out = []
    for c0 in range(0, len(preds), CHUNK):
        sigs = [signature(p)[0] for p in preds[c0:c0 + CHUNK]]
        blank = [{"ref_ok": None, "pred_ok": None, "fwd": None, "bwd": None, "level": None, "informative": None, "ref_inconsistent": None, "pred_inconsistent": None} for _ in sigs]
        if rs is None:
            out += [{**b, "ref_ok": False} for b in blank]; continue
        src = [imports, "set_option maxHeartbeats 200000", "axiom triv_0 : True", _sec(ropen, pre + "\n" + _decl(rs, "ref_0", None)), "#print axioms ref_0",
               "theorem incons_ref : False := by\n  have hL := @ref_0; aesop", "#print axioms incons_ref"]
        for k, ps in enumerate(sigs):
            if ps:
                src += [_sec(popen, _decl(ps, f"pred_{k}", None)), f"#print axioms pred_{k}", f"theorem incons_{k} : False := by\n  have hL := @pred_{k}; aesop", f"#print axioms incons_{k}"]
        for k, ps in enumerate(sigs):
            if not ps:
                continue
            for t, tac in TACTICS.items():
                for tag, sig, lem, scope in (("fwd", rs, f"pred_{k}", ropen), ("bwd", ps, "ref_0", popen), ("cf", rs, "triv_0", ropen), ("cb", ps, "triv_0", popen)):
                    if tag[0] == "c" and t == 1:
                        continue
                    n = f"{tag}_{k}_{t}"; src += [_sec(scope, _decl(sig, n, "by\n  " + tac.format(L=lem))), f"#print axioms {n}"]
        ax = _run("\n\n".join(x for x in src if x) + "\n", project_dir, timeout)
        if ax is None:
            out += blank; continue
        good = lambda n: n in ax and "sorryAx" not in ax[n]
        for k, ps in enumerate(sigs):
            o = blank[k]; o["ref_ok"] = "ref_0" in ax; o["pred_ok"] = bool(ps) and f"pred_{k}" in ax
            if o["ref_ok"] and o["pred_ok"]:
                o["ref_inconsistent"] = good("incons_ref"); o["pred_inconsistent"] = good(f"incons_{k}")
                f = [t for t in TACTICS if good(f"fwd_{k}_{t}")]; b = [t for t in TACTICS if good(f"bwd_{k}_{t}")]
                o["fwd"] = min(f) if f else 0; o["bwd"] = min(b) if b else 0
                o["level"] = max(o["fwd"], o["bwd"]) if (f and b) else 0
                # uninformative: the same tactic closes a goal without the other statement, or a statement is
                # itself contradictory (then everything follows from it)
                o["informative"] = bool(f and b) and not (good(f"cf_{k}_{o['fwd']}") or good(f"cb_{k}_{o['bwd']}") or o["ref_inconsistent"] or o["pred_inconsistent"])
            out.append(o)
    return out


def equivalence(groups: List[Tuple[str, str, List[str]]], project_dir: str, workers: int = 32, timeout: int = 1800, pred_open: Optional[str] = None) -> List[List[dict]]:
    """``groups``: (header, reference statement, [predicted statements]).  Returns, per group, one dict per
    prediction: ref_ok / pred_ok (the statements elaborate), fwd / bwd (weakest ladder level that worked, 0 = none)
    and level (0 = not shown equivalent, 1-3 = equivalent at that level, None = undetermined)."""
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(check_group, [(h, r, p, project_dir, timeout, pred_open) for h, r, p in groups]))


def run_equiv_validate(cfg: dict) -> dict:
    """The check against ProofNetVerif's human labels: precision and recall of 'equivalent' at each ladder level."""
    from leansteer.run.verif import load_verif
    run = Run(cfg); lc = cfg["lean"]
    df = load_verif()
    if cfg.get("limit"):
        keep = df.id.drop_duplicates().head(int(cfg["limit"])); df = df[df.id.isin(keep)]
    groups, index = [], []
    for pid, g in df.groupby("id", sort=False):
        groups.append((g.lean4_src_header.iloc[0], g.lean4_formalization.iloc[0], g.lean4_prediction.tolist())); index.append(g.index.tolist())
    res = equivalence(groups, lc["project_dir"], workers=int((cfg.get("equiv") or {}).get("workers", 32)))
    rows = []
    for idx, rr in zip(index, res):
        for i, r in zip(idx, rr):
            rows.append({"uid": df.uid[i], "id": df.id[i], "split": df.split[i], "correct": bool(df.correct[i]), **r})
    out_df = pd.DataFrame(rows)
    d = run.root / "equiv"; d.mkdir(exist_ok=True)
    out_df.to_parquet(d / "proofnetverif_check.parquet")
    det = out_df[out_df.level.notna()]
    out_df["level_inf"] = np.where(out_df.informative.fillna(False).astype(bool), out_df.level, np.where(out_df.level.notna(), 0, np.nan))
    det = out_df[out_df.level.notna()]
    summ = {"n": int(len(out_df)), "reference_elaborates": float(out_df.ref_ok.fillna(False).astype(bool).mean()), "undetermined": int(out_df.ref_ok.isna().sum()),
            "prediction_elaborates_given_reference": float(out_df[out_df.ref_ok == True].pred_ok.mean()), "n_checked": int(len(det)),
            "human_faithful_among_checked": float(det.correct.mean()) if len(det) else None, "levels": {}}
    for t, col in [(t, c) for c in ("level", "level_inf") for t in TACTICS]:
        hit = det[col].between(1, t)
        summ["levels"][f"{t}{'_informative' if col == 'level_inf' else ''}"] = {"flagged_equivalent": int(hit.sum()), "precision": float(det.correct[hit].mean()) if hit.any() else None,
                                  "recall": float(hit[det.correct].mean()) if det.correct.any() else None}
    summ["reference_inconsistent_statements"] = int(det[det.ref_inconsistent == True].id.nunique())
    summ["one_direction_only"] = {"pred_implies_ref_only": int(((det.fwd > 0) & (det.bwd == 0)).sum()), "ref_implies_pred_only": int(((det.bwd > 0) & (det.fwd == 0)).sum())}
    write_json(d / "proofnetverif_check.json", summ)
    log.info("equivalence check vs human labels: %s", summ)
    return summ


def run_verif_own_label(cfg: dict) -> dict:
    """Our own formalizations of the ProofNetVerif statements (``verif-gen``) against the reference formalization:
    does each elaborate, and is it equivalent to the reference?  Also writes the statements that elaborate for the
    prover (``prove-custom-gen --ext verif_own``)."""
    from leansteer.run.prove import statement_key
    from leansteer.run.verif import load_verif
    run = Run(cfg); lc = cfg["lean"]; root = run.root / "verif_own"
    ref = load_verif().drop_duplicates("id").set_index("id")
    summ, stmts = {}, {}
    for model in cfg["models"]:
        p = root / model / "generations.jsonl"
        if not p.exists():
            continue
        g = pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()])
        groups, index = [], []
        for pid, x in g[g.statement.notna()].groupby("id", sort=False):
            groups.append((ref.lean4_src_header[pid], ref.lean4_formalization[pid], x.statement.tolist())); index.append(x.index.tolist())
        res = equivalence(groups, lc["project_dir"], workers=int((cfg.get("equiv") or {}).get("workers", 32)), pred_open=STD_OPEN)
        for c in ("ref_ok", "pred_ok", "fwd", "bwd", "level", "informative", "ref_inconsistent", "pred_inconsistent"):
            g[c] = None
        for idx, rr in zip(index, res):
            for i, r in zip(idx, rr):
                for c, v in r.items():
                    g.at[i, c] = v
        g.to_parquet(root / f"labels_{model}.parquet")
        ok = g[g.pred_ok == True]
        for r in ok.itertuples():
            st = " ".join(r.statement.split()); st = st if st.endswith("sorry") else re.sub(r":=.*$", "", st) + " := by sorry"
            k = statement_key(st); stmts.setdefault(k, {"key": k, "statement": st, "nl": r.nl, "negation": None})
        det = g[g.level.notna()]
        summ[model] = {"n": int(len(g)), "has_statement": int(g.statement.notna().sum()), "elaborates": int(len(ok)), "checked": int(len(det)),
                       "equivalent": {str(t): int(det.level.between(1, t).sum()) for t in TACTICS},
                       "equivalent_informative": {str(t): int((det.level.between(1, t) & (det.informative == True)).sum()) for t in TACTICS},
                       "statements_with_an_equivalent": int(det[det.level.astype(float) >= 1].id.nunique()), "statements": int(g.id.nunique())}
        log.info("[verif_own/%s] %s", model, summ[model])
    write_json(root / "statements.json", stmts); write_json(root / "labels.json", summ)
    return summ
