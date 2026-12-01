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
            # good(), not mere presence: Lean can add a statement to the environment after an elaboration error
            o = blank[k]; o["ref_ok"] = good("ref_0"); o["pred_ok"] = bool(ps) and good(f"pred_{k}")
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


def run_verif_own_eval(cfg: dict) -> dict:
    """Probe for 'this formalization of mine is equivalent to the reference' on our own formalizations.

    Rows: formalizations that elaborate and whose reference elaborates.  Positive: shown equivalent (informative, any
    ladder level); negative: not shown equivalent (a noisy negative - the check finds about 37 % of human-faithful
    pairs).  Statements are split as in ProofNetVerif (valid for fitting, test for scoring).  The representation and
    classifier are the ones selected on ProofNetVerif (no selection here).  Also scored on the same test rows: the
    probe fitted on ProofNetVerif's human labels and applied unchanged (transfer), TF-IDF, and judges when present.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from leansteer.analysis.probes import _Std, _fit
    from leansteer.analysis.sweep import ckey, clf_grid, fit_mlp, scfg
    from leansteer.analysis.verif import _feats, _reps, rkey
    from leansteer.run.prove import statement_key
    from leansteer.run.verif import load_verif
    run = Run(cfg); sc = scfg(cfg); seed = int(cfg["analysis"]["seed"]); max_iter = int(cfg["analysis"]["max_iter"])
    root, hroot = run.root / "verif_own", run.root / "verif"
    sel = json.loads((hroot / "results.json").read_text())["selected"]
    rep = next(r for r in _reps() if rkey(r) == sel["rkey"]); clf = next(c for c in clf_grid(sc) if ckey(c) == sel["ckey"])
    cv = pd.DataFrame([json.loads(l) for l in (hroot / "cv_results.jsonl").read_text().splitlines()])
    ver = json.loads((root / "verified.json").read_text()) if (root / "verified.json").exists() else {}
    hv = load_verif(); hy = hv.correct.to_numpy().astype(int); hva = np.flatnonzero(hv.split == "valid")
    out = {"selected": {"rkey": sel["rkey"], "ckey": sel["ckey"]}, "models": {}}
    rng = np.random.default_rng(seed)
    for model in cfg["models"]:
        lp = root / f"labels_{model}.parquet"
        if not lp.exists() or not (root / model / "done.json").exists():
            continue
        g = pd.read_parquet(lp); g = g[g.statement.notna()].reset_index(drop=True)        # row i <-> activation row i
        if len(g) != json.loads((root / model / "done.json").read_text())["n"]:
            log.warning("[%s] labels and activations disagree in length; skipped", model); continue
        lv = pd.to_numeric(g.level, errors="coerce")
        g["y"] = ((lv >= 1) & (g.informative == True)).astype(int)
        key = lambda s: statement_key((lambda st: st if st.endswith("sorry") else re.sub(r":=.*$", "", st) + " := by sorry")(" ".join(s.split())))
        g["verdict"] = [ver.get(key(s), {}).get("verdict") for s in g.statement]
        use = lv.notna().to_numpy()
        tr, te = np.flatnonzero(use & (g.split == "valid").to_numpy()), np.flatnonzero(use & (g.split == "test").to_numpy())
        y = g.y.to_numpy()
        res = {"n_generated": int(len(g)), "elaborate_with_reference": int(use.sum()), "equivalent": int(y[use].sum()), "n_fit": int(len(tr)), "n_test": int(len(te)),
               "pos_fit": int(y[tr].sum()), "pos_test": int(y[te].sum()), "greedy": {"n": int((use & g.greedy.to_numpy()).sum()), "equivalent": int(y[use & g.greedy.to_numpy()].sum())},
               "prover": {"proved": int((g.verdict[use] == "Proved").sum()), "proved_and_equivalent": int(((g.verdict == "Proved") & (g.y == 1))[use].sum())}}
        if min(y[tr].sum(), y[te].sum()) < 10:
            out["models"][model] = res; continue
        ep = cv[(cv.model == model) & (cv.rkey == sel["rkey"]) & (cv.ckey == sel["ckey"])].epochs.iloc[0]

        def fit_score(froot, rows_tr, ytr, froot_te, rows_te):
            Ftr, _, meta = _feats(froot, model, rep, rows_tr, rows_tr[:1], ytr, seed)
            if rep["kind"] == "heads":      # same heads on the scored rows
                idx = json.loads((froot_te / model / "index.json").read_text()); dh = int(idx["head_dim"])
                X = np.load(froot_te / model / "heads_stmt_mean.npy", mmap_mode="r")
                Z = np.asarray(X[np.sort(rows_te)]).astype(np.float32)[np.argsort(np.argsort(rows_te))].reshape(len(rows_te), X.shape[1], -1, dh)
                tops = [(int(h[1:].split("H")[0]) - 1, int(h.split("H")[1])) for h in meta["all_heads"]]
                Fte = np.concatenate([Z[:, l, h] for l, h in tops], axis=1)
            else:
                X = np.load(froot_te / model / f"resid_{rep['anchor']}.npy", mmap_mode="r")
                Fte = np.asarray(X[np.sort(rows_te), meta["layer"]]).astype(np.float32)[np.argsort(np.argsort(rows_te))]
            std = _Std(Ftr); Ftr, Fte = std(Ftr).astype(np.float32), std(Fte).astype(np.float32)
            if clf["clf"] == "linear":
                return _fit(Ftr, ytr, clf["C"], max_iter).decision_function(Fte)
            return fit_mlp(Ftr, ytr, None, None, clf["hidden"], clf["wd"], clf["dropout"], sc, seed, fixed_epochs=int(ep))[2](Fte)
        S = {"probe (fitted on own formalizations)": fit_score(root, tr, y[tr], root, te),
             "probe (fitted on ProofNetVerif human labels, transferred)": fit_score(hroot, hva, hy[hva], root, te)}
        txt = (g.nl + " ||| " + g.statement).to_numpy()
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(txt[tr])
        S["tfidf"] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(vec.transform(txt[tr]), y[tr]).decision_function(vec.transform(txt[te]))
        for p in sorted((run.root / "judge").glob(f"verif_own_{model}.*.jsonl")):
            if p.name.endswith("input.jsonl"):
                continue
            rows = {json.loads(l)["uid"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()}
            if all(u in rows for u in g.uid[te]):
                S[f"judge:{p.name.split('.')[1]}:direct"] = np.array([rows[u]["direct"] for u in g.uid[te]])
        gt = g.id.to_numpy()[te]; ids = np.unique(gt); rows_of = {q: np.flatnonzero(gt == q) for q in ids}
        boots = [np.concatenate([rows_of[q] for q in rng.choice(ids, len(ids), replace=True)]) for _ in range(1000)]
        boots = [b for b in boots if 0 < y[te][b].sum() < len(b)]
        res["scores"] = {}
        for name, s in S.items():
            bb = np.array([roc_auc_score(y[te][b], s[b]) for b in boots]); top = np.argsort(-s)[: int(round(0.3 * len(s)))]
            res["scores"][name] = {"auc": float(roc_auc_score(y[te], s)), "ci": [float(np.quantile(bb, 0.025)), float(np.quantile(bb, 0.975))],
                                   "precision_top30": float(y[te][top].mean()), "base_rate": float(y[te].mean())}
        out["models"][model] = res
        log.info("[verif_own_eval/%s] %s", model, {k: round(v["auc"], 3) for k, v in res["scores"].items()})
    write_json(root / "eval.json", out)
    return out
