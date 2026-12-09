"""Dataset construction: prepare -> generate -> elaborate -> certify (cheap) -> prover export / import -> finalize.

Every stage reads and writes JSON lines under ``<data_root>/<run>/`` and can be re-run; nothing is dropped silently:
failed parses, generators with no eligible node, elaboration failures and unresolved validations all stay in the
files with their status.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from flp import datasets as D
from flp import validation as V
from flp.lean import Decl, Env, run_many
from flp.lean_syntax import ParseError, parse
from flp.perturb import GENERATORS
from flp.taxonomy import CONTROLS, IMPLEMENTED, REGISTRY

log = logging.getLogger("flp")


def load_cfg(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text()); cfg["_path"] = str(path)
    return cfg


def root(cfg: dict) -> Path:
    d = Path(cfg["project"]["data_root"]) / cfg["project"]["run"]; d.mkdir(parents=True, exist_ok=True)
    return d


def env(cfg: dict) -> Env:
    return Env(cfg["lean"]["project_dir"], cfg["lean"]["tmp_dir"], int(cfg["lean"]["timeout"]))


def rj(p: Path) -> List[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def wj(p: Path, rows: List[dict]) -> None:
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def _run(cfg: dict, decls: List[Decl]):
    return run_many(env(cfg), decls, batch=int(cfg["lean"]["batch"]), workers=int(cfg["lean"]["workers"]))


def _lid(s: str) -> str:
    return "x" + hashlib.sha1(s.encode()).hexdigest()[:10]


# ------------------------------------------------------------------------------------------------------------ prepare
def prepare(cfg: dict) -> dict:
    seed, rows = int(cfg["project"]["seed"]), []
    for ds in cfg["datasets"]:
        if ds["name"] == "miniF2F":
            rows += D.sample(D.load_minif2f(ds["root"], ds["version"]), int(ds["pilot_size"]), seed)
        elif ds["name"] == "Lean-Workbook":
            allr = D.load_lean_workbook(ds["root"], ds["version"])
            k = int(ds.get("with_source_proof", 0))
            rows += D.sample([r for r in allr if r["source_proofs"]], k, seed) + D.sample([r for r in allr if not r["source_proofs"]], int(ds["pilot_size"]) - k, seed)
        else:
            raise ValueError(ds["name"])
    v = env(cfg).versions()
    for r in rows:
        r["lean_statement_source"] = r["lean_statement"]
        r["lean_statement"], r["normalisations"] = D.port(r["lean_statement"])
        r["lean_version"], r["mathlib_version"] = v["lean"], v["mathlib_rev"]
        r["lean_environment"] = r["lean_environment"] or "import Mathlib\nimport Aesop\nopen BigOperators Real Nat Topology Rat"
    sp = D.split(rows, seed, (cfg["splitting"]["train"], cfg["splitting"]["validation"], cfg["splitting"]["test"]))
    for r in rows:
        r["split"] = sp[r["example_id"]]
    wj(root(cfg) / "originals.jsonl", rows)
    (root(cfg) / "splits.json").write_text(json.dumps(sp, indent=0))
    return {"originals": len(rows), "by_dataset": dict(Counter(r["dataset"] for r in rows)), "by_split": dict(Counter(r["split"] for r in rows))}


# ----------------------------------------------------------------------------------------------------------- generate
def generate(cfg: dict, only: Optional[List[str]] = None) -> dict:
    """``only``: generate just these categories and append them to the existing candidates (the others are kept
    exactly as they are)."""
    seed, tx = int(cfg["project"]["seed"]), cfg["taxonomy"]
    if only:
        tx = {**tx, "categories": list(only), "pilot_categories": list(only)}
    cands, glog = [], []
    for r in rj(root(cfg) / "originals.jsonl"):
        try:
            st = parse(r["lean_statement"])
        except ParseError as e:
            glog.append({"example_id": r["example_id"], "taxonomy": None, "subtype": None, "status": "original_not_parsed", "detail": str(e)}); continue
        seen = {r["lean_statement"]}
        for tax in tx["categories"] + ([] if only else ["EQ"]):
            cat = CONTROLS if tax == "EQ" else REGISTRY[tax]
            if cat.status != IMPLEMENTED:
                glog.append({"example_id": r["example_id"], "taxonomy": tax, "subtype": None, "status": "not_implemented"}); continue
            if tax != "EQ" and tax not in tx["pilot_categories"]:
                continue
            picked = []
            for sub in cat.subtypes:
                try:
                    edits = [e for e in GENERATORS[(tax, sub.name)](st) if e.perturbed_lean not in seen]
                except Exception as e:                                   # a generator bug must not cost the other categories
                    glog.append({"example_id": r["example_id"], "taxonomy": tax, "subtype": sub.name, "status": "generator_error", "detail": repr(e)[:200]}); continue
                glog.append({"example_id": r["example_id"], "taxonomy": tax, "subtype": sub.name, "status": "ok" if edits else "no_eligible_node", "eligible": len(edits)})
                rng = random.Random(f"{seed}|{r['example_id']}|{tax}|{sub.name}")
                for e in rng.sample(edits, min(len(edits), int(tx["per_subtype"]))):
                    picked.append(e); seen.add(e.perturbed_lean)
            rng = random.Random(f"{seed}|{r['example_id']}|{tax}")
            cap = int(tx["controls_per_original"] if tax == "EQ" else tx["per_category"])
            for e in sorted(rng.sample(picked, min(len(picked), cap)), key=lambda e: e.subtype):
                pid = hashlib.sha1(f"{r['example_id']}|{tax}|{e.subtype}|{e.perturbed_lean}".encode()).hexdigest()[:12]
                cands.append({"example_id": r["example_id"], "perturbation_id": pid, "dataset": r["dataset"], "split": r["split"], "original_lean": r["lean_statement"],
                              "transformation_seed": seed, **e.as_dict()})
    if only:
        old_c = rj(root(cfg) / "candidates.jsonl"); have = {c["perturbation_id"] for c in old_c}
        cands = old_c + [c for c in cands if c["perturbation_id"] not in have]
        glog = rj(root(cfg) / "generation_log.jsonl") + glog
    wj(root(cfg) / "candidates.jsonl", cands); wj(root(cfg) / "generation_log.jsonl", glog)
    return {"candidates": len(cands), "by_taxonomy": dict(Counter(c["taxonomy"] for c in cands)), "log": dict(Counter(g["status"] for g in glog))}


# ---------------------------------------------------------------------------------------------------------- elaborate
def elaborate(cfg: dict) -> dict:
    R = root(cfg)
    origs, cands = rj(R / "originals.jsonl"), rj(R / "candidates.jsonl")
    items = [(o, "lean_statement") for o in origs] + [(c, "perturbed_lean") for c in cands]
    decls = []
    for i, (row, f) in enumerate(items):
        try:
            decls.append(Decl(f"e{i}", V.sig_named(row[f], f"e{i}") + " := by sorry", V.AUTO))
        except Exception:
            decls.append(Decl(f"e{i}", f"theorem e{i} : := by sorry", V.AUTO))
    for (row, _), res in zip(items, _run(cfg, decls)):
        row["parse_status"] = "failed" if res.status == "parse_failed" else "success" if res.status in ("ok", "elaboration_failed") else "undetermined"
        row["elaboration_status"] = "success" if res.status == "ok" else "failed" if res.status == "elaboration_failed" else "not_run" if res.status == "parse_failed" else "undetermined"
        row["elaboration_errors"] = res.errors[:2]
    wj(R / "originals.jsonl", origs); wj(R / "candidates.jsonl", cands)
    return {"originals_ok": sum(o["elaboration_status"] == "success" for o in origs), "originals": len(origs),
            "candidates": dict(Counter(f"parse={c['parse_status']}, elaboration={c['elaboration_status']}" for c in cands).most_common()),
            "by_taxonomy_elaborated": {t: f"{sum(c['elaboration_status'] == 'success' for c in cands if c['taxonomy'] == t)}/{sum(c['taxonomy'] == t for c in cands)}" for t in sorted({c['taxonomy'] for c in cands})}}


# ------------------------------------------------------------------------------------------------------ cheap proofs
def _proofs(R: Path) -> Dict[str, dict]:
    p = R / "proofs.json"
    return json.loads(p.read_text()) if p.exists() else {}


def certify_cheap(cfg: dict) -> dict:
    """Deterministic search: source proofs and tactic ladders for P; ladders for P' and ¬P'; witness grids; the weak
    equivalence ladder; hypothesis-component witnesses.  Found proofs go to proofs.json keyed by
    ``<id>|P``, ``<pid>|P'``, ``<pid>|neg``, ``<pid>|fwd``, ``<pid>|bwd``, ``<pid>|component``."""
    R = root(cfg)
    origs = {o["example_id"]: o for o in rj(R / "originals.jsonl") if o.get("elaboration_status") == "success"}
    only = cfg["taxonomy"].get("only")
    cands = [c for c in rj(R / "candidates.jsonl") if c.get("elaboration_status") == "success" and c["example_id"] in origs and (not only or c["taxonomy"] in only)]
    proofs = _proofs(R)
    decls, meta = [], []                       # meta: (proof key, proof text, kind)

    def add(key, name, signature, tactic, auto=True):
        decls.append(V.tactic_decl(name, signature, tactic, auto)); meta.append((key, tactic))
    for o in origs.values():
        key = f"{o['example_id']}|P"
        if key in proofs:
            continue
        for j, tac in enumerate([p for p in o["source_proofs"][:10]] + V.P_LADDER):
            n = f"{_lid(key)}_{j}"; add(key, n, V.sig_named(o["lean_statement"], n), tac)
    for c in cands:
        pid, P2 = c["perturbation_id"], c["perturbed_lean"]
        if f"{pid}|P'" not in proofs and f"{pid}|neg" not in proofs:
            for j, tac in enumerate(V.P_LADDER):
                n = f"{_lid(pid + 'p')}_{j}"; add(f"{pid}|P'", n, V.sig_named(P2, n), tac)
            for j, tac in enumerate(V.NEG_LADDER + V.witness_tactics(P2)):
                n = f"{_lid(pid + 'n')}_{j}"; add(f"{pid}|neg", n, V.neg_sig(P2, n), tac)
        if c.get("component") and f"{pid}|component" not in proofs:
            for d in V.component_decls(_lid(pid + "c"), P2 if c["component"] == "True" else c["original_lean"], c["component"], c["component_new"]):
                decls.append(d); meta.append((f"{pid}|component", d.text))
    res = _run(cfg, decls)
    for (key, text), r in zip(meta, res):
        if r.accepted and key not in proofs and set(r.axioms) <= V.STD_AXIOMS:
            proofs[key] = {"proof": text, "source": "ladder"}
    # equivalence: axioms + ladder, one file per candidate so that the axioms are in scope
    from concurrent.futures import ProcessPoolExecutor
    todo = [c for c in cands if f"{c['perturbation_id']}|fwd" not in proofs or f"{c['perturbation_id']}|bwd" not in proofs]
    with ProcessPoolExecutor(max_workers=int(cfg["lean"]["workers"])) as ex:
        out = list(ex.map(_equiv_job, [(env(cfg), _lid(c["perturbation_id"] + "q"), c["original_lean"], c["perturbed_lean"]) for c in todo]))
    for c, (f, b) in zip(todo, out):
        if f:
            proofs[f"{c['perturbation_id']}|fwd"] = {"proof": f, "source": "ladder"}
        if b:
            proofs[f"{c['perturbation_id']}|bwd"] = {"proof": b, "source": "ladder"}
    (R / "proofs.json").write_text(json.dumps(proofs, ensure_ascii=False))
    return {"attempts": len(decls), "proofs": dict(Counter(k.split("|")[-1] for k in proofs))}


def certify_components(cfg: dict) -> dict:
    """Componentwise difference for conclusion edits (hypothesis edits are handled in certify_cheap)."""
    R, proofs = root(cfg), _proofs(root(cfg))
    origs = {o["example_id"] for o in rj(R / "originals.jsonl") if o.get("elaboration_status") == "success"}
    decls, meta = [], []
    only = cfg["taxonomy"].get("only")
    for c in rj(R / "candidates.jsonl"):
        pid = c["perturbation_id"]
        if only and c["taxonomy"] not in only:
            continue
        if c.get("elaboration_status") != "success" or c["example_id"] not in origs or c["region"] != "conclusion" or c["taxonomy"] == "EQ" or f"{pid}|component" in proofs:
            continue
        try:
            ds = V.conclusion_component_decls(_lid(pid + "cc"), c["original_lean"], c["perturbed_lean"])
        except Exception:
            ds = []
        for d in ds:
            decls.append(d); meta.append((f"{pid}|component", d))
    # ... and without the hypotheses: the two conclusions are different predicates of their variables (they may
    # still agree wherever the hypotheses hold - which is exactly the case when both statements are theorems)
    from flp.lean_syntax import parse, render
    for c in rj(R / "candidates.jsonl"):
        pid = c["perturbation_id"]
        if c.get("elaboration_status") != "success" or c["example_id"] not in origs or c["region"] != "conclusion" or c["taxonomy"] == "EQ" or f"{pid}|component_free" in proofs:
            continue
        try:
            so, sp = parse(c["original_lean"]), parse(c["perturbed_lean"])
            ds = V.component_decls(_lid(pid + "cf"), c["original_lean"], render(so.toks[so.concl_lo:so.concl_hi + 1]).strip(), render(sp.toks[sp.concl_lo:sp.concl_hi + 1]).strip())
        except Exception:
            ds = []
        for d in ds:
            decls.append(d); meta.append((f"{pid}|component_free", d))
    n0 = sum(k.endswith("|component") for k in proofs)
    for (key, d), r in zip(meta, _run(cfg, decls)):
        if r.accepted and key not in proofs and set(r.axioms) <= V.STD_AXIOMS:
            proofs[key] = {"proof": d.text, "source": "ladder", "options": d.options}
    (R / "proofs.json").write_text(json.dumps(proofs, ensure_ascii=False))
    return {"attempts": len(decls), "candidates_tried": len({k for k, _ in meta}), "component_proofs": sum(k.endswith("|component") for k in proofs), "new": sum(k.endswith("|component") for k in proofs) - n0, "component_free": sum(k.endswith("|component_free") for k in proofs)}


def _equiv_job(args):
    from flp.lean import run_file
    e, name, orig, pert = args
    try:
        decls = V.equivalence_decls(name, orig, pert)
    except Exception:
        return None, None
    res = run_file(e, decls)
    n = len(V.EQ_LADDER)
    ok = lambda i: res[i].accepted and set(res[i].axioms) <= V.STD_AXIOMS | {f"{name}_axo", f"{name}_axp"}
    f = next((V.EQ_LADDER[i] for i in range(n) if ok(2 + i)), None)
    b = next((V.EQ_LADDER[i] for i in range(n) if ok(2 + n + i)), None)
    return f, b


# ---------------------------------------------------------------------------------------------------- neural prover
def prover_export(cfg: dict, rnd: str = "flp") -> dict:
    """Statements still without a proof go to the DeepSeek prover through leansteer's ``prove-custom-gen``.
    ``rnd`` names the directory of this round (``flp`` = first round, 2 samples; later rounds ask for more samples and
    skip perturbations whose original is still unproved, since no certificate could be completed for them)."""
    from leansteer import config as lsc
    R, proofs = root(cfg), _proofs(root(cfg))
    origs = {o["example_id"]: o for o in rj(R / "originals.jsonl") if o.get("elaboration_status") == "success"}
    stmts = {}
    for o in origs.values():
        if f"{o['example_id']}|P" not in proofs:
            stmts[f"{o['example_id']}|P"] = {"key": f"{o['example_id']}|P", "statement": o["lean_statement"], "nl": o["natural_language"], "negation": None}
    only = cfg["taxonomy"].get("only")
    for c in rj(R / "candidates.jsonl"):
        pid = c["perturbation_id"]
        if only and c["taxonomy"] not in only:
            continue
        if c.get("elaboration_status") != "success" or c["example_id"] not in origs or f"{pid}|P'" in proofs or f"{pid}|neg" in proofs:
            continue
        if f"{pid}|fwd" in proofs and f"{pid}|bwd" in proofs:
            continue                                   # already shown equivalent to its original
        if rnd != "flp" and (f"{c['example_id']}|P" not in proofs or c["taxonomy"] == "EQ"):
            continue
        stmts[pid] = {"key": pid, "statement": c["perturbed_lean"], "nl": "the formal statement below holds", "negation": V.neg_sig(c["perturbed_lean"], "not_" + parse(c["perturbed_lean"]).name + "_full") + " := by sorry"}
    d = lsc.run_dir(cfg["validation"]["prover"]["run_name"]) / rnd; d.mkdir(parents=True, exist_ok=True)
    (d / "statements.json").write_text(json.dumps(stmts, ensure_ascii=False))
    return {"statements": len(stmts), "originals": sum(k.endswith("|P") for k in stmts), "dir": str(d)}


def prover_import(cfg: dict) -> dict:
    """Read the prover's candidates, keep the proof text, and let Lean decide."""
    from leansteer import config as lsc
    from leansteer.run.prove import extract_candidate, read_candidates
    from flp import guard
    R, proofs = root(cfg), _proofs(root(cfg))
    base = lsc.run_dir(cfg["validation"]["prover"]["run_name"])
    decls, meta, cands, stmts, glog = [], [], [], {}, []
    for d in sorted(p for p in base.iterdir() if (p / "statements.json").exists()):
        st_d = json.loads((d / "statements.json").read_text()); stmts.update(st_d)
        cands += [c for c in read_candidates(d) if c["key"] in st_d]
    for c in cands:
        s = stmts.get(c["key"])
        if s is None:
            continue
        key = c["key"] if c["key"].endswith("|P") else f"{c['key']}|{'P_' if c['kind'] == 'dir' else 'neg'}".replace("P_", "P'")
        if key in proofs:
            continue
        target = s["statement"] if c["kind"] == "dir" else s["negation"]
        for j, resp in enumerate(c["responses"]):
            code = extract_candidate(resp, target)
            body = V.proof_body(code) if code else None
            if not body:
                continue
            ok, why = guard.check(target, code, body)          # the prover must not have altered the statement
            if not ok:
                glog.append({"key": key, "sample": j, "reasons": why}); continue
            n = f"{_lid(key)}_{j}"
            sig = V.sig_named(s["statement"], n) if c["kind"] == "dir" else V.neg_sig(s["statement"], n)
            decls.append(Decl(n, f"{sig} := by\n{V._indent(body)}", V.AUTO)); meta.append((key, body))
    for (key, body), r in zip(meta, _run(cfg, decls)):
        if r.accepted and key not in proofs and set(r.axioms) <= V.STD_AXIOMS:
            proofs[key] = {"proof": body, "source": "deepseek-prover-v2, checked by Lean"}
    proofs = {**_proofs(R), **{k: v for k, v in proofs.items() if k not in _proofs(R)}}      # another searcher may have written meanwhile
    (R / "proofs.json").write_text(json.dumps(proofs, ensure_ascii=False))
    wj(R / "guard_log_prover.jsonl", glog)
    return {"checked": len(decls), "guard_rejected": len(glog), "guard_reasons": dict(Counter(r for g in glog for r in g["reasons"])),
            "proofs": dict(Counter(k.split("|")[-1] for k in proofs)), "by_source": dict(Counter(v["source"][:8] for v in proofs.values()))}


# ----------------------------------------------------------------------------------------------------------- finalize
def finalize(cfg: dict) -> dict:
    """Assemble one certificate per perturbation, compile all certificates again, assign statuses and labels."""
    R, proofs = root(cfg), _proofs(root(cfg))
    origs = {o["example_id"]: o for o in rj(R / "originals.jsonl")}
    cands = rj(R / "candidates.jsonl")
    plan, decls, spans = {}, [], {}
    for c in cands:
        pid, o = c["perturbation_id"], origs[c["example_id"]]
        if c.get("elaboration_status") != "success" or o.get("elaboration_status") != "success":
            continue
        P, P2, n = o["lean_statement"], c["perturbed_lean"], _lid(pid + "z")
        pp, p2, ng = proofs.get(f"{o['example_id']}|P"), proofs.get(f"{pid}|P'"), proofs.get(f"{pid}|neg")
        f, b = proofs.get(f"{pid}|fwd"), proofs.get(f"{pid}|bwd")
        kinds = []
        if pp and ng:
            kinds.append(("truth_value", V.certificate_truth_value(n + "t", P, pp["proof"], P2, ng["proof"])))
        if pp and p2:
            kinds.append(("both_true", V.certificate_both_true(n + "b", P, pp["proof"], P2, p2["proof"])))
        # Any statement the weak tactics prove on their own is "derivable" from anything, so for a perturbation the
        # interderivable certificate only counts when neither side is provable that way.  (For an EQ rewrite the
        # equivalence proof is what matters, trivial or not.)
        trivial = (pp or {}).get("source") == "ladder" or (p2 or {}).get("source") == "ladder"
        if f and b and (c["taxonomy"] == "EQ" or not trivial):
            ax = [Decl(f"{n}_axo", "axiom" + V.sig_named(P, f"{n}_axo")[len("theorem"):], V.AUTO), Decl(f"{n}_axp", "axiom" + V.sig_named(P2, f"{n}_axp")[len("theorem"):], V.AUTO)]
            kinds.append(("interderivable", ax + [V.tactic_decl(f"{n}_f", V.sig_named(P2, f"{n}_f"), f["proof"].format(L=f"{n}_axo")),
                                                 V.tactic_decl(f"{n}_b", V.sig_named(P, f"{n}_b"), b["proof"].format(L=f"{n}_axp"))]))
        for ck in ("component", "component_free"):
            if proofs.get(f"{pid}|{ck}"):
                txt = proofs[f"{pid}|{ck}"]["proof"]; nm = txt.split()[1]
                kinds.append((ck, [Decl(nm, txt, proofs[f"{pid}|{ck}"].get("options", V.BUDGET))]))
        plan[pid] = kinds
    # one Lean file per certificate (axioms and helper theorems must share a file)
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(env(cfg), pid, kind, ds) for pid, kinds in plan.items() for kind, ds in kinds]
    with ProcessPoolExecutor(max_workers=int(cfg["lean"]["workers"])) as ex:
        ok = list(ex.map(_cert_job, jobs))
    passed, certs = defaultdict(dict), []
    for (_, pid, kind, ds), good in zip(jobs, ok):
        if good:
            passed[pid][kind] = "\n\n".join(((d.options + "\n") if d.options else "") + d.text for d in ds)
    rows = []
    for o in origs.values():
        rows.append({"example_id": o["example_id"], "perturbation_id": None, "dataset": o["dataset"], "split": o["split"], "taxonomy": "ORIG", "subtype": "original", "level": None,
                     "natural_language": o["natural_language"], "lean": o["lean_statement"], "original_lean": o["lean_statement"],
                     "parse_status": o.get("parse_status"), "elaboration_status": o.get("elaboration_status"),
                     "semantic_validation": "trusted_original", "certificate_kind": None, "original_proved": f"{o['example_id']}|P" in proofs,
                     "group": "original" if o.get("elaboration_status") == "success" else "failed", "label": 1 if o.get("elaboration_status") == "success" else None})
    for c in cands:
        pid, k = c["perturbation_id"], passed.get(c["perturbation_id"], {})
        if c.get("parse_status") == "failed":
            status, kind, group = "parse_failed", None, "failed"
        elif c.get("elaboration_status") != "success" or origs[c["example_id"]].get("elaboration_status") != "success":
            status, kind, group = "elaboration_failed", None, "failed"
        elif "truth_value" in k:
            status, kind, group = "confirmed_non_equivalent", "truth_value", "primary_unfaithful" if c["taxonomy"] != "EQ" else "control_broken"
        elif "interderivable" in k:
            status, kind, group = "confirmed_equivalent", "interderivable", "equivalent_control" if c["taxonomy"] == "EQ" else "perturbation_equivalent"
        elif "both_true" in k:
            status, kind = "confirmed_equivalent", "both_true"
            group = "equivalent_control" if c["taxonomy"] == "EQ" else "validity_preserving_component_differs" if ("component" in k or "component_free" in k) else "validity_preserving"
        elif "component" in k and c["taxonomy"] != "EQ":
            # the edited part provably differs at a point, but neither the truth nor the falsity of P' is established
            # For a conclusion edit this is a point that satisfies the hypotheses and where C and C' disagree: if the
            # original is a theorem (not proved here), P' is false.  A truth flip, conditional on the source being right.
            status, kind, group = "unresolved", "component", "flipping_if_original_true" if c["region"] == "conclusion" else "meaning_differs_validity_unknown"
        else:
            status, kind, group = "unresolved", None, "unresolved"
        label = 0 if group == "primary_unfaithful" else 1 if group == "equivalent_control" else None
        # the second negative class (2026-12-02): the statement is still a theorem, or its truth is open, and it says
        # something else.  ``unfaithful_kind`` never changes ``label`` / ``semantic_validation`` of the strict set.
        ukind = {"primary_unfaithful": "validity_flipping", "validity_preserving_component_differs": "validity_preserving_certified",
                 "validity_preserving": "validity_preserving_uncertified", "meaning_differs_validity_unknown": "meaning_differs_validity_unknown", "flipping_if_original_true": "validity_flipping_conditional"}.get(group)
        rows.append({"example_id": c["example_id"], "perturbation_id": pid, "dataset": c["dataset"], "split": c["split"], "taxonomy": c["taxonomy"], "subtype": c["subtype"],
                     "level": c["level"], "natural_language": origs[c["example_id"]]["natural_language"], "lean": c["perturbed_lean"], "original_lean": c["original_lean"],
                     "transformation_seed": c["transformation_seed"], "node": c["node"], "replacement": c["replacement"], "region": c["region"], "n_nodes": c["n_nodes"], "n_ops": c["n_ops"],
                     "parse_status": c.get("parse_status"), "elaboration_status": c.get("elaboration_status"), "semantic_validation": status, "certificate_kind": kind,
                     "component_differs": "component" in k or "component_free" in k, "difference_certificate": "point_under_hypotheses" if ("component" in k and c["region"] == "conclusion") else "hypothesis_point" if "component" in k else "conclusion_point_any" if "component_free" in k else None, "unfaithful_kind": ukind, "original_proved": f"{c['example_id']}|P" in proofs, "group": group, "label": label})
        for kk, text in k.items():
            certs.append({"perturbation_id": pid, "kind": kk, "lean": text})
    wj(R / "dataset.jsonl", rows); wj(R / "certificates.jsonl", certs)
    stats = statistics(cfg)
    return {"rows": len(rows), "groups": dict(Counter(r["group"] for r in rows))}


def _cert_job(args):
    from flp.lean import run_file
    e, pid, kind, ds = args
    res = run_file(e, ds)
    allowed = V.STD_AXIOMS | {d.name for d in ds if d.text.startswith("axiom")}
    return all(r.accepted and set(r.axioms) <= allowed for r in res)


def statistics(cfg: dict) -> dict:
    import pandas as pd
    R = root(cfg)
    df = pd.DataFrame(rj(R / "dataset.jsonl")); glog = pd.DataFrame(rj(R / "generation_log.jsonl"))
    o, c = df[df.taxonomy == "ORIG"], df[df.taxonomy != "ORIG"]
    st = {"source_examples": int(len(o)), "originals_faithful": int((o.label == 1).sum()), "originals_proved": int(o.original_proved.sum()),
          "originals_by_dataset": o.groupby("dataset").size().to_dict(), "candidates": int(len(c)),
          "by_taxonomy": c.groupby("taxonomy").size().to_dict(), "by_subtype": {f"{a}/{b}": int(n) for (a, b), n in c.groupby(["taxonomy", "subtype"]).size().items()},
          "by_level": c.groupby("level").size().to_dict(), "parse_success_rate": float((c.parse_status == "success").mean()),
          "elaboration_success_rate": float((c.elaboration_status == "success").mean()),
          "semantic_validation": c.groupby("semantic_validation").size().to_dict(), "certificate_kind": c.groupby("certificate_kind").size().to_dict(),
          "groups": c.groupby("group").size().to_dict(),
          "validation_by_taxonomy": {t: g.groupby("semantic_validation").size().to_dict() for t, g in c.groupby("taxonomy")},
          "groups_by_taxonomy": {t: g.groupby("group").size().to_dict() for t, g in c.groupby("taxonomy")},
          "groups_by_subtype": {f"{a}/{b}": g.groupby("group").size().to_dict() for (a, b), g in c.groupby(["taxonomy", "subtype"])},
          "primary_by_split": df[df.label.notna()].groupby(["split", "label"]).size().unstack(fill_value=0).rename(columns={0.0: "unfaithful", 1.0: "faithful"}).to_dict("index"),
          "primary_by_dataset": df[df.label.notna()].groupby(["dataset", "label"]).size().unstack(fill_value=0).rename(columns={0.0: "unfaithful", 1.0: "faithful"}).to_dict("index"),
          "generation_log": glog.groupby("status").size().to_dict() if len(glog) else {}}
    (R / "dataset_stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False, default=int))
    return st
