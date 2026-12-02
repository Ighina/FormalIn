"""Strict semantic validation.

For an original statement P and a perturbed statement P' (same variables, possibly different hypotheses/conclusion):

  stage 1-2  P' is compiled (``autoImplicit false``); parse and elaboration failures are recorded and excluded
  stage 3    certificates, every one a Lean proof that is compiled again at the end (``finalize``):
               truth_value     a proof of P and a proof of ¬P'            =>  ¬(P ↔ P')
               both_true       a proof of P and a proof of P'             =>  P ↔ P'   (as closed propositions)
               interderivable  P' from P and P from P' with weak tactics  =>  P ↔ P', and the same *content*
               component       for a hypothesis edit h -> h': a point where h and h' differ, ¬ ∀ x, (h ↔ h')
  stage 4    status: confirmed_non_equivalent (truth_value) | confirmed_equivalent (interderivable or both_true)
             | unresolved | parse_failed | elaboration_failed

Proof search is deliberately dumb and deterministic here (fixed tactic lists, a fixed grid of witnesses).  Proofs
found by the neural prover enter through ``add_prover_proofs`` and are accepted only if Lean accepts them; no model
judgement is ever used as a certificate.  A failed search is ``unresolved``, never a claim.
"""
from __future__ import annotations

import itertools
import re
from typing import Dict, List, Optional, Tuple

from flp.lean import Decl, Env, closed_form, rename, run_many, strip_proof
from flp.lean_syntax import NUMERIC_TYPES, parse, render

AUTO = "set_option autoImplicit false in"
BUDGET = "set_option maxHeartbeats 100000 in"
P_LADDER = ["norm_num", "simp", "decide", "omega", "rfl", "intros; norm_num", "intros; simp_all", "intros; omega", "intros; linarith", "intros; nlinarith",
            "intros; positivity", "aesop", "intros; field_simp; ring_nf", "intros; constructor <;> norm_num", "intros; ring_nf", "norm_num [Nat.Prime]"]
NEG_LADDER = ["norm_num", "simp", "decide", "intro h; simp_all", "intro h; norm_num at h", "push_neg; norm_num", "intro h; have h1 := h; revert h1; norm_num",
              "intro h; linarith [h]"]
EQ_LADDER = ["intros; apply {L} <;> assumption", "intros; first | (apply {L} <;> first | assumption | simp_all | norm_num at * | omega | linarith) | (simpa using @{L})",
             "have hL := @{L}; aesop", "have hL := @{L}; tauto", "intros; constructor <;> first | (exact (@{L} _).2) | simp_all [and_comm, or_comm, eq_comm]",
             "intros; simpa [and_comm, or_comm, eq_comm, ne_comm, gt_iff_lt, ge_iff_le] using @{L}", "intros; have hL := @{L}; simp_all [and_comm, or_comm, eq_comm, ne_comm]",
             "intros; have hL := @{L}; aesop (add norm [and_comm, or_comm, eq_comm])"]
STD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
GRID = {"nat": ["0", "1", "2", "3", "5"], "int": ["0", "1", "-1", "2", "-2"], "field": ["0", "1", "-1", "2", "1/2"]}


def _kind(typ: str) -> Optional[str]:
    return "nat" if typ in ("ℕ", "Nat") else "int" if typ in ("ℤ", "Int") else "field" if typ in ("ℝ", "ℚ", "Real", "Rat") else None


def tactic_decl(name: str, signature: str, tactic: str, auto: bool = True) -> Decl:
    return Decl(name, f"{signature} := by\n  {tactic}", (AUTO + "\n" if auto else "") + BUDGET)


def sig_named(statement: str, name: str) -> str:
    return rename(strip_proof(statement), name)


def neg_sig(statement: str, name: str) -> str:
    return f"theorem {name} : ¬ ({closed_form(statement)})"


def witness_tactics(statement: str, limit: int = 10) -> List[str]:
    """Refutations by instantiation: ``intro h; have h1 := h w.. (by norm_num)..; norm_num at h1`` for a fixed grid
    of witnesses, when every explicit variable is numeric."""
    st = parse(statement)
    slots = []                                   # per explicit binder argument: kind or "hyp"
    for b in st.binders:
        if b.bracket != "(":
            continue
        if b.is_hyp:
            slots.append("hyp")
        else:
            k = _kind(st.type_of(b))
            if k is None:
                return []
            slots += [k] * len(b.names)
    vars_ = [s for s in slots if s != "hyp"]
    if not vars_ or len(vars_) > 5:
        return []
    n = len(vars_)
    picks = [[0] * n, [1] * n, [3] * n, [2] * n, list(range(1, n + 1)), list(range(n, 0, -1)), [1] + [0] * (n - 1), [0] * (n - 1) + [1], [4] * n, [3] + [1] * (n - 1)]
    out, seen = [], set()
    for p in picks[:limit]:
        vals = [GRID[k][i % len(GRID[k])] for k, i in zip(vars_, p)]
        if tuple(vals) in seen:
            continue
        seen.add(tuple(vals)); it = iter(vals)
        args = " ".join("(by norm_num)" if s == "hyp" else f"({next(it)})" for s in slots)
        out.append(f"intro h; have h1 := h {args}; norm_num at h1")
    return out


def component_decls(name: str, statement: str, comp: str, comp_new: str, limit: int = 12) -> List[Decl]:
    """Attempts at ``¬ ∀ x.., (comp ↔ comp_new)`` over the variables the two hypotheses mention."""
    st = parse(statement)
    words = set(re.findall(r"[A-Za-zα-ω_][A-Za-z0-9_'₀-₉]*", comp + " " + comp_new))
    binders, kinds = [], []
    for b in st.vars:
        names = [n for n in b.names if n in words]
        if not names:
            continue
        k = _kind(st.type_of(b))
        if k is None or b.bracket != "(":
            return []
        binders.append(f"({' '.join(names)} : {st.type_of(b)})"); kinds += [k] * len(names)
    if not kinds or len(kinds) > 3:
        return []
    sig = f"theorem @NAME@ : ¬ (∀ {' '.join(binders)}, (({comp}) ↔ ({comp_new})))"
    out = []
    for j, vals in enumerate(itertools.islice(itertools.product(*[GRID[k] for k in kinds]), limit * 3)):
        if j % 3 and len(kinds) > 1:
            continue
        nm = f"{name}_{len(out)}"
        out.append(Decl(nm, sig.replace("@NAME@", nm) + f" := by\n  intro h; have h1 := h {' '.join(f'({v})' for v in vals)}; norm_num at h1", BUDGET))
        if len(out) >= limit:
            break
    return out


def conclusion_component_decls(name: str, orig: str, pert: str) -> List[Decl]:
    """For an edit of the conclusion C -> C' (same binders): ``¬ ∀ binders, (C ↔ C')``, by instantiating the
    variables on the witness grid and discharging the hypotheses with ``norm_num``.  A pass is a point that satisfies
    every hypothesis and at which the two conclusions disagree: the statements say different things there, whatever
    their truth as a whole."""
    so, sp = parse(orig), parse(pert)
    binders = lambda st: " ".join(render(st.toks[b.lo:b.hi + 1]).strip() for b in st.binders)
    if binders(so) != binders(sp) or not so.binders:
        return []
    C, C2 = render(so.toks[so.concl_lo:so.concl_hi + 1]).strip(), render(sp.toks[sp.concl_lo:sp.concl_hi + 1]).strip()
    out = []
    for j, tac in enumerate(witness_tactics(orig, limit=10)):
        nm = f"{name}_{j}"
        out.append(Decl(nm, f"theorem {nm} : ¬ (∀ {binders(so)}, (({C}) ↔ ({C2}))) := by\n  {tac}", AUTO + "\n" + BUDGET))
    return out


def equivalence_decls(name: str, orig: str, pert: str) -> List[Decl]:
    """P and P' as axioms, then each from the other with the weak ladder.  Returned in groups of len(EQ_LADDER)
    forward attempts followed by as many backward ones; the two axioms come first."""
    ao, ap = f"{name}_axo", f"{name}_axp"
    out = [Decl(ao, "axiom" + sig_named(orig, ao)[len("theorem"):], AUTO), Decl(ap, "axiom" + sig_named(pert, ap)[len("theorem"):], AUTO)]
    for d, (target, lemma) in (("f", (pert, ao)), ("b", (orig, ap))):
        for i, tac in enumerate(EQ_LADDER):
            out.append(tactic_decl(f"{name}_{d}{i}", sig_named(target, f"{name}_{d}{i}"), tac.format(L=lemma)))
    return out


def certificate_truth_value(name: str, orig: str, proof_p: str, pert: str, proof_neg: str) -> List[Decl]:
    o, n, c = f"{name}_o", f"{name}_n", f"{name}_cert"
    return [Decl(o, f"{sig_named(orig, o)} := by\n{_indent(proof_p)}", AUTO), Decl(n, f"{neg_sig(pert, n)} := by\n{_indent(proof_neg)}", AUTO),
            Decl(c, f"theorem {c} : ¬ (({closed_form(orig)}) ↔ ({closed_form(pert)})) := fun h => {n} (h.mp @{o})", AUTO)]


def certificate_both_true(name: str, orig: str, proof_p: str, pert: str, proof_p2: str) -> List[Decl]:
    o, p, c = f"{name}_o", f"{name}_p", f"{name}_cert"
    return [Decl(o, f"{sig_named(orig, o)} := by\n{_indent(proof_p)}", AUTO), Decl(p, f"{sig_named(pert, p)} := by\n{_indent(proof_p2)}", AUTO),
            Decl(c, f"theorem {c} : (({closed_form(orig)}) ↔ ({closed_form(pert)})) := ⟨fun _ => @{p}, fun _ => @{o}⟩", AUTO)]


def _indent(proof: str) -> str:
    lines = proof.strip("\n").split("\n")
    pad = min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)
    return "\n".join("  " + l[pad:] for l in lines)


def proof_body(code: str) -> Optional[str]:
    """The tactic block of a complete ``theorem ... := by ...`` text (as the prover returns it)."""
    try:
        st = parse(code)
    except Exception:
        return None
    if st.end_lo >= len(st.toks) or st.end_lo + 1 >= len(st.toks) or st.toks[st.end_lo + 1].text != "by":
        return None
    body = render(st.toks[st.end_lo + 2:], st.tail)
    return body if body.strip() and "sorry" not in body else None
