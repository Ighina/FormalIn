import json

import pytest

from flp.lean_syntax import atoms, parse, render
from flp.perturb import GENERATORS
from flp.perturb.pending import generate as pending
from flp.taxonomy import CONTROLS, IMPLEMENTED, PENDING, REGISTRY

S = "theorem t (a b c : ℝ) (f : ℕ → ℕ) (ha : 0 < a) (hb : a ≤ b) (h2 : f 3 = 2 * a) : ∀ x > 0, ∃ y, x < y ∧ ¬ (a ^ 2 + 3 * b - c = max a b → -5 ≤ f 1)  :=  by sorry"
IMP = "theorem u (x y : ℤ) (h : x ∣ y) : x = 0 → y = 0 ∨ x + 1 = y := by sorry"
T56 = "theorem w (n : ℕ) (x : ℝ) (h₀ : 0 < n ∧ n < 10) (h₁ : x = (n : ℝ) / 2) : ∀ k : ℕ, k > 0 ∧ k < n → (k : ℝ) < x ∧ k ≠ 3 := by sorry"


def test_round_trip_is_lossless():
    for s in (S, IMP, "theorem v :\n  (29 * 31 + 37 - 41) % 4 = 3  :=  by sorry\n"):
        assert parse(s).text() == s


def test_structure():
    st = parse(S)
    assert [b.names for b in st.hyps] == [["ha"], ["hb"], ["h2"]]
    assert [b.names for b in st.vars] == [["a", "b", "c"], ["f"]]          # a function type is a variable, not a hypothesis
    assert [render(st.toks[a.lo:a.hi + 1]).strip() for a in atoms(st, st.concl_lo, st.concl_hi)] == ["x < y", "a ^ 2 + 3 * b - c = max a b", "-5 ≤ f 1"]


def test_registry():
    assert list(REGISTRY) == ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
    assert [c.status for c in REGISTRY.values()] == [IMPLEMENTED] * 6 + [PENDING]
    for c in list(REGISTRY.values())[:6] + [CONTROLS]:
        for s in c.subtypes:
            assert (c.id, s.name) in GENERATORS and s.level in ("P1", "P2", "P3")
    assert pending("T7", None)["status"] == "not_implemented"


EXPECT = {("T1", "constant_replacement"): ("0", "1"), ("T1", "coefficient_replacement"): ("3", "4"), ("T1", "exponent_replacement"): ("2", "3"),
          ("T1", "index_modification"): ("1", "2"), ("T1", "sign_modification"): ("3", "(-3)"), ("T1", "variable_substitution"): ("a", "b"),
          ("T2", "equality_inequality"): ("=", "≠"), ("T2", "strictness"): ("<", "≤"), ("T2", "direction_reversal"): ("<", ">"), ("T2", "add_sub"): ("+", "-"),
          ("T2", "mul_div"): ("*", "/"), ("T2", "max_min"): ("max", "min"), ("T3", "quantifier_swap"): ("∀", "∃"), ("T3", "and_or"): ("∧", "∨"),
          ("T3", "negation_removal"): ("¬", ""), ("T4", "hypothesis_strengthening"): ("≤", "<"), ("T4", "hypothesis_weakening"): ("<", "≤"),
          ("T4", "condition_modification"): ("3", "4")}


@pytest.mark.parametrize("key", sorted(GENERATORS))
def test_every_generator(key):
    st = parse(T56 if key[0] in ("T5", "T6") else IMP if key in (("T3", "implication_reversal"), ("T3", "converse"), ("EQ", "or_comm")) else S)
    edits = GENERATORS[key](st)
    assert edits, key
    for e in edits:
        assert e.taxonomy == key[0] and e.subtype == key[1] and e.perturbed_lean != st.text()
        parse(e.perturbed_lean)                                               # still a statement
        json.dumps(e.as_dict())
        if key[0] in ("T1", "T2", "T3"):                                      # hypotheses untouched
            assert [render(parse(e.perturbed_lean).toks[b.lo:b.hi + 1]) for b in parse(e.perturbed_lean).hyps][: len(st.hyps) - (key[1] == "converse")] == \
                [render(st.toks[b.lo:b.hi + 1]) for b in st.hyps][: len(st.hyps) - (key[1] == "converse")]
        if key[0] == "T4":                                                    # conclusion untouched
            p = parse(e.perturbed_lean)
            assert render(p.toks[p.concl_lo:p.concl_hi + 1]).strip() == render(st.toks[st.concl_lo:st.concl_hi + 1]).strip()
    if key in EXPECT:
        assert (edits[0].node, edits[0].replacement) == EXPECT[key]


def test_specific_edits():
    st = parse(IMP)
    assert GENERATORS[("T3", "implication_reversal")](st)[0].perturbed_lean == "theorem u (x y : ℤ) (h : x ∣ y) : y = 0 ∨ x + 1 = y → x = 0 := by sorry"
    assert GENERATORS[("T3", "converse")](st)[0].perturbed_lean == "theorem u (x y : ℤ) (h : x = 0 → y = 0 ∨ x + 1 = y) : x ∣ y := by sorry"
    assert GENERATORS[("EQ", "or_comm")](st)[0].perturbed_lean == "theorem u (x y : ℤ) (h : x ∣ y) : x = 0 → x + 1 = y ∨ y = 0 := by sorry"
    assert GENERATORS[("T4", "hypothesis_deletion")](st)[0].perturbed_lean == "theorem u (x y : ℤ) : x = 0 → y = 0 ∨ x + 1 = y := by sorry"
    st = parse(S)
    assert "∃ y, ∀ x > 0," in GENERATORS[("T3", "scope_change")](st)[0].perturbed_lean
    assert "y > x" in GENERATORS[("EQ", "relation_flip")](st)[0].perturbed_lean
    assert "(hb : a ≤ b) (ha : 0 < a)" in GENERATORS[("EQ", "hypothesis_reorder")](st)[0].perturbed_lean


def test_generation_is_deterministic():
    a = [e.perturbed_lean for k in sorted(GENERATORS) for e in GENERATORS[k](parse(S))]
    b = [e.perturbed_lean for k in sorted(GENERATORS) for e in GENERATORS[k](parse(S))]
    assert a == b


def test_statement_ends_at_the_proof_not_inside_it():
    code = "theorem t (a b : ℝ) (h : a = b) : a * b ≤ 1 := by\n  have h1 : 0 ≤ (a - b) ^ 2 := by nlinarith\n  have h2 : a = b := h\n  nlinarith"
    st = parse(code)
    assert render(st.toks[st.concl_lo:st.concl_hi + 1]).strip() == "a * b ≤ 1"
    from flp import guard, validation as V
    assert V.proof_body(code).strip().startswith("have h1") and guard.same_statement("theorem x (a b : ℝ) (h : a = b) : a * b ≤ 1 := by sorry", code) is True


def test_expert_examples():
    """The two examples given by the Lean expert (2026-12-09)."""
    st = parse(T56)
    widen = [e.perturbed_lean for e in GENERATORS[("T5", "domain_widening")](st)]
    assert any("(n : ℝ) (x : ℝ)" in w for w in widen)                                   # natural numbers -> real numbers
    drop = [e.perturbed_lean for e in GENERATORS[("T6", "premise_conjunct_drop")](st)]
    assert any(": ∀ k : ℕ, k < n → (k : ℝ) < x ∧ k ≠ 3" in d for d in drop)            # if A and B then C -> if B then C
    assert any("(h₀ : 0 < n)" in d for d in drop)                                        # the same inside a hypothesis
