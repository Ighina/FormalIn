"""The seven-category taxonomy as a registry.  T1-T4 are implemented in the pilot; T5-T7 are registered and return an
explicit ``not_implemented`` status (they are never silently replaced by something else)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

IMPLEMENTED, PENDING = "implemented", "not_implemented"
LEVELS = {"P1": "local modification of one mathematical component",
          "P2": "modification of a mathematical relationship or dependency",
          "P3": "structural modification affecting a larger part of the proposition"}


@dataclass(frozen=True)
class Subtype:
    name: str
    level: str
    description: str


@dataclass(frozen=True)
class Category:
    id: str
    name: str
    description: str
    status: str
    subtypes: List[Subtype] = field(default_factory=list)
    validation: str = "parse, elaborate, then a formal certificate of non-equivalence (see docs/VALIDATION_PROTOCOL.md)"


def _c(id, name, desc, status, subs):
    return Category(id, name, desc, status, [Subtype(*s) for s in subs])


REGISTRY: Dict[str, Category] = {c.id: c for c in [
    _c("T1", "Numerical and symbolic errors", "A number or symbol in the conclusion is replaced by a different one.", IMPLEMENTED, [
        ("constant_replacement", "P1", "a numeric literal is replaced by a different literal"),
        ("coefficient_replacement", "P1", "a literal that multiplies a term is replaced"),
        ("exponent_replacement", "P1", "a literal exponent is replaced"),
        ("index_modification", "P1", "a literal used as an index, a bound of a range or a function argument is replaced"),
        ("sign_modification", "P1", "a literal is negated, or a unary minus is removed"),
        ("variable_substitution", "P1", "one occurrence of a variable is replaced by another variable of the same binder group")]),
    _c("T2", "Relational and operational errors", "A relation or an arithmetic operation in the conclusion is replaced.", IMPLEMENTED, [
        ("equality_inequality", "P2", "= becomes ≠ or ≠ becomes ="),
        ("strictness", "P2", "< becomes ≤, ≤ becomes <, and likewise for > and ≥"),
        ("direction_reversal", "P2", "an inequality is reversed (< to >, ≤ to ≥ and back)"),
        ("add_sub", "P2", "a binary + becomes - or the reverse"),
        ("mul_div", "P2", "a * becomes / or the reverse"),
        ("max_min", "P2", "max/min, ⊔/⊓, sSup/sInf are exchanged")]),
    _c("T3", "Logical structure errors", "The logical skeleton of the conclusion is changed.", IMPLEMENTED, [
        ("quantifier_swap", "P3", "a ∀ becomes ∃ or the reverse"),
        ("implication_reversal", "P3", "A → B in the conclusion becomes B → A"),
        ("converse", "P3", "the last hypothesis and the conclusion change places"),
        ("and_or", "P2", "a ∧ becomes ∨ or the reverse"),
        ("negation_insertion", "P3", "the conclusion is negated"),
        ("negation_removal", "P3", "a ¬ is removed"),
        ("scope_change", "P3", "two adjacent quantifier blocks of different kinds change order")]),
    _c("T4", "Hypothesis and assumption errors", "A hypothesis is removed, added or changed; the conclusion is untouched.", IMPLEMENTED, [
        ("hypothesis_deletion", "P3", "one hypothesis is removed"),
        ("hypothesis_insertion", "P3", "a new hypothesis about an existing variable is added"),
        ("hypothesis_strengthening", "P2", "a hypothesis is replaced by a stronger one (≤ to <, larger lower bound)"),
        ("hypothesis_weakening", "P2", "a hypothesis is replaced by a weaker one (< to ≤)"),
        ("condition_modification", "P1", "a literal inside a hypothesis is replaced")]),
    # T5 and T6 follow a Lean expert's examples (2026-12-09): "for all natural numbers n" -> "for all real numbers n";
    # "If A and B, then C" -> "If A, then C".  The variants around them were chosen by Claude.
    _c("T5", "Domain and type errors", "A variable's type or a type annotation is changed.", IMPLEMENTED, [
        ("domain_widening", "P2", "a variable's type is widened: ℕ to ℤ or ℝ, ℤ to ℝ, ℚ to ℝ (expert example: natural to real)"),
        ("domain_narrowing", "P2", "a variable's type is narrowed: ℝ to ℤ or ℕ, ℤ to ℕ, ℚ to ℤ"),
        ("coercion_change", "P1", "a type annotation inside the statement changes, e.g. (n : ℝ) / 2 becomes (n : ℕ) / 2")]),
    _c("T6", "Structural and completeness errors", "A clause is missing from a premise or from the conclusion.", IMPLEMENTED, [
        ("premise_conjunct_drop", "P2", "one conjunct of a premise is dropped (expert example: if A and B then C becomes if A then C); premises inside the statement or in a hypothesis"),
        ("antecedent_drop", "P3", "one premise of an implication chain in the statement is dropped"),
        ("conclusion_conjunct_drop", "P2", "one conjunct of the conclusion is dropped, leaving it incomplete")]),
    _c("T7", "Mathematical definition and semantic interpretation errors", "Incorrect definitions, implicit existence assumptions, default-value semantics.", PENDING, []),
]}

# meaning-preserving rewrites used as negative controls (label: faithful, once formally confirmed equivalent)
CONTROLS = Category("EQ", "Equivalent transformations", "The Lean text changes and the meaning does not.", IMPLEMENTED, [Subtype(*s) for s in [
    ("relation_flip", "P1", "a < b is written b > a (and likewise ≤/≥)"),
    ("eq_symm", "P1", "a = b is written b = a"),
    ("and_comm", "P2", "A ∧ B is written B ∧ A"),
    ("or_comm", "P2", "A ∨ B is written B ∨ A"),
    ("hypothesis_reorder", "P3", "two adjacent hypotheses change places"),
    ("hypothesis_rename", "P1", "a hypothesis is given another name")]])


def subtype(cat: str, name: str) -> Subtype:
    c = CONTROLS if cat == "EQ" else REGISTRY[cat]
    return next(s for s in c.subtypes if s.name == name)
