"""T5 - domain and type errors.  Edits the type of a variable binder, or a type annotation inside the statement."""
from __future__ import annotations

from typing import List

from flp.lean_syntax import Statement, Tok, render, replace_span
from flp.perturb.base import Edit, generator, make

CANON = {"ℕ": "ℕ", "Nat": "ℕ", "ℤ": "ℤ", "Int": "ℤ", "ℚ": "ℚ", "Rat": "ℚ", "ℝ": "ℝ", "Real": "ℝ"}
ORDER = ["ℕ", "ℤ", "ℚ", "ℝ"]
WIDEN = {"ℕ": ["ℤ", "ℝ"], "ℤ": ["ℝ"], "ℚ": ["ℝ"]}
NARROW = {"ℝ": ["ℤ", "ℕ"], "ℤ": ["ℕ"], "ℚ": ["ℤ"]}


def _binder_type_edits(st: Statement, sub: str, table) -> List[Edit]:
    out = []
    for b in st.vars:
        if b.bracket != "(" or b.hi - b.type_lo != 1:
            continue                                          # only simple binders (x y : ℕ)
        k = b.type_lo; t = CANON.get(st.toks[k].text)
        for new in table.get(t, []):
            toks = replace_span(st.toks, k, k, [Tok(new, "ident")])
            out.append(make(st, "T5", sub, toks, "binders", render(st.toks[b.lo:b.hi + 1]), render(toks[b.lo:b.hi + 1]), 2))
    return out


@generator("T5", "domain_widening")
def domain_widening(st: Statement) -> List[Edit]:
    return _binder_type_edits(st, "domain_widening", WIDEN)


@generator("T5", "domain_narrowing")
def domain_narrowing(st: Statement) -> List[Edit]:
    return _binder_type_edits(st, "domain_narrowing", NARROW)


@generator("T5", "coercion_change")
def coercion_change(st: Statement) -> List[Edit]:
    """`(e : T)` inside the conclusion or a hypothesis with T a number type: T replaced by another number type."""
    out = []
    regions = [(st.concl_lo, st.concl_hi)] + [(h.type_lo, h.hi - 1) for h in st.hyps]
    for lo, hi in regions:
        for k in range(lo + 1, hi):
            t = st.toks[k]
            if t.text != ":" or CANON.get(st.toks[k + 1].text) is None or k + 2 > hi or st.toks[k + 2].text != ")":
                continue
            if st.depth[k] == st.depth[lo]:
                continue                                       # a ':' at the region's own depth is not an annotation
            cur = CANON[st.toks[k + 1].text]
            for new in [x for x in ("ℝ", "ℤ", "ℕ") if x != cur][:2]:
                toks = replace_span(st.toks, k + 1, k + 1, [Tok(new, "ident")])
                out.append(make(st, "T5", "coercion_change", toks, "conclusion" if lo == st.concl_lo else "hypothesis", st.toks[k + 1].text, new, 2))
    return out
