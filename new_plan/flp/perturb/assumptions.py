"""T4 - hypothesis and assumption errors.  The conclusion is never touched.

A syntactic change to a hypothesis is not yet a semantic one: ``component`` / ``component_new`` record the
hypothesis before and after, and validation asks Lean for a point where the two differ (docs/VALIDATION_PROTOCOL.md).
"""
from __future__ import annotations

from typing import List

from flp.lean_syntax import NUMERIC_TYPES, Statement, Tok, atoms, lex, render, replace_span
from flp.perturb.base import Edit, bump, generator, make


def _used_later(st: Statement, name: str, after: int) -> bool:
    return any(t.kind == "ident" and t.text == name for t in st.toks[after + 1:st.end_lo])


@generator("T4", "hypothesis_deletion")
def hypothesis_deletion(st: Statement) -> List[Edit]:
    out = []
    for h in st.hyps:
        if any(_used_later(st, n, h.hi) for n in h.names):
            continue
        toks = st.toks[:h.lo] + st.toks[h.hi + 1:]
        if h.lo < len(toks) and not toks[h.lo].ws:
            toks[h.lo] = toks[h.lo].copy(); toks[h.lo].ws = " "
        out.append(make(st, "T4", "hypothesis_deletion", toks, "hypothesis", render(st.toks[h.lo:h.hi + 1]), "", h.hi - h.lo + 1,
                        component=st.type_of(h), component_new="True"))
    return out


@generator("T4", "hypothesis_insertion")
def hypothesis_insertion(st: Statement) -> List[Edit]:
    out, taken = [], {n for b in st.binders for n in b.names}
    at = st.binders[-1].hi + 1 if st.binders else None
    if at is None:
        return out
    for b in st.vars:
        typ = st.type_of(b)
        if typ not in NUMERIC_TYPES or typ in ("ℂ", "Complex"):
            continue
        for v in b.names[:2]:
            for prop in ([f"1 < {v}", f"{v} ≤ 1"] if typ in ("ℕ", "Nat") else [f"1 < {v}", f"{v} < 0", f"{v} ≤ 1"]):
                name = next(n for n in ("h_ins", "h_ins'", "h_ins''") if n not in taken)
                new = lex(f"({name} : {prop})"); new[0].ws = " "
                toks = st.toks[:at] + new + st.toks[at:]
                out.append(make(st, "T4", "hypothesis_insertion", toks, "hypothesis", "", render(new), len(new), component="True", component_new=prop))
    return out


def _hyp_relation_edits(st: Statement, sub: str, table) -> List[Edit]:
    out = []
    for h in st.hyps:
        for a in atoms(st, h.type_lo, h.hi - 1):
            for k in a.relations:
                t = st.toks[k]
                if t.text in table:
                    toks = replace_span(st.toks, k, k, [Tok(table[t.text], "op")])
                    out.append(make(st, "T4", sub, toks, "hypothesis", t.text, table[t.text], 2, component=st.type_of(h),
                                    component_new=render(toks[h.type_lo:h.hi]).strip()))
    return out


@generator("T4", "hypothesis_strengthening")
def hypothesis_strengthening(st: Statement) -> List[Edit]:
    return _hyp_relation_edits(st, "hypothesis_strengthening", {"≤": "<", "≥": ">"})


@generator("T4", "hypothesis_weakening")
def hypothesis_weakening(st: Statement) -> List[Edit]:
    return _hyp_relation_edits(st, "hypothesis_weakening", {"<": "≤", ">": "≥"})


@generator("T4", "condition_modification")
def condition_modification(st: Statement) -> List[Edit]:
    out = []
    for h in st.hyps:
        for k in range(h.type_lo, h.hi):
            t = st.toks[k]
            if t.kind == "num" and not (k > 0 and st.toks[k - 1].text == ":"):
                new = bump(t.text, 0)
                toks = replace_span(st.toks, k, k, [Tok(new, "num")])
                out.append(make(st, "T4", "condition_modification", toks, "hypothesis", t.text, new, 2, component=st.type_of(h),
                                component_new=render(toks[h.type_lo:h.hi]).strip()))
    return out
