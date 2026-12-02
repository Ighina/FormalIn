"""T2 - relational and operational errors (conclusion only)."""
from __future__ import annotations

from typing import Dict, List

from flp.lean_syntax import Statement, Tok, atoms, is_binary_minus, replace_span
from flp.perturb.base import Edit, concl_range, generator, make

EQ = {"=": "≠", "≠": "="}
STRICT = {"<": "≤", "≤": "<", ">": "≥", "≥": ">"}
DIRECTION = {"<": ">", ">": "<", "≤": "≥", "≥": "≤"}
MAXMIN = {"max": "min", "min": "max", "⊔": "⊓", "⊓": "⊔", "sSup": "sInf", "sInf": "sSup", "Finset.sup": "Finset.inf", "Finset.inf": "Finset.sup",
          "Finset.max": "Finset.min", "Finset.min": "Finset.max", "IsLeast": "IsGreatest", "IsGreatest": "IsLeast", "IsMaxOn": "IsMinOn", "IsMinOn": "IsMaxOn"}


def _relations(st: Statement, table: Dict[str, str], sub: str) -> List[Edit]:
    out = []
    for a in atoms(st, st.concl_lo, st.concl_hi):
        for k in a.relations:
            t = st.toks[k]
            if t.text in table:
                toks = replace_span(st.toks, k, k, [Tok(table[t.text], "op")])
                out.append(make(st, "T2", sub, toks, "conclusion", t.text, table[t.text], 2))
    return out


@generator("T2", "equality_inequality")
def equality_inequality(st: Statement) -> List[Edit]:
    return _relations(st, EQ, "equality_inequality")


@generator("T2", "strictness")
def strictness(st: Statement) -> List[Edit]:
    return _relations(st, STRICT, "strictness")


@generator("T2", "direction_reversal")
def direction_reversal(st: Statement) -> List[Edit]:
    return _relations(st, DIRECTION, "direction_reversal")


@generator("T2", "add_sub")
def add_sub(st: Statement) -> List[Edit]:
    out = []
    for k in concl_range(st):
        t = st.toks[k]
        new = "-" if t.text == "+" else "+" if (t.text == "-" and is_binary_minus(st, k)) else None
        if new:
            out.append(make(st, "T2", "add_sub", replace_span(st.toks, k, k, [Tok(new, "op")]), "conclusion", t.text, new, 2))
    return out


@generator("T2", "mul_div")
def mul_div(st: Statement) -> List[Edit]:
    out = []
    for k in concl_range(st):
        t = st.toks[k]
        if t.kind == "op" and t.text in ("*", "/"):
            new = "/" if t.text == "*" else "*"
            out.append(make(st, "T2", "mul_div", replace_span(st.toks, k, k, [Tok(new, "op")]), "conclusion", t.text, new, 2))
    return out


@generator("T2", "max_min")
def max_min(st: Statement) -> List[Edit]:
    out = []
    for k in concl_range(st):
        t = st.toks[k]
        if t.text in MAXMIN:
            out.append(make(st, "T2", "max_min", replace_span(st.toks, k, k, [Tok(MAXMIN[t.text], t.kind)]), "conclusion", t.text, MAXMIN[t.text], 2))
    return out
