"""T1 - numerical and symbolic errors (conclusion only)."""
from __future__ import annotations

from typing import List

from flp.lean_syntax import CLOSE, Statement, Tok, is_binary_minus, lex, replace_span
from flp.perturb.base import Edit, bump, concl_range, generator, make

RANGE_FNS = {"Finset.range", "Finset.Icc", "Finset.Ico", "Finset.Ioc", "Finset.Ioo", "range", "Icc", "Ico", "Ioc", "Ioo", "Fin", "Set.Icc", "Set.Ico", "Set.Ioc", "Set.Ioo"}


def _in_type_ascription(st: Statement, k: int) -> bool:
    """``k`` sits after the ':' of a ``(e : T)`` group, i.e. it is part of a type, not of the expression."""
    d = st.depth[k]
    for j in range(k - 1, st.concl_lo - 1, -1):
        if st.depth[j] < d:
            return False
        if st.depth[j] == d and st.toks[j].text == ":":
            return True
    return False


def _role(st: Statement, k: int) -> str:
    """exponent | coefficient | index | constant, for the numeral at ``k``."""
    t = st.toks
    if k > 0 and t[k - 1].text == "^":
        return "exponent"
    if k > 0 and (t[k - 1].text in RANGE_FNS or (t[k - 1].kind == "num" and k > 1 and t[k - 2].text in RANGE_FNS)):
        return "index"
    if k > 0 and t[k - 1].kind == "ident" and t[k - 1].text in {n for b in st.binders for n in b.names}:
        return "index"                                   # a variable applied to a literal: f 3, a 0
    if k + 1 < len(t) and t[k + 1].text == "*":
        return "coefficient"
    return "constant"


def _numerals(st: Statement, role: str) -> List[int]:
    return [k for k in concl_range(st) if st.toks[k].kind == "num" and not _in_type_ascription(st, k) and _role(st, k) == role]


def _replace_literals(st: Statement, sub: str, role: str) -> List[Edit]:
    out = []
    for k in _numerals(st, role):
        for how in (0, 2):
            new = bump(st.toks[k].text, how)
            if new == st.toks[k].text:
                continue
            toks = replace_span(st.toks, k, k, [Tok(new, "num")])
            out.append(make(st, "T1", sub, toks, "conclusion", st.toks[k].text, new, 2))
    return out


@generator("T1", "constant_replacement")
def constant_replacement(st: Statement) -> List[Edit]:
    return _replace_literals(st, "constant_replacement", "constant")


@generator("T1", "coefficient_replacement")
def coefficient_replacement(st: Statement) -> List[Edit]:
    return _replace_literals(st, "coefficient_replacement", "coefficient")


@generator("T1", "exponent_replacement")
def exponent_replacement(st: Statement) -> List[Edit]:
    return _replace_literals(st, "exponent_replacement", "exponent")


@generator("T1", "index_modification")
def index_modification(st: Statement) -> List[Edit]:
    return _replace_literals(st, "index_modification", "index")


@generator("T1", "sign_modification")
def sign_modification(st: Statement) -> List[Edit]:
    out = []
    for k in concl_range(st):
        t = st.toks[k]
        if t.kind == "num" and not _in_type_ascription(st, k) and _role(st, k) in ("constant", "coefficient") and t.text not in ("0", "0.0") \
                and not (k > 0 and st.toks[k - 1].text == "-" and not is_binary_minus(st, k - 1)):
            toks = replace_span(st.toks, k, k, lex(f"(-{t.text})"))
            out.append(make(st, "T1", "sign_modification", toks, "conclusion", t.text, f"(-{t.text})", 4))
        if t.text == "-" and not is_binary_minus(st, k) and k + 1 <= st.concl_hi:
            toks = st.toks[:k] + [st.toks[k + 1].copy()] + st.toks[k + 2:]
            toks[k].ws = t.ws
            out.append(make(st, "T1", "sign_modification", toks, "conclusion", "-" + st.toks[k + 1].text, st.toks[k + 1].text, 1))
    return out


@generator("T1", "variable_substitution")
def variable_substitution(st: Statement) -> List[Edit]:
    out = []
    groups = [b.names for b in st.vars if len(b.names) > 1]
    for k in concl_range(st):
        t = st.toks[k]
        if t.kind != "ident":
            continue
        for g in groups:
            if t.text in g:
                other = g[(g.index(t.text) + 1) % len(g)]
                toks = replace_span(st.toks, k, k, [Tok(other, "ident")])
                out.append(make(st, "T1", "variable_substitution", toks, "conclusion", t.text, other, 2))
    return out
