"""T3 - logical structure errors (conclusion; ``converse`` also moves the last hypothesis)."""
from __future__ import annotations

from typing import List

from flp.lean_syntax import QUANT, Statement, Tok, lex, quant_body, render, replace_span, split_top, swap_spans
from flp.perturb.base import Edit, concl_range, generator, make


@generator("T3", "quantifier_swap")
def quantifier_swap(st: Statement) -> List[Edit]:
    out = []
    for k in concl_range(st):
        t = st.toks[k]
        if t.kind == "op" and t.text in ("∀", "∃"):
            new = "∃" if t.text == "∀" else "∀"
            out.append(make(st, "T3", "quantifier_swap", replace_span(st.toks, k, k, [Tok(new, "op")]), "conclusion", t.text, new, 2))
    return out


def _body(st: Statement):
    """The conclusion after its leading quantifier blocks: (lo, hi)."""
    lo, hi = st.concl_lo, st.concl_hi
    while st.toks[lo].kind == "op" and st.toks[lo].text in QUANT:
        c = quant_body(st, lo, hi)
        if c is None:
            break
        lo = c + 1
    return lo, hi


@generator("T3", "implication_reversal")
def implication_reversal(st: Statement) -> List[Edit]:
    lo, hi = _body(st)
    parts = split_top(st, lo, hi, {"→", "->"})
    if len(parts) < 2:
        return []
    a, b = (parts[-2][0], parts[-2][1]), (parts[-1][0], parts[-1][1])       # the last antecedent and the consequent
    toks = swap_spans(st.toks, a, b)
    return [make(st, "T3", "implication_reversal", toks, "conclusion", render(st.toks[a[0]:b[1] + 1]), render(toks[a[0]:b[1] + 1]), (a[1] - a[0] + 1) + (b[1] - b[0] + 1))]


@generator("T3", "converse")
def converse(st: Statement) -> List[Edit]:
    if not st.hyps:
        return []
    h = st.hyps[-1]
    a, b = (h.type_lo, h.hi - 1), (st.concl_lo, st.concl_hi)
    if st.toks[st.concl_lo].kind == "op" and st.toks[st.concl_lo].text in QUANT:
        return []                                             # a quantified conclusion cannot become a hypothesis type verbatim without care
    toks = swap_spans(st.toks, a, b)
    return [make(st, "T3", "converse", toks, "hypothesis+conclusion", render(st.toks[a[0]:a[1] + 1]) + "  ⊢  " + render(st.toks[b[0]:b[1] + 1]),
                 "exchanged", (a[1] - a[0] + 1) + (b[1] - b[0] + 1))]


@generator("T3", "and_or")
def and_or(st: Statement) -> List[Edit]:
    out = []
    for k in concl_range(st):
        t = st.toks[k]
        if t.kind == "op" and t.text in ("∧", "∨"):
            new = "∨" if t.text == "∧" else "∧"
            out.append(make(st, "T3", "and_or", replace_span(st.toks, k, k, [Tok(new, "op")]), "conclusion", t.text, new, 2))
    return out


@generator("T3", "negation_insertion")
def negation_insertion(st: Statement) -> List[Edit]:
    lo, hi = _body(st)
    inner = [t.copy() for t in st.toks[lo:hi + 1]]
    lead = inner[0].ws; inner[0].ws = ""
    new = lex("¬ (") + inner + lex(")")
    new[0].ws = lead
    toks = st.toks[:lo] + new + st.toks[hi + 1:]
    return [make(st, "T3", "negation_insertion", toks, "conclusion", render(st.toks[lo:hi + 1]), render(new), 3)]


@generator("T3", "negation_removal")
def negation_removal(st: Statement) -> List[Edit]:
    out = []
    for k in concl_range(st):
        if st.toks[k].text == "¬" and k + 1 <= st.concl_hi:
            toks = st.toks[:k] + [st.toks[k + 1].copy()] + st.toks[k + 2:]
            toks[k].ws = st.toks[k].ws
            out.append(make(st, "T3", "negation_removal", toks, "conclusion", "¬", "", 1))
    return out


@generator("T3", "scope_change")
def scope_change(st: Statement) -> List[Edit]:
    out, lo, hi = [], st.concl_lo, st.concl_hi
    while lo <= hi and st.toks[lo].kind == "op" and st.toks[lo].text in ("∀", "∃"):
        c = quant_body(st, lo, hi)
        if c is None or c + 1 > hi:
            break
        nxt = c + 1
        if st.toks[nxt].kind == "op" and st.toks[nxt].text in ("∀", "∃") and st.toks[nxt].text != st.toks[lo].text:
            c2 = quant_body(st, nxt, hi)
            if c2 is not None:
                toks = swap_spans(st.toks, (lo, c), (nxt, c2))
                out.append(make(st, "T3", "scope_change", toks, "conclusion", render(st.toks[lo:c2 + 1]), render(toks[lo:c2 + 1]), c2 - lo + 1))
        lo = nxt
    return out
