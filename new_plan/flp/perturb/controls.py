"""EQ - rewrites that change the Lean text and keep the meaning.  They are *candidates* for the faithful class: each
must still be confirmed equivalent by Lean before it is used."""
from __future__ import annotations

from typing import List

from flp.lean_syntax import Statement, Tok, atoms, render, replace_span, split_top, swap_spans
from flp.perturb.base import Edit, generator, make

FLIP = {"<": ">", ">": "<", "≤": "≥", "≥": "≤"}


def _regions(st: Statement):
    yield "conclusion", st.concl_lo, st.concl_hi
    for h in st.hyps:
        yield "hypothesis", h.type_lo, h.hi - 1


def _swap_sides(st: Statement, sub: str, ops) -> List[Edit]:
    out = []
    for region, lo, hi in _regions(st):
        for a in atoms(st, lo, hi):
            if len(a.relations) != 1:
                continue
            k = a.relations[0]
            if st.toks[k].text not in ops or k == a.lo or k == a.hi:
                continue
            toks = swap_spans(st.toks, (a.lo, k - 1), (k + 1, a.hi))
            kk = a.lo + (a.hi - k)                       # where the relation token now sits
            if ops[st.toks[k].text] != st.toks[k].text:
                toks = replace_span(toks, kk, kk, [Tok(ops[st.toks[k].text], "op")])
            out.append(make(st, "EQ", sub, toks, region, render(st.toks[a.lo:a.hi + 1]), render(toks[a.lo:a.hi + 1]), a.hi - a.lo + 1))
    return out


@generator("EQ", "relation_flip")
def relation_flip(st: Statement) -> List[Edit]:
    return _swap_sides(st, "relation_flip", FLIP)


@generator("EQ", "eq_symm")
def eq_symm(st: Statement) -> List[Edit]:
    return _swap_sides(st, "eq_symm", {"=": "=", "≠": "≠"})


def _comm(st: Statement, sub: str, sep: str) -> List[Edit]:
    out = []

    def walk(lo, hi):
        from flp.lean_syntax import QUANT, _strip_parens, quant_body
        lo, hi = _strip_parens(st, lo, hi)
        if lo > hi:
            return
        if st.toks[lo].kind == "op" and st.toks[lo].text in QUANT:
            c = quant_body(st, lo, hi)
            if c is not None:
                walk(c + 1, hi)
            return
        for seps in ({"→", "->", "↔", "<->"}, {"∨"}, {"∧"}):
            parts = split_top(st, lo, hi, seps)
            if len(parts) > 1:
                if sep in seps and len(parts) == 2:
                    a, b = (parts[0][0], parts[0][1]), (parts[1][0], parts[1][1])
                    toks = swap_spans(st.toks, a, b)
                    out.append(make(st, "EQ", sub, toks, "conclusion", render(st.toks[lo:hi + 1]), render(toks[lo:hi + 1]), hi - lo + 1))
                for p in parts:
                    walk(p[0], p[1])
                return
    walk(st.concl_lo, st.concl_hi)
    return out


@generator("EQ", "and_comm")
def and_comm(st: Statement) -> List[Edit]:
    return _comm(st, "and_comm", "∧")


@generator("EQ", "or_comm")
def or_comm(st: Statement) -> List[Edit]:
    return _comm(st, "or_comm", "∨")


@generator("EQ", "hypothesis_reorder")
def hypothesis_reorder(st: Statement) -> List[Edit]:
    out = []
    for a, b in zip(st.binders, st.binders[1:]):
        if a.is_hyp and b.is_hyp and not any(t.kind == "ident" and t.text in a.names for t in st.toks[b.lo:b.hi + 1]):
            toks = swap_spans(st.toks, (a.lo, a.hi), (b.lo, b.hi))
            out.append(make(st, "EQ", "hypothesis_reorder", toks, "hypothesis", render(st.toks[a.lo:b.hi + 1]), render(toks[a.lo:b.hi + 1]), b.hi - a.lo + 1))
    return out


@generator("EQ", "hypothesis_rename")
def hypothesis_rename(st: Statement) -> List[Edit]:
    out, taken = [], {n for b in st.binders for n in b.names}
    for h in st.hyps:
        if len(h.names) != 1 or any(t.kind == "ident" and t.text == h.names[0] for t in st.toks[h.hi + 1:st.end_lo]):
            continue
        new = next(n for n in (h.names[0] + "'", "h_" + h.names[0], h.names[0] + "_1") if n not in taken)
        k = next(k for k in range(h.lo + 1, h.type_lo) if st.toks[k].kind == "ident")
        toks = replace_span(st.toks, k, k, [Tok(new, "ident")])
        out.append(make(st, "EQ", "hypothesis_rename", toks, "hypothesis", h.names[0], new, 2))
    return out
