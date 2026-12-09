"""T6 - structural and completeness errors: a clause is missing.  "If A and B, then C" becomes "If A, then C"."""
from __future__ import annotations

from typing import List, Tuple

from flp.lean_syntax import QUANT, Statement, _strip_parens, quant_body, render, split_top
from flp.perturb.base import Edit, generator, make


def _drop_part(st: Statement, parts, i) -> Tuple[list, str]:
    """Tokens with part i of a split removed, together with one adjacent separator."""
    lo, hi, sep = parts[i]
    if sep is not None:                                        # drop the part and the separator after it
        a, b = lo, sep
    else:                                                      # last part: drop the separator before it
        a, b = parts[i - 1][2], hi
    toks = st.toks[:a] + st.toks[b + 1:]
    if a < len(toks) and sep is not None:                      # the token now at the cut keeps the spacing of the removed part
        t0 = toks[a].copy(); t0.ws = st.toks[a].ws or " "; toks[a] = t0
    return toks, render(st.toks[lo:hi + 1])


def _body(st: Statement):
    lo, hi = st.concl_lo, st.concl_hi
    while st.toks[lo].kind == "op" and st.toks[lo].text in QUANT:
        c = quant_body(st, lo, hi)
        if c is None:
            break
        lo = c + 1
    return lo, hi


@generator("T6", "premise_conjunct_drop")
def premise_conjunct_drop(st: Statement) -> List[Edit]:
    out = []
    lo, hi = _body(st)
    imp = split_top(st, lo, hi, {"→", "->"})
    regions = [(a, b, "conclusion") for a, b, sep in imp[:-1]] if len(imp) > 1 else []
    regions += [(h.type_lo, h.hi - 1, "hypothesis") for h in st.hyps]
    for a, b, region in regions:
        a2, b2 = _strip_parens(st, a, b)
        parts = split_top(st, a2, b2, {"∧"})
        if len(parts) < 2:
            continue
        for i in range(len(parts)):
            toks, dropped = _drop_part(st, parts, i)
            out.append(make(st, "T6", "premise_conjunct_drop", toks, region, dropped, "", parts[i][1] - parts[i][0] + 2))
    return out


@generator("T6", "antecedent_drop")
def antecedent_drop(st: Statement) -> List[Edit]:
    lo, hi = _body(st)
    parts = split_top(st, lo, hi, {"→", "->"})
    if len(parts) < 2:
        return []
    out = []
    for i in range(len(parts) - 1):
        toks, dropped = _drop_part(st, parts, i)
        out.append(make(st, "T6", "antecedent_drop", toks, "conclusion", dropped, "", parts[i][1] - parts[i][0] + 2))
    return out


@generator("T6", "conclusion_conjunct_drop")
def conclusion_conjunct_drop(st: Statement) -> List[Edit]:
    lo, hi = _body(st)
    imp = split_top(st, lo, hi, {"→", "->"})
    a, b = imp[-1][0], imp[-1][1]                              # the consequent
    a2, b2 = _strip_parens(st, a, b)
    parts = split_top(st, a2, b2, {"∧"})
    if len(parts) < 2:
        return []
    out = []
    for i in range(len(parts)):
        toks, dropped = _drop_part(st, parts, i)
        out.append(make(st, "T6", "conclusion_conjunct_drop", toks, "conclusion", dropped, "", parts[i][1] - parts[i][0] + 2))
    return out
