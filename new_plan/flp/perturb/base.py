"""Generator interface.  A generator looks at a parsed statement and returns *every* edit of its subtype it can make,
one per eligible node, in source order; the dataset builder then chooses among them with a seeded RNG, so a
perturbation is reproducible from (original statement, taxonomy, subtype, seed)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Tuple

from flp.lean_syntax import Statement, Tok, render
from flp.taxonomy import subtype


@dataclass
class Edit:
    taxonomy: str
    subtype: str
    level: str
    perturbed_lean: str
    region: str                 # conclusion | hypothesis | binders
    node: str                   # the source text of the node that was edited
    replacement: str            # what it became
    n_nodes: int                # tokens removed + tokens inserted
    n_ops: int = 1
    component: str = ""         # for hypothesis edits: the hypothesis type before the edit ("" otherwise)
    component_new: str = ""     # ... and after ("True" for a deletion; for an insertion, component is "True")

    def as_dict(self) -> dict:
        return asdict(self)


GENERATORS: Dict[Tuple[str, str], Callable[[Statement], List[Edit]]] = {}


def generator(tax: str, sub: str):
    subtype(tax, sub)           # must be registered in the taxonomy

    def deco(fn):
        GENERATORS[(tax, sub)] = fn
        return fn
    return deco


def make(st: Statement, tax: str, sub: str, toks: List[Tok], region: str, node: str, replacement: str, n_nodes: int, **kw) -> Edit:
    return Edit(tax, sub, subtype(tax, sub).level, render(toks, st.tail), region, node.strip(), replacement.strip(), n_nodes, **kw)


def concl_range(st: Statement) -> range:
    return range(st.concl_lo, st.concl_hi + 1)


def bump(text: str, how: int = 0) -> str:
    """A different literal: n+1 by default; alternatives by ``how``."""
    if "." in text:
        return text + "1" if how == 0 else text[:-1] + ("7" if text[-1] != "7" else "3")
    n = int(text)
    return str([n + 1, n + 2, max(n - 1, 0) if n > 1 else n + 3, 2 * n if n > 1 else n + 5][how % 4])
