"""Deterministic guard against a prover changing what it was asked to prove.

Two layers, both plain text checks that need no model and no Lean:

1. ``same_statement``: if the prover returns a whole theorem, its signature (binders and conclusion, everything
   before the top-level ``:=``) must be the one we sent, up to whitespace, comments and the theorem's name.
2. ``forbidden``: the returned text must not contain anything that could change the meaning of the statement or
   smuggle in an unproved fact: ``sorry``/``admit``, new axioms, definitions, notations, macros, instances,
   attributes, options, or extra top-level commands.

Independently of this guard, ``flp`` never compiles the prover's own theorem: it takes the proof *body*, attaches it
to our statement text, and requires Lean to list only the three standard axioms.  The guard exists so that this
confound is ruled out by an explicit, auditable rule and so that we can count how often a prover tries.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from flp.lean_syntax import ParseError, parse, render

_COMMENT = re.compile(r"--[^\n]*|/-[\s\S]*?-/")
_FORBIDDEN = [
    ("sorry", re.compile(r"\b(sorry|admit)\b")),
    ("axiom", re.compile(r"(?m)^\s*(private\s+|protected\s+)?axiom\b")),
    ("native_decide", re.compile(r"\bnative_decide\b|\bofReduceBool\b|\bimplemented_by\b|\bextern\b")),
    ("new_definition", re.compile(r"(?m)^\s*(@\[[^\]]*\]\s*)?(private\s+|protected\s+|noncomputable\s+|unsafe\s+)*(def|abbrev|instance|structure|inductive|class|opaque)\b")),
    ("notation_or_macro", re.compile(r"(?m)^\s*(local\s+|scoped\s+)?(notation|infix[lr]?|prefix|postfix|macro|macro_rules|syntax|elab|declare_syntax_cat)\b")),
    ("attribute_or_option", re.compile(r"(?m)^\s*(attribute\b|set_option\b|unseal\b|open\b[^\n]*\bin\b\s*$)")),
    ("command", re.compile(r"(?m)^(import|namespace|section|end|universe|variable|export|run_cmd|#eval|#exit)\b")),
]


def normalise(sig: str) -> str:
    """A signature without comments, with single spaces, and with the theorem's name replaced by ``_``."""
    s = _COMMENT.sub(" ", sig)
    s = re.sub(r"\b(theorem|lemma)\s+\S+", "theorem _", s, count=1)
    return " ".join(s.split())


def signature_of(code: str) -> Optional[str]:
    try:
        st = parse(code)
    except ParseError:
        return None
    return render(st.toks[next(i for i, t in enumerate(st.toks) if t.text in ("theorem", "lemma")):st.end_lo])


def same_statement(ours: str, returned: str) -> Optional[bool]:
    """True / False, or None when the returned text contains no theorem (a bare proof body)."""
    a, b = signature_of(ours), signature_of(returned)
    if b is None:
        return None
    return a is not None and normalise(a) == normalise(b)


def forbidden(text: str) -> List[str]:
    t = _COMMENT.sub(" ", text)
    return [name for name, rx in _FORBIDDEN if rx.search(t)]


def extra_declarations(returned: str) -> int:
    """Top-level ``theorem``/``lemma`` commands beyond the first (helper lemmas are not carried over by ``flp``)."""
    return max(0, len(re.findall(r"(?m)^(theorem|lemma)\b", _COMMENT.sub(" ", returned))) - 1)


def check(ours: str, returned: str, body: Optional[str] = None) -> Tuple[bool, List[str]]:
    """(accept, reasons).  ``returned`` is the prover's text; ``body`` the proof body extracted from it (checked for
    forbidden content too, since that is what gets compiled)."""
    reasons = []
    if same_statement(ours, returned) is False:
        reasons.append("statement_changed")
    reasons += forbidden(returned if body is None else body)
    if extra_declarations(returned):
        reasons.append("extra_declarations")
    return (not reasons), reasons
