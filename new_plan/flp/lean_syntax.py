"""A token tree for Lean 4 theorem statements.

Lean's own parser is not used (a metaprogram that edits ``Syntax`` is future work, see docs/TAXONOMY.md); instead the
statement is tokenised losslessly - every token keeps the whitespace before it, so an unmodified token list renders
back to the input byte for byte - and structure is recovered by bracket depth and operator precedence:

    theorem NAME  binder*  :  conclusion  := ...
    binder     = ( names : type ) | { ... } | [ ... ] | ⦃ ... ⦄
    conclusion = propositions joined by → ↔ ∧ ∨ at bracket depth 0, under ∀ / ∃ / ¬ prefixes; an *atom* is a
                 maximal span without those, and may contain one or more relations (= ≠ < > ≤ ≥ ∣ ∈ ...) at depth 0

Every edit replaces, removes or swaps whole tokens or whole spans found this way; nothing is done by regular
expression over the source text.  Whether an edit is well formed is decided afterwards by Lean (validation).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

_TOK = re.compile(r"""
    (?P<ws>\s+)
  | (?P<comment>--[^\n]*|/-[\s\S]*?-/)
  | (?P<num>\d+(?:\.\d+)?)
  | (?P<ident>[A-Za-z_α-ωΑ-Ωℝℕℤℚℂ𝔽][A-Za-z0-9_'!?₀-₉α-ωΑ-Ωℝℕℤℚℂ]*(?:\.[A-Za-z_α-ωΑ-Ω][A-Za-z0-9_'!?₀-₉α-ωΑ-Ω]*)*)
  | (?P<op>:=|=>|->|<->|<=|>=|!=|∃!|\|\||&&|[^\sA-Za-z0-9_])
""", re.X)
OPEN, CLOSE = "([{⟨⦃", ")]}⟩⦄"
CONNECTIVES = {"→", "↔", "∧", "∨", "->", "<->"}
RELATIONS = {"=", "≠", "<", ">", "≤", "≥", "∣", "∈", "∉", "⊆", "⊂", "≡", "<=", ">=", "!="}
QUANT = {"∀", "∃", "∃!"}
NUMERIC_TYPES = {"ℝ", "ℕ", "ℤ", "ℚ", "ℂ", "Real", "Nat", "Int", "Rat", "Complex", "NNReal", "ℝ≥0"}


@dataclass
class Tok:
    text: str
    kind: str          # num | ident | op
    ws: str = ""       # whitespace (and comments) before the token

    def copy(self, text: Optional[str] = None) -> "Tok":
        return Tok(self.text if text is None else text, self.kind, self.ws)


def tokenize(src: str) -> Tuple[List[Tok], str]:
    """(tokens, trailing whitespace)."""
    out, ws, i = [], "", 0
    while i < len(src):
        m = _TOK.match(src, i)
        if m is None:                       # should not happen: the last alternative matches any non-space
            raise ValueError(f"cannot tokenise at {i}: {src[i:i + 20]!r}")
        if m.lastgroup in ("ws", "comment"):
            ws += m.group()
        else:
            out.append(Tok(m.group(), m.lastgroup, ws)); ws = ""
        i = m.end()
    return out, ws


def render(toks: List[Tok], tail: str = "") -> str:
    return "".join(t.ws + t.text for t in toks) + tail


def depths(toks: List[Tok]) -> List[int]:
    """Bracket depth of every token (an opening bracket has the depth outside it, as has its closing bracket)."""
    d, out = 0, []
    for t in toks:
        if t.kind == "op" and t.text in CLOSE:
            d -= 1
        out.append(d)
        if t.kind == "op" and t.text in OPEN:
            d += 1
    return out


@dataclass
class Binder:
    lo: int
    hi: int                      # token indices of the opening and closing bracket
    bracket: str
    names: List[str]
    type_lo: int                 # first token of the type (hi if there is none)
    is_hyp: bool


@dataclass
class Statement:
    toks: List[Tok]
    tail: str
    name: str
    binders: List[Binder]
    colon: int                   # index of the ':' that starts the conclusion
    concl_lo: int
    concl_hi: int                # inclusive
    end_lo: int                  # first token of the ':= ...' suffix (len(toks) if absent)
    depth: List[int] = field(default_factory=list)

    @property
    def hyps(self) -> List[Binder]:
        return [b for b in self.binders if b.is_hyp]

    @property
    def vars(self) -> List[Binder]:
        return [b for b in self.binders if not b.is_hyp and b.bracket != "["]

    def type_of(self, b: Binder) -> str:
        return render(self.toks[b.type_lo:b.hi]).strip()

    def text(self) -> str:
        return render(self.toks, self.tail)


class ParseError(ValueError):
    pass


def _is_prop(toks: List[Tok]) -> bool:
    # an arrow alone does not make a proposition: (f : ℕ → ℕ) is a variable
    return any((t.kind == "op" and (t.text in RELATIONS or t.text in ("∧", "∨", "↔", "<->") or t.text in QUANT or t.text == "¬")) for t in toks) or \
        any(t.kind == "ident" and re.match(r"(Nat\.)?(Prime|Even|Odd|Coprime|IsCoprime|Irrational|Injective|Surjective|Bijective|StrictMono|Monotone|IsLeast|IsGreatest|Continuous)\b|.*\.(Prime|Coprime|Injective|Surjective|Bijective)$", t.text) for t in toks)


def parse(src: str) -> Statement:
    toks, tail = tokenize(src)
    dep = depths(toks)
    try:
        i = next(k for k, t in enumerate(toks) if t.text in ("theorem", "lemma"))
    except StopIteration:
        raise ParseError("no theorem keyword")
    if i + 1 >= len(toks):
        raise ParseError("no name")
    name, j, base = toks[i + 1].text, i + 2, dep[i]
    binders: List[Binder] = []
    while j < len(toks) and toks[j].kind == "op" and toks[j].text in OPEN:
        k = next((k for k in range(j + 1, len(toks)) if dep[k] == dep[j] and toks[k].text in CLOSE), None)
        if k is None:
            raise ParseError("unbalanced binder")
        colon = next((c for c in range(j + 1, k) if dep[c] == dep[j] + 1 and toks[c].text == ":"), None)
        names = [t.text for t in toks[j + 1:(colon if colon is not None else k)] if t.kind == "ident"]
        tlo = colon + 1 if colon is not None else k
        is_hyp = toks[j].text == "(" and colon is not None and _is_prop(toks[tlo:k])
        binders.append(Binder(j, k, toks[j].text, names, tlo, is_hyp))
        j = k + 1
    if j >= len(toks) or toks[j].text != ":":
        raise ParseError("no conclusion")
    # The statement ends at the first top-level ':=' that opens the proof (':= by', ':= sorry', ...).  Taking the
    # *last* one is wrong for a text that carries a proof: 'have h : T := by ...' inside it is at depth 0 as well
    # (bug found 2026-12-03: every prover proof was discarded).  A ':=' inside the conclusion ('let x := 1; ...') is
    # skipped because it is not followed by a proof opener, unless it is the only one.
    seps = [k for k in range(j + 1, len(toks)) if toks[k].text == ":=" and dep[k] == base]
    end = next((k for k in seps if k + 1 >= len(toks) or toks[k + 1].text in ("by", "sorry", "fun", "⟨", "by_contra")), seps[0] if seps else len(toks))
    if end - 1 < j + 1:
        raise ParseError("empty conclusion")
    return Statement(toks, tail, name, binders, j, j + 1, end - 1, end, dep)


# ----------------------------------------------------------------------------------------------- proposition structure
@dataclass
class Atom:
    lo: int
    hi: int                      # inclusive token span
    relations: List[int]         # indices of relation tokens at the atom's own depth


def _strip_parens(st: Statement, lo: int, hi: int) -> Tuple[int, int]:
    while lo < hi and st.toks[lo].text == "(" and st.toks[hi].text == ")" and st.depth[lo] == st.depth[hi] and \
            all(st.depth[k] > st.depth[lo] for k in range(lo + 1, hi)):
        lo, hi = lo + 1, hi - 1
    return lo, hi


def split_top(st: Statement, lo: int, hi: int, seps) -> List[Tuple[int, int, Optional[int]]]:
    """Split [lo, hi] at tokens in ``seps`` that sit at the span's own depth: [(part_lo, part_hi, index of the
    separator that follows it or None)]."""
    d, out, start = st.depth[lo], [], lo
    for k in range(lo, hi + 1):
        if st.depth[k] == d and st.toks[k].kind == "op" and st.toks[k].text in seps:
            out.append((start, k - 1, k)); start = k + 1
    out.append((start, hi, None))
    return [p for p in out if p[0] <= p[1]]


def quant_body(st: Statement, lo: int, hi: int) -> Optional[int]:
    """For a span that starts with a quantifier: the index of the ',' that ends its binder block."""
    d = st.depth[lo]
    return next((k for k in range(lo + 1, hi + 1) if st.depth[k] == d and st.toks[k].text == ","), None)


def atoms(st: Statement, lo: int, hi: int) -> List[Atom]:
    """Atomic propositions inside [lo, hi], descending through connectives, quantifiers, negations and parentheses."""
    lo, hi = _strip_parens(st, lo, hi)
    if lo > hi:
        return []
    t = st.toks[lo]
    if t.kind == "op" and t.text in QUANT:
        c = quant_body(st, lo, hi)
        return atoms(st, c + 1, hi) if c is not None else []
    for seps in ({"→", "->", "↔", "<->"}, {"∨"}, {"∧"}):
        parts = split_top(st, lo, hi, seps)
        if len(parts) > 1:
            return [a for p in parts for a in atoms(st, p[0], p[1])]
    if t.kind == "op" and t.text == "¬":
        return atoms(st, lo + 1, hi)
    d = st.depth[lo]
    return [Atom(lo, hi, [k for k in range(lo, hi + 1) if st.depth[k] == d and st.toks[k].kind == "op" and st.toks[k].text in RELATIONS])]


def is_binary_minus(st: Statement, k: int) -> bool:
    if st.toks[k].text != "-" or k == 0:
        return False
    p = st.toks[k - 1]
    return p.kind in ("num", "ident") or (p.kind == "op" and p.text in CLOSE)


def replace_span(toks: List[Tok], lo: int, hi: int, new: List[Tok]) -> List[Tok]:
    """Tokens with [lo, hi] replaced by ``new``; the first new token inherits the whitespace of the replaced span."""
    new = [t.copy() for t in new]
    if new:
        new[0].ws = toks[lo].ws
    return toks[:lo] + new + toks[hi + 1:]


def swap_spans(toks: List[Tok], a: Tuple[int, int], b: Tuple[int, int]) -> List[Tok]:
    """Exchange two disjoint spans (a before b), each keeping the leading whitespace of the position it moves to."""
    A, B = [t.copy() for t in toks[a[0]:a[1] + 1]], [t.copy() for t in toks[b[0]:b[1] + 1]]
    wa, wb = A[0].ws, B[0].ws
    A[0].ws, B[0].ws = wb, wa
    return toks[:a[0]] + B + toks[a[1] + 1:b[0]] + A + toks[b[1] + 1:]


def lex(text: str) -> List[Tok]:
    """Tokens for a new fragment (first token gets one leading space unless the fragment says otherwise)."""
    toks, _ = tokenize(text)
    return toks
