"""Running Lean.  One file per batch of declarations; a declaration counts as accepted only on positive evidence:
Lean lists its axioms (``#print axioms``), the list has no ``sorryAx``, and no error message falls inside its lines.
(Lean can recover from an error and still add a declaration, so the absence of ``sorry`` alone is not enough.)

The toolchain binary is called directly with ``LEAN_PATH`` set - never ``lake`` - because the Mathlib build is a
shared, read-only project.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HEADER = "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 400000\n\nopen BigOperators Real Nat Topology Rat\n"
_AX = re.compile(r"'([A-Za-z_0-9.']+)' (depends on axioms: \[([^\]]*)\]|does not depend on any axioms)")
_MSG = re.compile(r"^[^\n:]*\.lean:(\d+):(\d+): (error|warning)(?:\([^)]*\))?: (.*?)(?=^[^\n:]*\.lean:\d+:\d+: |\Z)", re.M | re.S)
PARSE_ERR = re.compile(r"unexpected token|expected (?:term|command|token|'|\")|unexpected end of input|unterminated|expected ';' or line break")


@dataclass
class Env:
    project_dir: str
    tmp_dir: str
    timeout: int = 900

    def binary(self) -> str:
        tc = (Path(self.project_dir) / "lean-toolchain").read_text().strip()
        return str(Path.home() / ".elan" / "toolchains" / tc.replace("/", "--").replace(":", "---") / "bin" / "lean")

    def lean_path(self) -> str:
        p = Path(self.project_dir)
        dirs = [p / ".lake" / "build" / "lib" / "lean"] + sorted((p / ".lake" / "packages").glob("*/.lake/build/lib/lean"))
        return ":".join(str(d) for d in dirs if d.exists())

    def versions(self) -> dict:
        man = Path(self.project_dir) / "lake-manifest.json"
        mathlib = None
        if man.exists():
            import json
            mathlib = next((p.get("rev") for p in json.loads(man.read_text()).get("packages", []) if p.get("name") == "mathlib"), None)
        return {"lean": (Path(self.project_dir) / "lean-toolchain").read_text().strip(), "mathlib_rev": mathlib, "project_dir": self.project_dir}


@dataclass
class Decl:
    name: str
    text: str                    # a complete declaration (theorem ... := proof); ``name`` must be its declared name
    options: str = ""            # e.g. "set_option autoImplicit false in"


@dataclass
class Result:
    accepted: bool = False       # in the environment, no sorry, no error in its lines
    present: bool = False        # in the environment at all
    uses_sorry: bool = False
    errors: List[str] = field(default_factory=list)
    axioms: List[str] = field(default_factory=list)
    status: str = "undetermined"     # ok | parse_failed | elaboration_failed | undetermined (timeout / crash)


def run_file(env: Env, decls: List[Decl], header: str = HEADER) -> List[Result]:
    lines, ranges = header.rstrip("\n").split("\n") + [""], []
    for d in decls:
        body = ((d.options + "\n") if d.options else "") + d.text.rstrip()
        lo = len(lines) + 1
        lines += body.split("\n")
        lines.append(f"#print axioms {d.name}")
        ranges.append((lo, len(lines)))
        lines.append("")
    Path(env.tmp_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, dir=env.tmp_dir) as f:
        f.write("\n".join(lines) + "\n"); path = f.name
    try:
        r = subprocess.run([env.binary(), "-DmaxErrors=100000", path], cwd=env.tmp_dir, env={**os.environ, "LEAN_PATH": env.lean_path()},
                           capture_output=True, text=True, timeout=env.timeout)
        text = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return [Result() for _ in decls]
    finally:
        Path(path).unlink(missing_ok=True)
    msgs = [(int(m.group(1)), m.group(3), m.group(4).strip()) for m in _MSG.finditer(text)]
    hdr_lines = len(header.rstrip("\n").split("\n"))
    if any(l <= hdr_lines and k == "error" for l, k, _ in msgs):
        return [Result(errors=["header failed"]) for _ in decls]
    ax = {m.group(1): [a.strip() for a in (m.group(3) or "").replace("\n", " ").split(",") if a.strip()] for m in _AX.finditer(text)}
    out = []
    for d, (lo, hi) in zip(decls, ranges):
        errs = [m for l, k, m in msgs if k == "error" and lo <= l <= hi]
        present = d.name in ax
        sorry = present and "sorryAx" in ax[d.name]
        res = Result(present and not sorry and not errs, present, sorry, [e[:400] for e in errs], ax.get(d.name, []))
        res.status = "ok" if res.accepted or (present and not errs) else "parse_failed" if any(PARSE_ERR.search(e) for e in errs) else "elaboration_failed"
        out.append(res)
    return out


def _job(args):
    env, decls, header = args
    return run_file(env, decls, header)


def run_many(env: Env, decls: List[Decl], header: str = HEADER, batch: int = 8, workers: int = 32) -> List[Result]:
    chunks = [decls[i:i + batch] for i in range(0, len(decls), batch)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_job, [(env, c, header) for c in chunks]))
    return [r for c in res for r in c]


def rename(statement: str, name: str) -> str:
    return re.sub(r"\b(theorem|lemma)\s+\S+", f"theorem {name}", statement, count=1)


def strip_proof(statement: str) -> str:
    """``theorem NAME binders : type`` without ``:= ...``."""
    from flp.lean_syntax import parse, render
    st = parse(statement)
    return render(st.toks[:st.end_lo]).rstrip()


def closed_form(statement: str) -> str:
    """The proposition a statement asserts, as a term: ``∀ binders, type``."""
    from flp.lean_syntax import parse, render
    st = parse(statement)
    binders = " ".join(render(st.toks[b.lo:b.hi + 1]).strip() for b in st.binders)
    typ = render(st.toks[st.concl_lo:st.concl_hi + 1]).strip()
    return f"∀ {binders}, {typ}" if binders else typ
