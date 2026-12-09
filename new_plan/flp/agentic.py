"""Agentic proof search with Claude Code (``claude -p``).

For each open goal the script asks for a proof *body*, attaches it to our statement text, compiles it, and on
failure sends Lean's errors back, for up to ``rounds`` rounds; ``attempts`` independent conversations per goal.
For a perturbed statement the model may choose to prove the statement or its negation (it says which).

Nothing the model writes is trusted: the guard (``flp/guard.py``) rejects any text that restates a different
statement or contains forbidden constructs, and a proof counts only if Lean accepts our statement with that body and
lists the three standard axioms.  The model runs without tools; the loop is ours.

Proofs go to proofs.json under the same keys as every other source (``<id>|P``, ``<pid>|P'``, ``<pid>|neg``), with
``source: claude-code``; every call is logged with its cost in ``agentic_log.jsonl``.
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

from flp import guard
from flp import validation as V
from flp.build import _lid, _proofs, env, rj, root
from flp.lean import Decl, run_file

log = logging.getLogger("flp")
SYSTEM = ("You are an expert Lean 4 prover working with a recent Mathlib (Lean 4.33, 2026). You answer with Lean code only when asked for a proof. "
          "You never change, restate, weaken or strengthen the statement you are given, and you never use sorry, admit, axioms or native_decide.")
ASK_PROVE = """Prove this Lean 4 theorem. The file starts with:

```lean
import Mathlib
import Aesop
set_option maxHeartbeats 400000
open BigOperators Real Nat Topology Rat
```

```lean
{sig} := by
  sorry
```

Reply with ONLY the tactic proof that replaces `sorry`, in one ```lean code block, starting after `:= by`. Do not repeat the theorem statement. Do not define helper lemmas outside the proof (use `have` inside it)."""
ASK_DECIDE = """Decide this Lean 4 statement: it may be true or false. The file starts with:

```lean
import Mathlib
import Aesop
set_option maxHeartbeats 400000
open BigOperators Real Nat Topology Rat
```

Statement A:
```lean
{sig} := by
  sorry
```

Its negation B:
```lean
{neg} := by
  sorry
```

Prove whichever of A or B is true. First line of your reply: `TARGET: A` or `TARGET: B`. Then ONLY the tactic proof that replaces `sorry` for that target, in one ```lean code block. Do not repeat the statement. Do not define helper lemmas outside the proof."""
RETRY = """Lean rejected that proof of {which}. Errors:

{errors}

Your previous proof body was:
```lean
{body}
```

Send a corrected proof in the same format{target_note}."""
_BLOCK = re.compile(r"```(?:lean4?|Lean4?)?\s*\n([\s\S]*?)```")
_lock = threading.Lock()


def call_claude(prompt: str, model: Optional[str], timeout: int) -> Tuple[str, float]:
    cmd = ["claude", "-p", prompt, "--output-format", "json", "--tools", "", "--system-prompt", SYSTEM]
    if model:
        cmd += ["--model", model]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd="/tmp", stdin=subprocess.DEVNULL)
        j = json.loads(r.stdout)
        return j.get("result") or "", float(j.get("total_cost_usd") or 0.0)
    except Exception as e:                                     # timeout, bad JSON, CLI error: a failed attempt, not a crash
        return f"__error__ {type(e).__name__}", 0.0


def extract_body(reply: str) -> Optional[str]:
    m = _BLOCK.findall(reply)
    if not m:
        return None
    body = m[-1]
    b = V.proof_body(body) if re.search(r"(?m)^\s*(theorem|lemma)\b", body) else None     # a full theorem came back
    if b is not None:
        return b
    body = re.sub(r"^\s*:=\s*by\s*\n?", "", body)
    return body if body.strip() else None


def solve(goal: dict, cfg: dict) -> dict:
    """goal: key, statement (ours), decide (bool).  Returns {key, proved: None|'P'|'neg', body, log}."""
    ac, e = cfg["agentic"], env(cfg)
    sig, neg = V.sig_named(goal["statement"], "target_A"), V.neg_sig(goal["statement"], "target_B")
    out = {"key": goal["key"], "proved": None, "body": None, "calls": 0, "cost": 0.0, "guard": [], "rounds": []}
    for attempt in range(int(ac["attempts"])):
        prompt = (ASK_DECIDE.format(sig=sig, neg=neg) if goal["decide"] else ASK_PROVE.format(sig=sig))
        for rnd in range(int(ac["rounds"])):
            reply, cost = call_claude(prompt, ac.get("model"), int(ac["timeout"]))
            out["calls"] += 1; out["cost"] += cost
            target = "B" if (goal["decide"] and re.search(r"TARGET:\s*B", reply)) else "A"
            body = extract_body(reply)
            if body is None:
                out["rounds"].append({"attempt": attempt, "round": rnd, "status": "call_failed" if reply.startswith("__error__") or cost == 0 else "no_proof_in_reply", "reply_head": reply[:120]}); break
            ours = (sig if target == "A" else neg)
            ok, why = guard.check(ours + " := by sorry", "\n".join(_BLOCK.findall(reply)), body)
            if not ok:
                out["guard"].append(why); out["rounds"].append({"attempt": attempt, "round": rnd, "status": "guard", "why": why})
                prompt = (ASK_DECIDE.format(sig=sig, neg=neg) if goal["decide"] else ASK_PROVE.format(sig=sig)) + \
                    f"\n\nYour previous reply was rejected by an automatic check ({', '.join(why)}). Reply with the proof body only, for the statement exactly as given."
                continue
            name = _lid(goal["key"] + target + str(attempt) + str(rnd))
            decl = Decl(name, f"{(V.sig_named(goal['statement'], name) if target == 'A' else V.neg_sig(goal['statement'], name))} := by\n{V._indent(body)}", V.AUTO)
            res = run_file(e, [decl])[0]
            if res.accepted and set(res.axioms) <= V.STD_AXIOMS:
                out.update(proved="P" if target == "A" else "neg", body=body)
                out["rounds"].append({"attempt": attempt, "round": rnd, "status": "proved", "target": target})
                return out
            errs = "\n".join(x[:600] for x in res.errors[:4]) or ("the proof still contains sorry or uses a non-standard axiom" if res.present else "Lean timed out or produced no result")
            out["rounds"].append({"attempt": attempt, "round": rnd, "status": "lean_rejected", "target": target, "error": errs[:300]})
            prompt = (ASK_DECIDE.format(sig=sig, neg=neg) if goal["decide"] else ASK_PROVE.format(sig=sig)) + "\n\n" + \
                RETRY.format(which="statement " + target if goal["decide"] else "the theorem", errors=errs, body=body,
                             target_note=" (you may switch target if you now think the other one is true; keep the TARGET line)" if goal["decide"] else "")
    return out


def goals(cfg: dict, which: str) -> List[dict]:
    R, proofs = root(cfg), _proofs(root(cfg))
    origs = {o["example_id"]: o for o in rj(R / "originals.jsonl") if o.get("elaboration_status") == "success"}
    out = []
    if which in ("originals", "all"):
        out += [{"key": f"{i}|P", "statement": o["lean_statement"], "decide": False} for i, o in origs.items() if f"{i}|P" not in proofs]
    if which in ("perturbed", "all"):
        for c in rj(R / "candidates.jsonl"):
            pid = c["perturbation_id"]
            if cfg["taxonomy"].get("only") and c["taxonomy"] not in cfg["taxonomy"]["only"]:
                continue
            if c.get("elaboration_status") != "success" or c["example_id"] not in origs or c["taxonomy"] == "EQ" or f"{pid}|P'" in proofs or f"{pid}|neg" in proofs:
                continue
            if f"{c['example_id']}|P" not in proofs:
                continue                                   # without a proof of the original neither certificate can be completed
            out.append({"key": pid, "statement": c["perturbed_lean"], "decide": True})
    return out


def run(cfg: dict, which: str = "originals", limit: Optional[int] = None) -> dict:
    R, ac = root(cfg), cfg["agentic"]
    todo = goals(cfg, which)
    done = {json.loads(l)["key"] for l in (R / "agentic_log.jsonl").read_text().splitlines()} if (R / "agentic_log.jsonl").exists() else set()
    todo = [g for g in todo if g["key"] not in done][: limit or None]
    spent, n_ok, budget = 0.0, 0, float(ac["max_usd"])

    def work(g):
        nonlocal spent, n_ok
        if spent >= budget:
            return None
        r = solve(g, cfg)
        with _lock:
            spent += r["cost"]
            with open(R / "agentic_log.jsonl", "a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if r["proved"]:
                n_ok += 1
                proofs = _proofs(R)
                key = g["key"] if not g["decide"] else f"{g['key']}|{'P_' if r['proved'] == 'P' else 'neg'}".replace("P_", "P'")
                proofs.setdefault(key, {"proof": r["body"], "source": f"claude-code ({ac.get('model') or 'default model'}), checked by Lean"})
                (R / "proofs.json").write_text(json.dumps(proofs, ensure_ascii=False))
        return r
    with ThreadPoolExecutor(max_workers=int(ac["concurrency"])) as ex:
        res = [r for r in ex.map(work, todo) if r]
    return {"goals": len(todo), "attempted": len(res), "proved": n_ok, "spent_usd": round(spent, 2), "calls": sum(r["calls"] for r in res),
            "guard_rejections": sum(len(r["guard"]) for r in res), "stopped_on_budget": spent >= budget}
