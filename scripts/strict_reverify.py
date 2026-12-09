"""Re-verify Proved / Refuted verdicts of our own prover runs with the strict checker
(``lean.verify_proofs_strict``).  The original checker accepted (a) candidates that restate the theorem without a
proof, because the resulting parse error lands after the candidate's own lines, and (b) candidates that close the
goal with an earlier failed candidate of the same file.

For every prover dir given, the statements whose verdict is Proved or Refuted are re-decided from their own
candidates (deduplicated across dirs by (key, kind, code)).  TC_Fail and Unknown are kept: the strict check can
only remove passes.  Writes ``verified_strict.json`` beside each ``verified.json`` and a summary; with --apply the
original is kept as ``verified_lenient.json`` and ``verified.json`` is replaced.

    python scripts/strict_reverify.py runs/af_ctx/ext_bench_holdout/prove ... [--apply]
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leansteer.analysis import lean  # noqa: E402
from leansteer.run.prove import extract_candidate, read_candidates  # noqa: E402

PROJECT = "/scratch/datasets/lean-stockfish/mathlib"
log = logging.getLogger("strict")


def _chunk(codes):
    return lean.verify_proofs_strict(codes, PROJECT, 900, batch=len(codes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+"); ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    jobs = {}                      # (key, kind, code) -> None
    per_dir = {}
    for d in map(Path, a.dirs):
        src = d / ("verified_lenient.json" if (d / "verified_lenient.json").exists() else "verified.json")
        ver = json.loads(src.read_text()); stmts = json.loads((d / "statements.json").read_text())
        want = {k for k, v in ver.items() if v["verdict"] in ("Proved", "Refuted")}
        cands = defaultdict(list)
        for c in read_candidates(d):
            if c["key"] not in want or c["key"] not in stmts:
                continue
            s = stmts[c["key"]]; target = s["statement"] if c["kind"] == "dir" else s["negation"]
            if not target:
                continue
            for r in c["responses"]:
                code = extract_candidate(r, target)
                if code:
                    cands[(c["key"], c["kind"])].append(code); jobs[(c["key"], c["kind"], code)] = None
        per_dir[d] = (ver, want, cands)
        log.info("%s: %d Proved/Refuted statements, %d candidate lists", d, len(want), len(cands))
    todo = list(jobs)
    log.info("strict-checking %d distinct candidates", len(todo))
    chunks = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    with ProcessPoolExecutor(a.workers) as ex:
        for n, (grp, res) in enumerate(zip(chunks, ex.map(_chunk, [[t[2] for t in g] for g in chunks]))):
            for t, ok in zip(grp, res):
                jobs[t] = ok
            if n % 200 == 0:
                log.info("%d/%d chunks", n, len(chunks))
    summary = {}
    for d, (ver, want, cands) in per_dir.items():
        new, flips = {}, defaultdict(int)
        for k, v in ver.items():
            v2 = dict(v)
            if k in want:
                dp = [jobs[(k, "dir", c)] for c in cands.get((k, "dir"), [])]
                ng = [jobs[(k, "neg", c)] for c in cands.get((k, "neg"), [])]
                if any(x is None for x in dp + ng) and not any(dp) and not any(ng):
                    v2["strict_undetermined"] = True   # a Lean timeout: keep the old verdict
                else:
                    v2["verdict"] = "Proved" if any(dp) else "Refuted" if any(ng) else "Unknown"
                    v2["dir_pass"], v2["neg_pass"] = sum(x is True for x in dp), sum(x is True for x in ng)
                if v2["verdict"] != v["verdict"]:
                    flips[f"{v['verdict']}->{v2['verdict']}"] += 1
            new[k] = v2
        (d / "verified_strict.json").write_text(json.dumps(new))
        summary[str(d)] = {"n_proved_refuted": len(want), "flips": dict(flips)}
        log.info("%s: %s", d, dict(flips))
        if a.apply:
            if not (d / "verified_lenient.json").exists():
                shutil.copy(d / "verified.json", d / "verified_lenient.json")
            (d / "verified.json").write_text(json.dumps(new))
    Path("/scratch/users/iacopog/leansteer/runs/af_ctx/strict_reverify_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
