"""External step datasets for the generalization check (point 6).

``prm800k``  PRM800K phase-2 test set (openai/prm800k): every rated completion
             of every step (chosen and alternative), rating +1 = true step,
             -1 = false step, restricted to mathematical statements (contains a
             digit, an operator, LaTeX or a fraction; not an "# Answer" line;
             15-300 characters).  Balanced sample of ``n_per_class`` per class,
             whole problems kept together.
``minif2f``  miniF2F (cat-searcher/minif2f-lean4, valid + test): the informal
             statement (true) and its LLM corruption produced with the
             benchmark's own adversary prompt (scripts/perturb_minif2f.py).

Both yield the same frame as the benchmark loader: uid, problem_id, node_id,
step_content, is_perturbed (= false step), subset, plus ``truth`` (1 true / 0
false).  Verdicts come later from our own prover pass (``ext-prove-*``).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from leansteer import config

EXT_ROOT = Path(config.SCRATCH_ROOT) / "external"
_MATHY = re.compile(r"[=<>]|\$|\\frac|\d")


def _pid(problem: str) -> str:
    return "prm-" + hashlib.sha1(problem.strip().encode()).hexdigest()[:10]


def load_prm800k(n_per_class: int = 800, seed: int = 0, path: Optional[Path] = None, per_problem: int = 4) -> pd.DataFrame:
    path = path or EXT_ROOT / "prm800k" / "phase2_test.jsonl"
    rows = []
    seen = set()
    for line in path.read_text().splitlines():
        r = json.loads(line)
        pid = _pid(r["question"]["problem"])
        for i, s in enumerate(r["label"]["steps"]):
            for j, c in enumerate(s["completions"]):
                t = (c.get("text") or "").strip(); rt = c.get("rating")
                if rt not in (1, -1) or t.startswith("# Answer") or not (15 <= len(t) <= 300) or not _MATHY.search(t):
                    continue
                key = (pid, t)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"problem_id": pid, "node_id": f"step_{i}_{j}", "step_content": t, "is_perturbed": rt == -1,
                             "truth": int(rt == 1), "subset": "prm800k", "problem": r["question"]["problem"]})
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    # problem-grouped balanced sample: shuffle problems, take rows until both classes are filled
    pids = np.array(df.problem_id.unique()); rng.shuffle(pids)
    keep, n_true, n_false = [], 0, 0
    for p in pids:   # at most ``per_problem`` rows per class and problem, so the sample spans many problems
        g = df[df.problem_id == p]
        t, f = g[g.truth == 1].head(per_problem), g[g.truth == 0].head(per_problem)
        take_t = t.head(max(0, min(len(t), n_per_class - n_true))); take_f = f.head(max(0, min(len(f), n_per_class - n_false)))
        keep += [take_t, take_f]; n_true += len(take_t); n_false += len(take_f)
        if n_true >= n_per_class and n_false >= n_per_class:
            break
    out = pd.concat(keep).reset_index(drop=True)
    out["uid"] = [f"prm|{p}|{n}|{int(x)}" for p, n, x in zip(out.problem_id, out.node_id, out.is_perturbed)]
    return out


def load_prm800k_claims(n_per_class: int = 800, seed: int = 0, path: Optional[Path] = None, per_problem: int = 4) -> pd.DataFrame:
    """PRM800K steps whose rating agrees with an LLM judge's claim verdict
    (scripts/judge_prm800k.py): true = rated +1 and judged TRUE_CLAIM, false =
    rated -1 and judged FALSE_CLAIM.  Steps the judge calls NO_CLAIM (strategy,
    restatement) are excluded, so a false step here is a false proposition."""
    path = path or EXT_ROOT / "prm800k" / "judged.jsonl"
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if (r["rating"], r["judgement"]) not in ((1, "TRUE_CLAIM"), (-1, "FALSE_CLAIM")):
            continue
        rows.append({"problem_id": r["problem_id"], "node_id": r["node_id"], "step_content": r["text"], "is_perturbed": r["rating"] == -1,
                     "truth": int(r["rating"] == 1), "subset": "prm800k_claims", "problem": r["problem"]})
    df = pd.DataFrame(rows)
    return _balanced_by_problem(df, n_per_class, seed, per_problem, "prmc")


def _balanced_by_problem(df: pd.DataFrame, n_per_class: int, seed: int, per_problem: int, tag: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pids = np.array(df.problem_id.unique()); rng.shuffle(pids)
    keep, n_true, n_false = [], 0, 0
    for p in pids:
        g = df[df.problem_id == p]
        t, f = g[g.truth == 1].head(per_problem), g[g.truth == 0].head(per_problem)
        take_t = t.head(max(0, min(len(t), n_per_class - n_true))); take_f = f.head(max(0, min(len(f), n_per_class - n_false)))
        keep += [take_t, take_f]; n_true += len(take_t); n_false += len(take_f)
        if n_true >= n_per_class and n_false >= n_per_class:
            break
    out = pd.concat(keep).reset_index(drop=True)
    out["uid"] = [f"{tag}|{p}|{n}|{int(x)}" for p, n, x in zip(out.problem_id, out.node_id, out.is_perturbed)]
    return out


def load_minif2f(path: Optional[Path] = None, tag: str = "m2f") -> pd.DataFrame:
    path = path or EXT_ROOT / "minif2f" / "perturbed.jsonl"
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        rows.append({"problem_id": r["id"], "node_id": "stmt", "step_content": r["informal"], "is_perturbed": False, "truth": 1,
                     "subset": f"minif2f-{r['split']}", "problem": r["informal"]})
        if r.get("perturbed"):
            rows.append({"problem_id": r["id"], "node_id": "stmt", "step_content": r["perturbed"], "is_perturbed": True, "truth": 0,
                         "subset": f"minif2f-{r['split']}", "problem": r["informal"]})
    out = pd.DataFrame(rows)
    out["uid"] = [f"{tag}|{p}|{n}|{int(x)}" for p, n, x in zip(out.problem_id, out.node_id, out.is_perturbed)]
    return out


def prm800k_prefixes(path: Optional[Path] = None, last: int = 6) -> dict:
    """(problem_id, node_id) -> the solution's previously chosen steps (at most
    ``last``), i.e. the premises a PRM800K step was written after."""
    path = path or EXT_ROOT / "prm800k" / "phase2_test.jsonl"
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        pid = _pid(r["question"]["problem"])
        chosen: list = []
        for i, s in enumerate(r["label"]["steps"]):
            for j, _ in enumerate(s["completions"]):
                out.setdefault((pid, f"step_{i}_{j}"), list(chosen[-last:]))
            idx = s.get("chosen_completion")
            if idx is not None and idx < len(s["completions"]):
                t = (s["completions"][idx].get("text") or "").strip()
                if t:
                    chosen.append(t)
    return out


def add_context(df: pd.DataFrame, name: str, max_chars: int = 3500) -> pd.DataFrame:
    """``context`` / ``informal`` columns in the benchmark's format.  PRM800K
    steps get the problem statement plus the previously chosen solution steps
    (oldest steps dropped to stay under the benchmark's prompt cap); miniF2F
    and Lean-Workbook statements are self-contained, so their prompt is the
    bare statement, as the benchmark does for parentless nodes."""
    from leansteer.data.faithform import contextualize
    df = df.copy()
    if name.startswith("prm800k"):
        pre = prm800k_prefixes()
        ctxs = []
        for r in df.itertuples():
            steps = [" ".join(t.split()) for t in pre.get((r.problem_id, r.node_id), [])]
            ctx = [" ".join(str(r.problem).split())] + steps
            while len(ctx) > 1 and len(contextualize(r.step_content, ctx)) > max_chars:
                ctx.pop(1)
            ctxs.append(ctx)
        df["context"] = ctxs
    elif name.startswith("processbench"):
        ctxs = []
        for r in df.itertuples():
            ctx = [" ".join(str(r.problem).split())] + [" ".join(t.split()) for t in r.prefix]
            while len(ctx) > 1 and len(contextualize(r.step_content, ctx)) > max_chars:
                ctx.pop(1)
            ctxs.append(ctx)
        df["context"] = ctxs
    else:
        df["context"] = [[] for _ in range(len(df))]
    df["informal"] = [contextualize(s, c) for s, c in zip(df.step_content, df.context)]
    return df


def load_processbench_err(n_per_class: int = 800, seed: int = 0, min_chars: int = 20, max_chars: int = 600) -> pd.DataFrame:
    """Natural errors in ProcessBench solutions (Qwen/ProcessBench, human-annotated earliest erroneous paragraph).

    FaithformBench was built from ProcessBench's all-correct traces, so the erroneous traces used here are disjoint
    from every benchmark problem.  False step = the paragraph the annotators marked as the earliest error.  True step
    = a paragraph at the *same position* in another erroneous trace of the same subset whose first error comes later,
    the one closest in length (so neither position in the solution nor length separates the classes).  No language model is involved in the labels or in
    the selection.  A "step" here is a solution paragraph, longer than the benchmark's atomic steps."""
    import ast
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("Qwen/ProcessBench", repo_type="dataset", local_files_only=True))
    cases = []
    for f in sorted(root.glob("*.json")):
        for r in json.loads(f.read_text()):
            steps = r["steps"] if isinstance(r["steps"], list) else ast.literal_eval(r["steps"])
            lab = int(r["label"])
            if lab >= 0 and lab < len(steps):
                cases.append({"id": r["id"], "subset": r["id"].rsplit("-", 1)[0], "problem": r["problem"], "steps": [str(x).strip() for x in steps], "label": lab})
    ok = lambda t: min_chars <= len(t) <= max_chars and bool(_MATHY.search(t))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cases))
    false_rows, pool = [], {}
    for i in order:
        c = cases[i]
        for j in range(c["label"]):                      # paragraphs before the earliest error are correct
            if ok(c["steps"][j]):
                pool.setdefault((c["subset"], j), []).append((c["id"], j))
    used = set()
    rows = []
    lens = {(c["id"], j): c["steps"][j] for c in cases for j in range(c["label"])}
    for i in order:
        c = cases[i]; j = c["label"]
        if len(false_rows) >= n_per_class or not ok(c["steps"][j]):
            continue
        cand = [x for x in pool.get((c["subset"], j), []) if x[0] != c["id"] and x not in used]
        if not cand:
            continue
        # closest in length among the same-position candidates (errors sit in longer paragraphs; do not let length
        # separate the classes), ties broken at random
        L = len(c["steps"][j]); by_id_len = [abs(len(lens[x]) - L) for x in cand]
        best = min(by_id_len); ties = [x for x, d_ in zip(cand, by_id_len) if d_ <= best + 10]
        t = ties[int(rng.integers(len(ties)))]; used.add(t)
        false_rows.append((c["id"], j)); rows.append((c["id"], j, False)); rows.append((t[0], t[1], True))
    by_id = {c["id"]: c for c in cases}
    out = []
    for cid, j, truth in rows:
        c = by_id[cid]
        out.append({"problem_id": cid, "node_id": f"step_{j}", "step_content": c["steps"][j], "is_perturbed": not truth, "truth": int(truth),
                    "subset": "pb_" + c["subset"], "problem": c["problem"], "prefix": c["steps"][:j]})
    df = pd.DataFrame(out)
    df["uid"] = [f"pbe|{p}|{n}|{int(x)}" for p, n, x in zip(df.problem_id, df.node_id, df.is_perturbed)]
    return df.drop_duplicates("uid").reset_index(drop=True)


def load_external(name: str, cfg: dict) -> pd.DataFrame:
    ec = cfg["external"]
    if name == "prm800k":
        df = load_prm800k(int(ec["prm800k_per_class"]), int(cfg["analysis"]["seed"]))
    elif name == "prm800k_claims":
        df = load_prm800k_claims(int(ec["prm800k_per_class"]), int(cfg["analysis"]["seed"]))
    elif name == "processbench_err":
        df = load_processbench_err(int(ec.get("processbench_per_class", 800)), int(cfg["analysis"]["seed"]))
    elif name == "minif2f":
        df = load_minif2f()
    elif name == "minif2f_ext":   # miniF2F + 1,500 Lean-Workbook statements, all corrupted with the same prompt
        df = load_minif2f(EXT_ROOT / "minif2f_ext" / "perturbed.jsonl", tag="m2fx")
    else:
        raise ValueError(name)
    if cfg.get("limit"):
        df = df.sample(min(int(cfg["limit"]), len(df)), random_state=0).reset_index(drop=True)
    from leansteer.data.faithform import use_context
    if use_context(cfg):
        df = add_context(df, name)
    return df
