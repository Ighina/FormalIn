"""ProcessBench as a verification pipeline (ext_pbpipe), plus the surprisal baseline.

Solutions.  ProcessBench (Qwen/ProcessBench) has 1,179 all-correct and 2,221 erroneous solutions; FaithformBench was
built from all 1,179 correct ones, so:
  * erroneous solutions (disjoint from FaithformBench) are split by problem into ``train`` (half, used only to fit a
    natural-error probe) and ``test`` (a stratified subsample);
  * correct solutions enter only from FaithformBench's *test* problems (never seen by any probe), as raw paragraphs.
Rows are solution paragraphs: in erroneous solutions paragraphs 0..label (before the earliest error: true; the error:
false; later paragraphs are unlabelled and do not affect first-error prediction); in correct solutions every paragraph.

Per autoformalizer (``gpu``): head activations for every row (same anchors as the benchmark store), per-token surprisal
of the step's tokens given the prompt (premises + step), and a greedy formalization of the test rows; the same
surprisal for FaithformBench test rows and the second-recipe rows.  The prover labels the formalizations
(``ext-prove-*`` with ``--ext pbpipe``).  ``eval`` scores ProcessBench first-error F1 for pipelines built from the
prover, the probes, surprisal and text judges (step-level and whole-solution critics).
"""
from __future__ import annotations

import argparse
import ast
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from leansteer import config
from leansteer.data.faithform import contextualize, load_af, prompt_inputs
from leansteer.experiment import load_config, write_json

log = logging.getLogger(__name__)
NAME = "pbpipe"
MODELS = ["goedel", "stepfun", "kimina", "herald"]


def root() -> Path:
    d = config.run_dir("af_ctx") / f"ext_{NAME}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def pb_cases() -> list:
    from huggingface_hub import snapshot_download
    r0 = Path(snapshot_download("Qwen/ProcessBench", repo_type="dataset", local_files_only=True))
    out = []
    for f in sorted(r0.glob("*.json")):
        for r in json.loads(f.read_text()):
            steps = r["steps"] if isinstance(r["steps"], list) else ast.literal_eval(r["steps"])
            out.append({"id": r["id"], "subset": r["id"].rsplit("-", 1)[0], "problem": r["problem"],
                        "steps": [str(x).strip() for x in steps], "label": int(r["label"])})
    return out


def ffb_test_problems(cfg: dict) -> set:
    from leansteer.analysis.sweep import global_split
    probs = None
    for m in MODELS:
        te = {p for p, s in global_split(load_af(models=[m]), cfg).items() if s == "test"}
        probs = te if probs is None else probs & te
    return probs


def _context(problem: str, prefix: list, step: str, max_chars: int = 3500) -> list:
    ctx = [" ".join(problem.split())] + [" ".join(t.split()) for t in prefix]
    while len(ctx) > 1 and len(contextualize(step, ctx)) > max_chars:
        ctx.pop(1)
    return ctx


def build(cfg: dict, n_err_test: int = 500, seed: int = 0) -> Path:
    cases = pb_cases()
    test_probs = ffb_test_problems(cfg)
    rng = np.random.default_rng(seed)
    err = [c for c in cases if 0 <= c["label"] < len(c["steps"])]
    cor = [c for c in cases if c["label"] == -1 and c["id"] in test_probs]
    split = {}
    for sub in sorted({c["subset"] for c in err}):
        ids = [c["id"] for c in err if c["subset"] == sub]
        ids = [ids[i] for i in rng.permutation(len(ids))]
        h = len(ids) // 2
        for i in ids[:h]:
            split[i] = "train"
        pool = ids[h:]
        q = int(round(n_err_test * len(ids) / len(err)))
        for i in pool[:q]:
            split[i] = "test"
    for c in cor:
        split[c["id"]] = "test"
    rows, sols = [], []
    for c in err + cor:
        s = split.get(c["id"])
        if s is None:
            continue
        last = c["label"] if c["label"] >= 0 else len(c["steps"]) - 1
        for j in range(last + 1):
            step = c["steps"][j]
            ctx = _context(c["problem"], c["steps"][:j], step)
            truth = int(c["label"] == -1 or j < c["label"])
            rows.append({"uid": f"pbp|{c['id']}|{j}", "problem_id": c["id"], "node_id": f"para_{j}", "pair": c["id"], "step_idx": j,
                         "subset": c["subset"], "split": s, "step_content": step, "is_perturbed": not truth, "truth": truth,
                         "sol_label": c["label"], "context": ctx, "informal": contextualize(step, ctx)})
        sols.append({"id": c["id"], "subset": c["subset"], "split": s, "label": c["label"], "n_steps": len(c["steps"]),
                     "problem": c["problem"], "steps": c["steps"]})
    df = pd.DataFrame(rows)
    df.to_parquet(root() / "steps.parquet")
    write_json(root() / "solutions.json", sols)
    summ = {"rows": {s: int((df.split == s).sum()) for s in ("train", "test")},
            "rows_false": {s: int(((df.split == s) & (df.truth == 0)).sum()) for s in ("train", "test")},
            "solutions": {s: {"erroneous": sum(1 for x in sols if x["split"] == s and x["label"] >= 0),
                              "correct": sum(1 for x in sols if x["split"] == s and x["label"] == -1)} for s in ("train", "test")},
            "test_by_subset": pd.Series([x["subset"] for x in sols if x["split"] == "test"]).value_counts().to_dict(),
            "step_chars_median": float(df.step_content.str.len().median())}
    write_json(root() / "summary.json", summ)
    log.info("pbpipe: %s", summ)
    return root() / "steps.parquet"


def load_rows() -> pd.DataFrame:
    df = pd.read_parquet(root() / "steps.parquet")
    df["context"] = df.context.map(list)
    df["verdict"] = None
    return df


# --------------------------------------------------------------------------- surprisal
def surprisal(backend, cfg: dict, frame: pd.DataFrame, out: Path, bs: int = 8) -> Path:
    """Per-token negative log-likelihood of the step's tokens under the autoformalizer, reading the same prompt as the
    probe (instruction + premises + step).  Token t is predicted from position t-1; tokens of the step span only.
    Saves mean / max / sum NLL, the mean predictive entropy at those positions, and mean (NLL - entropy)."""
    import torch
    if out.exists():
        return out
    texts = list(prompt_inputs(frame, cfg))
    prompts, spans = [], []
    for step, text in zip(frame.step_content, texts):
        p = backend.prompt(text)
        idx, _ = backend.step_span(p, step)
        prompts.append(p); spans.append([i for i in idx if i >= 1])
    enc = [backend.encode(p) for p in prompts]
    order = np.argsort(-np.asarray([len(e) for e in enc]), kind="stable")
    dec, head = backend.model.get_decoder(), backend.model.get_output_embeddings()
    R = np.full((len(frame), 5), np.nan, dtype=np.float32)
    with torch.no_grad():
        for i0 in range(0, len(order), bs):
            rows = order[i0:i0 + bs]
            ids, mask, Lp = backend._pad([enc[i] for i in rows])
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            h = dec(input_ids=ids.to(backend.device), attention_mask=mask.to(backend.device), position_ids=pos.to(backend.device),
                    use_cache=False).last_hidden_state
            for b, i in enumerate(rows):
                sp = spans[i]
                if not sp:
                    continue
                off = Lp - len(enc[i])
                pp = torch.tensor([off + t - 1 for t in sp], device=h.device)
                tg = torch.tensor([enc[i][t] for t in sp], device=h.device)
                lp = torch.log_softmax(head(h[b, pp]).float(), -1)
                nll = -lp.gather(1, tg[:, None])[:, 0]
                ent = -(lp.exp() * lp).sum(-1)
                R[i] = [nll.mean().item(), nll.max().item(), nll.sum().item(), ent.mean().item(), (nll - ent).mean().item()]
    np.savez(out, uids=np.asarray(frame.uid), feats=R, names=np.asarray(["mean_nll", "max_nll", "sum_nll", "mean_ent", "mean_excess"]))
    log.info("surprisal %s: %d rows (%d without span)", out.name, len(frame), int(np.isnan(R[:, 0]).sum()))
    return out


def bench_test_frame() -> pd.DataFrame:
    jd = config.run_dir("af_ctx") / "judge"
    rows = [json.loads(l) for l in (jd / "bench_test.input.jsonl").read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows).rename(columns={"step": "step_content"})
    df["context"] = df.context.map(list)
    df["informal"] = [contextualize(s, c) for s, c in zip(df.step_content, df.context)]
    return df


def run_gpu(cfg: dict, model: str) -> None:
    from leansteer.analysis import heldout_recipe as hr
    from leansteer.run.collect import get_backend
    from leansteer.run.holdout import generate_with_signals
    rows = load_rows()
    backend = get_backend(cfg, model)
    d = root() / model; d.mkdir(exist_ok=True)
    pp = d / "acts_heads" / "progress.json"
    if not pp.exists() or json.loads(pp.read_text())["n_done"] < len(rows):
        hr.collect_heads(cfg, model, rows, d / "acts_heads", backend)
    backend.capture_layers = []
    sd = config.run_dir("af_ctx") / "surprisal"; sd.mkdir(exist_ok=True)
    surprisal(backend, cfg, rows, sd / f"{model}_pbpipe.npz")
    surprisal(backend, cfg, bench_test_frame(), sd / f"{model}_bench_test.npz")
    surprisal(backend, cfg, hr.load_rows(), sd / f"{model}_recipe2.npz")
    gcfg = {**cfg, "holdout": {**(cfg.get("holdout") or {}), "k_samples": 0}}
    generate_with_signals(gcfg, model, rows[rows.split == "test"].reset_index(drop=True), d, backend)


def run_surp_holdout(cfg: dict, model: str) -> None:
    """Surprisal on the 3,000 fresh held-out gate rows of ``model`` (ext_bench_holdout/steps.<model>.parquet)."""
    from leansteer.run.collect import get_backend
    rows = pd.read_parquet(config.run_dir("af_ctx") / "ext_bench_holdout" / f"steps.{model}.parquet")
    backend = get_backend(cfg, model); backend.capture_layers = []
    sd = config.run_dir("af_ctx") / "surprisal"; sd.mkdir(exist_ok=True)
    surprisal(backend, cfg, rows, sd / f"{model}_holdout.npz")


def judge_prep() -> Path:
    rows = load_rows(); rows = rows[rows.split == "test"]
    jd = config.run_dir("af_ctx") / "judge"
    p = jd / f"{NAME}.input.jsonl"
    p.write_text("".join(json.dumps({"uid": r.uid, "context": [str(c) for c in r.context], "step": r.step_content}) + "\n" for r in rows.itertuples()))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "gpu", "judge-prep", "eval", "surp-holdout"])
    ap.add_argument("-c", "--config", default="configs/context.yaml")
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config)
    if a.cmd == "build":
        print(build(cfg)); print(judge_prep())
    elif a.cmd == "surp-holdout":
        for m in a.models:
            run_surp_holdout(cfg, m)
    elif a.cmd == "judge-prep":
        print(judge_prep())
    elif a.cmd == "gpu":
        for m in a.models:
            run_gpu(cfg, m)
    elif a.cmd == "eval":
        from leansteer.analysis.pb_eval import run_eval
        run_eval(cfg, a.models)


if __name__ == "__main__":
    main()
