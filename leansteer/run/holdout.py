"""Stage ``holdout-gen``: fresh unsteered formalizations of held-out step *pairs*, with output-side
confidence signals, so that the pre-generation probe can be compared with gates that look at the output.

The benchmark file keeps no raw response for corrupted steps, so every output-side signal has to come
from our own generations.  For ``holdout.n_pairs`` (problem, node) pairs from the held-out problems (the
split over *all* problems, the one ``abstain`` uses), each with its true and its corrupted variant:

  * one greedy formalization (the benchmark's deterministic setting) with, per generated token, the
    log-probability of the chosen token and the entropy of the next-token distribution, summarised as
    mean / min / 10th percentile over the whole output, over the part after ``</think>`` and over the
    last 32 tokens;
  * ``holdout.k_samples`` sampled formalizations (temperature 0.6, top-p 0.95), reduced to their
    extracted theorem statements, for agreement-based confidence.

Records go to ``runs/<run>/ext_bench_holdout/<model>/generations.jsonl`` in the external-dataset layout,
so ``ext-prove-gen --ext bench_holdout`` / ``ext-prove-verify`` give the prover verdict of every greedy
output; ``holdout-eval`` (analysis/holdout_eval.py) then compares the gates.  The same pairs feed ``patch``.
"""
from __future__ import annotations

import difflib
import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from leansteer.data.faithform import extract_statement, load_af, problem_split, prompt_inputs, unique_steps
from leansteer.experiment import Run
from leansteer.models.backend import HFBackend
from leansteer.run.collect import get_backend
from leansteer.run.steer import _norm, _think_split

log = logging.getLogger(__name__)
NAME = "bench_holdout"
DEFAULTS = {"n_pairs": 750, "k_samples": 4, "temperature": 0.6, "top_p": 0.95, "batch_size": 24, "max_new_tokens": 2048}


def hcfg(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("holdout") or {})}


def holdout_dir(run: Run, model: Optional[str] = None) -> Path:
    d = run.root / f"ext_{NAME}" / (model or "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def select_pairs(cfg: dict, model: str) -> pd.DataFrame:
    """Both variants of ``n_pairs`` held-out (problem, node) pairs; the same pairs for every model."""
    a, hc = cfg["analysis"], hcfg(cfg)
    df = load_af(models=[model])
    steps = unique_steps(df).merge(df[["uid", "verdict"]].drop_duplicates("uid"), on="uid")
    assign = problem_split(df.problem_id, a["test_frac"], int(a["seed"]))
    te = steps[steps.problem_id.map(assign).eq("test")].copy()
    te["pair"] = te.problem_id + "|" + te.node_id.astype(str)
    counts = te.pair.value_counts()
    both = sorted(counts[counts == 2].index)
    rng = np.random.default_rng(int(a["seed"]) + 23)
    base_n = min(750, len(both), int(hc["n_pairs"]))      # the first 750 pairs are fixed; larger budgets extend them (nested)
    pick = set(rng.choice(both, base_n, replace=False).tolist())
    if int(hc["n_pairs"]) > base_n:
        rest = [b for b in both if b not in pick]
        extra = np.random.default_rng(int(a["seed"]) + 1023).choice(rest, min(int(hc["n_pairs"]) - base_n, len(rest)), replace=False)
        pick |= set(extra.tolist())
    out = te[te.pair.isin(pick)].sort_values(["pair", "is_perturbed"]).reset_index(drop=True)
    if cfg.get("limit"):
        keep = out.pair.drop_duplicates().head(int(cfg["limit"]))
        out = out[out.pair.isin(set(keep))].reset_index(drop=True)
    return out


def think_boundary(backend: HFBackend, ids: List[int]) -> int:
    """Index of the first generated token after ``</think>`` (0 when there is no reasoning block)."""
    tid = backend.tok.convert_tokens_to_ids("</think>")
    if isinstance(tid, int) and tid >= 0 and tid != backend.tok.unk_token_id and tid in ids:
        return ids.index(tid) + 1
    if "</think>" not in backend.tok.decode(ids):
        return 0
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if "</think>" in backend.tok.decode(ids[:mid]):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _summ(x: np.ndarray, prefix: str) -> dict:
    if len(x) == 0:
        return {f"{prefix}_mean": None, f"{prefix}_min": None, f"{prefix}_q10": None}
    return {f"{prefix}_mean": float(x.mean()), f"{prefix}_min": float(x.min()), f"{prefix}_q10": float(np.quantile(x, 0.1))}


def confidence_features(backend: HFBackend, r: dict) -> dict:
    lp, en, ids = r["logprob"], r["entropy"], r["ids"]
    b = think_boundary(backend, ids)
    return {"n_tokens": len(ids), "n_think_tokens": b, **_summ(lp, "lp"), **_summ(lp[b:], "lp_answer"), **_summ(lp[-32:], "lp_last32"),
            "ent_mean": float(en.mean()) if len(en) else None, "ent_answer_mean": float(en[b:].mean()) if len(en[b:]) else None,
            "lp_first": float(lp[0]) if len(lp) else None, "ent_first": float(en[0]) if len(en) else None}


def agreement_features(greedy_stmt: Optional[str], samples: List[Optional[str]]) -> dict:
    g = _norm(greedy_stmt)
    ss = [_norm(s) for s in samples]
    allv = [g] + ss
    sims = [difflib.SequenceMatcher(None, x, y).ratio() for i, x in enumerate(allv) for y in allv[i + 1:] if x and y]
    return {"agree_greedy": float(np.mean([bool(g) and s == g for s in ss])) if ss else None,
            "agree_sim": float(np.mean(sims)) if sims else 0.0,
            "n_distinct": len({s for s in allv if s}), "n_parsed": int(sum(bool(s) for s in ss))}


def run_holdout_gen(cfg: dict, model: str, backend: Optional[HFBackend] = None) -> Path:
    run = Run(cfg)
    rows = select_pairs(cfg, model)
    rows.drop(columns=["context"], errors="ignore").assign(truth=(~rows.is_perturbed).astype(int)).to_parquet(holdout_dir(run) / f"steps.{model}.parquet")
    return generate_with_signals(cfg, model, rows, holdout_dir(run, model), backend)


def run_ext_signals(cfg: dict, name: str, model: str, backend: Optional[HFBackend] = None) -> Path:
    """The same greedy-with-confidence and sampled generations for an external dataset, written to
    ``ext_<name>/<model>/signals/`` (the dataset's own ``generations.jsonl``, which the prover judged, is untouched)."""
    from leansteer.data.external import load_external
    run = Run(cfg)
    rows = load_external(name, cfg).reset_index(drop=True)
    rows["pair"] = rows.problem_id.astype(str) + "|" + rows.node_id.astype(str)
    rows["verdict"] = None
    d = run.root / f"ext_{name}" / model / "signals"; d.mkdir(parents=True, exist_ok=True)
    return generate_with_signals(cfg, model, rows, d, backend)


def generate_with_signals(cfg: dict, model: str, rows: pd.DataFrame, d: Path, backend: Optional[HFBackend] = None) -> Path:
    hc = hcfg(cfg)
    gen_path, smp_path = d / "generations.jsonl", d / "samples.jsonl"
    done = {json.loads(l)["uid"] for l in gen_path.read_text().splitlines() if l.strip()} if gen_path.exists() else set()
    done_s = {json.loads(l)["uid"] for l in smp_path.read_text().splitlines() if l.strip()} if smp_path.exists() else set()
    want = set(rows.uid)
    if want <= done and (want <= done_s or int(hc["k_samples"]) == 0):
        log.info("[%s] generation with signals complete (%d rows) in %s", model, len(rows), d)
        return gen_path
    backend = backend or get_backend(cfg, model, capture_layers=[])
    prompts = [backend.prompt(s) for s in prompt_inputs(rows, cfg)]
    bs, max_new = int(hc["batch_size"]), int(hc["max_new_tokens"])
    order = [i for i in np.argsort([-len(p) for p in prompts], kind="stable") if rows.uid.iloc[i] not in done]
    log.info("[%s] %s: %d rows; greedy to do %d, sampling to do %d", model, d, len(rows), len(order), len(want - done_s))
    with open(gen_path, "a") as f:
        for i0 in tqdm(range(0, len(order), bs), desc=f"greedy {model}"):
            idx = order[i0:i0 + bs]
            for i, r in zip(idx, backend.generate_scored([prompts[i] for i in idx], max_new_tokens=max_new)):
                row = rows.iloc[i]
                think, rest = _think_split(r["text"])
                f.write(json.dumps({"uid": row.uid, "problem_id": row.problem_id, "node_id": str(row.node_id), "pair": row.pair,
                                    "step": row.step_content, "is_perturbed": bool(row.is_perturbed), "truth": int(not row.is_perturbed),
                                    "label": int(not row.is_perturbed), "bench_verdict": row.verdict, "generation": r["text"],
                                    "statement": extract_statement(rest), "think_chars": len(think), **confidence_features(backend, r),
                                    "ids": [int(t) for t in r["ids"]]}) + "\n")
            f.flush()
    k = int(hc["k_samples"])
    if k > 0:
        greedy = {g["uid"]: g.get("statement") for g in map(json.loads, gen_path.read_text().splitlines())}
        order = [i for i in np.argsort([-len(p) for p in prompts], kind="stable") if rows.uid.iloc[i] not in done_s]
        sbs = max(1, bs // k)
        with open(smp_path, "a") as f:
            for i0 in tqdm(range(0, len(order), sbs), desc=f"samples {model}"):
                idx = order[i0:i0 + sbs]
                outs = backend.sample([prompts[i] for i in idx], k, max_new_tokens=max_new, temperature=float(hc["temperature"]), top_p=float(hc["top_p"]))
                for i, texts in zip(idx, outs):
                    uid = rows.uid.iloc[i]
                    stmts = [extract_statement(_think_split(t)[1]) for t in texts]
                    f.write(json.dumps({"uid": uid, "statements": stmts, **agreement_features(greedy.get(uid), stmts)}) + "\n")
                f.flush()
    log.info("[%s] generation with signals done (%s)", model, d)
    return gen_path


def _first_theorem(backend: HFBackend, ids: List[int]) -> List[int]:
    """``ids`` cut right after the first ``sorry`` (unchanged when there is none)."""
    if "sorry" not in backend.tok.decode(ids):
        return ids
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if "sorry" in backend.tok.decode(ids[:mid]):
            hi = mid
        else:
            lo = mid + 1
    return ids[:lo]


def run_rescore(cfg: dict, model: str, which: str = NAME, backend: Optional[HFBackend] = None) -> Path:
    """Confidence of the *theorem statement only*: the stored greedy output is teacher-forced after its prompt and the
    token log-probabilities and entropies are summarised over the tokens from the end of the reasoning block to the
    first ``sorry``.  Whole-output averages are diluted by what follows the theorem (Herald keeps writing until the
    token cap), so this is the fair output-side signal.  Writes ``stmt_features.jsonl`` next to the generations."""
    import torch
    from leansteer.run.patch import _base
    run = Run(cfg)
    d = holdout_dir(run, model) if which == NAME else run.root / f"ext_{which}" / model / "signals"
    gens = [json.loads(l) for l in (d / "generations.jsonl").read_text().splitlines() if l.strip()]
    out_path = d / "stmt_features.jsonl"
    done = {json.loads(l)["uid"] for l in out_path.read_text().splitlines() if l.strip()} if out_path.exists() else set()
    todo = [g for g in gens if g["uid"] not in done and g.get("ids")]
    if not todo:
        return out_path
    backend = backend or get_backend(cfg, model, capture_layers=[])
    if which == NAME:
        steps = unique_steps(load_af(models=[model]))
    else:
        from leansteer.data.external import load_external
        steps = load_external(which, cfg)
    text = dict(zip(steps.uid, prompt_inputs(steps, cfg)))
    head = backend.model.get_output_embeddings()
    items = []
    for g in todo:
        nt = int(g.get("n_think_tokens") or 0)                       # the reasoning block may itself contain "sorry"
        ids = g["ids"][:nt] + _first_theorem(backend, g["ids"][nt:])
        if len(ids) <= nt:
            continue
        items.append((g["uid"], backend.encode(backend.prompt(text[g["uid"]])), ids, nt))
    items.sort(key=lambda x: -(len(x[1]) + len(x[2])))
    bs = 8
    with open(out_path, "a") as f, torch.no_grad():
        for i0 in tqdm(range(0, len(items), bs), desc=f"rescore {model} {which}"):
            chunk = items[i0:i0 + bs]
            L = max(len(p) + len(c) for _, p, c, _ in chunk)
            ids = torch.full((len(chunk), L), backend.tok.pad_token_id, dtype=torch.long); mask = torch.zeros((len(chunk), L), dtype=torch.long)
            for b, (_, p, c, _) in enumerate(chunk):
                ids[b, :len(p) + len(c)] = torch.tensor(p + c); mask[b, :len(p) + len(c)] = 1
            hid = _base(backend)(input_ids=ids.to(backend.device), attention_mask=mask.to(backend.device), use_cache=False).last_hidden_state
            for b, (uid, p, c, split) in enumerate(chunk):
                T, n = len(p), len(c)
                tgt = torch.tensor(c[split:], device=backend.device)
                lp = torch.log_softmax(head(hid[b, T - 1 + split: T - 1 + n]).float(), dim=-1)
                tok_lp = lp.gather(1, tgt[:, None])[:, 0].cpu().numpy(); ent = (-(lp.exp() * lp).sum(-1)).cpu().numpy()
                f.write(json.dumps({"uid": uid, "n_stmt_tokens": int(n - split), **{k.replace("lp_", "lp_stmt_"): v for k, v in _summ(tok_lp, "lp").items()},
                                    "ent_stmt_mean": float(ent.mean()) if len(ent) else None}) + "\n")
            f.flush()
    return out_path
