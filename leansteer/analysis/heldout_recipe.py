"""Held-out corruption recipe (reviewer check): does the FaithformBench falsity probe, applied unchanged, detect
corruptions planted by a *different generator* (google/gemma-3-12b-it instead of DeepSeek) with a *different recipe*
(one minimal, typed edit instead of the BrokenMath-style adversary prompt), and does it still catch silent repairs?

Data (``runs/af_ctx/ext_recipe2/``)
    sources.jsonl          true step variants of the paper's test problems (sweep.global_split "test", identical for
                           all four autoformalizers), present for all four models, containing mathematical content;
                           stratified by ProcessBench subset, seed 0
    corruptions.raw.jsonl  generator outputs (scripts/heldout_recipe_corrupt.py): greedy + sampled fallbacks
    steps.parquet          accepted pairs: true + corrupted variant, same premises, ``informal`` = contextualize(step, parents)
    <model>/acts_heads/    the selected probe's representation (per-head attention output, step_mean anchor) for these rows
    <model>/generations.jsonl  greedy formalizations with confidence signals (holdout.generate_with_signals, no samples)
    prove/, verdicts.json  DeepSeek-Prover-V2 labels (leansteer.run.prove, ``--ext recipe2``)
    results.json           evaluation (also scripts/paper_data/pu_recipe2.json)

Usage: python -m leansteer.analysis.heldout_recipe {sources|pairs|gpu|judge-prep|eval} [--models ...]
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from leansteer import config
from leansteer.data.faithform import contextualize, load_af, prompt_inputs, unique_steps
from leansteer.experiment import load_config, write_json

log = logging.getLogger(__name__)
NAME = "recipe2"
MODELS = ["goedel", "stepfun", "kimina", "herald"]
CTX = "configs/context.yaml"
GENERATOR = "google/gemma-3-12b-it"
EDIT_TYPES = ("NUMBER", "RELATION", "OPERATION", "CONDITION")
_PUNCT = re.compile(r"[\s.,;:!?]")
_MATHY = re.compile(r"[=<>+\-*/^]|\$|\\frac|\d")


def root() -> Path:
    d = config.run_dir("af_ctx") / f"ext_{NAME}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- 1. sources
def test_true_steps(cfg: dict) -> pd.DataFrame:
    """True step variants of the test problems, in the benchmark rows of all four autoformalizers."""
    from leansteer.analysis.sweep import global_split
    probs, uids, base = None, None, None
    for m in MODELS:
        df = load_af(models=[m])
        te = {p for p, s in global_split(df, cfg).items() if s == "test"}
        u = set(df[~df.is_perturbed].uid)
        probs = te if probs is None else probs & te
        uids = u if uids is None else uids & u
        if base is None:
            base = unique_steps(df)
    out = base[base.uid.isin(uids) & base.problem_id.isin(probs)].copy()
    return out.sort_values(["problem_id", "node_id"]).reset_index(drop=True)


def build_sources(cfg: dict, n: int = 1100, seed: int = 0) -> Path:
    """``n`` candidate true steps stratified by subset (more than the 800 kept, to absorb rejected edits)."""
    t = test_true_steps(cfg)
    t = t[t.step_content.str.contains(_MATHY)].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    share = t.subset.value_counts(normalize=True)
    take = []
    for sub, g in t.groupby("subset"):
        k = min(len(g), int(round(n * share[sub])))
        take.append(g.iloc[np.sort(rng.choice(len(g), k, replace=False))])
    s = pd.concat(take).reset_index(drop=True)
    p = root() / "sources.jsonl"
    with open(p, "w") as f:
        for r in s.itertuples():
            f.write(json.dumps({"uid": r.uid, "problem_id": r.problem_id, "node_id": str(r.node_id), "subset": r.subset,
                                "step": r.step_content, "context": [str(c) for c in r.context]}) + "\n")
    log.info("%d candidate true steps (of %d test true steps with math content) -> %s; %s", len(s), len(t), p, s.subset.value_counts().to_dict())
    return p


# --------------------------------------------------------------------------- 2. pairs
def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def parse_output(text: str):
    """(edit type, edited step) from 'TYPE: X\\nSTEP: ...' (None when malformed)."""
    t = text.strip().strip("`").strip()
    m_type = re.search(r"TYPE\s*:\s*\**\s*([A-Za-z]+)", t)
    m_step = re.search(r"STEP\s*:\s*(.*)\Z", t, flags=re.S)
    if not m_step:
        return None, None
    step = m_step.group(1).strip().strip("`").strip()
    typ = m_type.group(1).upper() if m_type else None
    return (typ if typ in EDIT_TYPES else None), step


def accept(orig: str, new: Optional[str], typ: Optional[str], max_frac: float = 0.4) -> str:
    """'' when the edit is kept, else the rejection reason."""
    if not new:
        return "empty"
    if typ is None:
        return "no_type"
    if " ".join(new.split()) == " ".join(orig.split()):
        return "identical"
    if _PUNCT.sub("", new) == _PUNCT.sub("", orig):      # only whitespace / sentence punctuation changed
        return "punctuation_only"
    if len(new) > 2 * len(orig):
        return "too_long"
    if "\n" in new.strip():
        return "multiline"
    if levenshtein(orig, new) > max_frac * len(orig):
        return "too_different"
    return ""


def build_pairs(cfg: dict, n_keep: int = 800, seed: int = 0) -> Path:
    src = {r["uid"]: r for r in map(json.loads, (root() / "sources.jsonl").read_text().splitlines())}
    raw = [json.loads(l) for l in (root() / "corruptions.raw.jsonl").read_text().splitlines() if l.strip()]
    kept, reasons = [], {}
    for r in raw:
        s = src[r["uid"]]
        choice = None
        for k, text in enumerate([r["greedy"]] + list(r.get("samples") or [])):   # greedy first, then sampled fallbacks
            typ, step = parse_output(text)
            why = accept(s["step"], step, typ)
            if k == 0:
                reasons[why or "kept_greedy"] = reasons.get(why or "kept_greedy", 0) + 1
            if not why:
                choice = (typ, step, "greedy" if k == 0 else f"sample{k}")
                break
        if choice:
            kept.append({**s, "edit_type": choice[0], "corrupted": choice[1], "source": choice[2],
                         "edit_chars": levenshtein(s["step"], choice[1])})
    k = pd.DataFrame(kept)
    log.info("generator outputs: %d; greedy outcome %s; accepted with fallbacks %d", len(raw), reasons, len(k))
    if len(k) > n_keep:     # stratified down-sample to n_keep, proportional to the subset shares of the sources
        rng = np.random.default_rng(seed)
        share = pd.Series([s["subset"] for s in src.values()]).value_counts(normalize=True)
        quota = {sub: int(round(n_keep * share[sub])) for sub in share.index}
        parts = []
        for sub, g in k.groupby("subset"):
            q = min(len(g), quota.get(sub, 0))
            parts.append(g.iloc[np.sort(rng.choice(len(g), q, replace=False))])
        k = pd.concat(parts).reset_index(drop=True)
    rows = []
    for r in k.itertuples():
        for pert, step in ((False, r.step), (True, r.corrupted)):
            rows.append({"uid": f"r2|{r.problem_id}|{r.node_id}|{int(pert)}", "bench_uid": r.uid, "problem_id": r.problem_id,
                         "node_id": r.node_id, "pair": f"{r.problem_id}|{r.node_id}", "subset": r.subset, "step_content": step,
                         "is_perturbed": pert, "truth": int(not pert), "context": list(r.context), "informal": contextualize(step, list(r.context)),
                         "edit_type": r.edit_type, "edit_source": r.source, "edit_chars": int(r.edit_chars), "true_step": r.step})
    df = pd.DataFrame(rows)
    df.to_parquet(root() / "steps.parquet")
    summ = {"n_pairs": int(len(k)), "edit_type": k.edit_type.value_counts().to_dict(), "source": k.source.value_counts().to_dict(),
            "subset": k.subset.value_counts().to_dict(), "greedy_outcomes": reasons, "n_sources": len(src), "n_accepted_total": len(kept),
            "edit_frac_median": float((k.edit_chars / k.step.str.len()).median())}
    write_json(root() / "pairs_summary.json", summ)
    log.info("pairs: %s", summ)
    return root() / "steps.parquet"


def load_rows() -> pd.DataFrame:
    df = pd.read_parquet(root() / "steps.parquet")
    df["context"] = df.context.map(list)
    df["verdict"] = None
    return df


# --------------------------------------------------------------------------- 3/5. GPU: heads + greedy formalization
def collect_heads(cfg: dict, model: str, steps: pd.DataFrame, out: Path, backend) -> Path:
    """leansteer.run.collect.run_collect_heads for an arbitrary frame (same anchors, layers, spans)."""
    from leansteer.run.collect import anchor_weights
    hc = cfg["heads"]
    out.mkdir(parents=True, exist_ok=True)
    stride = int(hc.get("layer_stride", 1))
    layers = sorted(set(range(1, backend.n_layers + 1, stride)) | {backend.n_layers})
    backend.capture_layers = layers
    anchors = list(hc["anchors"])
    n_heads, head_dim = backend.head_layout()
    prompts, spans, plens = [], [], []
    for step, text in zip(steps.step_content, prompt_inputs(steps, cfg)):
        p = backend.prompt(text)
        idx, n = backend.step_span(p, step)
        prompts.append(p); spans.append(idx); plens.append(n)
    order = np.argsort(-np.asarray(plens), kind="stable")
    uids = [steps.uid.iloc[i] for i in order]
    N, nL, d = len(order), len(layers), n_heads * head_dim
    index = {"model": model, "hf_id": backend.spec.hf_id, "weights_id": backend.spec.weights_id, "uids": uids, "layers": layers, "hidden_size": d,
             "anchors": anchors, "n_layers_model": backend.n_layers, "n_heads": n_heads, "head_dim": head_dim, "component": "heads",
             "n_empty_span": int(sum(not s for s in spans))}
    ip, pp = out / "index.json", out / "progress.json"
    if ip.exists() and json.loads(ip.read_text())["uids"] != uids:
        raise RuntimeError(f"{out} holds a different collection")
    ip.write_text(json.dumps(index))
    mm = {}
    for a in anchors:
        p = out / f"{a}.npy"
        mm[a] = np.lib.format.open_memmap(p, mode="r+") if p.exists() else np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=(N, nL, d))
    n_done = json.loads(pp.read_text())["n_done"] if pp.exists() else 0
    bs = int(hc["batch_size"])
    for i0 in range(n_done, N, bs):
        i1 = min(i0 + bs, N); rows = order[i0:i1]
        fo = backend.capture([prompts[i] for i in rows], {a: [anchor_weights(a, plens[i], spans[i]) for i in rows] for a in anchors}, component="heads")
        for a in anchors:
            mm[a][i0:i1] = fo.anchors[a]; mm[a].flush()
        pp.write_text(json.dumps({"n_done": i1, "N": N}))
    log.info("[%s] heads collected for %d rows (%d with empty step span)", model, N, index["n_empty_span"])
    return out


def run_gpu(cfg: dict, model: str) -> None:
    from leansteer.run.collect import get_backend
    from leansteer.run.holdout import generate_with_signals
    rows = load_rows()
    backend = get_backend(cfg, model)
    d = root() / model
    if not (d / "acts_heads" / "progress.json").exists() or json.loads((d / "acts_heads" / "progress.json").read_text())["n_done"] < len(rows):
        collect_heads(cfg, model, rows, d / "acts_heads", backend)
    backend.capture_layers = []
    gcfg = {**cfg, "holdout": {**(cfg.get("holdout") or {}), "k_samples": 0}}   # greedy only (the prover labels it)
    generate_with_signals(gcfg, model, rows, d, backend)


# --------------------------------------------------------------------------- judges
def judge_prep(cfg: dict) -> Path:
    rows = load_rows()
    jd = config.run_dir("af_ctx") / "judge"; jd.mkdir(exist_ok=True)
    p = jd / f"{NAME}.input.jsonl"
    p.write_text("".join(json.dumps({"uid": r.uid, "context": [str(c) for c in r.context], "step": r.step_content}) + "\n" for r in rows.itertuples()))
    return p


# --------------------------------------------------------------------------- 6. evaluation
def _boot_idx(g: np.ndarray, n: int, seed: int = 0):
    rng = np.random.default_rng(seed); probs = np.unique(g); rows_of = {q: np.flatnonzero(g == q) for q in probs}
    return [np.concatenate([rows_of[q] for q in rng.choice(probs, len(probs), replace=True)]) for _ in range(n)]


def _auc_ci(y, s, boots):
    v = [roc_auc_score(y[r], s[r]) for r in boots if len(np.unique(y[r])) == 2]
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def probe_scores(cfg: dict, model: str, rows: pd.DataFrame) -> dict:
    """The selected falsity probe (paper_updates.selected_probe, task perturbed_detect, seed 0) fitted on FaithformBench
    fit+val exactly as there, then applied unchanged to the new rows (features from ext_recipe2/<model>/acts_heads).
    Also returns the bench-store features of the true rows, to check the re-collection reproduces them."""
    import torch
    from leansteer.analysis.paper_updates import ANCHOR, CLF, K, boot_ci
    from leansteer.analysis.probes import _Std
    from leansteer.analysis.sweep import _acts, fit_mlp, head_feats, rank_heads, scfg, task_parts
    torch.set_num_threads(8)
    run_root = config.run_dir(cfg["run_name"]); sc = scfg(cfg); seed = int(cfg["analysis"]["seed"])
    parts, df, _ = task_parts(cfg, model, ["perturbed_detect"]); p = parts["perturbed_detect"]
    X, row_of, index = _acts(run_root, model, ANCHOR, "acts_heads")
    Xn, row_n, index_n = _acts(root(), model, ANCHOR, "acts_heads")
    assert index_n["layers"] == index["layers"] and index_n["head_dim"] == index["head_dim"]
    (uf, yf), (uv, yv), (ut, yt) = p["fit"], p["val"], p["test"]
    heads = [(int(r.layer), int(r.head)) for r in rank_heads(X, row_of, index, uf, yf, seed).head(K).itertuples()]
    Ff, Fv = head_feats(X, row_of, index, uf, heads), head_feats(X, row_of, index, uv, heads)
    std = _Std(Ff)
    val_auc, ep, _ = fit_mlp(std(Ff).astype(np.float32), yf, std(Fv).astype(np.float32), yv, CLF["hidden"], CLF["wd"], CLF["dropout"], sc, seed)
    utr = uf + uv; ytr = np.concatenate([yf, yv])
    heads = [(int(r.layer), int(r.head)) for r in rank_heads(X, row_of, index, utr, ytr, seed).head(K).itertuples()]
    Ftr = head_feats(X, row_of, index, utr, heads); std = _Std(Ftr)
    Fte = std(head_feats(X, row_of, index, ut, heads)).astype(np.float32)
    Fnew_raw = head_feats(Xn, row_n, index_n, list(rows.uid), heads)
    Fnew = std(Fnew_raw).astype(np.float32)
    _, _, pred = fit_mlp(std(Ftr).astype(np.float32), ytr, None, None, CLF["hidden"], CLF["wd"], CLF["dropout"], sc, seed, fixed_epochs=max(1, ep))
    s_te, s_new = pred(Fte), pred(Fnew)
    g = df.drop_duplicates("uid").set_index("uid").problem_id.reindex(ut).to_numpy()
    # reproduction check: re-collected true steps vs the benchmark store (same prompt -> same features up to batching noise)
    tr = rows[~rows.is_perturbed]
    Fb = head_feats(X, row_of, index, list(tr.bench_uid), heads); Fr = Fnew_raw[~rows.is_perturbed.to_numpy()]
    cos = (Fb * Fr).sum(1) / (np.linalg.norm(Fb, axis=1) * np.linalg.norm(Fr, axis=1) + 1e-9)
    s_bench_true = pred(std(Fb).astype(np.float32))
    return {"bench_test_auc": float(roc_auc_score(yt, s_te)), "bench_test_ci": boot_ci(yt, s_te, g, seed), "epochs": int(ep), "val_auc": float(val_auc),
            "heads": heads, "scores": s_new, "repro_cos_median": float(np.median(cos)), "repro_cos_min": float(cos.min()),
            "repro_score_corr": float(np.corrcoef(s_bench_true, s_new[~rows.is_perturbed.to_numpy()])[0, 1]), "_Xn": (Xn, row_n, index_n)}


def refit_scores(cfg: dict, rows: pd.DataFrame, Xn, row_n, index_n, epochs: int, folds: int = 5) -> np.ndarray:
    """Upper reference: the same probe recipe (top-64 heads ranked on the training folds, same MLP, same epoch count)
    refitted on the new set, 5-fold cross-fitting grouped by problem."""
    from leansteer.analysis.paper_updates import CLF, K
    from leansteer.analysis.probes import _Std
    from leansteer.analysis.sweep import fit_mlp, head_feats, rank_heads, scfg
    from sklearn.model_selection import GroupKFold
    sc = scfg(cfg); seed = int(cfg["analysis"]["seed"])
    y = rows.truth.to_numpy(); g = rows.problem_id.to_numpy(); uids = np.asarray(rows.uid)
    out = np.zeros(len(rows))
    for tr, te in GroupKFold(folds).split(uids, y, g):
        heads = [(int(r.layer), int(r.head)) for r in rank_heads(Xn, row_n, index_n, list(uids[tr]), y[tr], seed).head(K).itertuples()]
        Ftr = head_feats(Xn, row_n, index_n, list(uids[tr]), heads); std = _Std(Ftr)
        _, _, pred = fit_mlp(std(Ftr).astype(np.float32), y[tr], None, None, CLF["hidden"], CLF["wd"], CLF["dropout"], sc, seed, fixed_epochs=max(1, epochs))
        out[te] = pred(std(head_feats(Xn, row_n, index_n, list(uids[te]), heads)).astype(np.float32))
    return out


def judge_scores(uids) -> Dict[str, np.ndarray]:
    jd = config.run_dir("af_ctx") / "judge"; out = {}
    for tag in ("qwen7b", "llama8b"):
        p = jd / f"{NAME}.{tag}.jsonl"
        if not p.exists():
            continue
        R = {json.loads(l)["uid"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()}
        if all(u in R for u in uids):
            for k in ("direct", "cot"):
                out[f"judge:{tag}:{k}"] = np.asarray([R[u][k] for u in uids], dtype=float)
    return out


def bench_reference(model: str) -> dict:
    """FaithformBench numbers for the same model: repair rate (corrupted steps Proved) in the benchmark file (all
    problems / test problems) and in our own regenerated held-out gate set (bench_holdout), and the paper's gate."""
    from leansteer.analysis.sweep import global_split
    cfg = load_config(CTX)
    df = load_af(models=[model]); te = df.problem_id.map(global_split(df, cfg)) == "test"
    c = df[df.is_perturbed]
    ref = {"bench_repair_rate_all": float((c.verdict == "Proved").mean()), "bench_repair_rate_test": float((c[te[c.index]].verdict == "Proved").mean())}
    vp = config.run_dir("af_ctx") / "ext_bench_holdout" / "verdicts.json"
    if vp.exists():
        v = json.loads(vp.read_text())
        st = pd.read_parquet(config.run_dir("af_ctx") / "ext_bench_holdout" / f"steps.{model}.parquet")
        vv = st.assign(v=[v.get(f"{model}|{u}") for u in st.uid]).dropna(subset=["v"])
        ref["holdout_repair_rate"] = float((vv[vv.is_perturbed].v == "Proved").mean())
        ref["holdout_faithful_success_rate"] = float((vv[~vv.is_perturbed].v == "Proved").mean())
        ref["holdout_n"] = int(len(vv))
    gp = config.run_dir("af_ctx") / "paper_updates" / f"gate_cost_{model}.json"
    if gp.exists():
        G = json.loads(gp.read_text())["gates"]
        for k in ("probe_falsity", "sweep_falsity"):
            if k in G:
                ref[f"holdout_gate_{k}"] = {"R@0.02": G[k]["cost@0.02"]["recall"], "R@0.05": G[k]["cost@0.05"]["recall"],
                                            "auc_among_proved": G[k]["auc_syc_vs_faithful_among_proved"]}
    return ref


def evaluate(models: List[str], n_boot: int = 1000) -> dict:
    from leansteer.analysis.paper_updates import _recall_at_cost
    cfg = load_config(CTX)
    rows = load_rows()
    verdicts = json.loads((root() / "verdicts.json").read_text()) if (root() / "verdicts.json").exists() else {}
    J = judge_scores(list(rows.uid))
    y = rows.truth.to_numpy(); g = rows.problem_id.to_numpy(); is_p = rows.is_perturbed.to_numpy(bool)
    boots = _boot_idx(g, n_boot)
    res = {"set": {**json.loads((root() / "pairs_summary.json").read_text()), "generator": GENERATOR}, "models": {}}
    # judges do not depend on the autoformalizer
    res["judges_falsity_auc"] = {k: {"auc": float(roc_auc_score(y, s)), "ci": _auc_ci(y, s, boots)} for k, s in J.items()}
    for m in models:
        c = load_config(CTX); c["models"] = [m]
        t0 = time.time()
        P = probe_scores(c, m, rows)
        Xn, row_n, index_n = P.pop("_Xn")
        s = P["scores"]; s_ref = refit_scores(c, rows, Xn, row_n, index_n, P["epochs"])
        S = {"probe_unchanged": s, "probe_refit_cv": s_ref, **J}
        r = {"bench_test_auc": P["bench_test_auc"], "bench_test_ci": P["bench_test_ci"], "epochs": P["epochs"],
             "repro": {"cos_median": P["repro_cos_median"], "cos_min": P["repro_cos_min"], "score_corr_true_rows": P["repro_score_corr"]},
             "falsity_auc": {k: {"auc": float(roc_auc_score(y, v)), "ci": _auc_ci(y, v, boots)} for k, v in S.items()}}
        # paired: share of pairs where the true variant scores higher
        pr = rows.assign(s=s).pivot_table(index="pair", columns="is_perturbed", values="s")
        r["pair_accuracy_unchanged"] = float((pr[False] > pr[True]).mean())
        r["falsity_auc_by_edit_type"] = {}
        for et, gg in rows.groupby("edit_type"):
            keep = rows.pair.isin(set(gg.pair)).to_numpy()
            if keep.sum() >= 20:
                bt = _boot_idx(g[keep], 500)
                r["falsity_auc_by_edit_type"][et] = {"n_pairs": int(keep.sum() // 2), **{k: {"auc": float(roc_auc_score(y[keep], S[k][keep])),
                                                     "ci": _auc_ci(y[keep], S[k][keep], bt)} for k in ("probe_unchanged", "probe_refit_cv")}}
        r["falsity_auc_by_subset"] = {sub: float(roc_auc_score(y[(rows.subset == sub).to_numpy()], s[(rows.subset == sub).to_numpy()])) for sub in rows.subset.unique()}
        # prover labels -> repair rate and the gate
        v = np.asarray([verdicts.get(f"{m}|{u}") for u in rows.uid], dtype=object)
        r["reference"] = bench_reference(m)
        if (v != None).all():  # noqa: E711
            syc = is_p & (v == "Proved"); good = ~is_p & (v == "Proved"); proved = v == "Proved"
            r["verdicts"] = {"true": pd.Series(v[~is_p]).value_counts().to_dict(), "corrupted": pd.Series(v[is_p]).value_counts().to_dict()}
            r["repair_rate"] = float(syc.sum() / is_p.sum()); r["faithful_success_rate"] = float(good.sum() / (~is_p).sum())
            r["n_silent_repairs"] = int(syc.sum()); r["n_faithful_success"] = int(good.sum())
            rb = [float(syc[b].sum() / max(1, is_p[b].sum())) for b in boots]
            r["repair_rate_ci"] = [float(np.quantile(rb, .025)), float(np.quantile(rb, .975))]
            gate = {}
            if syc.sum() >= 5 and good.sum() >= 20:
                for k, sk in S.items():
                    gk = {"auc_repair_vs_faithful_among_proved": float(roc_auc_score((~syc[proved]).astype(int), sk[proved]))}
                    bb = [x for x in boots if syc[x].sum() > 0 and good[x].sum() > 0]
                    da = [roc_auc_score((~syc[x][proved[x]]).astype(int), sk[x][proved[x]]) for x in bb[:500]]
                    gk["auc_ci"] = [float(np.quantile(da, .025)), float(np.quantile(da, .975))]
                    for a in (0.02, 0.05):
                        rec, share = _recall_at_cost(sk, syc, good, a)
                        bs_ = [_recall_at_cost(sk[x], syc[x], good[x], a)[0] for x in bb]
                        gk[f"cost@{a}"] = {"recall": rec, "share_refused": share, "recall_ci": [float(np.quantile(bs_, .025)), float(np.quantile(bs_, .975))]}
                    gate[k] = gk
                # random gate: expected recall at cost a is a (refuse a random a-share)
            r["gate"] = gate
            # within corrupted: do silent repairs look less false than refuted corrupted steps?
            if syc.sum() >= 5 and (is_p & ~syc).sum() >= 5:
                r["auc_repaired_vs_other_corrupted_unchanged"] = float(roc_auc_score(syc[is_p].astype(int), -s[is_p]))
        else:
            r["verdicts_missing"] = int((v == None).sum())  # noqa: E711
        log.info("[%s] unchanged falsity AUROC %.3f (bench test %.3f), refit %.3f, repair rate %s, (%.0fs)", m, r["falsity_auc"]["probe_unchanged"]["auc"],
                 r["bench_test_auc"], r["falsity_auc"]["probe_refit_cv"]["auc"], r.get("repair_rate"), time.time() - t0)
        np.savez(root() / f"scores_{m}.npz", uid=np.asarray(rows.uid), **{k.replace(":", "__"): v_ for k, v_ in S.items()})
        res["models"][m] = r
        write_json(root() / "results.json", res)
    write_json(root() / "results.json", res)
    out2 = Path(__file__).resolve().parents[2] / "scripts" / "paper_data" / "pu_recipe2.json"
    write_json(out2, res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sources", "pairs", "gpu", "judge-prep", "eval"])
    ap.add_argument("--models", nargs="*", default=MODELS)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(CTX)
    if a.what == "sources":
        build_sources(cfg)
    elif a.what == "pairs":
        build_pairs(cfg)
    elif a.what == "gpu":
        for m in a.models:
            c = load_config(CTX); c["models"] = [m]
            if m == "herald":
                c["holdout"] = {**(c.get("holdout") or {}), "batch_size": 12}
            else:
                c["holdout"] = {**(c.get("holdout") or {}), "batch_size": 24}
            c["heads"]["batch_size"] = 32
            run_gpu(c, m)
    elif a.what == "judge-prep":
        print(judge_prep(cfg))
    elif a.what == "eval":
        print(json.dumps(evaluate(a.models), indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
