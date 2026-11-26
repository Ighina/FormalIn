"""Assemble the numbers behind the FormalIn results page (iteration 2) into one JSON file.

Reads the sweep (analysis/sweep.py), the ModernBERT baseline on the same split (modernbert-global), the same-size
judges on every held-out step (scripts/judge_steps.py, set ``bench_test``) and, for the gate, our prover's verdicts
on the fresh held-out formalizations (``ext_bench_holdout``).

    python scripts/build_formalin.py [--config configs/context.yaml] [--out formalin_data.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from leansteer.analysis.metrics import AF_FAILURES
from leansteer.analysis.sweep import scfg, task_parts
from leansteer.experiment import Run, load_config

MODELS = ["goedel", "stepfun", "kimina", "herald"]
JUDGES = {"qwen7b": "Qwen2.5-7B-Instruct", "llama8b": "Llama-3.1-8B-Instruct"}
BUDGETS = [round(x, 2) for x in np.arange(0.05, 0.51, 0.05)]


def boot_auc(y, s, g, rng, n=1000):
    probs = np.unique(g); rows_of = {q: np.flatnonzero(g == q) for q in probs}; out = []
    for _ in range(n):
        r = np.concatenate([rows_of[q] for q in rng.choice(probs, len(probs), replace=True)])
        if len(np.unique(y[r])) == 2:
            out.append(roc_auc_score(y[r], s[r]))
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/context.yaml"); ap.add_argument("--out", default="formalin_data.json"); ap.add_argument("--html", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["models"] = MODELS
    run = Run(cfg); sc = scfg(cfg); R = run.root; rng = np.random.default_rng(0)
    sw = R / "sweep"
    final = json.loads((sw / "final.json").read_text()); sel = final["selected"]
    counts = json.loads((sw / "label_counts.json").read_text())
    data = {"dataset": "FaithformBench-AF", "models": MODELS, "tasks": sc["tasks"], "split": json.loads((sw / "splits.json").read_text()),
            "counts": counts, "selected": sel, "grid": {k: sc[k] for k in ("anchors", "depths", "head_ks", "linear_C", "mlp_hidden", "mlp_weight_decay", "mlp_dropout", "mlp_lr", "mlp_batch", "mlp_max_epochs", "mlp_patience")},
            "probe_C_note": cfg["analysis"]["max_iter"], "table": {}, "internals": {}}
    # validation landscape: best linear / best mlp per representation, mean over models, for the selection tasks
    val = pd.DataFrame([json.loads(l) for l in (sw / "val_results.jsonl").read_text().splitlines()])
    val["rkey"] = np.where(val.kind == "resid", "resid|" + val.anchor + "|d=" + val.depth.map(lambda x: f"{x:g}"), "heads|" + val.anchor + "|k=" + val.k.map(lambda x: f"{x:g}"))
    val["type"] = val.clf
    land = val[val.task.isin(sel["select_tasks"])].groupby(["rkey", "ckey", "type", "task"]).val_auc.mean().groupby(["rkey", "ckey", "type"]).mean().reset_index()
    best = land.groupby(["rkey", "type"]).val_auc.max().unstack().reset_index()
    data["landscape"] = [{"rep": r.rkey, "linear": float(r.linear), "mlp": float(r.mlp)} for r in best.itertuples()]
    # ModernBERT: the learning rate with the best mean validation AUROC over models and selection tasks
    mb = {}
    for m in MODELS:
        for p in sorted((R / m / "modernbert_global").glob("summary_lr*.json")):
            mb.setdefault(p.stem[len("summary_"):], {})[m] = json.loads(p.read_text())
    mb = {tag: v for tag, v in mb.items() if len(v) == len(MODELS) and all(all(t in v[m] for t in sc["tasks"]) for m in MODELS)}
    mb_tag = max(mb, key=lambda tag: np.mean([mb[tag][m][t]["best_val_auc"] for m in MODELS for t in sel["select_tasks"]])) if mb else None
    data["modernbert"] = {"selected": mb_tag, "candidates": {tag: float(np.mean([v[m][t]["best_val_auc"] for m in MODELS for t in sel["select_tasks"]])) for tag, v in mb.items()},
                          "epochs": int(next(iter(mb[mb_tag].values()))[sc["tasks"][0]]["epochs"]) if mb_tag else None}
    judge = {}
    for tag in JUDGES:
        p = R / "judge" / f"bench_test.{tag}.jsonl"
        if p.exists():
            judge[tag] = {json.loads(l)["uid"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()}
    for m in MODELS:
        parts, df, split = task_parts(cfg, m, sc["tasks"])
        prob_of = df.drop_duplicates("uid").set_index("uid").problem_id
        fm = final["models"][m]
        data["internals"][m] = {k: fm[k] for k in ("layer", "n_layers", "heads") if k in fm}
        data["table"][m] = {}
        for t in sc["tasks"]:
            ute, yte = parts[t]["test"]; g = prob_of.reindex(ute).to_numpy()
            row = {"n_test": len(ute), "pos": int(yte.sum()), "probe": fm["tasks"][t]["test_auc_mean"], "probe_ci": fm["tasks"][t]["ci"], "probe_sd": fm["tasks"][t]["test_auc_sd"],
                   "probe_val": fm["tasks"][t]["val_auc"]}
            if mb_tag:
                row["modernbert"] = mb[mb_tag][m][t]["test_auc"]
                z = np.load(R / m / "modernbert_global" / f"scores_{t}_{mb_tag}.npz", allow_pickle=True)
                s = pd.Series(z["scores"], index=z["uids"]).reindex(ute).to_numpy()
                row["modernbert_ci"] = boot_auc(yte, s, g, rng)
            for tag, rows in judge.items():
                s = np.array([rows[u]["direct"] for u in ute]); row[tag] = float(roc_auc_score(yte, s)); row[tag + "_ci"] = boot_auc(yte, s, g, rng)
                row[tag + "_cot"] = float(roc_auc_score(yte, np.array([rows[u]["cot"] for u in ute])))
            data["table"][m][t] = row
    # gate: Goedel, fresh held-out formalizations judged by our prover
    data["gate"] = {}
    for m in MODELS:
        gp = R / "ext_bench_holdout" / m / "generations.jsonl"
        vd = json.loads((R / "ext_bench_holdout" / "verdicts.json").read_text())
        te = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k in ("uid", "problem_id", "is_perturbed")} for l in gp.read_text().splitlines() if l.strip()]).drop_duplicates("uid")
        te["verdict"] = [vd.get(f"{m}|{u}") for u in te.uid]; te = te[te.verdict.notna()].reset_index(drop=True)
        z = np.load(sw / f"scores_{m}.npz", allow_pickle=True); idx = pd.Series(np.arange(len(z["uids"])), index=z["uids"]).reindex(te.uid).to_numpy()
        S = {"probe": z["sycophancy"][idx]}
        if mb_tag:
            zz = np.load(R / m / "modernbert_global" / f"scores_sycophancy_{mb_tag}.npz", allow_pickle=True)
            S["modernbert"] = pd.Series(zz["scores"], index=zz["uids"]).reindex(te.uid).to_numpy()
        for tag, rows in judge.items():
            S[tag] = np.array([rows[u]["direct"] for u in te.uid])
        S["random"] = np.random.default_rng(1).standard_normal(len(te))
        is_p = te.is_perturbed.astype(bool).to_numpy(); v = te.verdict.to_numpy(); g = te.problem_id.to_numpy()
        syc = is_p & (v == "Proved"); good = ~is_p & (v == "Proved"); proved = v == "Proved"
        probs = np.unique(g); rows_of = {q: np.flatnonzero(g == q) for q in probs}
        boots = [np.concatenate([rows_of[q] for q in rng.choice(probs, len(probs), replace=True)]) for _ in range(500)]

        def stats(s, r, q):
            k = int(round(q * len(r))); drop = r[np.argsort(s[r])[:k]]
            return syc[drop].sum() / max(1, syc[r].sum()), good[drop].sum() / max(1, good[r].sum())
        allr = np.arange(len(te)); gates = {}
        for name, s in S.items():
            cur = [stats(s, allr, q) for q in BUDGETS]
            bb = np.array([[stats(s, r, q) for q in BUDGETS] for r in boots])
            ref = np.array([[stats(S["probe"], r, q)[0] for q in BUDGETS] for r in boots])
            gates[name] = {"recall": [float(c[0]) for c in cur], "cost": [float(c[1]) for c in cur],
                           "recall_lo": np.quantile(bb[:, :, 0], 0.025, axis=0).tolist(), "recall_hi": np.quantile(bb[:, :, 0], 0.975, axis=0).tolist(),
                           "cost_lo": np.quantile(bb[:, :, 1], 0.025, axis=0).tolist(), "cost_hi": np.quantile(bb[:, :, 1], 0.975, axis=0).tolist(),
                           "diff_vs_probe_lo": np.quantile(bb[:, :, 0] - ref, 0.025, axis=0).tolist(), "diff_vs_probe_hi": np.quantile(bb[:, :, 0] - ref, 0.975, axis=0).tolist(),
                           "auc_proved": float(roc_auc_score(~syc[proved], s[proved]))}
        data["gate"][m] = {"n": int(len(te)), "n_sycophantic": int(syc.sum()), "n_faithful": int(good.sum()), "n_failed": int(np.isin(v, AF_FAILURES).sum()),
                           "budgets": BUDGETS, "gates": gates}
    data["judges"] = JUDGES
    tl, tp = R / "tracer" / "labels.json", R / "tracer" / "probe_test.json"
    if tl.exists() and tp.exists():
        data["tracer"] = {"labels": json.loads(tl.read_text())["models"], "probe": json.loads(tp.read_text())["models"],
                          "val": json.loads((R / "tracer" / "probe_val.json").read_text())["models"]}
    import datetime
    data["built"] = datetime.date.today().isoformat()
    Path(args.out).write_text(json.dumps(data))
    if args.html:
        tpl = (Path(__file__).parent / "formalin_template.html").read_text()
        Path(args.html).write_text(tpl.replace("__DATA__", json.dumps(data)))
    print("wrote", args.out, "| selected", sel["rkey"], sel["ckey"], "| modernbert", mb_tag, "| judges", list(judge))


if __name__ == "__main__":
    main()
