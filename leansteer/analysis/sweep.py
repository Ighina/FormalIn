"""Stage ``sweep`` (iteration 2): one probing method for all four autoformalizers.

Protocol
--------
* One problem-level split shared by every autoformalizer and every task (the step variants and problems are the
  same for all four models, only the verdicts differ):
    test        30 % of the problems, the split over all problems that ``abstain`` / ``holdout-*`` already use
    validation  20 % of the remaining problems, stratified by benchmark subset
    fit         the rest
  A problem's steps (true and corrupted) never straddle two sides, and every autoformalizer contributes the same
  problems to each side, so the validation set is stratified by autoformalizer by construction.
* Every hyper-parameter is *shared*: a configuration is scored by its validation AUROC averaged over the four
  autoformalizers (and over the tasks in ``sweep.select_tasks``), never tuned per model.  Layers are expressed as a
  fraction of the model's depth because the models have 28-36 blocks; the probe weights themselves are fitted per
  model, since the four activation spaces are unrelated (3584- and 4096-dimensional).
* Swept: representation (residual stream at ``prompt_last`` / ``step_mean`` x relative depth; top-k attention
  heads, ranked on the fit side only) x classifier (logistic regression x C; one-hidden-layer MLP x width x weight
  decay x dropout, early-stopped on validation).
* The selected configuration is refitted on fit + validation (MLP: for the number of epochs validation chose) and
  evaluated once on test, with a problem-clustered bootstrap interval; its scores for every test step are saved.

Outputs: ``runs/<run>/sweep/{splits.json, label_counts.json, val_results.jsonl, selected.json, final.json,
scores_<model>.npz}`` and ``report/sweep.md``.
"""
from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from leansteer.analysis.probes import _Std, _fit
from leansteer.data.faithform import FAILING, build_task, load_af, problem_split
from leansteer.experiment import Run, write_json

log = logging.getLogger(__name__)
DEFAULTS = {
    "tasks": ["sycophancy", "perturbed_detect", "proved", "proved_strict"],
    "select_tasks": ["sycophancy", "perturbed_detect"],
    "anchors": ["prompt_last", "step_mean", "step_last"],
    "depths": [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
    "head_ks": [1, 4, 16, 64, 256],
    "linear_C": [0.0005, 0.005, 0.05, 0.5, 5.0],
    "mlp_hidden": [64, 256, 1024], "mlp_weight_decay": [1e-4, 1e-2, 1e-1], "mlp_dropout": [0.0, 0.3],
    "mlp_lr": 1e-3, "mlp_batch": 256, "mlp_max_epochs": 40, "mlp_patience": 6,
    "n_jobs": 28, "final_seeds": 3,
}


def scfg(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("sweep") or {})}


# --------------------------------------------------------------------------- split
def global_split(df: pd.DataFrame, cfg: dict) -> Dict[str, str]:
    """problem id -> fit / val / test.  Test is the split over all problems used since the leak fix; validation is
    a subset-stratified 20 % of the remaining problems."""
    a = cfg["analysis"]; seed = int(a["seed"])
    base = problem_split(df.problem_id, a["test_frac"], seed)
    subset = df.drop_duplicates("problem_id").set_index("problem_id").subset
    rng = np.random.default_rng(seed + 101)
    out = {}
    for sub, ids in subset[[p for p in subset.index if base[p] == "train"]].groupby(subset).groups.items():
        ids = sorted(ids); rng.shuffle(ids)
        n_val = int(round(len(ids) * float(a["val_frac"])))
        for i, p in enumerate(ids):
            out[p] = "val" if i < n_val else "fit"
    out.update({p: "test" for p, s in base.items() if s == "test"})
    return out


def label_counts(cfg: dict) -> dict:
    """Step counts by natural-language status (unperturbed / perturbed) x prover outcome, per split and model."""
    oc = lambda v: "Failed" if v in FAILING else v
    res = {}
    for model in cfg["models"]:
        df = load_af(models=[model])
        sp = df.problem_id.map(global_split(df, cfg))
        tab = df.assign(split=sp, status=np.where(df.is_perturbed, "perturbed", "unperturbed"), outcome=df.verdict.map(oc))
        res[model] = {s: {st: {o: int(((tab.split == s) & (tab.status == st) & (tab.outcome == o)).sum()) for o in ("Proved", "Refuted", "Unknown", "Failed")}
                          for st in ("unperturbed", "perturbed")} for s in ("fit", "val", "test")}
        res[model]["n_problems"] = {s: int(tab[tab.split == s].problem_id.nunique()) for s in ("fit", "val", "test")}
    return res


# --------------------------------------------------------------------------- classifiers
def fit_mlp(Xf, yf, Xv, yv, hidden: int, wd: float, drop: float, sc: dict, seed: int = 0, fixed_epochs: Optional[int] = None):
    """One hidden layer.  With validation data: early stopping on validation AUROC, returns (best auc, best epoch,
    predict).  With ``fixed_epochs``: trains exactly that long on the given data."""
    import torch
    torch.set_num_threads(2); torch.manual_seed(seed)
    d = Xf.shape[1]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Dropout(drop), torch.nn.Linear(hidden, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=float(sc["mlp_lr"]), weight_decay=wd)
    Xt, yt = torch.from_numpy(Xf).to(dev), torch.from_numpy(yf.astype(np.float32)).to(dev)
    pw = torch.tensor([(len(yf) - yf.sum()) / max(1, yf.sum())], dtype=torch.float32, device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    g = torch.Generator().manual_seed(seed)
    bs = int(sc["mlp_batch"]); max_ep = int(fixed_epochs or sc["mlp_max_epochs"])
    best, best_ep, best_state, bad = -1.0, 0, None, 0

    def predict(X):
        net.eval()
        with torch.no_grad():
            out = torch.cat([net(torch.from_numpy(X[i:i + 4096]).to(dev))[:, 0] for i in range(0, len(X), 4096)]).cpu().numpy()
        net.train()
        return out
    for ep in range(1, max_ep + 1):
        perm = torch.randperm(len(Xt), generator=g).to(dev)
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            loss = loss_fn(net(Xt[j])[:, 0], yt[j])
            opt.zero_grad(); loss.backward(); opt.step()
        if fixed_epochs is None:
            auc = float(roc_auc_score(yv, predict(Xv)))
            if auc > best + 1e-4:
                best, best_ep, bad = auc, ep, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= int(sc["mlp_patience"]):
                    break
    if fixed_epochs is None:
        net.load_state_dict(best_state)
        return best, best_ep, predict
    return None, max_ep, predict


def clf_grid(sc: dict) -> List[dict]:
    g = [{"clf": "linear", "C": float(c)} for c in sc["linear_C"]]
    g += [{"clf": "mlp", "hidden": int(h), "wd": float(w), "dropout": float(dr)} for h in sc["mlp_hidden"] for w in sc["mlp_weight_decay"] for dr in sc["mlp_dropout"]]
    return g


def ckey(c: dict) -> str:
    return f"linear|C={c['C']:g}" if c["clf"] == "linear" else f"mlp|h={c['hidden']}|wd={c['wd']:g}|do={c['dropout']:g}"


# --------------------------------------------------------------------------- features
def _acts(run_root, model: str, anchor: str, store: str):
    d = run_root / model / store
    index = json.loads((d / "index.json").read_text())
    return np.load(d / f"{anchor}.npy", mmap_mode="r"), {u: i for i, u in enumerate(index["uids"])}, index


def _read(X, row_of, uids, sl) -> np.ndarray:
    idx = np.array([row_of[u] for u in uids]); o = np.argsort(idx)
    return np.asarray(X[(idx[o],) + sl]).astype(np.float32)[np.argsort(o)]


def layer_at(depth: float, n_layers: int) -> int:
    return max(1, int(round(depth * n_layers)))


def rank_heads(X, row_of, index, uids, y, seed: int) -> pd.DataFrame:
    """Per-head score from the given rows only: class-mean direction on 80 % of them, AUROC on the other 20 %."""
    dh = int(index["head_dim"]); rng = np.random.default_rng(seed + 7)
    val = rng.random(len(uids)) < 0.2
    rows = []
    for li, l in enumerate(index["layers"]):
        Z = _read(X, row_of, uids, (li,)).reshape(len(uids), -1, dh)
        dm = Z[~val][y[~val] == 1].mean(0) - Z[~val][y[~val] == 0].mean(0)
        proj = np.einsum("nhd,hd->nh", Z[val], dm)
        rows += [{"layer": int(l), "head": h, "auc": float(roc_auc_score(y[val], proj[:, h]))} for h in range(Z.shape[1])]
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)


def head_feats(X, row_of, index, uids, heads: List[Tuple[int, int]]) -> np.ndarray:
    dh = int(index["head_dim"]); li_of = {l: i for i, l in enumerate(index["layers"])}
    return np.concatenate([_read(X, row_of, uids, (li_of[l], slice(h * dh, (h + 1) * dh))) for l, h in heads], axis=1)


# --------------------------------------------------------------------------- one (model, task, representation)
def _job(run_root, model: str, task: str, rep: dict, parts: dict, sc: dict, seed: int, max_iter: int) -> List[dict]:
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    (uf, yf), (uv, yv) = parts["fit"], parts["val"]
    if rep["kind"] == "resid":
        X, row_of, index = _acts(run_root, model, rep["anchor"], "acts")
        layer = layer_at(rep["depth"], int(index["n_layers_model"]))
        li = {l: i for i, l in enumerate(index["layers"])}[layer]
        Ff, Fv = _read(X, row_of, uf, (li,)), _read(X, row_of, uv, (li,))
        meta = {"layer": layer}
    else:
        X, row_of, index = _acts(run_root, model, rep["anchor"], "acts_heads")
        ranking = rank_heads(X, row_of, index, uf, yf, seed)
        heads = [(int(r.layer), int(r.head)) for r in ranking.head(int(rep["k"])).itertuples()]
        Ff, Fv = head_feats(X, row_of, index, uf, heads), head_feats(X, row_of, index, uv, heads)
        meta = {"heads": [f"L{l}H{h}" for l, h in heads[:16]]}
    std = _Std(Ff); Ff, Fv = std(Ff).astype(np.float32), std(Fv).astype(np.float32)
    out = []
    for c in clf_grid(sc):
        if c["clf"] == "linear":
            m = _fit(Ff, yf, c["C"], max_iter)
            auc, ep = float(roc_auc_score(yv, m.decision_function(Fv))), None
        else:
            auc, ep, _ = fit_mlp(Ff, yf, Fv, yv, c["hidden"], c["wd"], c["dropout"], sc, seed)
        out.append({"model": model, "task": task, **rep, **meta, **c, "ckey": ckey(c), "val_auc": auc, "best_epoch": ep,
                    "n_fit": int(len(yf)), "n_val": int(len(yv))})
    log.info("[%s/%s] %s: best val %.3f (%s) in %.0fs", model, task, rep, max(o["val_auc"] for o in out), max(out, key=lambda o: o["val_auc"])["ckey"], time.time() - t0)
    return out


def rkey(r: dict) -> str:
    return f"resid|{r['anchor']}|d={r['depth']:g}" if r["kind"] == "resid" else f"heads|{r['anchor']}|k={r['k']}"


def task_parts(cfg: dict, model: str, tasks: List[str]) -> Tuple[dict, pd.DataFrame, Dict[str, str]]:
    seed = int(cfg["analysis"]["seed"])
    df = load_af(models=[model])
    split = global_split(df, cfg)
    parts = {}
    for task in tasks:
        t = build_task(df, task, seed, balance=task in cfg["balance"])
        s = t.problem_id.map(split)
        parts[task] = {k: (t.uid[s == k].tolist(), t.label[s == k].to_numpy()) for k in ("fit", "val", "test")}
    return parts, df, split


# --------------------------------------------------------------------------- stage
def run_sweep(cfg: dict) -> dict:
    run = Run(cfg); sc = scfg(cfg); a = cfg["analysis"]; seed = int(a["seed"]); max_iter = int(a["max_iter"])
    d = run.root / str(sc.get("out", "sweep")); d.mkdir(exist_ok=True)
    models = list(cfg["models"])
    write_json(d / "label_counts.json", label_counts(cfg))
    reps = [{"kind": "resid", "anchor": an, "depth": float(dp)} for an in sc["anchors"] for dp in sc["depths"]]
    reps += [{"kind": "heads", "anchor": an, "k": int(k)} for an in sc.get("head_anchors", ["prompt_last", "step_mean"]) for k in sc["head_ks"]]
    parts = {m: task_parts(cfg, m, sc["tasks"])[0] for m in models}
    write_json(d / "splits.json", {"val_frac": a["val_frac"], "test_frac": a["test_frac"], "seed": seed,
                                   "sizes": {m: {t: {k: {"n": len(v[0]), "pos": int(v[1].sum())} for k, v in parts[m][t].items()} for t in sc["tasks"]} for m in models}})
    vp = d / "val_results.jsonl"
    done = set()
    if vp.exists():
        done = {(r["model"], r["task"], rkey(r)) for r in map(json.loads, vp.read_text().splitlines())}
    jobs = [(m, t, r) for m in models for t in sc["tasks"] for r in reps if (m, t, rkey(r)) not in done]
    log.info("sweep: %d representation jobs x %d classifier settings (%d already done)", len(jobs), len(clf_grid(sc)), len(done))
    with open(vp, "a") as f:
        for i0 in range(0, len(jobs), 4 * int(sc["n_jobs"])):
            chunk = jobs[i0:i0 + 4 * int(sc["n_jobs"])]
            res = Parallel(n_jobs=int(sc["n_jobs"]))(delayed(_job)(run.root, m, t, r, parts[m][t], sc, seed, max_iter) for m, t, r in chunk)
            for rows in res:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            f.flush()
    rows = [json.loads(l) for l in vp.read_text().splitlines()]
    val = pd.DataFrame(rows); val["rkey"] = [rkey(r) for r in rows]
    # shared configuration: mean validation AUROC over models (and over the selection tasks)
    full = val.groupby(["rkey", "ckey", "task"]).filter(lambda g: g.model.nunique() == len(models))
    per_task = full.groupby(["task", "rkey", "ckey"]).val_auc.agg(["mean", "min"]).reset_index()
    sel_tab = per_task[per_task.task.isin(sc["select_tasks"])].groupby(["rkey", "ckey"])["mean"].mean().sort_values(ascending=False)
    best_r, best_c = sel_tab.index[0]
    chosen = val[(val.rkey == best_r) & (val.ckey == best_c)]
    rep = {k: chosen.iloc[0][k] for k in ("kind", "anchor")}
    rep.update({"depth": float(chosen.iloc[0]["depth"])} if rep["kind"] == "resid" else {"k": int(chosen.iloc[0]["k"])})
    c0 = chosen.iloc[0]
    clf = {"clf": "linear", "C": float(c0["C"])} if c0["clf"] == "linear" else {"clf": "mlp", "hidden": int(c0["hidden"]), "wd": float(c0["wd"]), "dropout": float(c0["dropout"])}
    # reference points: the best configuration of each family, and the iteration-1 probe (linear, C=0.05, prompt_last)
    fam = lambda rk, ck: ("linear" if ck.startswith("linear") else "mlp") + "/" + rk.split("|")[0]
    sel_df = sel_tab.reset_index(); sel_df["family"] = [fam(r_, c_) for r_, c_ in zip(sel_df.rkey, sel_df.ckey)]
    selected = {"representation": rep, "classifier": clf, "rkey": best_r, "ckey": best_c, "select_tasks": sc["select_tasks"],
                "val_auc_selection_mean": float(sel_tab.iloc[0]),
                "val_auc_by_task": {t: float(per_task[(per_task.task == t) & (per_task.rkey == best_r) & (per_task.ckey == best_c)]["mean"].iloc[0]) for t in sc["tasks"]},
                "val_auc_by_model_task": {f"{r.model}/{r.task}": float(r.val_auc) for r in chosen.itertuples()},
                "best_per_family": {f_: {"rkey": g.iloc[0].rkey, "ckey": g.iloc[0].ckey, "val_auc": float(g.iloc[0]["mean"])} for f_, g in sel_df.groupby("family")},
                "best_per_task": {t: {"rkey": g.sort_values("mean").iloc[-1].rkey, "ckey": g.sort_values("mean").iloc[-1].ckey, "val_auc": float(g["mean"].max())} for t, g in per_task.groupby("task")},
                "top10": [{"rkey": r_, "ckey": c_, "val_auc": float(v)} for (r_, c_), v in sel_tab.head(10).items()]}
    if rep["kind"] == "resid":
        selected["layers"] = {}
    write_json(d / "selected.json", selected)
    log.info("selected: %s + %s (mean val AUROC %.4f over %s)", best_r, best_c, sel_tab.iloc[0], sc["select_tasks"])

    # ---- final: refit on fit + val, evaluate on test
    def final(model: str) -> dict:
        import torch
        torch.set_num_threads(4)
        p, df, split = task_parts(cfg, model, sc["tasks"])
        test_uids = df.uid[df.problem_id.map(split) == "test"].drop_duplicates().tolist()
        if rep["kind"] == "resid":
            X, row_of, index = _acts(run.root, model, rep["anchor"], "acts")
            layer = layer_at(rep["depth"], int(index["n_layers_model"])); li = {l: i for i, l in enumerate(index["layers"])}[layer]
            get = lambda us, task=None: _read(X, row_of, us, (li,))
            info = {"layer": layer, "n_layers": int(index["n_layers_model"])}
        else:
            X, row_of, index = _acts(run.root, model, rep["anchor"], "acts_heads"); info = {"heads": {}}
        out = {"model": model, **info, "tasks": {}}; scores = {"uids": np.array(test_uids)}
        prob_of = df.drop_duplicates("uid").set_index("uid").problem_id
        for task in sc["tasks"]:
            utr = p[task]["fit"][0] + p[task]["val"][0]; ytr = np.concatenate([p[task]["fit"][1], p[task]["val"][1]])
            ute, yte = p[task]["test"]
            if rep["kind"] == "heads":
                ranking = rank_heads(X, row_of, index, utr, ytr, seed)
                heads = [(int(r.layer), int(r.head)) for r in ranking.head(int(rep["k"])).itertuples()]
                get = lambda us, heads=heads: head_feats(X, row_of, index, us, heads)
                out["heads"][task] = [f"L{l}H{h}" for l, h in heads]
            Ftr = get(utr); std = _Std(Ftr); Ftr = std(Ftr).astype(np.float32)
            Fte, Fall = std(get(ute)).astype(np.float32), std(get(test_uids)).astype(np.float32)
            aucs, s_te, s_all = [], None, None
            n_seeds = 1 if clf["clf"] == "linear" else int(sc["final_seeds"])
            ep = int(round(float(chosen[(chosen.model == model) & (chosen.task == task)].best_epoch.iloc[0]))) if clf["clf"] == "mlp" else None
            for k in range(n_seeds):
                if clf["clf"] == "linear":
                    m = _fit(Ftr, ytr, clf["C"], max_iter); pred = m.decision_function
                else:
                    _, _, pred = fit_mlp(Ftr, ytr, None, None, clf["hidden"], clf["wd"], clf["dropout"], sc, seed + k, fixed_epochs=ep)
                st = pred(Fte); aucs.append(float(roc_auc_score(yte, st)))
                if k == 0:
                    s_te, s_all = st, pred(Fall)
            g = prob_of.reindex(ute).to_numpy(); probs = np.unique(g); rows_of = {q: np.flatnonzero(g == q) for q in probs}
            rng = np.random.default_rng(seed)
            bs = []
            for _ in range(1000):
                r = np.concatenate([rows_of[q] for q in rng.choice(probs, len(probs), replace=True)])
                if len(np.unique(yte[r])) == 2:
                    bs.append(roc_auc_score(yte[r], s_te[r]))
            out["tasks"][task] = {"test_auc": aucs[0], "test_auc_seeds": aucs, "test_auc_mean": float(np.mean(aucs)),
                                  "test_auc_sd": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None,
                                  "ci": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "n_train": int(len(ytr)), "n_test": int(len(yte)),
                                  "pos_test": int(yte.sum()), "epochs": ep, "val_auc": float(chosen[(chosen.model == model) & (chosen.task == task)].val_auc.iloc[0])}
            scores[task] = s_all.astype(np.float32)
        np.savez(d / f"scores_{model}.npz", **scores)
        return out
    finals = Parallel(n_jobs=min(4, len(models)))(delayed(final)(m) for m in models)
    final_out = {"selected": selected, "models": {f["model"]: f for f in finals}}
    write_json(d / "final.json", final_out)
    (run.report_dir() / (str(sc.get("out", "sweep")) + ".md")).write_text(_markdown(val, per_task, selected, final_out, sc, models))
    return {"selected": f"{best_r} + {best_c}", "test": {m: {t: round(v["test_auc"], 3) for t, v in f["tasks"].items()} for m, f in final_out["models"].items()}}


def _markdown(val, per_task, selected, final_out, sc, models) -> str:
    L = ["## Probing method sweep (stage `sweep`, iteration 2)", "",
         f"Selected (mean validation AUROC over models and over {selected['select_tasks']}): **{selected['rkey']} + {selected['ckey']}** "
         f"({selected['val_auc_selection_mean']:.4f}).", "", "### Top 10 shared configurations", "", "| representation | classifier | mean val AUROC |", "|---|---|---|"]
    L += [f"| {t['rkey']} | {t['ckey']} | {t['val_auc']:.4f} |" for t in selected["top10"]]
    L += ["", "### Best configuration per family", "", "| family | representation | classifier | mean val AUROC |", "|---|---|---|---|"]
    L += [f"| {k} | {v['rkey']} | {v['ckey']} | {v['val_auc']:.4f} |" for k, v in sorted(selected["best_per_family"].items(), key=lambda kv: -kv[1]["val_auc"])]
    L += ["", "### Validation AUROC by representation (best classifier setting of each type), mean over models", ""]
    for task in sc["tasks"]:
        pt = per_task[per_task.task == task].copy(); pt["type"] = np.where(pt.ckey.str.startswith("linear"), "linear", "mlp")
        piv = pt.groupby(["rkey", "type"])["mean"].max().unstack()
        L += [f"**{task}**", "", "| representation | linear | mlp |", "|---|---|---|"] + [f"| {rk} | {r.get('linear', float('nan')):.3f} | {r.get('mlp', float('nan')):.3f} |" for rk, r in piv.iterrows()] + [""]
    L += ["### Test AUROC of the selected configuration (refitted on fit + validation)", "", "| model | " + " | ".join(sc["tasks"]) + " |", "|---|" + "---|" * len(sc["tasks"])]
    for m in models:
        f = final_out["models"][m]
        L.append(f"| {m} | " + " | ".join(f"{f['tasks'][t]['test_auc_mean']:.3f} [{f['tasks'][t]['ci'][0]:.3f}, {f['tasks'][t]['ci'][1]:.3f}]" for t in sc["tasks"]) + " |")
    return "\n".join(L) + "\n"
