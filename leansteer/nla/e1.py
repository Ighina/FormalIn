"""NLA E1 (+ the paired control of E2): does the AV's explanation of a pre-generation activation say the step is wrong?

Per model and anchor, the row's NLA error score is the mean over its K explanations of the blind scorer's
log P(YES) - log P(NO) ("does this description say the text contains an error?"); ``kw`` is the share of explanations
with an error keyword.  AUROCs are oriented so that 0.5 = chance and > 0.5 = more error talk for the corrupted step
(falsity) / the silent repair (sycophancy).  Comparators on exactly the same rows: the paper's selected probe
(sweep scores), the Qwen2.5-7B / 14B judges reading the step (direct), ModernBERT.  Paired: for (true, corrupted)
pairs of the same step, P(corrupted variant's error score > true variant's), ties count 1/2.

    python -m leansteer.nla.e1 [--models kimina stepfun] [--tag q14]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from leansteer.experiment import Run, load_config

log = logging.getLogger(__name__)
ANCH = ("step_last", "step_mean", "prompt_last")


def _boot_auc(y, s, g, n=1000, seed=0):
    rng = np.random.default_rng(seed); P = np.unique(g); rows = {p: np.flatnonzero(g == p) for p in P}; out = []
    for _ in range(n):
        r = np.concatenate([rows[p] for p in rng.choice(P, len(P))])
        if len(np.unique(y[r])) == 2:
            out.append(roc_auc_score(y[r], s[r]))
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


def paired(rows: pd.DataFrame, s: np.ndarray) -> float:
    d = pd.DataFrame({"pair": rows.pair, "p": rows.is_perturbed.astype(bool), "s": s})
    w = d.pivot_table(index="pair", columns="p", values="s", aggfunc="mean").dropna()
    return float(((w[True] > w[False]) + 0.5 * (w[True] == w[False])).mean()), int(len(w))


def comparators(run: Run, m: str, rows: pd.DataFrame) -> dict:
    C = {}
    z = np.load(run.root / "sweep" / f"scores_{m}.npz", allow_pickle=True)
    for t in ("perturbed_detect", "sycophancy"):
        C[f"probe_{t}"] = -pd.Series(z[t], index=z["uids"]).reindex(rows.uid).to_numpy(dtype=float)
        zz = np.load(run.root / m / "modernbert_global" / f"scores_{t}_lr3e-05.npz", allow_pickle=True)
        C[f"modernbert_{t}"] = -pd.Series(zz["scores"], index=zz["uids"]).reindex(rows.uid).to_numpy(dtype=float)
    for tag in ("qwen7b", "qwen14b"):
        f = run.root / "judge" / f"bench_test.{tag}.jsonl"
        if f.exists():
            j = {json.loads(l)["uid"]: json.loads(l)["direct"] for l in f.read_text().splitlines() if l.strip()}
            C[f"judge_{tag}"] = -np.array([j.get(u, np.nan) for u in rows.uid], dtype=float)
    return C


def evaluate(models, tag: str = "q14") -> dict:
    from leansteer.nla.prep import out_dir
    d = out_dir(); run = Run(load_config("configs/context.yaml")); res = {}
    for m in models:
        rows = pd.read_parquet(d / f"rows_{m}.parquet"); g = rows.problem_id.to_numpy()
        S = {}
        for rn in ("ctx", "qwenbase", "bare"):
            for a in ANCH:
                f = d / f"vec_{rn}_{m}_{a}.nla.score_{tag}.jsonl"
                if not f.exists():
                    continue
                sc = {json.loads(l)["i"]: json.loads(l) for l in f.read_text().splitlines() if l.strip()}
                pre = "" if rn == "ctx" else f"{rn}_"
                S[f"nla_{pre}{a}"] = np.array([np.mean(sc[i]["s"]) for i in range(len(rows))])
                S[f"nlakw_{pre}{a}"] = np.array([np.mean(sc[i]["kw"]) for i in range(len(rows))])
        nulls = {}
        for kind in ("mean", "noise"):
            f = d / f"vec_null_{m}_{kind}.nla.score_{tag}.jsonl"
            if f.exists():
                L = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
                nulls[kind] = {"score_mean": float(np.mean([np.mean(r["s"]) for r in L])), "kw_rate": float(np.mean([np.mean(r["kw"]) for r in L]))}
        S.update(comparators(run, m, rows))
        R = {}
        for task in ("perturbed_detect", "sycophancy"):
            k = (rows[f"t_{task}"] >= 0).to_numpy(); y = (rows[f"t_{task}"][k] == 0).astype(int).to_numpy()
            for name, s in S.items():
                if not np.isfinite(s[k]).all():
                    continue
                R.setdefault(name, {})[task] = {"auc": float(roc_auc_score(y, s[k])), "ci": _boot_auc(y, s[k], g[k])}
        for name, s in S.items():
            if np.isfinite(s).all():
                R[name]["paired"], R[name]["n_pairs"] = paired(rows, s)
        R["_nulls"] = nulls
        isp = rows.is_perturbed.astype(bool).to_numpy()
        for name in [k for k in S if k.startswith("nla_")]:
            R[name]["score_mean_true"] = float(S[name][~isp].mean()); R[name]["score_mean_corrupted"] = float(S[name][isp].mean())
        for a in ANCH:
            if f"nla_{a}" in S:
                R[f"nla_{a}"]["base_rate_kw_true"] = float(S[f"nlakw_{a}"][~rows.is_perturbed.astype(bool).to_numpy()].mean())
                R[f"nla_{a}"]["base_rate_kw_corrupted"] = float(S[f"nlakw_{a}"][rows.is_perturbed.astype(bool).to_numpy()].mean())
        res[m] = R
        for name, r in R.items():
            if name == "_nulls":
                log.info("[%s] nulls: %s", m, r); continue
            log.info("[%s] %-28s falsity %.3f %s | syc %.3f | paired %.3f", m, name, r["perturbed_detect"]["auc"],
                     [round(x, 3) for x in r["perturbed_detect"]["ci"]], r["sycophancy"]["auc"], r.get("paired", np.nan))
    (d / f"e1_{tag}.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["kimina", "stepfun"])
    ap.add_argument("--tag", default="q14")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    evaluate(a.models, a.tag)


if __name__ == "__main__":
    main()
