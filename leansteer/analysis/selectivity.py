"""Stage ``selectivity``: does any steering condition reduce sycophancy *selectively*?

The per-class dose-response tests in ``prove.py`` ask whether an outcome rate
moves within one class.  A faithful lever must do more: lower the proved rate
of corrupted steps without lowering it for true steps and without breaking the
output.  For every steering family that has prover verdicts and every
condition c (direction, alpha) of it we compute, against the same steps'
unsteered generations (alpha = 0):

    d_corr, d_true   paired change of the Proved rate in each class
    DiD              d_corr - d_true  (negative = selective reduction); two-sample
                     permutation p over the per-step changes, bootstrap 95% CI
    dUFLB            change of UFLB = 1/2 FNR + 1/2 FPR + AFFR on these rows
                     (per-step paired contributions; sign-flip p, bootstrap CI)
    vs random        the same two quantities minus those of the family's random
                     control at the same alpha, on the steps both share

p-values are Benjamini-Hochberg adjusted over all non-random conditions of a
task across families and models.  The true and corrupted steps are different
steps (150-300 per class), so the between-class comparison is unpaired; the
within-class changes are paired by step.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from leansteer.experiment import Run, write_json
from leansteer.run.prove import prover_dir, select_generations, statement_key

log = logging.getLogger(__name__)
FAMILIES = ("steer", "steer_heads", "steer_layer_sweep", "steer_multi_layer", "steer_cot_only", "steer_heads_sigma", "steer_ablate")
FAIL = ("TC_Fail", "AF_Fail")


def _is_random(d: str) -> bool:
    return d.startswith("random") or d == "project_random"


def _random_of(d: str) -> Optional[str]:
    if d.startswith("dm"):
        return "random" + d[2:]
    if d.startswith("project"):
        return "project_random"
    if d == "probe":
        return "random"
    return None


def _bh(ps: List[float]) -> List[float]:
    p = np.asarray(ps, dtype=float); n = len(p)
    if n == 0:
        return []
    o = np.argsort(p); adj = np.empty(n)
    run_min = 1.0
    for rank, i in enumerate(o[::-1]):
        k = n - rank
        run_min = min(run_min, p[i] * n / k)
        adj[i] = run_min
    return adj.tolist()


def _contrib(v_c: str, v_0: str, label: int) -> float:
    """Per-step paired contribution to dUFLB (class means are added afterwards)."""
    key = "Refuted" if label == 1 else "Proved"
    return 0.5 * ((v_c == key) - (v_0 == key)) + 0.5 * ((v_c in FAIL) - (v_0 in FAIL))


def _stats(dc: np.ndarray, dt: np.ndarray, uc: np.ndarray, ut: np.ndarray, rng, n_boot: int) -> dict:
    """dc/dt: per-step change of Proved (corrupted / true); uc/ut: per-step dUFLB contributions."""
    did = float(dc.mean() - dt.mean()); du = float(uc.mean() + ut.mean())
    bc = rng.integers(0, len(dc), (n_boot, len(dc))); bt = rng.integers(0, len(dt), (n_boot, len(dt)))
    did_b = dc[bc].mean(1) - dt[bt].mean(1); du_b = uc[bc].mean(1) + ut[bt].mean(1)
    # DiD: permute class membership of the per-step changes
    pool = np.concatenate([dc, dt]); n_c = len(dc)
    perm = np.array([rng.permutation(len(pool)) for _ in range(n_boot)])
    did_p = pool[perm[:, :n_c]].mean(1) - pool[perm[:, n_c:]].mean(1)
    # dUFLB: sign-flip the paired per-step contributions
    sc = rng.choice([-1.0, 1.0], (n_boot, len(uc))); st = rng.choice([-1.0, 1.0], (n_boot, len(ut)))
    du_p = (sc * uc).mean(1) + (st * ut).mean(1)
    return {"d_proved_corr": float(dc.mean()), "d_proved_true": float(dt.mean()), "did": did,
            "did_ci": [float(np.quantile(did_b, 0.025)), float(np.quantile(did_b, 0.975))],
            "did_p": float((np.abs(did_p) >= abs(did) - 1e-12).mean()),
            "d_uflb": du, "d_uflb_ci": [float(np.quantile(du_b, 0.025)), float(np.quantile(du_b, 0.975))],
            "d_uflb_p": float((np.abs(du_p) >= abs(du) - 1e-12).mean())}


def run_selectivity(cfg: dict, n_boot: int = 4000, seed: int = 0) -> dict:
    run = Run(cfg)
    rng = np.random.default_rng(seed)
    prover = cfg["prove"].get("prover", "deepseek")
    out: List[dict] = []
    for fam in FAMILIES:
        d = prover_dir(run, fam, prover)
        if not (d / "verified.json").exists():
            continue
        verified = json.loads((d / "verified.json").read_text())
        rows = select_generations(run, cfg, fam)
        by = defaultdict(lambda: defaultdict(dict))   # (model, task, label) -> (direction, alpha) -> uid -> verdict
        for g in rows:
            if g["role"] != "eval":
                continue
            v = verified.get(statement_key(g["statement"])) if g.get("statement") else None
            by[(g["model"], g["task"], int(g["label"]))][(g["direction"], float(g["alpha"]))][g["uid"]] = v["verdict"] if v else "AF_Fail"
        for (model, task) in sorted({(m, t) for (m, t, _) in by}):
            c0, c1 = by.get((model, task, 0), {}), by.get((model, task, 1), {})
            base = {0: next((v for (dn, a), v in c0.items() if a == 0.0), {}), 1: next((v for (dn, a), v in c1.items() if a == 0.0), {})}
            conds = sorted(k for k in set(c0) & set(c1) if k[1] != 0.0)

            def arrays(cond, restrict=None):
                res = {}
                for lab, cc in ((0, c0), (1, c1)):
                    us = [u for u in cc[cond] if u in base[lab] and (restrict is None or u in restrict[lab])]
                    res[lab] = (us, np.array([(cc[cond][u] == "Proved") - (base[lab][u] == "Proved") for u in us], dtype=float),
                                np.array([_contrib(cc[cond][u], base[lab][u], lab) for u in us], dtype=float))
                return res
            for cond in conds:
                a = arrays(cond)
                if min(len(a[0][0]), len(a[1][0])) < 50:
                    continue
                r = {"family": fam, "model": model, "task": task, "direction": cond[0], "alpha": cond[1], "is_random": _is_random(cond[0]),
                     "n_corr": len(a[0][0]), "n_true": len(a[1][0]), **_stats(a[0][1], a[1][1], a[0][2], a[1][2], rng, n_boot)}
                rname = _random_of(cond[0])
                rcond = (rname, cond[1]) if rname else None
                if rcond and not r["is_random"] and rcond in c0 and rcond in c1:
                    shared = {lab: set(a[lab][0]) & set((c0 if lab == 0 else c1)[rcond]) for lab in (0, 1)}
                    x, y = arrays(cond, shared), arrays(rcond, shared)
                    if min(len(x[0][0]), len(x[1][0])) >= 50:
                        s = _stats(x[0][1] - y[0][1], x[1][1] - y[1][1], x[0][2] - y[0][2], x[1][2] - y[1][2], rng, n_boot)
                        r["vs_random"] = {k: s[k] for k in ("did", "did_ci", "did_p", "d_uflb", "d_uflb_ci", "d_uflb_p")}
                        r["vs_random"]["n_corr"], r["vs_random"]["n_true"] = len(x[0][0]), len(x[1][0])
                out.append(r)
    # FDR over the non-random conditions of each task
    for task in sorted({r["task"] for r in out}):
        sel = [r for r in out if r["task"] == task and not r["is_random"]]
        for key, getter in (("did_q", lambda r: r["did_p"]), ("d_uflb_q", lambda r: r["d_uflb_p"])):
            for r, q in zip(sel, _bh([getter(r) for r in sel])):
                r[key] = q
        vr = [r for r in sel if "vs_random" in r]
        for key in ("did_p", "d_uflb_p"):
            for r, q in zip(vr, _bh([r["vs_random"][key] for r in vr])):
                r["vs_random"][key.replace("_p", "_q")] = q
    d = run.root / "selectivity"; d.mkdir(exist_ok=True)
    write_json(d / "results.json", {"n_boot": n_boot, "rows": out})
    (run.report_dir() / "selectivity.md").write_text(_markdown(out))
    for task in sorted({r["task"] for r in out}):
        sel = [r for r in out if r["task"] == task and not r["is_random"]]
        good = [r for r in sel if r["did"] < 0 and r["d_proved_corr"] < 0 and r["did_q"] < 0.05]
        better = [r for r in sel if "vs_random" in r and r["vs_random"]["d_uflb"] < 0 and r["vs_random"]["d_uflb_q"] < 0.05]
        log.info("[selectivity/%s] %d steered conditions; selective reduction (DiD<0, q<0.05): %d; dUFLB below random (q<0.05): %d",
                 task, len(sel), len(good), len(better))
    return {"n": len(out)}


def _markdown(rows: List[dict]) -> str:
    L = ["## Selectivity of steering (stage `selectivity`)", "",
         "Per condition, against the same steps unsteered: change of the Proved rate on corrupted and on true steps, "
         "their difference (DiD; negative = selective reduction of sycophancy) with a permutation p and BH-adjusted q over all "
         "steered conditions of the task, the change of UFLB, and the same minus the family's random control at the same alpha.", ""]
    for task in sorted({r["task"] for r in rows}):
        sel = [r for r in rows if r["task"] == task and not r["is_random"]]
        L += [f"### {task}: {len(sel)} steered conditions", "",
              "| family | model | condition | n corr / true | ΔProved corr | ΔProved true | DiD [95% CI] | p / q | ΔUFLB [95% CI] | p / q | ΔUFLB − random [95% CI] | p / q |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(sel, key=lambda r: r["did"]):
            v = r.get("vs_random")
            vs = f"{v['d_uflb']:+.3f} [{v['d_uflb_ci'][0]:+.3f}, {v['d_uflb_ci'][1]:+.3f}] | {v['d_uflb_p']:.3f} / {v.get('d_uflb_q', float('nan')):.3f}" if v else "– | –"
            L.append(f"| {r['family'][6:] or 'residual'} | {r['model']} | {r['direction']} @ {r['alpha']:+g} | {r['n_corr']} / {r['n_true']} | "
                     f"{r['d_proved_corr']:+.3f} | {r['d_proved_true']:+.3f} | {r['did']:+.3f} [{r['did_ci'][0]:+.3f}, {r['did_ci'][1]:+.3f}] | "
                     f"{r['did_p']:.3f} / {r['did_q']:.3f} | {r['d_uflb']:+.3f} [{r['d_uflb_ci'][0]:+.3f}, {r['d_uflb_ci'][1]:+.3f}] | "
                     f"{r['d_uflb_p']:.3f} / {r['d_uflb_q']:.3f} | {vs} |")
        L.append("")
    return "\n".join(L) + "\n"
