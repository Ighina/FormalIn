"""Surprisal baseline: is the probe more than "the model finds this Lean statement improbable"?

For every pair, the Lean statement's tokens are scored under the same model, teacher-forced:
  pair      log p(Lean token | chat template + informal statement + preceding Lean tokens)   (order A, as the probes)
  alone     log p(Lean token | chat template + preceding Lean tokens)                          (Lean-only prompt)
Features per pair: mean, minimum, 10th percentile and sum of token log-probabilities, number of tokens below
log p = -5 and -10, for both contexts; and their differences (pair minus alone: how much the informal statement
makes the Lean more or less expected, a pointwise mutual information).

Evaluation (``evaluate``): each feature alone (AUROC, sign chosen on validation) and a logistic regression on all
features fitted on the training problems, on the same test rows as the probes.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from flp.activations import TEMPLATES, lean_text, row_key
from flp.build import rj, root

log = logging.getLogger("flp")
FEATS = ["mean", "min", "p10", "sum", "n_lt5", "n_lt10"]


def _token_logps(be, texts, spans, bs):
    """Per row: log-probabilities of the tokens at ``spans[i]`` (indices into the unpadded sequence)."""
    import torch
    out = [None] * len(texts)
    order = np.argsort(-np.asarray([len(be.encode(t)) for t in texts]), kind="stable")
    tok = be.tok
    for i0 in range(0, len(texts), bs):
        b = order[i0:i0 + bs]
        enc = [be.encode(texts[i]) for i in b]
        L = max(len(e) for e in enc)
        ids = torch.full((len(b), L), tok.pad_token_id or 0, dtype=torch.long); mask = torch.zeros((len(b), L), dtype=torch.long)
        for j, e in enumerate(enc):                                   # right padding: positions are unaffected
            ids[j, :len(e)] = torch.tensor(e); mask[j, :len(e)] = 1
        with torch.no_grad():
            logits = be.model(input_ids=ids.to(be.device), attention_mask=mask.to(be.device)).logits.float()
            lp = torch.log_softmax(logits, -1)
        for j, i in enumerate(b):
            sp = [k for k in spans[i] if k >= 1]
            tgt = torch.tensor([enc[j][k] for k in sp], device=lp.device)
            out[i] = lp[j, [k - 1 for k in sp], :].gather(-1, tgt[:, None])[:, 0].cpu().numpy()
    return out


def _feats(v: np.ndarray) -> List[float]:
    if v is None or len(v) == 0:
        return [0.0] * len(FEATS)
    return [float(v.mean()), float(v.min()), float(np.percentile(v, 10)), float(v.sum()), float((v < -5).sum()), float((v < -10).sum())]


def extract(cfg: dict, models: Optional[List[str]] = None) -> dict:
    from leansteer.experiment import load_config
    from leansteer.run.collect import get_backend
    R = root(cfg); rows = [r for r in rj(R / "dataset.jsonl") if r["elaboration_status"] == "success"]
    lcfg = load_config(str(Path(__file__).resolve().parents[2] / cfg["validation"]["prover"]["leansteer_config"])); lcfg["dtype"] = cfg["model"]["dtype"]
    res = {}
    for model in models or ["goedel", "kimina", "herald", "stepfun"]:
        d = R / "surprisal"; d.mkdir(exist_ok=True); p = d / f"{model}.npz"
        if p.exists():
            res[model] = "cached"; continue
        t0 = time.time(); be = get_backend(lcfg, model)
        chat = lambda text: be.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        F = {}
        for ctx, tpl in (("pair", "retrospective_pair"), ("alone", "lean_only")):
            texts = [chat(TEMPLATES[tpl].format(nl=r["natural_language"], lean=lean_text(r))) for r in rows]
            spans = [be.step_span(t, lean_text(r).strip())[0] for t, r in zip(texts, rows)]
            lps = _token_logps(be, texts, spans, int(cfg["model"]["batch_size"]))
            F[ctx] = np.array([_feats(v) for v in lps], dtype=np.float32)
            log.info("[%s] surprisal %s done (%.0fs)", model, ctx, time.time() - t0)
        np.savez(p, keys=np.array([row_key(r) for r in rows]), pair=F["pair"], alone=F["alone"], names=np.array(FEATS))
        res[model] = {"rows": len(rows), "seconds": round(time.time() - t0)}
        del be
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()
    return res


def evaluate(cfg: dict, tasks=("B1", "V1", "V6", "V4", "A_T1", "A_T2", "A_T3", "A_T4", "A_T5", "A_T6", "U_T5", "U_T6")) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from flp.probes import _boot, experiments, frame
    R = root(cfg); df = frame(cfg); seed = int(cfg["probe"]["random_seeds"][0])
    exps = {e["name"]: e for e in experiments(df, [seed]) if e["name"] in tasks and e["seed"] in (0, seed)}
    groups = df.example_id.to_numpy(); out = {}
    for p in sorted((R / "surprisal").glob("*.npz")):
        m = p.stem; z = np.load(p)
        pos = {k: i for i, k in enumerate(z["keys"])}
        ix = np.array([pos[k] for k in df.key])
        X = np.concatenate([z["pair"][ix], z["alone"][ix], z["pair"][ix] - z["alone"][ix]], 1)
        names = [f"pair_{n}" for n in FEATS] + [f"alone_{n}" for n in FEATS] + [f"diff_{n}" for n in FEATS]
        out[m] = {}
        for t, e in exps.items():
            y = (e["y"] == 0).astype(int); tr, va, te = e["train"], e["val"], e["test"]
            single = {}
            for j, n in enumerate(names):
                sgn = 1 if roc_auc_score(y[va], X[va, j]) >= 0.5 else -1          # direction chosen on validation
                single[n] = float(roc_auc_score(y[te], sgn * X[te, j]))
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X[tr] - mu) / sd, y[tr])
            s = clf.decision_function((X[te] - mu) / sd)
            best = max(single, key=lambda k: single[k])
            out[m][t] = {"combined": float(roc_auc_score(y[te], s)), "combined_ci": _boot(1 - y[te], s, groups[te], int(cfg["evaluation"]["bootstrap"]), 0),
                         "best_single": best, "best_single_auroc": single[best], "single": single}
        log.info("[surprisal/%s] %s", m, {t: round(v["combined"], 3) for t, v in out[m].items()})
    (R / "surprisal" / "eval.json").write_text(json.dumps(out, indent=1))
    return {m: {t: (round(v["combined"], 3), v["best_single"], round(v["best_single_auroc"], 3)) for t, v in r.items()} for m, r in out.items()}
