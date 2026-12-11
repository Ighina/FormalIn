"""Score real-error pairs (ProofNet-Verified, Ground False labels) with checkers trained on synthetic edits.

All detectors are trained on the scale run's synthetic data only (task "ALL" of flp.lora: any certified T1-T4 edit
against originals and proved-equivalent rewrites); nothing is fitted on the real pairs.
  probe      top 64 attention heads at the last Lean token (informal statement first), logistic regression
  LoRA       scores written by flp.lora.train_lora (retrained with saved weights)
  surprisal  logistic regression on token surprisal features, fitted on the same synthetic rows
  judge      Qwen2.5-7B-Instruct, one-word faithfulness answer (no training)
Activations for the real pairs are computed one row at a time (no padding).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.metrics import roc_auc_score

from flp.activations import TEMPLATES, lean_text, position_files
from flp.build import root

log = logging.getLogger("flp")
EV = Path("/scratch/users/iacopog/leansteer/new_plan/evalsets")


def _rows():
    return [json.loads(l) for l in (EV / "ground_false.jsonl").read_text().splitlines()]


def _backend(cfg, model, device):
    from leansteer.experiment import load_config
    from leansteer.run.collect import get_backend
    l = load_config(str(Path(__file__).resolve().parents[2] / cfg["validation"]["prover"]["leansteer_config"])); l["dtype"] = cfg["model"]["dtype"]; l["device"] = device
    return get_backend(l, model)


def extract(cfg, model="goedel", device="cpu") -> Path:
    """Head outputs at the last Lean token (order A) and surprisal features, one row at a time."""
    from flp import surprisal as S
    rows = _rows(); p = EV / f"gf_{model}.npz"
    if p.exists():
        return p
    be = _backend(cfg, model, device); be.capture_layers = list(range(be.n_layers + 1)); t0 = time.time()
    chat = lambda text: be.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    texts = [chat(TEMPLATES["retrospective_pair"].format(nl=r["natural_language"], lean=lean_text(r))) for r in rows]
    alone = [chat(TEMPLATES["lean_only"].format(lean=lean_text(r))) for r in rows]
    H = []
    for i, (t, r) in enumerate(zip(texts, rows)):
        sp, n = be.step_span(t, lean_text(r).strip()); w = np.zeros(n, dtype=np.float32); w[(sp or [n - 1])[-1]] = 1.0
        H.append(be.capture([t], {"x": [w]}, component="heads").anchors["x"][0].astype(np.float16))
        if i % 100 == 0:
            log.info("[gf/%s] heads %d/%d (%.0fs)", model, i, len(rows), time.time() - t0)
    spans = [be.step_span(t, lean_text(r).strip())[0] for t, r in zip(texts, rows)]
    spans_a = [be.step_span(t, lean_text(r).strip())[0] for t, r in zip(alone, rows)]
    pair = np.array([S._feats(v) for v in S._token_logps(be, texts, spans, 1)], dtype=np.float32)
    al = np.array([S._feats(v) for v in S._token_logps(be, alone, spans_a, 1)], dtype=np.float32)
    np.savez(p, keys=np.array([r["pair_id"] for r in rows]), heads=np.stack(H), surprisal_pair=pair, surprisal_alone=al)
    log.info("[gf/%s] done in %.0fs", model, time.time() - t0)
    return p


def judge(cfg, tag="qwen7b", device="cpu") -> Path:
    """One-word faithfulness answer (same prompt as flp.judges), score = log P(TRUE) - log P(FALSE)."""
    import torch
    from flp import judges as J
    p = EV / f"gf_judge_{tag}.json"
    if p.exists():
        return p
    rows = _rows(); tok, model = J._load(J.JUDGES[tag], device); ids = J._answer_ids(tok); out = {}
    with torch.no_grad():
        for r in rows:
            t = tok.apply_chat_template([{"role": "user", "content": J.DIRECT.format(nl=r["natural_language"], lean=lean_text(r))}], tokenize=False, add_generation_prompt=True)
            lp = torch.log_softmax(model(**tok([t], return_tensors="pt", add_special_tokens=False).to(device)).logits[0, -1].float(), -1)
            out[r["pair_id"]] = float(torch.logsumexp(lp[ids["TRUE"]], 0) - torch.logsumexp(lp[ids["FALSE"]], 0))
    p.write_text(json.dumps(out)); return p


def _train_probe_and_surprisal(cfg, model="goedel"):
    """Probe and surprisal classifier fitted on the synthetic ALL task (training problems), applied to the real pairs."""
    from sklearn.linear_model import LogisticRegression
    from flp.lora import task_sets
    from flp.positions import _top_heads
    from flp.probes import frame
    from flp.sweep import clfs, fit_score
    R = root(cfg); df = frame(cfg); tr, va, te, y = task_sets(df)
    d = R / "activations" / model; hd = json.loads((d / "heads_index.json").read_text())["head_dim"]
    Z = np.asarray(np.load(position_files(d, "A_lean_last")[1], mmap_mode="r")).astype(np.float32); Z = Z.reshape(Z.shape[0], Z.shape[1], -1, hd)
    top = _top_heads(Z, tr, y[tr], 64, 42); X = np.concatenate([Z[:, l, h] for l, h in top], 1)
    clf = next(c for c in clfs() if c["key"] == "linear|C=0.01")
    v, pred, _ = fit_score(clf, X[tr], y[tr], X[va], y[va], 42)
    g = np.load(EV / f"gf_{model}.npz"); G = g["heads"].astype(np.float32).reshape(len(g["keys"]), Z.shape[1], -1, hd)
    probe = pred(np.concatenate([G[:, l, h] for l, h in top], 1))
    # surprisal classifier on the synthetic rows
    zs = np.load(R / "surprisal" / f"{model}.npz"); pos = {k: i for i, k in enumerate(zs["keys"])}; ix = np.array([pos[k] for k in df.key])
    Xs = np.concatenate([zs["pair"][ix], zs["alone"][ix], zs["pair"][ix] - zs["alone"][ix]], 1)
    Xg = np.concatenate([g["surprisal_pair"], g["surprisal_alone"], g["surprisal_pair"] - g["surprisal_alone"]], 1)
    mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-6
    sc = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((Xs[tr] - mu) / sd, y[tr])
    return dict(zip(g["keys"], probe)), dict(zip(g["keys"], sc.decision_function((Xg - mu) / sd))), {"probe_val_auroc": v}


def evaluate(cfg, model="goedel") -> dict:
    from flp.probes import _boot
    rows = [r for r in _rows() if r["label"] is not None]
    probe, surpr, meta = _train_probe_and_surprisal(cfg, model)
    S = {"probe (Goedel heads)": probe, "surprisal (Goedel)": surpr}
    jp = EV / "gf_judge_qwen7b.json"
    if jp.exists():
        j = json.loads(jp.read_text()); S["judge Qwen2.5-7B (one word)"] = {k: -v for k, v in j.items()}
    for p in sorted((root(cfg) / "lora").glob("*_ground_false.json")):
        S[f"LoRA {p.name.split('_n')[0]}"] = json.loads(p.read_text())
    y = np.array([1 - r["label"] for r in rows]); groups = np.array([r["example_id"] for r in rows])     # 1 = unfaithful
    subsets = {"all": np.ones(len(rows), bool)}
    for v in ("proofnet", "proofnet#"):                 # each benchmark's own statements against the corrected ones
        subsets[f"{v} vs corrected"] = np.array([(v in r["variants"]) or ("verified" in r["variants"]) for r in rows])
    for key in ("relation", "provability", "error_type"):
        for val in sorted({r[key] for r in rows if r["label"] == 0}):
            subsets[f"{key}={val}"] = np.array([r["label"] == 1 or r[key] == val for r in rows])
    out = {"meta": meta, "n": len(rows), "n_unfaithful": int(y.sum()), "scores": {}}
    for name, d in S.items():
        s = np.array([d.get(r["pair_id"], np.nan) for r in rows])
        if np.isnan(s).any():
            continue
        res = {}
        for sub, m in subsets.items():
            if 0 < y[m].sum() < m.sum():
                res[sub] = {"auroc": float(roc_auc_score(y[m], s[m])), "n_unfaithful": int(y[m].sum()),
                            "auroc_ci": _boot(1 - y[m], s[m], groups[m], 1000, 0) if sub == "all" else None}
        k = int(round(0.2 * len(s))); top = np.argsort(-s)[:k]
        res["precision_top20pct"] = float(y[top].mean())
        out["scores"][name] = res
    (EV / f"gf_results_{model}.json").write_text(json.dumps(out, indent=1, default=float))
    return {n: {k: round(v["auroc"], 3) for k, v in r.items() if isinstance(v, dict) and k in ("all", "proofnet vs corrected", "proofnet# vs corrected")} | {"prec@20%": round(r["precision_top20pct"], 3)} for n, r in out["scores"].items()}
