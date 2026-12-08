"""LLM-judge baseline for FormalIn2: a general chat model reads the informal statement and the Lean statement and
says whether the Lean is a faithful formalization.  Same prompts as the FormalIn faithfulness judges
(``scripts/judge_formalization.py``), run with Hugging Face transformers so that it also works on CPU.

  direct  log P(TRUE) - log P(FALSE) for the first answer token (probability mass of every vocabulary token that
          begins TRUE or FALSE), high = judged faithful
  cot     share of TRUE verdicts over ``n`` sampled short chains of reasoning (temperature 0.7, top-p 0.95)

Size-matched to the autoformalizers: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct.
Scores go to ``<run>/judges/<tag>.<mode>.jsonl`` keyed by the dataset row key; ``evaluate`` scores them on the same
test rows as the probes.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from flp.activations import lean_text, row_key
from flp.build import rj, root

log = logging.getLogger("flp")
JUDGES = {"qwen7b": "Qwen/Qwen2.5-7B-Instruct", "llama8b": "meta-llama/Llama-3.1-8B-Instruct"}
HEAD = ("You are checking a Lean 4 formalization of a mathematical statement.\n\nInformal statement:\n{nl}\n\nLean 4 statement:\n{lean}\n\n"
        "Is the Lean 4 statement a faithful formalization of the informal statement (same hypotheses, same conclusion, nothing weakened, strengthened or left out)?")
DIRECT = HEAD + " Answer with exactly one word: TRUE or FALSE."
COT = HEAD + " Reason briefly, then end with a final line that is exactly 'Verdict: TRUE' or 'Verdict: FALSE'."


def _rows(cfg: dict, splits=("test",)) -> List[dict]:
    return [r for r in rj(root(cfg) / "dataset.jsonl") if r["elaboration_status"] == "success" and r["split"] in splits]


def _load(hf_id: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16).to(device).eval()
    return tok, model


def _answer_ids(tok) -> Dict[str, List[int]]:
    out = {"TRUE": [], "FALSE": []}
    for i in range(len(tok)):
        t = tok.decode([i]).strip().upper()
        if len(t) < 2:
            continue
        for k in out:
            if k.startswith(t) or t.startswith(k):
                out[k].append(i)
    return out


def run(cfg: dict, tags: Optional[List[str]] = None, mode: str = "direct", device: str = "cpu", n: int = 5, batch: int = 16, limit: Optional[int] = None) -> dict:
    import torch
    R = root(cfg); d = R / "judges"; d.mkdir(exist_ok=True)
    rows = _rows(cfg)[: limit or None]
    res = {}
    for tag in tags or list(JUDGES):
        p = d / f"{tag}.{mode}.jsonl"
        done = {json.loads(l)["key"] for l in p.read_text().splitlines()} if p.exists() else set()
        todo = [r for r in rows if row_key(r) not in done]
        if not todo:
            res[tag] = {"cached": len(done)}; continue
        t0 = time.time(); tok, model = _load(JUDGES[tag], device)
        chat = lambda tpl, r: tok.apply_chat_template([{"role": "user", "content": tpl.format(nl=r["natural_language"], lean=lean_text(r))}], tokenize=False, add_generation_prompt=True)
        ids = _answer_ids(tok) if mode == "direct" else None
        order = sorted(range(len(todo)), key=lambda i: -len(chat(DIRECT, todo[i])))
        with open(p, "a") as f, torch.no_grad():
            for b0 in range(0, len(order), batch):
                b = [todo[i] for i in order[b0:b0 + batch]]
                if mode == "direct":
                    enc = tok([chat(DIRECT, r) for r in b], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                    lp = torch.log_softmax(model(**enc).logits[:, -1].float(), dim=-1)
                    lt, lf = torch.logsumexp(lp[:, ids["TRUE"]], -1), torch.logsumexp(lp[:, ids["FALSE"]], -1)
                    for r, a, c in zip(b, lt.tolist(), lf.tolist()):
                        f.write(json.dumps({"key": row_key(r), "direct": a - c}) + "\n")
                else:
                    enc = tok([chat(COT, r) for r in b], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                    gen = model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95, max_new_tokens=400, num_return_sequences=n, pad_token_id=tok.pad_token_id)
                    texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    for j, r in enumerate(b):
                        votes = [m[-1].lower() == "true" for m in (re.findall(r"verdict\s*:\s*\**\s*(true|false)", t, flags=re.I) for t in texts[j * n:(j + 1) * n]) if m]
                        f.write(json.dumps({"key": row_key(r), "cot": (sum(votes) / len(votes)) if votes else 0.5, "n_votes": len(votes)}) + "\n")
                f.flush()
                if (b0 // batch) % 10 == 0:
                    log.info("[judge %s/%s] %d/%d (%.0fs)", tag, mode, b0 + len(b), len(todo), time.time() - t0)
        res[tag] = {"rows": len(todo), "seconds": round(time.time() - t0)}
        del model
    return res


def evaluate(cfg: dict) -> dict:
    """Judge AUROC on the probe experiments' test rows (B1, V1, V6, V4 and the per-category A_T*), next to the
    selected probe; written to <run>/judges/eval.json."""
    from sklearn.metrics import roc_auc_score
    from flp.probes import _boot, experiments, frame
    R = root(cfg); df = frame(cfg); seed = int(cfg["probe"]["random_seeds"][0])
    exps = {e["name"]: e for e in experiments(df, [seed]) if e["seed"] in (0, seed)}
    groups = df.example_id.to_numpy(); out = {}
    for p in sorted((R / "judges").glob("*.jsonl")):
        tag, mode = p.stem.split(".")
        sc = {json.loads(l)["key"]: json.loads(l)[mode] for l in p.read_text().splitlines()}
        s_all = np.array([-sc.get(k, np.nan) for k in df.key])                      # high = judged unfaithful
        for name in ("B1", "V1", "V6", "V4", "A_T1", "A_T2", "A_T3", "A_T4"):
            e = exps.get(name)
            if e is None:
                continue
            te = e["test"]; y = (e["y"][te] == 0).astype(int); s = s_all[te]
            ok = ~np.isnan(s)
            if ok.sum() < len(te):
                continue                                                          # judge not finished on these rows
            out.setdefault(f"{tag}:{mode}", {})[name] = {"auroc": float(roc_auc_score(y, s)), "auroc_ci": _boot(1 - y, s, groups[te], int(cfg["evaluation"]["bootstrap"]), 0),
                                                          "n_test": int(len(te)), "n_test_unfaithful": int(y.sum())}
    (R / "judges" / "eval.json").write_text(json.dumps(out, indent=1))
    return {k: {t: round(x["auroc"], 3) for t, x in v.items()} for k, v in out.items()}


def probe_vs_judge(cfg: dict, n_boot: int = 1000, extras_dir: str = "extras", models=("goedel", "kimina", "herald", "stepfun")) -> dict:
    """Selected probe minus each judge on identical test rows; 95% interval from resampling test problems."""
    from sklearn.metrics import roc_auc_score
    from flp.probes import experiments, frame
    R = root(cfg); df = frame(cfg); seed = int(cfg["probe"]["random_seeds"][0])
    exps = {e["name"]: e for e in experiments(df, [seed]) if e["seed"] in (0, seed)}
    groups = df.example_id.to_numpy(); out = {}
    judges = {}
    for p in sorted((R / "judges").glob("*.jsonl")):
        tag, mode = p.stem.split(".")
        sc = {json.loads(l)["key"]: json.loads(l)[mode] for l in p.read_text().splitlines()}
        judges[f"{tag}:{mode}"] = np.array([-sc.get(k, np.nan) for k in df.key])
    for m in models:
        zp = R / extras_dir / f"scores_{m}.npz"
        if not zp.exists():
            continue
        z = np.load(zp)
        for t in ("B1", "V1", "V6", "V4"):
            idx, s = z[f"{t}_idx"], z[f"{t}_test"]; y = (exps[t]["y"][idx] == 0).astype(int); g = groups[idx]
            ids = np.unique(g); rows = {q: np.flatnonzero(g == q) for q in ids}; rng = np.random.default_rng(0)
            boots = [np.concatenate([rows[q] for q in rng.choice(ids, len(ids), replace=True)]) for _ in range(n_boot)]
            boots = [b for b in boots if 0 < y[b].sum() < len(b)]
            for j, js in judges.items():
                jj = js[idx]
                if np.isnan(jj).any():
                    continue
                d = np.array([roc_auc_score(y[b], s[b]) - roc_auc_score(y[b], jj[b]) for b in boots])
                out.setdefault(m, {}).setdefault(t, {})[j] = {"probe": float(roc_auc_score(y, s)), "judge": float(roc_auc_score(y, jj)), "diff": float(roc_auc_score(y, s) - roc_auc_score(y, jj)),
                                                             "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}
    (R / "judges").mkdir(exist_ok=True)
    (R / "judges" / ("probe_vs_judge.json" if extras_dir == "extras" else f"probe_vs_judge_{extras_dir}.json")).write_text(json.dumps(out, indent=1))
    return {m: {t: {j: f"{v['probe']:.3f} vs {v['judge']:.3f}: {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]" for j, v in x.items()} for t, x in r.items()} for m, r in out.items()}
