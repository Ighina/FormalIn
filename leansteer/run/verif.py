"""Faithfulness of a formalization, read from the autoformalizer's state (ProofNetVerif).

ProofNetVerif (Poiroux et al., "Improving Autoformalization using Type Checking", arXiv:2406.07222; HF
``PAug/ProofNetVerif``) pairs an informal statement with a predicted Lean 4 formalization and a human label for
whether the prediction is a faithful formalization (3,752 predictions over 361 statements; the dataset's own split
is by statement: ``valid`` 2,300 rows, ``test`` 1,452).  The label does not depend on whether the informal statement
is true - they all are - so this is the broad sense of unfaithfulness: what is written in Lean is not what the text
says.

``verif-collect``: each autoformalizer reads its usual prompt for the informal statement followed by the predicted
formalization as if it had written it (teacher-forced), and we store, at every layer, the residual stream averaged
over the formalization's tokens and at its last token, and every attention head's output averaged over the
formalization's tokens.  ``verif-eval`` (analysis/verif.py) then asks whether a probe on that state flags unfaithful
formalizations, against text and judge baselines.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from leansteer import config
from leansteer.experiment import Run
from leansteer.models.backend import HFBackend
from leansteer.run.collect import get_backend

log = logging.getLogger(__name__)
ROOT = Path(config.SCRATCH_ROOT) / "external" / "proofnetverif"


def load_verif() -> pd.DataFrame:
    parts = []
    for split in ("valid", "test"):
        d = pd.read_parquet(ROOT / "data" / f"{split}-00000-of-00001.parquet"); d["split"] = split
        parts.append(d)
    df = pd.concat(parts).reset_index(drop=True)
    df["correct"] = df.correct.astype(str).str.lower().eq("true")
    df["uid"] = [f"pnv|{i}" for i in range(len(df))]
    df["problem_id"] = df.id
    return df


def continuation(backend: HFBackend, lean: str) -> str:
    """The predicted formalization as the assistant's answer.  StepFun's prompt ends inside a reasoning block, which
    is closed first."""
    pre = "\n</think>\n\n" if backend.spec.assistant_prefix.strip() == "<think>" else ""
    return pre + "```lean4\n" + lean.strip() + "\n```"


def run_verif_gen(cfg: dict, model: str, backend: Optional[HFBackend] = None) -> Path:
    """Our own formalizations of the 361 informal statements: one greedy and ``verif.samples`` (default 7) sampled at
    temperature 0.8 per statement, deduplicated.  ``verif_own/<model>/generations.jsonl``."""
    from leansteer.data.faithform import extract_statement
    run = Run(cfg); vc = cfg.get("verif") or {}
    out = run.root / "verif_own" / model; out.mkdir(parents=True, exist_ok=True)
    if (out / "generations.jsonl").exists():
        return out
    df = load_verif().drop_duplicates("id").reset_index(drop=True)
    if cfg.get("limit"):
        df = df.head(int(cfg["limit"]))
    backend = backend or get_backend(cfg, model)
    # a model that reasons before answering (StepFun) needs room for the reasoning: with 768 tokens it never reached
    # its Lean statement (3 statements out of 364 responses on 2026-12-01)
    thinking = bool(getattr(backend.spec, "thinking", False))
    k, bs, mx = int(vc.get("samples", 7)), int(vc.get("gen_batch_size", 4 if thinking else 8)), int(vc.get("max_new_tokens", 3072 if thinking else 768))
    rows = []
    for i0 in tqdm(range(0, len(df), bs), desc=f"verif gen {model}"):
        d = df.iloc[i0:i0 + bs]; prompts = [backend.prompt(x) for x in d.nl_statement]
        greedy = backend.generate(prompts, max_new_tokens=mx); samp = backend.sample(prompts, k, max_new_tokens=mx, temperature=0.8)
        for r, g, ss in zip(d.itertuples(), greedy, samp):
            seen = set()
            for j, text in enumerate([g] + list(ss)):
                st = extract_statement(text); key = " ".join(st.split()) if st else None
                if j > 0 and (key is None or key in seen):
                    continue
                seen.add(key)
                rows.append({"uid": f"own|{r.id}|{j}", "id": r.id, "split": r.split, "nl": r.nl_statement, "greedy": j == 0, "statement": st, "response": text})
    (out / "generations.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    log.info("[%s] own formalizations: %d over %d statements (%d without a statement)", model, len(rows), len(df), sum(x["statement"] is None for x in rows))
    return out


def run_verif_collect(cfg: dict, model: str, backend: Optional[HFBackend] = None, own: bool = False) -> Path:
    run = Run(cfg)
    if own:
        g = pd.DataFrame([json.loads(l) for l in (run.root / "verif_own" / model / "generations.jsonl").read_text().splitlines()])
        df = g[g.statement.notna()].rename(columns={"nl": "nl_statement", "statement": "lean4_prediction"}).reset_index(drop=True)
    else:
        df = load_verif()
    if cfg.get("limit") and not own:
        df = df.head(int(cfg["limit"]))
    out = run.root / ("verif_own" if own else "verif") / model; out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists() and json.loads((out / "done.json").read_text()).get("n") == len(df):
        log.info("[%s] verif activations complete (%d rows)", model, len(df))
        return out
    backend = backend or get_backend(cfg, model)
    layers = list(range(0, backend.n_layers + 1)); backend.capture_layers = layers
    n_heads, dh = backend.head_layout()
    texts, spans, lens = [], [], []
    for r in df.itertuples():
        t = backend.prompt(r.nl_statement) + continuation(backend, r.lean4_prediction)
        idx, n = backend.step_span(t, r.lean4_prediction.strip())
        if not idx:
            idx = [n - 1]
        texts.append(t); spans.append(idx); lens.append(n)
    order = np.argsort(-np.asarray(lens), kind="stable")
    N, d = len(df), backend.hidden_size
    mm = {"resid_stmt_mean": np.lib.format.open_memmap(out / "resid_stmt_mean.npy", mode="w+", dtype=np.float16, shape=(N, len(layers), d)),
          "resid_stmt_last": np.lib.format.open_memmap(out / "resid_stmt_last.npy", mode="w+", dtype=np.float16, shape=(N, len(layers), d)),
          "heads_stmt_mean": np.lib.format.open_memmap(out / "heads_stmt_mean.npy", mode="w+", dtype=np.float16, shape=(N, len(layers) - 1, n_heads * dh))}

    def weights(i):
        n = lens[i]; mean = np.zeros(n, dtype=np.float32); mean[spans[i]] = 1.0 / len(spans[i])
        last = np.zeros(n, dtype=np.float32); last[spans[i][-1]] = 1.0
        return mean, last
    bs = int((cfg.get("verif") or {}).get("batch_size", 16))
    for i0 in tqdm(range(0, N, bs), desc=f"verif collect {model}"):
        rows = order[i0:i0 + bs]
        w = [weights(i) for i in rows]
        fo = backend.capture([texts[i] for i in rows], {"resid_stmt_mean": [x[0] for x in w], "resid_stmt_last": [x[1] for x in w]})
        fh = backend.capture([texts[i] for i in rows], {"heads_stmt_mean": [x[0] for x in w]}, component="heads")
        for j, i in enumerate(rows):
            mm["resid_stmt_mean"][i] = fo.anchors["resid_stmt_mean"][j]; mm["resid_stmt_last"][i] = fo.anchors["resid_stmt_last"][j]
            mm["heads_stmt_mean"][i] = fh.anchors["heads_stmt_mean"][j]
    for m in mm.values():
        m.flush()
    (out / "index.json").write_text(json.dumps({"uids": df.uid.tolist(), "layers": layers, "head_layers": layers[1:], "n_layers_model": backend.n_layers,
                                                "hidden_size": d, "n_heads": n_heads, "head_dim": dh}))
    (out / "done.json").write_text(json.dumps({"n": N}))
    log.info("[%s] verif activations: %d rows x %d layers", model, N, len(layers))
    return out
