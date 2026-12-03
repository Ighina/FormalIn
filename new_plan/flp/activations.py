"""Activation extraction with the existing autoformalizers (leansteer.models.backend.HFBackend).

Primary input (``retrospective_pair``), wrapped in the model's own chat template as one user turn:

    Natural language statement:
    <original informal statement>

    Lean formalisation:
    <candidate Lean statement, signature only>

Primary activation: the residual stream at the final input token, every layer (0 = embeddings).  Stored next to it,
as secondary read-outs that never replace the primary one: the mean over the Lean statement's tokens of the same
pass, and the final token of a pass that shows the Lean statement *without* the informal statement (``lean_only``;
a probe that works as well there is reading the statement, not the pair).

The taxonomy, subtype, validation status and label never enter the prompt.  Rows are cached under a hash of
(checkpoint, tokenizer, template, input text, layers).
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from flp.build import rj, root
from flp.lean import strip_proof

log = logging.getLogger("flp")
TEMPLATES = {"retrospective_pair": "Natural language statement:\n{nl}\n\nLean formalisation:\n{lean}",
             "lean_only": "Lean formalisation:\n{lean}"}
ANCHORS = ["final", "lean_mean", "lean_only_final"]


def row_key(r: dict) -> str:
    return r["perturbation_id"] or r["example_id"]


def lean_text(r: dict) -> str:
    try:
        return strip_proof(r["lean"])
    except Exception:
        return r["lean"]


def extract(cfg: dict, models: Optional[List[str]] = None) -> dict:
    import torch  # noqa: F401
    from leansteer.experiment import load_config
    from leansteer.run.collect import get_backend
    R = root(cfg)
    rows = [r for r in rj(R / "dataset.jsonl") if r["elaboration_status"] == "success"]
    lcfg = load_config(str(Path(__file__).resolve().parents[2] / cfg["validation"]["prover"]["leansteer_config"]))
    lcfg["dtype"] = cfg["model"]["dtype"]
    out = {}
    for model in models or [cfg["model"]["primary"]] + list(cfg["model"].get("also", [])):
        d = R / "activations" / model; d.mkdir(parents=True, exist_ok=True)
        be = get_backend(lcfg, model)
        layers = list(range(be.n_layers + 1)); be.capture_layers = layers
        chat = lambda text: be.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ident = {"checkpoint": be.spec.hf_id, "tokenizer": be.tok.name_or_path, "templates": TEMPLATES, "layers": layers, "position": cfg["model"]["activation_position"]}
        texts = [(chat(TEMPLATES["retrospective_pair"].format(nl=r["natural_language"], lean=lean_text(r))), chat(TEMPLATES["lean_only"].format(lean=lean_text(r))), lean_text(r)) for r in rows]
        hashes = [hashlib.sha1(json.dumps([ident, a, b], sort_keys=True, ensure_ascii=False).encode()).hexdigest() for a, b, _ in texts]
        idx_p = d / "index.json"
        if idx_p.exists() and json.loads(idx_p.read_text()).get("hashes") == hashes:
            log.info("[%s] activations cached (%d rows)", model, len(rows)); out[model] = {"rows": len(rows), "cached": True}; continue
        N, dim = len(rows), be.hidden_size
        mm = {a: np.lib.format.open_memmap(d / f"{a}.npy", mode="w+", dtype=np.float16, shape=(N, len(layers), dim)) for a in ANCHORS}
        lens = [len(be.encode(a)) for a, _, _ in texts]
        order = np.argsort(-np.asarray(lens), kind="stable"); bs = int(cfg["model"]["batch_size"])
        meta = [None] * N
        for i0 in range(0, N, bs):
            b = order[i0:i0 + bs]
            w_final, w_mean = [], []
            for i in b:
                span, n = be.step_span(texts[i][0], texts[i][2])
                f = np.zeros(n, dtype=np.float32); f[-1] = 1.0
                m = np.zeros(n, dtype=np.float32); m[span if span else [n - 1]] = 1.0 / max(len(span), 1)
                w_final.append(f); w_mean.append(m)
                ids = be.encode(texts[i][0])
                meta[i] = {"key": row_key(rows[i]), "n_tokens": n, "final_position": n - 1, "final_token_id": ids[-1], "input_ids_sha1": hashlib.sha1(str(ids).encode()).hexdigest(),
                           "lean_token_span": [int(span[0]), int(span[-1])] if span else None}
            fo = be.capture([texts[i][0] for i in b], {"final": w_final, "lean_mean": w_mean})
            w2 = []
            for i in b:
                n = len(be.encode(texts[i][1])); f = np.zeros(n, dtype=np.float32); f[-1] = 1.0; w2.append(f)
            fl = be.capture([texts[i][1] for i in b], {"lean_only_final": w2})
            for j, i in enumerate(b):
                mm["final"][i] = fo.anchors["final"][j]; mm["lean_mean"][i] = fo.anchors["lean_mean"][j]; mm["lean_only_final"][i] = fl.anchors["lean_only_final"][j]
            if (i0 // bs) % 50 == 0:
                log.info("[%s] %d/%d", model, i0, N)
        for a in mm.values():
            a.flush()
        idx_p.write_text(json.dumps({"keys": [row_key(r) for r in rows], "hashes": hashes, "identity": ident, "hidden_size": dim, "n_layers": be.n_layers, "rows": meta}, ensure_ascii=False))
        out[model] = {"rows": N, "layers": len(layers), "dim": dim}
        del be
        import gc, torch as _t
        gc.collect(); _t.cuda.empty_cache()
    return out


def extract_heads(cfg: dict, models: Optional[List[str]] = None) -> dict:
    """Second pass for the sweep: the output of every attention head (the input of each block's output projection,
    split by head), at the final input token and averaged over the Lean statement's tokens.  Same prompts and row
    order as ``extract``; stored as ``heads_final.npy`` / ``heads_lean_mean.npy`` of shape
    [rows, blocks, heads * head_dim] (block b is transformer block b, 1-based layer b)."""
    from leansteer.experiment import load_config
    from leansteer.run.collect import get_backend
    R = root(cfg)
    rows = [r for r in rj(R / "dataset.jsonl") if r["elaboration_status"] == "success"]
    lcfg = load_config(str(Path(__file__).resolve().parents[2] / cfg["validation"]["prover"]["leansteer_config"])); lcfg["dtype"] = cfg["model"]["dtype"]
    out = {}
    for model in models or [cfg["model"]["primary"]] + list(cfg["model"].get("also", [])):
        d = R / "activations" / model
        idx = json.loads((d / "index.json").read_text())
        assert idx["keys"] == [row_key(r) for r in rows], "run extract first: residual activations and dataset are out of step"
        if (d / "heads_index.json").exists() and json.loads((d / "heads_index.json").read_text()).get("n") == len(rows):
            out[model] = {"rows": len(rows), "cached": True}; continue
        be = get_backend(lcfg, model); layers = list(range(be.n_layers + 1)); be.capture_layers = layers
        n_heads, dh = be.head_layout()
        chat = lambda text: be.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        texts = [(chat(TEMPLATES["retrospective_pair"].format(nl=r["natural_language"], lean=lean_text(r))), lean_text(r)) for r in rows]
        N = len(rows)
        mm = {a: np.lib.format.open_memmap(d / f"heads_{a}.npy", mode="w+", dtype=np.float16, shape=(N, be.n_layers, n_heads * dh)) for a in ("final", "lean_mean")}
        order = np.argsort(-np.asarray([len(be.encode(t)) for t, _ in texts]), kind="stable"); bs = int(cfg["model"]["batch_size"])
        for i0 in range(0, N, bs):
            b = order[i0:i0 + bs]; wf, wm = [], []
            for i in b:
                span, n = be.step_span(texts[i][0], texts[i][1])
                f = np.zeros(n, dtype=np.float32); f[-1] = 1.0
                m = np.zeros(n, dtype=np.float32); m[span if span else [n - 1]] = 1.0 / max(len(span), 1)
                wf.append(f); wm.append(m)
            fo = be.capture([texts[i][0] for i in b], {"final": wf, "lean_mean": wm}, component="heads")
            for j, i in enumerate(b):
                mm["final"][i] = fo.anchors["final"][j]; mm["lean_mean"][i] = fo.anchors["lean_mean"][j]
        for a in mm.values():
            a.flush()
        (d / "heads_index.json").write_text(json.dumps({"n": N, "n_blocks": be.n_layers, "n_heads": n_heads, "head_dim": dh}))
        out[model] = {"rows": N, "blocks": be.n_layers, "heads": n_heads, "head_dim": dh}
        del be
        import gc, torch as _t
        gc.collect(); _t.cuda.empty_cache()
    return out


def extract_heads_lean_only(cfg: dict, models: Optional[List[str]] = None, device: Optional[str] = None) -> dict:
    """Control pass for the attention-head probe: every head's output at the final token when the model reads the
    Lean statement alone ("Lean formalisation: ..."), no informal statement.  ``heads_lean_only_final.npy`` of shape
    [rows, blocks, heads * head_dim], same row order as the other activations."""
    import time
    from leansteer.experiment import load_config
    from leansteer.run.collect import get_backend
    R = root(cfg)
    rows = [r for r in rj(R / "dataset.jsonl") if r["elaboration_status"] == "success"]
    lcfg = load_config(str(Path(__file__).resolve().parents[2] / cfg["validation"]["prover"]["leansteer_config"])); lcfg["dtype"] = cfg["model"]["dtype"]
    if device:
        lcfg["device"] = device
    out = {}
    for model in models or [cfg["model"]["primary"]] + list(cfg["model"].get("also", [])):
        d = R / "activations" / model
        idx = json.loads((d / "index.json").read_text())
        assert idx["keys"] == [row_key(r) for r in rows], "run extract first: residual activations and dataset are out of step"
        ip = d / "heads_lean_only_index.json"
        if ip.exists() and json.loads(ip.read_text()).get("n") == len(rows):
            out[model] = {"rows": len(rows), "cached": True}; continue
        t0 = time.time()
        be = get_backend(lcfg, model); be.capture_layers = list(range(be.n_layers + 1))
        n_heads, dh = be.head_layout()
        texts = [be.tok.apply_chat_template([{"role": "user", "content": TEMPLATES["lean_only"].format(lean=lean_text(r))}], tokenize=False, add_generation_prompt=True) for r in rows]
        N = len(rows)
        mm = np.lib.format.open_memmap(d / "heads_lean_only_final.npy", mode="w+", dtype=np.float16, shape=(N, be.n_layers, n_heads * dh))
        order = np.argsort(-np.asarray([len(be.encode(t)) for t in texts]), kind="stable"); bs = int(cfg["model"]["batch_size"])
        for i0 in range(0, N, bs):
            b = order[i0:i0 + bs]; w = []
            for i in b:
                n = len(be.encode(texts[i])); f = np.zeros(n, dtype=np.float32); f[-1] = 1.0; w.append(f)
            fo = be.capture([texts[i] for i in b], {"final": w}, component="heads")
            for j, i in enumerate(b):
                mm[i] = fo.anchors["final"][j]
            if (i0 // bs) % 40 == 0:
                log.info("[%s] lean-only heads %d/%d (%.0fs)", model, i0, N, time.time() - t0)
        mm.flush()
        ip.write_text(json.dumps({"n": N, "n_blocks": be.n_layers, "n_heads": n_heads, "head_dim": dh, "device": str(be.device), "seconds": round(time.time() - t0)}))
        out[model] = {"rows": N, "seconds": round(time.time() - t0)}
        del be
        import gc
        gc.collect()
        try:
            import torch as _t
            _t.cuda.empty_cache()
        except Exception:
            pass
    return out
