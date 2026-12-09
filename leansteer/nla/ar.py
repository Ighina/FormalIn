"""NLA activation reconstructor (AR) and fidelity metrics.

AR = the first 21 blocks of Qwen2.5-7B (final norm removed) + Linear(d, d) value head, read at the last token of
``"Summary of the following text: <text>{explanation}</text> <summary>"`` (kitft/nla-inference ``NLACritic``).

Fidelity (NLA paper / TRAINING_NOTES): with unit vectors, MSE = 2(1 - cos); FVE = 1 - E||h - h_hat||^2 /
E||h - mu||^2 where mu is the plain mean of the unit gold vectors of the evaluated set (not re-normalised).

    python -m leansteer.nla.ar score --vectors X.npy [...]       # reconstruct <X>.nla.jsonl, write <X>.ar.npz
    python -m leansteer.nla.ar lambada --n 400                    # reference: base Qwen2.5-7B-Instruct on book text
    python -m leansteer.nla.ar base --rows rows_pilot_kimina.parquet --model kimina   # base Qwen on our prompts
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import List

import numpy as np
import torch

from leansteer.nla import AR_REPO, STORE_LAYER

log = logging.getLogger(__name__)
BASE = "Qwen/Qwen2.5-7B-Instruct"


class AR:
    def __init__(self, device: str = "cuda", dtype=torch.bfloat16):
        import yaml
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer
        d = Path(snapshot_download(AR_REPO))
        meta = yaml.safe_load((d / "nla_meta.yaml").read_text())
        self.template = meta["prompt_templates"]["ar"]
        self.suffix = meta["tokens"]["critic_suffix_ids"]
        self.tok = AutoTokenizer.from_pretrained(str(d))
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(str(d), dtype=dtype)
        m.model.norm = torch.nn.Identity()
        m.lm_head = torch.nn.Identity()
        self.backbone = m.model.to(device).eval()
        D = m.config.hidden_size
        self.head = torch.nn.Linear(D, D, bias=False, dtype=dtype)
        self.head.load_state_dict(load_file(str(d / "value_head.safetensors")))
        self.head = self.head.to(device).eval()
        self.device = device
        ids = self.tok(self.template.format(explanation="x"), add_special_tokens=True)["input_ids"]
        assert ids[-len(self.suffix):] == self.suffix, (ids[-8:], self.suffix)

    @torch.inference_mode()
    def reconstruct(self, texts: List[str], bs: int = 64) -> np.ndarray:
        out = np.zeros((len(texts), self.head.out_features), dtype=np.float32)
        prompts = [self.template.format(explanation=t) for t in texts]
        order = np.argsort([len(p) for p in prompts])
        for b0 in range(0, len(order), bs):
            idx = order[b0:b0 + bs]
            enc = self.tok([prompts[i] for i in idx], add_special_tokens=True, return_tensors="pt", padding=True,
                           truncation=True, max_length=1024).to(self.device)
            pos = (enc.attention_mask.cumsum(-1) - 1).clamp_min(0)
            h = self.backbone(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos,
                              use_cache=False).last_hidden_state[:, -1]
            out[idx] = self.head(h).float().cpu().numpy()
        return out


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def fidelity(gold: np.ndarray, pred: np.ndarray) -> dict:
    """gold [N, d]; pred [N, K, d] (K samples per row). Returns per-row mean cos and the set's FVE."""
    g = unit(gold.astype(np.float32)); p = unit(pred.astype(np.float32))
    cos = np.einsum("nd,nkd->nk", g, p)
    mu = g.mean(0)
    denom = float(((g - mu) ** 2).sum(-1).mean())
    mse = float((2 * (1 - cos)).mean())
    return {"cos_mean": float(cos.mean()), "cos_row": cos.mean(1), "fve": 1 - mse / denom, "denom": denom, "n": int(len(g))}


def score_file(ar: AR, vp: Path, suffix: str = "nla") -> dict:
    V = np.load(vp)
    rows = [json.loads(l) for l in open(vp.with_suffix(f".{suffix}.jsonl"))]
    K = len(rows[0]["texts"])
    texts = [t for r in rows for t in r["texts"]]
    P = ar.reconstruct(texts).reshape(len(rows), K, -1)
    G = V[[r["i"] for r in rows]]
    f = fidelity(G, P)
    np.savez_compressed(vp.with_suffix(f".{suffix}.ar.npz"), pred=P.astype(np.float16), cos=f["cos_row"],
                        i=np.array([r["i"] for r in rows]))
    ok = float(np.mean([o for r in rows for o in r["raw_ok"]]))
    log.info("[%s] n=%d K=%d cos %.3f FVE %.3f parse-ok %.2f", vp.name, f["n"], K, f["cos_mean"], f["fve"], ok)
    return {"file": vp.name, "n": f["n"], "K": K, "cos": f["cos_mean"], "fve": f["fve"], "parse_ok": ok}


# --------------------------------------------------------------------------- reference activations
@torch.inference_mode()
def lambada_vectors(n: int, out: Path, seed: int = 0) -> Path:
    """Base Qwen2.5-7B-Instruct, raw book passages (no chat template, as in NLA datagen), one random position >= 16
    per passage, hidden_states[21]."""
    import pandas as pd
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = Path(snapshot_download("EleutherAI/lambada_openai", repo_type="dataset"))
    texts = pd.read_parquet(d / "default/test/default.parquet").text.tolist()
    rng = np.random.default_rng(seed)
    texts = [texts[i] for i in rng.choice(len(texts), n, replace=False)]
    tok = AutoTokenizer.from_pretrained(BASE)
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).cuda().eval()
    vecs = []
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.cuda()
        p = int(rng.integers(16, ids.shape[1])) if ids.shape[1] > 17 else ids.shape[1] - 1
        hs = m(ids[:, :p + 1], output_hidden_states=True).hidden_states[STORE_LAYER]
        vecs.append(hs[0, -1].float().cpu().numpy())
    V = np.stack(vecs); np.save(out, V)
    log.info("lambada: %d vectors, mean L2 %.1f -> %s", len(V), float(np.linalg.norm(V, axis=1).mean()), out)
    return out


def base_vectors(rows_path: Path, model: str, out_prefix: Path) -> None:
    """Base Qwen2.5-7B-Instruct reading the autoformalizer's own prompt strings (same anchors, layer 21)."""
    import pandas as pd
    from leansteer.experiment import load_config
    from leansteer.models.backend import HFBackend
    from leansteer.models.registry import get_spec
    from leansteer.run.collect import collect_steps
    cfg = load_config("configs/context.yaml")
    cfg["collect"] = {**cfg["collect"], "layer_stride": 1, "anchors": ["step_last", "prompt_last", "step_mean"]}
    rows = pd.read_parquet(rows_path)
    spec = get_spec(model)
    be = HFBackend(replace(spec, hf_id=BASE, key=f"{model}_on_qwenbase"), dtype="bfloat16", device="cuda")
    tmp = out_prefix.parent / f"basecollect_{Path(rows_path).stem.replace('rows_', '')}"
    collect_steps(cfg, model, rows[["uid", "problem_id", "node_id", "is_perturbed", "step_content", "subset", "informal"]],
                  tmp, be)
    index = json.loads((tmp / "index.json").read_text())
    li = index["layers"].index(STORE_LAYER); row_of = {u: i for i, u in enumerate(index["uids"])}
    for a in ("step_last", "prompt_last", "step_mean"):
        X = np.load(tmp / f"{a}.npy", mmap_mode="r")
        np.save(f"{out_prefix}_{a}.npy", np.stack([np.asarray(X[row_of[u], li], dtype=np.float32) for u in rows.uid]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "lambada", "base"])
    ap.add_argument("--vectors", nargs="*", default=[])
    ap.add_argument("--suffix", default="nla")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--rows"); ap.add_argument("--model")
    ap.add_argument("--report")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from leansteer.nla.prep import out_dir
    od = out_dir()
    if a.cmd == "lambada":
        lambada_vectors(a.n, od / "vec_lambada_qwenbase.npy")
    elif a.cmd == "base":
        base_vectors(od / a.rows, a.model, od / f"vec_qwenbase_{Path(a.rows).stem.replace('rows_', '')}")
    else:
        ar = AR()
        res = [score_file(ar, Path(v), a.suffix) for v in a.vectors]
        if a.report:
            Path(a.report).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
