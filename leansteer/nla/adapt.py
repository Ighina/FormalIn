"""NLA E0b, stage 1: adapt the activation reconstructor (AR) to an autoformalizer, with the verbalizer (AV) frozen.

The released NLA (Qwen2.5-7B-Instruct, layer 20) reconstructs our prompt activations worse than the set mean
(E0), even for base Qwen. Stage 1 asks whether the frozen AV's explanations already carry row-level information
that the released AR cannot decode in this domain: fine-tune the AR on (AV explanation, target activation) pairs
from math text that is NOT FaithformBench, then re-score E0's pilot explanations.

Training text (no FaithformBench problems, steps or labels):
  * ``synth``: steps from OpenR1-Math-220k solutions, each with 0-4 preceding sentences as parents, put through the
    benchmark's own ``contextualize`` and the autoformalizer's chat template; anchors step_last / prompt_last /
    step_mean, as for our data.  Solutions sharing any 13-gram with a FaithformBench step or context are dropped.
  * ``raw``: OpenR1 solution text without a template, one random position >= 16 (the NLA's native distribution).

    python -m leansteer.nla.adapt build                      # CPU: synthetic frame + raw texts (shared by models)
    python -m leansteer.nla.adapt collect --model kimina     # GPU: layer-21 vectors -> adapt_<m>_{train,val}.npy
    (scripts/nla_verbalize.py --n 1 on those files)          # GPU/vLLM: frozen-AV explanations
    python -m leansteer.nla.adapt train --model kimina       # GPU: AR fine-tune, eval on val + E0 pilot files
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from leansteer.nla import STORE_LAYER

log = logging.getLogger(__name__)
OPENR1 = "/scratch/datasets/.cache/huggingface/hub/datasets--open-r1--OpenR1-Math-220k/snapshots/*/data/*.parquet"
ANCH = ("step_last", "prompt_last", "step_mean")


def od() -> Path:
    from leansteer.nla.prep import out_dir
    d = out_dir() / "adapt"; d.mkdir(exist_ok=True)
    return d


def _grams(text: str, n: int = 13):
    w = re.findall(r"\w+", text.lower())
    return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}


def _sentences(sol: str):
    out = []
    for line in sol.split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z$\\])", line) if s.strip()]
    return [s for s in out if 15 <= len(s) <= 300]


def build(n_synth: int = 12000, n_raw: int = 12000, seed: int = 0) -> None:
    from leansteer.data.faithform import contextualize, load_af
    rng = np.random.default_rng(seed)
    af = load_af()
    bad = set()
    for t in pd.concat([af.step_content, af.informal]).dropna().unique():
        bad |= _grams(t)
    log.info("FaithformBench 13-grams: %d", len(bad))
    df = pd.concat([pd.read_parquet(f, columns=["uuid", "problem", "solution"]) for f in sorted(glob.glob(OPENR1))])
    df = df.dropna(subset=["solution"]).sample(frac=1, random_state=seed).reset_index(drop=True)
    synth, raw, dropped = [], [], 0
    for r in df.itertuples():
        if len(synth) >= n_synth and len(raw) >= n_raw:
            break
        if _grams(r.solution) & bad or _grams(r.problem) & bad:
            dropped += 1; continue
        if len(raw) < n_raw and len(r.solution) > 400:
            raw.append({"pid": r.uuid, "text": r.solution[:3000]})
        S = _sentences(r.solution)
        if len(synth) < n_synth and len(S) >= 3:
            for _ in range(2):
                j = int(rng.integers(1, len(S))); k = int(rng.integers(0, min(4, j) + 1))
                step = S[j]; parents = S[j - k:j]
                synth.append({"uid": f"{r.uuid}|{j}|{k}", "problem_id": r.uuid, "node_id": f"s{j}", "is_perturbed": 0,
                              "step_content": step, "subset": "openr1", "informal": contextualize(step, parents)})
    S, R = pd.DataFrame(synth).drop_duplicates("uid"), pd.DataFrame(raw)
    probs = np.array(sorted(set(S.problem_id) | set(R.pid)))
    val = set(rng.choice(probs, int(0.05 * len(probs)), replace=False))
    S["split"] = np.where(S.problem_id.isin(val), "val", "train"); R["split"] = np.where(R.pid.isin(val), "val", "train")
    S.to_parquet(od() / "synth.parquet"); R.to_parquet(od() / "raw.parquet")
    log.info("synth %d rows, raw %d texts, %d solutions dropped as overlapping FaithformBench", len(S), len(R), dropped)


def collect(model: str, seed: int = 0) -> None:
    import torch
    from leansteer.experiment import load_config
    from leansteer.models.backend import HFBackend
    from leansteer.models.registry import get_spec
    from leansteer.run.collect import collect_steps
    d = od(); S = pd.read_parquet(d / "synth.parquet"); R = pd.read_parquet(d / "raw.parquet")
    cfg = load_config("configs/context.yaml")
    cfg["collect"] = {**cfg["collect"], "layer_stride": 7, "anchors": list(ANCH)}
    be = HFBackend(replace(get_spec(model), key=f"{model}_nla_adapt"), dtype="bfloat16", device="cuda")
    tmp = d / f"collect_{model}"
    collect_steps(cfg, model, S, tmp, be)
    index = json.loads((tmp / "index.json").read_text()); li = index["layers"].index(STORE_LAYER)
    row_of = {u: i for i, u in enumerate(index["uids"])}
    X = {a: np.load(tmp / f"{a}.npy", mmap_mode="r") for a in ANCH}
    # raw text, random position, no template
    rng = np.random.default_rng(seed); m, tok = be.model, be.tok
    rawv = []
    with torch.inference_mode():
        for t in R.text:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=512, add_special_tokens=False).input_ids.cuda()
            p = int(rng.integers(16, ids.shape[1])) if ids.shape[1] > 17 else ids.shape[1] - 1
            hs = m(ids[:, :p + 1], output_hidden_states=True).hidden_states[STORE_LAYER]
            rawv.append(hs[0, -1].float().cpu().numpy())
    rawv = np.stack(rawv)
    for split in ("train", "val"):
        vecs, meta = [], []
        s = S[S.split == split]
        for a in ANCH:
            vecs.append(np.stack([np.asarray(X[a][row_of[u], li], dtype=np.float32) for u in s.uid]))
            meta += [{"src": "synth", "anchor": a, "uid": u} for u in s.uid]
        rm = (R.split == split).to_numpy()
        vecs.append(rawv[rm]); meta += [{"src": "raw", "anchor": "random", "uid": p} for p in R.pid[rm]]
        V = np.concatenate(vecs); np.save(d / f"adapt_{model}_{split}.npy", V)
        pd.DataFrame(meta).to_parquet(d / f"adapt_{model}_{split}.meta.parquet")
        log.info("[%s/%s] %d vectors", model, split, len(V))


def _pairs(vp: Path):
    V = np.load(vp)
    rows = [json.loads(l) for l in open(vp.with_suffix(".nla.jsonl"))]
    return [t for r in rows for t in r["texts"]], np.repeat(V[[r["i"] for r in rows]], len(rows[0]["texts"]), axis=0), rows


def train(model: str, epochs: int = 2, bs: int = 32, n_train_blocks: int = 6, lr: float = 1e-5, lr_head: float = 1e-4) -> dict:
    import torch
    import torch.nn.functional as F
    from leansteer.nla.ar import AR, fidelity, unit
    from leansteer.nla.prep import out_dir
    torch.manual_seed(0)
    d = od(); ar = AR()
    Ttr, Ytr, _ = _pairs(d / f"adapt_{model}_train.npy")
    Tva, Yva, rva = _pairs(d / f"adapt_{model}_val.npy")
    mva = pd.read_parquet(d / f"adapt_{model}_val.meta.parquet")
    pilots = sorted(out_dir().glob(f"vec_ctx_pilot_{model}_*.npy"))

    def evaluate(tag):
        res = {}
        P = ar.reconstruct(Tva).reshape(len(rva), -1, Yva.shape[1]); G = Yva[::P.shape[1]]
        for src in ("synth", "raw"):
            for a in mva.anchor.unique():
                k = ((mva.src == src) & (mva.anchor == a)).to_numpy()
                if k.any():
                    res[f"val/{src}/{a}"] = round(fidelity(G[k], P[k])["fve"], 3)
        for vp in pilots:
            T, Y, rows = _pairs(vp)
            P = ar.reconstruct(T).reshape(len(rows), len(rows[0]["texts"]), -1)
            res[f"pilot/{vp.stem}"] = round(fidelity(Y[::P.shape[1]], P)["fve"], 3)
        log.info("[%s] %s FVE: %s", model, tag, res)
        return res

    out = {"before": evaluate("released AR")}
    blocks = ar.backbone.layers
    for p in ar.backbone.parameters():
        p.requires_grad_(False)
    train_p = []
    for b in blocks[len(blocks) - n_train_blocks:]:
        b.float()
        for p in b.parameters():
            p.requires_grad_(True); train_p.append(p)
    ar.head.float()
    for p in ar.head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": train_p, "lr": lr}, {"params": list(ar.head.parameters()), "lr": lr_head}], weight_decay=0.0)
    prompts = [ar.template.format(explanation=t) for t in Ttr]
    Yt = torch.from_numpy(unit(Ytr).astype(np.float32))
    steps = epochs * (len(prompts) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr_head], total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(0); step = 0
    for ep in range(epochs):
        ar.backbone.train()
        order = rng.permutation(len(prompts)); run = []
        for b0 in range(0, len(order) - bs + 1, bs):
            idx = order[b0:b0 + bs]
            enc = ar.tok([prompts[i] for i in idx], add_special_tokens=True, return_tensors="pt", padding=True,
                         truncation=True, max_length=512).to(ar.device)
            pos = (enc.attention_mask.cumsum(-1) - 1).clamp_min(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = ar.backbone(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
            pred = ar.head(h.float())
            loss = (1 - F.cosine_similarity(pred, Yt[idx].to(ar.device), dim=-1)).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(train_p + list(ar.head.parameters()), 1.0)
            opt.step(); sched.step(); step += 1; run.append(float(loss))
            if step % 200 == 0:
                log.info("[%s] epoch %d step %d/%d loss %.4f", model, ep, step, steps, float(np.mean(run[-200:])))
        ar.backbone.eval()
        for b in blocks[len(blocks) - n_train_blocks:]:
            b.to(torch.bfloat16)
        hd = ar.head; ar.head = hd.to(torch.bfloat16)
        out[f"epoch{ep + 1}"] = evaluate(f"after epoch {ep + 1}")
        for b in blocks[len(blocks) - n_train_blocks:]:
            b.float()
        ar.head.float()
    torch.save({k: v.to(torch.bfloat16) for k, v in ar.head.state_dict().items()}, d / f"ar_head_{model}.pt")
    torch.save({f"layers.{len(blocks) - n_train_blocks + i}.{k}": v.to(torch.bfloat16)
                for i, b in enumerate(blocks[len(blocks) - n_train_blocks:]) for k, v in b.state_dict().items()}, d / f"ar_blocks_{model}.pt")
    (d / f"train_{model}.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "collect", "train"])
    ap.add_argument("--model")
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    {"build": lambda: build(), "collect": lambda: collect(a.model), "train": lambda: train(a.model, a.epochs)}[a.cmd]()


if __name__ == "__main__":
    main()
