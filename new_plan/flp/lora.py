"""Would a fine-tuned model do as well as the probe?  LoRA sequence classifiers against the probe, same data.

Training task ("ALL"): unfaithful = certified T1-T4 edits of both kinds (truth-flipping and still true); faithful =
originals and proved-equivalent rewrites.  Training problems only; validation problems for early stopping.
Test subsets (test problems): B1 truth-flipping vs originals, V1 still true vs originals, V6 still true vs
equivalent rewrites, and the categories never trained on, T5 and T6 (truth-flipping, vs originals).

  LoRA      a base model with a one-logit classification head on the last token of the same chat-formatted pair the
            probes read; LoRA r = 16 on attention and MLP projections, head trained in full; AdamW 1e-4, batch 16,
            up to 2 epochs, best checkpoint by validation AUROC (checked four times per epoch).
  probe     top 64 attention heads at the last Lean token, logistic regression, fitted on exactly the same rows.

``n_train`` subsamples training *problems* (all their rows), for learning curves.
"""
from __future__ import annotations

import json
import os
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import roc_auc_score

from flp.activations import TEMPLATES, lean_text, position_files
from flp.build import rj, root
from flp.probes import _boot, frame

log = logging.getLogger("flp")
BASES = {"qwen3-0.6b": "Qwen/Qwen3-0.6B", "qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
         "goedel": "Goedel-LM/Goedel-Formalizer-V2-8B"}
CORE = ("T1", "T2", "T3", "T4")


def task_sets(df, n_train: Optional[int] = None, seed: int = 42):
    g = df.group
    orig, ctl = (g == "original").to_numpy(), (g == "equivalent_control").to_numpy()
    flip = (g == "primary_unfaithful").to_numpy(); vp = g.isin(["validity_preserving", "validity_preserving_component_differs"]).to_numpy()
    core = df.taxonomy.isin(CORE).to_numpy()
    S = {s: (df.split == s).to_numpy() for s in ("train", "validation", "test")}
    unf = (flip | vp) & core; fai = orig | ctl
    tr = (unf | fai) & S["train"]
    if n_train:
        probs = np.array(sorted(set(df.example_id[tr])))
        keep = set(np.random.default_rng(seed).choice(probs, min(n_train, len(probs)), replace=False))
        tr = tr & df.example_id.isin(keep).to_numpy()
    va = (unf | fai) & S["validation"]
    y = np.where(unf, 1, np.where(fai, 0, -1))
    te = {"B1": (orig | (flip & core)) & S["test"], "V1": (orig | (vp & core)) & S["test"], "V6": (ctl | (vp & core)) & S["test"]}
    for t in ("T5", "T6"):
        tt = (df.taxonomy == t).to_numpy()
        te[f"U_{t}"] = (orig | (flip & tt)) & S["test"]                    # truth-flipping only
        te[f"U_{t}_any"] = (orig | ((flip | vp) & tt)) & S["test"]         # both kinds: more test edits
    yy = y.copy(); yy[(flip | vp) & ~core] = 1                 # T5/T6 edits are positives in their test sets only
    return np.flatnonzero(tr), np.flatnonzero(va), {k: np.flatnonzero(v) for k, v in te.items()}, yy


def _texts(tok, df, idx):
    return [tok.apply_chat_template([{"role": "user", "content": TEMPLATES["retrospective_pair"].format(nl=df.natural_language.iloc[i], lean=lean_text(df.iloc[i]))}],
                                    tokenize=False, add_generation_prompt=True) for i in idx]


def train_lora(cfg: dict, base: str = "qwen1.5b", n_train: Optional[int] = None, seed: int = 42, epochs: int = 2, max_len: int = 640) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(seed)
    R = root(cfg); df = frame(cfg); tr, va, te, y = task_sets(df, n_train, seed)
    out = R / "lora"; out.mkdir(exist_ok=True); tag = f"{base}_n{n_train or 'all'}_s{seed}"
    if (out / f"{tag}.json").exists():
        return json.loads((out / f"{tag}.json").read_text())
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASES[base]); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(BASES[base], num_labels=1, dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    micro = int(os.environ.get("FLP_LORA_MICRO", "16"))     # micro-batch; gradients accumulated to the batch of 16
    if micro < 16:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    model.cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.0)
    T = {"tr": _texts(tok, df, tr), "va": _texts(tok, df, va)}
    bs = 16; steps = epochs * ((len(tr) + bs - 1) // bs); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / steps))
    pos_w = torch.tensor([(y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())], device="cuda")

    def score(texts):
        model.eval(); s = []
        with torch.no_grad():
            for i in range(0, len(texts), 2 * micro):
                enc = tok(texts[i:i + 2 * micro], return_tensors="pt", padding=True, truncation=True, max_length=max_len, add_special_tokens=False).to("cuda")
                s.append(model(**enc).logits[:, 0].float().cpu().numpy())
        model.train(); return np.concatenate(s)
    best, best_state, step, rng = -1.0, None, 0, np.random.default_rng(seed)
    evals = max(1, ((len(tr) + bs - 1) // bs) // 4)
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(len(tr))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            for k in range(0, len(b), micro):
                mb = b[k:k + micro]
                enc = tok([T["tr"][j] for j in mb], return_tensors="pt", padding=True, truncation=True, max_length=max_len, add_special_tokens=False).to("cuda")
                logit = model(**enc).logits[:, 0].float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.tensor(y[tr][mb], dtype=torch.float32, device="cuda"), pos_weight=pos_w, reduction="sum") / len(b)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            if step % evals == 0:
                a = float(roc_auc_score(y[va], score(T["va"])))
                log.info("[lora %s] step %d/%d val AUROC %.4f", tag, step, steps, a)
                if a > best:
                    best = a; best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora" in k or "score" in k}
    model.load_state_dict(best_state, strict=False)
    groups = df.example_id.to_numpy()
    res = {"base": base, "hf_id": BASES[base], "n_train_rows": int(len(tr)), "n_train_problems": int(len(set(df.example_id.iloc[tr]))), "val_auroc": best,
           "seconds": round(time.time() - t0), "test": {}}
    allte = sorted(set(np.concatenate(list(te.values()))))
    sc = dict(zip(allte, score(_texts(tok, df, allte))))
    for k, idx in te.items():
        s = np.array([sc[i] for i in idx]); yt = y[idx]
        res["test"][k] = {"auroc": float(roc_auc_score(yt, s)), "auroc_ci": _boot(1 - yt, s, groups[idx], 1000, 0), "n": int(len(idx)), "n_unfaithful": int(yt.sum())}
    model.save_pretrained(str(out / f"{tag}_adapter")); tok.save_pretrained(str(out / f"{tag}_adapter"))
    res["adapter"] = str(out / f"{tag}_adapter")
    ext = Path("/scratch/users/iacopog/leansteer/new_plan/evalsets/ground_false.jsonl")
    if ext.exists():                                   # score the real-error pairs with the same weights
        er = [json.loads(l) for l in ext.read_text().splitlines()]
        tx = [tok.apply_chat_template([{"role": "user", "content": TEMPLATES["retrospective_pair"].format(nl=r["natural_language"], lean=lean_text(r))}], tokenize=False, add_generation_prompt=True) for r in er]
        (out / f"{tag}_ground_false.json").write_text(json.dumps({r["pair_id"]: float(x) for r, x in zip(er, score(tx))}))
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    np.savez(out / f"{tag}_scores.npz", idx=np.array(allte), scores=np.array([sc[i] for i in allte]))
    log.info("[lora %s] %s", tag, {k: round(v["auroc"], 3) for k, v in res["test"].items()})
    return res


def probe_same_rows(cfg: dict, models=("goedel", "kimina", "herald", "stepfun"), n_trains=(None,), seed: int = 42, pos: str = "A_lean_last") -> dict:
    """The probe (top 64 heads, linear, C = 0.01) fitted on exactly the LoRA training rows."""
    from flp.positions import _top_heads
    from flp.sweep import clfs, fit_score
    R = root(cfg); df = frame(cfg); groups = df.example_id.to_numpy(); clf = next(c for c in clfs() if c["key"] == "linear|C=0.01")
    out = json.loads((R / "lora" / "probe_same_rows.json").read_text()) if (R / "lora" / "probe_same_rows.json").exists() else {}
    for m in models:
        d = R / "activations" / m; hd = json.loads((d / "heads_index.json").read_text())["head_dim"]
        Z = np.asarray(np.load(position_files(d, pos)[1], mmap_mode="r")).astype(np.float32); Z = Z.reshape(Z.shape[0], Z.shape[1], -1, hd)
        for n in n_trains:
            tr, va, te, y = task_sets(df, n, seed); t0 = time.time()
            top = _top_heads(Z, tr, y[tr], 64, seed); X = np.concatenate([Z[:, l, h] for l, h in top], 1)
            v, pred, _ = fit_score(clf, X[tr], y[tr], X[va], y[va], seed)
            r = {"n_train_rows": int(len(tr)), "val_auroc": v, "fit_seconds": round(time.time() - t0, 1), "test": {}}
            for k, idx in te.items():
                s = pred(X[idx]); yt = y[idx]
                r["test"][k] = {"auroc": float(roc_auc_score(yt, s)), "auroc_ci": _boot(1 - yt, s, groups[idx], 1000, 0)}
            out.setdefault(m, {})[f"n{n or 'all'}"] = r
            log.info("[probe same rows %s n=%s] %s", m, n, {k: round(x["auroc"], 3) for k, x in r["test"].items()})
        del Z
    (R / "lora" / "probe_same_rows.json").write_text(json.dumps(out, indent=1))
    return out
