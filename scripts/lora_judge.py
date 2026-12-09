"""Fine-tuned judge baseline (reviewer request): Qwen2.5-7B-Instruct with LoRA, trained on the benchmark's
fit split to answer the zero-shot judge's own question (scripts/judge_steps.py, DIRECT prompt) for true vs
corrupted steps.  Score = logit(TRUE) - logit(FALSE) at the first answer token (high = judged true), the same
score as the zero-shot judge, so every downstream analysis reads it as judge tag ``qwen7b_lora``.

Train on judge/bench_fit.input.jsonl, select the checkpoint by validation AUROC (judge/bench_val.input.jsonl),
then score every set given.  Needs the bmuq environment (peft).

    python scripts/lora_judge.py <run dir> bench_test bench_holdout prm800k_claims processbench_err ...
"""
import json, math, os, random, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, TAG = "Qwen/Qwen2.5-7B-Instruct", "qwen7b_lora"
RUN = Path(sys.argv[1]); SETS = sys.argv[2:]
J = RUN / "judge"; OUT = RUN / "lora_judge"; OUT.mkdir(exist_ok=True)
HP = {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 1e-4, "epochs": 2, "batch": 16, "micro": 8, "max_len": 2048,
      "eval_every": 200, "n_val": 1500, "seed": 0, "warmup": 0.03}
HEAD = ("You are checking one step of a mathematical argument.\n\nEarlier statements (take them as given):\n{context}\n\n"
        "Step to check:\n{step}\n\nIs the step mathematically correct given the earlier statements?")
DIRECT = HEAD + " Answer with exactly one word: TRUE or FALSE."

random.seed(HP["seed"]); np.random.seed(HP["seed"]); torch.manual_seed(HP["seed"])
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
T_ID, F_ID = tok.encode("TRUE", add_special_tokens=False)[0], tok.encode("FALSE", add_special_tokens=False)[0]


def chat(r):
    ctx = r["context"]
    ctx = "\n".join(str(c) for c in ctx[-12:]) if isinstance(ctx, list) else str(ctx)
    ctx = ctx or "(none)"
    return tok.apply_chat_template([{"role": "user", "content": DIRECT.format(context=ctx[-6000:], step=r["step"])}],
                                   tokenize=False, add_generation_prompt=True)


def load(name):
    return [json.loads(l) for l in (J / f"{name}.input.jsonl").read_text().splitlines() if l.strip()]


def enc(rows):
    ids = [tok(chat(r), add_special_tokens=False)["input_ids"][-HP["max_len"]:] for r in rows]
    return ids


def batch(ids, dev):
    L = max(len(x) for x in ids)
    inp = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros_like(inp)
    for i, x in enumerate(ids):
        inp[i, L - len(x):] = torch.tensor(x); att[i, L - len(x):] = 1
    return inp.to(dev), att.to(dev)


def logits2(model, ids, dev):
    inp, att = batch(ids, dev)
    out = model(input_ids=inp, attention_mask=att, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    return out[:, [F_ID, T_ID]].float()


@torch.no_grad()
def score(model, ids, dev, bs=16):
    model.eval(); s = np.zeros(len(ids))
    order = np.argsort([len(x) for x in ids])
    for i in range(0, len(ids), bs):
        j = order[i:i + bs]
        l2 = logits2(model, [ids[k] for k in j], dev)
        s[j] = (l2[:, 1] - l2[:, 0]).cpu().numpy()
    model.train()
    return s


def main():
    dev = "cuda"
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev)
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    cfg = LoraConfig(r=HP["r"], lora_alpha=HP["alpha"], lora_dropout=HP["dropout"], task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    fit, val = load("bench_fit"), load("bench_val")
    rng = random.Random(HP["seed"]); vsub = rng.sample(val, min(HP["n_val"], len(val)))
    Xf, yf = enc(fit), np.array([0 if r["is_perturbed"] else 1 for r in fit])
    Xv, yv = enc(vsub), np.array([0 if r["is_perturbed"] else 1 for r in vsub])
    log = {"hp": HP, "n_trainable": n_train, "n_total": n_all, "n_fit": len(fit), "n_val_eval": len(vsub), "evals": []}
    auc0 = roc_auc_score(yv, score(model, Xv, dev)); log["evals"].append({"step": 0, "val_auc": auc0})
    print(f"trainable {n_train/1e6:.1f}M of {n_all/1e9:.2f}B; zero-shot val AUROC {auc0:.4f}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=HP["lr"], weight_decay=0.0)
    steps_per_epoch = math.ceil(len(fit) / HP["batch"]); total = steps_per_epoch * HP["epochs"]; warm = int(HP["warmup"] * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    best, step = auc0, 0
    model.save_pretrained(OUT / "best")   # zero-shot adapter (identity) as fallback
    for ep in range(HP["epochs"]):
        perm = np.random.permutation(len(fit))
        for b0 in range(0, len(perm), HP["batch"]):
            idx = perm[b0:b0 + HP["batch"]]
            opt.zero_grad(set_to_none=True); tot = 0.0
            for m0 in range(0, len(idx), HP["micro"]):
                mi = idx[m0:m0 + HP["micro"]]
                l2 = logits2(model, [Xf[k] for k in mi], dev)
                loss = torch.nn.functional.cross_entropy(l2, torch.tensor(yf[mi], device=dev)) * len(mi) / len(idx)
                loss.backward(); tot += float(loss)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); step += 1
            if step % 20 == 0:
                print(f"ep {ep} step {step}/{total} loss {tot:.4f} {time.time()-t0:.0f}s", flush=True)
            if step % HP["eval_every"] == 0 or step == total:
                auc = roc_auc_score(yv, score(model, Xv, dev)); log["evals"].append({"step": step, "val_auc": auc, "time_s": time.time() - t0})
                print(f"  val AUROC {auc:.4f} (best {best:.4f})", flush=True)
                if auc > best:
                    best = auc; model.save_pretrained(OUT / "best"); log["best_step"] = step
                (OUT / "train_log.json").write_text(json.dumps(log, indent=1))
    log["train_time_s"] = time.time() - t0; log["best_val_auc"] = best
    (OUT / "train_log.json").write_text(json.dumps(log, indent=1))
    # score with the best adapter
    from peft import PeftModel
    del model, opt; torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev)
    model = PeftModel.from_pretrained(base, OUT / "best").to(dev)
    for name in SETS:
        rows = load(name); t1 = time.time()
        s = score(model, enc(rows), dev)
        with open(J / f"{name}.{TAG}.jsonl", "w") as f:
            for r, x in zip(rows, s):
                f.write(json.dumps({"uid": r["uid"], "direct": float(x)}) + "\n")
        log.setdefault("score_time_s", {})[name] = time.time() - t1
        print(f"{name}: scored {len(rows)} -> {J / f'{name}.{TAG}.jsonl'} ({time.time()-t1:.0f}s)", flush=True)
    (OUT / "train_log.json").write_text(json.dumps(log, indent=1))
    print("LORA JUDGE DONE", flush=True)


if __name__ == "__main__":
    main()
