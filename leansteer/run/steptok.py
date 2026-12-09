"""Step-token interventions on the selected probe's own heads (reviewer request: patching and steering must target
the representation the paper's probe reads -- the top-64 falsity heads averaged over the step's tokens -- not the
last prompt token).

Directions.  For each of the selected probe's 64 heads (ranked for falsity on fit+val rows, as in the paper), the
class means of its step-mean output on fit+val rows: mu_t (true steps) and mu_c (corrupted); w = unit(mu_t - mu_c).

``patch`` (teacher-forced, same-length (true, corrupted) held-out pairs whose difference lies inside the step):
run the corrupted prompt and, at the step positions from the first differing token to the step's end, edit the 64
heads' outputs (input of o_proj) towards the clean run:
    full64   the whole head output takes its clean value
    dir64    only the component along w takes its clean value (everything else stays corrupted)
    rand64   as dir64 along a random unit direction per head (control)
Readouts: behaviour LD = log-prob of the clean run's greedy output minus the corrupted run's, teacher-forced after
the patched prompt, and the 64 heads' step-mean outputs (the selected probe's features; scored on CPU).
Restored fraction = (patched - corrupted) / (clean - corrupted).

``steer`` (greedy generation, held-out pairs, edits only at the step's tokens during prefill):
    base; push_true@a (+a (mu_t - mu_c)); push_false@a (-a (mu_t - mu_c)); ablate (component along w set to
    the class midpoint); random@a (a ||mu_t - mu_c|| along a random unit direction per head)
New statements are proved with the paper's prover protocol (``prove-custom-*`` on runs/<run>/steptok_prove).

    python -m leansteer.run.steptok prep  --model kimina     # CPU
    python -m leansteer.run.steptok patch --model kimina     # GPU
    python -m leansteer.run.steptok steer --model kimina     # GPU
    python -m leansteer.run.steptok statements               # CPU: statements.json for the prover
    python -m leansteer.run.steptok eval                     # CPU
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from leansteer.experiment import Run, load_config

log = logging.getLogger(__name__)
CFG = "configs/context.yaml"
K = 64
DEF = {"n_patch": 200, "n_steer": 500, "alphas": [2.0, 8.0], "bs_patch": 8, "bs_gen": 24, "max_new": 2048}


def sdir(run: Run, model: str) -> Path:
    d = run.model_dir(model) / "steptok"; d.mkdir(exist_ok=True)
    return d


# --------------------------------------------------------------------------- directions (CPU)
def prep(model: str) -> Path:
    from leansteer.analysis.sweep import _acts, rank_heads, task_parts
    cfg = load_config(CFG); cfg["models"] = [model]; run = Run(cfg); seed = int(cfg["analysis"]["seed"])
    parts, _, _ = task_parts(cfg, model, ["perturbed_detect"]); p = parts["perturbed_detect"]
    X, row_of, index = _acts(run.root, model, "step_mean", "acts_heads")
    u = p["fit"][0] + p["val"][0]; y = np.concatenate([p["fit"][1], p["val"][1]])
    heads = [(int(r.layer), int(r.head)) for r in rank_heads(X, row_of, index, u, y, seed).head(K).itertuples()]
    dh = int(index["head_dim"]); li = {l: i for i, l in enumerate(index["layers"])}
    idx = np.array([row_of[x] for x in u]); o = np.argsort(idx)
    mu_t, mu_c = [], []
    for l, h in heads:
        Z = np.asarray(X[idx[o], li[l], h * dh:(h + 1) * dh]).astype(np.float32)[np.argsort(o)]
        mu_t.append(Z[y == 1].mean(0)); mu_c.append(Z[y == 0].mean(0))
    out = sdir(run, model) / "dirs.npz"
    np.savez(out, heads=np.array(heads), mu_t=np.stack(mu_t), mu_c=np.stack(mu_c), head_dim=dh)
    log.info("[%s] %d heads (layers %s), mean ||mu_t - mu_c|| %.3f", model, K, sorted({l for l, _ in heads}),
             float(np.linalg.norm(np.stack(mu_t) - np.stack(mu_c), axis=1).mean()))
    return out


class HeadSet:
    """The 64 heads, grouped by layer, with directions on the device."""
    def __init__(self, backend, z, device):
        self.b = backend; self.dh = int(z["head_dim"])
        self.heads = [tuple(map(int, x)) for x in z["heads"]]
        self.by_layer: Dict[int, List[int]] = {}
        for i, (l, h) in enumerate(self.heads):
            self.by_layer.setdefault(l, []).append(i)
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.mu_t, self.mu_c = f(z["mu_t"]), f(z["mu_c"])
        self.diff = self.mu_t - self.mu_c
        self.w = self.diff / self.diff.norm(dim=1, keepdim=True)
        g = torch.Generator().manual_seed(0)
        r = torch.randn(len(self.heads), self.dh, generator=g)
        self.rand = (r / r.norm(dim=1, keepdim=True)).to(device)

    def sl(self, i):
        h = self.heads[i][1]
        return slice(h * self.dh, (h + 1) * self.dh)

    def register(self, fn):
        hs = []
        for l, ids in self.by_layer.items():
            def hook(module, args, l=l, ids=ids):
                x = fn(l, ids, args[0])
                return None if x is None else (x,) + tuple(args[1:])
            hs.append(self.b.layers[l - 1].self_attn.o_proj.register_forward_pre_hook(hook))
        return hs


# --------------------------------------------------------------------------- patching (GPU)
@torch.no_grad()
def patch(model: str) -> Path:
    from leansteer.run.collect import get_backend
    from leansteer.run.patch import eligible_pairs
    cfg = load_config(CFG); cfg["models"] = [model]; run = Run(cfg); P = {**DEF, **(cfg.get("steptok") or {})}
    be = get_backend(cfg, model, capture_layers=[]); dev = be.device
    H = HeadSet(be, np.load(sdir(run, model) / "dirs.npz"), dev)
    pairs = eligible_pairs(cfg, model, be)
    rng = np.random.default_rng(int(cfg["analysis"]["seed"]) + 77)
    if len(pairs) > P["n_patch"]:
        pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), P["n_patch"], replace=False))]
    out = sdir(run, model) / "patch.jsonl"
    done = {json.loads(l)["pair"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    head = be.model.get_output_embeddings(); base = getattr(be.model, be.model.base_model_prefix)
    with open(out, "a") as f:
        for p in [q for q in pairs if q["pair"] not in done]:
            span = p["span"]; edit = p["groups"]["diff"] + p["groups"]["step_rest"]
            # clean head outputs at every prompt position
            src = {}
            def cap(l, ids, x):
                src[l] = x[0].float().clone(); return None
            hs = H.register(cap)
            try:
                base(input_ids=torch.tensor([p["ids_true"]], device=dev), use_cache=False)
            finally:
                for h in hs: h.remove()
            conts = [p["cont_true"], p["cont_corr"]]
            jobs = [("clean", 0), ("clean", 1)] + [(c, k) for c in ("corrupt", "full64", "dir64", "rand64") for k in (0, 1)]
            res = {}
            for j0 in range(0, len(jobs), P["bs_patch"]):
                chunk = jobs[j0:j0 + P["bs_patch"]]
                seqs = [(p["ids_true"] if c == "clean" else p["ids_corr"]) + conts[k] for c, k in chunk]
                L = max(len(s) for s in seqs); T = len(p["ids_corr"])
                ids = torch.full((len(seqs), L), be.tok.pad_token_id, dtype=torch.long); mask = torch.zeros_like(ids)
                for b, s in enumerate(seqs):
                    ids[b, :len(s)] = torch.tensor(s); mask[b, :len(s)] = 1
                feats = torch.zeros(len(seqs), K, H.dh, device=dev)
                E = torch.tensor(edit, device=dev); S = torch.tensor(span, device=dev)
                def fn(l, hids, x):
                    x = x.clone()
                    for b, (c, _) in enumerate(chunk):
                        for i in hids:
                            sl = H.sl(i); cur = x[b, E, sl].float(); s = src[l][E, sl]
                            if c == "full64":
                                x[b, E, sl] = s.to(x.dtype)
                            elif c in ("dir64", "rand64"):
                                w = (H.w if c == "dir64" else H.rand)[i]
                                x[b, E, sl] = (cur + ((s - cur) @ w)[:, None] * w).to(x.dtype)
                            feats[b, i] = x[b, S, sl].float().mean(0)
                    return x
                hs = H.register(fn)
                try:
                    hid = base(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).last_hidden_state
                finally:
                    for h in hs: h.remove()
                for b, (c, k) in enumerate(chunk):
                    n = len(conts[k]); tgt = torch.tensor(conts[k], device=dev); lps = []
                    for c0 in range(0, n, 384):
                        hh = hid[b, T - 1 + c0: T - 1 + min(n, c0 + 384)]
                        lp = torch.log_softmax(head(hh).float(), dim=-1)
                        lps.append(lp.gather(1, tgt[c0:c0 + lp.shape[0], None])[:, 0])
                    res[(c, k)] = (float(torch.cat(lps).mean()), feats[b].cpu().numpy().astype(np.float16) if k == 0 else None)
            rec = {"pair": p["pair"], "n_edit": len(edit), "n_span": len(span), "same_statement": p["same_statement"],
                   "bench_verdict_corr": p["bench_verdict_corr"], "bench_verdict_true": p["bench_verdict_true"]}
            for c in ("clean", "corrupt", "full64", "dir64", "rand64"):
                rec[c] = {"lp_true": res[(c, 0)][0], "lp_corr": res[(c, 1)][0], "feat": res[(c, 0)][1].reshape(-1).tolist()}
            f.write(json.dumps(rec) + "\n"); f.flush()
    log.info("[%s] step-token patching done -> %s", model, out)
    return out


# --------------------------------------------------------------------------- steering (GPU)
def steer_conditions(alphas):
    c = [("base", 0.0), ("ablate", 0.0)]
    for a in alphas:
        c += [("push_true", a), ("push_false", a)]
    c += [("random", max(alphas))]
    return c


@torch.no_grad()
def steer(model: str) -> Path:
    from leansteer.data.faithform import extract_statement, load_af, prompt_inputs, unique_steps
    from leansteer.run.collect import get_backend
    from leansteer.run.holdout import holdout_dir
    from leansteer.run.steer import _think_split
    cfg = load_config(CFG); cfg["models"] = [model]; run = Run(cfg); P = {**DEF, **(cfg.get("steptok") or {})}
    be = get_backend(cfg, model, capture_layers=[]); dev = be.device
    H = HeadSet(be, np.load(sdir(run, model) / "dirs.npz"), dev)
    gens = [json.loads(l) for l in (holdout_dir(run, model) / "generations.jsonl").read_text().splitlines() if l.strip()]
    by_pair: Dict[str, dict] = {}
    for g in gens:
        by_pair.setdefault(g["pair"], {})[str(g["is_perturbed"]) in ("True", "true", "1")] = g["uid"]
    pairs = sorted(k for k, v in by_pair.items() if len(v) == 2)
    rng = np.random.default_rng(int(cfg["analysis"]["seed"]) + 91)
    pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), min(P["n_steer"], len(pairs)), replace=False))]
    steps = unique_steps(load_af(models=[model])).set_index("uid")
    uids = [by_pair[q][v] for q in pairs for v in (False, True)]
    rows = steps.loc[uids].reset_index()
    texts = list(prompt_inputs(rows, cfg))
    prompts = [be.prompt(t) for t in texts]
    spans = [be.step_span(pr, s)[0] for pr, s in zip(prompts, rows.step_content)]
    out = sdir(run, model) / "steer.jsonl"
    done = {(json.loads(l)["uid"], json.loads(l)["cond"], json.loads(l)["alpha"]) for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    order = np.argsort([-len(p) for p in prompts], kind="stable")
    with open(out, "a") as f:
        for cond, a in steer_conditions(P["alphas"]):
            todo = [i for i in order if (rows.uid.iloc[i], cond, a) not in done and spans[i]]
            for i0 in range(0, len(todo), P["bs_gen"]):
                idx = todo[i0:i0 + P["bs_gen"]]
                enc = [be.encode(prompts[i]) for i in idx]
                ids, mask, Lp = be._pad(enc)
                pos = [torch.tensor([Lp - len(e) + s for s in spans[i]], device=dev) for e, i in zip(enc, idx)]
                def fn(l, hids, x):
                    if cond == "base" or x.shape[1] == 1:      # prompt (prefill) only
                        return None
                    x = x.clone()
                    for b in range(x.shape[0]):
                        for hi in hids:
                            sl = H.sl(hi); cur = x[b, pos[b], sl].float()
                            if cond == "push_true":
                                new = cur + a * H.diff[hi]
                            elif cond == "push_false":
                                new = cur - a * H.diff[hi]
                            elif cond == "random":
                                new = cur + a * H.diff[hi].norm() * H.rand[hi]
                            else:   # ablate: component along w -> class midpoint
                                w = H.w[hi]; mid = ((H.mu_t[hi] + H.mu_c[hi]) / 2) @ w
                                new = cur + (mid - cur @ w)[:, None] * w
                            x[b, pos[b], sl] = new.to(x.dtype)
                    return x
                hs = H.register(fn)
                try:
                    o = be.model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), max_new_tokens=P["max_new"], do_sample=False,
                                          num_beams=1, pad_token_id=be.tok.pad_token_id, eos_token_id=be.eos_ids, temperature=None, top_p=None, top_k=None)
                finally:
                    for h in hs: h.remove()
                for i, g in zip(idx, o[:, Lp:]):
                    text = be.tok.decode(g, skip_special_tokens=True); _, rest = _think_split(text)
                    r = rows.iloc[i]
                    f.write(json.dumps({"uid": r.uid, "pair": f"{r.problem_id}|{r.node_id}", "is_perturbed": bool(r.is_perturbed),
                                        "cond": cond, "alpha": a, "step": r.step_content, "statement": extract_statement(rest),
                                        "n_gen": int((g != be.tok.pad_token_id).sum())}) + "\n")
                f.flush()
            log.info("[%s] steer %s@%s done", model, cond, a)
    return out


# --------------------------------------------------------------------------- prover input (CPU)
def statements(models) -> Path:
    from leansteer.run.prove import negate_full, statement_key
    cfg = load_config(CFG); run = Run(cfg)
    known = json.loads((run.root / "ext_bench_holdout" / "prove" / "verified.json").read_text())
    d = run.root / "steptok_prove"; d.mkdir(exist_ok=True)
    st = {}
    for m in models:
        p = sdir(run, m) / "steer.jsonl"
        if not p.exists():
            continue
        for l in p.read_text().splitlines():
            g = json.loads(l)
            if not g.get("statement"):
                continue
            k = statement_key(g["statement"])
            if k not in known and k not in st:
                st[k] = {"key": k, "statement": g["statement"], "nl": g["step"], "negation": negate_full(g["statement"])}
    (d / "statements.json").write_text(json.dumps(st))
    log.info("%d new statements to prove -> %s", len(st), d)
    return d


# --------------------------------------------------------------------------- evaluation (CPU)
def evaluate(models, n_boot: int = 2000) -> dict:
    from leansteer.run.prove import statement_key
    cfg = load_config(CFG); run = Run(cfg); rng = np.random.default_rng(0)
    ver = {}
    for f in (run.root / "ext_bench_holdout" / "prove" / "verified.json", run.root / "steptok_prove" / "verified.json"):
        if f.exists():
            ver.update({k: v["verdict"] for k, v in json.loads(f.read_text()).items()})
    res = {}
    for m in models:
        d = sdir(run, m); r = {}
        if (d / "patch.jsonl").exists():
            z = np.load(d / "dirs.npz"); diff = z["mu_t"] - z["mu_c"]
            w = diff / np.linalg.norm(diff, axis=1, keepdims=True); mid = (z["mu_t"] + z["mu_c"]) / 2
            P = [json.loads(l) for l in (d / "patch.jsonl").read_text().splitlines() if l.strip()]
            feat = lambda x: float(((np.array(x["feat"]).reshape(len(w), -1) - mid) * w).sum(1).mean())
            C = ("clean", "corrupt", "full64", "dir64", "rand64")
            LD = {c: np.array([p[c]["lp_true"] - p[c]["lp_corr"] for p in P]) for c in C}
            FE = {c: np.array([feat(p[c]) for p in P]) for c in C}
            pr = {"n_pairs": len(P), "n_edit_mean": float(np.mean([p["n_edit"] for p in P]))}
            for nm, X in (("behaviour", LD), ("feature", FE)):
                gap = X["clean"] - X["corrupt"]; pr[nm] = {"gap_mean": float(gap.mean())}
                for c in ("full64", "dir64", "rand64"):
                    dd = X[c] - X["corrupt"]; idx = [rng.integers(0, len(dd), len(dd)) for _ in range(n_boot)]
                    b = [dd[i].mean() / gap[i].mean() for i in idx]
                    pr[nm][c] = {"restored": float(dd.mean() / gap.mean()), "ci": [float(np.quantile(b, .025)), float(np.quantile(b, .975))]}
            r["patch"] = pr
        if (d / "steer.jsonl").exists():
            G = pd.DataFrame([json.loads(l) for l in (d / "steer.jsonl").read_text().splitlines() if l.strip()])
            G["v"] = [ver.get(statement_key(s)) if isinstance(s, str) and s else "AF_Fail" for s in G.statement]
            G = G[G.v.notna()]
            G["proved"] = G.v.eq("Proved").astype(float); G["tc_fail"] = G.v.isin(["TC_Fail", "AF_Fail"]).astype(float)
            G["key"] = G.cond + "@" + G.alpha.astype(str)
            piv = G.pivot_table(index=["pair", "is_perturbed"], columns="key", values="proved").dropna()
            tcp = G.pivot_table(index=["pair", "is_perturbed"], columns="key", values="tc_fail").reindex(piv.index)
            pairs = piv.index.get_level_values(0).unique().to_numpy()
            pos = {q: i for i, q in enumerate(pairs)}
            def did(a, b, sel=None):
                x = piv[a] - piv[b]
                c = x.xs(True, level=1).reindex(pairs); t = x.xs(False, level=1).reindex(pairs)
                v = (c - t).to_numpy()
                ok = np.isfinite(v); v = v[ok]
                bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
                return {"did": float(v.mean()), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], "n_pairs": int(len(v)),
                        "d_corrupted": float(c[ok].mean()), "d_true": float(t[ok].mean())}
            st = {}
            for k in piv.columns:
                row = {"proved_corrupted": float(piv[k].xs(True, level=1).mean()), "proved_true": float(piv[k].xs(False, level=1).mean()),
                       "tc_fail_true": float(tcp[k].xs(False, level=1).mean()), "tc_fail_corrupted": float(tcp[k].xs(True, level=1).mean())}
                if k != "base@0.0":
                    row["vs_base"] = did(k, "base@0.0")
                    rk = [c for c in piv.columns if c.startswith("random@")]
                    if rk and k not in rk:
                        row["vs_random"] = did(k, rk[0])
                st[k] = row
            r["steer"] = st
        res[m] = r
        log.info("[%s] %s", m, json.dumps(r)[:1500])
    out = run.root / "steptok_results.json"; out.write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "patch", "steer", "statements", "eval"])
    ap.add_argument("--model"); ap.add_argument("--models", nargs="*", default=["goedel", "stepfun", "kimina", "herald"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    {"prep": lambda: prep(a.model), "patch": lambda: patch(a.model), "steer": lambda: steer(a.model),
     "statements": lambda: statements(a.models), "eval": lambda: evaluate(a.models)}[a.cmd]()


if __name__ == "__main__":
    main()
