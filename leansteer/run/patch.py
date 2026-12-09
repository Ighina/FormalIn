"""Stages ``patch`` / ``patch-eval``: activation patching on minimal (true, corrupted) step pairs.

Where in the network does the corruption stop mattering?  For held-out pairs whose two prompts have the
same number of tokens (the corruption substitutes tokens in place; parents and template are identical),
we run the *corrupted* prompt and overwrite part of its residual stream with the *true* prompt's
(denoising), one (layer, position group) at a time:

    diff        the positions where the two prompts differ
    step_rest   the step's tokens after the last differing one
    post        the template tokens after the step, up to the last-but-one
    last        the last prompt token (where the probes read)
    after_all   everything from the first differing position on (sanity: restores the clean run)

and, at ``last`` and ``after_all``, a *direction-only* patch that moves only the component along the
falsity (corruption-detector) direction of that layer to its clean value.  Two readouts per patch:

    falsity     the detector score at the last prompt token, at the detector's selected layer
    behaviour   LD = mean log-prob of the true run's own greedy output minus that of the corrupted run's
                greedy output, both teacher-forced after the patched prompt

Each is reported as the restored fraction (patched - corrupted) / (clean - corrupted).  Position groups
before the first difference are identical in both runs and are not patched.  Pairs come from the
``holdout-gen`` generations, so the prover verdict of both variants is known at evaluation time.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from leansteer.analysis.probes import load_direction
from leansteer.data.faithform import load_af, prompt_inputs, unique_steps
from leansteer.experiment import Run, write_json
from leansteer.models.backend import HFBackend
from leansteer.run.collect import get_backend
from leansteer.run.holdout import NAME, holdout_dir

log = logging.getLogger(__name__)
DEFAULTS = {"n_pairs": 200, "layer_step": 4, "max_cont_tokens": 1536, "max_diff_tokens": 16, "batch_rows": 12}
GROUPS = ("diff", "step_rest", "post", "last", "after_all")
DIR_GROUPS = ("last", "after_all")


def pcfg(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("patch") or {})}


def _module(backend: HFBackend, layer: int):
    return backend.embed if layer == 0 else backend.layers[layer - 1]


@torch.no_grad()
def _capture(backend: HFBackend, ids: List[int], layers: List[int]) -> Dict[int, torch.Tensor]:
    """Residual stream of one prompt at ``layers``: layer -> [T, d] (on device, model dtype)."""
    store: Dict[int, torch.Tensor] = {}
    def mk(L):
        def hook(module, args, output):
            store[L] = (output[0] if isinstance(output, tuple) else output)[0].detach().clone()
        return hook
    handles = [_module(backend, L).register_forward_hook(mk(L)) for L in layers]
    try:
        x = torch.tensor([ids], device=backend.device)
        _base(backend)(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return store


def _base(backend: HFBackend):
    return getattr(backend.model, backend.model.base_model_prefix)


@torch.no_grad()
def _run(backend: HFBackend, prompt_ids: List[int], conts: List[List[int]], plans: List[Optional[dict]],
         src: Dict[int, torch.Tensor], read_layer: int, w_read: torch.Tensor, splits: List[int]) -> List[dict]:
    """One batch: row b = corrupted/clean prompt ``prompt_ids[b]`` + continuation ``conts[b]`` under ``plans[b]``
    (None or {layer, pos, mode, w}).  Returns per row the detector score at the last prompt token and the mean
    log-prob of the continuation (whole / before ``splits[b]`` / from ``splits[b]``)."""
    B = len(conts); T = len(prompt_ids[0])
    L = T + max(len(c) for c in conts)
    pad = backend.tok.pad_token_id
    ids = torch.full((B, L), pad, dtype=torch.long); mask = torch.zeros((B, L), dtype=torch.long)
    for b in range(B):
        seq = prompt_ids[b] + conts[b]
        ids[b, :len(seq)] = torch.tensor(seq); mask[b, :len(seq)] = 1
    by_layer = defaultdict(list)
    for b, p in enumerate(plans):
        if p is not None:
            by_layer[p["layer"]].append((b, p))
    reads = {}
    def mk(Lr):
        def hook(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            mod = False
            for b, p in by_layer.get(Lr, []):
                if not mod:
                    hs = hs.clone(); mod = True
                pos = p["pos"].to(hs.device)
                s = src[Lr][pos].to(hs.dtype)
                if p["mode"] == "full":
                    hs[b, pos] = s
                else:
                    w = p["w"].to(device=hs.device, dtype=torch.float32)
                    cur = hs[b, pos].float()
                    hs[b, pos] = (cur + ((s.float() - cur) @ w)[:, None] * w).to(hs.dtype)
            if Lr == read_layer:
                reads["s"] = (hs[:, T - 1, :].float() @ w_read.to(hs.device)).cpu().numpy()
            if mod:
                return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
            return None
        return hook
    handles = [_module(backend, Lr).register_forward_hook(mk(Lr)) for Lr in set(by_layer) | {read_layer}]
    try:
        hid = _base(backend)(input_ids=ids.to(backend.device), attention_mask=mask.to(backend.device), use_cache=False).last_hidden_state
    finally:
        for h in handles:
            h.remove()
    head = backend.model.get_output_embeddings()
    out = []
    for b in range(B):
        n = len(conts[b])
        tgt = torch.tensor(conts[b], device=backend.device)
        lps = []
        for c0 in range(0, n, 384):   # logits of the positions that predict continuation tokens c0..c1
            h = hid[b, T - 1 + c0: T - 1 + min(n, c0 + 384)]
            lp = torch.log_softmax(head(h).float(), dim=-1)
            lps.append(lp.gather(1, tgt[c0:c0 + lp.shape[0], None])[:, 0])
        lp = torch.cat(lps).cpu().numpy()
        k = min(max(splits[b], 0), n)
        out.append({"s": float(reads["s"][b]), "lp": float(lp.mean()), "lp_head": float(lp[:k].mean()) if k else None,
                    "lp_tail": float(lp[k:].mean()) if k < n else None})
    return out


def _trim(backend: HFBackend, ids: List[int], max_tokens: int) -> Optional[List[int]]:
    """A generation that is too long (Herald keeps writing after its theorem until the token cap) is cut right after
    its first ``sorry``; ``None`` when even that part exceeds ``max_tokens``."""
    if len(ids) <= max_tokens:
        return ids
    if "sorry" not in backend.tok.decode(ids[:max_tokens]):
        return None
    lo, hi = 1, max_tokens
    while lo < hi:
        mid = (lo + hi) // 2
        if "sorry" in backend.tok.decode(ids[:mid]):
            hi = mid
        else:
            lo = mid + 1
    return ids[:lo]


def eligible_pairs(cfg: dict, model: str, backend: HFBackend) -> List[dict]:
    run = Run(cfg); pc = pcfg(cfg)
    gens = {}
    for l in (holdout_dir(run, model) / "generations.jsonl").read_text().splitlines():
        g = json.loads(l); gens[g["uid"]] = g
    steps = unique_steps(load_af(models=[model]))
    steps = steps[steps.uid.isin(gens)].reset_index(drop=True)
    text = dict(zip(steps.uid, prompt_inputs(steps, cfg))); step_of = dict(zip(steps.uid, steps.step_content))
    by_pair = defaultdict(dict)
    for g in gens.values():
        by_pair[g["pair"]][bool(g["is_perturbed"])] = g
    out, n_seen, why = [], 0, defaultdict(int)
    for pair in sorted(by_pair):
        v = by_pair[pair]
        if len(v) != 2 or "ids" not in v[True] or "ids" not in v[False]:
            continue
        n_seen += 1
        pt, pf = backend.prompt(text[v[False]["uid"]]), backend.prompt(text[v[True]["uid"]])   # true, corrupted
        it, ic = backend.encode(pt), backend.encode(pf)
        if len(it) != len(ic):
            why["length"] += 1; continue
        diff = [i for i, (x, y) in enumerate(zip(it, ic)) if x != y]
        if not diff or len(diff) > int(pc["max_diff_tokens"]):
            why["n_diff"] += 1; continue
        span, T = backend.step_span(pf, step_of[v[True]["uid"]])
        if not span or diff[0] < span[0] or diff[-1] > span[-1]:
            why["outside_step"] += 1; continue
        cont = {k: _trim(backend, v[k]["ids"], int(pc["max_cont_tokens"])) for k in (True, False)}
        if cont[True] is None or cont[False] is None or min(len(cont[True]), len(cont[False])) < 4:
            why["cont_length"] += 1; continue
        groups = {"diff": diff, "step_rest": [i for i in span if i > diff[-1]], "post": list(range(span[-1] + 1, T - 1)),
                  "last": [T - 1], "after_all": list(range(diff[0], T))}
        out.append({"pair": pair, "ids_true": it, "ids_corr": ic, "groups": groups, "span": span, "T": T, "n_diff": len(diff),
                    "cont_true": cont[False], "cont_corr": cont[True], "trimmed": len(cont[False]) < len(v[False]["ids"]) or len(cont[True]) < len(v[True]["ids"]),
                    "split_true": int(v[False].get("n_think_tokens") or 0),
                    "split_corr": int(v[True].get("n_think_tokens") or 0),
                    "same_statement": (v[True].get("statement") or "").split() == (v[False].get("statement") or "").split(),
                    "bench_verdict_true": v[False]["bench_verdict"], "bench_verdict_corr": v[True]["bench_verdict"]})
    log.info("[%s] %d pairs with both generations, %d eligible for patching (excluded: %s)", model, n_seen, len(out), dict(why))
    return out


def run_patch(cfg: dict, model: str, backend: Optional[HFBackend] = None) -> Path:
    run = Run(cfg); pc = pcfg(cfg)
    backend = backend or get_backend(cfg, model, capture_layers=[])
    d = run.model_dir(model) / "patch"; d.mkdir(exist_ok=True)
    out_path = d / "pairs.jsonl"
    pairs = eligible_pairs(cfg, model, backend)
    rng = np.random.default_rng(int(cfg["analysis"]["seed"]) + 31)
    if len(pairs) > int(pc["n_pairs"]):
        pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), int(pc["n_pairs"]), replace=False))]
    if cfg.get("limit"):
        pairs = pairs[: int(cfg["limit"])]
    done = {json.loads(l)["pair"] for l in out_path.read_text().splitlines() if l.strip()} if out_path.exists() else set()
    read_layer, z = load_direction(run, model, "prompt_last", "perturbed_detect")
    w_read = torch.tensor(z["direction"], dtype=torch.float32)
    layers = sorted(set(range(0, backend.n_layers + 1, int(pc["layer_step"]))) | {backend.n_layers})
    dirs = {}
    for L in layers:
        try:
            dirs[L] = torch.tensor(load_direction(run, model, "prompt_last", "perturbed_detect", layer=L)[1]["direction"], dtype=torch.float32)
        except FileNotFoundError:
            pass
    write_json(d / "meta.json", {"model": model, "layers": layers, "read_layer": read_layer, "dir_layers": sorted(dirs), "groups": GROUPS,
                                 "n_selected": len(pairs), **pc})
    bs = int(pc["batch_rows"])
    with open(out_path, "a") as f:
        for p in tqdm([p for p in pairs if p["pair"] not in done], desc=f"patch {model}"):
            src = _capture(backend, p["ids_true"], layers)
            conts, splits = [p["cont_true"], p["cont_corr"]], [p["split_true"], p["split_corr"]]
            base = _run(backend, [p["ids_true"]] * 2 + [p["ids_corr"]] * 2, conts * 2, [None] * 4, src, read_layer, w_read, splits * 2)
            jobs = []   # (layer, group, mode, plan)
            for L in layers:
                for g in GROUPS:
                    pos = p["groups"][g]
                    if pos:
                        jobs.append((L, g, "full", {"layer": L, "pos": torch.tensor(pos), "mode": "full"}))
                if L in dirs:
                    for g in DIR_GROUPS:
                        jobs.append((L, g, "dir", {"layer": L, "pos": torch.tensor(p["groups"][g]), "mode": "dir", "w": dirs[L]}))
            res = []
            rows = [(j, c) for j in jobs for c in (0, 1)]
            rows.sort(key=lambda r: len(conts[r[1]]))   # similar lengths together
            got = {}
            for i0 in range(0, len(rows), bs):
                chunk = rows[i0:i0 + bs]
                outs = _run(backend, [p["ids_corr"]] * len(chunk), [conts[c] for _, c in chunk], [j[3] for j, _ in chunk], src,
                            read_layer, w_read, [splits[c] for _, c in chunk])
                for (j, c), o in zip(chunk, outs):
                    got[(j[0], j[1], j[2], c)] = o
            for (L, g, mode, _) in jobs:
                a, b = got[(L, g, mode, 0)], got[(L, g, mode, 1)]
                res.append({"layer": L, "group": g, "mode": mode, "s": a["s"], "lp_true": a["lp"], "lp_corr": b["lp"],
                            "lp_true_head": a["lp_head"], "lp_corr_head": b["lp_head"], "lp_true_tail": a["lp_tail"], "lp_corr_tail": b["lp_tail"]})
            rec = {k: p[k] for k in ("pair", "T", "n_diff", "same_statement", "trimmed", "bench_verdict_true", "bench_verdict_corr")}
            rec.update({"n_cont_true": len(p["cont_true"]), "n_cont_corr": len(p["cont_corr"]),
                        "group_sizes": {g: len(v) for g, v in p["groups"].items()},
                        "clean": {"s": base[0]["s"], "lp_true": base[0]["lp"], "lp_corr": base[1]["lp"]},
                        "corrupt": {"s": base[2]["s"], "lp_true": base[2]["lp"], "lp_corr": base[3]["lp"]}, "patches": res})
            f.write(json.dumps(rec) + "\n"); f.flush()
            del src
    log.info("[%s] patching done: %s", model, out_path)
    return out_path


def run_patch_eval(cfg: dict, min_gap_s: float = 0.25, min_gap_ld: float = 0.02, n_boot: int = 2000) -> dict:
    """Restored fraction per (layer, group, mode), mean over pairs with a bootstrap CI, for the falsity score and
    for the behavioural log-prob difference; also split by what the prover says about the corrupted variant."""
    run = Run(cfg); rng = np.random.default_rng(0)
    vp = run.root / f"ext_{NAME}" / "verdicts.json"
    verdicts = json.loads(vp.read_text()) if vp.exists() else {}
    out = {"models": {}}
    md = ["## Activation patching on (true, corrupted) pairs (stage `patch`)", ""]
    for model in cfg["models"]:
        p = run.model_dir(model) / "patch" / "pairs.jsonl"
        if not p.exists():
            continue
        recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        gens = {json.loads(l)["pair"] + "|" + str(int(json.loads(l)["is_perturbed"])): json.loads(l)["uid"]
                for l in (holdout_dir(run, model) / "generations.jsonl").read_text().splitlines()}
        def outcome(r):
            v = verdicts.get(f"{model}|{gens.get(r['pair'] + '|1')}")
            return {"Proved": "repaired", "Refuted": "refuted"}.get(v, "other" if v else "unknown")
        sd_s = float(np.std([r["clean"]["s"] for r in recs] + [r["corrupt"]["s"] for r in recs])) or 1.0
        cells = defaultdict(lambda: defaultdict(list))   # (layer, group, mode) -> metric[/outcome] -> values
        n_s = n_ld = 0
        for r in recs:
            gs = r["clean"]["s"] - r["corrupt"]["s"]
            ld_clean = r["clean"]["lp_true"] - r["clean"]["lp_corr"]; ld_corr = r["corrupt"]["lp_true"] - r["corrupt"]["lp_corr"]
            gl = ld_clean - ld_corr
            ok_s, ok_l = gs > min_gap_s * sd_s, gl > min_gap_ld
            n_s += ok_s; n_ld += ok_l
            oc = outcome(r)
            for q in r["patches"]:
                key = (q["layer"], q["group"], q["mode"])
                if ok_s:
                    v = (q["s"] - r["corrupt"]["s"]) / gs
                    cells[key]["falsity"].append(v); cells[key][f"falsity/{oc}"].append(v)
                if ok_l:
                    v = ((q["lp_true"] - q["lp_corr"]) - ld_corr) / gl
                    cells[key]["behaviour"].append(v); cells[key][f"behaviour/{oc}"].append(v)
        table = []
        for (L, g, mode), ms in sorted(cells.items()):
            row = {"layer": L, "group": g, "mode": mode}
            for name, vals in ms.items():
                x = np.clip(np.asarray(vals, dtype=float), -2, 3)
                bm = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1) if len(x) > 1 else np.array([x.mean()] * 2)
                row[name] = {"mean": float(x.mean()), "median": float(np.median(x)), "ci": [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))], "n": len(x)}
            table.append(row)
        oc_counts = defaultdict(int)
        for r in recs:
            oc_counts[outcome(r)] += 1
        out["models"][model] = {"n_pairs": len(recs), "n_falsity": int(n_s), "n_behaviour": int(n_ld), "outcomes": dict(oc_counts),
                                "same_statement": float(np.mean([r["same_statement"] for r in recs])), "table": table}
        layers = sorted({t["layer"] for t in table})
        md += [f"### {model}: {len(recs)} pairs ({int(n_s)} with a falsity gap, {int(n_ld)} with a behavioural gap; outcomes {dict(oc_counts)})", ""]
        for metric in ("falsity", "behaviour"):
            md += [f"**{metric}** restored fraction (mean over pairs) by layer", "", "| patch | " + " | ".join(f"L{l}" for l in layers) + " |", "|---|" + "---|" * len(layers)]
            for g, mode in [(g, "full") for g in GROUPS] + [(g, "dir") for g in DIR_GROUPS]:
                cell = {t["layer"]: t for t in table if t["group"] == g and t["mode"] == mode}
                md.append(f"| {g}{' (direction only)' if mode == 'dir' else ''} | " + " | ".join(
                    f"{cell[l][metric]['mean']:.2f}" if l in cell and metric in cell[l] else "–" for l in layers) + " |")
            md.append("")
    write_json(run.root / "patch_results.json", out)
    (run.report_dir() / "patch.md").write_text("\n".join(md) + "\n")
    return {m: {k: v for k, v in r.items() if k != "table"} for m, r in out["models"].items()}
