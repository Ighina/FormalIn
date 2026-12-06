"""Export the NLA inputs: test-split rows with labels and layer-21 vectors from the stored activations.

    rows_<model>.parquet           one row per test step variant (uid) of that model: problem/node ids, pair id,
                                   is_perturbed, verdict, split, and the task memberships used in the paper
    vec_<run>_<model>_<anchor>.npy float32 [N, 3584], same row order (run = ctx | bare)

Usage: python -m leansteer.nla.prep [--models kimina stepfun] [--pilot 300]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from leansteer.analysis.sweep import global_split
from leansteer.data.faithform import build_task, load_af
from leansteer.experiment import Run, load_config
from leansteer.nla import NLA_MODELS, STORE_LAYER

log = logging.getLogger(__name__)
RUNS = {"ctx": "configs/context.yaml", "bare": "configs/default.yaml"}
ANCHORS = ("step_last", "prompt_last", "step_mean")
TASKS = ("perturbed_detect", "sycophancy", "proved", "proved_strict", "perturbed_proved")


def out_dir() -> Path:
    d = Run(load_config(RUNS["ctx"])).root / "nla"
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_rows(cfg: dict, model: str) -> pd.DataFrame:
    df = load_af(models=[model])
    split = global_split(df, cfg)
    seed = int(cfg["analysis"]["seed"])
    rows = df.drop_duplicates("uid").copy()
    rows["split"] = rows.problem_id.map(split)
    rows = rows[rows.split == "test"]
    rows["pair"] = rows.problem_id.astype(str) + "::" + rows.node_id.astype(str)
    for task in TASKS:
        t = build_task(df, task, seed, balance=task in cfg["balance"])
        lab = t.drop_duplicates("uid").set_index("uid").label
        rows[f"t_{task}"] = rows.uid.map(lab).fillna(-1).astype(int)   # -1 = not in this task
    keep = ["uid", "problem_id", "node_id", "pair", "subset", "is_perturbed", "verdict", "step_content", "informal",
            "split"] + [f"t_{t}" for t in TASKS]
    return rows[keep].sort_values(["problem_id", "node_id", "is_perturbed"]).reset_index(drop=True)


def export(models, pilot: int = 0) -> None:
    od = out_dir()
    cfg = load_config(RUNS["ctx"])
    for m in models:
        rows = test_rows(cfg, m)
        if pilot:
            rows = rows.sample(min(pilot, len(rows)), random_state=0).reset_index(drop=True)
        tag = f"pilot_{m}" if pilot else m
        rows.to_parquet(od / f"rows_{tag}.parquet")
        for run, cpath in RUNS.items():
            root = Run(load_config(cpath)).root / m / "acts"
            index = json.loads((root / "index.json").read_text())
            li = index["layers"].index(STORE_LAYER)
            row_of = {u: i for i, u in enumerate(index["uids"])}
            idx = np.array([row_of[u] for u in rows.uid]); o = np.argsort(idx)
            for a in ANCHORS:
                X = np.load(root / f"{a}.npy", mmap_mode="r")
                v = np.asarray(X[idx[o], li]).astype(np.float32)[np.argsort(o)]
                np.save(od / f"vec_{run}_{tag}_{a}.npy", v)
                log.info("[%s/%s/%s] %d vectors, mean L2 %.1f", m, run, a, len(v), float(np.linalg.norm(v, axis=1).mean()))
        log.info("[%s] %d test rows (%d pairs) -> %s", m, len(rows), rows.pair.nunique(), od)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(NLA_MODELS))
    ap.add_argument("--pilot", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    export(a.models, a.pilot)


if __name__ == "__main__":
    main()
