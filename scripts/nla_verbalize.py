"""NLA activation verbalizer (AV) with vLLM prompt embeddings (run in the `bmuq` env, on a gpuq card).

Recipe from kitft/nla-inference (README + nla_meta.yaml): chat-template the sidecar's AV prompt with
tokenize=True, embed with the AV's own embedding matrix, replace the embedding at the injection token (verified by
its two neighbours) with the activation rescaled to L2 = injection_scale, sample at T=1, parse <explanation>.

    python scripts/nla_verbalize.py --vectors a.npy [b.npy ...] --n 8 [--max-tokens 200] [--seed 0]

Writes <vectors>.nla.jsonl next to each input (one line per row: {"i", "texts": [...], "raw_ok": [...]}),
resumable by row.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer

AV_REPO = "kitft/nla-qwen2.5-7b-L20-av"
EXPL = re.compile(r"<explanation>\s*(.*?)\s*(?:</explanation>|$)", re.DOTALL)


def load_av(av_dir: Path):
    meta = yaml.safe_load((av_dir / "nla_meta.yaml").read_text())
    tok = AutoTokenizer.from_pretrained(str(av_dir))
    t = meta["tokens"]
    assert tok.encode(t["injection_char"], add_special_tokens=False) == [t["injection_token_id"]]
    content = meta["prompt_templates"]["av"].format(injection_char=t["injection_char"])
    ids = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    ids = list(ids)
    pos = [p for p, x in enumerate(ids) if x == t["injection_token_id"]
           and ids[p - 1] == t["injection_left_neighbor_id"] and ids[p + 1] == t["injection_right_neighbor_id"]]
    assert len(pos) == 1, pos
    idx = json.loads((av_dir / "model.safetensors.index.json").read_text())["weight_map"]
    key = next(k for k in idx if k.endswith("embed_tokens.weight"))
    with safe_open(str(av_dir / idx[key]), framework="pt") as f:
        W = f.get_tensor(key)
    base = W[torch.tensor(ids)].float()            # Qwen: embed_scale 1.0
    return meta, base, pos[0]


def embeds_for(base: torch.Tensor, pos: int, v: np.ndarray, scale: float) -> torch.Tensor:
    e = base.clone()
    vt = torch.from_numpy(np.asarray(v, dtype=np.float32))
    e[pos] = vt * (scale / vt.norm().clamp_min(1e-6))
    return e.to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--gpu-util", type=float, default=0.55)
    ap.add_argument("--suffix", default="nla")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    av_dir = Path(snapshot_download(AV_REPO))
    meta, base, pos = load_av(av_dir)
    scale = float(meta["extraction"]["injection_scale"])
    llm = LLM(model=str(av_dir), enable_prompt_embeds=True, enable_prefix_caching=False, dtype="bfloat16",
              gpu_memory_utilization=a.gpu_util, max_model_len=1024, seed=a.seed, enforce_eager=True)
    sp = SamplingParams(n=a.n, temperature=1.0, max_tokens=a.max_tokens, seed=a.seed, skip_special_tokens=False)
    for vp in a.vectors:
        V = np.load(vp, mmap_mode="r")
        out = Path(f"{vp[:-4]}.{a.suffix}.jsonl")
        done = sum(1 for _ in open(out)) if out.exists() else 0
        print(f"[nla] {vp}: {len(V)} rows, {done} done", flush=True)
        with open(out, "a") as f:
            for c0 in range(done, len(V), a.chunk):
                c1 = min(c0 + a.chunk, len(V))
                prompts = [{"prompt_embeds": embeds_for(base, pos, V[i], scale)} for i in range(c0, c1)]
                res = llm.generate(prompts, sp, use_tqdm=False)
                for i, r in zip(range(c0, c1), res):
                    texts, ok = [], []
                    for o in r.outputs:
                        m = EXPL.search(o.text)
                        texts.append(m.group(1).strip() if m else o.text.strip())
                        ok.append(bool(m) and "</explanation>" in o.text)
                    f.write(json.dumps({"i": i, "texts": texts, "raw_ok": ok}) + "\n")
                f.flush()
                print(f"[nla] {out.name}: {c1}/{len(V)}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
