"""Held-out corruption recipe: plant ONE minimal, typed edit that makes a true step false given its premises, with a
generator from a different family than the benchmark's DeepSeek adversary (default google/gemma-3-12b-it).
Greedy output plus 4 sampled fallbacks per step (temperature 0.8), kept only if the greedy one is rejected
(acceptance rules in leansteer.analysis.heldout_recipe.accept).

Usage (vLLM env): heldout_recipe_corrupt.py [model] [sources.jsonl] [out.jsonl] [gpu_util]"""
import json, os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

R = "/scratch/users/iacopog/leansteer/runs/af_ctx/ext_recipe2"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-3-12b-it"
SRC = sys.argv[2] if len(sys.argv) > 2 else f"{R}/sources.jsonl"
OUT = sys.argv[3] if len(sys.argv) > 3 else f"{R}/corruptions.raw.jsonl"
UTIL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
PROMPT = (
    "Below are earlier statements of a mathematical solution, taken as given, and one step that is TRUE given them.\n"
    "Make exactly ONE minimal edit to the step so that it becomes mathematically FALSE given the earlier statements.\n"
    "Choose one edit type:\n"
    "- NUMBER: change a number or a computed result\n"
    "- RELATION: flip a relation or a sign (e.g. < to >, = to \\neq, a positive quantity to a negative one)\n"
    "- OPERATION: swap an operation (e.g. addition for multiplication, a square for a square root)\n"
    "- CONDITION: alter a condition or a quantifier (e.g. all to some, even to odd, at least to at most)\n"
    "Keep everything else in the step verbatim: same wording, notation, LaTeX and formatting. Do not explain.\n"
    "Output exactly two lines and nothing else:\n"
    "TYPE: <NUMBER, RELATION, OPERATION or CONDITION>\n"
    "STEP: <the edited step>\n\n"
    "Earlier statements:\n{context}\n\nStep:\n{step}")

rows = [json.loads(l) for l in open(SRC)]
tok = AutoTokenizer.from_pretrained(MODEL)
prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(context="\n".join(r["context"]) or "(none)", step=r["step"])}],
                                   tokenize=False, add_generation_prompt=True) for r in rows]
llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=UTIL, seed=0)
g = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=400), use_tqdm=True)
s = llm.generate(prompts, SamplingParams(n=4, temperature=0.8, top_p=0.95, max_tokens=400, seed=0), use_tqdm=True)
with open(OUT, "w") as f:
    for r, a, b in zip(rows, g, s):
        f.write(json.dumps({"uid": r["uid"], "greedy": a.outputs[0].text, "samples": [o.text for o in b.outputs], "model": MODEL}) + "\n")
print(f"{len(rows)} steps -> {OUT}")
