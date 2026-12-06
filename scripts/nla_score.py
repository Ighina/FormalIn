"""Blind scorer for NLA explanations (run in the `bmuq` env, on a gpuq card).

The scorer sees ONE explanation and nothing else: not the step, not the premises, not the label. Score per
explanation = log P(YES) - log P(NO) for the question below (direct, temperature 0), plus a keyword flag.

    python scripts/nla_score.py <hf model id> <tag> <gpu_util> X.nla.jsonl [Y.nla.jsonl ...]

Writes X.nla.score_<tag>.jsonl: {"i", "s": [K scores], "kw": [K flags]}. Resumable per file.
"""
import json
import os
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL, TAG, UTIL = sys.argv[1], sys.argv[2], float(sys.argv[3])
FILES = sys.argv[4:]
Q = ("Below is a description, written by an interpretability tool, of what a language model was internally "
     "representing while it read some text.\n\n<description>\n{e}\n</description>\n\n"
     "Does this description say or imply that the text contains a mathematical error, a mistaken or incorrect "
     "calculation, a false claim, or an inconsistency? Answer with exactly one word: YES or NO.")
KW = re.compile(r"\b(error|errors|erroneous|mistake|mistaken|incorrect(ly)?|wrong|miscalculat\w*|inconsisten\w*|"
                r"discrepanc\w*|contradict\w*|flaw\w*|typo|false|invalid|should (be|have been)|actually (is|equals))\b", re.I)

tok = AutoTokenizer.from_pretrained(MODEL)
llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=UTIL, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)


def lp_of(first):
    lp = {"YES": -25.0, "NO": -25.0}
    for v in first.values():
        t = (v.decoded_token or "").strip().upper()
        for k in lp:
            if t and (k == t or (len(t) >= 2 and k.startswith(t))):
                lp[k] = max(lp[k], v.logprob)
    return lp["YES"] - lp["NO"]


for fp in FILES:
    out = fp[:-6] + f".score_{TAG}.jsonl"
    rows = [json.loads(l) for l in open(fp)]
    done = sum(1 for _ in open(out)) if os.path.exists(out) else 0
    rows = rows[done:]
    if not rows:
        print(f"{fp}: done"); continue
    prompts = [tok.apply_chat_template([{"role": "user", "content": Q.format(e=t[:3000])}], tokenize=False,
                                       add_generation_prompt=True) for r in rows for t in r["texts"]]
    res = llm.generate(prompts, sp, use_tqdm=False)
    k = 0
    with open(out, "a") as f:
        for r in rows:
            n = len(r["texts"])
            s = [lp_of(o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}) for o in res[k:k + n]]
            f.write(json.dumps({"i": r["i"], "s": s, "kw": [bool(KW.search(t)) for t in r["texts"]]}) + "\n")
            k += n
    print(f"{fp}: scored {len(rows)} rows with {MODEL} -> {out}", flush=True)
