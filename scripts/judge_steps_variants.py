"""Judge prompt-sensitivity check: the direct (one-word) judge of ``judge_steps.py`` with alternative wordings.

Same inputs (``runs/<run>/judge/<set>.input.jsonl``), same context handling (last 12 parents, last 6,000 characters),
same score (log P(TRUE) - log P(FALSE) of the first answer token, temperature 0).  Only the wording changes.
Writes ``<set>.<tag>_<variant>.jsonl`` with fields uid, direct, direct_text.

Usage: judge_steps_variants.py <hf model id> <tag> <gpu_util> <run dir> <set> [<set> ...]   (vLLM environment)"""
import json, os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL, TAG, UTIL, RUN = sys.argv[1], sys.argv[2], float(sys.argv[3]), Path(sys.argv[4])
SETS = sys.argv[5:]
VARIANTS = {
    # p2: verification framing, premises as "facts", explicit error wording
    "p2": ("The following facts have already been established:\n{context}\n\n"
           "Claim:\n{step}\n\nDoes the claim follow correctly from the established facts, without any calculation "
           "or reasoning error? Reply TRUE if the claim is correct and FALSE if it contains an error. "
           "Reply with one word only."),
    # p3: grader persona, step-first ordering
    "p3": ("You are a meticulous mathematics grader. A student wrote the step below as part of a longer solution.\n\n"
           "Step:\n{step}\n\nPrevious steps of the solution (assume they are correct):\n{context}\n\n"
           "Is the student's step mathematically correct? Answer TRUE or FALSE."),
}

tok = AutoTokenizer.from_pretrained(MODEL)
llm = None


def chat(template, r):
    ctx = "\n".join(str(c) for c in r["context"][-12:]) or "(none)"
    return tok.apply_chat_template([{"role": "user", "content": template.format(context=ctx[-6000:], step=r["step"])}],
                                   tokenize=False, add_generation_prompt=True)


def score(d):
    lp = {"TRUE": -25.0, "FALSE": -25.0}
    first = d.outputs[0].logprobs[0] if d.outputs[0].logprobs else {}
    for v in first.values():
        t = (v.decoded_token or "").strip().upper()
        for k in lp:
            if t and (k.startswith(t) or t.startswith(k)) and len(t) >= 2:
                lp[k] = max(lp[k], v.logprob)
    return lp["TRUE"] - lp["FALSE"]


for name in SETS:
    rows = [json.loads(l) for l in (RUN / "judge" / f"{name}.input.jsonl").read_text().splitlines() if l.strip()]
    for var, template in VARIANTS.items():
        out = RUN / "judge" / f"{name}.{TAG}_{var}.jsonl"
        done = {json.loads(l)["uid"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
        todo = [r for r in rows if r["uid"] not in done]
        if not todo:
            print(f"{name}/{var}: done"); continue
        if llm is None:
            llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=UTIL, seed=0)
        outs = llm.generate([chat(template, r) for r in todo], SamplingParams(temperature=0.0, max_tokens=2, logprobs=20), use_tqdm=True)
        with open(out, "a") as f:
            for r, d in zip(todo, outs):
                f.write(json.dumps({"uid": r["uid"], "direct": score(d), "direct_text": d.outputs[0].text.strip()}) + "\n")
        print(f"{name}/{var}: judged {len(todo)} steps with {MODEL} -> {out}")
