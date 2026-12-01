"""Judge baseline for formalization faithfulness: a general chat model reads an informal statement and a Lean 4
theorem statement and says whether the Lean statement faithfully formalizes the informal one.  Scores (high = judged
faithful): ``direct`` = log P(TRUE) - log P(FALSE) for a one-word answer; ``cot`` = share of TRUE verdicts over 5
sampled short chains of reasoning.  Reads ``runs/<run>/judge/verif.input.jsonl`` (uid, nl, lean), writes
``verif.<tag>.jsonl``.   Usage: judge_formalization.py <hf model id> <tag> <gpu_util> <run dir>"""
import json, os, re, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL, TAG, UTIL, RUN = sys.argv[1], sys.argv[2], float(sys.argv[3]), Path(sys.argv[4])
SET = sys.argv[5] if len(sys.argv) > 5 else "verif"
HEAD = ("You are checking a Lean 4 formalization of a mathematical statement.\n\nInformal statement:\n{nl}\n\nLean 4 statement:\n{lean}\n\n"
        "Is the Lean 4 statement a faithful formalization of the informal statement (same hypotheses, same conclusion, nothing weakened, strengthened or left out)?")
DIRECT = HEAD + " Answer with exactly one word: TRUE or FALSE."
COT = HEAD + " Reason briefly, then end with a final line that is exactly 'Verdict: TRUE' or 'Verdict: FALSE'."
out = RUN / "judge" / f"{SET}.{TAG}.jsonl"
rows = [json.loads(l) for l in (RUN / "judge" / f"{SET}.input.jsonl").read_text().splitlines() if l.strip()]
done = {json.loads(l)["uid"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
rows = [r for r in rows if r["uid"] not in done]
if not rows:
    print("nothing to judge"); sys.exit(0)
tok = AutoTokenizer.from_pretrained(MODEL)
llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=UTIL, seed=0)
chat = lambda tpl, r: tok.apply_chat_template([{"role": "user", "content": tpl.format(nl=r["nl"], lean=r["lean"])}], tokenize=False, add_generation_prompt=True)
d_outs = llm.generate([chat(DIRECT, r) for r in rows], SamplingParams(temperature=0.0, max_tokens=2, logprobs=20), use_tqdm=True)
c_outs = llm.generate([chat(COT, r) for r in rows], SamplingParams(n=5, temperature=0.7, top_p=0.95, max_tokens=400, seed=0), use_tqdm=True)
with open(out, "a") as f:
    for r, d, c in zip(rows, d_outs, c_outs):
        lp = {"TRUE": -25.0, "FALSE": -25.0}
        for v in (d.outputs[0].logprobs[0] if d.outputs[0].logprobs else {}).values():
            t = (v.decoded_token or "").strip().upper()
            for k in lp:
                if t and (k.startswith(t) or t.startswith(k)) and len(t) >= 2:
                    lp[k] = max(lp[k], v.logprob)
        votes = [m[-1].lower() == "true" for m in (re.findall(r"verdict\s*:\s*\**\s*(true|false)", o.text, flags=re.I) for o in c.outputs) if m]
        f.write(json.dumps({"uid": r["uid"], "direct": lp["TRUE"] - lp["FALSE"], "cot": (sum(votes) / len(votes)) if votes else 0.5, "n_votes": len(votes)}) + "\n")
print(f"judged {len(rows)} formalizations with {MODEL} -> {out}")
