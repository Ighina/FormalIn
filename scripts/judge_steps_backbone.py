"""Same-weights judge: each autoformalizer's *backbone* answers the judge question of scripts/judge_steps.py.

Identical prompts and scoring to judge_steps.py (direct = log P(TRUE) - log P(FALSE) for the first answer token;
cot = share of TRUE over 5 sampled short reasonings), with three model-specific adjustments so that the one-word
answer is the first generated token:
  * Qwen3-8B: chat template with enable_thinking=False;
  * DeepSeek-R1-Distill-Qwen-7B: the assistant turn is prefilled with an empty think block ("<think>\\n\\n</think>\\n\\n");
  * DeepSeek-Prover-V1.5-Base (no chat template): plain text, "...\\nAnswer:" (direct), "...\\nReasoning:" (cot).

Usage: judge_steps_backbone.py <hf model id> <tag> <gpu_util> <run dir> <set> [<set> ...]   (vLLM env)"""
import json, os, re, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).parent))
MODEL, TAG, UTIL, RUN = sys.argv[1], sys.argv[2], float(sys.argv[3]), Path(sys.argv[4])
SETS = sys.argv[5:]
HEAD = ("You are checking one step of a mathematical argument.\n\nEarlier statements (take them as given):\n{context}\n\n"
        "Step to check:\n{step}\n\nIs the step mathematically correct given the earlier statements?")
DIRECT = HEAD + " Answer with exactly one word: TRUE or FALSE."
COT = HEAD + " Reason briefly, then end with a final line that is exactly 'Verdict: TRUE' or 'Verdict: FALSE'."

todo = []
for name in SETS:
    out = RUN / "judge" / f"{name}.{TAG}.jsonl"
    rows = [json.loads(l) for l in (RUN / "judge" / f"{name}.input.jsonl").read_text().splitlines() if l.strip()]
    done = {json.loads(l)["uid"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    rows = [r for r in rows if r["uid"] not in done]
    if rows:
        todo.append((name, out, rows))
if not todo:
    print("nothing to judge"); sys.exit(0)
tok = AutoTokenizer.from_pretrained(MODEL)
BASE = tok.chat_template is None
llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4096 if "Prover-V1.5" in MODEL else 6144, gpu_memory_utilization=UTIL, seed=0)


def chat(template, r, cot):
    ctx = "\n".join(str(c) for c in r["context"][-12:]) or "(none)"
    q = template.format(context=ctx[-6000:], step=r["step"])
    if BASE:
        return q + ("\nReasoning:" if cot else "\nAnswer:")
    kw = {"enable_thinking": False} if "Qwen3" in MODEL else {}
    p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, **kw)
    if "R1-Distill" in MODEL:
        p = (p if p.rstrip().endswith("<think>") else p + "<think>").rstrip() + "\n\n</think>\n\n"
    return p


for name, out, rows in todo:
    d_outs = llm.generate([chat(DIRECT, r, False) for r in rows], SamplingParams(temperature=0.0, max_tokens=2, logprobs=20), use_tqdm=False)
    c_outs = llm.generate([chat(COT, r, True) for r in rows], SamplingParams(n=5, temperature=0.7, top_p=0.95, max_tokens=400, seed=0), use_tqdm=False)
    with open(out, "a") as f:
        for r, d, c in zip(rows, d_outs, c_outs):
            lp = {"TRUE": -25.0, "FALSE": -25.0}
            first = d.outputs[0].logprobs[0] if d.outputs[0].logprobs else {}
            for v in first.values():
                t = (v.decoded_token or "").strip().upper()
                for k in lp:
                    if t and (k.startswith(t) or t.startswith(k)) and len(t) >= 2:
                        lp[k] = max(lp[k], v.logprob)
            votes = []
            for o in c.outputs:
                m = re.findall(r"verdict\s*:\s*\**\s*(true|false)", o.text, flags=re.I)
                if m:
                    votes.append(m[-1].lower() == "true")
            f.write(json.dumps({"uid": r["uid"], "direct": lp["TRUE"] - lp["FALSE"], "cot": (sum(votes) / len(votes)) if votes else 0.5,
                                "n_votes": len(votes), "direct_text": d.outputs[0].text.strip()}) + "\n")
    print(f"{name}: judged {len(rows)} steps with {MODEL} -> {out}", flush=True)
