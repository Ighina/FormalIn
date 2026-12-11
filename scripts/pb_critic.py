"""ProcessBench critic baseline: an instruction model reads the whole solution and returns the index of the earliest
erroneous paragraph (or -1), with ProcessBench's critic prompt, greedy decoding.  Test solutions of ext_pbpipe.
Usage: pb_critic.py <hf_model> <tag> <gpu_util>   ->  ext_pbpipe/critic.<tag>.jsonl  {"id","pred","text"}"""
import json
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL, TAG, UTIL = sys.argv[1], sys.argv[2], float(sys.argv[3])
D = Path("/scratch/users/iacopog/leansteer/runs/af_ctx/ext_pbpipe")
TEMPLATE = ("The following is a math problem and a solution (split into paragraphs, enclosed with tags and indexed from 0):\n\n"
            "[Math Problem]\n\n{problem}\n\n[Solution]\n\n{tagged_response}\n\n"
            "Your task is to review and critique the solution paragraph by paragraph. Once you identify an error in a paragraph, "
            "return the index of the paragraph where the earliest error occurs. Otherwise, return the index of -1 (which typically "
            "denotes \"not found\").\n\nPlease put your final answer (i.e., the index) in \\boxed{{}}.")

sols = [s for s in json.loads((D / "solutions.json").read_text()) if s["split"] == "test"]
out = D / f"critic.{TAG}.jsonl"
done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
sols = [s for s in sols if s["id"] not in done]
if not sols:
    print("nothing to do"); sys.exit(0)
tok = AutoTokenizer.from_pretrained(MODEL)
llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=UTIL, seed=0)


def prompt(s):
    tagged = "".join(f"<paragraph_{i}>\n{p}\n</paragraph_{i}>\n\n" for i, p in enumerate(s["steps"]))
    msg = TEMPLATE.format(problem=s["problem"], tagged_response=tagged.strip())
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)


def parse(t):
    m = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", t)
    return int(m[-1]) if m else None


outs = llm.generate([prompt(s) for s in sols], SamplingParams(temperature=0.0, max_tokens=8192), use_tqdm=True)
with open(out, "a") as f:
    for s, o in zip(sols, outs):
        t = o.outputs[0].text
        f.write(json.dumps({"id": s["id"], "pred": parse(t), "text": t[-1500:]}) + "\n")
print(f"critic {TAG}: {len(sols)} solutions -> {out}")
