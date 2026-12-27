"""GSM8K test, greedy, Can Muon's gsm8k_qa format (llama/lm_eval_tasks/gsm8k_qa.yaml @ 538bec87): prompt "Q: {question}\\nA: ",
stop at "Q:" or EOS, max 1024 new tokens. Primary reading: strict-match "#### <number>" (the format the subset trains);
flexible-extract (last number) reported as a ruler check. vLLM capped at its own memory share.

python -I eval_gsm8k.py <model_dir_or_hub_id> <out_dir> [--limit N]
"""
import argparse
import json
import os
import re

from datasets import load_dataset
from vllm import LLM, SamplingParams

GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
GPU_SHARE = 0.40
STRICT = re.compile(r"#### (\-?[0-9\.,]+)")
FLEX = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--limit", type=int, required=False)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

ds = load_dataset("openai/gsm8k", "main", split="test", revision=GSM_REV)
assert len(ds) == 1319, len(ds)
items = list(ds)[: args.limit] if args.limit else list(ds)


def norm(s):
    return s.replace(",", "").replace("$", "").strip().rstrip(".")


llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=GPU_SHARE, max_model_len=2048, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=1024, stop=["Q:", "<|endoftext|>", "<|im_end|>"])
outs = llm.generate([f"Q: {it['question']}\nA: " for it in items], sp)
recs = []
for i, (it, o) in enumerate(zip(items, outs)):
    text = o.outputs[0].text
    gold = norm(it["answer"].split("####")[-1])
    m = STRICT.search(text)
    strict = norm(m.group(1)) if m else None
    flex_all = [a or b for a, b in FLEX.findall(text)]
    flex = norm(flex_all[-1]) if flex_all else None
    recs.append({"idx": i, "gold": gold, "strict": strict, "flex": flex, "correct_strict": strict == gold,
                 "correct_flex": flex == gold, "parsed_strict": m is not None, "finish": o.outputs[0].finish_reason,
                 "n_gen_tokens": len(o.outputs[0].token_ids), "output": text})
with open(os.path.join(args.out, "gsm8k_records.jsonl"), "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
n = len(recs)
summary = {"model": args.model, "n": n, "acc_strict": sum(r["correct_strict"] for r in recs) / n,
           "acc_flex": sum(r["correct_flex"] for r in recs) / n, "parse_rate_strict": sum(r["parsed_strict"] for r in recs) / n,
           "truncated_rate": sum(r["finish"] == "length" for r in recs) / n}
json.dump(summary, open(os.path.join(args.out, "gsm8k_summary.json"), "w"), indent=1)
print(json.dumps(summary))
