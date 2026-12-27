"""GSM8K test (1319) plus its GSM-Plus perturbations (7 per question; 'critical thinking' has no numeric answer and is excluded),
greedy, Can Muon's gsm8k_qa format (llama/lm_eval_tasks/gsm8k_qa.yaml @ 538bec87): prompt "Q: {question}\\nA: ", stop at "Q:"
or EOS, max 1024 new tokens. Every item carries its cluster = the index of its GSM8K test question, so the readout averages within
a question's cluster and bootstraps clusters. Primary reading: strict-match "#### <number>" (the format the subset trains);
flexible-extract (last number) is a ruler check. Scoring: an integer gold needs an exactly equal number; a decimal or fraction
gold accepts a relative error <= 1e-3 (GSM-Plus rounds some answers to 2 decimals). vLLM capped at its own memory share.

python -I eval_gsm8k.py <model_dir_or_hub_id> <out_dir> [--limit N]     (--limit keeps the first N clusters, smoke only)
"""
import argparse
import hashlib
import json
import os
import re
import time
from fractions import Fraction

from datasets import load_dataset
from vllm import LLM, SamplingParams

GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
PLUS_REV = "3b708db57b96a16e8e3368ed2956990c0809440e"
GPU_SHARE = 0.40
STRICT = re.compile(r"#### (\-?[0-9\.,/]+)")
FLEX = re.compile(r"(-?[$0-9.,/]{2,})|(-?[0-9]+)")

T0 = time.time()
SELF_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--limit", type=int, required=False)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

gsm = load_dataset("openai/gsm8k", "main", split="test", revision=GSM_REV)
assert len(gsm) == 1319, len(gsm)
plus = load_dataset("qintongli/GSM-Plus", split="test", revision=PLUS_REV)
assert len(plus) == 10552, len(plus)
q_index = {q: i for i, q in enumerate(gsm["question"])}
items = [{"cluster": i, "source": "gsm8k", "question": r["question"], "gold": r["answer"].split("####")[-1]} for i, r in enumerate(gsm)]
items += [{"cluster": q_index[r["seed_question"]], "source": r["perturbation_type"], "question": r["question"], "gold": r["answer"]}
          for r in plus if r["perturbation_type"] != "critical thinking"]
assert len(items) == 1319 + 7 * 1319, len(items)
if args.limit:
    items = [it for it in items if it["cluster"] < args.limit]


def to_num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    if not s:
        return None
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def correct(pred, gold):
    if pred is None:
        return False
    if gold.denominator == 1:
        return pred == gold
    return abs(pred - gold) <= Fraction(1, 1000) * abs(gold)


llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=GPU_SHARE, max_model_len=2048, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=1024, stop=["Q:", "<|endoftext|>", "<|im_end|>"])
outs = llm.generate([f"Q: {it['question']}\nA: " for it in items], sp)
recs = []
for i, (it, o) in enumerate(zip(items, outs)):
    text = o.outputs[0].text
    gold = to_num(it["gold"])
    assert gold is not None, it
    m = STRICT.search(text)
    strict = to_num(m.group(1)) if m else None
    flex_all = [a or b for a, b in FLEX.findall(text)]
    flex = to_num(flex_all[-1]) if flex_all else None
    recs.append({"idx": i, "cluster": it["cluster"], "source": it["source"], "gold": str(gold),
                 "strict": None if strict is None else str(strict), "flex": None if flex is None else str(flex),
                 "correct_strict": correct(strict, gold), "correct_flex": correct(flex, gold), "parsed_strict": strict is not None,
                 "finish": o.outputs[0].finish_reason, "n_gen_tokens": len(o.outputs[0].token_ids), "output": text})
with open(os.path.join(args.out, "gsm8k_records.jsonl"), "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
n = len(recs)
g8 = [r for r in recs if r["source"] == "gsm8k"]
summary = {"model": args.model, "script_sha": SELF_SHA, "wall_s": time.time() - T0, "n": n, "n_gsm8k": len(g8), "acc_strict": sum(r["correct_strict"] for r in recs) / n,
           "acc_strict_gsm8k": sum(r["correct_strict"] for r in g8) / len(g8),
           "acc_flex": sum(r["correct_flex"] for r in recs) / n, "parse_rate_strict": sum(r["parsed_strict"] for r in recs) / n,
           "truncated_rate": sum(r["finish"] == "length" for r in recs) / n}
json.dump(summary, open(os.path.join(args.out, "gsm8k_summary.json"), "w"), indent=1)
print(json.dumps(summary))
