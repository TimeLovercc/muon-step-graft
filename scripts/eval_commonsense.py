"""Forgetting tasks of Can Muon Table 5: ARC-c, ARC-e, HellaSwag, OBQA, PIQA, zero-shot, lm-evaluation-harness default prompts,
metric acc_norm (Can Muon's pretrained Llama 2-7B row 45.0/73.8/76.2/44.0/78.7 matches lm-eval acc_norm). Per-item records kept
for the paired bootstrap. Torch memory capped at its own share of the card.

python -I eval_commonsense.py <model_dir_or_hub_id> <out_dir> [--limit N]
"""
import argparse
import hashlib
import json
import os
import time

import torch
import lm_eval

TASKS = ["arc_challenge", "arc_easy", "hellaswag", "openbookqa", "piqa"]
EXPECTED_N = {"arc_challenge": 1172, "arc_easy": 2376, "hellaswag": 10042, "openbookqa": 500, "piqa": 1838}
GPU_SHARE = 0.45

T0 = time.time()
SELF_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--limit", type=int, required=False)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.cuda.set_per_process_memory_fraction(GPU_SHARE)

res = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={args.model},dtype=bfloat16", tasks=TASKS, num_fewshot=0,
                              batch_size=32, device="cuda", log_samples=True, limit=args.limit)
summary = {"model": args.model, "script_sha": SELF_SHA, "tasks": {}}
with open(os.path.join(args.out, "commonsense_records.jsonl"), "w") as f:
    for t in TASKS:
        samples = res["samples"][t]
        if args.limit is None:
            assert len(samples) == EXPECTED_N[t], (t, len(samples))
        accs = []
        for s in samples:
            f.write(json.dumps({"task": t, "doc_id": s["doc_id"], "acc_norm": float(s["acc_norm"]), "acc": float(s["acc"])}) + "\n")
            accs.append(float(s["acc_norm"]))
        summary["tasks"][t] = {"n": len(accs), "acc_norm": sum(accs) / len(accs), "harness_acc_norm": res["results"][t]["acc_norm,none"]}
summary["avg_acc_norm"] = sum(v["acc_norm"] for v in summary["tasks"].values()) / len(TASKS)
summary["max_mem_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
summary["wall_s"] = time.time() - T0
json.dump(summary, open(os.path.join(args.out, "commonsense_summary.json"), "w"), indent=1)
print(json.dumps(summary))
