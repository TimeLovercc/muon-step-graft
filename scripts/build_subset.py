"""Rebuild Can Muon's MetaMathQA 100k training subset (XingyuQu/muon-finetune @ 538bec87, llama/data.py load_meta_math).

Their recipe: load_dataset("meta-math/MetaMathQA", split="train") -> shuffle(seed=42) (HF datasets = np.random.default_rng(42).permutation(n))
-> keep rows whose type contains "GSM" -> x = "Q: {query}\nA: ", y = response.split("\nThe answer is:")[0]
-> keep rows with len(llama2_tokenizer(x + " " + y).input_ids) < max_length (full_sft.sh passes dataset.max_length=1024)
-> first 100,000 rows = train, next 10,000 = eval.

Usage: python -I build_subset.py <MetaMathQA-395K.json> <llama2 tokenizer.json> <base tokenizer.json> <out_dir>
Writes out_dir/train.jsonl, out_dir/eval.jsonl, out_dir/manifest.json (counts, sha256, base-tokenizer statistics).
"""
import hashlib
import json
import sys

import numpy as np
from tokenizers import Tokenizer

SEED = 42
MAX_LLAMA_TOKENS = 1024
TRAIN_SIZE = 100_000
EVAL_SIZE = 10_000
MICRO_BATCH = 8

src, llama_tok_path, base_tok_path, out_dir = sys.argv[1:5]
rows = json.load(open(src))
n_all = len(rows)
perm = np.random.default_rng(SEED).permutation(n_all)

llama = Tokenizer.from_file(llama_tok_path)
base_tok = Tokenizer.from_file(base_tok_path)

gsm = [rows[i] for i in perm if "GSM" in rows[i]["type"]]
formatted = [{"x": f'Q: {r["query"]}\nA: ', "y": r["response"].split("\nThe answer is:")[0], "type": r["type"]} for r in gsm]
need = TRAIN_SIZE + EVAL_SIZE
kept = []
dropped_long = 0
for ex in formatted:
    if len(llama.encode(ex["x"] + " " + ex["y"]).ids) < MAX_LLAMA_TOKENS:
        kept.append(ex)
        if len(kept) == need:
            break
    else:
        dropped_long += 1
assert len(kept) == need, (len(kept), need)
train, evals = kept[:TRAIN_SIZE], kept[TRAIN_SIZE:]

def dump(path, items):
    h = hashlib.sha256()
    with open(path, "w") as f:
        for ex in items:
            line = json.dumps({"x": ex["x"], "y": ex["y"]}, ensure_ascii=False)
            f.write(line + "\n")
            h.update(line.encode())
    return h.hexdigest()

sha_train = dump(f"{out_dir}/train.jsonl", train)
sha_eval = dump(f"{out_dir}/eval.jsonl", evals)

# Base-tokenizer statistics for the training subset: prompt, loss-bearing response (+ eos), padded micro-batch cost.
p_len = np.array([len(base_tok.encode(ex["x"], add_special_tokens=False).ids) for ex in train])
r_len = np.array([len(base_tok.encode(ex["y"], add_special_tokens=False).ids) + 1 for ex in train])
tot = p_len + r_len
order = np.random.default_rng(0).permutation(TRAIN_SIZE)
padded = sum(int(tot[order[i:i + MICRO_BATCH]].max()) * len(order[i:i + MICRO_BATCH]) for i in range(0, TRAIN_SIZE, MICRO_BATCH))
types = {}
for ex in train:
    types[ex["type"]] = types.get(ex["type"], 0) + 1
manifest = {
    "source_rows": n_all, "gsm_rows": len(gsm), "dropped_ge_1024_llama_tokens_before_cut": dropped_long,
    "train_rows": len(train), "eval_rows": len(evals), "sha256_train_jsonl": sha_train, "sha256_eval_jsonl": sha_eval,
    "train_types": types,
    "base_tokens": {"prompt_total": int(p_len.sum()), "loss_bearing_total": int(r_len.sum()), "sequence_total": int(tot.sum()),
                    "sequence_max": int(tot.max()), "sequence_mean": float(tot.mean()), "sequence_p99": float(np.percentile(tot, 99)),
                    "padded_total_microbatch8_random_order": int(padded)},
    "first_train_row": train[0],
}
json.dump(manifest, open(f"{out_dir}/manifest.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in manifest.items() if k != "first_train_row"}, indent=1))
