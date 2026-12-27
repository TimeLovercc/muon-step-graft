"""CPU precheck on the GPU machine (CUDA_VISIBLE_DEVICES="", never on a Mac). Three steps, fails loudly on any mismatch.

1. Pinned env: import torch/transformers/vllm/lm_eval/datasets at the pinned versions, load Qwen2.5-1.5B @ 8faed761 on CPU with
   from_pretrained (fp32), instantiate its DynamicCache, assert no meta tensors and float32 finite RoPE inv_freq.
2. Count and shape gates on the whole registered data: train.jsonl parsed rows == 100,000 and sha256 == the value computed on
   CPU on 2026-12-27 (db17be91...); cross-check against HF datasets' own shuffle(seed=42) path on the first 2,000 GSM rows;
   every example tokenizes (Qwen) to <= 1024 tokens with >= 1 loss-bearing token; 3,125 steps of 32; GSM8K test parsed
   rows == 1319 with a '####' answer; lm-eval doc counts ARC-c 1172, ARC-e 2376, HellaSwag 10042, OBQA 500, PIQA 1838.
3. Every arm (adamw, muon, graft_c, graft_d) on a shrunken Qwen2 (2 layers, hidden 64, same vocab, tied embedding, qkv bias):
   one forward/backward on a real micro-batch and one optimizer step; every trained tensor must differ from its start in
   more than half its elements, the aux group must get the same update in all arms, grafts must match norm and direction.

python -I precheck.py <train.jsonl> <MetaMathQA-395K.json>
"""
import hashlib
import json
import os
import sys

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES=''"
import datasets  # noqa: E402
import lm_eval  # noqa: E402
import lm_eval.tasks  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
import vllm  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optim_graft import ARMS, GraftOptimizer, split_params  # noqa: E402

PINS = {"torch": "2.14.0", "transformers": "5.27.1", "vllm": "0.36.0", "lm_eval": "0.4.13", "datasets": "5.2.0"}
MODEL, MODEL_REV = "Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"
SHA_TRAIN = "db17be9148342ed4969ea9f94700f19a2ece2be39192958e4d648fc5a6c7106f"
GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
MMQA_REV = "aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18"
EXPECTED = {"arc_challenge": 1172, "arc_easy": 2376, "hellaswag": 10042, "openbookqa": 500, "piqa": 1838}
report = {}
train_path, mmqa_json = sys.argv[1:3]

# 1. environment, real model code and cache class
vers = {"torch": torch.__version__.split("+")[0], "transformers": transformers.__version__, "vllm": vllm.__version__,
        "lm_eval": lm_eval.__version__, "datasets": datasets.__version__}
assert vers == PINS, (vers, PINS)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float32, attn_implementation="sdpa")
cache = DynamicCache(config=model.config)
for name, t in list(model.named_parameters()) + list(model.named_buffers()):
    assert t.device.type != "meta", name
    assert torch.isfinite(t).all(), name
    if "inv_freq" in name:
        assert t.dtype == torch.float32, (name, t.dtype)
m_full, a_full, nm, na = split_params(model)
report["step1"] = {"versions": vers, "cache": type(cache).__name__, "n_params": sum(p.numel() for p in model.parameters()),
                   "matrix_tensors": len(m_full), "aux_tensors": len(a_full), "aux_names": na[:8] + ["..."] + na[-3:]}
assert len(m_full) == 28 * 7, len(m_full)
del model

# 2. counts and shapes on the whole registered data (parsed rows, not wc -l)
rows, h = [], hashlib.sha256()
for line in open(train_path):
    rows.append(json.loads(line))
    h.update(line.rstrip("\n").encode())
assert len(rows) == 100_000 and h.hexdigest() == SHA_TRAIN, (len(rows), h.hexdigest())
hf = datasets.load_dataset("json", data_files=mmqa_json, split="train").shuffle(seed=42)
hf_x = [f'Q: {r["query"]}\nA: ' for r in hf.select(range(6000)) if "GSM" in r["type"]][:2004]
it = iter(hf_x)
mismatch = sum(1 for r in rows[:2000] if not any(r["x"] == x for x in it))  # ours must be an ordered subsequence (4 rows dropped by length)
assert mismatch == 0, mismatch
tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
lens, loss_tok = [], 0
for r in rows:
    p = tok(r["x"], add_special_tokens=False)["input_ids"]
    y = tok(r["y"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    assert len(p) + len(y) <= 1024 and len(y) >= 2
    lens.append(len(p) + len(y))
    loss_tok += len(y)
gsm = datasets.load_dataset("openai/gsm8k", "main", split="test", revision=GSM_REV)
assert len(gsm) == 1319 and all("####" in r["answer"] for r in gsm)
tm = lm_eval.tasks.TaskManager()
counts = {}
for t, task in lm_eval.tasks.get_task_dict(list(EXPECTED), tm).items():
    counts[t] = len(list(task.eval_docs))
assert counts == EXPECTED, counts
report["step2"] = {"train_rows": len(rows), "sha256": h.hexdigest(), "hf_shuffle_mismatch_first2000": mismatch,
                   "max_len": max(lens), "loss_tokens": loss_tok, "steps": len(rows) // 32, "gsm8k_test": len(gsm), "lm_eval_docs": counts}

# 3. one optimizer step per arm on a shrunken same-structure model
cfg = Qwen2Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, tie_word_embeddings=True, max_position_embeddings=2048)
batch = rows[:8]
ids = [tok(r["x"] + r["y"], add_special_tokens=False)["input_ids"][:256] for r in batch]
L = max(map(len, ids))
inp = torch.tensor([x + [tok.eos_token_id] * (L - len(x)) for x in ids])
att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids])
lab = inp.masked_fill(att == 0, -100)
aux_updates = {}
report["step3"] = {}
for arm in ARMS:
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(cfg).float()
    start = {n: p.detach().clone() for n, p in m.named_parameters()}
    mat, aux, _, aux_names = split_params(m)
    opt = GraftOptimizer(mat, aux, arm, 1e-3, 1e-3, (0.9, 0.999), 1e-8, 0.95)
    m(input_ids=inp, attention_mask=att, labels=lab).loss.backward()
    opt.step()
    frac = {n: (p.detach() - start[n]).ne(0).float().mean().item() for n, p in m.named_parameters()}
    assert min(frac.values()) > 0.5, (arm, {k: v for k, v in frac.items() if v <= 0.5})
    aux_updates[arm] = torch.cat([(dict(m.named_parameters())[n].detach() - start[n]).flatten() for n in aux_names])
    st = opt.last_stats
    if arm in ("graft_c", "graft_d"):
        assert st["graft_norm_relerr_max"] < 1e-4 and st["graft_cos_min"] > 0.9999, st
    report["step3"][arm] = {"min_frac_changed": min(frac.values()), "graft_relerr": st["graft_norm_relerr_max"], "graft_cos": st["graft_cos_min"]}
for arm in ARMS[1:]:
    assert torch.equal(aux_updates[arm], aux_updates["adamw"]), arm
report["step3"]["aux_identical_across_arms"] = True
print(json.dumps(report, indent=1))
json.dump(report, open(os.path.join(os.path.dirname(train_path), "precheck_report.json"), "w"), indent=1)
