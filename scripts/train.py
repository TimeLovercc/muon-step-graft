"""Full-parameter fine-tuning of a frozen AdamW-pretrained base (bases.py) on Can Muon's MetaMathQA 100k subset, one arm / lr / seed per call.

fp32 master weights, bf16 autocast, no gradient checkpointing, global batch 32 (8 micro-batches of 4), 1 epoch = 3125 steps,
warmup 3% then cosine to 0 (Can Muon App. E.2). Aux params (embedding / LM head, norms, biases): AdamW at the frozen --aux_lr,
betas (0.9, 0.999), eps 1e-8, wd 0, identical in all arms of a comparison. Matrix weight decay --matrix_wd is required (decoupled,
optim_graft.py): 0 in Stage 1, 0.1 in Stage 2's wd cells. Within each optimizer step the 32 examples are sorted by length before splitting into
micro-batches (same examples per step, less padding); the loss is the token mean over the whole global batch.

python -I train.py --base qwen2.5-1.5b --arm adamw --lr 2e-5 --aux_lr 1e-5 --matrix_wd 0 --seed 0 --data <train.jsonl> --out <run_dir> [--max_steps 20 --smoke]
"""
import time

T0 = time.time()
import argparse  # noqa: E402
import hashlib
import json
import math
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bases import BASES  # noqa: E402
from optim_graft import ALL_ARMS, STATIC_ARMS, GraftOptimizer, calib_window, split_params  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GLOBAL_BATCH = 32
MICRO = 4
MAX_LEN = 1024
BETAS = (0.9, 0.999)
EPS = 1e-8
MOMENTUM = 0.95
WARMUP_RATIO = 0.03
LOG_EVERY = 50
PER_MATRIX_EVERY = 250
ACT_CKPT_BASES = ("smollm3-3b",)

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, choices=list(BASES))
ap.add_argument("--arm", required=True, choices=ALL_ARMS)
ap.add_argument("--lr", required=True, type=float)
ap.add_argument("--aux_lr", required=True, type=float)
ap.add_argument("--matrix_wd", required=True, type=float)
ap.add_argument("--seed", required=True, type=int)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max_steps", type=int, required=False)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)
MODEL, MODEL_REV = BASES[args.base]
CODE_SHA = hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("train.py", "optim_graft.py", "bases.py"))).hexdigest()

tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float32, attn_implementation="sdpa").cuda()
model.config.use_cache = False
model.train()
if args.base in ACT_CKPT_BASES:
    model.activation_checkpointing_enable({"use_reentrant": False})
assert model.is_activation_checkpointing == (args.base in ACT_CKPT_BASES), (args.base, model.is_activation_checkpointing)
for name, t in list(model.named_parameters()) + list(model.named_buffers()):
    assert t.device.type == "cuda", (name, t.device)
    assert torch.isfinite(t).all(), name
    if "inv_freq" in name:
        assert t.dtype == torch.float32, (name, t.dtype)

DATA_SHA = hashlib.sha256(open(args.data, "rb").read()).hexdigest()
rows = [json.loads(line) for line in open(args.data)]
assert len(rows) == 100_000, len(rows)
eos = tok.eos_token_id
examples = []
for r in rows:
    p = tok(r["x"], add_special_tokens=False)["input_ids"]
    y = tok(r["y"], add_special_tokens=False)["input_ids"] + [eos]
    ids = (p + y)[:MAX_LEN]
    labels = ([-100] * len(p) + y)[:MAX_LEN]
    assert any(l != -100 for l in labels)
    examples.append((ids, labels))

g = torch.Generator().manual_seed(args.seed)
order = torch.randperm(len(examples), generator=g).tolist()
if args.smoke:  # second smoke step = the 32 longest examples, so peak memory is measured with optimizer states allocated
    longest = sorted(range(len(examples)), key=lambda i: -len(examples[i][0]))[:GLOBAL_BATCH]
    rest = [i for i in order if i not in set(longest)]
    order = rest[:GLOBAL_BATCH] + longest + rest[GLOBAL_BATCH:]
steps_per_epoch = len(order) // GLOBAL_BATCH
total_steps = steps_per_epoch if args.max_steps is None else args.max_steps
schedule_steps = steps_per_epoch  # the smoke uses the real schedule's first steps
warmup = math.ceil(WARMUP_RATIO * schedule_steps)


def lr_mult(step):  # step is 1-based
    if step <= warmup:
        return step / warmup
    prog = (step - warmup) / (schedule_steps - warmup)
    return 0.5 * (1 + math.cos(math.pi * prog))


matrix, aux, names_m, names_a = split_params(model)
opt = GraftOptimizer(matrix, aux, args.arm, args.lr, args.aux_lr, BETAS, EPS, MOMENTUM, args.matrix_wd)
pid_to_name = {id(p): n for n, p in model.named_parameters()}
start_snapshot = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters()} if args.smoke else None

log = open(os.path.join(args.out, "train_log.jsonl"), "w")
t0 = time.time()
loss_tokens_total = 0
seq_tokens_total = 0
torch.cuda.reset_peak_memory_stats()
for step in range(1, total_steps + 1):
    batch = [examples[i] for i in order[(step - 1) * GLOBAL_BATCH: step * GLOBAL_BATCH]]
    batch.sort(key=lambda e: len(e[0]))
    n_loss = sum(sum(1 for l in lab[1:] if l != -100) for _, lab in batch)  # shifted targets
    for grp in opt.param_groups:
        grp["lr"] = (args.lr if grp["kind"] == "matrix" else args.aux_lr) * lr_mult(step)
    step_loss = 0.0
    for mb_start in range(0, GLOBAL_BATCH, MICRO):
        mb = batch[mb_start: mb_start + MICRO]
        L = max(len(e[0]) for e in mb)
        ids = torch.full((len(mb), L), eos, dtype=torch.long)
        lab = torch.full((len(mb), L), -100, dtype=torch.long)
        att = torch.zeros((len(mb), L), dtype=torch.long)
        for i, (a, b) in enumerate(mb):
            ids[i, : len(a)] = torch.tensor(a)
            lab[i, : len(b)] = torch.tensor(b)
            att[i, : len(a)] = 1
        ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=att).logits
        loss_sum = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
        (loss_sum / n_loss).backward()
        step_loss += float(loss_sum)
        seq_tokens_total += int(att.sum())
    loss_tokens_total += n_loss
    grad_norm = float(torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None]))
    if not (math.isfinite(step_loss) and math.isfinite(grad_norm)):  # registered: a diverged run is never selected and scores nothing
        json.dump({"code_sha": CODE_SHA, "data_sha": DATA_SHA, "arm": args.arm, "lr": args.lr, "aux_lr": args.aux_lr, "matrix_wd": args.matrix_wd, "seed": args.seed, "diverged_at_step": step,
                   "loss_sum": step_loss, "grad_norm": grad_norm}, open(os.path.join(args.out, "diverged.json"), "w"))
        sys.exit(5)
    opt.record_per_matrix = step % PER_MATRIX_EVERY == 0 or step == 1
    opt.step()
    opt.zero_grad(set_to_none=True)
    st = opt.last_stats
    if step % LOG_EVERY == 0 or step <= 5 or step == total_steps:
        rec = {"step": step, "loss": step_loss / n_loss, "lr_matrix": opt.param_groups[0]["lr"], "lr_aux": opt.param_groups[1]["lr"],
               "matrix_rel_step": math.sqrt(st["matrix_update_sq"] / st["matrix_param_sq"]),
               "graft_norm_relerr_max": st["graft_norm_relerr_max"], "graft_cos_min": st["graft_cos_min"],
               "loss_tokens": loss_tokens_total, "seq_tokens": seq_tokens_total, "elapsed_s": time.time() - t0,
               "max_mem_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
        if "per_matrix" in st:
            rec["per_matrix"] = {pid_to_name[k]: v for k, v in st["per_matrix"].items()}
        if "graft_global_scale" in st:
            rec["graft_global_scale"] = st["graft_global_scale"]
        log.write(json.dumps(rec) + "\n")
        log.flush()
    if "static_mult" in st:  # arms S, S2: the frozen per-matrix multipliers, written once at the last calibration step
        assert step == calib_window(args.arm)[1], (args.arm, step)
        json.dump(dict(zip(names_m, st["static_mult"])), open(os.path.join(args.out, "static_mult.json"), "w"), indent=1)

summary = {"base": args.base, "model": MODEL, "model_rev": MODEL_REV, "code_sha": CODE_SHA, "data_sha": DATA_SHA, "arm": args.arm, "lr": args.lr,
           "aux_lr": args.aux_lr, "matrix_wd": args.matrix_wd, "seed": args.seed, "steps": total_steps, "loss_tokens": loss_tokens_total,
           "seq_tokens": seq_tokens_total, "wall_s": time.time() - t0, "max_mem_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
           "n_matrix_params": len(matrix), "n_aux_params": len(aux), "aux_names_sample": names_a[:6],
           "act_ckpt": model.is_activation_checkpointing}

if args.smoke:
    moved = {}
    for n, p in model.named_parameters():
        d = (p.detach().cpu() - start_snapshot[n]).ne(0).float().mean().item()
        moved[n] = d
    summary["min_frac_elements_changed"] = min(moved.values())
    summary["params_not_moved"] = [n for n, v in moved.items() if v == 0.0]
    last = [json.loads(line) for line in open(os.path.join(args.out, "train_log.jsonl"))][-1]
    mech_ok = True
    if args.arm in ("graft_c", "graft_d", "graft_e", "graft_c_ema", "graft_d_nest", "muon_wnorm"):  # graft_e: relerr of the
        mech_ok = last["graft_norm_relerr_max"] < 1e-3 and last["graft_cos_min"] > 0.999  # aggregate norm; its cos is 1 by construction
    if args.arm in STATIC_ARMS:  # the smoke runs past the calibration window: multipliers frozen, AdamW moments freed
        mech_ok = os.path.exists(os.path.join(args.out, "static_mult.json")) and "exp_avg" not in opt.state[matrix[0]]
    summary["mechanism_ok"] = mech_ok
    card_total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
    summary["card_total_mib"] = card_total_mib
    summary["smoke_pass"] = mech_ok and not summary["params_not_moved"] and summary["max_mem_reserved_mib"] < 0.97 * card_total_mib
    json.dump(summary, open(os.path.join(args.out, "smoke_report.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    sys.exit(0 if summary["smoke_pass"] else 3)

model.to(torch.bfloat16).save_pretrained(os.path.join(args.out, "model"))
tok.save_pretrained(os.path.join(args.out, "model"))
summary["process_s"] = time.time() - T0  # model load + data prep + training + bf16 save
json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"), indent=1)
print(json.dumps(summary))
