"""End-to-end synthetic outputs dir -> phase2-rev `readout.py full` for registered scenarios (no GPU, no model)."""
import json, math, os, shutil, subprocess, sys
import numpy as np
SCR = "/home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts"
sys.path.insert(0, SCR)
import readout as R
man = json.load(open(os.path.join(SCR, "..", "prereg", "frozen_manifest.json")))
CS_N = {"arc_challenge": 1172, "arc_easy": 2376, "hellaswag": 10042, "openbookqa": 500, "piqa": 1838}
BASE_CS = {"arc_challenge": 0.40, "arc_easy": 0.70, "hellaswag": 0.62, "openbookqa": 0.38, "piqa": 0.75}
rng0 = np.random.default_rng(0)
D_GSM = rng0.normal(0, 1.2, R.N_GSM)
D_CS = {t: rng0.normal(0, 1.0, n) for t, n in CS_N.items()}
SEED_EFF = rng0.normal(0, 0.03, 8)        # logit-scale per-seed effect shared by arms
logit = lambda p: math.log(p / (1 - p))
sig = lambda x: 1 / (1 + np.exp(-x))


def write_run(d, acc, forget, seed, rng):
    os.makedirs(f"{d}/gsm8k", exist_ok=True); os.makedirs(f"{d}/cs", exist_ok=True)
    json.dump({"code_sha": man["code_sha"], "data_sha": man["data_sha"]}, open(f"{d}/train_summary.json", "w"))
    p = sig(logit(acc) + 1.25 * SEED_EFF[seed] + rng.normal(0, 0.02) - D_GSM)
    with open(f"{d}/gsm8k/gsm8k_records.jsonl", "w") as f:
        idx = 0
        for k in range(8):
            for c in range(R.N_GSM):
                ok = bool(rng.random() < p[c])
                f.write(json.dumps({"idx": idx, "cluster": c, "source": "gsm8k" if k == 0 else f"pert{k}", "correct_strict": ok,
                                    "correct_flex": ok or bool(rng.random() < 0.02), "parsed_strict": bool(rng.random() < 0.99)}) + "\n")
                idx += 1
    json.dump({"script_sha": man["file_sha"]["eval_gsm8k.py"]}, open(f"{d}/gsm8k/gsm8k_summary.json", "w"))
    write_cs(f"{d}/cs", {t: a - forget / 100 for t, a in BASE_CS.items()}, rng)


def write_cs(d, accs, rng):
    os.makedirs(d, exist_ok=True)
    with open(f"{d}/commonsense_records.jsonl", "w") as f:
        for t, n in CS_N.items():
            pr = sig(logit(accs[t]) - D_CS[t])
            for i in range(n):
                f.write(json.dumps({"task": t, "doc_id": i, "acc_norm": float(rng.random() < pr[i])}) + "\n")
    json.dump({"script_sha": man["file_sha"]["eval_commonsense.py"]}, open(f"{d}/commonsense_summary.json", "w"))


def curve(peak, best_lr, lr):
    return peak - 0.02 * math.log2(lr / best_lr) ** 2


def build(out, arms, tuned=None, n=5):
    """arms: arm -> (peak acc, best lr, forgetting points); tuned: {'A_tuned': (lr, aux, acc), 'B_tuned': ...} or None."""
    shutil.rmtree(out, ignore_errors=True)
    rng = np.random.default_rng(1)
    write_cs(f"{out}/base/cs", BASE_CS, rng)
    for arm in ("adamw", "muon"):
        pk, bl, fg = arms[arm]
        for lr in R.GATE_GRID[arm]:
            write_run(R.run_dir(out, arm, lr, R.AUX_MAIN, 0), curve(pk, bl, lr), fg, 0, rng)
    cells = {"A_eq": ["adamw", R.best_lr(out, "adamw")[0], R.AUX_MAIN], "B_eq": ["muon", R.best_lr(out, "muon")[0], R.AUX_MAIN]}
    cells["A_tuned"], cells["B_tuned"] = (cells["A_eq"], cells["B_eq"]) if tuned is None else \
        (["adamw", tuned["A_tuned"][0], tuned["A_tuned"][1]], ["muon", tuned["B_tuned"][0], tuned["B_tuned"][1]])
    json.dump({"pass": True, "seeds": [0, 1, 2], "n_test": len(R.TEST), "cells": cells,
               "equal_aux": {"v_seed": 0.4, "v_clu": 0.3, "gap_A_minus_B_points": 6.0}}, open(f"{out}/gate.json", "w"))
    for arm in R.SCALE_ARM:
        pk, bl, fg = arms[arm]
        while True:
            todo = [lr for lr in R.grid(out, arm) if not R.evaluated(R.run_dir(out, arm, lr, R.AUX_MAIN, 0))]
            if not todo:
                break
            for lr in todo:
                write_run(R.run_dir(out, arm, lr, R.AUX_MAIN, 0), curve(pk, bl, lr), fg, 0, rng)
    for arm in R.FULL_ARMS:
        pk, bl, fg = arms[arm]
        lr, _, edge = R.best_lr(out, arm)
        if edge and arm in R.SCALE_ARM:
            continue
        for s in range(1, n):
            write_run(R.run_dir(out, arm, lr, R.AUX_MAIN, s), curve(pk, bl, lr), fg, s, rng)
    if tuned is not None:
        for k, arm in (("A_tuned", "adamw"), ("B_tuned", "muon")):
            lr, aux, acc = tuned[k]
            for s in range(n):
                write_run(R.run_dir(out, arm, lr, aux, s), acc, arms[arm][2], s, rng)
        c_lr = R.best_lr(out, "graft_c")[0]
        for s in range(n):
            write_run(R.run_dir(out, "graft_c", c_lr, tuned["B_tuned"][1], s), tuned["C_at_B_tuned_aux"], arms["graft_c"][2], s, rng)


def run(name, out, **kw):
    build(out, **kw)
    complete = {a: not R.best_lr(out, a)[2] for a in R.SCALE_ARM}
    r = subprocess.run([sys.executable, "-I", f"{SCR}/readout.py", out, "full", "--seeds", "0,1,2,3,4"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.load(open(f"{out}/readout_seeds5.json"))
    print(f"== {name}: graft search complete {complete}")
    print(json.dumps({k: res[k] for k in ("verdict_before_checks", "verdict", "tuned_aux_check", "allocation_subverdict",
                                          "forgetting_readable", "forgetting_verdict", "void")}))
    print(json.dumps({k: [round(res["point"][k], 3), res["ci95"].get(k)] for k in res["point"]}))
    print("selected lrs:", {k: v[1] for k, v in res["cells"].items()}, flush=True)


ROOT = sys.argv[1]
H1 = {"adamw": (0.58, 2e-5, 1.0), "muon": (0.52, 5e-5, 3.0), "graft_c": (0.575, 2e-5, 1.2), "graft_d": (0.525, 5e-5, 2.8),
      "graft_e": (0.545, 4e-5, 2.0), "graft_s": (0.565, 2e-5, 1.5)}
H0 = dict(H1, graft_c=(0.522, 4e-5, 2.9), graft_d=(0.578, 5e-5, 1.1), graft_e=(0.52, 4e-5, 3.0), graft_s=(0.52, 4e-5, 3.0))
run("H1 true (C ~ A, D ~ B, E halfway)", f"{ROOT}/h1", arms=H1)
run("H0 true (C ~ B, D ~ A)", f"{ROOT}/h0", arms=H0)
run("H1 true but B at its tuned aux beats C (tuned gap passes the gate)", f"{ROOT}/h1_tuned_fail", arms=H1,
    tuned={"A_tuned": (2e-5, 3e-5, 0.615), "B_tuned": (5e-5, 3e-5, 0.585), "C_at_B_tuned_aux": 0.58})
run("H1 true and C at B_tuned's aux beats B_tuned", f"{ROOT}/h1_tuned_ok", arms=H1,
    tuned={"A_tuned": (2e-5, 3e-5, 0.615), "B_tuned": (5e-5, 3e-5, 0.555), "C_at_B_tuned_aux": 0.605})
run("H1 true, S optimum beyond the grid (S void only)", f"{ROOT}/h1_s_edge", arms=dict(H1, graft_s=(0.565, 3.2e-4, 1.5)))
run("H1 true, E optimum beyond the grid (allocation unavailable)", f"{ROOT}/h1_e_edge", arms=dict(H1, graft_e=(0.545, 3.2e-4, 2.0)))
build(f"{ROOT}/c_edge", arms=dict(H1, graft_c=(0.575, 3.2e-4, 1.2)))
print("== C optimum beyond the grid: phase 2 early stop fires:", R.best_lr(f"{ROOT}/c_edge", "graft_c")[2],
      "grid", R.grid(f"{ROOT}/c_edge", "graft_c"))


def build_negative(out, gap_eq, gap_tuned, forget_tuned, identical=False, cause="TUNED_AUX_ONLY_FAIL"):
    shutil.rmtree(out, ignore_errors=True)
    rng = np.random.default_rng(3)
    write_cs(f"{out}/base/cs", BASE_CS, rng)
    cells = {"A_eq": ["adamw", 2e-5, 1e-5], "B_eq": ["muon", 5e-5, 1e-5], "A_tuned": ["adamw", 2e-5, 1e-5],
             "B_tuned": ["muon", 5e-5, 1e-5 if identical else 1e-4]}
    acc = {"A_eq": 0.58, "B_eq": 0.58 - gap_eq, "A_tuned": 0.58, "B_tuned": 0.58 - gap_tuned}
    fg = {"A_eq": 1.0, "B_eq": 3.0, "A_tuned": 1.0, "B_tuned": 1.0 + forget_tuned}
    for k, (arm, lr, aux) in cells.items():
        for s in range(3):
            d = R.run_dir(out, arm, lr, aux, s)
            if not os.path.exists(d):
                write_run(d, acc[k], fg[k], s, rng)
    json.dump({"pass": False, "cause": cause, "extension_needed": False, "seeds": [0, 1, 2], "cells": cells}, open(f"{out}/gate.json", "w"))
    r = subprocess.run([sys.executable, "-I", f"{SCR}/readout.py", out, "negative", "--seeds", "0,1,2"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.load(open(f"{out}/gate_negative_report.json"))
    print(f"== negative branch ({cause}, identical cells {identical}), gap_eq {gap_eq}, gap_tuned {gap_tuned}, forgetting gap at tuned {forget_tuned}:")
    print(json.dumps({k: res[k] for k in ("gap_equal_aux", "gap_tuned_aux", "gap_reduction_equal_minus_tuned", "forget_gap_tuned_aux",
                                          "forgetting_led_followup_allowed")}, default=str), flush=True)


build_negative(f"{ROOT}/neg_forget", 0.06, 0.0, 12.0)
build_negative(f"{ROOT}/neg_plain", 0.06, 0.0, 0.0)
build_negative(f"{ROOT}/neg_identical", 0.0, 0.0, 0.0, identical=True, cause="NO_GAP")
json.dump({"t_job_card_h": 0.95}, open(f"{ROOT}/h1_tuned_ok/stageA_gate.json", "w"))
r = subprocess.run([sys.executable, "-I", f"{SCR}/readout.py", f"{ROOT}/h1_tuned_ok", "phase2_size"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
print("== phase2_size on the tuned-hold scenario:", json.dumps(json.load(open(f"{ROOT}/h1_tuned_ok/phase2_size.json"))))
# C with no DEV-best (every run of its grid and its downward extension diverged) and distinct tuned cells: inconclusive, no crash
d0 = f"{ROOT}/c_diverged"
shutil.rmtree(d0, ignore_errors=True)
shutil.copytree(f"{ROOT}/h1_tuned_ok", d0)
for lr in R.grid(d0, "graft_c"):
    shutil.rmtree(R.run_dir(d0, "graft_c", lr, R.AUX_MAIN, 0))
while True:
    todo = [lr for lr in R.grid(d0, "graft_c") if not R.evaluated(R.run_dir(d0, "graft_c", lr, R.AUX_MAIN, 0))]
    if not todo:
        break
    for lr in todo:
        dd = R.run_dir(d0, "graft_c", lr, R.AUX_MAIN, 0)
        os.makedirs(dd)
        json.dump({"code_sha": man["code_sha"], "data_sha": man["data_sha"]}, open(f"{dd}/diverged.json", "w"))
r = subprocess.run([sys.executable, "-I", f"{SCR}/readout.py", d0, "full", "--seeds", "0,1,2,3,4"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
res = json.load(open(f"{d0}/readout_seeds5.json"))
print("== C grid all diverged, tuned cells distinct:", json.dumps({k: res[k] for k in ("verdict", "reason", "void")}), "grid", R.grid(d0, "graft_c"))
