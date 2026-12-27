"""Registered readout for card 3b2053b1 (frozen 2026-12-27 before any GPU number exists).

Per arm: best lr = argmax seed-0 GSM8K strict accuracy over its 5-level grid (ties -> lower lr); 3 seeds (0, 1, 2) at the best lr.
GSM8K reading = mean strict accuracy over the 3 seeds (points). Forgetting = base avg acc_norm - arm avg acc_norm (5 tasks, points).
f = (C - B) / (A - B) on GSM8K accuracy and on forgetting (written (F_B - F_C) / (F_B - F_A), defined only when Muon
forgets more than AdamW, F_B - F_A > 0); r_D = (A - D) / (A - B) on GSM8K ("D 的落后 / B 的落后").
Gap gate (registered): A - B >= 2.0 points and >= 2 x max(seed std of A, seed std of B); otherwise the registration moves to
Llama 2-7B (a separate READY). Bootstrap: 10,000 resamples of test items (paired across arms, seeds and base) and of seeds
within each arm; percentile 95% CI; a reading whose denominator is <= 0 in more than 2.5% of resamples has no CI and can
meet neither band.
Rule: supported if f_gsm >= 0.7 and f_forget >= 0.7 and both CI lower bounds > 0.4 and r_D >= 0.5; refuted if f_gsm <= 0.3
and f_forget <= 0.3 and both CI upper bounds < 0.6; else inconclusive (report the shares).

python -I readout.py <outputs_dir> [--gate-only]
"""
import json
import os
import sys

import numpy as np

GRID = {"adamw": [5e-6, 1e-5, 2e-5, 4e-5, 8e-5], "graft_c": [5e-6, 1e-5, 2e-5, 4e-5, 8e-5],
        "muon": [1.25e-5, 2.5e-5, 5e-5, 1e-4, 2e-4], "graft_d": [1.25e-5, 2.5e-5, 5e-5, 1e-4, 2e-4]}
SEEDS = [0, 1, 2]
TASKS = ["arc_challenge", "arc_easy", "hellaswag", "openbookqa", "piqa"]
N_BOOT = 10_000


def run_dir(out, arm, lr, seed):
    return os.path.join(out, "runs", f"{arm}_lr{lr:g}_s{seed}")


def gsm(path, key="correct_strict"):
    return np.array([json.loads(l)[key] for l in open(os.path.join(path, "gsm8k", "gsm8k_records.jsonl"))], dtype=float)


def cs(path):
    per = {t: {} for t in TASKS}
    for l in open(os.path.join(path, "cs", "commonsense_records.jsonl")):
        r = json.loads(l)
        per[r["task"]][r["doc_id"]] = r["acc_norm"]
    return {t: np.array([per[t][k] for k in sorted(per[t])]) for t in TASKS}


def best_lr(out, arm):
    accs = [float(gsm(run_dir(out, arm, lr, 0)).mean()) for lr in GRID[arm]]
    i = int(np.argmax(accs))  # argmax returns the first (lower lr) on ties
    return GRID[arm][i], accs, i in (0, len(accs) - 1)


def ratio(num, den):
    return num / den if den > 0 else float("nan")


def ci(samples):
    s = np.asarray(samples)
    if np.isnan(s).mean() > 0.025:
        return None
    s = s[~np.isnan(s)]
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def main():
    out = sys.argv[1]
    gate_only = "--gate-only" in sys.argv
    arms = ["adamw", "muon"] if gate_only else ["adamw", "muon", "graft_c", "graft_d"]
    res = {"arms": {}}
    G, Gf, CS, edge = {}, {}, {}, {}
    for arm in arms:
        lr, accs, at_edge = best_lr(out, arm)
        G[arm] = np.stack([gsm(run_dir(out, arm, lr, s)) for s in SEEDS])  # seeds x items
        Gf[arm] = np.stack([gsm(run_dir(out, arm, lr, s), "correct_flex") for s in SEEDS])
        edge[arm] = at_edge
        parse = [float(gsm(run_dir(out, arm, lr, s), "parsed_strict").mean()) for s in SEEDS]
        res["arms"][arm] = {"best_lr": lr, "sweep_seed0_acc": accs, "best_at_grid_edge": at_edge,
                            "gsm_seed_acc": (100 * G[arm].mean(1)).tolist(), "gsm_mean": float(100 * G[arm].mean()),
                            "gsm_seed_std": float(100 * G[arm].mean(1).std(ddof=1)), "parse_rate_strict": parse}
        if not gate_only:
            CS[arm] = [cs(run_dir(out, arm, lr, s)) for s in SEEDS]
    lag = res["arms"]["adamw"]["gsm_mean"] - res["arms"]["muon"]["gsm_mean"]
    thr = 2 * max(res["arms"]["adamw"]["gsm_seed_std"], res["arms"]["muon"]["gsm_seed_std"])
    res["gap_gate"] = {"lag_A_minus_B": lag, "two_x_seed_std": thr, "pass": bool(lag >= 2.0 and lag >= thr)}
    if gate_only or not res["gap_gate"]["pass"]:
        json.dump(res, open(os.path.join(out, "gap_gate.json" if gate_only else "readout.json"), "w"), indent=1)
        print(json.dumps(res["gap_gate"]))
        return
    base_cs = cs(os.path.join(out, "base"))
    base_avg = 100 * np.mean([base_cs[t].mean() for t in TASKS])

    def forget(arm, idx=None, seeds=SEEDS):
        accs = []
        for t in TASKS:
            sel = idx[t] if idx is not None else slice(None)
            accs.append(np.mean([CS[arm][s][t][sel].mean() for s in seeds]))
        b = np.mean([base_cs[t][idx[t]].mean() if idx is not None else base_cs[t].mean() for t in TASKS])
        return 100 * (b - np.mean(accs))

    A, B, C, D = (res["arms"][a]["gsm_mean"] for a in ["adamw", "muon", "graft_c", "graft_d"])
    FA, FB, FC, FD = (forget(a) for a in ["adamw", "muon", "graft_c", "graft_d"])
    point = {"f_gsm": ratio(C - B, A - B), "f_forget": ratio(FB - FC, FB - FA), "r_D_gsm": ratio(A - D, A - B),
             "r_D_forget_supplementary": ratio(FD - FA, FB - FA), "base_avg_acc_norm": base_avg,
             "forgetting": {"adamw": FA, "muon": FB, "graft_c": FC, "graft_d": FD}}
    rng = np.random.default_rng(12345)
    n_items = G["adamw"].shape[1]
    boots = {"f_gsm": [], "f_forget": [], "r_D_gsm": []}
    for _ in range(N_BOOT):
        ig = rng.integers(0, n_items, n_items)
        it = {t: rng.integers(0, len(base_cs[t]), len(base_cs[t])) for t in TASKS}
        sp = {a: rng.integers(0, 3, 3) for a in G}
        g = {a: 100 * G[a][sp[a]][:, ig].mean() for a in G}
        fo = {a: forget(a, it, list(sp[a])) for a in G}
        boots["f_gsm"].append(ratio(g["graft_c"] - g["muon"], g["adamw"] - g["muon"]))
        boots["f_forget"].append(ratio(fo["muon"] - fo["graft_c"], fo["muon"] - fo["adamw"]))
        boots["r_D_gsm"].append(ratio(g["adamw"] - g["graft_d"], g["adamw"] - g["muon"]))
    cis = {k: ci(v) for k, v in boots.items()}
    fg, ff, rd = point["f_gsm"], point["f_forget"], point["r_D_gsm"]
    cg, cf = cis["f_gsm"], cis["f_forget"]
    supported = (cg is not None and cf is not None and fg >= 0.7 and ff >= 0.7 and cg[0] > 0.4 and cf[0] > 0.4 and rd >= 0.5)
    refuted = (cg is not None and cf is not None and fg <= 0.3 and ff <= 0.3 and cg[1] < 0.6 and cf[1] < 0.6)
    verdict = "supported" if supported else "refuted" if refuted else "inconclusive"
    # checks (any failure turns a supported/refuted verdict into inconclusive)
    Af, Bf, Cf = (100 * Gf[a].mean() for a in ["adamw", "muon", "graft_c"])
    s12 = {a: 100 * G[a][1:].mean() for a in G}
    checks = {"no_best_lr_at_grid_edge": not any(edge.values()),
              "parse_rate_strict_ge_0.95": all(min(res["arms"][a]["parse_rate_strict"]) >= 0.95 for a in G),
              "f_gsm_flex": ratio(Cf - Bf, Af - Bf),
              "f_gsm_seeds12_only": ratio(s12["graft_c"] - s12["muon"], s12["adamw"] - s12["muon"])}
    band = lambda f: "hi" if f >= 0.7 else "lo" if f <= 0.3 else "mid"
    checks["flex_same_band"] = band(checks["f_gsm_flex"]) == band(fg)
    checks["seeds12_same_band"] = band(checks["f_gsm_seeds12_only"]) == band(fg)
    ok = checks["no_best_lr_at_grid_edge"] and checks["parse_rate_strict_ge_0.95"] and checks["flex_same_band"] and checks["seeds12_same_band"]
    res.update({"point": point, "ci95": cis, "registered_verdict_before_checks": verdict, "checks": checks,
                "verdict": verdict if ok else "inconclusive"})
    json.dump(res, open(os.path.join(out, "readout.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["point", "ci95", "verdict", "checks"]}, indent=1))


if __name__ == "__main__":
    main()
