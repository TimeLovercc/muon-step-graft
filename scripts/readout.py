"""Registered Stage 1 readout for muon-step-graft (frozen with prereg/stage1_prereg.md before any GPU number exists).

Ruler. Each GSM8K test question (1319) and its 7 GSM-Plus perturbations form one cluster; a run's score on a cluster is its mean
strict accuracy over the cluster's 8 items. The clusters are split once by a fixed permutation (SPLIT_SEED) into DEV (400, used
only to choose learning rates on seed 0) and TEST (the other 919, used only for registered readings); bootstraps resample TEST
clusters. A diverged run is excluded from every lr choice (never selected) and scores nothing.

Run grid (seed 0 unless said otherwise; every run of every arm is evaluated on GSM8K and the five commonsense tasks):
  A = adamw, B = muon (RMS-matched Muon, Moonlight 0.2 RMS): matrix lr over the frozen 5-level GATE_GRID at AUX_MAIN, then the
  auxiliary-group lr over AUX_GRID at the arm's DEV-best matrix lr. Graft arms (C graft_c, D graft_d, E graft_e, S graft_s) at
  AUX_MAIN: 3 matrix lrs around the scale arm's DEV-best lr. Any DEV-best at a grid edge adds one level beyond that edge, once.

  gate  (Stage 1a, sv0 G2 StartCheck). Two readings, seeds 0-2, both must pass:
          equal_aux : A and B at their DEV-best matrix lr, both at AUX_MAIN               (sv0 G2: one frozen aux lr)
          tuned_aux : A and B each at its own DEV-best aux lr and the DEV-best matrix lr re-chosen at that aux lr
                      (one alternation: matrix lrs b/2, b, 2b at the chosen aux, one registered edge extension; Bagai et al.)
        gap = A - B on TEST strict accuracy (points). 95% CI = gap +- t(0.975, df) sqrt(v_seed + v_clu), with
        v_seed = var over seeds of the paired per-seed gaps / n_seeds (seed s fixes the same data order in every arm),
        v_clu = var over TEST clusters of the seed-averaged paired gap / n_clusters, df by Welch-Satterthwaite. The paired
        cluster+seed bootstrap interval is reported beside it. Status per reading: pass (gap >= MIN_GAP and CI low > 0),
        reversed (CI high < 0), no_gap (CI high < MIN_GAP), else underpowered. Gate PASS iff both readings pass and no
        DEV-best (matrix lr, aux lr, tuned matrix lr) is at a grid edge; a DEV-best still at an edge after its extension stops
        phase 1 at once (gate_doomed).
        extension_needed (registered, once): gate not passed with seeds 0-2, no edge, neither reading reversed or no_gap, and
        every reading that is not pass has a positive gap point estimate (sv0 C4) -> seeds 3, 4 at all four cells, then
        `gate --seeds 0,1,2,3,4` is final.
        cause (sv0 W3): PASS; SEARCH_INCOMPLETE (grid edge after extension, or a diverged selected run; named); TUNED_AUX_ONLY_FAIL
        (equal_aux passes, tuned_aux does not); REVERSED; NO_GAP; UNDERPOWERED_NONPOSITIVE_GAP (underpowered with gap <= 0, no
        extension); EXTENSION_PENDING; UNDERPOWERED_AFTER_EXTENSION. Only NO_GAP and REVERSED mean "no gap on this base".
        Nominal 95%: sv0's simulation at n = 3, N = 919 gives coverage 0.92-0.996 and a null pass rate per reading <= ~5%
        including the extension; it is not an exact 95% CI.
        dev_lr_stability: share of 1,000 DEV-cluster resamples that pick the same matrix lr (descriptive).
        seeds_for_full: from the equal_aux variance terms only (no graft run exists yet), the projected half-width of a ratio
        with numerator and denominator of this precision, at f = 0.8, for n = 3 and 5 seeds (SE scaled by sqrt(n_gate/n));
        Stage 1b uses the smallest n with half-width <= 0.35 (at least the gate's seed count), else 5 flagged underpowered.
  full  (Stage 1b). All arms at AUX_MAIN and DEV-best matrix lr.
          f_C = (C-B)/(A-B)  f_E = (E-B)/(A-B)  a_CE = (C-E)/(A-B)  r_D = (A-D)/(A-B)  f_S = (S-B)/(A-B)
        Intervals for ratios are bootstrap-inverted (Fieller-type): tau is in the 95% set iff 0 lies inside the 2.5-97.5
        percentiles of (num - tau * den); an interval touching the tau grid edge is unbounded (null). No draw is discarded.
        Primary verdict on GSM8K TEST:
          magnitude_supported        : f_C >= 0.7, lo(f_C) > 0.4, r_D >= 0.5, lo(r_D) > 0.2
          magnitude_refuted_geometry : f_C <= 0.3, hi(f_C) < 0.6, r_D <= 0.3, hi(r_D) < 0.6    (H0: C ~ B and D ~ A)
          otherwise inconclusive.
        Allocation sub-verdict, only when magnitude_supported:
          per_matrix_allocation : a_CE >= 0.3 and lo(a_CE) > 0
          aggregate_magnitude   : f_E >= 0.7, lo(f_E) > 0.4 and hi(a_CE) < 0.3
          otherwise mixed.  f_S (static multipliers) is reported, not part of the verdict.
        Forgetting (secondary): F = base avg acc_norm - arm avg acc_norm (ARC-c, ARC-e, HellaSwag, OBQA, PIQA). Read only when
        F_B - F_A >= MIN_FORGET_GAP with CI low > 0; same bands on f_C and r_D computed on F.
        Checks that turn a decisive verdict into inconclusive: a DEV-best lr still at a grid edge, strict parse < 0.95 on any
        selected run, or a sensitivity f_C (flexible extraction, GSM8K questions only, seeds after 0 only) below 0.4 for a
        supported verdict / above 0.6 for a refuted one.
  pareto (descriptive): seed-0 (TEST accuracy, forgetting) of every trained matrix lr of every arm at AUX_MAIN.

Every run used by a reading or by an lr choice must carry the frozen train code_sha and data_sha, and its two eval summaries the
frozen sha of their eval script (prereg/frozen_manifest.json). A diverged run at a selected cell (any seed) makes the reading
inconclusive (gate: not passed) with the run named; it is never scored.

python -I readout.py <outputs_dir> gate|full --seeds 0,1,2
python -I readout.py <outputs_dir> pareto
python -I readout.py <outputs_dir> grid <arm>          (matrix lrs the runner must train next, at AUX_MAIN)
python -I readout.py <outputs_dir> auxgrid <arm>       (aux lrs the runner must train next, at the arm's DEV-best matrix lr)
"""
import json
import os
import sys

import numpy as np
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
N_GSM = 1319
N_ITEMS = 8 * 1319  # GSM8K test + 7 GSM-Plus perturbations per question
SPLIT_SEED = 20261227
DEV_N = 400
AUX_MAIN = 1e-5
AUX_GRID = [3e-6, 1e-5, 3e-5, 1e-4]
GATE_GRID = {"adamw": [5e-6, 1e-5, 2e-5, 4e-5, 8e-5], "muon": [1.25e-5, 2.5e-5, 5e-5, 1e-4, 2e-4]}
SCALE_ARM = {"graft_c": "adamw", "graft_e": "adamw", "graft_s": "adamw", "graft_d": "muon"}
FULL_ARMS = ["adamw", "muon", "graft_c", "graft_d", "graft_e", "graft_s"]
TASKS = ["arc_challenge", "arc_easy", "hellaswag", "openbookqa", "piqa"]
MIN_GAP = 2.0
MIN_FORGET_GAP = 1.0
N_BOOT = 10_000
TAUS = np.round(np.arange(-3.0, 4.0001, 0.01), 2)

_perm = np.random.default_rng(SPLIT_SEED).permutation(N_GSM)
DEV = np.sort(_perm[:DEV_N])
TEST = np.sort(_perm[DEV_N:])


def run_dir(out, arm, lr, aux, seed):
    return os.path.join(out, "runs", f"{arm}_lr{lr:g}_aux{aux:g}_s{seed}")


def diverged(d):
    return os.path.exists(os.path.join(d, "diverged.json"))


def evaluated(d):
    return diverged(d) or os.path.exists(os.path.join(d, "cs", "commonsense_summary.json"))


def gsm(d, key="correct_strict", gsm8k_only=False):
    """Per-cluster mean of `key` over the cluster's items (its GSM8K question and the 7 GSM-Plus perturbations), shape (1319,)."""
    recs = [json.loads(line) for line in open(os.path.join(d, "gsm8k", "gsm8k_records.jsonl"))]
    assert len(recs) == N_ITEMS and [r["idx"] for r in recs] == list(range(N_ITEMS)), d
    tot, cnt = np.zeros(N_GSM), np.zeros(N_GSM)
    for r in recs:
        if gsm8k_only and r["source"] != "gsm8k":
            continue
        tot[r["cluster"]] += float(r[key])
        cnt[r["cluster"]] += 1
    assert (cnt == (1 if gsm8k_only else 8)).all(), d
    return tot / cnt


def cs(d):
    per = {t: {} for t in TASKS}
    for line in open(os.path.join(d, "cs", "commonsense_records.jsonl")):
        r = json.loads(line)
        per[r["task"]][r["doc_id"]] = r["acc_norm"]
    return {t: np.array([per[t][k] for k in sorted(per[t])]) for t in TASKS}


def frozen():
    return json.load(open(os.path.join(HERE, "..", "prereg", "frozen_manifest.json")))


def check_frozen(d):
    man = frozen()
    rec = json.load(open(os.path.join(d, "diverged.json" if diverged(d) else "train_summary.json")))
    assert rec["code_sha"] == man["code_sha"] and rec["data_sha"] == man["data_sha"], ("run not made by the frozen code/data", d)
    if not diverged(d):
        for sub, f, script in (("gsm8k", "gsm8k_summary.json", "eval_gsm8k.py"), ("cs", "commonsense_summary.json", "eval_commonsense.py")):
            got = json.load(open(os.path.join(d, sub, f)))["script_sha"]
            assert got == man["file_sha"][script], ("eval not made by the frozen script", d, script)


def dev_acc(d):
    check_frozen(d)
    return None if diverged(d) else float(gsm(d)[DEV].mean())


def pick(levels, accs):
    """DEV-best level among runs that did not diverge (first maximum = lower value on ties), and whether it is a grid edge."""
    ok = [i for i, a in enumerate(accs) if a is not None]
    assert ok, ("every run of this grid diverged", levels)
    i = max(ok, key=lambda k: (accs[k], -k))
    return levels[i], i in (0, len(levels) - 1)


def extend(levels, accs, factor):
    """One registered extension beyond the edge holding the DEV-best, else the levels unchanged."""
    best, _ = pick(levels, accs)
    if best == levels[0]:
        return [levels[0] / factor] + levels
    if best == levels[-1]:
        return levels + [levels[-1] * factor]
    return levels


def grid(out, arm):
    base = list(GATE_GRID[arm]) if arm in GATE_GRID else [best_lr(out, SCALE_ARM[arm])[0] * f for f in (0.5, 1.0, 2.0)]
    dirs = [run_dir(out, arm, lr, AUX_MAIN, 0) for lr in base]
    if not all(evaluated(d) for d in dirs):
        return base
    return extend(base, [dev_acc(d) for d in dirs], 2.0)


def best_lr(out, arm):
    g = grid(out, arm)
    accs = [dev_acc(run_dir(out, arm, lr, AUX_MAIN, 0)) for lr in g]
    lr, edge = pick(g, accs)
    return lr, accs, edge


def auxgrid(out, arm):
    lr = best_lr(out, arm)[0]
    dirs = [run_dir(out, arm, lr, aux, 0) for aux in AUX_GRID]
    if not all(evaluated(d) for d in dirs):
        return list(AUX_GRID)
    return extend(list(AUX_GRID), [dev_acc(d) for d in dirs], 10 ** 0.5)


def best_aux(out, arm):
    lr = best_lr(out, arm)[0]
    g = auxgrid(out, arm)
    accs = [dev_acc(run_dir(out, arm, lr, aux, 0)) for aux in g]
    aux, edge = pick(g, accs)
    return aux, accs, edge


def tuned_grid(out, arm):
    """Matrix lrs at the arm's DEV-best aux lr: just b when that aux is AUX_MAIN, else [b/2, b, 2b] plus one edge extension."""
    b = best_lr(out, arm)[0]
    aux = best_aux(out, arm)[0]
    if aux == AUX_MAIN:
        return [b]
    base = [b / 2, b, 2 * b]
    dirs = [run_dir(out, arm, lr, aux, 0) for lr in base]
    if not all(evaluated(d) for d in dirs):
        return base
    return extend(base, [dev_acc(d) for d in dirs], 2.0)


def best_tuned_lr(out, arm):
    aux = best_aux(out, arm)[0]
    g = tuned_grid(out, arm)
    accs = [dev_acc(run_dir(out, arm, lr, aux, 0)) for lr in g]
    lr, edge = pick(g, accs)
    return lr, accs, edge and len(g) > 1


def gate_doomed(out, after):
    """Registered early stop: a DEV-best still at a grid edge after its extension can never pass the gate."""
    checks = {"matrix": lambda a: best_lr(out, a)[2], "aux": lambda a: best_aux(out, a)[2],
              "tuned": lambda a: best_tuned_lr(out, a)[2]}
    order = ["matrix", "aux", "tuned"]
    edges = {f"{a}_{k}": bool(checks[k](a)) for k in order[:order.index(after) + 1] for a in ("adamw", "muon")}
    if any(edges.values()):
        json.dump({"pass": False, "cause": "SEARCH_INCOMPLETE", "reason": f"DEV-best at a grid edge after its extension ({after} search)",
                   "edges": edges}, open(os.path.join(out, "gate.json"), "w"), indent=1)
        return True
    return False


def diverged_cells(out, cells, seeds):
    return [run_dir(out, arm, lr, aux, s) for arm, lr, aux in cells.values() for s in seeds if diverged(run_dir(out, arm, lr, aux, s))]


def load_cell(d):
    check_frozen(d)
    return gsm(d)[TEST], gsm(d, "correct_flex")[TEST], gsm(d, "parsed_strict")[TEST].mean(), cs(d), gsm(d, gsm8k_only=True)[TEST]


def load(out, cells, seeds):
    """cells: {name: (arm, lr, aux)} -> per-cell seeds x TEST arrays and commonsense records."""
    G, Gf, G8, CS, info = {}, {}, {}, {}, {}
    for name, (arm, lr, aux) in cells.items():
        rows = [load_cell(run_dir(out, arm, lr, aux, s)) for s in seeds]
        G[name] = np.stack([r[0] for r in rows])
        Gf[name] = np.stack([r[1] for r in rows])
        G8[name] = np.stack([r[4] for r in rows])
        CS[name] = [r[3] for r in rows]
        acc = 100 * G[name].mean(1)
        info[name] = {"arm": arm, "lr": lr, "aux": aux, "test_seed_acc": acc.tolist(), "test_mean": float(acc.mean()),
                      "test_seed_std": float(acc.std(ddof=1)), "parse_rate_strict": [float(r[2]) for r in rows],
                      "test_mean_gsm8k_only": float(100 * G8[name].mean())}
    return G, Gf, G8, CS, info


def forgetting(CS, base_cs, name, it=None, sp=None):
    seeds = range(len(CS[name])) if sp is None else sp
    pick = (lambda t: slice(None)) if it is None else (lambda t: it[t])
    arm_acc = np.mean([np.mean([CS[name][s][t][pick(t)].mean() for s in seeds]) for t in TASKS])
    base_acc = np.mean([base_cs[t][pick(t)].mean() for t in TASKS])
    return 100 * (base_acc - arm_acc)


def draws(rng, base_cs, n_seeds):
    return (rng.integers(0, len(TEST), len(TEST)), {t: rng.integers(0, len(base_cs[t]), len(base_cs[t])) for t in TASKS},
            rng.integers(0, n_seeds, n_seeds))


def pct_ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def ratio_ci(num, den):
    num, den = np.asarray(num), np.asarray(den)
    inside = [t for t in TAUS if np.percentile(num - t * den, 2.5) <= 0 <= np.percentile(num - t * den, 97.5)]
    if not inside or inside[0] == TAUS[0] or inside[-1] == TAUS[-1]:
        return None
    return [float(inside[0]), float(inside[-1])]


def ratio(num, den):
    return num / den if den != 0 else float("nan")


def gap_reading(G, CS, base_cs, info, a, b, seeds, rng):
    gap = info[a]["test_mean"] - info[b]["test_mean"]
    fgap = forgetting(CS, base_cs, b) - forgetting(CS, base_cs, a)
    bg, bf = [], []
    for _ in range(N_BOOT):
        ig, it, sp = draws(rng, base_cs, len(seeds))
        bg.append(100 * (G[a][sp][:, ig].mean() - G[b][sp][:, ig].mean()))
        bf.append(forgetting(CS, base_cs, b, it, sp) - forgetting(CS, base_cs, a, it, sp))
    n, N = len(seeds), G[a].shape[1]
    per_seed = 100 * (G[a].mean(1) - G[b].mean(1))
    per_clu = 100 * (G[a].mean(0) - G[b].mean(0))
    v_seed, v_clu = per_seed.var(ddof=1) / n, per_clu.var(ddof=1) / N
    df = (v_seed + v_clu) ** 2 / (v_seed ** 2 / (n - 1) + v_clu ** 2 / (N - 1))
    half = float(student_t.ppf(0.975, df)) * (v_seed + v_clu) ** 0.5
    cg = [gap - half, gap + half]
    status = ("pass" if gap >= MIN_GAP and cg[0] > 0 else "reversed" if cg[1] < 0 else "no_gap" if cg[1] < MIN_GAP else
              "underpowered")
    return {"A": info[a], "B": info[b], "gap_A_minus_B_points": gap, "gap_ci95": cg, "df": float(df),
            "per_seed_gap": per_seed.tolist(), "v_seed": float(v_seed), "v_clu": float(v_clu), "gap_boot_ci95": pct_ci(bg),
            "forget_gap_B_minus_A_points": fgap, "forget_gap_ci95": pct_ci(bf), "status": status, "pass": status == "pass"}


def dev_lr_stability(out, arm, rng):
    g = grid(out, arm)
    rows = [None if diverged(run_dir(out, arm, lr, AUX_MAIN, 0)) else gsm(run_dir(out, arm, lr, AUX_MAIN, 0))[DEV] for lr in g]
    chosen = best_lr(out, arm)[0]
    same = 0
    for _ in range(1000):
        idx = rng.integers(0, len(DEV), len(DEV))
        same += pick(g, [None if r is None else float(r[idx].mean()) for r in rows])[0] == chosen
    return same / 1000


def gate(out, seeds):
    la, lb = best_lr(out, "adamw"), best_lr(out, "muon")
    xa, xb = best_aux(out, "adamw"), best_aux(out, "muon")
    ta, tb = best_tuned_lr(out, "adamw"), best_tuned_lr(out, "muon")
    cells = {"A_eq": ("adamw", la[0], AUX_MAIN), "B_eq": ("muon", lb[0], AUX_MAIN),
             "A_tuned": ("adamw", ta[0], xa[0]), "B_tuned": ("muon", tb[0], xb[0])}
    bad = diverged_cells(out, cells, seeds)
    if bad:
        json.dump({"pass": False, "cause": "SEARCH_INCOMPLETE", "reason": "diverged run at a selected cell", "runs": bad},
                  open(os.path.join(out, "gate.json"), "w"), indent=1)
        print(json.dumps({"pass": False, "diverged_selected_runs": bad}))
        return
    G, Gf, G8, CS, info = load(out, cells, seeds)
    base_cs = cs(os.path.join(out, "base"))
    rng = np.random.default_rng(12345)
    eq = gap_reading(G, CS, base_cs, info, "A_eq", "B_eq", seeds, rng)
    tuned = gap_reading(G, CS, base_cs, info, "A_tuned", "B_tuned", seeds, rng)
    se_g = (eq["v_seed"] + eq["v_clu"]) ** 0.5
    n_g = len(seeds)
    halfw = {n: 1.96 * se_g * (n_g / n) ** 0.5 * (1 + 0.8 ** 2) ** 0.5 / max(eq["gap_A_minus_B_points"], 1e-9) for n in (3, 5)}
    n_full = next((n for n in (3, 5) if halfw[n] <= 0.35), 5)
    eq["seeds_for_full"] = {"projected_halfwidth_at_f0.8": halfw, "n_seeds": max(n_full, n_g), "underpowered": bool(halfw[5] > 0.35)}
    edges = {"adamw_lr": bool(la[2]), "muon_lr": bool(lb[2]), "adamw_aux": bool(xa[2]), "muon_aux": bool(xb[2]),
             "adamw_tuned_lr": bool(ta[2]), "muon_tuned_lr": bool(tb[2])}
    stab = {arm: dev_lr_stability(out, arm, rng) for arm in ("adamw", "muon")}
    passed = bool(eq["pass"] and tuned["pass"] and not any(edges.values()))
    decisive_against = {eq["status"], tuned["status"]} & {"reversed", "no_gap"}
    positive = all(r["gap_A_minus_B_points"] > 0 for r in (eq, tuned) if not r["pass"])
    extension = bool(not passed and n_g == 3 and not any(edges.values()) and not decisive_against and positive)
    statuses = {eq["status"], tuned["status"]}
    cause = ("PASS" if passed else "SEARCH_INCOMPLETE" if any(edges.values()) else
             "TUNED_AUX_ONLY_FAIL" if eq["pass"] and not tuned["pass"] else "REVERSED" if "reversed" in statuses else
             "NO_GAP" if "no_gap" in statuses else "EXTENSION_PENDING" if extension else
             "UNDERPOWERED_NONPOSITIVE_GAP" if not positive else "UNDERPOWERED_AFTER_EXTENSION")
    res = {"seeds": seeds, "n_dev": len(DEV), "n_test": len(TEST), "dev_seed0": {"adamw_lr": la[1], "muon_lr": lb[1],
           "adamw_aux": xa[1], "muon_aux": xb[1]}, "grids": {"adamw": grid(out, "adamw"), "muon": grid(out, "muon"),
           "adamw_aux": auxgrid(out, "adamw"), "muon_aux": auxgrid(out, "muon"), "adamw_tuned": tuned_grid(out, "adamw"),
           "muon_tuned": tuned_grid(out, "muon")}, "cells": cells, "best_at_grid_edge": edges, "dev_lr_stability": stab,
           "equal_aux": eq, "tuned_aux": tuned, "pass": passed, "extension_needed": extension, "cause": cause}
    json.dump(res, open(os.path.join(out, "gate.json"), "w"), indent=1)
    print(json.dumps({"pass": passed, "cause": cause, "extension_needed": extension, "best_at_grid_edge": edges, "dev_lr_stability": stab,
                      "seeds_for_full": eq["seeds_for_full"],
                      **{k: {x: res[k][x] for x in ["gap_A_minus_B_points", "gap_ci95", "df", "gap_boot_ci95", "status",
                                                     "forget_gap_B_minus_A_points", "forget_gap_ci95"]}
                         for k in ["equal_aux", "tuned_aux"]}}, indent=1))


def full(out, seeds):
    g = json.load(open(os.path.join(out, "gate.json")))
    assert g["pass"], "the registered gate has not passed"
    assert seeds == list(range(g["equal_aux"]["seeds_for_full"]["n_seeds"])), ("seeds differ from the gate's registered count", seeds)
    picks = {arm: best_lr(out, arm) for arm in FULL_ARMS}
    cells = {arm: (arm, picks[arm][0], AUX_MAIN) for arm in FULL_ARMS}
    bad = diverged_cells(out, cells, seeds)
    if bad:
        res = {"seeds": seeds, "verdict": "inconclusive", "reason": "diverged run at a selected cell", "runs": bad}
        json.dump(res, open(os.path.join(out, f"readout_seeds{len(seeds)}.json"), "w"), indent=1)
        print(json.dumps(res))
        return
    G, Gf, G8, CS, info = load(out, cells, seeds)
    base_cs = cs(os.path.join(out, "base"))

    def parts(acc, fo):  # (numerator, denominator) of every ratio
        A, B, C, D, E, S = (acc[a] for a in FULL_ARMS)
        FA, FB, FC, FD = fo["adamw"], fo["muon"], fo["graft_c"], fo["graft_d"]
        return {"f_C": (C - B, A - B), "f_E": (E - B, A - B), "a_CE": (C - E, A - B), "r_D": (A - D, A - B), "f_S": (S - B, A - B),
                "f_C_forget": (FB - FC, FB - FA), "r_D_forget": (FD - FA, FB - FA), "gap": (A - B, 1.0), "forget_gap": (FB - FA, 1.0)}

    m = {a: info[a]["test_mean"] for a in FULL_ARMS}
    F = {a: forgetting(CS, base_cs, a) for a in FULL_ARMS}
    point = {k: ratio(*v) for k, v in parts(m, F).items()}
    rng = np.random.default_rng(12345)
    nums, dens = {k: [] for k in point}, {k: [] for k in point}
    for _ in range(N_BOOT):
        ig, it, sp = draws(rng, base_cs, len(seeds))
        acc = {a: 100 * G[a][sp][:, ig].mean() for a in FULL_ARMS}
        fo = {a: forgetting(CS, base_cs, a, it, sp) for a in FULL_ARMS}
        for k, (n, d) in parts(acc, fo).items():
            nums[k].append(n)
            dens[k].append(d)
    cis = {k: (pct_ci(nums[k]) if k in ("gap", "forget_gap") else ratio_ci(nums[k], dens[k])) for k in point}

    def lo(k):
        return cis[k][0] if cis[k] is not None else float("-inf")

    def hi(k):
        return cis[k][1] if cis[k] is not None else float("inf")

    p = point
    if p["f_C"] >= 0.7 and lo("f_C") > 0.4 and p["r_D"] >= 0.5 and lo("r_D") > 0.2:
        verdict = "magnitude_supported"
    elif p["f_C"] <= 0.3 and hi("f_C") < 0.6 and p["r_D"] <= 0.3 and hi("r_D") < 0.6:
        verdict = "magnitude_refuted_geometry"
    else:
        verdict = "inconclusive"
    alloc = None
    if verdict == "magnitude_supported":
        alloc = ("per_matrix_allocation" if p["a_CE"] >= 0.3 and lo("a_CE") > 0 else
                 "aggregate_magnitude" if p["f_E"] >= 0.7 and lo("f_E") > 0.4 and hi("a_CE") < 0.3 else "mixed")
    forget_readable = bool(p["forget_gap"] >= MIN_FORGET_GAP and lo("forget_gap") > 0)
    forget_verdict = None
    if forget_readable:
        forget_verdict = ("supported" if p["f_C_forget"] >= 0.7 and lo("f_C_forget") > 0.4 and p["r_D_forget"] >= 0.5
                          and lo("r_D_forget") > 0.2 else
                          "refuted" if p["f_C_forget"] <= 0.3 and hi("f_C_forget") < 0.6 and p["r_D_forget"] <= 0.3
                          and hi("r_D_forget") < 0.6 else "inconclusive")
    def f_c_of(arr):
        x = {a: 100 * arr[a].mean() for a in FULL_ARMS}
        return ratio(x["graft_c"] - x["muon"], x["adamw"] - x["muon"])

    sens = {"f_C_flex": f_c_of(Gf), "f_C_gsm8k_only": f_c_of(G8), "f_C_seeds_after_0": f_c_of({a: G[a][1:] for a in FULL_ARMS})}
    sens = {k: float(v) for k, v in sens.items()}
    agree = {k: bool(v >= 0.4 if verdict == "magnitude_supported" else v <= 0.6 if verdict == "magnitude_refuted_geometry" else True)
             for k, v in sens.items()}
    checks = {"best_lr_at_grid_edge": {a: bool(picks[a][2]) for a in FULL_ARMS},
              "parse_rate_strict_ge_0.95": all(min(info[a]["parse_rate_strict"]) >= 0.95 for a in FULL_ARMS),
              "sensitivity_f_C": sens, "sensitivity_agrees": agree}
    ok = not any(checks["best_lr_at_grid_edge"].values()) and checks["parse_rate_strict_ge_0.95"] and all(agree.values())
    final = verdict if ok else "inconclusive"
    width = None if cis["f_C"] is None else cis["f_C"][1] - cis["f_C"][0]
    res = {"seeds": seeds, "arms": info, "dev_seed0": {a: picks[a][1] for a in FULL_ARMS}, "forgetting": F, "point": point,
           "ci95": cis, "verdict_before_checks": verdict, "checks": checks, "verdict": final,
           "allocation_subverdict": alloc if ok else None, "forgetting_readable": forget_readable,
           "forgetting_verdict": forget_verdict if ok or forget_verdict is None else "inconclusive", "f_C_interval_width": width}
    json.dump(res, open(os.path.join(out, f"readout_seeds{len(seeds)}.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["point", "ci95", "verdict", "allocation_subverdict", "forgetting_verdict", "checks",
                                          "f_C_interval_width"]}, indent=1))


def pareto(out):
    base_cs = cs(os.path.join(out, "base"))
    base_avg = 100 * np.mean([base_cs[t].mean() for t in TASKS])
    rows = []
    for arm in FULL_ARMS:
        if arm in SCALE_ARM and not os.path.exists(os.path.join(out, "gate.json")):
            continue
        for lr in grid(out, arm):
            d = run_dir(out, arm, lr, AUX_MAIN, 0)
            if not evaluated(d):
                continue
            if diverged(d):
                rows.append({"arm": arm, "lr": lr, "diverged": True})
                continue
            c = cs(d)
            rows.append({"arm": arm, "lr": lr, "test_acc": 100 * float(gsm(d)[TEST].mean()),
                         "forgetting": base_avg - 100 * np.mean([c[t].mean() for t in TASKS])})
    json.dump(rows, open(os.path.join(out, "pareto_seed0.json"), "w"), indent=1)
    print(json.dumps(rows, indent=1))


def main():
    out, mode = sys.argv[1], sys.argv[2]
    if mode in ("grid", "auxgrid"):
        print(json.dumps({"grid": grid, "auxgrid": auxgrid}[mode](out, sys.argv[3])))
        return
    if mode == "pareto":
        pareto(out)
        return
    assert sys.argv[3] == "--seeds", sys.argv
    {"gate": gate, "full": full}[mode](out, [int(s) for s in sys.argv[4].split(",")])


if __name__ == "__main__":
    main()
