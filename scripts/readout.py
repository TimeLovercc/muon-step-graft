"""Registered Stage 1 readout for muon-step-graft (frozen with prereg/stage1_prereg.md before any GPU number exists).

Ruler. Each GSM8K test question (1319) and its 7 GSM-Plus perturbations form one cluster; a run's score on a cluster is its mean
strict accuracy over the cluster's 8 items. The clusters are split once by a fixed permutation (SPLIT_SEED) into DEV (400, used
only to choose learning rates on seed 0) and TEST (the other 919, used only for registered readings); bootstraps resample TEST
clusters. A diverged run is excluded from every lr choice (never selected) and scores nothing.

Run grid (seed 0 unless said otherwise; every run of every arm is evaluated on GSM8K and the five commonsense tasks):
  A = adamw, B = muon (RMS-matched Muon, Moonlight 0.2 RMS): matrix lr over the frozen 5-level GATE_GRID at AUX_MAIN, then the
  auxiliary-group lr over AUX_GRID at the arm's DEV-best matrix lr. Graft arms (C graft_c, D graft_d, E graft_e) at
  AUX_MAIN (cycle 3): the factor-2 lattice through the scale arm's DEV-best b_s (A for C, E; B for D) spanning
  min(b_A, b_B)/2 .. max(b_A, b_B)*2, so it always holds b_s/2, b_s, 2 b_s and covers both optimizers' optima. Any DEV-best at a
  grid edge adds one level beyond that edge, once; a grid on which every run diverged adds one level below its low edge, once,
  and an arm with no non-diverged run after that has no DEV-best (counted as an unfinished search, never a crash).
  Arm S (graft_s) is not in Stage 1b since cycle 5 (prereg section 6); only the smoke runs it.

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
        cause (sv0 W3), first match in this order: PASS; SEARCH_INCOMPLETE (grid edge after extension, or a diverged selected
        run; named); EXTENSION_PENDING (moved ahead of TUNED_AUX_ONLY_FAIL in cycle 3, sv0 R2; never set with a reversed or
        no_gap reading); TUNED_AUX_ONLY_FAIL (equal_aux passes, tuned_aux does not: a Bagai et al. replication); REVERSED; NO_GAP;
        UNDERPOWERED_NONPOSITIVE_GAP (underpowered with gap <= 0, no extension); UNDERPOWERED_AFTER_EXTENSION. Only NO_GAP and
        REVERSED mean "no gap on this base".
        Nominal 95%: sv0's simulation at n = 3, N = 919 gives coverage 0.92-0.996 and a null pass rate per reading <= ~5%
        including the extension; it is not an exact 95% CI.
        dev_lr_stability: share of 1,000 DEV-cluster resamples that pick the same matrix lr (descriptive).
        seed_plan (cycle 3; replaces the 1.96-based projection, which also shrank the fixed cluster term): from the equal_aux
        variance terms only (no graft run exists yet), the projected half-width of a ratio with numerator and denominator of
        this precision at f = 0.8, t(0.975, df_n) sqrt(v_seed n_gate / n + v_clu) sqrt(1 + 0.8^2) / gap, df_n by
        Welch-Satterthwaite with n - 1 and N - 1, for n = 3 and 5; Stage 1b uses the smallest n with half-width <= 0.35 (at least
        the gate's seed count), else 5 flagged underpowered. Phase 2 and `full` recompute it from gate.json (an older gate.json's
        `seeds_for_full` field is superseded).
  full  (Stage 1b). Every arm at AUX_MAIN and its DEV-best matrix lr; cells A_tuned, B_tuned of the gate when they differ.
          f_C = (C-B)/(A-B)  f_E = (E-B)/(A-B)  a_CE = (C-E)/(A-B)  r_D = (A-D)/(A-B)
          f_C_tuned = (C_at_B_tuned_aux - B_tuned)/(A_tuned - B_tuned)
        Intervals (cycle 3, the gate's variance model; the 3-seed percentile bootstrap undercovers): every reading is a linear
        combination Z of cell scores (points), per seed and per TEST cluster (GSM8K) or per commonsense item (forgetting);
        CI = Z +- t(0.975, df) sqrt(v_seed + v_unit), v_seed = var of per-seed Z / n, v_unit = var of seed-averaged per-cluster Z
        / N (forgetting: sum over the five tasks of (1/5)^2 var of per-item Z / N_t), df by Welch-Satterthwaite. A ratio
        num/den has the Fieller-type set {tau : |Z(num - tau den)| <= its t half-width} on the tau grid [-3, 4] (hull reported);
        a set touching the grid edge is unbounded (null).
        Arm groups: primary {A, B, C, D}; allocation {E}; tuned {A_tuned, B_tuned, C_at_B_tuned_aux}. A diverged selected run, a
        DEV-best at a grid edge or a strict parse rate < 0.95 voids only the readings of its own group (primary: the verdict is
        inconclusive; E: the allocation sub-verdict is unavailable; tuned: see below).
        Primary verdict on GSM8K TEST:
          magnitude_supported        : f_C >= 0.7, lo(f_C) > 0.4, r_D >= 0.5, lo(r_D) > 0.2
          magnitude_refuted_geometry : f_C <= 0.3, hi(f_C) < 0.6, r_D <= 0.3, hi(r_D) < 0.6    (H0: C ~ B and D ~ A)
          otherwise inconclusive.
        Tuned-aux check (cycle 3, Bagai et al.; cycle 4: C is also trained at B_tuned's aux lr, cell C_at_B_tuned_aux, at its
        DEV-best matrix lr): when the gate's tuned cells differ from its equal-aux cells, magnitude_supported also needs
        f_C_tuned = (C_at_B_tuned_aux - B_tuned)/(A_tuned - B_tuned) >= 0.5 and lo(f_C_tuned) > 0 (C beats B at B's own tuned aux
        lr, both at that aux); otherwise the final verdict is magnitude_supported_equal_aux_only. A refuted verdict reports
        f_C_tuned only.
        Norm-allocation sub-verdict, only when magnitude_supported (either form) and E is usable:
          per_matrix_norms    : a_CE >= 0.3 and lo(a_CE) > 0   (AdamW's per-matrix norms, static ratios and their time course,
                                                              beat one aggregate AdamW-norm scalar per step)
          aggregate_magnitude : f_E >= 0.7, lo(f_E) > 0.4 and hi(a_CE) < 0.3
          otherwise mixed.
        Forgetting (secondary): F = base avg acc_norm - arm avg acc_norm (ARC-c, ARC-e, HellaSwag, OBQA, PIQA). Read only when
        F_B - F_A >= MIN_FORGET_GAP with CI low > 0; same bands on f_C and r_D computed on F.
        Sensitivity (flexible extraction, GSM8K questions only, seeds after 0 only; seed 0 also chose the lrs): a supported
        verdict needs f_C >= 0.4 and r_D >= 0.2 in all three, a refuted one f_C <= 0.6 and r_D <= 0.6, else inconclusive;
        per_matrix_norms needs a_CE > 0 and aggregate_magnitude f_E >= 0.4 in all three, else the sub-verdict is inconclusive.
  negative (cycle 4, prereg 5.9): for a final failed gate, both gap readings and their paired difference, the forgetting gap
        F_B - F_A at both readings (t intervals as in full), and forgetting_led_followup_allowed = tuned-aux forgetting gap >=
        MIN_FOLLOWUP_FORGET with CI low > 0. When the tuned cells equal the equal-aux
        cells the difference is 'identical cells'. Refuses an intermediate gate.json (extension_needed).
  pareto (descriptive): seed-0 (TEST accuracy, forgetting) of every trained matrix lr of every arm at AUX_MAIN.

Every run used by a reading or by an lr choice must carry the frozen train code_sha and data_sha, and its two eval summaries the
frozen sha of their eval script (prereg/frozen_manifest.json). A diverged run at a selected cell (any seed) makes the reading
inconclusive (gate: not passed) with the run named; it is never scored.

python -I readout.py <outputs_dir> gate|full|negative --seeds 0,1,2
python -I readout.py <outputs_dir> pareto
python -I readout.py <outputs_dir> phase2_size  (sv0 C2: lattice, run count and card-h for the round-2 READY)
python -I readout.py <outputs_dir> grid <arm>          (matrix lrs the runner must train next, at AUX_MAIN)
python -I readout.py <outputs_dir> auxgrid <arm>       (aux lrs the runner must train next, at the arm's DEV-best matrix lr)
"""
import json
import math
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
SCALE_ARM = {"graft_c": "adamw", "graft_e": "adamw", "graft_d": "muon"}
FULL_ARMS = ["adamw", "muon", "graft_c", "graft_d", "graft_e"]
TASKS = ["arc_challenge", "arc_easy", "hellaswag", "openbookqa", "piqa"]
MIN_GAP = 2.0
MIN_FORGET_GAP = 1.0
MIN_FOLLOWUP_FORGET = 2.0
N_BOOT = 10_000
TAUS = np.round(np.arange(-3.0, 4.0001, 0.01), 2)

_perm = np.random.default_rng(SPLIT_SEED).permutation(N_GSM)
DEV = np.sort(_perm[:DEV_N])
TEST = np.sort(_perm[DEV_N:])


def run_dir(out, arm, lr, aux, seed, matrix_wd=0.0):
    wd_tag = "" if matrix_wd == 0.0 else f"_wd{matrix_wd:g}"
    return os.path.join(out, "runs", f"{arm}_lr{lr:g}_aux{aux:g}{wd_tag}_s{seed}")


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


def manifest_path_for_out(out):
    return os.path.abspath(os.path.join(out, "..", "data", "run_manifest.json"))


def frozen(out):
    return json.load(open(manifest_path_for_out(out)))


def check_frozen(d):
    out = os.path.dirname(os.path.dirname(os.path.abspath(d)))
    man = frozen(out)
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
    """DEV-best level among runs that did not diverge (first maximum = lower value on ties), and whether it is a grid edge.
    A grid on which every run diverged has no DEV-best: (None, True), an unfinished search."""
    ok = [i for i, a in enumerate(accs) if a is not None]
    if not ok:
        return None, True
    i = max(ok, key=lambda k: (accs[k], -k))
    return levels[i], i in (0, len(levels) - 1)


def extend(levels, accs, factor):
    """One registered extension beyond the edge holding the DEV-best (below the low edge when every run diverged), else the
    levels unchanged."""
    best, _ = pick(levels, accs)
    if best is None or best == levels[0]:
        return [levels[0] / factor] + levels
    if best == levels[-1]:
        return levels + [levels[-1] * factor]
    return levels


def graft_grid(out, arm):
    """Factor-2 lattice through the scale arm's DEV-best b_s spanning min(b_A, b_B)/2 .. max(b_A, b_B)*2 (holds b_s/2, b_s, 2 b_s)."""
    b = {a: best_lr(out, a)[0] for a in ("adamw", "muon")}
    bs = b[SCALE_ARM[arm]]
    k_lo = math.ceil(math.log2(min(b.values()) / 2 / bs) - 1e-9)
    k_hi = math.floor(math.log2(max(b.values()) * 2 / bs) + 1e-9)
    return [bs * 2.0 ** k for k in range(k_lo, k_hi + 1)]


def grid(out, arm):
    base = list(GATE_GRID[arm]) if arm in GATE_GRID else graft_grid(out, arm)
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


def t_half(z_seed, units):
    """Welch-Satterthwaite t(0.975) half-width of a mean built from per-seed values z_seed and unit blocks [(u, w)]: u the
    seed-averaged per-unit values of one block (TEST clusters, or one commonsense task's items), w its weight in the mean."""
    n = len(z_seed)
    terms = [(np.var(z_seed, ddof=1) / n, n - 1)] + [(w ** 2 * np.var(u, ddof=1) / len(u), len(u) - 1) for u, w in units]
    v = sum(x for x, _ in terms)
    df = v ** 2 / sum(x ** 2 / d for x, d in terms)
    return float(student_t.ppf(0.975, df)) * v ** 0.5


def gsm_terms(G, w):
    """Linear combination sum_k w[k] * cell k of GSM8K TEST cluster scores (points): (point, per-seed values, unit blocks)."""
    Z = sum(c * 100 * G[k] for k, c in w.items())
    return Z.mean(), Z.mean(1), [(Z.mean(0), 1.0)]


def cs_terms(F, w):
    """Same for forgetting: F[k][task] is (seeds x items) of 100 * (base acc_norm - cell acc_norm); tasks weigh 1/5 each."""
    Zt = {t: sum(c * F[k][t] for k, c in w.items()) for t in TASKS}
    return (float(np.mean([Zt[t].mean() for t in TASKS])), np.mean([Zt[t].mean(1) for t in TASKS], axis=0),
            [(Zt[t].mean(0), 1.0 / len(TASKS)) for t in TASKS])


def t_ci(terms):
    point, z_seed, units = terms
    half = t_half(z_seed, units)
    return [float(point - half), float(point + half)]


def ratio_t_ci(tn, td):
    """Fieller-type set {tau : |Z(num - tau den)| <= its t half-width} on TAUS; hull, or None when it touches the grid edge."""
    (pn, sn, un), (pd, sd, ud) = tn, td
    inside = [tau for tau in TAUS
              if abs(pn - tau * pd) <= t_half(sn - tau * sd, [(a - tau * b, w) for (a, w), (b, _) in zip(un, ud)])]
    if not inside or inside[0] == TAUS[0] or inside[-1] == TAUS[-1]:
        return None
    return [float(inside[0]), float(inside[-1])]


def seed_plan(eq, n_gate, n_test):
    """Stage 1b seed count from the gate's equal_aux variance terms (see the module docstring)."""
    halfw = {}
    for n in (3, 5):
        vs, vc = eq["v_seed"] * n_gate / n, eq["v_clu"]
        df = (vs + vc) ** 2 / (vs ** 2 / (n - 1) + vc ** 2 / (n_test - 1))
        halfw[n] = float(student_t.ppf(0.975, df)) * (vs + vc) ** 0.5 * (1 + 0.8 ** 2) ** 0.5 / eq["gap_A_minus_B_points"]
    n_full = next((n for n in (3, 5) if halfw[n] <= 0.35), 5)
    return {"projected_halfwidth_at_f0.8": halfw, "n_seeds": max(n_full, n_gate), "underpowered": bool(halfw[5] > 0.35)}


def gate_seed_plan(g):
    return seed_plan(g["equal_aux"], len(g["seeds"]), g["n_test"])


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
    edges = {"adamw_lr": bool(la[2]), "muon_lr": bool(lb[2]), "adamw_aux": bool(xa[2]), "muon_aux": bool(xb[2]),
             "adamw_tuned_lr": bool(ta[2]), "muon_tuned_lr": bool(tb[2])}
    stab = {arm: dev_lr_stability(out, arm, rng) for arm in ("adamw", "muon")}
    passed = bool(eq["pass"] and tuned["pass"] and not any(edges.values()))
    eq["seeds_for_full"] = seed_plan(eq, len(seeds), len(TEST)) if passed else None
    decisive_against = {eq["status"], tuned["status"]} & {"reversed", "no_gap"}
    positive = all(r["gap_A_minus_B_points"] > 0 for r in (eq, tuned) if not r["pass"])
    extension = bool(not passed and len(seeds) == 3 and not any(edges.values()) and not decisive_against and positive)
    statuses = {eq["status"], tuned["status"]}
    cause = ("PASS" if passed else "SEARCH_INCOMPLETE" if any(edges.values()) else "EXTENSION_PENDING" if extension else
             "TUNED_AUX_ONLY_FAIL" if eq["pass"] and not tuned["pass"] else "REVERSED" if "reversed" in statuses else
             "NO_GAP" if "no_gap" in statuses else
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


def c_tuned_cell(g, c_lr):
    """C at its DEV-best matrix lr (chosen at AUX_MAIN) and at B_tuned's aux lr: the cell f_C_tuned compares with B_tuned."""
    return ("graft_c", c_lr, g["cells"]["B_tuned"][2])


def negative(out, seeds):
    """Registered report for a gate that did not pass (prereg section 5.9): both gap readings with t intervals, their paired
    difference (equal_aux gap - tuned_aux gap), the forgetting gap F_B - F_A at both readings, and whether a forgetting-led
    follow-up may be proposed (tuned-aux forgetting gap >= MIN_FOLLOWUP_FORGET with CI low > 0)."""
    g = json.load(open(os.path.join(out, "gate.json")))
    assert g["cause"] in ("TUNED_AUX_ONLY_FAIL", "REVERSED", "NO_GAP", "UNDERPOWERED_NONPOSITIVE_GAP", "UNDERPOWERED_AFTER_EXTENSION"), \
        ("negative report is for a final gate reading that was not a pass and not a search failure", g["cause"])
    assert not g["extension_needed"], "gate.json is an intermediate reading (seeds 3-4 pending)"
    assert seeds == g["seeds"], (seeds, g["seeds"])
    cells = {k: tuple(v) for k, v in g["cells"].items()}
    same = cells["A_tuned"] == cells["A_eq"] and cells["B_tuned"] == cells["B_eq"]
    bad = diverged_cells(out, cells, seeds)
    assert not bad, ("diverged selected run; the report names the cause only", bad)
    G, Gf, G8, CS, info = load(out, cells, seeds)
    base_cs = cs(os.path.join(out, "base"))
    F = {k: {t: 100 * (base_cs[t][None, :] - np.stack([CS[k][s][t] for s in range(len(seeds))])) for t in TASKS} for k in cells}
    rows = {"gap_equal_aux": ("gsm", {"A_eq": 1, "B_eq": -1}), "gap_tuned_aux": ("gsm", {"A_tuned": 1, "B_tuned": -1}),
            "gap_reduction_equal_minus_tuned": ("gsm", {"A_eq": 1, "B_eq": -1, "A_tuned": -1, "B_tuned": 1}),
            "forget_gap_equal_aux": ("cs", {"B_eq": 1, "A_eq": -1}), "forget_gap_tuned_aux": ("cs", {"B_tuned": 1, "A_tuned": -1})}
    if same:  # both arms kept AUX_MAIN and their matrix lr: the two readings are one, the reduction is 0 by construction
        del rows["gap_reduction_equal_minus_tuned"]
    rep = {"gap_reduction_equal_minus_tuned": "identical cells"} if same else {}
    for name, (ruler, w) in rows.items():
        t = gsm_terms(G, w) if ruler == "gsm" else cs_terms(F, w)
        rep[name] = {"point": float(t[0]), "ci95": t_ci(t)}
    ft = rep["forget_gap_tuned_aux"]
    res = {"seeds": seeds, "cause": g["cause"], "cells": cells, "aux": {k: v[2] for k, v in cells.items()}, "arms": info, **rep,
           "forgetting_led_followup_allowed": bool(ft["point"] >= MIN_FOLLOWUP_FORGET and ft["ci95"][0] > 0)}
    json.dump(res, open(os.path.join(out, "gate_negative_report.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["cause", "gap_equal_aux", "gap_tuned_aux", "gap_reduction_equal_minus_tuned",
                                          "forget_gap_equal_aux", "forget_gap_tuned_aux", "forgetting_led_followup_allowed"]},
                     indent=1))


def phase2_size(out):
    """sv0 C2: the round-2 READY prints this from gate.json and stageA_gate.json: each graft arm's lattice, the run count
    (sweeps before extensions, at most one extension per graft arm, seed runs, tuned-cell runs, C_at_B_tuned_aux runs) and the
    card-h at Stage A's measured job time; CAP is set from it, and over 50 card-h the round goes to the user first."""
    g = json.load(open(os.path.join(out, "gate.json")))
    assert g["pass"], "phase 2 only follows a passed gate"
    n, n_g = gate_seed_plan(g)["n_seeds"], len(g["seeds"])
    lattice = {arm: graft_grid(out, arm) for arm in SCALE_ARM}
    cells = [tuple(g["cells"][k]) for k in ("A_eq", "B_eq", "A_tuned", "B_tuned")]
    tuned = [c for c in cells[2:] if c not in cells[:2]]
    c_tuned = 1 if tuned and g["cells"]["B_tuned"][2] != AUX_MAIN else 0
    runs = {"sweeps": sum(len(v) for v in lattice.values()), "extensions_max": len(SCALE_ARM),
            "graft_seeds": len(SCALE_ARM) * (n - 1), "ab_equal_aux_seeds": 2 * (n - n_g), "tuned_cell_seeds": len(tuned) * (n - n_g),
            "c_at_b_tuned_aux": c_tuned * n}
    t_job = json.load(open(os.path.join(out, "stageA_gate.json")))["t_job_card_h"]
    total = sum(runs.values())
    res = {"n_seeds": n, "lattice": lattice, "runs": runs, "runs_max": total, "t_job_card_h": t_job,
           "card_h_max": total * t_job, "over_50_card_h": bool(total * t_job > 50)}
    json.dump(res, open(os.path.join(out, "phase2_size.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


PRIMARY = ("adamw", "muon", "graft_c", "graft_d")
GROUP = {"adamw": "primary", "muon": "primary", "graft_c": "primary", "graft_d": "primary", "graft_e": "allocation",
         "A_tuned": "tuned", "B_tuned": "tuned", "C_at_B_tuned_aux": "tuned"}
READINGS = {  # name: (ruler, numerator weights, denominator weights or None for a plain difference)
    "f_C": ("gsm", {"graft_c": 1, "muon": -1}, {"adamw": 1, "muon": -1}),
    "r_D": ("gsm", {"adamw": 1, "graft_d": -1}, {"adamw": 1, "muon": -1}),
    "f_E": ("gsm", {"graft_e": 1, "muon": -1}, {"adamw": 1, "muon": -1}),
    "a_CE": ("gsm", {"graft_c": 1, "graft_e": -1}, {"adamw": 1, "muon": -1}),
    "gap": ("gsm", {"adamw": 1, "muon": -1}, None),
    "f_C_tuned": ("gsm", {"C_at_B_tuned_aux": 1, "B_tuned": -1}, {"A_tuned": 1, "B_tuned": -1}),
    "gap_tuned": ("gsm", {"A_tuned": 1, "B_tuned": -1}, None),
    "f_C_forget": ("cs", {"muon": 1, "graft_c": -1}, {"muon": 1, "adamw": -1}),
    "r_D_forget": ("cs", {"graft_d": 1, "adamw": -1}, {"muon": 1, "adamw": -1}),
    "forget_gap": ("cs", {"muon": 1, "adamw": -1}, None),
}


def full(out, seeds):
    g = json.load(open(os.path.join(out, "gate.json")))
    assert g["pass"], "the registered gate has not passed"
    assert seeds == list(range(gate_seed_plan(g)["n_seeds"])), ("seeds differ from the registered seed plan", seeds)
    picks = {arm: best_lr(out, arm) for arm in FULL_ARMS}
    cells = {arm: (arm, picks[arm][0], AUX_MAIN) for arm in FULL_ARMS if picks[arm][0] is not None}
    tuned_distinct = [tuple(g["cells"]["A_tuned"]), tuple(g["cells"]["B_tuned"])] != [tuple(g["cells"]["A_eq"]), tuple(g["cells"]["B_eq"])]
    if tuned_distinct:
        cells["A_tuned"], cells["B_tuned"] = tuple(g["cells"]["A_tuned"]), tuple(g["cells"]["B_tuned"])
        if picks["graft_c"][0] is not None:
            cells["C_at_B_tuned_aux"] = c_tuned_cell(g, picks["graft_c"][0])
    void = {grp: [] for grp in ("primary", "allocation", "tuned")}
    for arm in FULL_ARMS:
        if picks[arm][2]:
            void[GROUP[arm]].append(f"{arm}: DEV-best at a grid edge or no non-diverged run")
    for name, (arm, lr, aux) in cells.items():
        for s in seeds:
            if diverged(run_dir(out, arm, lr, aux, s)):
                void[GROUP[name]].append(f"diverged {run_dir(out, arm, lr, aux, s)}")
    live = {k: v for k, v in cells.items() if not void[GROUP[k]]}
    if void["primary"]:
        res = {"seeds": seeds, "verdict": "inconclusive", "reason": "primary arm unusable", "void": void}
        json.dump(res, open(os.path.join(out, f"readout_seeds{len(seeds)}.json"), "w"), indent=1)
        print(json.dumps(res))
        return
    G, Gf, G8, CS, info = load(out, live, seeds)
    base_cs = cs(os.path.join(out, "base"))
    for name in live:
        if min(info[name]["parse_rate_strict"]) < 0.95:
            void[GROUP[name]].append(f"{name}: strict parse rate < 0.95")
    if void["primary"]:
        res = {"seeds": seeds, "verdict": "inconclusive", "reason": "primary arm unusable", "void": void, "arms": info}
        json.dump(res, open(os.path.join(out, f"readout_seeds{len(seeds)}.json"), "w"), indent=1)
        print(json.dumps({k: res[k] for k in ("verdict", "reason", "void")}))
        return
    usable = {k for k in live if not void[GROUP[k]]}
    F = {k: {t: 100 * (base_cs[t][None, :] - np.stack([CS[k][s][t] for s in range(len(seeds))])) for t in TASKS} for k in usable}
    point, cis = {}, {}
    for name, (ruler, wn, wd) in READINGS.items():
        if not set(wn) | set(wd or {}) <= usable:
            continue
        terms = (lambda w: gsm_terms(G, w)) if ruler == "gsm" else (lambda w: cs_terms(F, w))
        tn = terms(wn)
        if wd is None:
            point[name], cis[name] = float(tn[0]), t_ci(tn)
        else:
            td = terms(wd)
            point[name], cis[name] = ratio(tn[0], td[0]), ratio_t_ci(tn, td)

    def lo(k):
        return cis[k][0] if cis[k] is not None else float("-inf")

    def hi(k):
        return cis[k][1] if cis[k] is not None else float("inf")

    def pt(arr, wn, wd, sl=slice(None)):
        x = {k: 100 * arr[k][sl].mean() for k in set(wn) | set(wd)}
        return float(ratio(sum(c * x[k] for k, c in wn.items()), sum(c * x[k] for k, c in wd.items())))

    def sens(name):  # flexible extraction, GSM8K questions only, seeds after 0 only
        _, wn, wd = READINGS[name]
        return {"flex": pt(Gf, wn, wd), "gsm8k_only": pt(G8, wn, wd), "seeds_after_0": pt(G, wn, wd, slice(1, None))}

    p = point
    if p["f_C"] >= 0.7 and lo("f_C") > 0.4 and p["r_D"] >= 0.5 and lo("r_D") > 0.2:
        verdict = "magnitude_supported"
    elif p["f_C"] <= 0.3 and hi("f_C") < 0.6 and p["r_D"] <= 0.3 and hi("r_D") < 0.6:
        verdict = "magnitude_refuted_geometry"
    else:
        verdict = "inconclusive"
    sensitivity = {k: sens(k) for k in ("f_C", "r_D")}
    band = {"magnitude_supported": {"f_C": lambda v: v >= 0.4, "r_D": lambda v: v >= 0.2},
            "magnitude_refuted_geometry": {"f_C": lambda v: v <= 0.6, "r_D": lambda v: v <= 0.6}}.get(verdict)
    agrees = band is None or all(band[k](v) for k in band for v in sensitivity[k].values())
    final = verdict if agrees else "inconclusive"
    tuned_check = "identical_to_equal_aux"
    if tuned_distinct:
        tuned_check = ("unavailable" if "f_C_tuned" not in p else
                       "holds" if p["f_C_tuned"] >= 0.5 and lo("f_C_tuned") > 0 else "fails")
        if final == "magnitude_supported" and tuned_check != "holds":
            final = "magnitude_supported_equal_aux_only"
    alloc = None
    if final.startswith("magnitude_supported"):
        if "a_CE" not in p:
            alloc = "unavailable"
        else:
            alloc = ("per_matrix_norms" if p["a_CE"] >= 0.3 and lo("a_CE") > 0 else
                     "aggregate_magnitude" if p["f_E"] >= 0.7 and lo("f_E") > 0.4 and hi("a_CE") < 0.3 else "mixed")
            sensitivity.update({k: sens(k) for k in ("a_CE", "f_E")})
            need = {"per_matrix_norms": ("a_CE", lambda v: v > 0), "aggregate_magnitude": ("f_E", lambda v: v >= 0.4)}.get(alloc)
            if need is not None and not all(need[1](v) for v in sensitivity[need[0]].values()):
                alloc = "inconclusive"
    forget_readable = bool(p["forget_gap"] >= MIN_FORGET_GAP and lo("forget_gap") > 0)
    forget_verdict = None
    if forget_readable:
        forget_verdict = ("supported" if p["f_C_forget"] >= 0.7 and lo("f_C_forget") > 0.4 and p["r_D_forget"] >= 0.5
                          and lo("r_D_forget") > 0.2 else
                          "refuted" if p["f_C_forget"] <= 0.3 and hi("f_C_forget") < 0.6 and p["r_D_forget"] <= 0.3
                          and hi("r_D_forget") < 0.6 else "inconclusive")
    width = None if cis["f_C"] is None else cis["f_C"][1] - cis["f_C"][0]
    res = {"seeds": seeds, "cells": cells, "arms": info, "dev_seed0": {a: picks[a][1] for a in FULL_ARMS}, "void": void,
           "forgetting": {k: float(np.mean([F[k][t].mean() for t in TASKS])) for k in usable}, "point": point, "ci95": cis, "verdict_before_checks": verdict, "sensitivity": sensitivity,
           "sensitivity_agrees": agrees, "tuned_aux_check": tuned_check, "verdict": final, "allocation_subverdict": alloc,
           "forgetting_readable": forget_readable, "forgetting_verdict": forget_verdict, "f_C_interval_width": width}
    json.dump(res, open(os.path.join(out, f"readout_seeds{len(seeds)}.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["point", "ci95", "verdict", "tuned_aux_check", "allocation_subverdict",
                                          "forgetting_verdict", "void", "f_C_interval_width"]}, indent=1))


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
    if mode == "phase2_size":
        phase2_size(out)
        return
    assert sys.argv[3] == "--seeds", sys.argv
    {"gate": gate, "full": full, "negative": negative}[mode](out, [int(s) for s in sys.argv[4].split(",")])


if __name__ == "__main__":
    main()
