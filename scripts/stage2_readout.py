"""Stage 2 readout and grid planners for muon-step-graft (prereg/stage2_prereg.md sections 0-6).

Reuses Stage 1 statistical primitives (Welch-Satterthwaite t intervals, Fieller ratio sets, DEV/TEST split, manifest checks)
from scripts/readout.py. Supports:
  auto  -> prints Stage 2 path ("h1", "h0", "g", or "none") determined from Stage 1 outputs
  h1    -> Round H1-1 (S2, W2, optional S2_at_B_tuned_aux) + Round WD (matrix_wd=0.1 on A, B, C) + Spearman + Pareto fronts
  h0    -> Round H0-1 (C'=graft_c_ema, D'=graft_d_nest) + Round WD (matrix_wd=0.1 on A, B, C) + Pareto fronts
  g     -> Round G-1 (forgetting-led C, D at B_tuned aux lr) + Pareto fronts

python -I stage2_readout.py <outputs_dir> auto|h1|h0|g
"""
import json
import math
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from readout import (  # noqa: E402
    AUX_MAIN, DEV, MIN_FORGET_GAP, MIN_GAP, TASKS, TEST,
    best_lr, cs, cs_terms, dev_acc, diverged, evaluated,
    gate_seed_plan, grid, gsm, gsm_terms, load_cell, pick, extend,
    ratio, ratio_t_ci, run_dir, t_ci,
)

WD_VAL = 0.1
WD_ARMS = ("adamw", "muon", "graft_c")
STAGE2_SCALE_ARM = {"graft_s2": "adamw", "graft_c_ema": "adamw", "graft_d_nest": "muon"}
PARETO_BOOT = 2000
PARETO_STEP = 0.25


def jsonf(p):
    return json.load(open(p))


def detect_path(out):
    """prereg/stage2_prereg.md section 0 routing table."""
    g = jsonf(os.path.join(out, "gate.json"))
    if g["pass"]:
        n = gate_seed_plan(g)["n_seeds"]
        ro = jsonf(os.path.join(out, f"readout_seeds{n}.json"))
        v = ro["verdict"]
        if v == "magnitude_supported":
            return {"path": "h1", "reason": "Stage 1 verdict magnitude_supported", "n_seeds": n}
        if v == "magnitude_refuted_geometry":
            return {"path": "h0", "reason": "Stage 1 verdict magnitude_refuted_geometry", "n_seeds": n}
        return {"path": "none", "reason": f"Stage 1 verdict {v}: no automatic Stage 2 path", "n_seeds": n}
    neg_causes = ("TUNED_AUX_ONLY_FAIL", "REVERSED", "NO_GAP", "UNDERPOWERED_NONPOSITIVE_GAP", "UNDERPOWERED_AFTER_EXTENSION")
    if g["cause"] in neg_causes:
        neg_path = os.path.join(out, "gate_negative_report.json")
        assert os.path.exists(neg_path), ("missing gate_negative_report.json for failed gate", neg_path)
        neg = jsonf(neg_path)
        if neg["forgetting_led_followup_allowed"]:
            return {"path": "g", "reason": f"Gate {g['cause']} with forgetting_led_followup_allowed", "n_seeds": len(g["seeds"])}
        return {"path": "none", "reason": f"Gate {g['cause']} without forgetting-led followup", "n_seeds": len(g["seeds"])}
    return {"path": "none", "reason": f"Gate {g['cause']}: no Stage 2 path", "n_seeds": None}


def factor2_lattice(anchor, lo_anchor, hi_anchor):
    k_lo = math.ceil(math.log2(min(lo_anchor, hi_anchor) / 2.0 / anchor) - 1e-9)
    k_hi = math.floor(math.log2(max(lo_anchor, hi_anchor) * 2.0 / anchor) + 1e-9)
    return [anchor * 2.0 ** k for k in range(k_lo, k_hi + 1)]


def rho_value(out, arm):
    """Median over logged steps 100-1500 of matrix_rel_step / (lr_matrix / lr) in seed-0 DEV-best Stage 1 run, 3 sig figs."""
    lr = best_lr(out, arm)[0]
    assert lr is not None, ("no DEV-best Stage 1 lr for rho", arm)
    d = run_dir(out, arm, lr, AUX_MAIN, 0)
    vals = []
    for line in open(os.path.join(d, "train_log.jsonl")):
        r = json.loads(line)
        if 100 <= r["step"] <= 1500 and r["lr_matrix"] > 0:
            vals.append(r["matrix_rel_step"] / (r["lr_matrix"] / lr))
    assert vals, ("no steps in 100..1500 with lr_matrix > 0", d)
    med = float(np.median(vals))
    assert math.isfinite(med) and med > 0, (arm, med)
    return float(f"{med:.3g}")


def w2_grid(out):
    rho_a, rho_b = rho_value(out, "adamw"), rho_value(out, "muon")
    base = factor2_lattice(rho_a, rho_a, rho_b)
    dirs = [run_dir(out, "muon_wnorm", lr, AUX_MAIN, 0) for lr in base]
    if not all(evaluated(d) for d in dirs):
        return base
    return extend(base, [dev_acc(d) for d in dirs], 2.0)


def stage2_grid(out, arm):
    if arm == "muon_wnorm":
        return w2_grid(out)
    b = {a: best_lr(out, a)[0] for a in ("adamw", "muon")}
    base = factor2_lattice(b[STAGE2_SCALE_ARM[arm]], b["adamw"], b["muon"])
    dirs = [run_dir(out, arm, lr, AUX_MAIN, 0) for lr in base]
    if not all(evaluated(d) for d in dirs):
        return base
    return extend(base, [dev_acc(d) for d in dirs], 2.0)


def best_stage2_lr(out, arm):
    g = stage2_grid(out, arm)
    accs = [dev_acc(run_dir(out, arm, lr, AUX_MAIN, 0)) for lr in g]
    lr, edge = pick(g, accs)
    return lr, accs, edge


def wd_grid(out, arm):
    b = best_lr(out, arm)[0]
    base = [b / 2.0, b, 2.0 * b]
    dirs = [run_dir(out, arm, lr, AUX_MAIN, 0, matrix_wd=WD_VAL) for lr in base]
    if not all(evaluated(d) for d in dirs):
        return base
    return extend(base, [dev_acc(d) for d in dirs], 2.0)


def best_wd_lr(out, arm):
    g = wd_grid(out, arm)
    accs = [dev_acc(run_dir(out, arm, lr, AUX_MAIN, 0, matrix_wd=WD_VAL)) for lr in g]
    lr, edge = pick(g, accs)
    return lr, accs, edge


def g1_aux(out):
    return jsonf(os.path.join(out, "gate.json"))["cells"]["B_tuned"][2]


def g1_grid(out, arm):
    g = jsonf(os.path.join(out, "gate.json"))
    b_a, b_b = g["cells"]["A_tuned"][1], g["cells"]["B_tuned"][1]
    aux = g["cells"]["B_tuned"][2]
    bs = b_a if arm == "graft_c" else b_b
    base = factor2_lattice(bs, b_a, b_b)
    dirs = [run_dir(out, arm, lr, aux, 0) for lr in base]
    if not all(evaluated(d) for d in dirs):
        return base
    return extend(base, [dev_acc(d) for d in dirs], 2.0)


def best_g1_lr(out, arm):
    aux = g1_aux(out)
    g = g1_grid(out, arm)
    accs = [dev_acc(run_dir(out, arm, lr, aux, 0)) for lr in g]
    lr, edge = pick(g, accs)
    return lr, accs, edge


def load_spec(out, cells, seeds):
    """cells: {name: (arm, lr, aux, matrix_wd)} -> G, Gf, G8, CS, info."""
    G, Gf, G8, CS, info = {}, {}, {}, {}, {}
    for name, (arm, lr, aux, wd) in cells.items():
        rows = [load_cell(run_dir(out, arm, lr, aux, s, matrix_wd=wd)) for s in seeds]
        G[name] = np.stack([r[0] for r in rows])
        Gf[name] = np.stack([r[1] for r in rows])
        G8[name] = np.stack([r[4] for r in rows])
        CS[name] = [r[3] for r in rows]
        acc = 100 * G[name].mean(1)
        info[name] = {"arm": arm, "lr": lr, "aux": aux, "matrix_wd": wd, "test_seed_acc": acc.tolist(),
                      "test_mean": float(acc.mean()), "test_seed_std": float(acc.std(ddof=1)),
                      "parse_rate_strict": [float(r[2]) for r in rows],
                      "test_mean_gsm8k_only": float(100 * G8[name].mean())}
    return G, Gf, G8, CS, info


def compute_readings(G, Gf, G8, F, spec):
    point, cis = {}, {}
    for name, (ruler, wn, wd) in spec.items():
        needed = set(wn) | set(wd or {})
        if not needed <= set(G):
            continue
        terms = (lambda w: gsm_terms(G, w)) if ruler == "gsm" else (lambda w: cs_terms(F, w))
        tn = terms(wn)
        if wd is None:
            point[name], cis[name] = float(tn[0]), t_ci(tn)
        else:
            td = terms(wd)
            point[name], cis[name] = ratio(tn[0], td[0]), ratio_t_ci(tn, td)

    def pt(arr, wn, wd, sl=slice(None)):
        x = {k: 100 * arr[k][sl].mean() for k in set(wn) | set(wd)}
        return float(ratio(sum(c * x[k] for k, c in wn.items()), sum(c * x[k] for k, c in wd.items())))

    sens = {}
    for name, (ruler, wn, wd) in spec.items():
        if ruler != "gsm" or wd is None or name not in point:
            continue
        sens[name] = {"flex": pt(Gf, wn, wd), "gsm8k_only": pt(G8, wn, wd), "seeds_after_0": pt(G, wn, wd, slice(1, None))}
    return point, cis, sens


def lo_of(cis, k):
    return cis[k][0] if cis[k] is not None else float("-inf")


def hi_of(cis, k):
    return cis[k][1] if cis[k] is not None else float("inf")


def pareto_front(pts):
    """Non-dominated points: maximize x (TEST acc), minimize y (forgetting), sorted by ascending x."""
    ordered = sorted(pts, key=lambda p: (p[0], p[1]))
    front = []
    for i, (x, y) in enumerate(ordered):
        dom = False
        for j, (ox, oy) in enumerate(ordered):
            if i != j and ox >= x and oy <= y and (ox > x or oy < y):
                dom = True
                break
        if not dom:
            front.append((x, y))
    dedup = []
    for x, y in front:
        if dedup and dedup[-1][0] == x:
            dedup[-1] = (x, min(dedup[-1][1], y))
        else:
            dedup.append((x, y))
    return dedup


def front_df(pts_x, pts_y):
    fx, fy = pareto_front(pts_x), pareto_front(pts_y)
    if not fx or not fy:
        return None, None, None
    xs1, ys1 = [p[0] for p in fx], [p[1] for p in fx]
    xs2, ys2 = [p[0] for p in fy], [p[1] for p in fy]
    lo, hi = max(xs1[0], xs2[0]), min(xs1[-1], xs2[-1])
    if hi < lo:
        return None, [xs1[0], xs1[-1]], [xs2[0], xs2[-1]]
    grid_x = np.arange(lo, hi + 1e-9, PARETO_STEP)
    if grid_x[-1] < hi - 1e-9:
        grid_x = np.append(grid_x, hi)
    df = float(np.mean(np.interp(grid_x, xs1, ys1) - np.interp(grid_x, xs2, ys2)))
    return df, [xs1[0], xs1[-1]], [xs2[0], xs2[-1]]


def pareto_compare(out, arm_grids, pairs):
    """prereg/stage2_prereg.md section 6: seed-0 Pareto fronts with 2,000 resamples of TEST clusters + CS items."""
    base_cs = cs(os.path.join(out, "base"))
    cache = {}
    for label, (arm, lrs, aux) in arm_grids.items():
        entries = []
        for lr in lrs:
            d = run_dir(out, arm, lr, aux, 0)
            if not evaluated(d) or diverged(d):
                continue
            entries.append((lr, gsm(d)[TEST], cs(d)))
        cache[label] = entries
    rng = np.random.default_rng(20261228)
    draws_g = rng.integers(0, len(TEST), size=(PARETO_BOOT, len(TEST)))
    draws_t = {t: rng.integers(0, len(base_cs[t]), size=(PARETO_BOOT, len(base_cs[t]))) for t in TASKS}
    res = {}
    for lx, ly in pairs:
        ex, ey = cache[lx], cache[ly]
        base_avg = 100.0 * np.mean([base_cs[t].mean() for t in TASKS])
        px = [(100.0 * float(g.mean()), base_avg - 100.0 * float(np.mean([c[t].mean() for t in TASKS]))) for _, g, c in ex]
        py = [(100.0 * float(g.mean()), base_avg - 100.0 * float(np.mean([c[t].mean() for t in TASKS]))) for _, g, c in ey]
        df_pt, rx, ry = front_df(px, py)
        if df_pt is None:
            res[f"{lx}_vs_{ly}"] = {"status": "disjoint", "range_x": rx, "range_y": ry, "seed0_only": True}
            continue
        boots = []
        for b in range(PARETO_BOOT):
            ig = draws_g[b]
            b_avg = 100.0 * np.mean([base_cs[t][draws_t[t][b]].mean() for t in TASKS])
            bpx = [(100.0 * float(g[ig].mean()), b_avg - 100.0 * float(np.mean([c[t][draws_t[t][b]].mean() for t in TASKS])))
                   for _, g, c in ex]
            bpy = [(100.0 * float(g[ig].mean()), b_avg - 100.0 * float(np.mean([c[t][draws_t[t][b]].mean() for t in TASKS])))
                   for _, g, c in ey]
            bdf, _, _ = front_df(bpx, bpy)
            if bdf is not None:
                boots.append(bdf)
        ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if len(boots) >= int(0.95 * PARETO_BOOT) else None
        if ci is None:
            lbl = "disjoint_in_bootstrap"
        elif df_pt <= -1.0 and ci[1] < 0:
            lbl = f"{lx}_below_{ly}"
        elif df_pt >= 1.0 and ci[0] > 0:
            lbl = f"{lx}_above_{ly}"
        else:
            lbl = "overlapping"
        res[f"{lx}_vs_{ly}"] = {"dF": df_pt, "ci95": ci, "label": lbl, "range_x": rx, "range_y": ry,
                                "n_boot_overlapping": len(boots), "seed0_only": True}
    return res


def s2_spearman(out, s2_lr):
    """Descriptive: Spearman correlation of S2's frozen m_l with ||W_l||_F logged at step 250 (seed 0)."""
    d = run_dir(out, "graft_s2", s2_lr, AUX_MAIN, 0)
    mults = jsonf(os.path.join(d, "static_mult.json"))
    step250 = None
    for line in open(os.path.join(d, "train_log.jsonl")):
        r = json.loads(line)
        if r["step"] == 250 and "per_matrix" in r:
            step250 = r["per_matrix"]
            break
    assert step250 is not None, ("step 250 per_matrix missing", d)
    names = sorted(mults)
    m_vals = [mults[k] for k in names]
    w_norms = [step250[k][1] for k in names]
    rho, pval = spearmanr(m_vals, w_norms)
    return {"n_matrices": len(names), "spearman_rho": float(rho), "p_value": float(pval)}


def read_wd(out, seeds, path_kind):
    """Round WD (prereg/stage2_prereg.md section 3.2): matrix_wd=0.1 on A, B, C."""
    base_picks = {a: best_lr(out, a)[0] for a in WD_ARMS}
    wd_picks = {a: best_wd_lr(out, a) for a in WD_ARMS}
    void = []
    cells = {}
    for a in WD_ARMS:
        cells[a] = (a, base_picks[a], AUX_MAIN, 0.0)
        if wd_picks[a][2] or wd_picks[a][0] is None:
            void.append(f"{a}_wd: DEV-best at grid edge or all diverged")
        else:
            cells[f"{a}_wd"] = (a, wd_picks[a][0], AUX_MAIN, WD_VAL)
    for name, (arm, lr, aux, wd) in cells.items():
        for s in seeds:
            if diverged(run_dir(out, arm, lr, aux, s, matrix_wd=wd)):
                void.append(f"diverged {run_dir(out, arm, lr, aux, s, matrix_wd=wd)}")
    if void:
        return {"label": "wd_inconclusive", "void": void, "wd_grids": {a: wd_grid(out, a) for a in WD_ARMS}}
    G, Gf, G8, CS, info = load_spec(out, cells, seeds)
    for name in cells:
        if min(info[name]["parse_rate_strict"]) < 0.95:
            void.append(f"{name}: strict parse < 0.95")
    if void:
        return {"label": "wd_inconclusive", "void": void, "arms": info}
    base_cs = cs(os.path.join(out, "base"))
    F = {k: {t: 100 * (base_cs[t][None, :] - np.stack([CS[k][s][t] for s in range(len(seeds))])) for t in TASKS} for k in cells}
    spec = {
        "delta_A": ("gsm", {"adamw_wd": 1, "adamw": -1}, None),
        "delta_B": ("gsm", {"muon_wd": 1, "muon": -1}, None),
        "delta_C": ("gsm", {"graft_c_wd": 1, "graft_c": -1}, None),
        "gap_wd": ("gsm", {"adamw_wd": 1, "muon_wd": -1}, None),
        "f_C_wd": ("gsm", {"graft_c_wd": 1, "muon_wd": -1}, {"adamw_wd": 1, "muon_wd": -1}),
    }
    point, cis, sens = compute_readings(G, Gf, G8, F, spec)
    gw, cg = point["gap_wd"], cis["gap_wd"]
    gap_status = ("pass" if gw >= MIN_GAP and cg[0] > 0 else "reversed" if cg[1] < 0 else "no_gap" if cg[1] < MIN_GAP else "underpowered")
    if gap_status in ("no_gap", "reversed"):
        lbl = "wd_removes_gap"
    elif gap_status == "pass":
        if path_kind == "h1" and point["f_C_wd"] >= 0.5 and lo_of(cis, "f_C_wd") > 0:
            lbl = "wd_robust"
        elif path_kind == "h0" and point["f_C_wd"] <= 0.3 and hi_of(cis, "f_C_wd") < 0.6:
            lbl = "wd_robust"
        else:
            lbl = "wd_inconclusive"
    else:
        lbl = "wd_inconclusive"
    return {"label": lbl, "gap_wd_status": gap_status, "point": point, "ci95": cis, "sensitivity": sens,
            "wd_grids": {a: wd_grid(out, a) for a in WD_ARMS}, "arms": info, "void": void}


def read_h1(out):
    g = jsonf(os.path.join(out, "gate.json"))
    n = gate_seed_plan(g)["n_seeds"]
    seeds = list(range(n))
    ro1 = jsonf(os.path.join(out, f"readout_seeds{n}.json"))
    p_s2 = best_stage2_lr(out, "graft_s2")
    p_w2 = best_stage2_lr(out, "muon_wnorm")
    cells = {a: (a, best_lr(out, a)[0], AUX_MAIN, 0.0) for a in ("adamw", "muon", "graft_c", "graft_e")}
    tuned_distinct = [tuple(g["cells"]["A_tuned"]), tuple(g["cells"]["B_tuned"])] != [tuple(g["cells"]["A_eq"]), tuple(g["cells"]["B_eq"])]
    s2_tuned_exists = bool(tuned_distinct and g["cells"]["B_tuned"][2] != AUX_MAIN)
    void = {"s2": [], "w2": [], "s2_tuned": []}
    if p_s2[2] or p_s2[0] is None:
        void["s2"].append("graft_s2: DEV-best at grid edge or all diverged")
    else:
        cells["graft_s2"] = ("graft_s2", p_s2[0], AUX_MAIN, 0.0)
    if p_w2[2] or p_w2[0] is None:
        void["w2"].append("muon_wnorm: DEV-best at grid edge or all diverged")
    else:
        cells["muon_wnorm"] = ("muon_wnorm", p_w2[0], AUX_MAIN, 0.0)
    if s2_tuned_exists:
        cells["A_tuned"] = (*tuple(g["cells"]["A_tuned"]), 0.0)
        cells["B_tuned"] = (*tuple(g["cells"]["B_tuned"]), 0.0)
        if not void["s2"]:
            cells["S2_at_B_tuned_aux"] = ("graft_s2", p_s2[0], g["cells"]["B_tuned"][2], 0.0)
        else:
            void["s2_tuned"].append("graft_s2 unusable")
    for name, (arm, lr, aux, wd) in cells.items():
        for s in seeds:
            if diverged(run_dir(out, arm, lr, aux, s, matrix_wd=wd)):
                grp = "s2" if name == "graft_s2" else "w2" if name == "muon_wnorm" else "s2_tuned"
                void[grp].append(f"diverged {run_dir(out, arm, lr, aux, s, matrix_wd=wd)}")
    live = {k: v for k, v in cells.items() if not (
        (k == "graft_s2" and void["s2"]) or (k == "muon_wnorm" and void["w2"]) or
        (k in ("S2_at_B_tuned_aux", "A_tuned", "B_tuned") and void["s2_tuned"])
    )}
    G, Gf, G8, CS, info = load_spec(out, live, seeds)
    for name in list(live):
        if min(info[name]["parse_rate_strict"]) < 0.95:
            grp = "s2" if name == "graft_s2" else "w2" if name == "muon_wnorm" else "s2_tuned"
            void[grp].append(f"{name}: strict parse < 0.95")
            del live[name]
    G, Gf, G8, CS = ({k: v for k, v in d.items() if k in live} for d in (G, Gf, G8, CS))
    base_cs = cs(os.path.join(out, "base"))
    F = {k: {t: 100 * (base_cs[t][None, :] - np.stack([CS[k][s][t] for s in range(len(seeds))])) for t in TASKS} for k in live}
    spec = {
        "f_S2": ("gsm", {"graft_s2": 1, "muon": -1}, {"adamw": 1, "muon": -1}),
        "s_dyn": ("gsm", {"graft_c": 1, "graft_s2": -1}, {"adamw": 1, "muon": -1}),
        "f_W2": ("gsm", {"muon_wnorm": 1, "muon": -1}, {"adamw": 1, "muon": -1}),
        "w_adapt": ("gsm", {"graft_s2": 1, "muon_wnorm": -1}, {"adamw": 1, "muon": -1}),
        "f_S2_tuned": ("gsm", {"S2_at_B_tuned_aux": 1, "B_tuned": -1}, {"A_tuned": 1, "B_tuned": -1}),
    }
    if ro1["forgetting_readable"]:
        spec["f_S2_forget"] = ("cs", {"muon": 1, "graft_s2": -1}, {"muon": 1, "adamw": -1})
        spec["f_W2_forget"] = ("cs", {"muon": 1, "muon_wnorm": -1}, {"muon": 1, "adamw": -1})
    point, cis, sens = compute_readings(G, Gf, G8, F, spec)
    labels = {}
    if "f_S2" in point:
        tuned_ok = (not s2_tuned_exists) or ("f_S2_tuned" in point and point["f_S2_tuned"] >= 0.5 and lo_of(cis, "f_S2_tuned") > 0)
        s2_sens_ok = all(v >= 0.4 for v in sens["f_S2"].values())
        if point["f_S2"] >= 0.7 and lo_of(cis, "f_S2") > 0.4 and tuned_ok and s2_sens_ok:
            labels["static_rule"] = "static_rule_holds"
            if hi_of(cis, "s_dyn") < 0.3:
                labels["dynamics"] = "static_suffices"
            elif point["s_dyn"] >= 0.3 and lo_of(cis, "s_dyn") > 0:
                labels["dynamics"] = "dynamic_needed"
            else:
                labels["dynamics"] = "mixed"
        elif point["f_S2"] <= 0.3 and hi_of(cis, "f_S2") < 0.6:
            labels["static_rule"] = "static_rule_fails"
            labels["dynamics"] = "dynamic_needed" if (point["s_dyn"] >= 0.3 and lo_of(cis, "s_dyn") > 0) else "mixed"
        else:
            labels["static_rule"] = "inconclusive"
            labels["dynamics"] = "dynamic_needed" if (point["s_dyn"] >= 0.3 and lo_of(cis, "s_dyn") > 0) else "mixed"
    if "w_adapt" in point and "f_W2" in point:
        if point["w_adapt"] >= 0.3 and lo_of(cis, "w_adapt") > 0 and all(v > 0 for v in sens["w_adapt"].values()):
            labels["gradient_vs_weight"] = "gradient_adaptive"
        elif point["f_W2"] >= 0.7 and lo_of(cis, "f_W2") > 0.4 and hi_of(cis, "w_adapt") < 0.3 and all(v >= 0.4 for v in sens["f_W2"].values()):
            labels["gradient_vs_weight"] = "weight_scale"
        else:
            labels["gradient_vs_weight"] = "mixed"
    arm_grids = {
        "A": ("adamw", jsonf(os.path.join(out, "gate.json"))["grids"]["adamw"], AUX_MAIN),
        "B": ("muon", jsonf(os.path.join(out, "gate.json"))["grids"]["muon"], AUX_MAIN),
        "C": ("graft_c", grid(out, "graft_c"), AUX_MAIN),
        "S2": ("graft_s2", stage2_grid(out, "graft_s2"), AUX_MAIN),
        "W2": ("muon_wnorm", stage2_grid(out, "muon_wnorm"), AUX_MAIN),
    }
    pareto = pareto_compare(out, arm_grids, [("S2", "B"), ("S2", "A"), ("S2", "C"), ("W2", "B")])
    spearman = s2_spearman(out, p_s2[0]) if not void["s2"] else None
    wd_res = read_wd(out, seeds, "h1")
    res = {"path": "h1", "seeds": seeds, "rho": {"adamw": rho_value(out, "adamw"), "muon": rho_value(out, "muon")},
           "grids": {"graft_s2": stage2_grid(out, "graft_s2"), "muon_wnorm": stage2_grid(out, "muon_wnorm")},
           "void": void, "point": point, "ci95": cis, "sensitivity": sens, "labels": labels,
           "s2_spearman_vs_wnorm": spearman, "pareto": pareto, "wd": wd_res, "arms": info}
    json.dump(res, open(os.path.join(out, "stage2_h1_readout.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("path", "labels", "point", "ci95", "s2_spearman_vs_wnorm", "pareto")}, indent=1))
    print("WD:", json.dumps({k: wd_res[k] for k in ("label", "gap_wd_status", "point", "ci95") if k in wd_res}, indent=1))


def read_h0(out):
    g = jsonf(os.path.join(out, "gate.json"))
    n = gate_seed_plan(g)["n_seeds"]
    seeds = list(range(n))
    p_ce = best_stage2_lr(out, "graft_c_ema")
    p_dn = best_stage2_lr(out, "graft_d_nest")
    cells = {a: (a, best_lr(out, a)[0], AUX_MAIN, 0.0) for a in ("adamw", "muon", "graft_c", "graft_d")}
    void = []
    for key, arm, pick_res in (("graft_c_ema", "graft_c_ema", p_ce), ("graft_d_nest", "graft_d_nest", p_dn)):
        if pick_res[2] or pick_res[0] is None:
            void.append(f"{arm}: DEV-best at grid edge or all diverged")
        else:
            cells[key] = (arm, pick_res[0], AUX_MAIN, 0.0)
    for name, (arm, lr, aux, wd) in cells.items():
        for s in seeds:
            if diverged(run_dir(out, arm, lr, aux, s, matrix_wd=wd)):
                void.append(f"diverged {run_dir(out, arm, lr, aux, s, matrix_wd=wd)}")
    wd_res = read_wd(out, seeds, "h0")
    if void:
        res = {"path": "h0", "seeds": seeds, "label": "mixed", "void": void, "wd": wd_res}
        json.dump(res, open(os.path.join(out, "stage2_h0_readout.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        return
    G, Gf, G8, CS, info = load_spec(out, cells, seeds)
    for name in cells:
        if min(info[name]["parse_rate_strict"]) < 0.95:
            void.append(f"{name}: strict parse < 0.95")
    if void:
        res = {"path": "h0", "seeds": seeds, "label": "mixed", "void": void, "arms": info, "wd": wd_res}
        json.dump(res, open(os.path.join(out, "stage2_h0_readout.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        return
    base_cs = cs(os.path.join(out, "base"))
    F = {k: {t: 100 * (base_cs[t][None, :] - np.stack([CS[k][s][t] for s in range(len(seeds))])) for t in TASKS} for k in cells}
    spec = {
        "o_Cp": ("gsm", {"adamw": 1, "graft_c_ema": -1}, {"adamw": 1, "muon": -1}),
        "o_Dp": ("gsm", {"graft_d_nest": 1, "muon": -1}, {"adamw": 1, "muon": -1}),
        "m_C": ("gsm", {"graft_c_ema": 1, "graft_c": -1}, {"adamw": 1, "muon": -1}),
        "m_D": ("gsm", {"graft_d": 1, "graft_d_nest": -1}, {"adamw": 1, "muon": -1}),
    }
    point, cis, sens = compute_readings(G, Gf, G8, F, spec)
    if (point["o_Cp"] >= 0.7 and lo_of(cis, "o_Cp") > 0.4 and point["o_Dp"] >= 0.5 and lo_of(cis, "o_Dp") > 0.2
            and all(v >= 0.4 for v in sens["o_Cp"].values()) and all(v >= 0.2 for v in sens["o_Dp"].values())):
        lbl = "orthogonalization"
    elif (point["o_Cp"] <= 0.3 and hi_of(cis, "o_Cp") < 0.6 and point["o_Dp"] <= 0.3 and hi_of(cis, "o_Dp") < 0.6
          and all(v <= 0.6 for v in sens["o_Cp"].values()) and all(v <= 0.6 for v in sens["o_Dp"].values())):
        lbl = "momentum_rule"
    else:
        lbl = "mixed"
    arm_grids = {
        "C": ("graft_c", grid(out, "graft_c"), AUX_MAIN),
        "Cp": ("graft_c_ema", stage2_grid(out, "graft_c_ema"), AUX_MAIN),
        "D": ("graft_d", grid(out, "graft_d"), AUX_MAIN),
        "Dp": ("graft_d_nest", stage2_grid(out, "graft_d_nest"), AUX_MAIN),
    }
    pareto = pareto_compare(out, arm_grids, [("Cp", "C"), ("Dp", "D")])
    res = {"path": "h0", "seeds": seeds, "grids": {"graft_c_ema": stage2_grid(out, "graft_c_ema"), "graft_d_nest": stage2_grid(out, "graft_d_nest")},
           "point": point, "ci95": cis, "sensitivity": sens, "label": lbl, "pareto": pareto, "wd": wd_res, "arms": info, "void": void}
    json.dump(res, open(os.path.join(out, "stage2_h0_readout.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("path", "label", "point", "ci95", "pareto")}, indent=1))


def read_g(out):
    g = jsonf(os.path.join(out, "gate.json"))
    seeds = g["seeds"]
    aux = g1_aux(out)
    p_c, p_d = best_g1_lr(out, "graft_c"), best_g1_lr(out, "graft_d")
    cells = {
        "A_tuned": (*tuple(g["cells"]["A_tuned"]), 0.0),
        "B_tuned": (*tuple(g["cells"]["B_tuned"]), 0.0),
    }
    void = []
    for name, arm, pr in (("graft_c", "graft_c", p_c), ("graft_d", "graft_d", p_d)):
        if pr[2] or pr[0] is None:
            void.append(f"{arm}: DEV-best at grid edge or all diverged")
        else:
            cells[name] = (arm, pr[0], aux, 0.0)
    for name, (arm, lr, ax, wd) in cells.items():
        for s in seeds:
            if diverged(run_dir(out, arm, lr, ax, s, matrix_wd=wd)):
                void.append(f"diverged {run_dir(out, arm, lr, ax, s, matrix_wd=wd)}")
    if void:
        res = {"path": "g", "seeds": seeds, "label": "inconclusive", "void": void}
        json.dump(res, open(os.path.join(out, "stage2_g_readout.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        return
    G, Gf, G8, CS, info = load_spec(out, cells, seeds)
    floor_gsm = min(info["A_tuned"]["test_mean"], info["B_tuned"]["test_mean"]) - 2.0
    for name in ("graft_c", "graft_d"):
        if info[name]["test_mean"] < floor_gsm:
            void.append(f"{name}: learning_confounded ({info[name]['test_mean']:.2f} < {floor_gsm:.2f})")
        if min(info[name]["parse_rate_strict"]) < 0.95:
            void.append(f"{name}: strict parse < 0.95")
    if void:
        res = {"path": "g", "seeds": seeds, "label": "learning_confounded", "void": void, "arms": info}
        json.dump(res, open(os.path.join(out, "stage2_g_readout.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        return
    base_cs = cs(os.path.join(out, "base"))
    F = {k: {t: 100 * (base_cs[t][None, :] - np.stack([CS[k][s][t] for s in range(len(seeds))])) for t in TASKS} for k in cells}
    spec = {
        "f_C_F": ("cs", {"B_tuned": 1, "graft_c": -1}, {"B_tuned": 1, "A_tuned": -1}),
        "r_D_F": ("cs", {"graft_d": 1, "A_tuned": -1}, {"B_tuned": 1, "A_tuned": -1}),
        "forget_gap_tuned": ("cs", {"B_tuned": 1, "A_tuned": -1}, None),
    }
    point, cis, _ = compute_readings(G, Gf, G8, F, spec)
    if point["f_C_F"] >= 0.7 and lo_of(cis, "f_C_F") > 0.4 and point["r_D_F"] >= 0.5 and lo_of(cis, "r_D_F") > 0.2:
        lbl = "forgetting_magnitude"
    elif point["f_C_F"] <= 0.3 and hi_of(cis, "f_C_F") < 0.6 and point["r_D_F"] <= 0.3 and hi_of(cis, "r_D_F") < 0.6:
        lbl = "forgetting_geometry"
    else:
        lbl = "inconclusive"
    arm_grids = {
        "C": ("graft_c", g1_grid(out, "graft_c"), aux),
        "D": ("graft_d", g1_grid(out, "graft_d"), aux),
        "B_tuned": ("muon", g["grids"]["muon_tuned"], g["cells"]["B_tuned"][2]),
        "A_tuned": ("adamw", g["grids"]["adamw_tuned"], g["cells"]["A_tuned"][2]),
    }
    pareto = pareto_compare(out, arm_grids, [("C", "B_tuned"), ("D", "A_tuned")])
    res = {"path": "g", "seeds": seeds, "aux": aux, "grids": {"graft_c": g1_grid(out, "graft_c"), "graft_d": g1_grid(out, "graft_d")},
           "point": point, "ci95": cis, "label": lbl, "pareto": pareto, "arms": info, "void": void}
    json.dump(res, open(os.path.join(out, "stage2_g_readout.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("path", "label", "point", "ci95", "pareto")}, indent=1))


def main():
    out, mode = sys.argv[1], sys.argv[2]
    if mode == "auto":
        print(json.dumps(detect_path(out), indent=1))
        return
    {"h1": read_h1, "h0": read_h0, "g": read_g}[mode](out)


if __name__ == "__main__":
    main()
