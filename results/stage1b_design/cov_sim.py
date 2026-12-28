"""Coverage of the f_C = (C-B)/(A-B) 95% set: cycle-3 t-inversion (phase2-rev readout) vs frozen percentile-bootstrap inversion."""
import sys
import numpy as np
sys.path.insert(0, "/home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts")
import readout as R
N = 919
mu = {"adamw": 0.56, "muon": 0.50, "graft_c": 0.53}   # true f_C = 0.5, gap 6 points
f_true = (mu["graft_c"] - mu["muon"]) / (mu["adamw"] - mu["muon"])


def sim(rng, n, seed_sd, rho):
    u = rng.normal(0, 0.25, N)                       # shared cluster difficulty (cancels in paired differences)
    shared = rng.normal(0, seed_sd, n)               # per-seed effect shared by all arms (same data order)
    G = {}
    for a, m in mu.items():
        e = rho ** 0.5 * shared + (1 - rho) ** 0.5 * rng.normal(0, seed_sd, n)
        v = rng.normal(0, 0.12, N)                   # arm x cluster effect
        G[a] = m + e[:, None] + u[None, :] + v[None, :] + rng.normal(0, 0.17, (n, N))
    return G


def old_ci(rng, G, n, nboot):
    nums, dens = [], []
    for _ in range(nboot):
        ig, sp = rng.integers(0, N, N), rng.integers(0, n, n)
        x = {a: 100 * G[a][sp][:, ig].mean() for a in G}
        nums.append(x["graft_c"] - x["muon"])
        dens.append(x["adamw"] - x["muon"])
    return R.ratio_ci(nums, dens)


def new_ci(G):
    _, wn, wd = R.READINGS["f_C"]
    return R.ratio_t_ci(R.gsm_terms(G, wn), R.gsm_terms(G, wd))


def cover(ci):  # an unbounded set (None) is read as (-inf, inf) by the verdict rules, so it covers
    return ci is None or ci[0] <= f_true <= ci[1]


REGIMES = [tuple(map(float, r.split(':'))) for r in sys.argv[1].split(',')]
rng = np.random.default_rng(int(sys.argv[2]))
for n in (3, 5):
    for seed_sd, rho in REGIMES:
        new = [new_ci(sim(rng, n, seed_sd, rho)) for _ in range(600)]
        old = [old_ci(rng, sim(rng, n, seed_sd, rho), n, 1500) for _ in range(150)]
        cn = np.mean([cover(c) for c in new]); co = np.mean([cover(c) for c in old])
        wn = np.median([c[1] - c[0] for c in new if c is not None]) if any(c is not None for c in new) else float("nan")
        un = np.mean([c is None for c in new]); uo = np.mean([c is None for c in old])
        print(f"n={n} seed_sd={100*seed_sd:.1f}pt rho={rho}: new t-inversion coverage {cn:.3f} (600 reps, unbounded {un:.2f}, "
              f"median width {wn:.2f}) | old percentile-bootstrap coverage {co:.3f} (150 reps, unbounded {uo:.2f})", flush=True)
