# muon-step-graft (mgs): Stage 2 preregistration

Status: DRAFT for sv0, not frozen. Written 2026-12-27 21:00 EST (New York) by a bounded worker of `ar-02f22669` on branch
`TimeLovercc/stage2-dev` (from phase2-rev 6112883), CPU only, before any Stage 1 GPU number exists. It expands
`prereg/stage1_prereg.md` section 10 and the gate-failure branch of its section 5.9. Code: the four new arms and the explicit
matrix weight decay in `scripts/optim_graft.py`, `train.py --matrix_wd`, CPU evidence in `results/stage2_design/`
(section 8). Readout and runner wiring do not exist yet (section 9).

## 0. Keys and what opens which path

Stage 1 writes two final labels: `gate.json` `cause` (Stage 1a) and `readout_seeds<n>.json` `verdict` (Stage 1b).

| Stage 1 result | Stage 2 path |
|---|---|
| verdict `magnitude_supported` (tuned-aux check holds or identical cells), any allocation sub-verdict | H1 (section 3) |
| verdict `magnitude_refuted_geometry` | H0 (section 4) |
| cause TUNED_AUX_ONLY_FAIL, REVERSED, NO_GAP, UNDERPOWERED_* | G (section 5) |
| verdict `inconclusive` or `magnitude_supported_equal_aux_only`; cause SEARCH_INCOMPLETE or CAP_STOP; Stage 1b early stop (exit 7) | no Stage 2 path: reported to sv0; any follow-up needs its own prereg |

## 1. Shared rules (all paths)

Everything not named here is Stage 1's: data and order per seed, schedule (warmup 94 steps, cosine to 0, 3,125 steps of 32),
fp32 master weights with bf16 autocast, full fine-tuning, rulers (GSM8K + GSM-Plus clusters, strict parse; five commonsense
tasks, acc_norm), DEV 400 / TEST 919 clusters, divergence handling, the t interval with Welch-Satterthwaite df over seed and
unit variance, Fieller-type ratio sets on tau in [-3, 4], sensitivity rows (flexible parse, GSM8K questions only, seeds after 0),
blinding and independent recomputation.

- Aux group: AdamW 0.9/0.999, eps 1e-8, wd 0, lr `AUX_MAIN = 1e-5` unless a cell names the gate's tuned aux lr.
- lr choice: DEV, seed 0, first maximum among non-diverged runs, one registered edge extension, a grid with every run diverged
  gets one level below its low edge; a DEV-best still at an edge (or none) voids every reading that uses that arm.
- Seeds: n = Stage 1b's seed count on that base (3 or 5); seeds 0..n-1 at each arm's DEV-best lr.
- Reuse: Stage 1 runs of existing arms (matrix_wd 0) enter Stage 2 readings unchanged. Precheck step 5 shows those arms'
  updates and logged statistics bit-identical to the Stage 1 frozen optimizer (sha256 4486f1b1...); readout must accept the
  Stage 1 code_sha for them and the Stage 2 frozen code_sha for every new run.
- A diverged run at a selected cell, or strict parse < 0.95, voids the readings that use that cell.
- Symbols: t_job = Stage A's measured card-h per olmo2-1b job (train + both evals), planning value 0.95; t3 = the same for
  smollm3-3b, planning value 2.4 (2.08x parameters, +30 % activation recompute, larger evals), replaced by its smoke/Stage A
  measurement; L = lattice length (3-8 levels under the Stage 1b rule). "Typical" = L 4, n 3; "worst" = L 8, n 5.

## 2. New update rules (exact)

Per block matrix l, step t, gradient G; u_adam, u_muon and the momentum rules exactly as Stage 1 section 1 (Adam b1 0.9, b2
0.999, eps 1e-8; Muon M = 0.95 M + G, N = G + 0.95 M, u_muon = 0.2 sqrt(max(m, n)) NS5(N)).

| arm (code name) | update | optimizer state |
|---|---|---|
| S2 `graft_s2` | steps 1-300 exactly C; m_l = mean over steps 201-300 of ‖u_adam,l‖/‖u_muon,l‖; at step 300 the AdamW moments are freed; from step 301 dW = -lr_t m_l u_muon,l | C's until 300, Muon's after |
| W2 `muon_wnorm` | dW = -lr_t ‖W_l‖_F u_muon,l / ‖u_muon,l‖_F, ‖W_l‖_F before the update: every matrix moves by the same relative step lr_t | Muon's |
| C' `graft_c_ema` | C with Muon's map on Adam's momentum: u' = 0.2 sqrt(max(m,n)) NS5(m_hat), m_hat = AdamW's bias-corrected b1 0.9 EMA; dW = -lr_t ‖u_adam,l‖ u'/‖u'‖ | AdamW's (no Muon buffer) |
| D' `graft_d_nest` | D with AdamW's map on Muon's momentum: n_hat = (1-0.95)(G + 0.95 M/(1-0.95^t)) (Muon's Nesterov vector, buffer bias-corrected, EMA units: the NAdam form), v_hat as AdamW; u' = n_hat/(sqrt(v_hat)+eps); dW = -lr_t ‖u_muon,l‖ u'/‖u'‖ | Muon buffer + v |
| wd cells of A, B, C | the arm's rule plus decoupled decay on matrices only: W <- (1 - lr_t 0.1) W - lr_t u (aux group never decays) | the arm's |

S2's window lies after warmup (step 94) with second moments past 200 steps, which Stage 1's S lacked. W2's free scale: exactly
one scalar, its lr, chosen on DEV like every arm; no per-matrix, per-type or per-layer constant and nothing measured from AdamW
enters its update, so it cannot act as a tuned per-matrix rule. Its lr is in relative-step units and gets its own lattice
(section 3.1). Decay size, for the record: lambda sum_t lr_t = 0.1 x lr x 1,563 shrinks W by 0.3 % at lr 2e-5 and 1.6 % at
1e-4, so the wd cells answer the reviewer question (both bases were pretrained with wd 0.1) and are not expected to move much.

## 3. Path H1: per-matrix magnitude carries the gap

### 3.1 Round H1-1 (olmo2-1b, math): S2 and W2

- S2: lattice of C (factor 2 through b_A, spanning min(b_A, b_B)/2 .. max(b_A, b_B) 2), AUX_MAIN, one extension, seeds 1..n-1.
- W2: rho_X = median over logged steps 100-1500 of `matrix_rel_step / (lr_matrix / lr)` in the seed-0 DEV-best Stage 1 run of
  arm X (X = A, B), rounded to 3 significant digits; W2's lattice is rho_A 2^k spanning min(rho_A, rho_B)/2 .. max(rho_A,
  rho_B) 2 (at lr = rho_A W2 has A's aggregate relative step); AUX_MAIN, one extension, seeds 1..n-1. rho only places the grid.
- S2_at_B_tuned_aux: when the gate's tuned cells differ and B_tuned's aux is not AUX_MAIN, S2 at its DEV-best lr and B_tuned's
  aux, seeds 0..n-1 (as C_at_B_tuned_aux).
- Reused: A, B, C, E cells and their seed-0 sweeps from Stage 1b.

Readings (GSM8K TEST strict, ratios over A - B):
f_S2 = (S2-B)/(A-B), s_dyn = (C-S2)/(A-B), f_W2 = (W2-B)/(A-B), w_adapt = (S2-W2)/(A-B),
f_S2_tuned = (S2_at_B_tuned_aux - B_tuned)/(A_tuned - B_tuned).

| label | rule (point and 95 % set) |
|---|---|
| `static_rule_holds` | f_S2 >= 0.7, lo > 0.4; and f_S2_tuned >= 0.5, lo > 0 when that cell exists |
| `static_rule_fails` | f_S2 <= 0.3, hi < 0.6 |
| `static_suffices` | static_rule_holds and hi(s_dyn) < 0.3 |
| `dynamic_needed` | s_dyn >= 0.3, lo > 0 |
| `gradient_adaptive` | w_adapt >= 0.3, lo > 0 |
| `weight_scale` | f_W2 >= 0.7, lo > 0.4, hi(w_adapt) < 0.3 |

Otherwise each pair is `inconclusive` / `mixed`. Sensitivity: a holds/suffices label needs f_S2 >= 0.4, gradient_adaptive
needs w_adapt > 0, weight_scale needs f_W2 >= 0.4 in all three rows, else inconclusive. Forgetting: the same readings on F only
when Stage 1b found F_B - F_A >= 1.0 with CI low > 0. Descriptive: Spearman correlation of S2's m_l with ‖W_l‖_F (logged at step 250).
Claim map: "a static per-matrix multiplier measured after warmup recovers most of the gap at Muon's memory" needs
static_rule_holds; "the multiplier must come from gradient statistics, not weight scale" needs gradient_adaptive.

Runs 2(L+n) + n = 17 typical (16.2 card-h), 31 worst (29.5 card-h).

### 3.2 Round WD (shared with H0): weight decay 0.1 on A, B, C

Each of A, B, C at matrix_wd 0.1 over {b/2, b, 2b} of its Stage 1b DEV-best (seed 0, AUX_MAIN), one extension, seeds 1..n-1 at
its wd DEV-best. Readings: delta_X = X_wd - X (paired by seed), gap_wd = A_wd - B_wd with the gate's status rule (pass / no_gap /
reversed / underpowered), f_C_wd = (C_wd - B_wd)/(A_wd - B_wd).
H1 labels: `wd_robust` = gap_wd pass and f_C_wd >= 0.5, lo > 0; `wd_removes_gap` = gap_wd no_gap or reversed; else
`wd_inconclusive`. (H0: `wd_robust` = gap_wd pass and f_C_wd <= 0.3, hi < 0.6.)
Runs 3(n+3) = 18 typical (17.1 card-h), 24 worst (22.8 card-h).

### 3.3 Round H1-2 (smollm3-3b): A, B, C, E, S2

Prerequisite: smollm3-3b's own Stage 1a gate PASS under stage1_prereg (26 runs on the path without extensions, 26 t3 = 62.4
card-h at t3 2.4: over 50, so that round goes to the user) and the smollm3-base memory changes merged before the Stage 2 freeze.
C, E, S2 each on {r/2, r, 2r} b_A3, b_A3 = smollm3's A DEV-best and r = (that arm's DEV-best)/b_A on olmo2-1b (a power of 2),
AUX_MAIN, one extension, seeds 1..n3-1 (n3 from smollm3's seed plan); A, B seeds beyond its gate's. S2 is dropped here if H1-1
gave static_rule_fails. Readings with Stage 1b bands: f_C (`replicates` = f_C >= 0.7, lo > 0.4; D is not run, so the full 2x2
verdict is not replicated), a_CE / f_E sub-verdict, f_S2 with the H1-1 labels.
Runs 3(n3+3) + 2(n3 - n_g3) = 18 at n3 3 (18 t3 = 43.2 card-h); 28 at n3 5, n_g3 3 (67.2 card-h), which goes to the user before sv1;
splitting one round into several READYs never avoids the 50 card-h line.

### 3.4 Round H1-3 (olmo2-1b, non-math task): A, B, C

Task: code instruction tuning. Training: a fixed 100,000-example subset (seeded shuffle, examples <= 1,024 tokens) of
Magicoder-Evol-Instruct-110K (ise-uiuc, arXiv:2312.02120), same prompt template, loss on the response, 3,125 steps of 32.
Ruler: EvalPlus HumanEval+ (164) and MBPP+ (378) (arXiv:2305.01210), greedy, pass@1 = base and plus tests both pass, sandboxed
execution without network; 542 problems split by a fixed permutation into 142 DEV / 400 TEST. Forgetting ruler unchanged.
Dataset ids, revisions and hashes are pinned in that round's CPU precheck (nothing has been downloaded).
Premise (equal aux only, a stated limitation; no aux sweep): A and B over Stage 1's 5-level matrix grids, seed 0, extensions,
seeds 1-2 at the DEV-best cells; the gate's equal_aux status rule on TEST problems. Expected cluster-term half-width alone is
about +-4 points (400 binary problems), so only a gap of about 4.5 points or more can pass. If it passes: n_c from the seed plan,
C on its Stage 1b lattice, seeds 1..n_c-1; reading f_C (`replicates` f_C >= 0.7, lo > 0.4; `does_not_replicate` f_C <= 0.3,
hi < 0.6). If not: the premise status is the result and C is not trained.
Runs 12 + 4 + 2(n_c-3) + (L + n_c) = 23 typical (21.9 card-h), 33 worst (31.4 card-h).

## 4. Path H0: update geometry carries the gap

### 4.1 Round H0-1 (olmo2-1b, math): momentum-matched C', D'

C' on C's lattice (through b_A), D' on D's lattice (through b_B), Stage 1b rule, AUX_MAIN, one extension each, seeds 1..n-1.
Magnitude is held by the graft, so C' differs from A only in the direction map (orthogonalized vs coordinatewise; same momentum
and same per-matrix norm), and D' differs from B only in the map (same Nesterov momentum and norm).
Readings: o_C' = (A-C')/(A-B), o_D' = (D'-B)/(A-B); reported: m_C = (C'-C)/(A-B), m_D = (D-D')/(A-B) (momentum shares).

| label | rule |
|---|---|
| `orthogonalization` | o_C' >= 0.7, lo > 0.4 and o_D' >= 0.5, lo > 0.2 |
| `momentum_rule` | o_C' <= 0.3, hi < 0.6 and o_D' <= 0.3, hi < 0.6 |

Otherwise `mixed`. Sensitivity rows as Stage 1b (orthogonalization needs o_C' >= 0.4 and o_D' >= 0.2, momentum_rule o_C' <= 0.6
and o_D' <= 0.6, in all three). Runs 2(L+n) = 14 typical (13.3 card-h), 26 worst (24.7 card-h).
Round WD of section 3.2 with the H0 labels.

### 4.2 Rounds H0-2 and H0-3

H0-2 (smollm3-3b, after its gate as in 3.3): C and D on the ratio-centred 3-level lattices of 3.3, seeds 1..n3-1; Stage 1b's
primary verdict replicated as is. Runs 2(n3+3) + 2(n3 - n_g3) = 12 (28.8 card-h) to 20 (48.0 card-h).
H0-3 (code task as 3.4): A, B, C and D (the geometry verdict needs D ~ A); Stage 1b's primary verdict on TEST problems. Runs
16 + 2(n_c-3) + 2(L + n_c) = 30 typical (28.5 card-h), 46 worst (43.7 card-h).

## 5. Path G: the gate failed (stage1_prereg 5.9)

1. CPU: `readout.py negative` writes `gate_negative_report.json` (registered in Stage 1).
2. Forgetting-led round G-1, only if `forgetting_led_followup_allowed` (tuned-aux forgetting gap F_B - F_A >= 2.0 points, CI low
   > 0). C and D at aux = B_tuned's aux lr, on the Stage 1b lattices with b_A := A_tuned's and b_B := B_tuned's matrix lr, seed
   0, one extension, seeds 1..n_g-1 at DEV-best (n_g = the gate's seed count). lrs are chosen on DEV GSM (learning); forgetting
   never selects anything.
   Readings on F (commonsense, item-level variance as Stage 1b): f_C^F = (F_B_tuned - F_C)/(F_B_tuned - F_A_tuned),
   r_D^F = (F_D - F_A_tuned)/(F_B_tuned - F_A_tuned). Learning guard: an arm whose GSM TEST accuracy is below
   min(A_tuned, B_tuned) - 2.0 points voids its readings (`learning_confounded`).
   Labels: `forgetting_magnitude` f_C^F >= 0.7, lo > 0.4 and r_D^F >= 0.5, lo > 0.2; `forgetting_geometry` f_C^F <= 0.3,
   hi < 0.6 and r_D^F <= 0.3, hi < 0.6; else inconclusive. The Pareto comparisons C vs B_tuned and D vs A_tuned (section 6)
   are reported beside them. Limitation: when A_tuned's aux differs from B_tuned's, r_D^F mixes an aux difference (as
   f_C_tuned does in Stage 1b).
   Runs 2(L + n_g) = 14 typical (13.3 card-h), 26 worst (24.7 card-h).
3. Otherwise no Stage 2 GPU work on this base; the next base of stage1_prereg section 3 needs its own READY.

## 6. Pareto-front protocol (learning vs forgetting)

- Points: every non-diverged seed-0 run of an arm on its DEV-chosen lr grid (extensions included) at the reading's aux lr;
  x = TEST accuracy (points), y = forgetting F (points; lower is better).
- Front: the arm's points not dominated by another of its points (x >= and y <=, one strict), piecewise linear in x.
- Pair statistic dF(X, Y) = mean over x in the shared range [max(xmin_X, xmin_Y), min(xmax_X, xmax_Y)], 0.25-point steps, of
  F_X(x) - F_Y(x); negative = X forgets less at equal learning. An empty shared range is reported as `disjoint` with both ranges.
- Interval: 2,000 resamples of TEST units and of commonsense items per task, the same draw for every arm, fronts rebuilt per
  draw, 95 % percentile interval. Seed variance is not in it (fronts are seed-0 only); every report says so.
- Labels: `X_below_Y` dF <= -1.0 and CI high < 0; `X_above_Y` dF >= 1.0 and CI low > 0; else `overlapping`.
- Pairs: H1-1 S2 vs B, S2 vs A, S2 vs C, W2 vs B; H0-1 C' vs C, D' vs D; G-1 as in section 5. Fronts never choose an lr and
  never enter a primary label; a practical-rule statement may add "and its front lies below B's" only under `S2_below_B`.

## 7. Compute and rounds (G6)

Each round has its own READY/GO through sv1; its READY prints the lattices, run count and card-h at the measured t_job (or t3)
and sets CAP from it; a projection over 50 card-h goes to the user first. Stage 1 governance (window, guards, STOP, ledger,
GPU_RELEASE, never GPU 0, 3-card cap) is unchanged.

| round | path | base / task | runs | typical | worst |
|---|---|---|---|---|---|
| H1-1 | H1 | olmo2-1b math | 2(L+n) + n | 17 = 16.2 card-h | 31 = 29.5 |
| WD | H1, H0 | olmo2-1b math | 3(n+3) | 18 = 17.1 | 24 = 22.8 |
| H1-2 | H1 | smollm3-3b math | 3(n3+3) + 2(n3-n_g3) | 18 = 43.2 (t3 2.4) | 28 = 67.2, to the user |
| H1-3 | H1 | olmo2-1b code | 16 + 2(n_c-3) + L + n_c | 23 = 21.9 | 33 = 31.4 |
| H0-1 | H0 | olmo2-1b math | 2(L+n) | 14 = 13.3 | 26 = 24.7 |
| H0-2 | H0 | smollm3-3b math | 2(n3+3) + 2(n3-n_g3) | 12 = 28.8 | 20 = 48.0 |
| H0-3 | H0 | olmo2-1b code | 16 + 2(n_c-3) + 2(L + n_c) | 30 = 28.5 | 46 = 43.7 |
| G-1 | G | olmo2-1b math | 2(L+n_g) | 14 = 13.3 | 26 = 24.7 |

Card-h = runs x t_job (0.95) unless marked t3. Inside 50 per round: every round's worst case except H1-2 at n3 = 5, which goes
to the user (a round is never split to stay under 50). H1-1 + WD go as one READY when their summed projection is <= 50 (typical 35 runs = 33.3),
else two (worst 55 runs = 52.3); H0-1 + WD always fit (worst 50 runs = 47.5). Outside Stage 2's rounds and above 50: the
smollm3-3b Stage 1a gate (62.4 card-h at t3 2.4). Not in this draft: the LoRA remedy of arXiv:2605.10468 and a larger scale
named in stage1_prereg section 10 (both need their own training path), and the matched-pretraining switching design.

## 8. CPU evidence on this branch (`results/stage2_design/`)

`scripts/precheck.py` (steps 1-3 as Stage 1, extended to all ten arms in step 3) adds: step 4, every arm against an independent
re-implementation over 4 steps of fixed non-collinear gradients on a square, a tall and a wide matrix, relative error < 1e-5 per
step, with S (window 2-3) and S2 (window 1-2, different on purpose) freezing and freeing their AdamW moments, and A, B, C at
matrix_wd 0.1 against the reference with decoupled decay (error against the reference without decay recorded, must exceed
1e-4); step 5, the six Stage 1 arms of this code (matrix_wd 0) against the Stage 1 frozen `optim_graft.py` loaded from git
(6112883, sha256 checked): parameters after every step and logged statistics equal on the fixed gradients (4 steps) and on 3
steps of the shrunken real-config OLMo-2 model. Numbers: `precheck_report.json`, call line: `precheck_call.txt`.

## 9. Missing before any Stage 2 GPU job

Readout modes for sections 3-6 (readings, labels, rho and the W2 lattice, ratio-centred smollm3 lattices, Pareto statistic,
accepting the Stage 1 code_sha for reused existing-arm runs, matrix_wd in run names or a separate outputs dir per wd);
queue_runner phases and launcher modes per round (smoke steps for the new arms: S2 needs 310 steps; wd plumbing beyond the
explicit `--matrix_wd 0` now passed at Stage 1's two call sites); the smollm3-base memory changes merged; the code task's data
builder, sandboxed EvalPlus evaluation and its precheck; a GPU smoke of the four new arms (memory below 88,000 MiB, mechanism
check); sv0 review; a Stage 2 freeze (new manifest; GPU stages refuse a tree that differs from it).
