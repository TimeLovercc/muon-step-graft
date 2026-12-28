# muon-step-graft (mgs): Stage 1 preregistration

Status: DRAFT for sv0's check (sv0 gates G0-G6, 2026-12-27 18:09 EST). Written by the Auto Run main session `ar-02f22669`
(cycle 1) on 2026-12-27, New York time. Frozen when `prereg/frozen_manifest.json` is committed next to this file; from then on
every GPU stage refuses to start unless `sha256(scripts/*.py)` equals that manifest, and every run used by a reading must carry
the manifest's train-level `code_sha`. No GPU number exists for this project at the time of writing.

Code: `scripts/` (hardened from `pilot_seed/`, which stays byte-identical as the archived reference), launcher
`bash/run_stage1.sh`, readout `scripts/readout.py`. Red-team inputs: `tasks/critiques/c1_codex.md` (Codex, read-only) and
`tasks/critiques/c1_literature.md` (verified literature).

## 0. Authority and scope (G0)

The user approved the project at 2026-12-27 18:00 EST (Antigravity 90ac4e15, read by sv0). No paper drafting is approved; no
`paper/` directory exists. Priority is below the ACL tier-0 runs: a card is taken only when no tier-0 READY waits, and runs yield
at clean boundaries (STOP file, segment boundaries).

Claim scope of Stage 1: a controlled diagnosis on one AdamW-pretrained checkpoint at a time of where the residual
AdamW-vs-Muon fine-tuning gap lives, under online norm exchange between the two update rules. Stage 1 does not by itself show
that the gap is caused by the pretraining optimizer (that needs matched AdamW/Muon pretraining histories, Stage 2, section 10).

## 1. Hypotheses and arms

All arms share data, data order per seed, schedule (warmup 3 %, cosine to 0, one epoch of 3,125 steps of 32 examples),
loss-bearing tokens (identical examples, identical masks: the token budget is matched by construction), full fine-tuning (no
adapter), fp32 master weights with bf16 autocast, zero weight decay, and one auxiliary AdamW group (embeddings, LM head, norms,
biases; betas 0.9/0.999, eps 1e-8) at one frozen lr `AUX_MAIN = 1e-5` unless a reading says otherwise. Matrix group = every 2D
weight inside the decoder blocks.

Per block matrix l at step t with gradient G (same gradient for every update rule an arm computes):
- u_adam = bias-corrected AdamW direction (b1 0.9, b2 0.999, eps 1e-8).
- u_muon = 0.2 sqrt(max(m, n)) NS5(G + 0.95 M), M = 0.95 M + G (Moonlight's RMS-matched Muon, as in Kimi's recommendation and
  arXiv:2605.10468).

| arm | update | role |
|---|---|---|
| A `adamw` | -lr u_adam | AdamW fine-tuning |
| B `muon` | -lr u_muon | RMS-matched Muon (Moonlight); the graft must beat this, not raw Muon (G3) |
| C `graft_c` | -lr ‖u_adam,l‖ u_muon,l / ‖u_muon,l‖ | Muon direction, AdamW per-matrix norm |
| D `graft_d` | -lr ‖u_muon,l‖ u_adam,l / ‖u_adam,l‖ | AdamW direction, Muon per-matrix norm (mirror) |
| E `graft_e` | -lr s_t u_muon,l, s_t = sqrt(Σ_l‖u_adam,l‖²)/sqrt(Σ_l‖u_muon,l‖²) | Muon direction and Muon's allocation, one scalar per step matching AdamW's aggregate norm |
| S `graft_s` | as C for steps 1-100; then -lr m_l u_muon,l with m_l = mean of ‖u_adam,l‖/‖u_muon,l‖ over steps 51-100, AdamW moments freed | static per-matrix multipliers |

Reference per-matrix step (G4, defined before any result): the step AdamW would give matrix l at step t is ‖lr_t u_adam,l‖_F,
computed from the arm's own gradient stream with the shared schedule lr_t; the relative step is that norm over ‖W_l‖_F before
the update. Arms C, D and E log ‖lr u_adam,l‖, ‖lr u_muon,l‖, the applied ‖lr u_l‖ and ‖W_l‖ for every matrix at step 1 and
every 250 steps; S logs the same during calibration and afterwards the applied norm and ‖W_l‖ (its AdamW moments no longer
exist), plus its frozen multipliers m_l (`static_mult.json`).

Decomposition of update rules. E differs from B only in the magnitude rule (one AdamW-derived scalar per step instead of
Moonlight's constant RMS); C differs from E only in how that magnitude is allocated across matrices; S differs from C in
freezing after step 100 both the per-matrix ratios and their time course (its per-matrix step is then constant up to lr_t,
with no AdamW-derived temporal factor), and its calibration window (steps 51-100) lies inside the 94-step warmup with
young second moments; S is therefore descriptive only, and a static-vs-dynamic split of the per-matrix effect, with
calibration after warmup, is a Stage 2 question (cycle 3). Each arm still chooses its own lr on DEV and computes its norms on its own gradient
history, so these are differences between update rules at each rule's best lr, not single-variable differences between realized
trajectories. The seed-0 sweeps also give C, E and S at identical lr values (shared AdamW-scale grid), reported descriptively.

- H1 (magnitude): the residual gap is carried by update magnitude. Prediction: f_C = (C-B)/(A-B) >= 0.7 and the mirror D keeps
  at least half of B's deficit, r_D = (A-D)/(A-B) >= 0.5.
  - H1-allocation (the per-matrix claim): a_CE = (C-E)/(A-B) >= 0.3, read as "AdamW's per-matrix norms (their static ratios
    and their time course together) beat one aggregate AdamW-norm scalar per step" (label per_matrix_norms). If instead E
    alone recovers (f_E >= 0.7, a_CE < 0.3), the magnitude effect is aggregate/temporal, not per-matrix, and the per-matrix
    claim is refuted.
- H0 (geometry): orthogonalized vs coordinatewise direction carries the gap. Prediction: C ~ B (f_C <= 0.3) and D ~ A (r_D <= 0.3).

"Direction" here includes each optimizer's momentum rule (Adam EMA b1 0.9 vs Muon 0.95 Nesterov); a geometry verdict is about the
whole direction rule, not orthogonalization alone.

## 2. Prior art the design faces (G3)

- Grafting as an operator is Agarwal et al. 2020 (https://arxiv.org/abs/2002.11803); the contribution here is the diagnosis.
- Moonlight (https://arxiv.org/abs/2502.16982) already sets Muon's per-matrix update RMS to a constant 0.2 to match AdamW; arm B
  is that variant. Difference tested here: C gives each matrix the norm AdamW's own update rule produces for it on the same
  batch (varying across matrices and steps with gradient statistics), against a constant RMS; E isolates the aggregate part.
- Can Muon Fine-tune Adam-Pretrained Models? (https://arxiv.org/abs/2605.10468): Llama-2-7B GSM8K 61.66 vs 57.37 after global-lr
  tuning; its code runs the auxiliary group at the Muon lr (`adamw_lr=learning_rate`, 5e-5 vs 1e-5) with b2 0.95, so its gap
  mixes an auxiliary-lr difference into the optimizer difference. No per-matrix matching.
- Bagai, Geiping, Orvieto, Does Muon's Pretraining Advantage Over Adam Survive Fine-Tuning? (NeurIPS 2026 OPT workshop,
  https://openreview.net/forum?id=GPYH0UPouD): on Qwen3-4B full fine-tuning the Muon deficit (0.113 NLL at default auxiliary
  lr) vanishes once the auxiliary lr is tuned. This is the most direct threat to the premise; the gate below includes their
  control (tuned_aux reading).
- The Ephemeral Cost of Switching Optimizers (https://arxiv.org/abs/2610.22650), Pretraining Data Scale Reverses the
  Muon-AdamW Fine-Tuning Gap (https://arxiv.org/abs/2611.03633), When Does Muon Help Agentic RL? (https://arxiv.org/abs/2607.16169,
  global update-RMS matching = our arm E's one-scalar control), OrScale (https://arxiv.org/abs/2605.07815) and ASM
  (https://arxiv.org/abs/2612.34357): per-matrix trust ratios for from-scratch pretraining only. None grafts per-matrix AdamW
  norms onto Muon directions (or the mirror) in pretrain-to-finetune switching (search 2025-12 to 2026-12, c1_literature.md).

## 3. Bases (G5): frozen order

Checked on Hugging Face 2026-12-27. Each base must be AdamW-pretrained by its own public report.

1. `olmo2-1b` = allenai/OLMo-2-0425-1B @ a1847dff (1.48B, 2025-04). AdamW and the full schedule are public (arXiv:2501.00656,
   App. B). Newest 1-2B base with a fully public AdamW recipe: Olmo 3 has no 1-4B base on HF. Download 5.94 GB into the HF
   cache on /data (260 GB free vs the 234.12 GB floor at 18:29 EST). Caveat: its Dolmino mid-training contains math data derived
   from GSM8K-train-style sources; this affects both arms equally and is reported.
2. `smollm3-3b` = HuggingFaceTB/SmolLM3-3B-Base @ d78a42f7 (2025-06), AdamW per its public report; second family and second
   size. Needs its own READY (memory check: ~60 GB states before activations).
3. `qwen2.5-1.5b` = Qwen/Qwen2.5-1.5B @ 8faed761, kept for comparability with the 2026 papers; its pretraining optimizer is not
   disclosed by the Qwen2.5 report (only secondary sources call it AdamW), so a result on it is labelled accordingly.

Not used: Qwen3/Qwen3.5 (optimizer undisclosed for Qwen3; Qwen3.5 is AdamW per arXiv:2608.30320 but its 2B base is a hybrid
gated-delta-net multimodal model with a 248k vocabulary), Olmo-3-7B (public recipe, cached, but 7B full fine-tuning needs
sharded training and about 5x the compute of a round; candidate for a scale round after Stage 1). Llama-2-7B only as a labelled
replication of arXiv:2605.10468. A scaling claim waits for at least two sizes.

Rule (G2): a base enters Stage 1b only if its gate passes. A failed gate is reported and the next base needs its own READY;
nothing is tuned on a base to make a gap appear.

## 4. Data and ruler

- Training: Can Muon's MetaMathQA 100k GSM subset, rebuilt by `scripts/build_subset.py`. Two hashes name the same file (sv0 W1):
  the line hash db17be91... (sha256 over newline-stripped lines, checked by `build_subset.py` and `precheck.py`) and the file
  sha256 0bee3ad9... (`frozen_manifest.json` data_sha, `train_summary.json` data_sha). Prompt
  `Q: {query}\nA: `, target = response before `\nThe answer is:` plus EOS, loss on target tokens only.
- Target ruler: each of the 1319 GSM8K test questions plus its 7 GSM-Plus perturbations (qintongli/GSM-Plus @ 3b708db5;
  `critical thinking` excluded, no numeric answer) form one cluster of 8 items. Greedy decoding, Can Muon's prompt, stop at
  `Q:`/EOS, 1024 new tokens. Primary score: strict `#### <n>`; integer gold needs equality, decimal or fraction gold a relative
  error <= 1e-3. Flexible last-number extraction and GSM8K-only scoring are sensitivity readings. A run's cluster score is its
  mean over the 8 items.
- Split: a fixed permutation (seed 20261227) puts 400 clusters in DEV (learning-rate choice only, seed 0) and 919 in TEST
  (registered readings only). GSM8K test is never used to choose anything that is then read on the same clusters.
- Forgetting ruler: ARC-c, ARC-e, HellaSwag, OBQA, PIQA, zero-shot lm-evaluation-harness 0.4.13 defaults, acc_norm; base minus
  run, averaged over tasks (points); per-task values reported.
- Every training run is evaluated on both rulers, then its model is deleted (`model_dropped.json`; kept_model_bytes = 0). This
  also gives the learning-forgetting Pareto set of every lr (descriptive).
- Divergence: a run whose loss or global gradient norm becomes non-finite stops before the optimizer step (`diverged.json`,
  exit 5). It scores nothing and is never selected; a diverged run at a selected cell (any seed) makes that reading
  inconclusive (gate: not passed) and is named in the readout.

## 5. Stage 1a: phenomenon gate (G2 StartCheck)

1. Matrix-lr sweep, seed 0, aux = 1e-5: A over {5e-6, 1e-5, 2e-5, 4e-5, 8e-5}, B over {1.25e-5, 2.5e-5, 5e-5, 1e-4, 2e-4}. A DEV-best at
   a grid edge adds one level (x2 or /2) beyond it, once.
2. Aux-lr sweep, seed 0, at each arm's DEV-best matrix lr: aux in {3e-6, 1e-5, 3e-5, 1e-4} (covers Can Muon's 5e-5 regime); edge
   adds one level (x or / sqrt 10), once.
3. One alternation (cycle 2 revision): if an arm's DEV-best aux is not 1e-5, its matrix lr is re-chosen at that aux over
   {b/2, b, 2b} (b = step-1 best; one registered edge extension). The tuned_aux cell is (re-chosen matrix lr, DEV-best aux).
   The aux lr is not re-swept after the alternation; joint optimality is not claimed.
4. Early stop: a DEV-best (matrix lr, aux lr, or re-chosen matrix lr) still at a grid edge after its extension can never pass
   the gate, so phase 1 stops at once (exit 7) and launches nothing more.
5. Seeds 1 and 2 at the equal_aux cell (both arms at aux 1e-5) and at the tuned_aux cell.
6. Readings (`readout.py gate`, TEST): gap = A - B (points). 95 % CI = gap +- t(0.975, df) sqrt(v_seed + v_clu), where v_seed is
   the variance over seeds of the paired per-seed gaps / n_seeds (seed s fixes the same data order in every arm), v_clu the
   variance over the 919 TEST clusters of the seed-averaged paired gap / 919, and df the Welch-Satterthwaite value (about 2
   when seed noise dominates, so three seeds with one outlier cannot pass). The paired cluster+seed bootstrap interval is
   reported beside it (cycle 2: the percentile bootstrap alone undercovers with 3 seeds).
   Status of each reading: pass (gap >= 2.0 and CI low > 0), reversed (CI high < 0), no_gap (CI high < 2.0), else
   underpowered. Gate PASS iff both equal_aux and tuned_aux are pass and no DEV-best is at a grid edge. Forgetting gap B - A is
   reported with its CI, not gating. DEV lr-choice stability (share of 1,000 DEV-cluster resamples picking the same matrix lr)
   is reported.
7. Registered extension, once: if the gate does not pass with seeds 0-2, no DEV-best is at an edge, neither reading is
   reversed or no_gap, and every reading that is not pass has a positive gap point estimate (sv0 C4: from a gap <= 0 at three
   seeds, passing at five is negligible), seeds 3 and 4 run at all four gate cells and `gate --seeds 0,1,2,3,4` is final. This
   adds seeds, never tunes.
   Calibration of the registered interval (sv0 W2, simulation on mmc 2026-12-27, 1,000 reps per cell, exact gap_reading math,
   binary items, 8 per cluster, 919 TEST clusters, per-arm seed sd 0-3.6 points): nominal 95 %, simulated coverage 0.92-0.996
   (conservative at seed sd <= 0.7 pt because item noise enters both variance terms; mildly anti-conservative, 0.92-0.95, at seed
   sd 1.4-3.6 pt); null probability that one reading ends pass, including the extension, 0.000-0.048; the gate needs both
   readings. Power per reading including the extension, true gap ~2 / ~3 / ~4.5 points: seed sd 0.7 pt 0.52 / 0.99 / 1.00;
   1.4 pt 0.48 / 0.90 / 1.00; 2.4 pt 0.31 / 0.65 / 0.92. Wrong no_gap at a true gap of ~2: 0.015-0.085. The interval is
   therefore not an exact 95 % CI, and a true 2-point gap is detected only about half the time.
   Outcome labels (sv0 W3), written to `gate.json` "cause" and quoted in the exit-7 message: PASS; SEARCH_INCOMPLETE (a DEV-best
   at a grid edge after its extension, or a diverged selected run; named); EXTENSION_PENDING (intermediate, seeds 3-4 follow;
   ahead of the next label since cycle 3, sv0 R2); TUNED_AUX_ONLY_FAIL (equal_aux passes, tuned_aux does not: a Bagai et al.
   replication); REVERSED; NO_GAP; UNDERPOWERED_NONPOSITIVE_GAP; UNDERPOWERED_AFTER_EXTENSION (first match in this order); and CAP_STOP
   (ledger cap, exit 4, gate unread). Every non-PASS outcome goes to sv0 before the next base is requested; only NO_GAP and
   REVERSED count as "no gap on this base".
8. Seeds for Stage 1b, fixed before any graft run: with se_g = sqrt(v_seed + v_clu) of the equal_aux reading at the gate's
   n_g seeds, the projected half-width of a ratio at f = 0.8 with n seeds is 1.96 se_g sqrt(n_g / n) sqrt(1 + 0.8^2) / gap;
   Stage 1b uses the smallest n in {3, 5} (at least n_g) with half-width <= 0.35, else 5 seeds labelled underpowered.
   Cycle 3 replaces the projection by readout.py `seed_plan` (section 6): t(0.975, df_n) instead of 1.96, and only the seed term
   scaled by n_g / n; phase 2 recomputes it from gate.json.
9. If the gate does not pass (cycle 4, fixed before any GPU number; agy critique `tasks/critiques/c4_agy.md`). For a final
   cause TUNED_AUX_ONLY_FAIL, REVERSED, NO_GAP or UNDERPOWERED_*, `readout.py negative` writes `gate_negative_report.json`:
   the equal-aux gap and the tuned-aux gap (TEST strict points, the t intervals of section 6), their paired difference
   (equal-aux gap - tuned-aux gap, same seeds), the forgetting gap F_B - F_A at both readings, and the aux lrs chosen. Reported
   claims, by cause: TUNED_AUX_ONLY_FAIL = a downstream replication of Bagai et al. on a second family (the AdamW->Muon
   fine-tuning deficit at equal aux lr and what remains after per-arm aux tuning, with the reduction's interval); NO_GAP or
   REVERSED = no deficit on this base under either reading; UNDERPOWERED_* = no claim beyond the intervals. A forgetting-led
   follow-up (the graft arms judged on forgetting instead of GSM8K) may be proposed to sv0 only if the tuned-aux forgetting gap
   is >= 2.0 points with CI low > 0 (`forgetting_led_followup_allowed`); otherwise the next base of section 3 needs its own
   READY. Nothing is re-tuned on this base to make a gap appear.

Limitation: lr and aux lr are tuned coordinate-wise with one alternation, not jointly.

If the gate fails: no graft run on that base; the result (including a tuned_aux-only failure, which would replicate Bagai et
al. on a second family) is reported to sv0 and the user, and the next base needs its own READY.

## 6. Stage 1b: 2x2 plus controls (only after PASS)

Revised in cycle 3 (2026-12-27, before any GPU number; agy critique `tasks/critiques/c3_agy.md`), applied at the re-freeze
after phase 1 and before the round-2 READY; phase 1 runs unchanged on 1220ec4 (code_sha and eval shas unchanged, so every
phase-1 run stays valid).

- lr grids: C, E, S on the factor-2 lattice through A's DEV-best b_A, D through B's b_B, each spanning min(b_A, b_B)/2 ..
  max(b_A, b_B)*2 (always b/2, b, 2b; e.g. b_A 2e-5, b_B 5e-5 gives C 1e-5..8e-5 and D 1.25e-5..1e-4, 4 levels each), seed 0,
  aux 1e-5; one registered edge extension; a grid where every run diverged gets one level below its low edge, and an arm with
  no non-diverged run after that has no DEV-best (an unfinished search).
- Early stop (registered): after the seed-0 sweeps, if C or D has its DEV-best at a grid edge (or no DEV-best), the primary
  verdict can only be inconclusive; phase 2 exits 7 before any seed run. E or S at an edge only drops that arm's seeds and its
  own readings.
- Seeds: n from the seed plan (readout.py `seed_plan`: t(0.975, df_n) with the seed term scaled by n_gate/n and the fixed
  cluster term unscaled, replacing the 1.96 projection), n in {3, 5}; seeds 1..n-1 for every arm whose search finished, at
  its DEV-best lr (A and B reuse the gate's seeds), and for the gate's tuned cells A_tuned, B_tuned when they differ from its
  equal-aux cells.
- Intervals: the gate's variance model for every reading (cycle 2 showed the 3-seed percentile bootstrap undercovers): a
  reading is a linear combination Z of cell scores per seed and per TEST cluster (GSM8K) or per commonsense item
  (forgetting); CI = Z +- t(0.975, df) sqrt(v_seed + v_unit), df by Welch-Satterthwaite; a ratio num/den has the
  Fieller-type set {tau : |Z(num - tau den)| <= its t half-width} on the tau grid [-3, 4]; a set reaching the grid edge is
  unbounded. Synthetic coverage check: `results/stage1b_design/coverage_sim.txt`.
- Arm groups: primary {A, B, C, D}, allocation {E}, descriptive {S}, tuned {A_tuned, B_tuned, C_at_B_tuned_aux}. A diverged selected run, a
  DEV-best at a grid edge or strict parse < 0.95 voids only its own group's readings (primary: inconclusive; E: allocation
  sub-verdict unavailable; S: f_S not reported).
- Primary verdict (TEST, strict, cluster scores):
  - magnitude_supported: f_C >= 0.7, lo(f_C) > 0.4, r_D >= 0.5, lo(r_D) > 0.2
  - magnitude_refuted_geometry: f_C <= 0.3, hi(f_C) < 0.6, r_D <= 0.3, hi(r_D) < 0.6
  - otherwise inconclusive (shares reported).
- Tuned-aux check (Bagai et al.): when the gate's tuned cells differ from its equal-aux cells, C is also trained at its DEV-best
  matrix lr and B_tuned's aux lr (cell C_at_B_tuned_aux, seeds 0..n-1; cycle 4, so C and B are compared at the same aux lr),
  and magnitude_supported also needs f_C_tuned = (C_at_B_tuned_aux - B_tuned)/(A_tuned - B_tuned) >= 0.5 with lo > 0;
  otherwise the verdict is magnitude_supported_equal_aux_only. For a refuted verdict f_C_tuned is reported only.
- Norm-allocation sub-verdict (with either supported form, E usable): per_matrix_norms if a_CE >= 0.3 and lo(a_CE) > 0;
  aggregate_magnitude if f_E >= 0.7, lo(f_E) > 0.4 and hi(a_CE) < 0.3; else mixed. f_S reported (descriptive), no verdict.
- Forgetting (secondary): read only if F_B - F_A >= 1.0 point with CI low > 0; same bands on f_C and r_D computed on F.
- Sensitivity (seed 0 also chose the lrs; flexible extraction; GSM8K questions only; seeds after 0 only): supported needs
  f_C >= 0.4 and r_D >= 0.2 in all three, refuted f_C <= 0.6 and r_D <= 0.6, else inconclusive; per_matrix_norms needs
  a_CE > 0 and aggregate_magnitude f_E >= 0.4 in all three, else the sub-verdict is inconclusive.
- Descriptive: seed-0 Pareto set (TEST accuracy vs forgetting) of every lr of every arm; per-matrix norm-ratio profiles.

Freeze: `prereg/frozen_manifest.json` holds the sha256 of every `scripts/*.py`, the launcher, `uv.lock` and the training data, and
the train-level code sha. GPU stages refuse to start unless all match, the manifest is committed and the tracked tree is clean,
and every existing run dir carries the frozen code sha. Every run used by a reading or an lr choice must carry the frozen train
code and data sha, and its eval summaries the frozen sha of their eval script. `readout.py full` accepts only the seed list the
gate fixed.

Blinding: the runner selects lrs from DEV automatically and prints no score; the main session reads `gate.json` only after
phase 1 ends and `readout_seeds<n>.json` only after phase 2 ends; an independent verifier (Codex, read-only) recomputes each
reading from the locked records before it is reported.

## 7. Compute (G6) and governance (G1)

Measured nothing yet. Estimate for olmo2-1b on RTX PRO 6000 Blackwell: ~0.75 card-h training + ~0.2 card-h evals per run.
- Round 1 (this READY): precheck (CPU), smoke (~0.5 card-h, budget 1.0), Stage A (base evals + 2 runs, budget 6), phase 1
  (26 runs on the path without extensions; extensions add at most 6 sweep runs and 8 seed runs). Hard ledger cap `CAP=40`
  card-h cumulative in `bash/run_stage1.sh` (sv0 G6: first round <= 30-40); Stage A's projection gate stops before phase 1 if
  measured job time x 26 + spent would pass the cap, and the ledger cap stops any extension that would.
- Round 2 (separate READY after the gate): phase 2 = sweep runs on the four graft lattices (12-32 before extensions, growing
  with b_A/b_B: 16 at b_A 2e-5, b_B 5e-5; 32 at b_A 5e-6, b_B 2e-4) plus at most 4 extensions, 4(n-1) graft seed runs,
  2(n - n_gate) A/B equal-aux seed runs, up to 2(n - n_gate) tuned-cell runs, and n runs of C_at_B_tuned_aux when the tuned
  cells differ and B_tuned's aux lr is not AUX_MAIN. sv0 C2: the round-2 READY prints `readout.py phase2_size` (each lattice,
  the run count and the card-h at Stage A's measured job time) and sets CAP from it; over 50 card-h the round goes to the user
  before sv1. An early stop (C or D at a grid edge) ends the round after the sweeps.
- Launcher (sv0 C1-C3): refuses to start between 04:20 and 07:05 New York; runs the runner under `setsid timeout` ending at
  the next 04:42 New York (or 34 h if sooner) with KILL 60 s later, printing the wall in a START line; checks that the runner
  leads its own process group before installing its signal trap (else kills it, exit 13); on any end it gives the group TERM,
  75 s grace, then KILL, re-polls our group members and compute apps every 5 s for up to 60 s, and prints GPU_RELEASE (first and
  final counts) and an END line quoting it; exit 12 only if something of ours is still there after the re-poll.
- Process: sv0 checks this prereg and the frozen diff; READY/GO through sv1 per round; never GPU 0; mmc 3-card cap; whole-card
  memory.used guard at 88,000 MiB on assigned cards; one job per assigned card slot; no launch whose projected end crosses
  04:25 New York and a kill at 04:40 if anything still runs; launcher runs the runner under setsid + timeout (TERM, KILL after
  120 s), then kills the whole process group and prints `GPU_RELEASE` (group left, our compute apps on the assigned cards);
  each job is led by a shim that kills its own session on runner loss, own cap, or signal; STOP file yields at segment
  boundaries (latency up to one job, about 1 h; there is no mid-training checkpoint, which would cost ~30 GB of fp32 state per
  run); resume skips finished segments; restarts charge orphan time.
- Disk: base snapshot 5.94 GB into /data HF cache (declared); MetaMathQA 0.40 GB, tokenizers, venv and uv cache (~15 GB) and all
  run outputs under /home/zzg5107/muon_step_graft_work (188 GB free); each run's bf16 model (~3 GB) exists only between training
  and the end of its two evaluations; peak = assigned cards x 3 GB.

## 8. What the smoke and Stage A must show (real entry points)

Smoke (one card): all six arms through the real `train.py` (step 2 = the 32 longest examples, section 11), every trained tensor moved,
graft norm relerr < 1e-3 and cos > 0.999 (C, D, E), S froze its multipliers and freed its AdamW moments (110 steps),
max_memory_reserved < 88,000 MiB; base GSM ruler on 8 clusters (64 items) and commonsense on 20 docs per task through the real
eval scripts; one AdamW job over its whole horizon on its own run dir (20 steps, bf16 save, GSM ruler on 2 clusters,
commonsense on 5 docs per task, model deletion; sv0 R1); empty sessions and ledger after each job. Stage A: base full evals; A@2e-5 and B@5e-5 seed 0 with strict parse
>= 0.95, GSM8K-only strict accuracy >= 0.30, truncation <= 0.05; 8 raw outputs per model saved to `stageA_samples.json` and read
by the main session before phase 1 is requested.

## 9. Changes from the auto-pilot registration of 2026-12-27 07:11 PST (pilot_seed/)

sv0 conditions (ruling 2026-12-27 19:11 EST, still before any GPU number): C1-C3 launcher window, leader check, grace and
re-poll; C4 extension needs a positive gap estimate; W1-W4 hash names, interval calibration, outcome labels, verification
record for OpenReview GPYH0UPouD (`tasks/critiques/c1_literature.md`); R1 smoke horizon job.

Cycle 2 revision (after `tasks/critiques/c2_codex.md`, still before any GPU number): gate CI by Welch-Satterthwaite t over
seed and cluster variance with status labels and one registered seed extension; one matrix-lr alternation at the tuned aux;
registered early stop when a DEV-best is stuck at a grid edge; round-1 cap 40 card-h.

Made before any GPU number exists, in response to sv0 G0-G6, the Codex red team and the literature check:
learning rates chosen on DEV clusters, never on the reading set (was: GSM8K test); GSM-Plus perturbations added to the ruler
(cluster bootstrap) for power; seeds resampled jointly across arms; ratio intervals by test inversion instead of dropping
negative-denominator draws; the geometry verdict now requires D ~ A; arms E (aggregate magnitude) and S (static multipliers)
added; the gate adds the tuned_aux reading (Bagai et al. control) and requires both readings; forgetting is secondary and read
only when its own gap is established; every run is evaluated on both rulers and its model deleted; zero or non-finite graft
norms fail hard; runs carry a code fingerprint checked against the frozen manifest; the base moves to OLMo-2-0425-1B (public
AdamW recipe); outputs move off the repo to /home; maintenance-window and GPU_RELEASE handling added.

## 10. Stage 2 (planned, not frozen; each step needs its own prereg)

- If H1-allocation holds: static multipliers (arm S) as the memory-free fix against Muon, AdamW and the LoRA remedy of
  arXiv:2605.10468 on full learning-forgetting Pareto fronts; second base (smollm3-3b) and one larger scale.
- Switching attribution (Codex design flaw 3): matched AdamW/Muon pretraining pairs, OptimizerStudy `adamw_1.2b_8` vs
  `muon_1.2b_8` (arXiv:2509.02046) or OSP-1.4B-100B Adam vs Muon (arXiv:2506.19697): the switching penalty is the interaction
  in a {pretrain optimizer} x {fine-tune optimizer} design, which also gives the reverse direction (Muon-pretrained ->
  AdamW fine-tuning); a task with nonzero base ability is chosen for those small models.
- If H0 holds: the geometry mismatch measured with magnitude excluded, and the momentum-rule part separated from
  orthogonalization (a momentum-matched control: Muon direction on Adam's b1 0.9 EMA, AdamW direction on Nesterov 0.95).
- Practical rule (cycle 4, agy c4 item 1; Stage 1 S stays descriptive because its window lies inside warmup): arm S2 calibrates
  the static per-matrix multipliers m_l after warmup (steps 201-300, then frees the AdamW moments), with a stateless control
  W2 that scales Muon's per-matrix step in proportion to ||W_l||_F (the OrScale-type weight-norm rule, arXiv:2605.07815, with
  no AdamW anchoring); S2 vs W2 separates "AdamW's gradient-adaptive per-matrix norms" from
  "plain weight-scale mismatch", and S2's optimizer memory equals Muon's. Both enter only with H1 supported on GSM8K.
- External validity, smallest second axis: smollm3-3b (second family, 2x size, tied embeddings vs olmo2-1b's untied; CPU
  precheck passed, `results/stage0_smollm3/`) with arms A, B, C, E and S2 after its own gate, and one non-math fine-tuning task
  on olmo2-1b (code or general instruction data, chosen in that prereg) with arms A, B, C.
- Robustness: weight decay 0.1 (both bases were pretrained with 0.1; Stage 1 uses 0 in every arm) on the A, B, C cells.

## 11. Fallback base smollm3-3b (branch TimeLovercc/smollm3-base)

Written 2026-12-27 20:40-21:00 EST by a bounded worker of `ar-02f22669`, CPU only, from phase2-rev 6afb4ed. Not frozen: this
branch still carries the olmo2-1b `prereg/frozen_manifest.json`, so every GPU stage here refuses to start (scripts, launcher and
base differ). The manifest is rewritten by `bash/run_stage1.sh --freeze` and committed only after sv0 has reviewed this section
and the diff `6afb4ed..TimeLovercc/smollm3-base`; the olmo2-1b tree (`personal`) is not touched by this branch.

What differs from the olmo2-1b code, and why (update math, dtypes and every hyperparameter unchanged):
1. Launcher: `BASE=smollm3-3b`, so `WORK=/home/zzg5107/muon_step_graft_work/smollm3-3b` (own data, outputs, ledger, lock and
   marker); queue_runner's check that the manifest's base equals `--base` keeps the two experiments apart. CAP stays 40 card-h.
2. Memory (3.08B parameters, 252 block matrices = 2.81B, tied embedding 0.26B). Heaviest arms C, D, E (S until step 100), one
   card (97,887 MiB), guard 88,000 MiB on memory.used, micro-batch 4 x 765 tokens (the longest example of the frozen data with
   this tokenizer; the 1024 cap is never reached):

   | component (MiB)                                        | 6afb4ed code | this branch |
   |--------------------------------------------------------|-------------:|------------:|
   | fp32 weights / fp32 grads                              | 11,731 / 11,731 | same |
   | AdamW m + v (all parameters)                           | 23,461 | same |
   | Muon momentum (252 matrices)                           | 10,728 | same |
   | static total                                           | 57,650 | 57,650 |
   | graft_e: all 252 fp32 u_muon cached during step()      | 10,728 | 0 (parked in each grad buffer; one matrix of transients) |
   | bf16 weight copies made by autocast                    | 5,865 saved to backward | 5,865 until autocast exit, then 501 (LM head) |
   | activations saved for backward (36 layers)             | 16,797 | 861 layer inputs + 465 one recomputed layer |
   | logits and cross-entropy (bf16 logits, fp32 log-softmax, backward) | 5,234 | 5,234 |
   | live peak during forward/backward                      | 85,546 | 65,185 (end of forward) |
   | live peak in graft_e's step (embedding AdamW temporaries 4,008 come first) | 68,778 | 61,658 |
   | + CUDA context (~600, in memory.used only) and allocator fragmentation | crosses 88,000 | ~69,000 expected |

   Activation and logit sizes were measured on CPU from the tensors autograd saves (4 and 8 full-width layers, train.py's
   forward and loss, 468.9 MiB per layer at 4 x 765, matching the analytic 36h + 8I bytes per token per layer); the rest is
   arithmetic. Hence two exact changes: (a) `optim_graft.py` graft_e writes each matrix's u_muon into its own fp32 grad buffer
   (dead once both moment sets are updated) and scales it there, instead of holding 252 extra tensors (which the caching allocator
   could not serve from the freed activation blocks); (b) `train.py` enables non-reentrant activation checkpointing of every
   decoder layer for the bases in `ACT_CKPT_BASES = ("smollm3-3b",)` only; recomputation runs under the recorded autocast state.
   Cost: one extra forward per micro-batch (roughly +30% step time), measured in the smoke.
3. Smoke: the 32 longest examples are step 2 instead of step 1, because step 1 creates every optimizer state; at step 1 the
   heaviest arms run without 34,190 MiB of AdamW and Muon state, so a step-1 peak would understate the true one. Non-smoke runs
   are unchanged.

CPU evidence (`results/stage0_smollm3/`, 2026-12-27): precheck.py rerun on this code gives a report identical in every
step to the 6afb4ed-code one (step 4 max relative error vs the independent re-implementation 2.74e-8, graft_e 9.77e-9);
guard_selftest.py passed in the smollm3-3b work dir; graft_e of 6afb4ed vs this branch on a
shrunken SmolLM3 (6 real steps) and on precheck's fixed square/tall/wide matrices (4 steps): parameters, global scale and
per-matrix norms bit-identical (max relative error 0.0); activation checkpointing on vs off on a 4-layer shrunken SmolLM3 with
train.py's micro-batch loop under bf16 autocast, 3 graft_e steps: loss, every gradient and the parameters bit-identical.

Before a GO for this base the GPU smoke must show: max_memory_reserved and the runner's max memory.used for every arm at the
step-2 longest batch below 88,000 MiB (expected ~65-70k); seconds per step with checkpointing, so that 3125 steps plus both
evaluations fit the per-job cap `TRAIN_CAP_H = 3.0` in queue_runner.py (if not, that cap is raised on this branch before the
freeze of Stage A) and so that the round's card-h (phase 1 = 26 runs; the Stage A projection gate stops at CAP 40) is known
before the READY; over 50 card-h goes to the user first.
