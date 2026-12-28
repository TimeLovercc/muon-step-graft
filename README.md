# Muon Step Grafting (`mgs` / `muon-step-graft`)

Independent ICML 2027 research project promoted from Idea Lab card `3b2053b1-3870-4d84-abbe-6684e12e8a83` on 2026-12-27.

## Core Question

When fine-tuning an AdamW-pretrained LLM with Muon (or vice versa), does the performance and forgetting penalty remaining after tuning the global learning rate come from incompatible update geometry / implicit bias, or from **per-matrix relative step-size mismatch** ($\|\Delta W_\ell\| / \|W_\ell\|$)?

We isolate direction from per-matrix magnitude using a controlled **2x2 grafting design** (keeping the auxiliary AdamW parameter group for embeddings, norms, biases, and LM head identical across all arms):
- **Arm A (AdamW)**: AdamW direction + AdamW per-matrix norm
- **Arm B (Muon)**: Muon direction (0.2 RMS scaling) + Muon per-matrix norm
- **Arm C (Muon-dir + AdamW-norm graft)**: Muon orthogonalized direction rescaled per 2D matrix to match AdamW's update norm on the same batch
- **Arm D (AdamW-dir + Muon-norm mirror graft)**: AdamW direction rescaled per 2D matrix to match Muon's update norm

If grafting recovers the gap (and mirror grafting inherits it), Stage 2 tests whether **one-shot static per-matrix LR multipliers** calibrated on a few pilot batches preserve the gain without keeping AdamW second-moment states, and tests the reverse direction (Muon-pretrained -> AdamW fine-tuning) plus larger scales and learning-forgetting Pareto fronts.

## Directory Layout

- `BRIEF.md`: scientific brief, prior-art table, reviewer pre-emption checklist, governance rules.
- `prereg/stage1_prereg.md`: Stage 1 preregistration (arms A-E and S, ruler, gate, verdict rules, compute, governance);
  `prereg/frozen_manifest.json` (written by `bash/run_stage1.sh --freeze`) fixes the code every GPU stage may run.
- `scripts/`: production code. `optim_graft.py` (six update rules), `train.py` (one arm / lr / aux lr / seed), `bases.py` (frozen
  base table), `eval_gsm8k.py` (GSM8K test + 7 GSM-Plus perturbations per question, cluster-tagged), `eval_commonsense.py`
  (5 forgetting tasks), `drop_model.py` (deletes a run's model after both evals), `readout.py` (registered gate / full / pareto
  readings), `queue_runner.py` + `job_shim.py` + `proctree.py` (card-hour ledger, process-tree guard, stages), `precheck.py`
  and `guard_selftest.py` (CPU checks), `build_subset.py` (MetaMathQA 100k subset).
- `bash/run_stage1.sh`: the end-to-end Stage 1 recipe for one frozen base (paths, base and cap hardcoded).
- `pilot_seed/`: the auto-pilot's reference implementation, kept byte-identical for comparison (not run).
- `results/`: committed locked readouts (copied from the work dir after each verified reading).
- `tasks/`: Auto Run contract and red-team / verification reports (`tasks/critiques/`).
- Work dir (not in git): `mmc:/home/zzg5107/muon_step_graft_work/<base>/` holds data, `outputs/` (ledger, logs, runs, gate and
  readout JSON); the base snapshot lives in the HF cache on `/data`.

## Usage (mmc)

```
bash bash/run_stage1.sh --precheck            # CPU: env, downloads, subset sha, precheck.py, guard self-test
bash bash/run_stage1.sh --freeze              # write prereg/frozen_manifest.json, then commit it with the prereg
GPUS=2 bash bash/run_stage1.sh --smoke        # after sv0 check + sv1 GO only; never GPU 0
GPUS=2,3 bash bash/run_stage1.sh --stageA     # then --phase1 (gate), and after a passed gate and a new GO --phase2
touch /home/zzg5107/muon_step_graft_work/smollm3-3b/outputs/STOP   # yield at the next segment boundary
```

This branch (`TimeLovercc/smollm3-base`, worktree `mmc:/home/zzg5107/orca/workspaces/muon_step_graft/smollm3-base`) is the
fallback-base experiment: the launcher runs smollm3-3b in `/home/zzg5107/muon_step_graft_work/smollm3-3b`, with activation
checkpointing and the in-place graft_e buffer (prereg section 11); it is frozen separately from the olmo2-1b tree.

Caveats: any edit to `scripts/*.py` after freezing makes every GPU stage refuse to start until the prereg is re-frozen with
sv0; the runner prints no scores (read `gate.json` / `readout_seeds<n>.json` only after a phase ends); the round-1 ledger cap is
`CAP=30` card-h in `bash/run_stage1.sh`.

## Governance & Usage

- **Authoritative checkout**: `mmc:/home/zzg5107/orca/workspaces/muon_step_graft/personal` (branch `TimeLovercc/personal`).
- **Read-only mirror on `mmini`**: `/Users/zhimeng/orca/workspaces/muon_step_graft/personal` (symlinked at `/Users/zhimeng/experience/projects/pretrain/muon_step_graft`).
- **GPU execution**: Every GPU run must clear `sv0` preregistration + frozen-diff review and obtain a fresh `sv1` `GO` (`mmc` 3-card cap, never `GPU 0`, `<= 88,000 MiB`/card, no starts `04:25-07:05 EST`, empty by `04:50 EST`, `/data` floor `234.12 GB`, `kept_model_bytes = 0`).
- **Paper drafting**: Explicitly gated on user approval (do NOT create or edit `paper/` until the user explicitly authorizes paper writing).
