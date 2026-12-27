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

- `BRIEF.md`: Full scientific brief, verified 12-month prior-art table, reviewer pre-emption checklist, and governance rules.
- `STATUS.md`: Append-only chronological experiment and governance log.
- `overview.json`: Machine-checked Doubao research-map project card (`doubao-overview-check overview.json`).
- `pilot_seed/`: Checklist-passed reference implementation copied verbatim from Idea Lab auto-pilot `pil-8029b0d5bdb5` (`08efad3b-d241-4235-baf3-b158cbcb6c47/ready/`) for audit, hardening, and reuse under `sv0`/`sv1` governance.
- `prereg/`: Frozen preregistration documents (created in Stage 0 before GPU runs).
- `scripts/`, `bash/`: Production experiment, evaluation, and blind-verification scripts.
- `results/`: Committed locked summary tables and JSON readouts.
- `tasks/`: Auto Run contract, cycle ledger, and Codex red-team critiques.

## Governance & Usage

- **Authoritative checkout**: `mmc:/home/zzg5107/orca/workspaces/muon_step_graft/personal` (branch `TimeLovercc/personal`).
- **Read-only mirror on `mmini`**: `/Users/zhimeng/orca/workspaces/muon_step_graft/personal` (symlinked at `/Users/zhimeng/experience/projects/pretrain/muon_step_graft`).
- **GPU execution**: Every GPU run must clear `sv0` preregistration + frozen-diff review and obtain a fresh `sv1` `GO` (`mmc` 3-card cap, never `GPU 0`, `<= 88,000 MiB`/card, no starts `04:25-07:05 EST`, empty by `04:50 EST`, `/data` floor `234.12 GB`, `kept_model_bytes = 0`).
- **Paper drafting**: Explicitly gated on user approval (do NOT create or edit `paper/` until the user explicitly authorizes paper writing).
