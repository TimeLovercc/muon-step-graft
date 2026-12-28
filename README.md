# Muon Step Grafting (`muon-step-graft`): 8-GPU Experiment Suite

Full-parameter fine-tuning study testing why switching from an AdamW-pretrained LLM to Muon fine-tuning opens a math accuracy and forgetting gap, and whether per-matrix step-size grafting (and a memory-free post-warmup static multiplier rule `S2`) closes it.

Everything is self-contained in this branch (`friend-8gpu`): all models and datasets are public Hugging Face artifacts, all runs are independent single-GPU jobs executed 8-wide in parallel (zero multi-GPU DDP setup needed), trained checkpoints are deleted automatically right after evaluation (`kept_model_bytes = 0`), and every stage resumes cleanly if paused or interrupted.

## 1. Requirements

- **GPUs**: 8x 80 GB GPUs (A100, H100, H200, or RTX Pro 6000).
  - `OLMo-2-0425-1B` (Part 1 + Part 2) peaks around ~35 to 45 GB per card (also fits on 48 GB GPUs).
  - `SmolLM3-3B-Base` (Part 3) uses activation checkpointing and dead-grad-buffer `graft_e`, peaking around ~65 GB per card (requires 80 GB GPUs).
- **Disk**: ~60 GB free (base HF snapshots + 100k dataset + eval logs; trained checkpoints are deleted right after each run finishes).
- **OS / Python**: Linux x86_64 with NVIDIA driver (`nvidia-smi`) and [`uv`](https://docs.astral.sh/uv/) installed. Python 3.12 and exact pinned wheels (`torch==2.14.0`, `vllm==0.36.0`, `transformers==5.27.1`, `lm-eval==0.4.13`, `datasets==5.2.0`) are installed automatically via `uv sync --locked`.
- **Network**: Hugging Face access during `--precheck` and first evaluation download (`allenai/OLMo-2-0425-1B`, `HuggingFaceTB/SmolLM3-3B-Base`, `meta-math/MetaMathQA`, `openai/gsm8k`, `qintongli/GSM-Plus`, and `lm-eval` commonsense datasets). No private API keys or Docker images required.

## 2. Directory Layout

```text
bash/
  01_run_olmo2_1b_8gpu.sh     # End-to-end 8-GPU runner for OLMo-2-0425-1B (Stage 1 + Stage 2)
  02_run_smollm3_3b_8gpu.sh   # End-to-end 8-GPU runner for SmolLM3-3B-Base (cross-family / 3x scale)
  03_pack_results.sh          # Packages all JSON/JSONL readouts and logs into outputs/*.tar.gz
scripts/
  bases.py                    # Pinned HF base models and commit revisions
  build_subset.py             # Rebuilds exact 100k MetaMathQA subset (sha256 verified)
  optim_graft.py              # All 10 arms (A, B, C, D, E, S, S2, W2, C', D') + decoupled matrix_wd
  train.py                    # Full-parameter bf16-autocast SFT (fp32 master weights)
  eval_gsm8k.py               # vLLM greedy eval on GSM8K + GSM-Plus (10,552 items / 1,319 clusters)
  eval_commonsense.py         # lm-eval zero-shot acc_norm on ARC-c, ARC-e, HellaSwag, OBQA, PIQA
  drop_model.py               # Deletes trained model dir immediately after both evals pass
  queue_runner.py             # Multi-GPU wave scheduler, card-hour ledger, VRAM guard, crash cleanup
  readout.py                  # Stage 1 statistical readout (Welch-Satterthwaite t-CI, Fieller ratio sets)
  stage2_readout.py           # Stage 2 auto-routing (H1/H0/G + WD), Spearman rho, Pareto bootstrap
  precheck.py                 # CPU math & bit-identity verification for all arms
  guard_selftest.py           # CPU Linux process-tree & VRAM guard self-test
  demo_verify.py              # CPU-only end-to-end --demo verification
  status_summary.py           # Human-readable progress and verdict summary
prereg/
  stage1_prereg.md            # Stage 1 experimental design and decision rules
  stage2_prereg.md            # Stage 2 mechanism, weight-decay, and cross-model rules
```

## 3. Complete Experiment Plan (All Runs Defined Upfront)

Each single-GPU job trains for 1 epoch (3,125 steps, global batch 32) on the pinned 100k MetaMathQA subset, evaluates on all 10,552 GSM8K+GSM-Plus items and 5 commonsense forgetting benchmarks, deletes the saved model weights, and writes compact JSON/JSONL records.

### Optimizer Arms

| Code Name | Paper Arm | Update Rule (2D Decoder Block Matrices; Aux Group Always AdamW) |
| :--- | :--- | :--- |
| `adamw` | **A** | Standard AdamW (`beta=(0.9, 0.999)`, `eps=1e-8`) |
| `muon` | **B** | RMS-matched Muon (`0.2 * sqrt(max(m, n)) * NS5(Nesterov)`) |
| `graft_c` | **C** | Muon direction rescaled to per-matrix AdamW norm `||u_adam,l||` |
| `graft_d` | **D** | AdamW direction rescaled to per-matrix Muon norm `||u_muon,l||` |
| `graft_e` | **E** | Muon direction rescaled by one global scalar `sqrt(sum ||u_adam||^2 / sum ||u_muon||^2)` |
| `graft_s2` | **S2** | Runs **C** for steps 1 to 300, freezes mean per-matrix ratio over steps 201 to 300, frees AdamW moments (Muon memory thereafter) |
| `muon_wnorm` | **W2** | Stateless weight-scale control: Muon direction rescaled to `||W_l||_F` |
| `graft_c_ema` | **C'** | Momentum-matched control: Muon orthogonalization on AdamW EMA momentum + AdamW norm |
| `graft_d_nest` | **D'** | Momentum-matched control: AdamW elementwise map on Muon Nesterov momentum + Muon norm |

### Experiment Matrix and Runtime on 8 GPUs

| Order | Script & Mode | Base Model | What Runs | Est. Runs | Est. GPU-h | Wall-Clock (8 GPUs) | Automatic Stop / Routing Gate |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **0** | `01_run_olmo2_1b_8gpu.sh --demo` | CPU only | Verifies all 10 arms, synthetic Stage 1+2 readouts, and Linux guards | 0 | 0 | ~2 min | Must print `DEMO_STATUS: PASS` |
| **1** | `01_run_olmo2_1b_8gpu.sh --precheck` | `olmo2-1b` | Downloads model + data, builds exact 100k subset, runs CPU precheck | 0 | 0 | ~5 min | Must exit 0 |
| **2** | `01_run_olmo2_1b_8gpu.sh --smoke` | `olmo2-1b` | 9 active arms + `adamw wd=0.1` + full eval/cleanup smoke | 13 | ~0.5 | ~4 min | Must write `smoke_gate.json` `ok=true` |
| **3** | `01_run_olmo2_1b_8gpu.sh --stage1` | `olmo2-1b` | **Stage A** (base evals + ruler check), **Phase 1** (A/B matrix-LR + aux-LR sweeps + 3 to 5 seeds dual gate), **Phase 2** (C/D/E sweeps + 3 to 5 seeds + `C_at_B_tuned_aux`) | ~55 to 90 | ~55 to 90 | **~8 to 12 h** | **Automatic Stop Gate**: if Phase 1 dual gate fails, writes `gate_negative_report.json` and exits 7 without wasting Phase 2 GPUs |
| **4** | `01_run_olmo2_1b_8gpu.sh --stage2` | `olmo2-1b` | **Automatic Stage 2**: if Stage 1 = `magnitude_supported` -> runs **H1-1** (`S2`, `W2`, `S2_at_B_tuned_aux`) + **WD** (`wd=0.1` on A/B/C); if `magnitude_refuted_geometry` -> runs **H0-1** (`C'`, `D'`) + **WD**; if failed gate with forgetting gap >= 2 pts -> runs **G-1** (forgetting-led C/D) | ~35 to 55 | ~35 to 55 | **~5 to 7 h** | Skips cleanly (`stage2_skipped.json`) if Stage 1 ended inconclusive without forgetting followup |
| **5** | `02_run_smollm3_3b_8gpu.sh --all` | `smollm3-3b` | Full cross-family & 3x scale replication (`--precheck` -> `--smoke` -> `--stage1` -> `--stage2`) with activation checkpointing (~65 GB/card) | ~80 to 130 | ~190 to 310 | **~24 to 39 h** | Same automatic Phase 1 stop gate and Stage 2 routing |
| **6** | `03_pack_results.sh` | Both | Packs all JSON/JSONL readouts, per-item evals, and logs into `outputs/*.tar.gz` (~50 to 200 MB) | 0 | 0 | ~1 min | Send the archive back |

## 4. Quickstart (Copy-Paste Commands)

Run inside `tmux` or `screen` so disconnects do not interrupt the job.

### Step 0: Clone and Run CPU Verification

Use a normal clone (do **not** use `--depth 1`, because `--precheck` verifies bit-identity against an ancestor commit in git history):

```bash
git clone -b friend-8gpu https://github.com/TimeLovercc/muon-step-graft.git
cd muon-step-graft

# Optional: set HF_HOME to a fast disk with >= 60 GB free
# export HF_HOME=/path/to/hf_cache

# CPU-only sanity check (no GPU, no downloads, ~2 min)
bash bash/01_run_olmo2_1b_8gpu.sh --demo
```

### Step 1: Run `OLMo-2-0425-1B` (Stage 1 + Stage 2, ~13 to 19 hours on 8 GPUs)

Either run everything in one command:

```bash
bash bash/01_run_olmo2_1b_8gpu.sh --all
```

Or run step by step (recommended if you want to inspect the Stage 1 readout after ~10 hours before running Stage 2):

```bash
bash bash/01_run_olmo2_1b_8gpu.sh --precheck
bash bash/01_run_olmo2_1b_8gpu.sh --smoke
bash bash/01_run_olmo2_1b_8gpu.sh --stage1
bash bash/01_run_olmo2_1b_8gpu.sh --status   # inspect Stage 1 gate & verdict
bash bash/01_run_olmo2_1b_8gpu.sh --stage2
bash bash/01_run_olmo2_1b_8gpu.sh --status   # inspect Stage 2 readout
```

### Step 2: Run `SmolLM3-3B-Base` (Cross-Family / 3x Scale, ~24 to 39 hours on 8x 80 GB GPUs)

```bash
bash bash/02_run_smollm3_3b_8gpu.sh --all
```

(Or step by step with `--precheck`, `--smoke`, `--stage1`, `--stage2`, `--status`.)

### Step 3: Pack Results to Send Back

```bash
bash bash/03_pack_results.sh
```

This creates `outputs/mgs_results_<timestamp>.tar.gz` (only readouts, per-item eval JSONLs, training logs, and manifests; zero model weights or raw training data).

## 5. Monitoring, Pausing, and Resuming

- **Check live progress anytime**:
  ```bash
  bash bash/01_run_olmo2_1b_8gpu.sh --status
  bash bash/02_run_smollm3_3b_8gpu.sh --status
  ```
- **Inspect per-job logs**: `work/<base>/outputs/logs/*.log` and cumulative ledger `work/<base>/outputs/ledger.json`.
- **Cleanly pause without losing completed work**:
  ```bash
  touch work/olmo2-1b/outputs/STOP
  ```
  Running jobs finish their current segment (train or eval), save cleanly, release all GPUs, and exit with code `9`. To resume later:
  ```bash
  rm -f work/olmo2-1b/outputs/STOP
  bash bash/01_run_olmo2_1b_8gpu.sh --stage1   # or --stage2
  ```
  Already-completed runs (`model_dropped.json`) are skipped automatically.
- **Using fewer than 8 GPUs**: Edit the single `GPUS="0,1,2,3,4,5,6,7"` line near the top of `bash/01_run_olmo2_1b_8gpu.sh` or `bash/02_run_smollm3_3b_8gpu.sh` (for example `GPUS="0,1,2,3"`).
- **After a hard machine crash or `kill -9`**: Run `--sweep` first to verify zero leftover GPU processes and reconcile the ledger, then re-run `--stage1` or `--stage2`.

## 6. Key Output Files

Inside `work/<base>/outputs/`:
- `smoke_gate.json`: per-arm smoke test verification and peak VRAM.
- `stageA_gate.json`: base model eval counts, ruler checks, and measured per-job card-hours (`t_job_card_h`).
- `gate.json`: Phase 1 dual-gate (`equal_aux` and `tuned_aux`) gaps, Welch-Satterthwaite 95% CIs, and `pass` / `cause`.
- `gate_negative_report.json`: written automatically if Phase 1 gate fails.
- `readout_seeds3.json` (or `readout_seeds5.json`): Stage 1 full 2x2 graft verdict (`f_C`, `r_D`, `f_E`, `a_CE`, `f_C_tuned`, forgetting gaps, sensitivity checks).
- `pareto_seed0.json`: seed-0 learning vs forgetting points across all Stage 1 LR sweeps.
- `stage2_h1_readout.json` / `stage2_h0_readout.json` / `stage2_g_readout.json`: Stage 2 mechanism verdict, `wd=0.1` robustness, `S2` Spearman correlation vs `||W_l||_F`, and 2,000-resample Pareto front comparisons.
