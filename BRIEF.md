# Project Brief: Muon Step Grafting (`mgs` / `muon-step-graft`)

- **Project ID / Key / Code**: `muon-step-graft` / `muongraft` / `mgs`
- **Source Idea Lab Card**: `3b2053b1-3870-4d84-abbe-6684e12e8a83` (`review_rating = 8`, promoted by user on `2026-12-27 18:00 EST`)
- **Supersedes**: Idea Lab auto-pilot `pil-8029b0d5bdb5` (`run_id = 08efad3b-d241-4235-baf3-b158cbcb6c47`; its checklist-passed source files are archived in `pilot_seed/` for inspection and hardening)
- **Target Venue**: ICML 2027 (research & experiments authorized; **paper drafting in `paper/` is NOT authorized yet and requires explicit user approval after Stage 1/2 results**)
- **Host / Authoritative Checkout**: `mmc:/home/zzg5107/orca/workspaces/muon_step_graft/personal` (branch `TimeLovercc/personal`)
- **Output Directory on `mmc`**: `/data/zzg5107/muon_step_graft/` (or `/home/zzg5107/muon_step_graft_work/` if `/data` is near the `234.12 GB` floor; always declare exact disk peak and `kept_model_bytes = 0` at terminal exit)

## 1. Scientific Hypothesis & Competing Explanations

Mainstream practice assumes switching optimizers between pretraining and fine-tuning (AdamW <-> Muon) suffers a fundamental incompatibility caused by differing update geometries / implicit biases (e.g., Kimi K2 recommends Muon fine-tuning for Muon-pretrained K2; `Can Muon Fine-tune Adam-Pretrained Models?`, arXiv:2605.10468, finds Muon trails AdamW on Llama-2-7B MetaMathQA -> GSM8K 57.37 vs 61.66 even after tuning global LR, and mitigates via LoRA).

We test two clean competing explanations for the penalty remaining **after** global learning-rate tuning and **with identical auxiliary AdamW settings** (embeddings, RMSNorm/LayerNorm, biases, LM head):

1. **H1 (Per-Matrix Relative Step-Size Mismatch)**: After global LR alignment, the remaining fine-tuning drop and excess forgetting are primarily caused by per-matrix relative step sizes ($\|\Delta W_\ell\| / \|W_\ell\|$) deviating from the profile induced by the pretraining optimizer, not by orthogonalized vs elementwise update direction.
   - **Prediction**: Keeping Muon's orthogonalized direction while rescaling each 2D matrix update to match AdamW's update norm on the same batch (**Arm C**) recovers `f = (C - B) / (A - B) >= 0.7` (95% bootstrap CI lower bound `> 0.4`) on both target accuracy (GSM8K) and general forgetting (5 commonsense benchmarks), while the mirror graft (**Arm D**: AdamW direction + Muon per-matrix norm) inherits at least half of Muon's deficit.
2. **Rival H0 (Update Geometry / Implicit Bias)**: The deficit comes from orthogonalized vs coordinatewise update geometry inside each matrix.
   - **Prediction**: Arm C matches Arm B (`f <= 0.3`, CI upper bound `< 0.6`), and Arm D matches Arm A.

## 2. Verified 12-Month Literature Context (`2025-12` to `2026-12`)

Re-verify in Stage 0 (especially OpenReview full texts where accessible) and maintain strict novelty positioning against:
1. **Can Muon Fine-tune Adam-Pretrained Models?** ([arXiv:2605.10468](https://arxiv.org/abs/2605.10468), 2026-05): Tunes global LR per optimizer on Llama-2-7B MetaMathQA -> GSM8K (61.66 vs 57.37), attributes mismatch to implicit bias, mitigates with LoRA. Does NOT decouple per-matrix magnitude from direction.
2. **The Ephemeral Cost of Switching Optimizers Across LLM Training Stages** ([arXiv:2610.22650](https://arxiv.org/abs/2610.22650), 2026-10): Shows continued-pretraining switching cost largely disappears at 1x Chinchilla after per-setting global LR tuning, while leaving a 3.0-pt interaction at 8x Chinchilla. Tunes scalar global LR only.
3. **Pretraining Data Scale Reverses the Muon-AdamW Fine-Tuning Gap** ([arXiv:2611.03633](https://arxiv.org/abs/2611.03633), 2026-11): Shows overtraining data scale reverses downstream fine-tuning advantage between Muon- and AdamW-pretrained models (margin-to-spread / perturbation sensitivity). Does NOT test per-matrix norm grafting across optimizer switches.
4. **When Does Muon Help Agentic Reinforcement Learning?** ([arXiv:2607.16169](https://arxiv.org/abs/2607.16169), 2026-07): Matches aggregate hidden-matrix update RMS (single global scalar) in RL and observes Muon's late gain vanish. Does NOT perform per-matrix step-size grafting on cross-stage SFT mismatch.
5. **OrScale: Orthogonalised Optimization with Layer-Wise Trust-Ratio Scaling** ([arXiv:2605.07815](https://arxiv.org/abs/2605.07815), 2026-05): Layer-wise trust ratios for from-scratch Muon pretraining. Does NOT isolate cross-stage switching mismatch or test grafting.
6. **Additional references to audit in Stage 0**: Effective LR dynamics ([arXiv:2608.24814](https://arxiv.org/abs/2608.24814)), Optimizer-Model Consistency ([arXiv:2605.06654](https://arxiv.org/abs/2605.06654)), Moonlight ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)), Kimi K2 ([arXiv:2507.20534](https://arxiv.org/abs/2507.20534)), GLM-4.5 ([arXiv:2508.06471](https://arxiv.org/abs/2508.06471)), original grafting ([arXiv:2002.11803](https://arxiv.org/abs/2002.11803)), and OpenReview works on auxiliary AdamW group LR tuning and Spectral Momentum Steering.

## 3. Critical Design & Reviewer Pre-Emption Checklist

Address these explicitly in Stage 0 preregistration and Codex red-team review before requesting any GPU:
1. **Auxiliary AdamW Group Confounder**: All four arms MUST share the exact same auxiliary AdamW LR/WD configuration for embeddings, norms, biases, and LM head (and verify whether tuning auxiliary LR alone shrinks or eliminates the baseline gap!).
2. **Premise Gate First (Stage A)**: Before running grafting arms C/D, verify that a clear, seed-stable gap (`A - B >= 2.0 pp` and `>= 2 * sigma_seed`) actually exists on the chosen AdamW-pretrained checkpoint (`Qwen2.5-1.5B` vs fallback `Llama-2-7B` or a newer overtrained AdamW base; check Hugging Face model recency and what is already cached under `/data/zzg5107/hf/hub` to avoid unnecessary `/data` downloads!).
3. **Online Grafting vs Practical Memory-Free Fix (Stage 2)**: Online step-by-step grafting maintains AdamW second moments (eliminating Muon's memory advantage) and mixes static per-matrix scaling with dynamic AdamW step schedules. Therefore:
   - Stage 1 isolates the clean causal mechanism (online 2x2 grafting: magnitude vs direction).
   - If Stage 1 supports H1, Stage 2 MUST immediately test **one-shot static per-matrix LR multipliers** (measured on a few warmup batches, then running pure memory-efficient Muon with zero AdamW 2nd-moment memory!), **full learning-vs-forgetting Pareto fronts** (not only single best-LR points), **model scale / second family**, and **reverse switching (Muon-pretrained -> AdamW fine-tuning, e.g., Moonlight-style or open Muon-pretrained checkpoint)**!
4. **Inspect `pilot_seed/` Critically**: Do NOT blindly trust `pilot_seed/`. Audit `pilot_seed/scripts/optim_graft.py`, `train.py`, `eval_gsm8k.py`, `eval_commonsense.py`, and `readout.py` for bugs, subtle confounders (e.g., weight decay coupling with grafted norm, optimizer state sync on the same microbatch, bf16 precision, disk usage vs `/data` `234.12 GB` floor, blind separation of readout).

## 4. Non-Negotiable Governance & Safety Rails

- **Priority & GPU Scheduling**: Priority tier is `ACL (Tier 0) > ICML official projects (qkn = asb = mgs) > 4 ICML rescues`. Every GPU job requires `sv0` preregistration + frozen-diff clearance and a fresh `sv1` `GO`.
- **Hard Hardware Limits**: NEVER touch `GPU 0`; `mmc` 3-card cap; `<= 88,000 MiB`/card; no start `04:25-07:05 EST`, cards empty by `04:50 EST`; `STOP` file yield hook at clean boundaries; `kept_model_bytes = 0` at terminal exit; respect `/data` `234.12 GB` floor (check cached HF models first; declare any new download bytes explicitly in READY).
- **Strict Blind Verification**: Lock preregistration & readout scripts before scoring; never peek at partial multi-seed results before completion; run independent blind verification on locked outputs.
- **No Unauthorized Paper Writing**: Do NOT create or write `paper/` unless the user explicitly approves paper drafting for `muon-step-graft`.
- **Codex Critic Hygiene**: Always append `< /dev/null` to `codex exec` commands in non-interactive shells, and use `-m gpt-6.1-sol` if the default model is unavailable on `mmc`.
- **Context Hygiene**: Keep main session compact (`<= 25-30%` ctx -> checkpoint handoff into `tasks/autorun-<id>.md` & `STATUS.md`, commit/push, `/clear`).
