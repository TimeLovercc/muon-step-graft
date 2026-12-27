# Card 3b2053b1: grafting test of the AdamW/Muon fine-tuning mismatch (READY package, readiness revision)

Written 2026-12-27 07:18–07:55 PST by the doubao worker's compute run d993438b. Revised 2026-12-27 08:09–08:45 PST by the
readiness run 08efad3b, which copied d993438b's `ready/` here and changed only the launcher and its guards (CPU only, no
model run on the Mac). The registered number needs GPU training, so this directory is a READY, not a result.

## What this revision fixes (pre-dispatch check of pilot pil-903e2122e564)

The check refused d993438b's READY on one item: when a job passed its own cap, `queue_runner.py` killed only that job and
exited 5, while the other jobs of the wave, started with `start_new_session=True`, kept running as orphans outside the
ledger; the same happened when the runner raised (`nvidia-smi` with `check=True`) or got SIGTERM, since it had no cleanup.
What changed, and why each piece is needed:

1. **One shutdown path for every exit** (`queue_runner.py`, `Runner.shutdown`). Stage exit codes are raised as `Halt`;
   any Python exception becomes exit 10; SIGTERM / SIGINT / SIGHUP only set a flag that the poll loop reads every second, so
   a signal can never interrupt the cleanup itself. Shutdown kills every running job's session and tree, then every process
   of ours carrying this outputs dir's marker, recounts, charges the kill time, empties `ledger["running"]` and exits.
   Before: three exit paths killed nothing or only one job.
2. **A job shim leads each job's session** (`job_shim.py`). It runs the job's segments (train, then GSM8K eval), polls
   every 2 s, and kills its own session and tree when the runner that started it is gone (parent pid changed: the runner
   was SIGKILLed or OOM-killed, which no handler can catch), when the job passes its own cap (a second, independent
   per-job timeout), on SIGTERM, or when a segment fails. After each segment it kills whatever the segment left behind
   (e.g. a vLLM engine process). On Linux it is a child subreaper, so orphaned grandchildren stay in its tree.
3. **Three ways to find a job's processes** (`proctree.py`): session id, the shim's descendants, and the environment
   marker `GRAFT_RUNNER_OUT=<outputs dir>` that every job and everything it starts inherits (covers a child that called
   setsid). Where a pid may have been reused (a reaped shim, a crashed runner's ledger), the runner kills only marked
   processes or session members. SIGTERM, SIGKILL after 30 s, recount; a survivor turns the exit code into 12.
4. **Every card-second is charged, across restarts.** The ledger is charged at every launch, every job end and every
   10 s tick with (elapsed wall time × running jobs); it is read back on every start and never reset (a missing ledger next
   to existing logs is refused). Each job's shim writes a heartbeat and an exit record; a runner that starts after a crash
   (any mode, or `--sweep`) kills whatever is still marked and charges each orphaned job up to its exit record, its last
   heartbeat + 2 s, or now if it was still alive. A lock on `outputs/runner.lock` keeps a second runner off the same ledger.
5. **Stage budgets are enforced, not only estimated**: smoke ≤ 1.0 card-h (exit 3), Stage A ≤ min(6, 0.2 × CAP) card-h
   (exit 6), each counted across restarts in `ledger["stage_seconds"]`; the cumulative cap (exit 4) covers everything.
6. **Card memory guard on the assigned cards only, immediately**: `memory.used` of each assigned index is read every tick
   and the whole run stops at 88,000 MiB (exit 8) instead of at the end of a wave; jobs get `CUDA_DEVICE_ORDER=PCI_BUS_ID`
   so CUDA's index equals `nvidia-smi`'s. After every wave the runner checks that no process of ours is still listed on an
   assigned card (`--query-compute-apps`).
7. **Yield and resume for a cap above 24 GPU-hours**: `touch outputs/STOP` makes the runner start nothing new and each shim
   stop at its next segment boundary (train → eval), exit 9; every mode resumes from done-markers (`train_summary.json` is
   the checkpoint between a run's training and its eval; a finished job is never relaunched). Each mode (`--stageA`,
   `--phase1`, `--phase2`, `--readout`) can be its own compute-mailbox task; `--full` chains them.
8. **The guard is tested before any card is used**: `--precheck` ends with `guard_selftest.py` (sleeper process trees,
   stub `nvidia-smi`, the real runner and shim), and every GPU mode refuses to start unless its report says `all_pass`
   on `linux` (the subreaper path only exists there). The smoke must pass its gate before Stage A starts, and Stage A
   before phase 1.

Unchanged and byte-identical to d993438b (sha256 in `../cpu_results_run/original_sha256.txt`): `train.py`,
`optim_graft.py`, `eval_gsm8k.py`, `eval_commonsense.py`, `readout.py` (the registered reading and its rule),
`build_subset.py`, `precheck.py`, `pyproject.toml`. The registered quantity, data and rule are not touched.

## What it computes (registered 2026-12-27 07:11 PST, unchanged)

f = (C − B)/(A − B), A = AdamW full FT, B = Muon (update RMS 0.2, Moonlight eq. 4), C = Muon direction with each matrix's
update norm replaced by AdamW's norm on the same batch, D = AdamW direction with Muon's per-matrix norm; on GSM8K strict
accuracy and on forgetting (avg acc_norm drop over ARC-c, ARC-e, HellaSwag, OBQA, PIQA vs the base model); r_D = (A − D)/(A − B).
Rule: supported if both f ≥ 0.7, both bootstrap 95% CI lower > 0.4 and r_D ≥ 0.5; refuted if both f ≤ 0.3 and both CI upper < 0.6;
else inconclusive (report the shares). If A − B < 2 points or < 2 × seed std, the registration moves to Llama 2-7B (not in this READY).

## Frozen choices the registration left open (fixed before any number)

- Data: Can Muon's subset rebuilt from `XingyuQu/muon-finetune@538bec87` `llama/data.py`: MetaMathQA (rev aa4f34d3) shuffled with
  seed 42, GSM types only, `Q: {query}\nA: ` / response without "The answer is:", Llama-2 length < 1024 (their `full_sft.sh`
  passes max_length 1024), first 100,000 rows. Rebuilt on CPU by d993438b: sha256 db17be91…, 22.8M Qwen tokens, 16.1M loss-bearing.
- Model: Qwen/Qwen2.5-1.5B @ 8faed761, **full-parameter fine-tuning, no adapter**: full FT fits one 80 GB card (≈ 31 GB of
  weights, gradients and optimizer states), and adapters are not the object of study. **Not the newest generation at this
  size**: Hugging Face (`/api/models?author=Qwen&sort=createdAt`, read 2026-12-27 08:1x PST) lists Qwen/Qwen3.5-2B-Base
  (2026-02-28) as the newest base model near 1.5–2B. Qwen2.5-1.5B is kept because the registration fixes it and The
  Ephemeral Cost of Switching Optimizers Across LLM Training Stages (https://arxiv.org/abs/2610.22650) states its Llama
  and Qwen models are AdamW-pretrained, while Qwen3.5's pretraining optimizer is not verified; the AdamW-pretrained base
  is the premise of the 2×2.
- Training (Can Muon App. E.2): 1 epoch, global batch 32 (8 × 4), warmup 3%, cosine to 0, fp32 master weights + bf16 autocast;
  Adam β (0.9, 0.999), ε 1e-8, wd 0; Muon momentum 0.95 classical + Nesterov, NS5 bf16, wd 0. Aux params (tied embedding/head,
  norms, q/k/v biases) use AdamW lr 1e-5 in all four arms (blocks Can Muon's confound: its Muon arm ran the Adam group at the Muon lr).
- LR grids (5 levels each): A, C {5e-6, 1e-5, 2e-5, 4e-5, 8e-5}; B, D {1.25e-5, 2.5e-5, 5e-5, 1e-4, 2e-4} (C carries AdamW's norm,
  D Muon's). Best lr = max seed-0 GSM8K strict accuracy; seeds 0, 1, 2 at the best; forgetting at each arm's own best lr.
- GSM8K: test 1319, greedy, `Q: …\nA: `, stop "Q:"/EOS, 1024 tokens, strict `#### n` (flexible last-number as a check).
- Checks that turn a decisive verdict into inconclusive: best lr at a grid edge, strict parse rate < 0.95, flexible-extract f in a
  different band, f from the unselected seeds 1–2 in a different band. A diverged run scores 0.

## Power (synthetic records, `cpu_results/power_sim.json`, d993438b)

With Can Muon-sized gaps (GSM8K 4.3, forgetting 1.4 points) and run noise 0.6 points, the rule says supported in 9/20 replicates
when the true f is 0.85 and refuted in 13/20 when it is 0.10; the rest read inconclusive.

## Run

```
bash bash/run_registered.sh --precheck                 # CPU on the GPU machine, no card: pinned env, real model + DynamicCache,
                                                       # whole-data count/shape gates, 4-arm one-step check, guard self-test
GPUS=<one idx> bash bash/run_registered.sh --smoke     # smoke gate (budget 1.0 card-h, est. 0.4)
GPUS=<idx,...> bash bash/run_registered.sh --stageA    # Stage-A ruler gate (budget min(6, 0.2 x CAP) card-h, est. 1.7)
GPUS=<idx,...> bash bash/run_registered.sh --full      # Stage A (reused) -> phase1 -> gap gate -> phase2 -> readout
#   or as separate chunks: --phase1 (est. ~10 card-h), --phase2 (est. ~15), --readout (CPU); --sweep after a crash
touch outputs/STOP                                     # yield: nothing new starts, running jobs stop at their next train/eval boundary
```

**Cap**: 30 card-hours cumulative (`CAP` in `run_registered.sh`; smoke, Stage A, every phase, restarts, orphan time and every
concurrent card count; `outputs/ledger.json`). Per-job caps 2.5 h (train + GSM8K) and 1 h (eval), enforced by both the runner
and the shim. Estimate ~25–27 A100 card-hours (not measured): 28 trainings of ~0.6–0.9 h, 29 GSM8K and 13 commonsense evals.
The cap is above the auto channel's 24 card-hours; if only 24 is granted, set `CAP=24` and Stage A's budget becomes 4.8
card-h and its projection gate stops the run before the full sweep when the measured throughput would not fit.

**Smoke gate** (`outputs/smoke_gate.json`, exit 3): four arms × 20 steps through the real `train.py` (first step = the 32 longest
examples), each with `smoke_pass` (every trained tensor left its start, grafts relerr < 1e-3 and cos > 0.999,
`torch.cuda.max_memory_reserved` < 88,000 MiB); base GSM8K on 8 items and each commonsense task on 20 through the real eval
entry points (vLLM at `gpu_memory_utilization=0.40`, lm-eval with `set_per_process_memory_fraction(0.45)`); whole-card
`memory.used` < 88,000 MiB; every job's session empty after it ended and the ledger's running set empty; seconds per step.

**Stage-A ruler gate** (`outputs/stageA_gate.json`, exit 6): base GSM8K (1319 items) and commonsense (registered doc counts),
A@2e-5 and B@5e-5 seed 0; strict parse ≥ 0.95, accuracy ≥ 0.40, truncation ≤ 0.05; 15 raw outputs in `stageA_samples.json`;
the projection of the remaining 26 trainings and 12 evals from the measured wall times must fit the cap. A − B at the single
lr is reported for information only (the registered gap gate needs the sweeps and three seeds).

**Exit codes**: 0 done, 1 refused to start (lock held, ledger missing next to logs), 3 smoke failed or over budget, 4 cumulative
cap, 5 job failed or over its own cap, 6 Stage A failed / over budget / projection over cap, 7 registered gap gate failed
(Llama 2-7B needs its own READY), 8 card memory ≥ 88,000 MiB, 9 STOP, 10 runner exception or signal, 12 a process survived
SIGKILL or one of ours still held a card.

## CPU evidence for the guard (run 08efad3b, mmini, no model)

`cpu_results/guard_selftest_mac.json` (final code, 2026-12-27 08:41–08:44 PST, Python 3.12.8, psutil 7.2.2): all eight scenarios pass
on macOS. A job past its 15 s cap next to a SIGTERM-ignoring job → exit 5, both trees dead, 75.9 card-s charged over 53.2 s;
cap of 30 card-s → exit 4 at 47.1 card-s; SIGTERM to the runner while a child had left the session with setsid → exit 10 in
4.9 s, nothing left; `nvidia-smi` failing → exit 10 with the `CalledProcessError` traceback, nothing left; SIGKILL to the
runner → the shims killed their own trees within 31.4 s (30 s of it the SIGKILL grace for the TERM-ignoring child), and the
restart charged exactly the 38.86 orphan card-s up to the shims' exit records; STOP → stopped at the train/eval boundary
(exit 9), resume ran only the missing segment and relaunched no finished job; 88,500 MiB on an assigned card → exit 8; a
second runner on the same outputs was refused, and so was a runner with the ledger deleted. The Linux subreaper path is
exercised only by `--precheck` on the GPU machine, which every GPU mode requires.

`../cpu_flow_stub/` (final code, 08:41–08:44 PST): the real runner, shim, gates and `readout.py` run smoke → stageA → phase1 → phase2 →
readout as five separate processes on one ledger, then `--full`, with `train.py` and the two eval scripts replaced by
stubs that write the same files with synthetic numbers: 48 job starts, none duplicated (the `--full` rerun launched
nothing), 28 training dirs + 4 smoke dirs, all gates computed, the ledger's running set empty after every process. The
stub numbers say nothing about the card.
