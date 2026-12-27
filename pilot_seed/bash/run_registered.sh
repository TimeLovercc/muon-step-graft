#!/usr/bin/env bash
# Card 3b2053b1 (registered 2026-12-27 07:11 PST): AdamW vs Muon vs per-matrix grafts, full FT of Qwen2.5-1.5B on Can Muon's
# MetaMathQA 100k subset. Readiness revision 2026-12-27 (run 08efad3b): every GPU mode goes through scripts/queue_runner.py,
# which holds one cumulative hard cap of CAP card-hours in outputs/ledger.json (smoke, Stage A, every phase, every restart and
# every concurrent card count; never reset) and kills whole process trees on every exit path (no outer timeout anywhere).
#   --precheck  CPU on the GPU machine, no card (CUDA_VISIBLE_DEVICES=""): pinned env + real model/cache, whole-data count and
#               shape gates, one optimizer step per arm on a shrunken Qwen2, then the guard self-test (sleepers, stub nvidia-smi)
#   --smoke     1 card, budget 1.0 card-h (est. 0.4): 4 arms x 20 steps (longest batch first) + base evals on 8 / 20 items
#   --stageA    Stage-A ruler gate, budget min(6, 0.2 x CAP) card-h (est. 1.7): base evals, A@2e-5 and B@5e-5 seed 0, projection
#   --phase1    A/B sweeps + seeds 1, 2 -> registered gap gate (exit 7 = Llama 2-7B fallback, separate READY)
#   --phase2    C/D sweeps + seeds, 12 commonsense evals
#   --readout   readout.py by the registered rule (CPU)
#   --full      stageA -> phase1 -> phase2 -> readout in one process (skips every job whose done-marker exists)
#   --sweep     after a crash: kill any process still carrying this outputs dir's marker and charge orphan time; launches nothing
# Each mode can be its own compute-mailbox task; every mode resumes from the done-markers. touch outputs/STOP yields: nothing
# new starts and each running job stops at its next train/eval boundary (exit 9).
# GPUS must be the card indices sv1 assigned (nvidia-smi order), e.g. GPUS=0,1,2 bash bash/run_registered.sh --full
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/outputs"
DATA="$OUT/data"
CAP=30
MODE="$1"
mkdir -p "$DATA"
cd "$ROOT"
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false

fetch() {
  uv run --locked python -I -c "
from huggingface_hub import hf_hub_download, snapshot_download
import shutil
shutil.copy(hf_hub_download('meta-math/MetaMathQA', 'MetaMathQA-395K.json', repo_type='dataset', revision='aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18'), '$DATA/MetaMathQA-395K.json')
shutil.copy(hf_hub_download('NousResearch/Llama-2-7b-hf', 'tokenizer.json', revision='8efe6c9b93655b934e27bd9981e3ec13e55aee9d'), '$DATA/llama2_tokenizer.json')
shutil.copy(hf_hub_download('Qwen/Qwen2.5-1.5B', 'tokenizer.json', revision='8faed761d45a263340a0528343f099c05c9a4323'), '$DATA/qwen_tokenizer.json')
print(snapshot_download('Qwen/Qwen2.5-1.5B', revision='8faed761d45a263340a0528343f099c05c9a4323'))
" | tail -n 1 > "$DATA/base_model_dir.txt"
  uv run --locked python -I scripts/build_subset.py "$DATA/MetaMathQA-395K.json" "$DATA/llama2_tokenizer.json" "$DATA/qwen_tokenizer.json" "$DATA"
  grep -q db17be9148342ed4969ea9f94700f19a2ece2be39192958e4d648fc5a6c7106f "$DATA/manifest.json"
}

prechecks_passed() {
  test -f "$DATA/precheck_report.json"
  uv run --locked python -I -c "import json, sys; r = json.load(open('$DATA/guard_selftest.json')); sys.exit(0 if r['all_pass'] and r['platform'] == 'linux' else 1)"
}

case "$MODE" in
  --precheck)
    uv lock && uv sync --locked
    fetch
    CUDA_VISIBLE_DEVICES="" uv run --locked python -I scripts/precheck.py "$DATA/train.jsonl" "$DATA/MetaMathQA-395K.json"
    rm -rf "$OUT/guard_selftest_work"
    CUDA_VISIBLE_DEVICES="" uv run --locked python -I scripts/guard_selftest.py "$OUT/guard_selftest_work" "$DATA/guard_selftest.json"
    ;;
  --smoke|--stageA|--phase1|--phase2|--readout|--full|--sweep)
    prechecks_passed
    : "${GPUS:?set GPUS to the assigned card indices}"
    STAGE="${MODE#--}"
    BASE_MODEL_DIR="$(cat "$DATA/base_model_dir.txt")" uv run --locked python -I scripts/queue_runner.py "$STAGE" \
      --out "$OUT" --data "$DATA/train.jsonl" --gpus "$GPUS" --cap_card_h "$CAP"
    ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
