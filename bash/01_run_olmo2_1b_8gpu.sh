#!/usr/bin/env bash
# End-to-end 8-GPU experiment runner for muon-step-graft on OLMo-2-0425-1B.
# Self-contained fixed configuration; edit GPUS below only if running on fewer than 8 cards.
#
# Usage:
#   bash bash/01_run_olmo2_1b_8gpu.sh --demo      # CPU-only verification (no GPU, no download) -> outputs/demo_report.txt
#   bash bash/01_run_olmo2_1b_8gpu.sh --precheck  # CPU: install uv env, download model+data, build 100k subset, verify math & guards
#   bash bash/01_run_olmo2_1b_8gpu.sh --smoke     # 8-GPU (~3-5 min): verify all 9 active arms + wd=0.1 + eval + model cleanup
#   bash bash/01_run_olmo2_1b_8gpu.sh --stage1    # 8-GPU (~9-12 h): Stage A + Phase 1 dual gate + Phase 2 2x2 graft + readout
#   bash bash/01_run_olmo2_1b_8gpu.sh --stage2    # 8-GPU (~4-7 h): automatic Stage 2 path (H1+WD / H0+WD / G-1) + readout
#   bash bash/01_run_olmo2_1b_8gpu.sh --all       # Run --precheck -> --smoke -> --stage1 -> --stage2 sequentially
#   bash bash/01_run_olmo2_1b_8gpu.sh --status    # Print progress, GPU-hours, and current verdicts
#   bash bash/01_run_olmo2_1b_8gpu.sh --sweep     # Clean up orphaned processes after an unexpected kill
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="olmo2-1b"
GPUS="0,1,2,3,4,5,6,7"
CAP_STAGE1="120"
CAP_STAGE2="220"
WORK="$ROOT/work/$BASE"
OUT="$WORK/outputs"
DATA="$WORK/data"
MODE="${1:?Pass one of: --demo, --precheck, --smoke, --stage1, --stage2, --all, --status, --sweep}"

mkdir -p "$OUT" "$DATA" "$ROOT/outputs"
cd "$ROOT"
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1
export TOKENIZERS_PARALLELISM=false

write_manifest() {
  uv run --locked python -I -c "
import glob, hashlib, json, os, time
h = hashlib.sha256()
for f in sorted(glob.glob('scripts/*.py')):
    h.update(os.path.basename(f).encode() + b'\0' + open(f, 'rb').read())
code = hashlib.sha256(b''.join(open('scripts/' + f, 'rb').read() for f in ('train.py', 'optim_graft.py', 'bases.py'))).hexdigest()
fs = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
man = {'base': '$BASE', 'scripts_sha': h.hexdigest(), 'code_sha': code,
       'file_sha': {os.path.basename(f): fs(f) for f in sorted(glob.glob('scripts/*.py'))},
       'uv_lock_sha': fs('uv.lock'), 'data_sha': fs('$DATA/train.jsonl'),
       'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
json.dump(man, open('$DATA/run_manifest.json', 'w'), indent=1)
print('Wrote $DATA/run_manifest.json')
"
}

fetch_data() {
  uv run --locked python -I -c "
from huggingface_hub import hf_hub_download, snapshot_download
import shutil, sys
sys.path.insert(0, 'scripts')
from bases import BASES
repo, rev = BASES['$BASE']
shutil.copy(hf_hub_download('meta-math/MetaMathQA', 'MetaMathQA-395K.json', repo_type='dataset', revision='aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18'), '$DATA/MetaMathQA-395K.json')
shutil.copy(hf_hub_download('NousResearch/Llama-2-7b-hf', 'tokenizer.json', revision='8efe6c9b93655b934e27bd9981e3ec13e55aee9d'), '$DATA/llama2_tokenizer.json')
shutil.copy(hf_hub_download(repo, 'tokenizer.json', revision=rev), '$DATA/base_tokenizer.json')
print(snapshot_download(repo, revision=rev))
" | tail -n 1 > "$DATA/base_model_dir.txt"
  uv run --locked python -I scripts/build_subset.py "$DATA/MetaMathQA-395K.json" "$DATA/llama2_tokenizer.json" "$DATA/base_tokenizer.json" "$DATA"
  grep -q db17be9148342ed4969ea9f94700f19a2ece2be39192958e4d648fc5a6c7106f "$DATA/manifest.json"
}

do_precheck() {
  uv sync --locked
  fetch_data
  write_manifest
  CUDA_VISIBLE_DEVICES="" uv run --locked python -I scripts/precheck.py "$BASE" "$DATA/train.jsonl" "$DATA/MetaMathQA-395K.json"
  rm -rf "$OUT/guard_selftest_work"
  CUDA_VISIBLE_DEVICES="" uv run --locked python -I scripts/guard_selftest.py "$OUT/guard_selftest_work" "$DATA/guard_selftest.json"
}

require_precheck() {
  test -f "$DATA/precheck_report.json"
  test -f "$DATA/run_manifest.json"
  test -f "$DATA/base_model_dir.txt"
  uv run --locked python -I -c "import json, sys; r = json.load(open('$DATA/guard_selftest.json')); sys.exit(0 if r['all_pass'] and r['platform'] == 'linux' else 1)"
}

run_stage() {
  local stage="$1"
  local cap="$2"
  require_precheck
  echo "START base=$BASE stage=$stage gpus=$GPUS cap_card_h=$cap at=$(date -u '+%F %T UTC')"
  BASE_MODEL_DIR="$(cat "$DATA/base_model_dir.txt")" \
    uv run --locked python -I scripts/queue_runner.py "$stage" \
    --base "$BASE" --out "$OUT" --data "$DATA/train.jsonl" --gpus "$GPUS" --cap_card_h "$cap"
}

case "$MODE" in
  --demo)
    uv sync --locked
    CUDA_VISIBLE_DEVICES="" uv run --locked python -I scripts/demo_verify.py "$ROOT/work/demo_verify" "$ROOT/outputs/demo_report.txt"
    ;;
  --precheck)
    do_precheck
    ;;
  --smoke)
    run_stage smoke "$CAP_STAGE1"
    ;;
  --stage1)
    run_stage full "$CAP_STAGE1"
    ;;
  --stage2)
    run_stage stage2_auto "$CAP_STAGE2"
    ;;
  --all)
    do_precheck
    run_stage smoke "$CAP_STAGE1"
    set +e
    run_stage full "$CAP_STAGE1"
    RC=$?
    set -e
    if [ "$RC" -eq 0 ] || [ "$RC" -eq 7 ]; then
      run_stage stage2_auto "$CAP_STAGE2"
    else
      exit "$RC"
    fi
    uv run --locked python -I scripts/status_summary.py "$OUT"
    ;;
  --status)
    uv run --locked python -I scripts/status_summary.py "$OUT"
    ;;
  --sweep)
    uv run --locked python -I scripts/queue_runner.py sweep \
      --base "$BASE" --out "$OUT" --data "$DATA/train.jsonl" --gpus "$GPUS" --cap_card_h "$CAP_STAGE2"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    exit 2
    ;;
esac
